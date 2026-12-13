"""Run a simulation and Inshimtu side by side: the one line in a batch script.

    python -m inshimtu2.launch [launch options] -- SIMULATION COMMAND...

Starts Inshimtu, waits until it is watching, runs the simulation, and when the
simulation ends tells Inshimtu to finish the files still pending and stop.
Exits with the simulation's code if it failed, else with Inshimtu's.

Inshimtu's own options go in ``--inshimtu-args`` (one string, split like a shell
would), or after the simulation command following a second ``--``:

    python -m inshimtu2.launch --ranks 2 -- srun -n 64 ./sim in.json \\
        -- --watch out --pattern 'sim_(\\d+)\\.pvti' --script render.py

With ``--stage DIR`` the files go through a node-local directory (``/tmp`` on a
compute node, for example) instead of the shared file system: the watched
directory is DIR, the simulation finds it in ``$INSHIMTU_STAGE`` and in ``{stage}``
in its command line, and Inshimtu deletes each file once Catalyst is done with
it. This works when the simulation's output is written on the node Inshimtu
runs on (one node, or a simulation that writes from one node).
"""
import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(HERE, "run_inshimtu2.py")
MPI_ENV = ("OMPI_", "PMIX_", "PMI_", "HYDRA_", "MPIR_")


def split_argv(argv):
    """``[launch options] -- simulation [-- inshimtu options]``."""
    if "--" not in argv:
        raise SystemExit("inshimtu2.launch: put the simulation command after '--'")
    i = argv.index("--")
    own, rest = argv[:i], argv[i + 1:]
    extra = []
    if "--" in rest:
        j = rest.index("--")
        rest, extra = rest[:j], rest[j + 1:]
    if not rest:
        raise SystemExit("inshimtu2.launch: no simulation command after '--'")
    return own, rest, extra


def parse_args(argv):
    own, sim, extra = split_argv(list(argv))
    p = argparse.ArgumentParser(prog="python -m inshimtu2.launch",
                                description=__doc__.splitlines()[0])
    p.add_argument("--inshimtu-args", default="",
                   help="Inshimtu's options, as one string")
    p.add_argument("--ranks", type=int, default=1,
                   help="Inshimtu ranks (default 1: pvpython; more: pvbatch --sym under MPI)")
    p.add_argument("--mpiexec", default=None,
                   help="how to start several Inshimtu ranks, e.g. 'srun --overlap -n' "
                        "(the rank count is appended); default 'mpirun -np'")
    p.add_argument("--pvpython", default="pvpython", help="pvpython to use (default: on PATH)")
    p.add_argument("--pvbatch", default="pvbatch", help="pvbatch to use (default: on PATH)")
    p.add_argument("--stage", help="node-local directory the simulation writes into (see above)")
    p.add_argument("--keep-stage", action="store_true",
                   help="do not delete files or the stage directory (for debugging)")
    p.add_argument("--start-timeout", type=float, default=300,
                   help="seconds to wait for Inshimtu to start watching (default 300)")
    p.add_argument("--finish-timeout", type=float, default=600,
                   help="seconds to wait for Inshimtu after the simulation ends (default 600)")
    a = p.parse_args(own)
    a.sim = sim
    a.inshimtu = shlex.split(a.inshimtu_args) + extra
    if a.ranks < 1:
        p.error("--ranks must be >= 1")
    if not a.inshimtu:
        p.error("give Inshimtu's options in --inshimtu-args or after a second '--'")
    return a


def _has(opts, name):
    """Whether Inshimtu's options set ``name``, as argparse would read them:
    ``--name``, ``--name=x`` or an abbreviation such as ``--wat``."""
    for o in opts:
        given = o.split("=", 1)[0]
        if given.startswith("--") and len(given) > 2 and name.startswith(given):
            return True
    return False


def inshimtu_command(a, workdir):
    """The Inshimtu command line, and the done file that will stop it."""
    opts = list(a.inshimtu)
    if a.stage:
        if _has(opts, "--watch"):
            raise SystemExit("inshimtu2.launch: with --stage, leave out --watch: the stage is watched")
        opts += ["--watch", a.stage]
        if not a.keep_stage and not _has(opts, "--delete"):
            opts.append("--delete")
    done = os.path.join(workdir, "done")
    ready = os.path.join(workdir, "ready")
    if _has(opts, "--done") or _has(opts, "--ready-file"):
        raise SystemExit("inshimtu2.launch: --done and --ready-file are set by the launcher")
    opts += ["--done", done, "--ready-file", ready]
    if a.ranks == 1:
        cmd = [a.pvpython, RUNNER]
    else:
        launcher = shlex.split(a.mpiexec) if a.mpiexec else ["mpirun", "-np"]
        cmd = launcher + [str(a.ranks), a.pvbatch, "--sym", RUNNER]
    return cmd + opts, done, ready


def simulation_command(a):
    if not a.stage:
        return list(a.sim)
    return [s.replace("{stage}", a.stage) for s in a.sim]


def _wait_for(path, proc, timeout):
    deadline = time.time() + timeout
    while not os.path.exists(path):
        if proc.poll() is not None:
            return False
        if time.time() > deadline:
            return False
        time.sleep(0.1)
    return True


def _signal(proc, sig):
    """Signal everything a child started: its process group reaches past srun,
    mpirun and the launchers in Kitware's ParaView binaries (bin/pvpython runs
    bin/pvpython-real and does not pass signals on)."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def shell_rc(rc):
    """A child's exit code as a shell reports it: killed by signal N is 128+N."""
    return 128 - rc if rc < 0 else rc


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop(proc, grace=30):
    """Stop a child and everything it started. The leader may already have
    exited while processes it started live on: they are stopped too."""
    if proc.poll() is None:
        _signal(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            _signal(proc, signal.SIGKILL)
            proc.wait()
    # (a group id is not reused while the group has members; the window
    # between this check and the signal is accepted)
    if not _group_alive(proc.pid):
        return
    _signal(proc, signal.SIGTERM)
    deadline = time.time() + grace
    while _group_alive(proc.pid) and time.time() < deadline:
        time.sleep(0.1)
    if _group_alive(proc.pid):
        _signal(proc, signal.SIGKILL)


def _touch(path):
    """Create or touch a file with a modification time it has not had before:
    Inshimtu notices a done file by its time changing."""
    try:
        old = os.stat(path).st_mtime_ns
    except FileNotFoundError:
        open(path, "w").close()
        return
    new = max(time.time_ns(), old + 10_000_000)
    os.utime(path, ns=(new, new))


class _Forwarder:
    """The signal handler. A scheduler's SIGTERM, or Ctrl-C: the simulation gets
    the signal. Inshimtu is told through its done file instead: a signal would
    also hit mpirun (which turns it into an abort) or a ParaView launcher (which
    dies of it), and either hides Inshimtu's exit code."""

    def __init__(self, done):
        self.done = done
        self.first = None        # the first signal: the exit code if the simulation never ran
        self.sim = None
        self.pending = []        # came before the simulation existed

    def __call__(self, signum, _frame=None):
        if self.first is None:
            self.first = signum
        if self.sim is None:
            self.pending.append(signum)
        elif self.sim.poll() is None:
            _signal(self.sim, signum)
        _touch(self.done)

    def started(self, sim):
        """The simulation exists: from now on signals go to it directly, and
        each one that came before is delivered once."""
        self.sim = sim
        while self.pending:
            _signal(sim, self.pending.pop(0))


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    workdir = tempfile.mkdtemp(prefix="inshimtu2-launch-")
    made_stage = False
    if a.stage and not os.path.isdir(a.stage):
        os.makedirs(a.stage)
        made_stage = True
    cmd, done, ready = inshimtu_command(a, workdir)
    env = dict(os.environ)
    if a.stage:
        env["INSHIMTU_STAGE"] = a.stage
    shim_env = env
    if a.ranks > 1:
        # run under pvpython, this process may have started MPI itself: a child
        # mpirun must not take it for the job it belongs to
        shim_env = {k: v for k, v in env.items() if not k.startswith(MPI_ENV)}
    print("inshimtu2.launch: inshimtu:", shlex.join(cmd), flush=True)
    shim = sim = None
    forward = _Forwarder(done)
    # handlers first, so no signal falls between starting a child and knowing it
    previous = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        try:
            # each child in its own process group: a terminal's Ctrl-C reaches
            # them only through forward()
            shim = subprocess.Popen(cmd, env=shim_env, start_new_session=True)
        except OSError as e:
            print(f"inshimtu2.launch: cannot start Inshimtu: {e}", file=sys.stderr, flush=True)
            return 127
        watching = _wait_for(ready, shim, a.start_timeout)
        if forward.first is not None:
            name = signal.Signals(forward.first).name
            print(f"inshimtu2.launch: {name} before the simulation started; not starting it",
                  file=sys.stderr, flush=True)
            if watching:
                # a done file made before Inshimtu looked at it is not news to
                # it: touch it again now that it is watching
                _touch(done)
                try:
                    shim.wait(timeout=a.finish_timeout)
                except subprocess.TimeoutExpired:
                    pass
            _stop(shim)
            return 128 + forward.first
        if not watching:
            print("inshimtu2.launch: Inshimtu did not start watching; not starting the simulation",
                  file=sys.stderr, flush=True)
            _stop(shim)
            return shell_rc(shim.returncode) or 1
        scmd = simulation_command(a)
        print("inshimtu2.launch: simulation:", shlex.join(scmd), flush=True)
        try:
            sim = subprocess.Popen(scmd, env=env, start_new_session=True)
        except OSError as e:
            print(f"inshimtu2.launch: cannot start the simulation: {e}", file=sys.stderr, flush=True)
            sim_rc = 127                     # as a shell reports a command it cannot run
        else:
            forward.started(sim)
            sim_rc = sim.wait()
        _touch(done)
        try:
            shim_rc = shim.wait(timeout=a.finish_timeout)
        except subprocess.TimeoutExpired:
            print("inshimtu2.launch: Inshimtu did not finish in time; stopping it",
                  file=sys.stderr, flush=True)
            _stop(shim)
            shim_rc = 1
        print(f"inshimtu2.launch: simulation exit {sim_rc}, inshimtu exit {shim_rc}", flush=True)
        sim_rc, shim_rc = shell_rc(sim_rc), shell_rc(shim_rc)
        return sim_rc if sim_rc != 0 else shim_rc
    finally:
        for s, h in previous.items():
            signal.signal(s, h)
        for p in (sim, shim):
            if p is not None:
                _stop(p)
        shutil.rmtree(workdir, ignore_errors=True)
        if a.stage and made_stage and not a.keep_stage:
            try:
                os.rmdir(a.stage)          # only if Inshimtu left it empty
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
