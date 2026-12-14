"""The batch helper: Inshimtu and a simulation side by side."""
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys

import pytest

from conftest import PIPELINES, ROOT, needs_catalyst, pvbin
from inshimtu2 import launch

PATTERN = r"grayScott_step-(\d+)\.pvti"
OPTS = ["--watch", "out", "--pattern", "x", "--script", "s.py"]


def test_split_argv():
    own, sim, extra = launch.split_argv(["--ranks", "2", "--", "srun", "./sim", "--", "--watch", "o"])
    assert (own, sim, extra) == (["--ranks", "2"], ["srun", "./sim"], ["--watch", "o"])


@pytest.mark.parametrize("argv", [["--ranks", "2"], ["--ranks", "2", "--"]])
def test_needs_a_simulation(argv):
    with pytest.raises(SystemExit):
        launch.split_argv(argv)


def test_needs_inshimtu_options():
    with pytest.raises(SystemExit):
        launch.parse_args(["--", "./sim"])


def test_inshimtu_args_string_and_trailing_options_combine():
    a = launch.parse_args(["--inshimtu-args", "--watch out --pattern 'a b'", "--", "./sim", "--",
                           "--script", "s.py"])
    assert a.inshimtu == ["--watch", "out", "--pattern", "a b", "--script", "s.py"]


def test_one_rank_uses_pvpython(tmp_path):
    a = launch.parse_args(["--", "./sim", "--"] + OPTS)
    cmd, done, ready = launch.inshimtu_command(a, str(tmp_path))
    assert cmd[:2] == ["pvpython", launch.RUNNER]
    assert cmd[cmd.index("--done") + 1] == done and cmd[cmd.index("--ready-file") + 1] == ready
    assert "--delete" not in cmd


def test_several_ranks_use_pvbatch_under_the_launcher(tmp_path):
    a = launch.parse_args(["--ranks", "4", "--mpiexec", "srun --overlap -n", "--", "./sim", "--"] + OPTS)
    cmd, _, _ = launch.inshimtu_command(a, str(tmp_path))
    assert cmd[:7] == ["srun", "--overlap", "-n", "4", "pvbatch", "--sym", launch.RUNNER]
    a = launch.parse_args(["--ranks", "2", "--", "./sim", "--"] + OPTS)
    assert launch.inshimtu_command(a, str(tmp_path))[0][:3] == ["mpirun", "-np", "2"]


def test_stage_is_watched_and_files_deleted(tmp_path):
    opts = ["--pattern", "x", "--script", "s.py"]
    a = launch.parse_args(["--stage", "/tmp/st", "--", "./sim", "--out={stage}/o", "--"] + opts)
    cmd, _, _ = launch.inshimtu_command(a, str(tmp_path))
    assert cmd[cmd.index("--watch") + 1] == "/tmp/st" and "--delete" in cmd
    assert launch.simulation_command(a) == ["./sim", "--out=/tmp/st/o"]
    a = launch.parse_args(["--stage", "/tmp/st", "--keep-stage", "--", "./sim", "--"] + opts)
    assert "--delete" not in launch.inshimtu_command(a, str(tmp_path))[0]


def test_stage_and_watch_together_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        launch.parse_args(["--stage", "/tmp/st", "--", "./sim", "--"] + OPTS)


@pytest.mark.parametrize("opt", ["--done", "--ready-file", "--done=x"])
def test_launcher_owns_done_and_ready(tmp_path, opt):
    extra = [opt] if "=" in opt else [opt, "x"]
    with pytest.raises(SystemExit):
        launch.parse_args(["--", "./sim", "--"] + OPTS + extra)


def test_bad_ranks():
    with pytest.raises(SystemExit):
        launch.parse_args(["--ranks", "0", "--", "./sim", "--"] + OPTS)


# -- end to end ----------------------------------------------------------------
FAKE = os.path.join(ROOT, "tests", "fake_sim.py")


def run_launch(tmp_path, *launch_opts, sim_args=(), inshimtu=()):
    rec = tmp_path / "record.jsonl"
    env = dict(os.environ, INSHIMTU_TEST_RECORD=str(rec))
    cmd = ([sys.executable, "-m", "inshimtu2.launch", "--pvpython", pvbin("pvpython") or "pvpython"]
           + list(launch_opts) + ["--", sys.executable, FAKE] + list(sim_args)
           + ["--", "--pattern", PATTERN, "--script", os.path.join(PIPELINES, "record.py"),
              "--catalyst-lib", os.environ.get("INSHIMTU_CATALYST_LIB", ""), "--poll", "0.2"]
           + list(inshimtu))
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    steps = [json.loads(x)["step"] for x in rec.read_text().splitlines()] if rec.exists() else []
    return p, steps


@needs_catalyst
def test_live_run_through_the_launcher(tmp_path):
    out = tmp_path / "out"
    p, steps = run_launch(tmp_path, sim_args=[str(out), "10", "20", "30"],
                          inshimtu=["--watch", str(out)])
    assert p.returncode == 0, p.stdout + p.stderr
    assert steps == [10, 20, 30]
    assert len(os.listdir(out)) == 6                   # kept: no --delete asked for


@needs_catalyst
def test_staged_run_leaves_nothing_behind(tmp_path):
    stage = tmp_path / "stage"
    p, steps = run_launch(tmp_path, "--stage", str(stage), sim_args=["{stage}", "10", "20"])
    assert p.returncode == 0, p.stdout + p.stderr
    assert steps == [10, 20]
    assert not stage.exists()                           # files deleted, directory removed


@needs_catalyst
def test_failed_simulation_is_the_exit_code(tmp_path):
    out = tmp_path / "out"
    p, steps = run_launch(tmp_path, sim_args=[str(out), "10", "--fail"], inshimtu=["--watch", str(out)])
    assert p.returncode == 3, p.stdout + p.stderr
    assert steps == [10]                                # what it wrote is still processed


@needs_catalyst
def test_simulation_not_started_when_inshimtu_cannot_start(tmp_path):
    out = tmp_path / "out"
    p, _ = run_launch(tmp_path, "--start-timeout", "60", sim_args=[str(out), "10"],
                      inshimtu=["--watch", str(out), "--script", str(tmp_path / "missing.py")])
    assert p.returncode != 0
    assert not (tmp_path / "sim_ran").exists()


def test_missing_pvpython_is_reported(tmp_path):
    p = subprocess.run([sys.executable, "-m", "inshimtu2.launch", "--pvpython", str(tmp_path / "nope"),
                        "--", sys.executable, FAKE, str(tmp_path / "out"), "10", "--"] + OPTS,
                       cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert p.returncode == 127 and "cannot start" in p.stderr
    assert not (tmp_path / "sim_ran").exists()


def _mpi_tools():
    mpiexec = shlex.split(os.environ.get("INSHIMTU_MPIEXEC", "mpirun --oversubscribe"))
    return shutil.which(mpiexec[0]) is not None and pvbin("pvbatch") is not None


@needs_catalyst
@pytest.mark.parametrize("ranks", [1, pytest.param(2, marks=pytest.mark.skipif(
    not _mpi_tools(), reason="needs pvbatch and the MPI launcher"))])
def test_sigterm_stops_inshimtu_behind_launchers(tmp_path, ranks):
    """A SIGTERM to the launcher (a batch script's own shell, say) stops
    Inshimtu cleanly, with its own exit code, behind ParaView launchers that do
    not pass signals on (as in Kitware's binaries) and under mpirun, while the
    simulation (which ignores the signal here) is still running."""
    import shlex
    import time
    tool = "pvpython" if ranks == 1 else "pvbatch"
    fake = tmp_path / tool
    fake.write_text(f"#!/bin/bash\ntrap 'true' TERM INT\n{shlex.quote(pvbin(tool))} \"$@\"\n")
    fake.chmod(0o755)
    sim = ("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
           "open('sim_started', 'w').close(); time.sleep(8)")
    out = tmp_path / "out"
    out.mkdir()
    mpiexec = os.environ.get("INSHIMTU_MPIEXEC", "mpirun --oversubscribe") + " -np"
    cmd = [sys.executable, "-m", "inshimtu2.launch", f"--{tool}", str(fake), "--ranks", str(ranks),
           "--mpiexec", mpiexec,
           "--", sys.executable, "-c", sim,
           "--", "--watch", str(out), "--pattern", PATTERN, "--poll", "0.2",
           "--script", os.path.join(PIPELINES, "record.py"),
           "--catalyst-lib", os.environ.get("INSHIMTU_CATALYST_LIB", "")]
    # launched from pvpython (sys.executable here), which may have started MPI:
    # the launcher itself must keep that from the mpirun it starts
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    p = subprocess.Popen(cmd, cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    deadline = time.time() + 120
    while not (tmp_path / "sim_started").exists():
        if p.poll() is not None or time.time() > deadline:
            if p.poll() is None:                        # stop it all before reading its output
                os.killpg(p.pid, signal.SIGKILL)
            pytest.fail("the simulation did not start:\n" + p.communicate(timeout=60)[0])
        time.sleep(0.1)
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    text, _ = p.communicate(timeout=120)
    assert "stopping: done file" in text, text
    assert "inshimtu exit 0" in text, text            # its own code, not a launcher's
    assert p.returncode == 0, text                     # the simulation ignored it and ended well
    assert time.time() - t0 < 30


def test_shell_rc():
    assert [launch.shell_rc(x) for x in (0, 3, -15, -9)] == [0, 3, 143, 137]


@pytest.mark.parametrize("given", ["--wat", "--watch=x", "--watch"])
def test_has_reads_abbreviations_like_argparse(given):
    assert launch._has([given, "x"], "--watch")
    assert not launch._has(["--pattern", "--watch-me"], "--watch")


def test_stop_ends_what_an_exited_leader_left_behind(tmp_path):
    """The leader exits on SIGTERM, its child ignores it: the child is still
    stopped (SIGKILL after the grace period)."""
    import time
    child = (f"import signal, os, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             f"open({str(tmp_path / 'child')!r}, 'w').write(str(os.getpid())); time.sleep(60)")
    leader = subprocess.Popen(["bash", "-c", f"{shlex.quote(sys.executable)} -c {shlex.quote(child)} & "
                               "trap 'exit 0' TERM; wait"], start_new_session=True)
    deadline = time.time() + 30
    while not (tmp_path / "child").exists() or not (tmp_path / "child").read_text():
        assert time.time() < deadline
        time.sleep(0.1)
    pid = int((tmp_path / "child").read_text())
    launch._stop(leader, grace=1)

    def alive():
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat") as f:
                return f.read().split(") ", 1)[1][:1] != "Z"
        except (ProcessLookupError, FileNotFoundError):
            return False
    deadline = time.time() + 10                         # SIGKILL is sent; wait for it to land
    while alive() and time.time() < deadline:
        time.sleep(0.05)
    assert not alive()


def test_touch_always_changes_the_time(tmp_path):
    f = tmp_path / "done"
    launch._touch(str(f))
    t0 = os.stat(f).st_mtime_ns
    os.utime(f, ns=(t0 + 10**12, t0 + 10**12))         # a clock ahead: still changes
    launch._touch(str(f))
    assert os.stat(f).st_mtime_ns != t0 + 10**12


@needs_catalyst
def test_sigterm_while_inshimtu_starts(tmp_path):
    """A SIGTERM before Inshimtu watches: the done file made then is not news to
    it, so it is touched again once Inshimtu watches; the simulation never starts."""
    import time
    # the stand-in pvpython says when it is running (the launcher has its
    # handlers by then) and waits for the test before Inshimtu starts
    entered, release = tmp_path / "entered", tmp_path / "release"
    slow = tmp_path / "pvpython"
    slow.write_text(f"#!/bin/bash\ntouch {shlex.quote(str(entered))}\n"
                    f"while [ ! -e {shlex.quote(str(release))} ]; do sleep 0.05; done\n"
                    f"exec {shlex.quote(pvbin('pvpython'))} \"$@\"\n")
    slow.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    cmd = [sys.executable, "-m", "inshimtu2.launch", "--pvpython", str(slow), "--finish-timeout", "120",
           "--", sys.executable, "-c", "open('sim_ran', 'w')",
           "--", "--watch", str(out), "--pattern", PATTERN, "--poll", "0.2",
           "--script", os.path.join(PIPELINES, "record.py"),
           "--catalyst-lib", os.environ.get("INSHIMTU_CATALYST_LIB", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]))
    p = subprocess.Popen(cmd, cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 60
    while not entered.exists():
        assert p.poll() is None and time.time() < deadline, "the stand-in pvpython did not start"
        time.sleep(0.05)
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    release.touch()
    text, _ = p.communicate(timeout=180)
    assert time.time() - t0 < 60, text
    assert "stopping: done file" in text, text
    assert p.returncode == 128 + signal.SIGTERM, text
    assert not (tmp_path / "sim_ran").exists()


class _Proc:
    def __init__(self, running=True):
        self.running = running

    def poll(self):
        return None if self.running else 0


@pytest.fixture
def forwarder(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(launch, "_signal", lambda proc, sig: sent.append((proc, sig)))
    return launch._Forwarder(str(tmp_path / "done")), sent


def test_a_signal_before_the_simulation_is_delivered_once_it_starts(forwarder):
    fw, sent = forwarder
    fw(signal.SIGTERM)
    sim = _Proc()
    fw.started(sim)
    fw(signal.SIGINT)
    assert sent == [(sim, signal.SIGTERM), (sim, signal.SIGINT)]
    assert fw.first == signal.SIGTERM


def test_a_pending_signal_is_not_lost_to_a_later_one(forwarder):
    """SIGTERM before the simulation exists, SIGINT just after it is known but
    before the pending one is delivered: both reach it."""
    fw, sent = forwarder
    fw(signal.SIGTERM)
    sim = _Proc()
    fw.sim = sim                         # Popen has returned ...
    fw(signal.SIGINT)                    # ... a second signal arrives ...
    fw.started(sim)                      # ... then the pending one is delivered
    assert sorted(s for _p, s in sent) == sorted([signal.SIGTERM, signal.SIGINT])


def test_an_exited_simulation_is_not_signalled(forwarder, tmp_path):
    fw, sent = forwarder
    fw.started(_Proc(running=False))
    fw(signal.SIGTERM)
    assert sent == [] and (tmp_path / "done").exists()


@needs_catalyst
@pytest.mark.parametrize("problem,code", [("missing", 127), ("not executable", 126)])
def test_a_simulation_that_cannot_start_is_reported(tmp_path, problem, code):
    """Inshimtu is told through its done file and finishes; the launcher
    returns what a shell would: 127 not found, 126 not executable."""
    out = tmp_path / "out"
    rec = tmp_path / "record.jsonl"
    simulation = tmp_path / "simulation"
    if problem == "not executable":
        simulation.write_text("#!/bin/sh\n")
    cmd = [sys.executable, "-m", "inshimtu2.launch", "--pvpython", pvbin("pvpython"),
           "--", str(simulation),
           "--", "--watch", str(out), "--pattern", PATTERN, "--poll", "0.2",
           "--script", os.path.join(PIPELINES, "record.py"),
           "--catalyst-lib", os.environ.get("INSHIMTU_CATALYST_LIB", "")]
    p = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, INSHIMTU_TEST_RECORD=str(rec)),
                       capture_output=True, text=True, timeout=300)
    text = p.stdout + p.stderr
    assert p.returncode == code, text
    assert "cannot start the simulation" in text and "Traceback" not in text
    assert "inshimtu exit 0" in text


def test_the_runner_comes_with_the_package(tmp_path):
    """An installed Inshimtu (no source checkout) still has the script the
    launcher gives pvpython and pvbatch."""
    pkg = os.path.dirname(launch.__file__)
    assert os.path.dirname(launch.RUNNER) == pkg and os.path.isfile(launch.RUNNER)
    site = tmp_path / "site"
    shutil.copytree(pkg, site / "inshimtu2")                 # the package alone, as a wheel has it
    p = subprocess.run([sys.executable, str(site / "inshimtu2" / os.path.basename(launch.RUNNER)),
                        "--version"], cwd=tmp_path, capture_output=True, text=True, timeout=60,
                       env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert p.returncode == 0 and p.stdout.startswith("inshimtu2 "), p.stdout + p.stderr


@pytest.mark.parametrize("opt", ["--start-timeout", "--finish-timeout", "--kill-after"])
@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_timeouts_must_be_finite_and_not_negative(opt, value):
    with pytest.raises(SystemExit):
        launch.parse_args([opt, value, "--", "./sim", "--"] + OPTS)


def test_keep_stage_with_delete_is_refused():
    with pytest.raises(SystemExit):
        launch.parse_args(["--stage", "/tmp/st", "--keep-stage", "--", "./sim", "--",
                           "--pattern", "x", "--script", "s.py", "--delete"])
    # no stage: nothing to keep, and Inshimtu's --delete is its own business
    a = launch.parse_args(["--keep-stage", "--", "./sim", "--"] + OPTS + ["--delete"])
    assert "--delete" in a.inshimtu


def test_refused_options_create_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", None)
    stage = tmp_path / "stage"
    with pytest.raises(SystemExit):
        launch.main(["--stage", str(stage), "--", "./sim", "--"] + OPTS)   # --watch with --stage
    assert not stage.exists() and os.listdir(tmp_path / "tmp") == []


def test_a_missing_control_dir_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        launch.parse_args(["--control-dir", str(tmp_path / "nope"), "--", "./sim", "--"] + OPTS)


@needs_catalyst
def test_control_files_go_in_the_control_dir(tmp_path):
    ctl = tmp_path / "ctl"
    ctl.mkdir()
    out = tmp_path / "out"
    p, steps = run_launch(tmp_path, "--control-dir", str(ctl), sim_args=[str(out), "10"],
                          inshimtu=["--watch", str(out)])
    assert p.returncode == 0, p.stdout + p.stderr
    assert f"--done {ctl}/" in p.stdout and steps == [10]
    assert os.listdir(ctl) == []                               # cleaned up


def test_simulation_not_started_when_inshimtu_stopped_after_starting(tmp_path, monkeypatch):
    """Ready, then gone (an option such as --replay can end it at once): the
    simulation is not started."""
    started = []

    class Exited:
        pid = 0
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def popen(cmd, **kw):
        started.append(cmd)
        return Exited()
    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    monkeypatch.setattr(launch, "_wait_for", lambda path, proc, timeout: True)
    monkeypatch.setattr(launch, "_stop", lambda proc, grace=30: None)
    rc = launch.main(["--", "./sim", "--"] + OPTS)
    assert rc != 0 and len(started) == 1                     # Inshimtu only


@pytest.mark.parametrize("states,alive", [(["Z"], False), (["Z", "S"], True), ([], False),
                                          (None, True)])
def test_a_group_of_zombies_is_not_alive(monkeypatch, states, alive):
    monkeypatch.setattr(launch, "_group_states", lambda pgid: states)
    assert launch._group_alive(os.getpgid(0)) is alive          # killpg(.., 0) succeeds here


def test_group_states_lists_a_live_group():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        assert launch._group_states(p.pid) == ["S"] or launch._group_states(p.pid)[0] in "RS"
    finally:
        p.kill()
        p.wait()
    assert launch._group_states(p.pid) == []


def test_a_simulation_that_ignores_the_signal_is_killed(tmp_path):
    import time
    armed = tmp_path / "armed"
    sim = subprocess.Popen([sys.executable, "-c", "import signal, sys, time; "
                            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                            "open(sys.argv[1], 'w').close(); time.sleep(60)", str(armed)],
                           start_new_session=True)
    fw = launch._Forwarder(str(tmp_path / "done"))
    fw.started(sim)
    deadline = time.monotonic() + 60
    while not armed.exists():                                 # its handler is set
        assert sim.poll() is None and time.monotonic() < deadline
        time.sleep(0.05)
    fw(signal.SIGTERM)
    t0 = time.monotonic()
    rc = launch._wait_simulation(sim, fw, kill_after=1)
    assert rc == -signal.SIGKILL and time.monotonic() - t0 < 10


def test_a_simulation_that_stops_in_time_keeps_its_code(tmp_path):
    sim = subprocess.Popen([sys.executable, "-c", "import sys, time; time.sleep(0.5); sys.exit(4)"],
                           start_new_session=True)
    fw = launch._Forwarder(str(tmp_path / "done"))
    fw.started(sim)
    assert launch._wait_simulation(sim, fw, kill_after=1) == 4
