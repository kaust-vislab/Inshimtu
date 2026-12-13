"""The batch helper: Inshimtu and a simulation side by side."""
import json
import os
import shlex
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
    a = launch.parse_args(["--stage", "/tmp/st", "--", "./sim", "--"] + OPTS)
    with pytest.raises(SystemExit):
        launch.inshimtu_command(a, str(tmp_path))


@pytest.mark.parametrize("opt", ["--done", "--ready-file", "--done=x"])
def test_launcher_owns_done_and_ready(tmp_path, opt):
    extra = [opt] if "=" in opt else [opt, "x"]
    a = launch.parse_args(["--", "./sim", "--"] + OPTS + extra)
    with pytest.raises(SystemExit):
        launch.inshimtu_command(a, str(tmp_path))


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


@needs_catalyst
@pytest.mark.parametrize("ranks", [1, 2])
def test_sigterm_stops_inshimtu_behind_launchers(tmp_path, ranks):
    """A SIGTERM to the launcher (a batch script's own shell, say) stops
    Inshimtu cleanly, with its own exit code, behind ParaView launchers that do
    not pass signals on (as in Kitware's binaries) and under mpirun, while the
    simulation (which ignores the signal here) is still running."""
    import shlex
    import signal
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
                         stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 120
    while not (tmp_path / "sim_started").exists():
        assert p.poll() is None and time.time() < deadline, p.communicate()[0]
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
    time.sleep(0.5)
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            alive = f.read().split(") ", 1)[1][:1] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        alive = False
    assert not alive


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
    import signal
    import time
    slow = tmp_path / "pvpython"
    slow.write_text(f"#!/bin/bash\nsleep 3\nexec {shlex.quote(pvbin('pvpython'))} \"$@\"\n")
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
    time.sleep(1)
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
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
    import signal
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
    import signal
    fw, sent = forwarder
    fw(signal.SIGTERM)
    sim = _Proc()
    fw.sim = sim                         # Popen has returned ...
    fw(signal.SIGINT)                    # ... a second signal arrives ...
    fw.started(sim)                      # ... then the pending one is delivered
    assert sorted(s for _p, s in sent) == sorted([signal.SIGTERM, signal.SIGINT])


def test_an_exited_simulation_is_not_signalled(forwarder, tmp_path):
    import signal
    fw, sent = forwarder
    fw.started(_Proc(running=False))
    fw(signal.SIGTERM)
    assert sent == [] and (tmp_path / "done").exists()


@needs_catalyst
def test_a_simulation_that_cannot_start_is_reported(tmp_path):
    """Inshimtu is told through its done file and finishes; the launcher
    returns 127, as a shell does for a command it cannot run."""
    out = tmp_path / "out"
    rec = tmp_path / "record.jsonl"
    cmd = [sys.executable, "-m", "inshimtu2.launch", "--pvpython", pvbin("pvpython"),
           "--", str(tmp_path / "no-such-simulation"),
           "--", "--watch", str(out), "--pattern", PATTERN, "--poll", "0.2",
           "--script", os.path.join(PIPELINES, "record.py"),
           "--catalyst-lib", os.environ.get("INSHIMTU_CATALYST_LIB", "")]
    p = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, INSHIMTU_TEST_RECORD=str(rec)),
                       capture_output=True, text=True, timeout=300)
    text = p.stdout + p.stderr
    assert p.returncode == 127, text
    assert "cannot start the simulation" in text and "Traceback" not in text
    assert "inshimtu exit 0" in text
