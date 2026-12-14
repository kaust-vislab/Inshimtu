import time

import pytest

from inshimtu2.cli import Policy, parse_args
from inshimtu2.watch import Item

BASE = ["--watch", "w", "--pattern", "x", "--script", __file__]


@pytest.fixture(autouse=True)
def _a_sigterm_never_ends_pytest():
    """Tests here send SIGTERM (some from a timer): one that comes while no
    Inshimtu handler is in place must not end the test run."""
    import signal
    old = signal.signal(signal.SIGTERM, lambda signum, frame: None)
    yield
    signal.signal(signal.SIGTERM, old)


def items(n):
    return [Item(path=f"f{i}", step=i) for i in range(n)]


def test_policy_all():
    keep, skip = Policy("all", 1).select(items(3))
    assert [i.step for i in keep] == [0, 1, 2] and skip == []


def test_policy_latest():
    keep, skip = Policy("latest", 1).select(items(3))
    assert [i.step for i in keep] == [2] and [i.step for i in skip] == [0, 1]


def test_policy_every_counts_across_scans():
    p = Policy("every:3", 3)
    a, _ = p.select(items(2))
    b, _ = p.select(items(5)[2:])
    assert [i.step for i in a + b] == [0, 3]


def test_needs_a_stop_condition():
    with pytest.raises(SystemExit):
        parse_args(BASE)
    assert parse_args(BASE + ["--done", "d"]).done == "d"


def test_replay_implies_existing():
    a = parse_args(BASE + ["--replay"])
    assert a.existing


@pytest.mark.parametrize("bad", ["every:0", "every:x", "newest"])
def test_bad_policy(bad):
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--done", "d", "--policy", bad])


def test_bad_pattern_is_refused_up_front(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--watch", "w", "--pattern", "(", "--script", __file__, "--done", "d"])
    assert "--pattern" in capsys.readouterr().err


def test_cli_imports_without_vtk():
    """Option parsing must work where VTK is missing (plain Python, CI)."""
    import subprocess
    import sys

    from conftest import ROOT
    code = ("import sys; sys.modules['vtkmodules'] = None; "
            "from inshimtu2.cli import parse_args; print('ok')")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0 and "ok" in p.stdout, p.stderr


# -- more cases ------------------------------------------------------------
import os  # noqa: E402
import re  # noqa: E402

from inshimtu2 import cli  # noqa: E402


def _handed_item(**kw):
    """An Item as the watcher hands it out: with the generation of each of
    its files that is there (the ones a test's hook recorded at hand-out
    are kept: the file may have been replaced since)."""
    from inshimtu2 import watch
    from inshimtu2.watch import file_generation
    it = watch.Item(**kw)                    # (as patched by a test)
    for f in [it.path] + list(it.pieces):
        if f in it.stats:
            continue
        try:
            it.stats[f] = file_generation(f)
        except OSError:
            pass
    return it


def test_defaults():
    a = parse_args(BASE + ["--idle", "5"])
    assert (a.policy, a.every, a.settle, a.poll, a.channel, a.mpi) == ("all", 1, 0.0, 1.0, "grid", "auto")
    assert not a.existing and a.script_arg == []


@pytest.mark.parametrize("stop", [["--done", "d"], ["--pid", "1"], ["--idle", "0"], ["--replay"]])
def test_each_stop_condition_is_enough(stop):
    parse_args(BASE + stop)


def test_repeatable_options():
    a = parse_args(BASE + ["--script", __file__, "--script-arg", "a", "--script-arg", "b=c", "--replay"])
    assert len(a.script) == 2 and a.script_arg == ["a", "b=c"]


@pytest.mark.parametrize("opt,value", [("--settle", "-1"), ("--poll", "0"), ("--poll", "-2"),
                                       ("--poll", "3000000"),
                                       ("--idle", "-1"), ("--drain-timeout", "-5"),
                                       ("--policy", "every:0"), ("--policy", "every:x"),
                                       ("--policy", "every:-2")])
def test_bad_numbers_are_refused(opt, value):
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--replay", opt, value])


@pytest.mark.parametrize("marker", ["{nope}.done", "{0}.done", "{path", "{path.x}", "{step[0]}"])
def test_bad_marker_template_is_refused_up_front(marker):
    """A bad template would otherwise raise in the middle of a run, on rank 0 only."""
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--replay", "--marker", marker])


def test_good_marker_template():
    parse_args(BASE + ["--replay", "--marker", "{dir}/{stem}.{step}.ok"])


def test_missing_script_is_refused_up_front(tmp_path):
    argv = ["--watch", "w", "--pattern", "x", "--replay", "--script", str(tmp_path / "nope.py")]
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_slurm_job_without_squeue(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--slurm-job", "1"])


def test_policy_every_one_keeps_all():
    keep, skip = Policy("every:1", 1).select(items(4))
    assert len(keep) == 4 and skip == []


def test_policy_latest_with_one_or_none():
    p = Policy("latest", 1)
    assert p.select(items(1)) == (items(1), [])
    assert p.select([]) == ([], [])


def test_policy_every_with_nothing_ready():
    p = Policy("every:2", 2)
    assert p.select([]) == ([], [])
    keep, _ = p.select(items(3))
    assert [i.step for i in keep] == [0, 2]


@pytest.mark.parametrize("var", ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE"])
def test_launcher_ranks(monkeypatch, var):
    for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS", "SLURM_NTASKS"):
        monkeypatch.delenv(v, raising=False)
    assert cli._launcher_ranks() == 1
    monkeypatch.setenv(var, "4")
    assert cli._launcher_ranks() == 4
    monkeypatch.setenv(var, "junk")
    assert cli._launcher_ranks() == 1


def test_the_jobs_task_count_alone_is_not_several_ranks(monkeypatch):
    """One process run straight from a batch script of a 128-task job sees
    SLURM_NTASKS=128; it is still one rank, and needs no mpi4py."""
    for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("SLURM_NTASKS", "128")
    assert cli._launcher_ranks() == 1


def test_no_mpi_unless_asked_or_launched(monkeypatch):
    for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS", "SLURM_NTASKS"):
        monkeypatch.delenv(v, raising=False)
    assert cli._comm("off") is None
    assert cli._comm("auto") is None
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "8")
    assert cli._comm("off") is None


class FakeComm:
    def __init__(self, rank=0, size=2):
        self.rank, self.size, self.aborted = rank, size, None

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def Abort(self, code):
        self.aborted = code
        raise SystemExit(code)


def test_unexpected_error_on_one_rank_aborts_every_rank(tmp_path, monkeypatch):
    """With several ranks, an error on one must end them all (MPI_Abort), not
    leave the others waiting in a collective forever."""
    comm = FakeComm()
    monkeypatch.setattr(cli, "_comm", lambda mode: comm)

    def broken(*a, **kw):
        raise PermissionError("cannot watch")
    monkeypatch.setattr(cli, "Watcher", broken)
    with pytest.raises(SystemExit):
        cli.main(BASE[:1] + [str(tmp_path)] + BASE[2:] + ["--replay"])
    assert comm.aborted == 1


def test_unexpected_error_on_one_rank_is_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_comm", lambda mode: None)

    def broken(*a, **kw):
        raise PermissionError("cannot watch")
    monkeypatch.setattr(cli, "Watcher", broken)
    with pytest.raises(PermissionError):
        cli.main(BASE[:1] + [str(tmp_path)] + BASE[2:] + ["--replay"])


def test_controller_ranks_is_one_outside_pvbatch():
    assert cli._controller_ranks() == 1


def test_python_dash_m(tmp_path):
    import subprocess
    import sys

    from conftest import ROOT
    p = subprocess.run([sys.executable, "-m", "inshimtu2", "--version"], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.startswith("inshimtu2 ")
    p = subprocess.run([sys.executable, "-m", "inshimtu2"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 2 and "--watch" in p.stderr


def test_unexpected_error_mid_run_skips_the_collective_finalize(tmp_path, monkeypatch):
    """Catalyst's finalize may wait for the other ranks, which are stuck in a
    collective: with several ranks, abort without it."""
    comm = FakeComm()
    calls = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            calls.append("finalize")

    class BrokenWatcher:
        def __init__(self, *a, **kw):
            pass

        def vanished(self):
            return []

        def scan(self, force=False):
            raise OSError("watch directory gone")

    monkeypatch.setattr(cli, "_comm", lambda mode: comm)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", BrokenWatcher)
    with pytest.raises(SystemExit):
        cli.main(BASE[:1] + [str(tmp_path)] + BASE[2:] + ["--replay"])
    assert comm.aborted == 1 and calls == []


def test_unexpected_error_on_one_rank_alone_still_finalizes(tmp_path, monkeypatch):
    calls = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            calls.append("finalize")

    class BrokenWatcher:
        def __init__(self, *a, **kw):
            pass

        def vanished(self):
            return []

        def scan(self, force=False):
            raise OSError("watch directory gone")

    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", BrokenWatcher)
    with pytest.raises(OSError):
        cli.main(BASE[:1] + [str(tmp_path)] + BASE[2:] + ["--replay"])
    assert calls == ["finalize"]


@pytest.mark.parametrize("opt", ["--settle", "--idle", "--drain-timeout", "--poll"])
@pytest.mark.parametrize("value", ["nan", "inf"])
def test_timers_must_be_finite(opt, value):
    with pytest.raises(SystemExit):
        parse_args(["--watch", "w", "--pattern", "x", "--script", __file__, "--replay", opt, value])


class _FakeData:
    def IsA(self, name):
        return False

    def GetFieldData(self):
        return None


def _scripted_run(tmp_path, monkeypatch, scans, *args, ending=None, read=None, finalize=None,
                  time_of=float, comm=None, on_execute=None, ready_at=None):
    """Run cli.main in-process. ``scans`` is a list of (ready steps, waiting
    steps) per scan, or a callable returning that; the last entry repeats.
    ``time_of(step)`` is the time a file's name gives (None: none)."""
    import os
    executed = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, step, t, data, **kw):
            if on_execute:
                on_execute(step, kw)
            executed.append(step)
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            if finalize:
                finalize()

    class FakeWatcher:
        rx = re.compile(r"s_(\d+)\.vti")

        def __init__(self, *a, **kw):
            self.n = 0
            self.ready_at = ready_at or (lambda s: 0.0)
            self.last_discovery = None
            self._waiting = []

        def _path(self, s):
            return os.path.join(str(tmp_path), f"s_{s}.vti")

        def scan(self, force=False):
            entry = scans[min(self.n, len(scans) - 1)]
            self.n += 1
            ready, waiting, *gone = entry() if callable(entry) else entry
            self._waiting = list(waiting)
            self._gone = list(gone[0]) if gone else []
            if ready or waiting:
                self.last_discovery = time.time()
            return [_handed_item(path=self._path(s), step=s, time=time_of(s),
                                 ready_at=self.ready_at(s)) for s in ready]

        def waiting(self):
            return [self._path(s) for s in self._waiting]

        def waiting_steps(self):
            return list(self._waiting)

        def vanished(self):
            # (an optional third entry per scan: steps gone since it)
            gone, self._gone = getattr(self, "_gone", []), []
            return [self._path(s) for s in gone]

    monkeypatch.setattr(cli, "_comm", lambda mode: comm)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", FakeWatcher)
    monkeypatch.setattr(cli, "read", read or (lambda path, rank=0, size=1: _FakeData()))
    if ending is not None:
        monkeypatch.setattr(cli, "Ending", ending)
    rc = cli.main(["--watch", str(tmp_path), "--pattern", "x", "--script", __file__,
                   "--poll", "0.01", "--quiet"] + list(args))
    return rc, executed


def test_replay_keeps_step_order_while_an_earlier_step_completes(tmp_path, monkeypatch):
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([2], [1]), ([1], [])], "--replay")
    assert executed == [1, 2] and rc == 0


def test_replay_runs_later_steps_once_the_drain_gives_up(tmp_path, monkeypatch):
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([2], [1]), ([], [1])], "--replay",
                                 "--drain-timeout", "0.3")
    assert executed == [2] and rc == 1                     # step 1 failed: never complete


def test_signal_during_discovery_stops_before_the_first_step(tmp_path, monkeypatch):
    import os
    import signal

    def scan_then_signal():
        os.kill(os.getpid(), signal.SIGTERM)               # arrives while scanning
        return [1, 2], []
    rc, executed = _scripted_run(tmp_path, monkeypatch, [scan_then_signal], "--replay")
    assert executed == [] and rc == 1


def test_idle_is_judged_after_the_scan_that_found_a_file(tmp_path, monkeypatch):
    """A file found in the scan that crosses the idle deadline postpones it."""
    calls = []

    class FakeEnding:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            calls.append(last_arrival)
            return "idle" if last_arrival is None or len(calls) > 2 else None
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([2], []), ([], [])],
                                 "--idle", "1", ending=FakeEnding)
    assert executed == [1, 2] and rc == 0


@pytest.mark.parametrize("drain", range(1, 12))
def test_a_held_replay_step_is_never_lost_at_the_drain_deadline(tmp_path, monkeypatch, drain):
    """Step 3 waits behind step 2, which never completes. Whatever pass the
    drain deadline falls in, step 3 runs (or is counted)."""
    import types
    clock = {"t": 1000.0}

    def tick():
        clock["t"] += 1.0                                 # every reading of the clock moves it
        return clock["t"]
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(time=tick, sleep=lambda s: None,
                                                           monotonic=tick))
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 3], [2]), ([], [2])], "--replay",
                                 "--drain-timeout", str(drain))
    assert executed == [1, 3] and rc == 1                 # step 2 failed: never complete


def _rewrite_once(tmp_path, monkeypatch, when):
    """Items carry their hand-out stats; the first one handed out is rewritten
    by the "producer" right after hand-out or during its read."""
    import os
    from inshimtu2 import watch
    real_item = watch.Item
    done = []

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        if when == "after hand-out" and not done:
            done.append(it.step)
            os.replace(_new_file(tmp_path), it.path)
        return it
    monkeypatch.setattr(watch, "Item", item)

    def read(path, rank=0, size=1):
        if when.startswith("during") and not done:
            done.append(path)
            os.replace(_new_file(tmp_path), path)
            if when == "during a failing read":
                raise OSError("the reader saw half a file")
        return _FakeData()
    return read


@pytest.mark.parametrize("when", ["after hand-out", "during the read", "during a failing read"])
def test_a_rewritten_file_runs_as_its_new_generation(tmp_path, monkeypatch, when):
    """The old generation is not run (nor counted as failed); the new one,
    found again, is."""
    (tmp_path / "s_1.vti").write_text("old")
    rewrite = _rewrite_once(tmp_path, monkeypatch, when)
    seen = []

    def read(path, rank=0, size=1):
        seen.append(open(path).read())       # what the reader opens
        return rewrite(path, rank, size)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([1], []), ([], [])],
                                 "--replay", read=read)
    assert executed == [1] and rc == 0
    # the run that counted read the new generation; after hand-out, the
    # stale hand-off is never read at all
    assert seen[-1] == "a new generation"
    if when == "after hand-out":
        assert seen == ["a new generation"], seen


def test_replay_keeps_step_order_when_a_step_is_rewritten(tmp_path, monkeypatch):
    """Step 1 is rewritten during its read: step 2 waits for the new step 1."""
    for st in (1, 2):
        (tmp_path / f"s_{st}.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")
    rc, executed = _scripted_run(tmp_path, monkeypatch,
                                 [([1, 2], []), ([], [1]), ([1], []), ([], [])],
                                 "--replay", read=read)
    assert executed == [1, 2] and rc == 0


def test_a_live_run_does_not_end_on_a_pass_that_dropped_a_rewritten_step(tmp_path, monkeypatch):
    """The stop condition held already: the step found again still runs."""
    (tmp_path / "s_1.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")

    class Now:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            return "done file"
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([1], []), ([], [])],
                                 "--done", str(tmp_path / "d"), read=read, ending=Now)
    assert executed == [1] and rc == 0


def test_catalyst_is_finalized_when_the_ready_file_cannot_be_made(tmp_path, monkeypatch):
    finalized = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            finalized.append(True)

    class Watcher:
        def __init__(self, *a, **kw):
            pass
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", Watcher)
    with pytest.raises(OSError):
        cli.main(["--watch", str(tmp_path), "--pattern", "x", "--script", __file__, "--replay",
                  "--ready-file", str(tmp_path / "missing" / "ready")])
    assert finalized == [True]


def _new_file(tmp_path):
    p = tmp_path / "new"
    p.write_text("a new generation")
    return p


def _sigterm_once_running(delay):
    """A stop condition that never fires, and that sends SIGTERM ``delay`` s
    after the run first asks it: the CLI's handler is in place by then (a
    signal before it would end pytest itself). Returns (class, timers)."""
    import os
    import signal
    import threading
    timers = []

    class Never:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            if not timers:
                timers.append(threading.Timer(delay, os.kill, (os.getpid(), signal.SIGTERM)))
                timers[0].start()
            return None
    return Never, timers


def _join(timers):
    for t in timers:
        t.cancel()
        t.join()


def test_a_signal_wakes_the_wait_between_scans(tmp_path, monkeypatch):
    never, timers = _sigterm_once_running(0.3)
    t0 = time.time()
    try:
        _scripted_run(tmp_path, monkeypatch, [([], [])], "--done", str(tmp_path / "never"),
                      "--poll", "30", ending=never)
    finally:
        _join(timers)
    assert timers and time.time() - t0 < 10


def test_the_wait_between_scans_ends_at_the_drain_deadline(tmp_path, monkeypatch):
    class Now:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            return "done file"
    t0 = time.time()
    rc, _ = _scripted_run(tmp_path, monkeypatch, [([], [1])], "--done", str(tmp_path / "d"),
                          "--poll", "30", "--drain-timeout", "0.3", ending=Now)
    assert time.time() - t0 < 10 and rc == 1               # step 1 never complete


def test_a_file_deleted_after_hand_out_counts_as_failed(tmp_path, monkeypatch):
    import os
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        os.remove(it.path)                                 # the producer cleans up
        return it
    monkeypatch.setattr(watch, "Item", item)
    (tmp_path / "s_1.vti").write_text("x")

    def read(path, rank=0, size=1):
        raise OSError("gone")
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], [])], "--replay", read=read)
    assert executed == [] and rc == 1


def test_a_step_rewritten_on_every_read_stops_at_the_drain_deadline(tmp_path, monkeypatch):
    """A producer that rewrites the file during every read must not keep a
    finished run going: after the deadline it counts as failed."""
    import os
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        return it
    monkeypatch.setattr(watch, "Item", item)
    (tmp_path / "s_1.vti").write_text("old")

    def read(path, rank=0, size=1):
        time.sleep(0.01)                                   # 50 reads pass the deadline
        os.replace(_new_file(tmp_path), path)
        return _FakeData()
    passes = [([1], [])] * 50 + [([], [])]                 # found again, then no more
    rc, executed = _scripted_run(tmp_path, monkeypatch, passes, "--replay",
                                 "--drain-timeout", "0.2", read=read)
    assert executed == [] and rc == 1


def test_a_signal_before_any_drain_ends_the_run(tmp_path, monkeypatch):
    """A signal sets the reason with no drain deadline: the pass must not trip
    over the missing deadline."""
    never, timers = _sigterm_once_running(0.2)
    try:
        rc, executed = _scripted_run(tmp_path, monkeypatch, [([], [])], "--done",
                                     str(tmp_path / "never"), ending=never)
    finally:
        _join(timers)
    assert timers and executed == [] and rc == 0


def test_a_non_finite_dt_is_refused():
    for bad in ("nan", "inf"):
        with pytest.raises(SystemExit):
            parse_args(BASE + ["--done", "d", "--dt", bad])


def test_a_file_gone_after_its_read_is_not_used(tmp_path, monkeypatch):
    """Nothing proves which generation the read saw: counted failed."""
    import os
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        return it
    monkeypatch.setattr(watch, "Item", item)
    (tmp_path / "s_1.vti").write_text("x")

    def read(path, rank=0, size=1):
        os.remove(path)
        return _FakeData()
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay", read=read)
    assert executed == [] and rc == 1


def test_catalyst_is_finalized_when_timing_setup_fails(tmp_path, monkeypatch):
    perf = tmp_path / "perf" / "inshimtu_timers"
    (perf / "metadata.json.tmp").mkdir(parents=True)          # cannot be written
    finalized = []
    with pytest.raises(OSError):
        _scripted_run(tmp_path, monkeypatch, [([], [])], "--replay", "--perf-dir",
                      str(tmp_path / "perf"), finalize=lambda: finalized.append(True))
    assert finalized == [True]


def test_the_summary_is_written_when_finalize_fails(tmp_path, monkeypatch):
    import json

    def fail():
        raise RuntimeError("catalyst_finalize failed")
    with pytest.raises(RuntimeError):
        _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay", "--perf-dir",
                      str(tmp_path / "perf"), finalize=fail)
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["processed"] == 1


def test_a_fatal_error_is_recorded_in_the_summary(tmp_path, monkeypatch):
    """The counters alone (0 failed) must not read as a finished run."""
    import json

    def broken(item):
        raise RuntimeError("internal error")               # outside the per-file handling
    monkeypatch.setattr(cli, "_generation", broken)
    with pytest.raises(RuntimeError):
        _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                      "--perf-dir", str(tmp_path / "perf"))
    timers = tmp_path / "perf" / "inshimtu_timers"
    s = json.loads((timers / "summary.json").read_text())
    assert s["complete"] is False and s["ended_because"].startswith("fatal error: RuntimeError")
    assert s["run_id"] == json.loads((timers / "metadata.json").read_text())["run_id"]


def test_a_clean_run_is_recorded_complete(tmp_path, monkeypatch):
    import json
    rc, _ = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                          "--perf-dir", str(tmp_path / "perf"))
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert rc == 0 and s["complete"] is True and s["finalized"] is True


def test_replay_without_a_marker_is_allowed():
    """Replaying a finished run's files is the main use: a marker is checked
    when one is given, not required."""
    a = parse_args(["--watch", "w", "--pattern", "x", "--script", __file__, "--replay"])
    assert a.replay and a.marker is None


@pytest.mark.parametrize("pid", ["0", "-1", "2147483648", str(10 ** 30)])
def test_pid_must_name_a_process(pid):
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--pid", pid])


def test_a_new_hand_off_replaces_a_held_entry_before_the_policy(tmp_path, monkeypatch):
    """every:2 over steps 1-4 runs 1 and 3. Step 3, held behind step 2, is
    handed out again: the stale entry must not take a policy slot."""
    rc, executed = _scripted_run(tmp_path, monkeypatch,
                                 [([1, 3], [2]), ([3], [2]), ([2, 4], []), ([], [])],
                                 "--replay", "--policy", "every:2")
    assert executed == [1, 3] and rc == 0


def test_a_setup_failure_still_writes_a_summary(tmp_path):
    """--watch is a regular file: setup fails after the timings were opened."""
    import json
    (tmp_path / "w").write_text("not a directory")
    perf = tmp_path / "perf"
    with pytest.raises(SystemExit, match="not a directory"):
        cli.main(["--watch", str(tmp_path / "w"), "--pattern", "x", "--script", __file__,
                  "--perf-dir", str(perf), "--quiet", "--mpi", "off", "--replay"])
    s = json.loads((perf / "inshimtu_timers" / "summary.json").read_text())
    assert s["complete"] is False and s["finalized"] is False
    assert s["ended_because"].startswith("fatal error:")


def test_a_rewritten_step_whose_new_file_disappears_counts_as_failed(tmp_path, monkeypatch):
    (tmp_path / "s_1.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")

    def gone():
        if (tmp_path / "s_1.vti").exists():
            os.remove(tmp_path / "s_1.vti")             # the producer removes it
        return [], []
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), gone], "--replay", read=read)
    assert executed == [] and rc == 1


def test_a_time_that_is_not_finite_fails_the_step(tmp_path, monkeypatch):
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])], "--replay",
                                 "--dt", "1e308", time_of=lambda s: None)
    assert executed == [1] and rc == 1        # step 2: 2e308 is infinite


def test_a_step_number_too_big_for_a_float_fails_that_step_only(tmp_path, monkeypatch):
    big = 10 ** 400                              # a name with 401 digits
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, big], []), ([], [])], "--replay",
                                 time_of=lambda s: None)
    assert executed == [1] and rc == 1


def _with_stats(monkeypatch):
    """Items handed out carry their files' stats, as the real watcher's do."""
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        return it
    monkeypatch.setattr(watch, "Item", item)


def test_missing_bindings_write_a_summary_and_say_what_is_missing(tmp_path, monkeypatch):
    import json
    from inshimtu2 import catalyst_driver

    def missing():
        raise catalyst_driver.MissingBindings("inshimtu2 needs Catalyst 2 ... CATALYST_WRAP_PYTHON")
    monkeypatch.setattr(catalyst_driver, "_import_catalyst", missing)
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    (tmp_path / "w").mkdir()
    perf = tmp_path / "perf"
    with pytest.raises(SystemExit, match="CATALYST_WRAP_PYTHON"):
        cli.main(["--watch", str(tmp_path / "w"), "--pattern", "x", "--script", __file__,
                  "--perf-dir", str(perf), "--quiet", "--replay"])
    s = json.loads((perf / "inshimtu_timers" / "summary.json").read_text())
    assert s["complete"] is False and "MissingBindings" in s["ended_because"]


def test_a_lost_retry_gives_its_policy_pick_back(tmp_path, monkeypatch):
    """every:2: step 1 is picked, rewritten during its read, then removed. A
    new file under its name later is a new arrival, counted by the policy."""
    for st in (2, 3):
        (tmp_path / f"s_{st}.vti").write_text("x")
    (tmp_path / "s_1.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")

    def gone():
        if (tmp_path / "s_1.vti").exists():
            os.remove(tmp_path / "s_1.vti")
        return [], []

    def again():
        (tmp_path / "s_1.vti").write_text("new arrival")
        return [1, 2, 3], []
    checks = []

    class AfterThree:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            checks.append(1)
            return "done file" if len(checks) > 3 else None
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), gone, again, ([], [])],
                                 "--done", str(tmp_path / "d"), "--policy", "every:2",
                                 read=read, ending=AfterThree)
    assert executed == [2] and rc == 1


def test_a_rewrite_found_after_the_drain_deadline_is_not_read_again(tmp_path, monkeypatch):
    (tmp_path / "s_1.vti").write_text("old")
    slow = _rewrite_once(tmp_path, monkeypatch, "during the read")

    def read(path, rank=0, size=1):
        time.sleep(0.5)                                   # the deadline passes meanwhile
        return slow(path, rank, size)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([1], []), ([], [])],
                                 "--replay", "--drain-timeout", "0.2", read=read)
    assert executed == [] and rc == 1


def test_a_found_file_that_disappears_before_a_signal_counts_as_failed(tmp_path, monkeypatch):
    """Found incomplete, then removed: it was never visualized."""
    import signal
    from test_watch import PVTI_OF, write
    write(tmp_path / "a-1.pvti", PVTI_OF.format('<Piece Source="missing.vti"/>'))
    calls = []

    class RemoveThenSignal:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            calls.append(1)
            if len(calls) == 1:
                os.remove(tmp_path / "a-1.pvti")
                os.kill(os.getpid(), signal.SIGTERM)
            return None

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            pass
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", Driver)
    monkeypatch.setattr(cli, "Ending", RemoveThenSignal)
    rc = cli.main(["--watch", str(tmp_path), "--pattern", r"a-(\d+)\.pvti", "--script", __file__,
                   "--existing", "--done", str(tmp_path / "d"), "--poll", "0.01", "--quiet"])
    assert rc == 1


class OneRank(FakeComm):
    """mpi4py with one rank: collectives return what they are given."""

    def __init__(self):
        super().__init__(rank=0, size=1)

    def bcast(self, obj, root=0):
        return obj

    def allreduce(self, obj, op=None):
        return obj

    def allgather(self, obj):
        return [obj]

    def gather(self, obj, root=0):
        return [obj]

    def Barrier(self):
        pass


def test_one_mpi_rank_has_no_vote(tmp_path, monkeypatch):
    """--mpi on with one rank: no collective vote on each step."""
    agrees = []
    monkeypatch.setattr(cli, "_mpi_op", lambda name: name)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])], "--replay",
                                 comm=OneRank(), on_execute=lambda s, kw: agrees.append(kw["agree"]))
    assert executed == [1, 2] and agrees == [None, None] and rc == 0


def test_a_path_rejected_at_the_deadline_is_counted_once(tmp_path, monkeypatch):
    """Rejected (rewritten after the deadline), then its replacement is still
    incomplete when the deadline's accounting runs: two inputs, two failures."""
    import json
    (tmp_path / "s_1.vti").write_text("old")
    slow = _rewrite_once(tmp_path, monkeypatch, "during the read")

    def read(path, rank=0, size=1):
        time.sleep(0.4)
        return slow(path, rank, size)
    _scripted_run(tmp_path, monkeypatch, [([1], [2]), ([], [1, 2])], "--replay",
                  "--drain-timeout", "0.1", "--perf-dir", str(tmp_path / "perf"), read=read)
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["failed"] == 2, s


def test_a_ready_file_that_cannot_take_the_drain_line_does_not_end_the_run(tmp_path, monkeypatch):
    """The 'stopping:' line is a courtesy: a ready file that cannot take it
    (a full file system, say) must not turn a finished run into a failure."""
    ready = tmp_path / "flags" / "ready"
    ready.parent.mkdir()
    real = cli._publish_ready

    class Full:
        def __init__(self, f):
            self.f = f

        def write(self, text):
            raise OSError(28, "No space left on device")

        def flush(self):
            pass

        def close(self):
            self.f.close()
    monkeypatch.setattr(cli, "_publish_ready", lambda path: Full(real(path)))

    done = []

    def lock(step, kw):
        done.append(step)

    class AfterStep1:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival):
            return "done file" if done else None
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])],
                                 "--done", str(tmp_path / "done"), "--ready-file", str(ready),
                                 on_execute=lock, ending=AfterStep1)
    assert executed == [1] and rc == 0


class RankZeroOfTwo(OneRank):
    """Rank 0 of two; rank 1 agrees with everything, and reports ``peer`` at
    the end of the run."""

    def __init__(self, peer):
        super().__init__()
        self.size, self.peer = 2, peer

    def allgather(self, obj):
        return [obj, obj]

    def gather(self, obj, root=0):
        return [obj, self.peer]


@pytest.mark.parametrize("peer,field", [((True, "OSError: [Errno 28] disk full"), "step_log_error"),
                                        ((False, None), "finalized")])
def test_the_summary_covers_every_rank(tmp_path, monkeypatch, peer, field):
    """Rank 1 could not close its step log, or its finalize failed: rank 0's
    summary must not say complete."""
    import json
    monkeypatch.setattr(cli, "_mpi_op", lambda name: name)
    _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                  "--perf-dir", str(tmp_path / "perf"), comm=RankZeroOfTwo(peer))
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["complete"] is False, s
    if field == "step_log_error":
        assert s["step_log_error"] == {"1": peer[1]} and s["finalized"] is True
    else:
        assert s["finalized"] is False and "step_log_error" not in s


def test_a_file_counted_at_the_deadline_is_not_counted_again_when_it_vanishes(tmp_path, monkeypatch):
    """Never complete by the deadline (one failure), then gone before the
    run's last accounting: still one failure."""
    import json
    # --drain-timeout 0: the first pass is the deadline's; the file goes
    # between its scan and the run's last accounting
    _scripted_run(tmp_path, monkeypatch, [([], [1], [1])], "--replay", "--drain-timeout", "0",
                  "--perf-dir", str(tmp_path / "perf"))
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["failed"] == 1, s


def _summary(tmp_path):
    import json
    return json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())


def test_a_signal_counts_a_held_step_waiting_again_once(tmp_path, monkeypatch):
    """Replay holds step 2 behind step 1; a newer, incomplete step 2 is then
    waiting too when SIGTERM comes: two inputs, two failures."""
    import signal
    calls = []

    def scan():
        calls.append(1)
        if len(calls) == 1:
            return [2], [1]
        if len(calls) == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return [], [1, 2]
    rc, executed = _scripted_run(tmp_path, monkeypatch, [scan], "--replay",
                                 "--perf-dir", str(tmp_path / "perf"))
    assert executed == [] and _summary(tmp_path)["failed"] == 2


def test_a_file_complete_only_after_the_deadline_is_not_admitted(tmp_path, monkeypatch):
    """Step 2 runs past the drain's deadline; step 1 becomes ready after it:
    too late, as the deadline would have found it incomplete."""
    class Now:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival):
            return "done file"
    rc, executed = _scripted_run(
        tmp_path, monkeypatch, [([2], [1]), ([1], []), ([], [])],
        "--done", str(tmp_path / "done"), "--drain-timeout", "0.2", "--perf-dir",
        str(tmp_path / "perf"), ending=Now, on_execute=lambda s, kw: time.sleep(0.4))
    assert executed == [2] and rc == 1 and _summary(tmp_path)["failed"] == 1


def test_a_held_header_whose_piece_went_is_counted_once_at_the_deadline(tmp_path, monkeypatch):
    """Replay holds step 2; a piece of it goes. It fails then, once (the
    watcher keeps a header handed out as done while only a piece is
    missing), and step 1 fails at the deadline."""
    (tmp_path / "s_2.vti").write_text("header")
    monkeypatch.setattr(cli, "_generation", lambda it: "gone")
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([2], [1]), ([], [1])], "--replay",
                                 "--drain-timeout", "0.2", "--perf-dir", str(tmp_path / "perf"))
    assert executed == [] and _summary(tmp_path)["failed"] == 2


def test_no_rank_can_abort_before_the_summary_is_written(tmp_path, monkeypatch):
    """Rank 1 failed to finalize: it raises (and the job aborts) only after
    the barrier that follows rank 0's summary."""
    seen = []

    class Watching(RankZeroOfTwo):
        def Barrier(self):
            seen.append((tmp_path / "perf" / "inshimtu_timers" / "summary.json").exists())
    monkeypatch.setattr(cli, "_mpi_op", lambda name: name)
    _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                  "--perf-dir", str(tmp_path / "perf"), comm=Watching((False, None)))
    assert seen and seen[-1] is True


def test_a_blank_mpi_launcher_still_lets_the_end_to_end_tests_load(tmp_path):
    import subprocess
    import sys
    from conftest import ROOT
    env = dict(os.environ, INSHIMTU_MPIEXEC="  ")
    env.pop("PYTEST_ADDOPTS", None)          # the parent's selection (-k) is not the child's
    p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p",
                        "no:cacheprovider", os.path.join("tests", "test_end_to_end.py")],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


def test_a_step_log_error_does_not_replace_a_catalyst_failure(tmp_path, monkeypatch):
    """The CatalystFailed in flight is what main() must see (with several
    ranks it is the agreed one: every rank waits for rank 0's summary)."""
    from inshimtu2.catalyst_driver import CatalystFailed
    from inshimtu2.perf import PerfLog

    def fail(step, kw):
        raise CatalystFailed(f"step {step}: catalyst_execute failed")
    errors = [OSError(28, "disk full")]                 # once: then it is closed
    monkeypatch.setattr(PerfLog, "close_steps", lambda self: errors.pop() if errors else None)
    with pytest.raises(CatalystFailed):
        _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                      "--perf-dir", str(tmp_path / "perf"), on_execute=fail)
    s = _summary(tmp_path)
    assert s["complete"] is False and "disk full" in s["step_log_error"]["0"]


def test_replay_keeps_order_when_a_released_step_must_be_found_again(tmp_path, monkeypatch):
    """Steps 2 and 3 wait for step 1; when they are released, step 2 has been
    rewritten: step 3 must wait for its new generation, not run first."""
    real = cli._generation
    seen = []

    def step2_rewritten_once(it):
        if it.step == 2 and not seen:
            seen.append(1)
            return "changed"
        return real(it)
    monkeypatch.setattr(cli, "_generation", step2_rewritten_once)
    for st in (1, 2, 3):
        (tmp_path / f"s_{st}.vti").write_text("x")       # a deferred file must be there
    rc, executed = _scripted_run(tmp_path, monkeypatch,
                                 [([2, 3], [1]), ([1], []), ([2], []), ([], [])], "--replay")
    assert executed == [1, 2, 3] and rc == 0


def test_a_new_generation_of_a_held_step_after_the_deadline_is_late(tmp_path, monkeypatch):
    """Step 3 waits behind step 2; step 1 runs past the deadline; a new step 3
    then becomes ready: it passed readiness too late, so it does not run."""
    rc, executed = _scripted_run(
        tmp_path, monkeypatch, [([1, 3], [2]), ([3], [2]), ([], [2])], "--replay",
        "--drain-timeout", "0.2", "--perf-dir", str(tmp_path / "perf"),
        on_execute=lambda s, kw: time.sleep(0.4))
    assert executed == [1] and _summary(tmp_path)["failed"] == 2


def test_a_file_that_passed_readiness_after_the_deadline_is_late(tmp_path, monkeypatch):
    """The scan began before the deadline, but the file passed its check
    after it (a slow scan): too late."""
    class Now:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival):
            return "done file"
    rc, executed = _scripted_run(
        tmp_path, monkeypatch, [([], [1]), ([1], []), ([], [])], "--done", str(tmp_path / "done"),
        "--drain-timeout", "0.5", "--perf-dir", str(tmp_path / "perf"), ending=Now,
        ready_at=lambda s: time.time() + 10)
    assert executed == [] and rc == 1 and _summary(tmp_path)["failed"] == 1


def test_replay_counts_a_held_step_whose_replacement_vanished_once(tmp_path, monkeypatch):
    """Step 2 is held for step 1; an incomplete replacement of its file
    appears, then disappears: one failure, not a second one when the held
    hand-off is released."""
    rc, executed = _scripted_run(
        tmp_path, monkeypatch, [([2], [1]), ([], [1, 2]), ([], [1], [2]), ([1], [])],
        "--replay", "--perf-dir", str(tmp_path / "perf"))
    assert executed == [1] and rc == 1 and _summary(tmp_path)["failed"] == 1


class SignalOnRankOne(RankZeroOfTwo):
    """Rank 1 gets a SIGTERM once the files are found; rank 0 does not."""

    def __init__(self):
        super().__init__((True, None))
        self.asked = 0

    def allgather(self, obj):
        if obj is not None:
            return [obj, obj]
        self.asked += 1                      # the pass start, then before each step
        return [None, "SIGTERM" if self.asked > 1 else None]


def test_a_signal_on_any_rank_stops_every_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_mpi_op", lambda name: name)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])], "--replay",
                                 comm=SignalOnRankOne())
    assert executed == [] and rc == 1


def test_a_signal_during_finalize_still_gets_its_summary(tmp_path, monkeypatch):
    """Inshimtu's handler stays until the summary is written."""
    import json
    import signal
    got = []
    old = signal.signal(signal.SIGTERM, lambda s, f: got.append(s))
    try:
        rc, _ = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                              "--perf-dir", str(tmp_path / "perf"),
                              finalize=lambda: os.kill(os.getpid(), signal.SIGTERM))
    finally:
        signal.signal(signal.SIGTERM, old)
    assert got == []
    assert json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())


def test_every_n_picks_a_handed_back_step_once(tmp_path, monkeypatch):
    """every:2 picks steps 1 and 3; step 1 is rewritten during its read, so
    step 3 waits for it. The policy must not count either of them again."""
    for st in range(1, 5):
        (tmp_path / f"s_{st}.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2, 3, 4], []), ([1], []), ([], [])],
                                 "--replay", "--policy", "every:2", read=read)
    assert executed == [1, 3] and rc == 0


def test_a_held_file_that_is_gone_takes_no_policy_pick(tmp_path, monkeypatch):
    """--policy latest: step 3 waits behind step 1 and is removed meanwhile;
    step 1, which is there, must run (not be skipped for the missing one)."""
    for st in (1, 3):
        (tmp_path / f"s_{st}.vti").write_text("x")
    _with_stats(monkeypatch)

    def remove_3():
        os.remove(tmp_path / "s_3.vti")
        return [1], []
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([3], [1]), remove_3, ([], [])],
                                 "--replay", "--policy", "latest")
    assert executed == [1] and rc == 1


def test_a_rewrite_rejected_at_the_deadline_is_not_read_again(tmp_path, monkeypatch):
    """Its new generation is handed out once more: it is not read again (it
    was counted as failed)."""
    (tmp_path / "s_1.vti").write_text("old")
    slow = _rewrite_once(tmp_path, monkeypatch, "during the read")
    reads = []

    def read(path, rank=0, size=1):
        reads.append(path)
        time.sleep(0.4)                                   # the deadline passes meanwhile
        return slow(path, rank, size)
    # step 2 never completes: the drain goes on to its deadline
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], [2]), ([1], [2]), ([], [2])],
                                 "--replay", "--drain-timeout", "0.1", read=read)
    assert len(reads) == 1 and executed == [] and rc == 1
    assert (tmp_path / "s_1.vti").exists()


def test_the_step_catalyst_fails_on_is_counted_failed(tmp_path, monkeypatch):
    """Catalyst fails on step 1 of 2: the run ends; the summary counts step 1
    failed (step 2 was never tried, and is not counted)."""
    from inshimtu2.catalyst_driver import CatalystFailed

    def fail(step, kw):
        raise CatalystFailed(f"step {step}: catalyst_execute failed")
    with pytest.raises(CatalystFailed):
        _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])], "--replay",
                      "--perf-dir", str(tmp_path / "perf"), on_execute=fail)
    s = _summary(tmp_path)
    assert s["failed"] == 1 and s["processed"] == 0 and s["complete"] is False, s


def test_a_summary_error_does_not_replace_a_catalyst_failure(tmp_path, monkeypatch, capsys):
    from inshimtu2.catalyst_driver import CatalystFailed
    from inshimtu2.perf import PerfLog

    def fail(step, kw):
        raise CatalystFailed(f"step {step}: catalyst_execute failed")

    def broken(self, **kw):
        raise IsADirectoryError(21, "Is a directory", "summary.json.tmp")
    monkeypatch.setattr(PerfLog, "summary", broken)
    with pytest.raises(CatalystFailed):
        _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                      "--perf-dir", str(tmp_path / "perf"), on_execute=fail)
    assert "cannot write the timing summary" in capsys.readouterr().err


def test_no_skip_fails_a_run_with_a_skip_even_without_the_terminal_reporter(tmp_path):
    import shutil
    import subprocess
    import sys
    from conftest import ROOT
    shutil.copy(os.path.join(ROOT, "tests", "conftest.py"), tmp_path / "conftest.py")
    (tmp_path / "test_s.py").write_text("import pytest\n\n\ndef test_s():\n    pytest.skip('x')\n")
    env = dict(os.environ, INSHIMTU_TESTS_NO_SKIP="1")
    env.pop("PYTEST_ADDOPTS", None)
    p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "no:terminal",
                        "test_s.py"], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 1 and "not allowed here" in p.stdout, p.stdout + p.stderr


def test_replay_of_a_missing_directory_is_an_error_not_an_empty_success(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    with pytest.raises(SystemExit, match="nothing to replay"):
        cli.main(["--watch", str(tmp_path / "typo"), "--pattern", "x", "--script", __file__,
                  "--quiet", "--replay"])
    assert not (tmp_path / "typo").exists()


def test_a_malformed_slurm_job_is_refused_up_front(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/bin/true")
    with pytest.raises(SystemExit):
        parse_args(["--watch", str(tmp_path), "--pattern", "x", "--script", __file__,
                    "--slurm-job", "l23"])


def test_a_pid_not_running_ends_the_run_with_its_message(tmp_path, monkeypatch):
    import subprocess
    import sys
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    with pytest.raises(SystemExit, match="no such process"):
        cli.main(["--watch", str(tmp_path), "--pattern", "x", "--script", __file__,
                  "--quiet", "--pid", str(p.pid)])


def test_the_drain_line_goes_to_the_ready_file_published_not_one_put_there_since(tmp_path,
                                                                               monkeypatch):
    """The ready file is published whole (renamed into place) and the stop
    line is added to that file: one another process put under the name
    later is not written to."""
    ready = tmp_path / "ready"
    seen = {}

    def swap(step, kw):
        seen["published"] = ready.read_text()
        os.rename(ready, tmp_path / "ours")
        ready.write_text("someone else's\n")

    done = []

    def mark(step, kw):
        swap(step, kw)
        done.append(step)

    class AfterStep1:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival):
            return "done file" if done else None
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])],
                                 "--done", str(tmp_path / "done"), "--ready-file", str(ready),
                                 on_execute=mark, ending=AfterStep1)
    assert rc == 0 and seen["published"] == f"{os.getpid()}\n"
    assert ready.read_text() == "someone else's\n"
    assert (tmp_path / "ours").read_text().endswith("stopping: done file\n")
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".inshimtu-ready-")]
