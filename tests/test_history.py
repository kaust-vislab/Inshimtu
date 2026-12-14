"""Inputs with a history: a name that vanished before, an input that failed
and is a piece of another step, files there before the watch started. Real
Watcher, Schedule and deletion code in-process; Catalyst and the reader are
replaced (as in test_counted_once.py)."""
import json
import os
import signal
import stat
import time

import pytest

from inshimtu2 import cli, watch
from inshimtu2.watch import Watcher

XML = '<?xml version="1.0"?>\n<VTKFile type="ImageData"><ImageData></ImageData></VTKFile>\n'
CUT = '<?xml version="1.0"?>\n<VTKFile type="ImageData"><ImageData>'


@pytest.fixture(autouse=True)
def _a_sigterm_never_ends_pytest():
    old = signal.signal(signal.SIGTERM, lambda signum, frame: None)
    yield
    signal.signal(signal.SIGTERM, old)


class _Data:
    def IsA(self, name):
        return False

    def GetFieldData(self):
        return None


def _write(path, text=XML):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _replace(path, text=XML + " "):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _header(pieces):
    return ('<?xml version="1.0"?>\n<VTKFile type="PImageData"><PImageData>'
            + "".join(f'<Piece Source="{p}"/>' for p in pieces)
            + "</PImageData></VTKFile>\n")


def _run(monkeypatch, watcher_cls, args, on_read=None):
    """cli.main with the given Watcher class; returns (rc, schedule, executed)."""
    box, executed = {}, []

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, step, t, data, **kw):
            executed.append(step)
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            pass

    class Sched(cli.Schedule):
        def __init__(self, **kw):
            super().__init__(**kw)
            box["s"] = self

    def read(path, rank=0, size=1):
        if on_read:
            on_read(path)
        return _Data()

    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", Driver)
    monkeypatch.setattr(cli, "Watcher", watcher_cls)
    monkeypatch.setattr(cli, "Schedule", Sched)
    monkeypatch.setattr(cli, "read", read)
    rc = cli.main(args + ["--script", __file__, "--poll", "0.01", "--quiet"])
    return rc, box["s"], executed


# -- an earlier vanish under the name does not cover a later input -----------


def test_a_rewritten_hand_off_that_disappears_counts_even_after_an_earlier_vanish(
        tmp_path, monkeypatch):
    """s_1.vti is first written incomplete and removed (gen A: found, vanished,
    counted failed). Later a complete s_1.vti appears (gen B, a new input: the
    name's outcome was given), is handed out, and is replaced before it is
    read (deferred, to be found again); then it is removed before the next
    scan. Schedule.lost() counts the deferred path with
    ``vanished_found[path]`` -- gen A's stale number -- which the failure
    counted for gen A covers: gen B ends with no outcome at all."""
    w_dir = tmp_path / "w"
    w_dir.mkdir()
    done = tmp_path / "done"
    s1 = w_dir / "s_1.vti"
    state = {"scans": 0}

    class W(Watcher):
        def scan(self, force=False):
            state["scans"] += 1
            n = state["scans"]
            if n == 1:
                _write(s1, CUT)                  # gen A, never completes
            elif n == 2:
                os.remove(s1)                    # ... and goes (counted next pass)
            elif n == 3:
                _write(s1)                       # gen B: a new input
            elif n == 5:
                os.remove(s1)                    # its replacement goes before a scan
            elif n == 8:
                done.write_text("")
            items = super().scan(force=force)
            if any(it.path == str(s1) for it in items):
                state["handed"] = True
                _replace(s1)                     # replaced right after the hand-off
            return items

    rc, sched, executed = _run(monkeypatch, W, [
        "--watch", str(w_dir), "--pattern", r"s_(\d+)\.vti", "--done", str(done),
        "--drain-timeout", "0"])
    assert state.get("handed") and executed == []
    outcomes = [o for o in sched.outcomes if o[1] == str(s1)]
    # gen A (vanished) and gen B (handed out, rewritten, gone): two inputs
    assert len(outcomes) == 2, outcomes


# -- --delete keeps an input that was not processed, as a piece too ---------


def test_delete_keeps_a_piece_that_is_an_input_failed_for_the_deadline(tmp_path, monkeypatch):
    """--pattern takes both the header h_1.pvti and its piece p_2.vti. The
    drain has begun (done file) and p_9.vti keeps it open. In the next scan
    h_1 passes readiness before the deadline and p_2 after it (a scan that
    crosses the deadline), p_2 as a file the watcher saw complete only then.
    p_2 is counted failed ("became complete after the drain's deadline: not
    processed"); h_1's cleanup must not delete it: README Deleting says a
    piece that is itself an input not processed is kept. One clock, the
    test's, for the run and the watcher: a pause of the machine changes
    nothing."""
    w_dir = tmp_path / "w"
    w_dir.mkdir()
    done = tmp_path / "done"
    h1, p2, p9 = w_dir / "h_1.pvti", w_dir / "p_2.vti", w_dir / "p_9.vti"
    state = {"scans": 0}

    class Clock:
        t = 1000.0

        def time(self):
            return self.t

        def sleep(self, s):
            self.t += s
    clock = Clock()
    monkeypatch.setattr(cli, "time", clock)

    class W(Watcher):
        def __init__(self, *a, **kw):
            super().__init__(*a, **dict(kw, clock=clock.time))

        def scan(self, force=False):
            state["scans"] += 1
            if state["scans"] == 1:
                _write(p2)
                _write(h1, _header(["p_2.vti"]))
                _write(p9, CUT)                  # never completes: the drain stays open
                done.write_text("")
            items = super().scan(force=force)
            for it in items:
                if state["scans"] == 2 and it.path == str(p2):
                    it.complete_at = it.ready_at     # seen complete only in this scan
            return items

        def _is_ready(self, path, step, now):
            if state["scans"] == 2 and path == str(p2):
                clock.t += 0.6                   # h_1 passed; the deadline passes now
            return super()._is_ready(path, step, now)

    rc, sched, executed = _run(monkeypatch, W, [
        "--watch", str(w_dir), "--pattern", r"[hp]_(?P<step>\d+)\.p?vti", "--done", str(done),
        "--drain-timeout", "0.3", "--delete", "--poll", "0.01"])
    assert executed == [1]                       # h_1 was visualized
    p2_out = [o for o in sched.outcomes if o[1] == str(p2)]
    assert [o[0] for o in p2_out] == ["failed"], p2_out    # p_2, as an input: not processed
    assert p2.exists(), "an input counted as not processed was deleted (as h_1's piece)"


# -- files there at the start are not arrivals --------------------------------


@pytest.fixture
def fake_slurm(tmp_path, monkeypatch):
    """squeue: the job 123 is RUNNING, its step 123.4 is not listed (not
    started yet); sacct: does not know the step yet."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text(
        "#!/bin/sh\nfor a in \"$@\"; do case \"$a\" in --steps=*) exit 0;; esac; done\n"
        "echo RUNNING\n")
    (bin_dir / "sacct").write_text("#!/bin/sh\nexit 0\n")
    for exe in ("squeue", "sacct"):
        p = bin_dir / exe
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")


def test_slurm_step_not_started_is_waited_for_with_existing_files(tmp_path, monkeypatch,
                                                                    fake_slurm):
    """A batch script starts Inshimtu with --existing --slurm-job JOB.STEP and
    then the simulation (the step). Files from an earlier segment are there.
    README: "A step not started yet is waited for". The existing files count
    as "files arrived", so the step is taken as gone at the first check, and
    the run stops before the simulation has started."""
    w_dir = tmp_path / "w"
    w_dir.mkdir()
    _write(w_dir / "s_1.vti")                    # an earlier segment's output
    done = tmp_path / "done"
    state = {"scans": 0}

    class W(Watcher):
        def scan(self, force=False):
            state["scans"] += 1
            if state["scans"] == 5:
                done.write_text("")              # (only so the test ends when fixed)
            return super().scan(force=force)

    rc, sched, executed = _run(monkeypatch, W, [
        "--watch", str(w_dir), "--pattern", r"s_(\d+)\.vti", "--existing",
        "--slurm-job", "123.4", "--done", str(done), "--drain-timeout", "5"])
    assert sched.reason.startswith("done file"), sched.reason
    assert executed == [1]


# -- a long batch at the stop does not make finished files late ---------------

_XML = '<?xml version="1.0"?>\n<VTKFile type="ImageData"><ImageData></ImageData></VTKFile>\n'


class _Data:
    def IsA(self, name):
        return False

    def GetFieldData(self):
        return None


def test_complete_file_written_before_done_is_processed(tmp_path, monkeypatch):
    """A file written completely before the stop, handed out only after a
    batch longer than --drain-timeout: processed, not "too late"."""
    w = tmp_path / "w"
    w.mkdir()
    done = tmp_path / "done.flag"
    executed = []

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, step, t, data, **kw):
            executed.append(step)
            time.sleep(0.4)                  # Catalyst slower than the simulation
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            pass

    scans = {"n": 0}
    real_scan = watch.Watcher.scan

    def scan(self, **kw):
        scans["n"] += 1
        if scans["n"] == 1:
            (w / "s_1.vti").write_text(_XML)
            (w / "s_2.vti").write_text(_XML)
        elif scans["n"] == 2:
            # the simulation's last step, complete, then it ends
            (w / "s_3.vti").write_text(_XML)
            done.write_text("x")
        return real_scan(self, **kw)

    monkeypatch.setattr(watch.Watcher, "scan", scan)
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", Driver)
    monkeypatch.setattr(cli, "read", lambda path, rank=0, size=1: _Data())
    perf = tmp_path / "perf"
    rc = cli.main(["--watch", str(w), "--pattern", r"s_(\d+)\.vti", "--script", __file__,
                   "--poll", "0.02", "--done", str(done), "--drain-timeout", "0.5",
                   "--perf-dir", str(perf)])
    summ = json.load(open(perf / "inshimtu_timers" / "summary.json"))
    # s_3 was complete before done.flag appeared: it must be processed
    assert executed == [1, 2, 3], (executed, summ)
    assert rc == 0, summ


# -- an input no scan has found yet is not deleted as a piece -----------------


def test_a_piece_that_is_an_input_not_found_yet_is_kept(tmp_path, monkeypatch):
    """--pattern takes the header h_1.pvti and its piece p_2.vti. The first
    scan listed the directory before p_2 was there; h_1 then passed (p_2 was
    complete by its check). h_1's cleanup must keep p_2: no scan has found
    it as an input yet, and the next one does."""
    w_dir = tmp_path / "w"
    w_dir.mkdir()
    h1, p2 = w_dir / "h_1.pvti", w_dir / "p_2.vti"
    _write(p2)
    _write(h1, _header(["p_2.vti"]))
    state = {"lists": 0}

    class W(Watcher):
        def _candidates(self, recursive=None):
            state["lists"] += 1
            for path, name in super()._candidates(recursive):
                if state["lists"] <= 2 and name == "p_2.vti":
                    continue                     # not there yet when listed
                yield path, name

    rc, sched, executed = _run(monkeypatch, W, [
        "--watch", str(w_dir), "--pattern", r"[hp]_(?P<step>\d+)\.p?vti", "--existing",
        "--replay", "--delete"])
    assert executed == [1, 2], (executed, sched.outcomes)


def test_a_nested_header_another_step_names_keeps_its_pieces(tmp_path, monkeypatch):
    """step-1.vtm and step-2.vtm both name mesh.pvti (a static mesh block),
    which names m0.vti; step 2 also waits for b2.vti, never written. Step 1's
    cleanup keeps mesh.pvti (step 2 names it), and so m0.vti: mesh.pvti,
    kept, still names it."""
    w_dir = tmp_path / "w"
    w_dir.mkdir()

    def vtm(*files):
        return ('<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>'
                + "".join(f'<DataSet index="{i}" file="{f}"/>' for i, f in enumerate(files))
                + "</vtkMultiBlockDataSet></VTKFile>\n")
    _write(w_dir / "m0.vti")
    _write(w_dir / "mesh.pvti", _header(["m0.vti"]))
    _write(w_dir / "step-1.vtm", vtm("mesh.pvti"))
    _write(w_dir / "step-2.vtm", vtm("mesh.pvti", "b2.vti"))
    rc, sched, executed = _run(monkeypatch, Watcher, [
        "--watch", str(w_dir), "--pattern", r"step-(?P<step>\d+)\.vtm", "--existing",
        "--replay", "--delete", "--drain-timeout", "0.2"])
    assert executed == [1]
    assert not (w_dir / "step-1.vtm").exists()
    assert (w_dir / "mesh.pvti").exists() and (w_dir / "m0.vti").exists()


def test_a_skipped_input_that_a_picked_header_names_stays_while_a_later_pick_fails(
        tmp_path, monkeypatch):
    """--policy every:2 --delete: steps h_1.pvti (naming p_2.vti), p_2.vti and
    s_3.vti; steps 1 and 3 are picked, 2 skipped. Step 1's cleanup must not
    delete p_2.vti as its piece: step 3, picked over it, then fails, and a
    skipped file goes only once the steps picked over it ran."""
    w_dir = tmp_path / "w"
    w_dir.mkdir()
    _write(w_dir / "p_2.vti")
    _write(w_dir / "h_1.pvti", _header(["p_2.vti"]))
    _write(w_dir / "s_3.vti")

    def on_read(path):
        if path.endswith("s_3.vti"):
            raise OSError("cannot read s_3.vti")
    rc, sched, executed = _run(monkeypatch, Watcher, [
        "--watch", str(w_dir), "--pattern", r"[hps]_(?P<step>\d+)\.p?vti", "--existing",
        "--replay", "--policy", "every:2", "--delete"], on_read=on_read)
    assert executed == [1], (executed, sched.outcomes)
    assert (w_dir / "p_2.vti").exists()
