"""Every input ends exactly once, also when a file is replaced or removed
between the scan and the schedule's decisions (at the drain's deadline, or
while replay releases held steps). Real Watcher and Schedule code
in-process; Catalyst and the reader are replaced."""
import os
import signal

import pytest

from inshimtu2 import cli
from inshimtu2.watch import Watcher

XML = '<?xml version="1.0"?>\n<VTKFile type="ImageData"><ImageData></ImageData></VTKFile>\n'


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


def _run(monkeypatch, watcher_cls, args, on_execute=None, on_read=None):
    """cli.main with the given Watcher class; returns (rc, schedule, executed)."""
    box, executed = {}, []

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, step, t, data, **kw):
            executed.append(step)
            if on_execute:
                on_execute(step)
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            pass

    class Sched(cli.Schedule):
        def __init__(self, **kw):
            super().__init__(record=True, **kw)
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


# -- 1. a step counted twice: rewritten between the scan and waiting() at the deadline


def test_a_step_rewritten_right_after_its_hand_off_at_the_drain_deadline_fails_once(
        tmp_path, monkeypatch):
    """Live run, --done with --drain-timeout 0. s_1.vti is handed out in the
    pass that sees the done file; the simulation replaces it before the
    schedule lists the waiting files (the rest of a long scan, say). The
    schedule counts it failed ("never became complete"), and the batch, which
    still holds its old hand-off, counts it failed again ("rewritten ...
    after the drain deadline"): one input, two outcomes."""
    w_dir = tmp_path / "w"
    w_dir.mkdir()
    done = tmp_path / "done"
    s1 = w_dir / "s_1.vti"
    state = {"scans": 0, "handed": False, "rewritten": False}

    class W(Watcher):
        def scan(self, force=False):
            state["scans"] += 1
            if state["scans"] == 1:
                _write(s1)
            if state["scans"] == 2:
                done.write_text("")              # the stop condition, seen in this pass
            items = super().scan(force=force)
            state["handed"] = state["handed"] or bool(items)
            return items

        def waiting(self):
            if state["handed"] and not state["rewritten"]:
                state["rewritten"] = True
                _replace(s1)                     # a new generation, right after the hand-off
            return super().waiting()

    rc, sched, executed = _run(monkeypatch, W, [
        "--watch", str(w_dir), "--pattern", r"s_(\d+)\.vti", "--done", str(done),
        "--drain-timeout", "0"])
    assert state["rewritten"]
    outcomes = [o for o in sched.outcomes if o[1] == str(s1)]
    assert len(outcomes) == 1 and outcomes[0][0] == "failed", outcomes


def test_replay_a_step_rewritten_while_steps_are_released_at_the_deadline_fails_once(
        tmp_path, monkeypatch):
    """The same in replay (its drain begins at once): the file is replaced
    after the scan handed it out, while the schedule asks for the waiting
    steps."""
    s1 = tmp_path / "s_1.vti"
    _write(s1)
    state = {"rewritten": False}

    class W(Watcher):
        def waiting_steps(self):
            if not state["rewritten"]:
                state["rewritten"] = True
                _replace(s1)
            return super().waiting_steps()

    rc, sched, executed = _run(monkeypatch, W, [
        "--watch", str(tmp_path), "--pattern", r"s_(\d+)\.vti", "--replay",
        "--drain-timeout", "0"])
    assert state["rewritten"] and executed == []      # (the replacement came, and was not run)
    outcomes = [o for o in sched.outcomes if o[1] == str(s1)]
    assert len(outcomes) == 1 and outcomes[0][0] == "failed", outcomes


# -- 2. a step counted twice: a held step "gone" in _release, then lost() as vanished

CUT = '<?xml version="1.0"?>\n<VTKFile type="ImageData"><ImageData>'


def test_replay_a_held_step_whose_new_generation_goes_fails_once(tmp_path, monkeypatch):
    """Replay. s_2 is handed out and held behind s_1 (incomplete). s_2 is then
    replaced by an incomplete file, which the next scan finds (pending), and
    removed before the schedule asks for the waiting steps. _release finds
    the held hand-off gone (failed, once), and lost() then reports the
    pending name as vanished (failed again): one input, two outcomes."""
    s1, s2 = tmp_path / "s_1.vti", tmp_path / "s_2.vti"
    _write(s1, CUT)
    _write(s2)
    state = {"scans": 0, "removed": False}

    class W(Watcher):
        def scan(self, force=False):
            state["scans"] += 1
            if state["scans"] == 2:
                _write(s1)                       # step 1 completes
                _replace(s2, CUT)                # step 2 replaced, not complete yet
            return super().scan(force=force)

        def waiting_steps(self):
            if state["scans"] == 2 and not state["removed"]:
                state["removed"] = True
                os.remove(s2)                    # ... and gone again
            return super().waiting_steps()

    rc, sched, executed = _run(monkeypatch, W, [
        "--watch", str(tmp_path), "--pattern", r"s_(\d+)\.vti", "--replay",
        "--drain-timeout", "5"])
    assert state["removed"] and executed == [1]
    outcomes = [o for o in sched.outcomes if o[1] == str(s2)]
    assert len(outcomes) == 1, outcomes
