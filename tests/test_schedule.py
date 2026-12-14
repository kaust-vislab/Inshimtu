"""Schedule: rank 0's decisions and counts, driven without a directory."""
import pytest

from inshimtu2.schedule import Policy, Schedule
from inshimtu2.watch import Item


def _pass(s, t, *, ready=(), waiting=(), signal=None):
    return s.plan(now=lambda: t, signal=signal, scan=lambda: list(ready),
                  waiting=lambda: list(waiting), waiting_steps=lambda: [2] if waiting else [],
                  last_discovery=lambda: None, ending=lambda last: None,
                  generation=lambda it: "same", exists=lambda p: True, vanished=lambda: [])


def test_a_step_stopped_by_a_signal_is_counted_once():
    """Found by the property test: the signal stops the batch before s_2,
    which is then rewritten (incomplete): one failure, not two."""
    s = Schedule(replay=True, policy=Policy("all", 1), drain_timeout=5, report=lambda m: None, record=True)
    s1, s2 = Item(path="w/s_1.vti", step=1), Item(path="w/s_2.vti", step=2)
    p = _pass(s, 0, ready=[s1, s2])
    assert p.items == [s1, s2]
    s.consumed(s1)
    s.halted(p.items)                        # the signal came before s_1 ran
    p = _pass(s, 1, waiting=["w/s_2.vti"], signal="SIGTERM")
    assert p.finished
    assert sorted(path for _k, path, _w in s.outcomes) == ["w/s_1.vti", "w/s_2.vti"]
    assert s.failed == 2


def test_latest_picks_among_the_files_still_there():
    """Step 2 is gone before the pick: "latest" runs step 1, not nothing."""
    s = Schedule(replay=False, policy=Policy("latest", 1), drain_timeout=5, report=lambda m: None, record=True)
    s1, s2 = Item(path="w/s_1.vti", step=1), Item(path="w/s_2.vti", step=2)
    p = s.plan(now=lambda: 0, signal=None, scan=lambda: [s1, s2], waiting=lambda: [],
               waiting_steps=lambda: [], last_discovery=lambda: None, ending=lambda last: None,
               generation=lambda it: "gone" if it.step == 2 else "same",
               exists=lambda p: True, vanished=lambda: [])
    assert p.items == [s1] and p.skip == []
    assert s.failed == 1


def test_replay_a_step_rewritten_since_the_scan_holds_the_later_ones():
    """--replay --policy every:2: steps 1 and 2 are ready; step 1 is
    rewritten before the plan. Step 2 must not take step 1's pick (step 1
    would then be skipped when found again): it waits for step 1."""
    s = Schedule(replay=True, policy=Policy("every", 2), drain_timeout=5, report=lambda m: None, record=True)
    s1, s2 = Item(path="w/s_1.vti", step=1), Item(path="w/s_2.vti", step=2)
    p = s.plan(now=lambda: 0, signal=None, scan=lambda: [s1, s2], waiting=lambda: [],
               waiting_steps=lambda: [], last_discovery=lambda: None, ending=lambda last: None,
               generation=lambda it: "changed" if it.step == 1 else "same",
               exists=lambda p: True, vanished=lambda: [])
    assert p.items == [] and p.skip == []
    assert "w/s_1.vti" in s.deferred and [h.step for h in s.held] == [2]
    s1b = Item(path="w/s_1.vti", step=1)                 # found again
    p = s.plan(now=lambda: 1, signal=None, scan=lambda: [s1b], waiting=lambda: [],
               waiting_steps=lambda: [], last_discovery=lambda: None, ending=lambda last: None,
               generation=lambda it: "same", exists=lambda p: True, vanished=lambda: [])
    assert [it.step for it in p.items] == [1] and [it.step for it in p.skip] == [2]


def test_idle_counts_from_discovery_not_hand_off():
    """--idle 10: found at t=100, handed out at t=108 (settling): the run
    may end at t=110, not t=118."""
    s = Schedule(replay=False, policy=Policy("all", 1), drain_timeout=5, report=lambda m: None, record=True)
    s1 = Item(path="w/s_1.vti", step=1)
    seen = []
    s.plan(now=lambda: 108, signal=None, scan=lambda: [s1], waiting=lambda: [],
           waiting_steps=lambda: [], last_discovery=lambda: 100.0,
           ending=lambda last: seen.append(last), generation=lambda it: "same",
           exists=lambda p: True, vanished=lambda: [])
    assert s.last_arrival == 100.0 and seen == [100.0]


def test_replay_a_rewrite_after_the_release_does_not_let_a_later_step_take_its_pick():
    """--replay --policy every:2: step 1 passes the release check, then is
    rewritten. Replay checks once (in the release): step 1 keeps its pick and
    step 2 is the skipped one (a rewrite after it is found at the read)."""
    s = Schedule(replay=True, policy=Policy("every", 2), drain_timeout=5, report=lambda m: None, record=True)
    s1, s2 = Item(path="w/s_1.vti", step=1), Item(path="w/s_2.vti", step=2)
    calls = {"n": 0}

    def generation(it):
        if it.step == 1:
            calls["n"] += 1
            return "same" if calls["n"] == 1 else "changed"
        return "same"
    p = s.plan(now=lambda: 0, signal=None, scan=lambda: [s1, s2], waiting=lambda: [],
               waiting_steps=lambda: [], last_discovery=lambda: None, ending=lambda last: None,
               generation=generation, exists=lambda p: True, vanished=lambda: [])
    assert [it.step for it in p.items] == [1] and [it.step for it in p.skip] == [2]


def test_a_hand_off_rewritten_and_waiting_at_the_deadline_has_one_outcome():
    """Live drain: s_1 is handed out at the deadline (complete before it),
    but rewritten since and waiting again: it fails once and is not also run."""
    s = Schedule(replay=False, policy=Policy("all", 1), drain_timeout=5, report=lambda m: None, record=True)
    _pass(s, 0)                                   # (no stop yet)
    s.reason, s.drain_until = "done file", 5.0
    s1 = Item(path="w/s_1.vti", step=1, complete_at=1.0, ready_at=6.0)
    p = s.plan(now=lambda: 6.0, signal=None, scan=lambda: [s1], waiting=lambda: ["w/s_1.vti"],
               waiting_steps=lambda: [1], last_discovery=lambda: None, ending=lambda last: None,
               generation=lambda it: "same", exists=lambda p: True, vanished=lambda: [])
    assert p.finished and p.items == []
    assert [o[0] for o in s.outcomes] == ["failed"]


def test_a_deferred_file_waiting_when_the_drain_ends_is_counted():
    """--policy latest found s_1 rewritten (deferred); when the drain ends,
    s_1 is waiting again but was never counted: it fails once."""
    s = Schedule(replay=False, policy=Policy("latest", 1), drain_timeout=5, report=lambda m: None, record=True)
    s.reason, s.drain_until = "done file", 5.0
    s.deferred["w/s_1.vti"] = 1
    calls = {"n": 0}

    def waiting():
        calls["n"] += 1
        return [] if calls["n"] == 1 else ["w/s_1.vti"]
    p = s.plan(now=lambda: 1.0, signal=None, scan=lambda: [], waiting=waiting,
               waiting_steps=lambda: [], last_discovery=lambda: None, ending=lambda last: None,
               generation=lambda it: "same", exists=lambda p: True, vanished=lambda: [])
    assert not p.finished                    # (it is to be found again: the drain waits)
    calls["n"] = 0
    p = s.plan(now=lambda: 6.0, signal=None, scan=lambda: [], waiting=waiting,
               waiting_steps=lambda: [], last_discovery=lambda: None, ending=lambda last: None,
               generation=lambda it: "same", exists=lambda p: True, vanished=lambda: [])
    assert p.finished and s.failed == 1 and not s.deferred


@pytest.mark.parametrize("settle", [0.0, 0.3])
def test_a_file_published_just_before_the_producer_exits_is_processed(tmp_path, settle):
    """The producer writes its last file after the scan listed the directory,
    then exits; the end is seen in the same pass. The drain lists the
    directory again after the end (waiting()): the file is found, waited
    for and run, not lost to a clean drain."""
    import os
    import time
    from inshimtu2.watch import Watcher
    w = Watcher(str(tmp_path), r"f(\d+)\.vti", settle=settle)
    s = Schedule(replay=False, policy=Policy("all", 1), drain_timeout=5, record=True)
    last = tmp_path / "f9.vti"

    def ending(last_arrival):
        if not last.exists():
            last.write_text('<VTKFile type="ImageData"></VTKFile>\n')
        return "process 1 exited"
    got = []
    for _ in range(40):
        p = s.plan(now=time.time, signal=None, scan=w.scan, waiting=w.waiting,
                   waiting_steps=w.waiting_steps, last_discovery=lambda: w.last_discovery,
                   ending=ending, generation=lambda it: "same", exists=os.path.isfile,
                   vanished=w.vanished)
        got += [os.path.basename(it.path) for it in p.items]
        for it in p.items:
            s.done(it)
        if p.finished:
            break
        time.sleep(0.05)
    assert got == ["f9.vti"] and s.failed == 0
