"""Schedule: rank 0's decisions and counts, driven without a directory."""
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
    s = Schedule(replay=True, policy=Policy("all", 1), drain_timeout=5, report=lambda m: None)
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
    s = Schedule(replay=False, policy=Policy("latest", 1), drain_timeout=5, report=lambda m: None)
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
    s = Schedule(replay=True, policy=Policy("every", 2), drain_timeout=5, report=lambda m: None)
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
    s = Schedule(replay=False, policy=Policy("all", 1), drain_timeout=5, report=lambda m: None)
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
    s = Schedule(replay=True, policy=Policy("every", 2), drain_timeout=5, report=lambda m: None)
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
