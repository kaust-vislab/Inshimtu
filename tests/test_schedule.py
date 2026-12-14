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
