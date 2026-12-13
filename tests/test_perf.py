"""Timing logs."""
import json

from inshimtu2.perf import PerfLog


def test_logs_of_ranks_an_earlier_run_had_are_removed(tmp_path):
    steps = tmp_path / "inshimtu_timers" / "steps"
    steps.mkdir(parents=True)
    (steps / "rank_00001.jsonl").write_text('{"old": 1}\n')
    (steps / "rank_00003.jsonl").write_text('{"old": 1}\n')
    log = PerfLog(str(tmp_path), rank=0)
    log.metadata(ranks=2)
    log.step(step=1)
    log.summary(processed=1)
    assert sorted(p.name for p in steps.iterdir()) == ["rank_00000.jsonl", "rank_00001.jsonl"]
    log1 = PerfLog(str(tmp_path), rank=1)                    # rank 1 of this run: its own log
    log1.summary(processed=99)                               # must not write the summary
    assert json.loads((tmp_path / "inshimtu_timers" / "summary.json").read_text())["processed"] == 1



def test_an_earlier_summary_does_not_survive_a_new_start(tmp_path):
    """A run that fails before its summary must not leave the last run's one
    beside its own (truncated) step logs."""
    timers = tmp_path / "inshimtu_timers"
    timers.mkdir()
    (timers / "summary.json").write_text('{"processed": 7}')
    PerfLog(str(tmp_path), rank=1)                           # other ranks leave it to rank 0
    assert (timers / "summary.json").exists()
    PerfLog(str(tmp_path), rank=0)
    assert not (timers / "summary.json").exists()



def test_a_new_start_leaves_nothing_of_an_earlier_larger_run(tmp_path):
    timers = tmp_path / "inshimtu_timers"
    steps = timers / "steps"
    steps.mkdir(parents=True)
    (timers / "metadata.json").write_text('{"ranks": 2}')
    (steps / "rank_00001.jsonl").write_text('{"old": 1}\n')
    PerfLog(str(tmp_path), rank=0, size=1)                  # before anything can fail
    assert not (timers / "metadata.json").exists()
    assert sorted(p.name for p in steps.iterdir()) == ["rank_00000.jsonl"]
