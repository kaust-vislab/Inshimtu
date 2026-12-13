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
    log1.summary(processed=1)
    assert json.loads((tmp_path / "inshimtu_timers" / "summary.json").read_text())["processed"] == 1
