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
    # rank 1's old log too: this run's rank 1 opens its own after rank 0 cleared
    assert sorted(p.name for p in steps.iterdir()) == ["rank_00000.jsonl"]
    log1 = PerfLog(str(tmp_path), rank=1)                    # rank 1 of this run: its own log
    assert (steps / "rank_00001.jsonl").read_text() == ""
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


def test_a_new_start_clears_every_rank_log_before_any_rank_opens_one(tmp_path):
    """Same rank count: rank 1's old log must not stand beside this run's
    summary if this run stops before rank 1 reopens it."""
    steps = tmp_path / "inshimtu_timers" / "steps"
    steps.mkdir(parents=True)
    (steps / "rank_00001.jsonl").write_text('{"old": 1}\n')
    order = []

    class Comm:
        def Barrier(self):
            order.append(sorted(p.name for p in steps.iterdir()))
    PerfLog(str(tmp_path), rank=0, size=2, comm=Comm())
    assert order == [[]]                    # cleared before the barrier, nothing opened yet
    assert sorted(p.name for p in steps.iterdir()) == ["rank_00000.jsonl"]


def test_the_batch_attempt_is_recorded(tmp_path, monkeypatch):
    """A requeued job's attempts share the job id and start time."""
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "2")
    monkeypatch.delenv("SLURM_STEP_ID", raising=False)
    log = PerfLog(str(tmp_path), rank=0)
    log.metadata()
    log.summary(processed=0)
    for name in ("metadata.json", "summary.json"):
        rec = json.loads((tmp_path / "inshimtu_timers" / name).read_text())
        assert rec["launch"] == {"slurm_job_id": "123", "slurm_restart_count": "2"}


def test_the_summary_is_written_when_the_step_log_cannot_close(tmp_path):
    import pytest
    log = PerfLog(str(tmp_path), rank=0)

    class Full:
        def close(self):
            raise OSError(27, "File too large")
    log._steps.close()
    log._steps = Full()
    with pytest.raises(OSError, match="too large"):
        log.summary(processed=3, complete=True, finalized=True, ended_because="done file")
    s = json.loads((tmp_path / "inshimtu_timers" / "summary.json").read_text())
    assert s["processed"] == 3 and s["complete"] is False and "too large" in s["step_log_error"]["0"]
    assert s["finalized"] is True and s["ended_because"] == "done file"
