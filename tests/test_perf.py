"""Timing logs."""
import json

import pytest

from inshimtu2.perf import PerfLog



@pytest.fixture
def logs():
    """PerfLogs a test only constructs: their step logs are closed after it
    (no summary written)."""
    made = []
    yield made
    for log in made:
        log.close_steps()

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



def test_an_earlier_summary_does_not_survive_a_new_start(tmp_path, logs):
    """A run that fails before its summary must not leave the last run's one
    beside its own (truncated) step logs."""
    timers = tmp_path / "inshimtu_timers"
    timers.mkdir()
    (timers / "summary.json").write_text('{"processed": 7}')
    logs.append(PerfLog(str(tmp_path), rank=1))              # other ranks leave it to rank 0
    assert (timers / "summary.json").exists()
    logs.append(PerfLog(str(tmp_path), rank=0))
    assert not (timers / "summary.json").exists()



def test_a_new_start_leaves_nothing_of_an_earlier_larger_run(tmp_path, logs):
    timers = tmp_path / "inshimtu_timers"
    steps = timers / "steps"
    steps.mkdir(parents=True)
    (timers / "metadata.json").write_text('{"ranks": 2}')
    (steps / "rank_00001.jsonl").write_text('{"old": 1}\n')
    logs.append(PerfLog(str(tmp_path), rank=0, size=1))     # before anything can fail
    assert not (timers / "metadata.json").exists()
    assert sorted(p.name for p in steps.iterdir()) == ["rank_00000.jsonl"]


def test_a_new_start_clears_every_rank_log_before_any_rank_opens_one(tmp_path, logs):
    """Same rank count: rank 1's old log must not stand beside this run's
    summary if this run stops before rank 1 reopens it."""
    steps = tmp_path / "inshimtu_timers" / "steps"
    steps.mkdir(parents=True)
    (steps / "rank_00001.jsonl").write_text('{"old": 1}\n')
    order = []

    class Comm:
        def Barrier(self):
            order.append(sorted(p.name for p in steps.iterdir()))

        def bcast(self, obj, root=0):
            return obj
    logs.append(PerfLog(str(tmp_path), rank=0, size=2, comm=Comm()))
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


def test_a_second_launch_with_the_same_perf_dir_is_refused(tmp_path):
    """It would clear the first launch's records and write over them."""
    from inshimtu2.perf import PerfLog
    first = PerfLog(str(tmp_path))
    first.step(step=1)
    with pytest.raises(RuntimeError, match="own --perf-dir"):
        PerfLog(str(tmp_path))
    first.summary(processed=1)
    assert (tmp_path / "inshimtu_timers" / "summary.json").exists()
    steps = (tmp_path / "inshimtu_timers" / "steps" / "rank_00000.jsonl").read_text()
    assert f'"run_id": "{first.run_id}"' in steps
    PerfLog(str(tmp_path)).summary(processed=0)       # free once the first is done


def test_a_lock_that_cannot_be_opened_stops_every_rank(tmp_path, monkeypatch):
    """Rank 0's failure is shared, not raised before the others hear of it."""
    import builtins
    heard = []

    class Comm:
        def bcast(self, obj, root=0):
            heard.append(obj)
            return obj

        def Barrier(self):
            pass
    real = builtins.open

    def no_lock(path, *a, **kw):
        if str(path).endswith("lock"):
            raise PermissionError(13, "denied", path)
        return real(path, *a, **kw)
    monkeypatch.setattr(builtins, "open", no_lock)
    with pytest.raises(RuntimeError, match="cannot open"):
        PerfLog(str(tmp_path), rank=0, size=2, comm=Comm())
    assert heard and "cannot open" in heard[0][0]
