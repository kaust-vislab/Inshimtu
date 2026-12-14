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
        if log._lock is not None:
            log._lock.close()
        log._close_tree()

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


def _flock_works(d):
    import fcntl
    import os
    f = os.path.join(d, "probe")
    with open(f, "a") as a, open(f, "a") as b:
        try:
            fcntl.flock(a, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False                     # (ENOLCK on some network file systems)
        try:
            fcntl.flock(b, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False                     # not exclusive between two opens
        except BlockingIOError:
            return True
        finally:
            os.remove(f)


def test_a_second_launch_with_the_same_perf_dir_is_refused(tmp_path, monkeypatch):
    """It would clear the first launch's records and write over them. (Where
    the file system has no flock, one held per file is stood in for it: the
    refusal is what is tested here.)"""
    from inshimtu2 import perf
    from inshimtu2.perf import PerfLog
    if not _flock_works(str(tmp_path)):
        import fcntl
        import os
        held = {}

        def flock(f, op):
            key = os.fstat(f.fileno()).st_ino
            if op & fcntl.LOCK_EX:
                if held.get(key, f) is not f:
                    raise BlockingIOError(11, "Resource temporarily unavailable")
                held[key] = f
        real_close = perf.PerfLog.summary

        def summary(self, **kw):
            try:
                return real_close(self, **kw)
            finally:
                held.clear()
        monkeypatch.setattr(perf.fcntl, "flock", flock)
        monkeypatch.setattr(perf.PerfLog, "summary", summary)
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
    heard = []

    class Comm:
        def bcast(self, obj, root=0):
            heard.append(obj)
            return obj

        def Barrier(self):
            pass
    import os
    from inshimtu2 import perf
    real = os.open

    def no_lock(path, *a, **kw):
        if str(path).endswith("lock"):
            raise PermissionError(13, "denied", path)
        return real(path, *a, **kw)
    monkeypatch.setattr(perf.os, "open", no_lock)
    with pytest.raises(RuntimeError, match="cannot open"):
        PerfLog(str(tmp_path), rank=0, size=2, comm=Comm())
    assert heard and "cannot open" in heard[0][0]


# -- no write goes through a link in the timing tree -------------------------


def _planted(tmp_path, mode=0o777):
    """A timing tree others can write, where they left links (soft and hard)
    to a file of this user's at every name the run writes."""
    outside = tmp_path / "precious"
    outside.write_text("keep me\n")
    timers = tmp_path / "perf" / "inshimtu_timers"
    (timers / "steps").mkdir(parents=True)
    for name in ("metadata.json.tmp", "summary.json.tmp", "steps/rank_00001.jsonl"):
        (timers / name).symlink_to(outside)
    import os
    os.link(outside, timers / "steps" / "rank_00000.jsonl")
    timers.chmod(mode)
    (timers / "steps").chmod(mode)
    return outside, timers


def test_links_others_left_in_the_timing_tree_are_never_written_through(tmp_path, logs):
    """Another user who can write inshimtu_timers puts links where the logs go:
    the run writes files of its own, and the file linked to is untouched."""
    outside, timers = _planted(tmp_path)
    log = PerfLog(str(tmp_path / "perf"), rank=0)
    log.metadata(ranks=2)
    log.step(step=1)
    other = PerfLog(str(tmp_path / "perf"), rank=1, size=2)
    logs.append(other)
    other.step(step=1)
    log.summary(processed=1)
    assert outside.read_text() == "keep me\n"
    for name in ("metadata.json", "summary.json", "steps/rank_00000.jsonl",
                 "steps/rank_00001.jsonl"):
        assert not (timers / name).is_symlink() and (timers / name).stat().st_nlink == 1, name
    assert json.loads((timers / "summary.json").read_text())["processed"] == 1
    assert '"step": 1' in (timers / "steps" / "rank_00000.jsonl").read_text()


def test_a_name_taken_in_between_is_an_error_not_written_through(tmp_path, monkeypatch):
    import os
    from inshimtu2 import perf
    outside = tmp_path / "precious"
    outside.write_text("keep me\n")
    log = PerfLog(str(tmp_path), rank=0)
    real = os.remove

    def remove(name, *a, **kw):
        real(name, *a, **kw)
        if name == "summary.json.tmp":       # another writer is quicker
            os.symlink(outside, tmp_path / "inshimtu_timers" / name)
    monkeypatch.setattr(perf.os, "remove", remove)
    (tmp_path / "inshimtu_timers" / "summary.json.tmp").write_text("old")
    with pytest.raises(FileExistsError):
        log.summary(processed=0)
    assert outside.read_text() == "keep me\n"


def test_a_timing_directory_that_is_a_link_is_refused(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "perf").mkdir()
    (tmp_path / "perf" / "inshimtu_timers").symlink_to(elsewhere)
    with pytest.raises(RuntimeError, match="cannot use"):
        PerfLog(str(tmp_path / "perf"), rank=0)
    assert list(elsewhere.iterdir()) == []


def test_a_steps_directory_that_is_a_link_stops_every_rank(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "inshimtu_timers").mkdir()
    (tmp_path / "inshimtu_timers" / "steps").symlink_to(elsewhere)
    heard = []

    class Comm:
        def allgather(self, obj):
            heard.append(obj)
            return [None, obj]               # rank 0 was fine; this one was not

        def bcast(self, obj, root=0):
            return obj

        def Barrier(self):
            pass
    with pytest.raises(RuntimeError, match="cannot use .*steps"):
        PerfLog(str(tmp_path), rank=1, size=2, comm=Comm())
    assert heard and "steps" in heard[0]
    assert list(elsewhere.iterdir()) == []


def test_a_failed_start_lets_go_of_the_lock(tmp_path):
    """summary.json is a directory: the start fails, and the lock is free for
    the next try (no PerfLog was made for anyone to close)."""
    (tmp_path / "inshimtu_timers" / "summary.json").mkdir(parents=True)
    with pytest.raises(OSError) as failed:       # (kept: its traceback holds the frame)
        PerfLog(str(tmp_path), rank=0)
    (tmp_path / "inshimtu_timers" / "summary.json").rmdir()
    log = PerfLog(str(tmp_path), rank=0)          # a held lock would refuse this
    log.summary(processed=0)
    del failed


def test_the_metadata_is_readable_by_its_owner_only(tmp_path):
    import os
    import stat
    old = os.umask(0o022)
    try:
        log = PerfLog(str(tmp_path), rank=0)
        log.metadata(ranks=1, argv=["--script-arg", "token=x"])
        log.summary(processed=0)
    finally:
        os.umask(old)
    mode = stat.S_IMODE(os.stat(tmp_path / "inshimtu_timers" / "metadata.json").st_mode)
    assert mode == 0o600


def test_rank_0_stops_when_another_rank_cannot_start(tmp_path):
    """Rank 0 was fine; rank 1 could not open its tree: rank 0 hears it in
    the allgather and stops too, before the barrier other ranks never reach."""
    met = []

    class Comm:
        def allgather(self, obj):
            return [obj, "cannot use /x/steps (rank 1)"]

        def bcast(self, obj, root=0):
            return obj

        def Barrier(self):
            met.append(1)
    with pytest.raises(RuntimeError, match="rank 1"):
        PerfLog(str(tmp_path), rank=0, size=2, comm=Comm())
    assert met == []
    PerfLog(str(tmp_path)).summary(processed=0)          # (its lock was let go)
