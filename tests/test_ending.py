import os
import shutil
import subprocess
import sys

from inshimtu2.ending import Ending


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_done_file_appears(tmp_path):
    e = Ending(done=str(tmp_path / "done"))
    assert e.check() is None
    (tmp_path / "done").write_text("")
    assert "done file" in e.check()


def test_done_file_touched_when_it_already_existed(tmp_path):
    d = tmp_path / "done"
    d.write_text("")
    os.utime(d, (1, 1))
    e = Ending(done=str(d))
    assert e.check() is None
    os.utime(d, None)
    assert e.check() is not None


def test_a_pid_not_running_at_the_start_is_an_error():
    from inshimtu2.ending import StopConditionError
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    with pytest.raises(StopConditionError, match="no such process"):
        Ending(pid=p.pid)


def test_a_pid_given_to_another_process_later_counts_as_exited(monkeypatch):
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        e = Ending(pid=p.pid)
        assert e.check() is None
        # the simulation exited, and the number went to a new process
        monkeypatch.setattr(ending_mod, "_start_time", lambda pid: b"0")
        assert "exited" in e.check()
    finally:
        p.kill()
        p.wait()


def test_done_file_rewritten_with_its_old_time_ends(tmp_path):
    """cp -p, touch -r, rsync -t: the time is kept, the change time is not."""
    d = tmp_path / "done"
    d.write_text("stale")
    st = os.stat(d)
    e = Ending(done=str(d))
    time.sleep(0.01)
    d.write_text("fresh")
    os.utime(d, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert e.check() is not None


def test_a_relative_done_file_does_not_move_with_the_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    e = Ending(done="done")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    (tmp_path / "elsewhere" / "done").write_text("")
    assert e.check() is None
    (tmp_path / "done").write_text("")
    assert e.check() is not None


def test_pid_exit():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    e = Ending(pid=p.pid)
    assert e.check() is None
    p.kill()
    p.wait()
    assert "exited" in e.check()


def test_idle_counts_from_last_arrival():
    clock = Clock(100)
    e = Ending(idle=10, clock=clock)
    assert e.check(last_arrival=None) is None   # nothing arrived yet: keep waiting
    assert e.check(last_arrival=95) is None
    clock.t = 106
    assert "no new file" in e.check(last_arrival=95)


def test_reason_sticks():
    clock = Clock(100)
    e = Ending(idle=1, clock=clock)
    clock.t = 200
    r = e.check(last_arrival=0)
    assert r and e.check(last_arrival=199) == r


# -- more cases ------------------------------------------------------------
import pytest  # noqa: E402

from inshimtu2 import ending as ending_mod  # noqa: E402


def test_configured():
    assert not Ending().configured()
    assert Ending(idle=0).configured()          # 0 is a setting, not "unset"
    assert Ending(pid=1).configured()


def test_done_file_never_written_keeps_watching(tmp_path):
    e = Ending(done=str(tmp_path / "never"))
    for _ in range(3):
        assert e.check() is None


def test_done_file_removed_and_recreated_counts(tmp_path):
    d = tmp_path / "done"
    d.write_text("")
    os.utime(d, (5, 5))
    e = Ending(done=str(d))
    d.unlink()
    assert e.check() is None                    # removed: not a signal
    d.write_text("")
    assert e.check() is not None


def test_zombie_child_counts_as_exited():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    deadline = time.time() + 10
    while time.time() < deadline:               # wait for it to exit, without reaping it
        try:
            with open(f"/proc/{p.pid}/stat") as f:
                if f.read().split(") ", 1)[1][:1] == "Z":
                    break
        except OSError:
            break
        time.sleep(0.02)
    try:
        assert ending_mod._alive(p.pid) is False
    finally:
        p.wait()


def test_process_we_may_not_signal_is_alive(monkeypatch):
    def refused(pid, sig):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(ending_mod.os, "kill", refused)
    assert ending_mod._alive(12345) is True


def test_dead_pid_is_not_alive():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert ending_mod._alive(p.pid) is False


def test_idle_zero_ends_as_soon_as_something_arrived():
    clock = Clock(50)
    e = Ending(idle=0, clock=clock)
    assert e.check(last_arrival=None) is None
    assert e.check(last_arrival=50) is not None


def test_first_condition_met_is_the_reason(tmp_path):
    (tmp_path / "done").write_text("")
    clock = Clock(100)
    e = Ending(done=str(tmp_path / "done2"), idle=1, clock=clock)
    (tmp_path / "done2").write_text("")
    assert "done file" in e.check(last_arrival=0)


# -- Slurm, with a fake squeue ----------------------------------------------
import time  # noqa: E402

FAKE_SQUEUE = """#!/bin/sh
echo "$@" >> "$FAKE_SQUEUE_LOG"
case "$FAKE_SQUEUE_MODE" in
  running) echo "123|RUNNING" ;;
  pending) echo "123|PENDING" ;;
  completed) echo "123|COMPLETED" ;;
  failed) echo "123|FAILED" ;;
  stopped) echo "123|STOPPED" ;;
  held) echo "123|RESV_DEL_HOLD" ;;
  revoked) echo "123|REVOKED" ;;
  empty) ;;
  gone) echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1 ;;
  broken) echo "slurm_load_jobs error: Unable to contact slurm controller" >&2; exit 1 ;;
  step) echo "  123.4" ;;
  step_later) case "$*" in *--steps*) ;; *) echo "123|RUNNING" ;; esac ;;
  step_never) case "$*" in *--steps*) ;; *) echo "123|COMPLETED" ;; esac ;;
  filtered) [ -n "$SQUEUE_STATES$SQUEUE_USERS" ] || echo "123|RUNNING" ;;
  array) printf '123_1|COMPLETED\n123_2|RUNNING\n' ;;
  array_done) printf '123_1|COMPLETED\n123_2|FAILED\n' ;;
  # squeue -M prints a header per cluster, even with -h
  cluster) printf 'CLUSTER: c\n123|COMPLETED\n' ;;
  cluster_step) case "$*" in *--steps*) echo "CLUSTER: c" ;; *) printf 'CLUSTER: c\n123|RUNNING\n' ;; esac ;;
  other_job) echo "1234|COMPLETED" ;;
  slow) exec sleep 60 ;;      # exec: the process timed out is the one waiting
esac
"""


@pytest.fixture
def squeue(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "squeue"
    exe.write_text(FAKE_SQUEUE)
    exe.chmod(0o755)
    # accounting: knows no step unless a test says so ("absent": none to ask)
    # (FAKE_SACCT_JOB: what it knows of job 123 itself)
    (bin_dir / "sacct").write_text('#!/bin/sh\necho "sacct $*" >> "$FAKE_SQUEUE_LOG"\n'
                                   '[ -n "$FAKE_SACCT_JOB" ] && echo "123|$FAKE_SACCT_JOB"\n'
                                   'case "$FAKE_SACCT" in\n'
                                   '  absent) exit 1 ;;\n  ?*) echo "123.1|$FAKE_SACCT" ;;\nesac\n'
                                   'exit 0\n')
    (bin_dir / "sacct").chmod(0o755)
    for v in ("FAKE_SACCT", "FAKE_SACCT_JOB", "SLURM_CLUSTERS"):
        monkeypatch.delenv(v, raising=False)
    log = tmp_path / "squeue.log"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SQUEUE_LOG", str(log))

    def mode(m):
        monkeypatch.setenv("FAKE_SQUEUE_MODE", m)
    mode("running")
    mode.log = log
    return mode


def test_an_array_job_ends_only_when_every_task_has(squeue):
    """squeue lists one row per array task, a finished one possibly first."""
    squeue("array")
    assert Ending(slurm_job="123").check() is None
    squeue("array_done")
    r = Ending(slurm_job="123").check()
    assert r is not None and "COMPLETED" in r


def test_slurm_job_needs_squeue(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError):
        Ending(slurm_job="123")


@pytest.mark.parametrize("mode", ["running", "pending", "stopped", "held"])
def test_slurm_job_active_keeps_watching(squeue, mode):
    """Only a state a job does not come back from ends the watch: a STOPPED
    job keeps its allocation and can resume."""
    squeue(mode)
    assert Ending(slurm_job="123").check() is None


@pytest.mark.parametrize("mode,word", [("completed", "COMPLETED"), ("failed", "FAILED")])
def test_slurm_job_finished_ends(squeue, mode, word):
    squeue(mode)
    r = Ending(slurm_job="123").check()
    assert r is not None and word in r


@pytest.mark.parametrize("mode", ["empty", "gone"])
def test_a_job_squeue_listed_and_no_longer_lists_is_gone(squeue, mode):
    e = Ending(slurm_job="123", slurm_every=0)
    assert e.check() is None
    squeue(mode)
    assert "gone" in e.check()


@pytest.mark.parametrize("mode", ["empty", "gone", "other_job"])
def test_a_job_neither_squeue_nor_sacct_knows_is_an_error_not_the_end(squeue, mode):
    """A wrong number, a job on another cluster, or one this user may not
    see (PrivateData): not "ended" with nothing processed."""
    from inshimtu2.ending import StopConditionError
    squeue(mode)
    with pytest.raises(StopConditionError, match="not known"):
        Ending(slurm_job="123").check()


def test_a_job_that_ended_before_the_first_look_ends_as_accounting_says(squeue, monkeypatch):
    squeue("empty")
    monkeypatch.setenv("FAKE_SACCT_JOB", "COMPLETED")
    assert "COMPLETED" in Ending(slurm_job="123").check()
    monkeypatch.setenv("FAKE_SACCT_JOB", "RUNNING")      # (squeue cannot see it: wait)
    assert Ending(slurm_job="123").check() is None


def test_a_revoked_job_is_running_elsewhere_not_ended(squeue):
    squeue("revoked")
    assert Ending(slurm_job="123").check() is None


def test_squeue_cluster_header_is_not_a_state(squeue):
    squeue("cluster")
    assert "COMPLETED" in Ending(slurm_job="123").check()


def test_squeue_cluster_header_is_not_a_step(squeue):
    """The header alone (no step rows) is not the step running: it is still
    to come, and its job is running."""
    squeue("cluster_step")
    e = Ending(slurm_job="123.1", slurm_every=0)
    assert e.check() is None and e._step_seen is False


def test_the_cluster_asked_is_the_same_for_squeue_and_sacct(squeue, monkeypatch):
    monkeypatch.setenv("SLURM_CLUSTERS", "c")
    squeue("step_later")
    Ending(slurm_job="123.1").check()
    calls = squeue.log.read_text().splitlines()
    assert len(calls) == 3 and all("--clusters=c" in c.split() for c in calls), calls
    assert calls[1].startswith("sacct ")


def test_several_clusters_are_refused(squeue, monkeypatch):
    from inshimtu2.ending import StopConditionError
    monkeypatch.setenv("SLURM_CLUSTERS", "a,b")
    with pytest.raises(StopConditionError, match="one cluster"):
        Ending(slurm_job="123")


@pytest.mark.parametrize("job", ["l23", "123.", "123 ", "-1", "123.4.5", "*"])
def test_a_malformed_slurm_job_is_refused(squeue, job):
    from inshimtu2.ending import StopConditionError
    with pytest.raises(StopConditionError, match="not a Slurm job"):
        Ending(slurm_job=job)


@pytest.mark.parametrize("job", ["123", "123_4", "123+1", "123.4", "123.batch", "123_4.0"])
def test_slurm_job_ids_of_every_kind_are_taken(squeue, job):
    Ending(slurm_job=job)


def test_squeue_failure_is_not_the_end(squeue):
    squeue("broken")
    assert Ending(slurm_job="123").check() is None


def test_squeue_asks_for_the_job_unambiguously(squeue):
    """squeue's -j and -s take an optional argument, which must be attached:
    ``-s 123.4`` would ask for every step and ignore the id."""
    Ending(slurm_job="123").check()
    Ending(slurm_job="123.4").check()
    calls = squeue.log.read_text().splitlines()
    assert "--jobs=123" in calls[0].split() and "--states=all" in calls[0].split()
    assert "--steps=123.4" in calls[1].split()


def test_slurm_step_listed_is_running_and_unlisted_is_gone(squeue):
    e = Ending(slurm_job="123.4", slurm_every=0)
    squeue("step")
    assert e.check() is None
    squeue("step_later")             # its job still runs: the step ended
    assert "gone" in e.check()


def test_a_slurm_step_not_started_yet_is_not_ended(squeue):
    """Inshimtu first, then the simulation's srun step: squeue --steps lists
    only running steps, so a step not listed yet is still to come."""
    e = Ending(slurm_job="123.1", slurm_every=0)
    squeue("step_later")
    assert e.check() is None
    squeue("step_never")             # its job ended without it
    assert "never ran" in e.check()


def test_a_short_step_that_ran_between_two_looks_has_ended(squeue, monkeypatch):
    """Never listed (it ran and ended between squeue's looks): accounting says
    so, or the files it wrote do. Waiting for the job would never end: the
    batch script waits for Inshimtu."""
    squeue("step_later")
    monkeypatch.setenv("FAKE_SACCT", "CANCELLED by 1234")
    assert "CANCELLED" in Ending(slurm_job="123.1").check()
    monkeypatch.setenv("FAKE_SACCT", "absent")
    assert Ending(slurm_job="123.1").check() is None
    assert "files arrived" in Ending(slurm_job="123.1").check(last_arrival=5.0)


def test_squeue_filters_in_the_environment_are_ignored(squeue, monkeypatch):
    """SQUEUE_STATES in the user's environment must not hide the job."""
    squeue("filtered")
    monkeypatch.setenv("SQUEUE_STATES", "PENDING")
    monkeypatch.setenv("SQUEUE_USERS", "someone")
    assert Ending(slurm_job="123").check() is None


def test_squeue_is_asked_at_most_every_slurm_every_seconds(squeue):
    clock = Clock(0)
    e = Ending(slurm_job="123", slurm_every=10, clock=clock)
    e.check()
    clock.t = 5
    e.check()
    assert len(squeue.log.read_text().splitlines()) == 1
    clock.t = 10
    squeue("completed")
    assert e.check() is not None
    assert len(squeue.log.read_text().splitlines()) == 2


def test_squeue_asks_every_partition(squeue):
    """Without --all, squeue hides jobs in hidden partitions: the job would
    never be listed."""
    Ending(slurm_job="123").check()
    assert "--all" in squeue.log.read_text().split()


def test_squeue_hanging_is_not_the_end(squeue, monkeypatch):
    squeue("slow")
    real = subprocess.run

    def quick(*a, **kw):
        kw["timeout"] = 0.5
        return real(*a, **kw)
    monkeypatch.setattr(ending_mod.subprocess, "run", quick)
    assert ending_mod._slurm_state("123") is None



def test_a_process_name_with_a_parenthesis_is_still_alive(tmp_path):
    """/proc/PID/stat puts the name in parentheses: a name with ") Z" in it
    must not read as a zombie."""
    import shutil
    import subprocess
    import time
    from inshimtu2 import ending as ending_mod
    odd = tmp_path / "x) Z"
    os.symlink(shutil.which("sleep"), odd)
    p = subprocess.Popen([str(odd), "30"])
    try:
        deadline = time.time() + 10
        while time.time() < deadline:                     # until exec has set the name
            with open(f"/proc/{p.pid}/stat") as f:
                if "x) Z" in f.read():
                    break
            time.sleep(0.05)
        assert ending_mod._alive(p.pid) is True
    finally:
        p.kill()
        p.wait()


def test_a_done_file_published_again_with_the_same_time_ends(tmp_path):
    """Atomically replaced, same mtime: a new file, not the one there at start."""
    done = tmp_path / "done.flag"
    done.write_text("old")
    os.utime(done, ns=(10**18, 10**18))
    e = Ending(done=str(done))
    assert e.check() is None
    new = tmp_path / "new"
    new.write_text("new")
    os.utime(new, ns=(10**18, 10**18))
    os.replace(new, done)
    assert e.check() is not None


def test_a_process_whose_name_is_not_utf8_is_alive(tmp_path):
    import subprocess
    from inshimtu2.ending import _alive
    exe = os.path.join(os.fsencode(str(tmp_path)), b"\xe9\xe9\xe9sleep")
    os.symlink(shutil.which("sleep"), exe)
    p = subprocess.Popen([exe, "30"])
    try:
        assert _alive(p.pid)
    finally:
        p.kill()
        p.wait()
