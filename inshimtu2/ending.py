"""When to stop watching.

Any one of these ends the watch; Inshimtu then processes what is still pending
(waiting up to the drain timeout for files to complete) and finalizes Catalyst.

* ``done``: a file appears, or is touched if it already existed at start;
* ``pid``: a process (the simulation, on the same node) has exited;
* ``slurm_job``: a Slurm job or step (``123``, ``123.4``) has ended (a state in
  ``SLURM_ENDED``, or no longer listed); a stopped, suspended or held job has not;
  a step not started yet has not either (it ends once squeue listed it and no
  longer does, once sacct says it ended or new files arrived, or with its job;
  a new file is taken as the step's own, so the pattern must match only its
  output);
* ``idle``: no new matching file for this many seconds, once at least one arrived
  (one there at the start, with ``--existing``, is not new).
"""
import os
import re
import shutil
import subprocess
import time

# states a job does not come back from; any other (STOPPED, SUSPENDED, a hold,
# one Slurm adds later) keeps the watch going. (Not REVOKED: in a federation
# that is this cluster's copy of a job running on another.)
SLURM_ENDED = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
               "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT"}

# a job (123), array task (123_4), het job component (123+1), or a step of one
JOB_ID = re.compile(r"\d+(_\d+)?(\+\d+)?(\.(\d+|batch|extern|interactive))?")


class StopConditionError(RuntimeError):
    """A stop condition that cannot be watched as given (a process or Slurm
    job that is not there to watch): the run must not end as if it ended."""


def slurm_cluster():
    """The one cluster to ask (SLURM_CLUSTERS), or None for the local one;
    several is a StopConditionError: a job one does not know would read as
    gone while it runs on another."""
    c = os.environ.get("SLURM_CLUSTERS", "").strip()
    if "," in c:
        raise StopConditionError(f"--slurm-job asks one cluster; SLURM_CLUSTERS is {c!r}")
    return c or None


# seconds one squeue or sacct may take (an answer late is no answer): a check
# makes up to three, and a SIGTERM waits for them (Slurm's KillWait is 30 s)
SLURM_TIMEOUT = 8


class Ending:
    def __init__(self, *, done=None, pid=None, slurm_job=None, idle=None,
                 slurm_every=10.0, clock=time.time):
        # (absolute: a Catalyst script that changes directory must not move it)
        self.done = os.path.abspath(done) if done else None
        self.pid = pid
        self.slurm_job = slurm_job
        self.idle = idle
        self.slurm_every = slurm_every
        self.clock = clock
        self._done_id = self._identity(self.done) if done else None
        self._last_slurm = -1e18
        self._step_seen = False      # a step ends once it has run: before, it is still to come
        self._listed = set()         # jobs squeue has listed: one no longer listed is gone
        self.reason = None
        if pid is not None:
            # the process watched is this one, started then: a process given
            # the same number later is another (and one not there now is a
            # mistake, not a simulation that ended)
            if not _alive(pid):
                raise StopConditionError(f"--pid {pid}: no such process running here")
            self._pid_start = _start_time(pid)
        if slurm_job:
            if not JOB_ID.fullmatch(str(slurm_job)):
                raise StopConditionError(f"--slurm-job {slurm_job}: not a Slurm job or step id")
            if not shutil.which("squeue"):
                raise RuntimeError("--slurm-job needs squeue on PATH")
            self.cluster = slurm_cluster()

    def _slurm_ended(self, last_arrival):
        """Why the Slurm job or step has ended, or None. squeue lists only
        running steps: one not listed and never seen may not have started yet
        (the simulation's srun after Inshimtu's), or may have run between two
        looks. It has ended if accounting (sacct) says so, if new files arrived
        (it ran: the pattern matches only its output, README), or when its job
        ends."""
        job = str(self.slurm_job)
        if "." not in job:
            ended = self._job_ended(job)
            return f"Slurm job {job} is {ended}" if ended else None
        state = _slurm_state(job, self.cluster)
        if state is None:
            return None
        if state:
            self._step_seen = True
            return None
        if self._step_seen:
            return f"Slurm job {job} is gone"
        done = _sacct_state(job, self.cluster)
        if done in SLURM_ENDED:
            return f"Slurm job {job} is {done}"
        if done in (None, "") and last_arrival is not None:
            # (accounting may lag; it does not say the step still runs)
            return f"Slurm job {job} is gone (files arrived: it ran)"
        ended = self._job_ended(job.split(".", 1)[0])
        return f"Slurm job {job} never ran: its job is {ended}" if ended else None

    def _job_ended(self, job):
        """How a whole job ended (its state, or "gone"), or None while it has
        not or no one can say. Not listed by squeue is "gone" only for a job
        squeue listed before; else accounting must know it (a job that ended
        before the first look), or it is a StopConditionError: a mistyped id,
        or a job this user cannot see, would end the watch at once."""
        state = _slurm_state(job, self.cluster)
        if state is None:
            return None
        if state:
            self._listed.add(job)
            return state if state in SLURM_ENDED else None
        if job in self._listed:
            return "gone"
        known = _sacct_state(job, self.cluster)
        if known in SLURM_ENDED:
            return known
        if known or (known is None and shutil.which("sacct")):
            return None                  # (known to accounting; or it did not answer: again later)
        raise StopConditionError(f"Slurm job {job} is not known to squeue"
                                 + (" or sacct" if known == "" else " (and no sacct to ask)")
                                 + (f" on cluster {self.cluster}" if self.cluster else ""))

    @staticmethod
    def _identity(path):
        """Which done file this is: a touch changes the time, a new file
        published over it the inode (possibly with the same time), one
        written in place with its old time kept (cp -p, touch -r) the
        change time (ctime, which no one can set)."""
        try:
            st = os.stat(path)
            return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size
        except OSError:
            return None

    def configured(self):
        return any(x is not None for x in (self.done, self.pid, self.slurm_job, self.idle))

    def check(self, last_arrival=None):
        """Return a reason string once the watch should end, else None."""
        if self.reason:
            return self.reason
        if self.done is not None:
            m = self._identity(self.done)
            if m is not None and m != self._done_id:
                self.reason = f"done file {self.done}"
        if not self.reason and self.pid is not None and not _alive(self.pid, self._pid_start):
            self.reason = f"process {self.pid} exited"
        if not self.reason and self.slurm_job is not None:
            now = self.clock()
            if now - self._last_slurm >= self.slurm_every:
                self._last_slurm = now
                self.reason = self._slurm_ended(last_arrival)
        if (not self.reason and self.idle is not None and last_arrival is not None
                and self.clock() - last_arrival >= self.idle):
            self.reason = f"no new file for {self.idle:g} s"
        return self.reason


def _proc_stat(pid):
    """The fields of /proc/<pid>/stat from the third (the state) on, or None.
    (Split after the last ") ": the name before may contain one, and any
    bytes, not only UTF-8.)"""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return f.read().rsplit(b") ", 1)[1].split()
    except (OSError, IndexError):
        return None


def _start_time(pid):
    """When the process started (/proc field 22), or None where unknown."""
    fields = _proc_stat(pid)
    return fields[19] if fields and len(fields) > 19 else None


def _alive(pid, start=None):
    """Whether process ``pid`` runs (not a zombie) and, with ``start``, is
    still the one that started then (not a later one given the number)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass                         # another user's: /proc still tells
    fields = _proc_stat(pid)
    if fields is None:
        return True                  # (no /proc: kill(0) is all there is)
    if fields[:1] == [b"Z"]:
        return False                 # a zombie child still answers kill(0)
    return start is None or _start_time(pid) in (None, start)


def _slurm_env():
    # squeue's and sacct's filters from the environment (SQUEUE_USERS,
    # SQUEUE_STATES, SACCT_...) could hide the job, which would read as
    # gone; the cluster is passed to both (--clusters)
    return {k: v for k, v in os.environ.items() if not k.startswith(("SQUEUE_", "SACCT_"))}


def _clusters(cluster):
    return [f"--clusters={cluster}"] if cluster else []


def _belongs(jid, job):
    """Whether a row's id is ``job`` or one of its array tasks (123_4,
    123_[5-9]) or het job components (123+1). Any other line (squeue's
    "CLUSTER: name" header, say) is not about it."""
    return jid == job or ("." not in job and jid.startswith((job + "_", job + "+")))


def _state_of(rows):
    """One state for a job's rows: a row still active (an array task), else
    the first; "" for none."""
    active = [s for s in rows if s not in SLURM_ENDED]
    return (active or rows or [""])[0]


def _sacct_state(job, cluster=None):
    """A job's or step's state from Slurm accounting: its first word
    ("CANCELLED by 123" is CANCELLED), "" if accounting does not know it
    (not started), None if there is no accounting to ask or it failed."""
    if not shutil.which("sacct"):
        return None
    try:
        out = subprocess.run(["sacct", "-n", "-P", f"--jobs={job}", "--format=JobID,State",
                              *_clusters(cluster)],
                             capture_output=True, text=True, timeout=SLURM_TIMEOUT,
                             env=_slurm_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    rows = []
    for line in out.stdout.splitlines():
        jid, _, st = line.strip().partition("|")
        if _belongs(jid, str(job)) and st.split():
            rows.append(st.split()[0])
    return _state_of(rows)


def _slurm_state(job, cluster=None):
    """A job's state from squeue ("RUNNING" for a step it lists), "" if
    squeue does not list it, None if squeue gave no answer. An array job has
    a row per task: a task still active is its state, so the job ends only
    once every task has. Only rows with the job's id count."""
    job = str(job)
    step = "." in job
    try:
        # long options with "=": -j and -s take an optional argument, so
        # "-s 123.4" would not reliably select that step
        # --states=all: squeue lists only some states by default, and --all
        # every partition: a job it leaves out must not read as gone
        args = [f"--steps={job}"] if step else [f"--jobs={job}", "--states=all"]
        out = subprocess.run(["squeue", "-h", "--all", *args, *_clusters(cluster),
                              "-o", "%i" if step else "%i|%T"],
                             capture_output=True, text=True, timeout=SLURM_TIMEOUT,
                             env=_slurm_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = []
    for line in out.stdout.splitlines():
        jid, _, st = line.strip().partition("|")
        if _belongs(jid, job):
            rows.append("RUNNING" if step else st.strip())   # (squeue -s lists running steps)
    if rows:
        return _state_of(rows)
    if out.returncode != 0:
        # squeue errors for a job that has left the queue ("Invalid job id"):
        # one cluster asked, so that is this job's answer. Any other: none
        return "" if "Invalid job id" in out.stderr else None
    return ""
