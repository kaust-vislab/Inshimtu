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
import shutil
import subprocess
import time

# states a job does not come back from; any other (STOPPED, SUSPENDED, a hold,
# one Slurm adds later) keeps the watch going
SLURM_ENDED = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
               "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}


# seconds one squeue or sacct may take (an answer late is no answer): a check
# makes up to three, and a SIGTERM waits for them (Slurm's KillWait is 30 s)
SLURM_TIMEOUT = 8


class Ending:
    def __init__(self, *, done=None, pid=None, slurm_job=None, idle=None,
                 slurm_every=10.0, clock=time.time):
        self.done = done
        self.pid = pid
        self.slurm_job = slurm_job
        self.idle = idle
        self.slurm_every = slurm_every
        self.clock = clock
        self._done_id = self._identity(done) if done else None
        self._last_slurm = -1e18
        self._slurm_state = None
        self._step_seen = False      # a step ends once it has run: before, it is still to come
        self.reason = None
        if slurm_job and not shutil.which("squeue"):
            raise RuntimeError("--slurm-job needs squeue on PATH")

    def _slurm_ended(self, last_arrival):
        """Why the Slurm job or step has ended, or None. squeue lists only
        running steps: one not listed and never seen may not have started yet
        (the simulation's srun after Inshimtu's), or may have run between two
        looks. It has ended if accounting (sacct) says so, if new files arrived
        (it ran: the pattern matches only its output, README), or when its job
        ends."""
        job = str(self.slurm_job)
        state = _slurm_state(job)
        if "." in job and state == "" and not self._step_seen:
            done = _sacct_state(job)
            if done in SLURM_ENDED:
                return f"Slurm job {job} is {done}"
            if done in (None, "") and last_arrival is not None:
                # (accounting may lag; it does not say the step still runs)
                return f"Slurm job {job} is gone (files arrived: it ran)"
            parent = _slurm_state(job.split(".", 1)[0])
            if parent is not None and (parent == "" or parent in SLURM_ENDED):
                return f"Slurm job {job} never ran: its job is {parent or 'gone'}"
            return None
        if state == "RUNNING" and "." in job:
            self._step_seen = True
        if state is not None and (state == "" or state in SLURM_ENDED):
            return f"Slurm job {job} is {state or 'gone'}"
        return None

    @staticmethod
    def _identity(path):
        """Which done file this is: a touch changes the time, a new file
        published over it the inode (possibly with the same time)."""
        try:
            st = os.stat(path)
            return st.st_dev, st.st_ino, st.st_mtime_ns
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
        if not self.reason and self.pid is not None and not _alive(self.pid):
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


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie child still answers kill(0); check its state where /proc exists
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            # after the last ") ": the name in between may contain one (and
            # any bytes, not only UTF-8)
            return f.read().rsplit(b") ", 1)[1][:1] != b"Z"
    except (OSError, IndexError):
        return True


def _slurm_env():
    # squeue's and sacct's filters from the environment (SQUEUE_USERS,
    # SQUEUE_STATES, SACCT_...) could hide the job, which would read as gone;
    # which cluster to ask stays
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("SQUEUE_", "SACCT_")) or k in ("SQUEUE_CLUSTERS", "SACCT_CLUSTERS")}


def _sacct_state(step):
    """A step's state from Slurm accounting: its first word ("CANCELLED by
    123" is CANCELLED), "" if accounting does not know it (not started), None
    if there is no accounting to ask."""
    if not shutil.which("sacct"):
        return None
    try:
        out = subprocess.run(["sacct", "-n", "-P", f"--jobs={step}", "--format=JobID,State"],
                             capture_output=True, text=True, timeout=SLURM_TIMEOUT,
                             env=_slurm_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    for line in out.stdout.splitlines():
        jid, _, st = line.strip().partition("|")
        if jid == str(step) and st.split():
            return st.split()[0]
    return ""


def _slurm_state(job):
    """Job state from squeue: '' if squeue no longer lists it, None if squeue failed.
    An array job has a row per task: a task still active is its state, so the
    job ends only once every task has."""
    try:
        step = "." in str(job)
        # long options with "=": -j and -s take an optional argument, so
        # "-s 123.4" would not reliably select that step
        # --states=all: squeue lists only some states by default, and a job it
        # leaves out must not read as gone
        args = [f"--steps={job}"] if step else [f"--jobs={job}", "--states=all"]
        out = subprocess.run(["squeue", "-h", *args, "-o", "%i" if step else "%T"],
                             capture_output=True, text=True, timeout=SLURM_TIMEOUT,
                             env=_slurm_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        # squeue errors for jobs that have left the queue ("Invalid job id")
        return "" if "Invalid job id" in out.stderr else None
    lines = [s.strip() for s in out.stdout.splitlines() if s.strip()]
    if "." in str(job):
        # squeue -s prints step ids, not states: listed means running
        return "RUNNING" if lines else ""
    active = [s for s in lines if s not in SLURM_ENDED]
    return (active or lines or [""])[0]
