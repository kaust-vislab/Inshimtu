"""Timings in the layout the Visualization Vignettes performance tools read.

``<perf_dir>/inshimtu_timers/``:

* ``metadata.json`` (rank 0): version, command line, options, Catalyst library;
* ``summary.json`` (rank 0): files processed, skipped and failed, wall time, why
  it ended, and ``complete`` (false after a fatal error or a failed finalize: the
  counts are then not the whole run);

Both carry the launch's ``run_id``, ``started_utc`` and ``launch`` (Slurm job,
step and restart count, when set): a summary whose
``run_id`` is not the metadata's, or that started before the batch job did, is
from an earlier launch (one stopped before it could clear them).
* ``steps/rank_NNNNN.jsonl``: one JSON object per processed file per rank, in seconds:
  ``read``, ``wrap`` (Blueprint), ``execute`` (Catalyst), ``delete``, and on rank 0
  only ``wait_ready`` (first seen to ready) and ``lag`` (first seen to done). Each
  carries the ``run_id`` too.

One launch per directory: rank 0 holds a lock on ``inshimtu_timers/lock`` for
the run, and a second launch given the same directory stops before it clears
anything (where the file system has no locks, it warns and goes on).
"""
import errno
import fcntl
import json
import os
import platform
import socket
import sys
import time
import uuid

SCHEMA_VERSION = 1


class PerfLog:
    def __init__(self, perf_dir, rank=0, size=None, comm=None):
        self.rank = rank
        self.run_id = uuid.uuid4().hex                    # rank 0's is the one written
        self.started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        # which batch attempt this is (a requeued job's attempts share the rest)
        self.launch = {k.lower(): os.environ[k] for k in
                       ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_RESTART_COUNT") if k in os.environ}
        self.dir = os.path.join(perf_dir, "inshimtu_timers") if perf_dir else None
        self._steps = None
        self._lock = None
        refused = None
        if self.dir:
            os.makedirs(os.path.join(self.dir, "steps"), exist_ok=True)
            if rank == 0:
                refused = self._take_lock()
        if comm is not None and self.dir:
            # every rank stops, or none (rank 0's run id for every rank's log)
            refused, self.run_id = comm.bcast((refused, self.run_id), root=0)
        if refused:
            raise RuntimeError(refused)
        if self.dir:
            if rank == 0:
                # nothing of an earlier run may stand beside this run's logs,
                # even if this one fails before writing its own: its summary
                # and metadata
                for name in ("summary.json", "metadata.json"):
                    try:
                        os.remove(os.path.join(self.dir, name))
                    except FileNotFoundError:
                        pass
                # and every rank's log: one this run's rank never reopens (it
                # stopped first) must not pass for this run's
                _remove_rank_logs(os.path.join(self.dir, "steps"), 0)
        if comm is not None and self.dir:
            comm.Barrier()                   # rank 0 has cleared, before any rank opens
        if self.dir:
            self._steps = open(os.path.join(self.dir, "steps", f"rank_{rank:05d}.jsonl"), "w")

    def _take_lock(self):
        """Hold ``lock`` for this launch; why not, if another launch holds it."""
        path = os.path.join(self.dir, "lock")
        try:
            self._lock = open(path, "a")
        except OSError as e:
            # (returned, not raised: every rank must stop, not rank 0 alone)
            return f"cannot open {path} ({e})"
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            self._lock = None
            return (f"another launch is writing timings to {self.dir}: give each launch its "
                    "own --perf-dir")
        except OSError as e:
            if e.errno not in (errno.EINVAL, errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP):
                raise
            print(f"inshimtu2: cannot lock {path} ({e}): a second launch with this "
                  "--perf-dir would not be noticed", file=sys.stderr, flush=True)
        return None

    def metadata(self, **fields):
        if not self.dir or self.rank != 0:
            return
        from . import __version__
        record = {
            "schema_version": SCHEMA_VERSION,
            "tool": "inshimtu2",
            "version": __version__,
            "command_line": sys.argv,
            "python": sys.version.split()[0],
            "host": {"hostname": socket.gethostname(), "platform": platform.platform()},
            "run_id": self.run_id,
            "started_utc": self.started_utc,
            "launch": self.launch,
        }
        record.update(fields)
        _write_json(os.path.join(self.dir, "metadata.json"), record)
        if fields.get("ranks") is not None:
            _remove_rank_logs(os.path.join(self.dir, "steps"), fields["ranks"])

    def step(self, **fields):
        if self._steps:
            fields["rank"] = self.rank
            fields["run_id"] = self.run_id
            self._steps.write(json.dumps(fields) + "\n")
            self._steps.flush()

    def close_steps(self):
        """Close this rank's step log; the OSError if that failed, else None."""
        error = None
        if self._steps:
            try:
                self._steps.close()
            except OSError as e:
                error = e
            self._steps = None
        return error

    def summary(self, **fields):
        """Write summary.json (rank 0). ``step_log_error``, if given, maps
        ranks to why their step log could not be written; this rank's own is
        added if it is still open and fails to close. Either makes the run
        not complete (why it ended, and whether Catalyst finalized, stay)."""
        error = self.close_steps()           # the summary still goes out, then this
        if error is not None:
            fields["step_log_error"] = {**(fields.get("step_log_error") or {}),
                                        str(self.rank): f"{type(error).__name__}: {error}"}
        if fields.get("step_log_error"):
            fields["complete"] = False
        else:
            fields.pop("step_log_error", None)
        if self.dir and self.rank == 0:
            _write_json(os.path.join(self.dir, "summary.json"),
                        {"schema_version": SCHEMA_VERSION, "run_id": self.run_id,
                         "started_utc": self.started_utc, "launch": self.launch, **fields})
        if self._lock is not None:
            self._lock.close()               # (the run's files are all written)
            self._lock = None
        if error is not None:
            raise error


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def _remove_rank_logs(steps, ranks):
    """Remove the step logs of ranks ``ranks`` and up (0: all of them)."""
    for name in os.listdir(steps):
        if name.startswith("rank_") and name.endswith(".jsonl"):
            try:
                if int(name[5:-6]) >= ranks:
                    os.remove(os.path.join(steps, name))
            except (ValueError, OSError):
                pass
