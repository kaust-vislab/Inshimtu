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

No write goes through a link, even where others can write the tree:
``inshimtu_timers`` and ``steps`` are opened once (a link in their place stops
every rank), every file is reached through them, and each log and JSON file
is a new file made by this run (a name taken in between fails the run's
logging; it is never written through).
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

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC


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
        self._dir_fd = self._steps_fd = None
        refused = None
        if self.dir:
            refused = self._open_tree()
            if rank == 0 and not refused:
                refused = self._take_lock()
        if comm is not None and self.dir:
            # every rank stops, or none (rank 0's run id for every rank's log)
            if hasattr(comm, "allgather"):
                refused = next((r for r in comm.allgather(refused) if r), None)
            refused, self.run_id = comm.bcast((refused, self.run_id), root=0)
        if refused:
            self._close_tree()
            raise RuntimeError(refused)
        try:
            if self.dir:
                if rank == 0:
                    # nothing of an earlier run may stand beside this run's
                    # logs, even if this one fails before writing its own: its
                    # summary and metadata
                    for name in ("summary.json", "metadata.json"):
                        try:
                            os.remove(name, dir_fd=self._dir_fd)
                        except FileNotFoundError:
                            pass
                    # and every rank's log: one this run's rank never reopens
                    # (it stopped first) must not pass for this run's
                    _remove_rank_logs(self._steps_fd, 0)
            if comm is not None and self.dir:
                comm.Barrier()               # rank 0 has cleared, before any rank opens
            if self.dir:
                self._steps = _new_file(self._steps_fd, f"rank_{rank:05d}.jsonl")
        except BaseException:
            # (no PerfLog for the caller to summarize and close: let go of
            # the lock and the directories here)
            if self._lock is not None:
                self._lock.close()
                self._lock = None
            self._close_tree()
            raise

    def _open_tree(self):
        """Open ``inshimtu_timers`` and ``steps`` (made if new); why not, if
        either cannot be (a link, say)."""
        here = self.dir
        try:
            os.makedirs(os.path.dirname(self.dir) or ".", exist_ok=True)
            try:
                os.mkdir(self.dir)
            except FileExistsError:
                pass
            self._dir_fd = os.open(self.dir, _DIR)
            here = os.path.join(self.dir, "steps")
            try:
                os.mkdir("steps", dir_fd=self._dir_fd)
            except FileExistsError:
                pass
            self._steps_fd = os.open("steps", _DIR, dir_fd=self._dir_fd)
            return None
        except OSError as e:
            return f"cannot use {here} for timings ({e}; a link in its place is refused)"

    def _close_tree(self):
        for name in ("_steps_fd", "_dir_fd"):
            fd = getattr(self, name)
            if fd is not None:
                os.close(fd)
                setattr(self, name, None)

    def _take_lock(self):
        """Hold ``lock`` for this launch; why not, if another launch holds it."""
        path = os.path.join(self.dir, "lock")
        try:
            # (never written: a hard link in its place changes nothing)
            self._lock = os.fdopen(os.open("lock", _FILE | os.O_APPEND, 0o666,
                                           dir_fd=self._dir_fd), "a")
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
        # owner only: the command line and options may carry what a script
        # was given (a path, a key) that others sharing the directory should
        # not read
        _write_json(self._dir_fd, "metadata.json", record, mode=0o600)
        if fields.get("ranks") is not None:
            _remove_rank_logs(self._steps_fd, fields["ranks"])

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
        try:
            if self.dir and self.rank == 0:
                _write_json(self._dir_fd, "summary.json",
                            {"schema_version": SCHEMA_VERSION, "run_id": self.run_id,
                             "started_utc": self.started_utc, "launch": self.launch,
                             **fields})
        finally:
            if self._lock is not None:
                self._lock.close()           # (the run's files are all written)
                self._lock = None
            self._close_tree()
        if error is not None:
            raise error


def _new_file(dir_fd, name, mode=0o666):
    """``name`` in the directory open as ``dir_fd``, as a new empty file of
    this run's: whatever stood there (a file, a link) is removed first, and
    one put there in between is an error, never written through."""
    try:
        os.remove(name, dir_fd=dir_fd)
    except FileNotFoundError:
        pass
    return os.fdopen(os.open(name, _FILE | os.O_EXCL, mode, dir_fd=dir_fd), "w")


def _write_json(dir_fd, name, obj, mode=0o666):
    tmp = name + ".tmp"
    with _new_file(dir_fd, tmp, mode) as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)


def _remove_rank_logs(steps_fd, ranks):
    """Remove the step logs of ranks ``ranks`` and up (0: all of them)."""
    for name in os.listdir(steps_fd):
        if name.startswith("rank_") and name.endswith(".jsonl"):
            try:
                if int(name[5:-6]) >= ranks:
                    os.remove(name, dir_fd=steps_fd)
            except (ValueError, OSError):
                pass
