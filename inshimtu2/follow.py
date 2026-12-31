"""Follow a directory until the simulation that writes into it is done."""
import contextlib
import errno
import math
import os
import signal
import stat
import time

from .catalyst_driver import SetupError
from .watch import identity


class Stop:
    """Takes SIGTERM and SIGINT (Ctrl-C) while it is entered: ``by`` is then the
    name of the first one. The run ends at the next good moment, between two steps;
    another one a second later ends it at once. ``after``: the handler from then on
    (default: the one before)."""
    by = None

    def __init__(self, after=None):
        self._after = after

    def __enter__(self):
        self._before = {s: signal.signal(s, self._note) for s in (signal.SIGTERM, signal.SIGINT)}
        return self

    def __exit__(self, *_):
        for s, handler in self._before.items():       # (None: one that Python does not know)
            after = handler if self._after is None else self._after      # (SIG_DFL is 0)
            signal.signal(s, signal.SIG_DFL if after is None else after)

    def _note(self, number, frame):
        now = time.monotonic()
        if not self.by:
            self.by, self._since = signal.Signals(number).name, now
            # (not print: the signal may have come in the middle of one)
            with contextlib.suppress(OSError):          # (a reader that has gone, a full disk)
                os.write(2, f"inshimtu2: {self.by}: ending after this step (once more: at once)\n".encode())
        elif now - self._since >= 1:          # (a launcher may pass one on twice)
            signal.signal(number, signal.SIG_DFL)
            signal.raise_signal(number)

    def sleep(self, seconds):
        """Until the time is over or a signal came."""
        end = time.monotonic() + seconds
        while not self.by and (left := end - time.monotonic()) > 0:
            time.sleep(min(left, 0.1))


def _written(path, **how):
    """As identity(), but without st_ctime: new access rights or a further hard link are no sign to stop."""
    which = identity(path, **how)
    return which and which[:3]


class Ending:
    """When to stop: a file appears or is touched (as in the C++ version), a
    process has ended, or no new file has come for a while."""

    def __init__(self, *, done=None, pid=None, idle=None, clock=time.monotonic):
        self.done, self.pid, self.idle, self.clock = done, pid, idle, clock
        self._failing = None                  # since when the directory cannot be listed
        if done:
            try:
                if not stat.S_ISREG(os.stat(done).st_mode):
                    # (a directory changes with every file written into it)
                    raise SetupError(f"--done: {done} is not a regular file")
                self._done = _written(done, strict=True)
            except OSError as e:              # (or it would be taken for a new one later)
                if e.errno not in (errno.ENOENT, errno.ENOTDIR):
                    raise SetupError(f"--done: cannot look at {done}: {e.strerror}") from e
                self._done = None             # not there yet
            self.done_is_there = self._done is not None
        if pid:
            # (kept open: it stays that of this process if another one gets the number, and
            # can still be read when a script has used up the files that may be open)
            try:
                self._stat = os.open(f"/proc/{pid}/stat", os.O_RDONLY)
            except OSError as e:
                if e.errno not in (errno.ENOENT, errno.ESRCH):
                    raise SetupError(f"--pid: cannot look at process {pid}: {e.strerror}") from e
                self._stat = None
            if self._stat is not None and not _runs(self._stat):
                os.close(self._stat)
                self._stat = None
            if self._stat is None:
                raise SetupError(f"--pid: no process {pid} runs on this computer")

    def reason(self, watch, listed=True):
        """Why to stop now, as text, or None. ``listed``: whether the last look
        at the directory worked; if not, it does not count as "no new file".
        None: there was no look since it was asked last."""
        if self.done and _written(self.done) not in (self._done, None):
            return f"the done file {self.done} was written"
        if self.pid and not _runs(self._stat):
            return f"process {self.pid} has ended"
        if listed is None:
            return None
        if listed:
            self._failing = None
        elif self._failing is None:
            self._failing = self.clock()
        if self.idle is not None:
            if not listed and self.clock() - self._failing >= self.idle:
                return f"the directory could not be listed for {self.idle:g} s"
            # (as of the last look: the scripts may have run for long since)
            if listed and watch.found_at is not None and watch.listed_at - watch.found_at >= self.idle:
                return f"no new file for {self.idle:g} s"
        return None


def _runs(stat):
    """Whether the process still runs whose /proc/<pid>/stat is open as ``stat``."""
    try:
        # (after the name, which may hold anything, a ")" too)
        fields = os.pread(stat, 4096, 0).rpartition(b")")[2].split()
    except ProcessLookupError:
        return False
    # a zombie has ended, unless it is only the first of its threads that has
    return fields[0] not in (b"Z", b"X") or int(fields[17]) > 1


def follow(watch, ending, process, say, stop, *, poll=1.0, drain=60.0, clock=time.monotonic):
    """Look every ``poll`` seconds, and give ``process`` the new files, as lists of Items,
    until ``ending`` says stop (it is asked each second, too); then those that are there by
    then, for which it waits until ``drain`` seconds pass without one that has become
    whole. After a signal (``stop``) it does not wait. Returns what was not processed:
    path -> why. (A file that went away before it was whole is only said; one that was
    found whole counts; one that may only have been deleted since it was processed is said, too.)"""
    failure = None
    reason = None
    said = {}                                 # why a file is waited for, as last said

    def looked(items):
        nonlocal said
        say(f"looked at {watch.directory}: whole now {len(items)}, not whole {len(watch.waiting)}", "trace")
        for path, why in watch.waiting.items():
            if said.get(path) != why:
                say(f"waiting for {path}: {why}", "debug")
        for path in watch.gone:
            if path in watch.owed:
                say(f"{path} went away before its turn came (it is processed if it comes back)", "warning")
            else:
                say(f"not processed: {path} was there, and went away before it was whole", "warning")
        said = dict(watch.waiting)

    def left_over():                          # (one that was taken back and is gone may come back, too)
        return {**dict.fromkeys(sorted(watch.owed), "it was deleted before its turn came"), **watch.waiting}
    while reason is None:
        try:
            items = watch.scan()
        except OSError as e:
            if str(e) != failure:             # (once, not at each look)
                say(f"cannot list {watch.directory}: {e.strerror} (trying again)", "warning")
            failure = str(e)
        else:
            failure = None
            looked(items)
            process(items)
        parts = max(1, math.ceil(poll))       # (a long ``poll`` does not hold up the stop)
        for n in range(parts):
            listed = None if n else failure is None
            reason = f"signal {stop.by}" if stop.by else ending.reason(watch, listed=listed)
            if reason:
                break
            stop.sleep(poll / parts)
    say(f"stopping: {reason}")
    since, failed, looks, listed = clock(), False, 0, 0
    while True:
        looks += 1
        start, failure = clock(), None
        try:
            items = watch.scan(last=True, fresh=not stop.by)      # (after a signal there may be little time)
        except OSError as e:
            failure = e
        if not (failure and failed):          # (a look that takes long does not count; but if a second one
            since += clock() - start          # fails, the file system may be gone: that is not waited for)
        if failure:
            failed = True
            left = {**left_over(), watch.directory: f"cannot be listed: {failure.strerror}"}
        else:
            listed += 1
            looked(items)
            process(items)
            left = left_over()
            # (what the scripts took does not count, unless all files have changed since: it would never end)
            if any(i.path not in left for i in items):
                since, failed = clock(), False
        if left and stop.by and not reason.endswith(stop.by):
            say(f"signal {stop.by}: not waiting any longer")
        # (two listings at least, and one more after a file is gone: it may be missing for a moment)
        if stop.by or listed > 1 and not left and not watch.gone or looks > 1 and clock() - since >= drain:
            # (all was done, and then the directory was moved or deleted)
            if listed and failure and len(left) == 1 and failure.errno in (errno.ENOENT, errno.ENOTDIR):
                say(f"cannot list {watch.directory} once more: {failure.strerror}", "warning")
                return {}
            if gone := sorted(watch.unsure & left.keys()):
                say("deleted since, or written again and not processed (a new signal, but no file, or not all pieces): "
                    + gone[0] + (f" to {gone[-1]}, {len(gone)} files" if len(gone) > 1 else ""), "warning")
            return {path: why for path, why in left.items() if path not in watch.unsure}
        stop.sleep(min(poll, 1))              # (a wait of ``drain`` seconds needs its looks)
