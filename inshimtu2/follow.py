"""Follow a directory until the simulation that writes into it is done."""
import contextlib
import errno
import os
import signal
import stat
import time

from .catalyst_driver import SetupError
from .watch import identity

POLL = 1.0                                    # seconds between two looks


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
            signal.signal(s, self._after or handler or signal.SIG_DFL)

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


def _written(path):
    """As identity(), but without st_ctime: new access rights or a further hard link are no sign to stop."""
    which = identity(path)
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
            except OSError as e:              # (or it would be taken for a new one later)
                if e.errno not in (errno.ENOENT, errno.ENOTDIR):
                    raise SetupError(f"--done: cannot look at {done}: {e.strerror}") from e
            self._done = _written(done)       # (None: not there yet)
            self.done_is_there = self._done is not None
        if pid:
            # the time it started: a later process may get the same number
            self._started = _started(pid)
            if self._started is None:
                raise SetupError(f"--pid: no process {pid} runs on this computer")

    def reason(self, watch, listed=True):
        """Why to stop now, as text, or None. ``listed``: whether the last look
        at the directory worked; if not, it does not count as "no new file"."""
        if self.done and _written(self.done) not in (self._done, None):
            return f"the done file {self.done} was written"
        if self.pid and _started(self.pid) != self._started:
            return f"process {self.pid} has ended"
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


def _started(pid):
    """When the process started, in the kernel's count; None if it does not run."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            # (after the name, which may hold anything, a ")" too)
            fields = f.read().rpartition(b")")[2].split()
    except OSError:
        return None
    # a zombie has ended, unless it is only the first of its threads that has
    return None if fields[0] in (b"Z", b"X") and int(fields[17]) <= 1 else fields[19]


def follow(watch, ending, process, say, stop, *, drain=60.0, clock=time.monotonic):
    """Give ``process`` the new files, as lists of Items, until ``ending`` says
    stop; then those that are there by then, for which it waits until ``drain``
    seconds pass without one that has become whole. After a signal (``stop``) it
    does not wait. Returns what was not processed: path -> why. (A file that went away
    before it was whole is only said; one that was found whole counts.)"""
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
        reason = f"signal {stop.by}" if stop.by else ending.reason(watch, listed=failure is None)
        if reason is None:
            stop.sleep(POLL)
    say(f"stopping: {reason}")
    since = clock()
    while True:
        start = clock()
        try:
            items = watch.scan(last=True)
        except OSError as e:
            left = {**left_over(), watch.directory: f"cannot be listed: {e.strerror}"}
        else:
            since += clock() - start          # (a look that takes long, too, does not count)
            looked(items)
            process(items)
            left = left_over()
            # (what the scripts took does not count, unless all files have changed since: it would never end)
            if any(i.path not in left for i in items):
                since = clock()
        if left and stop.by and not reason.endswith(stop.by):
            say(f"signal {stop.by}: not waiting any longer")
        if not left or stop.by or clock() - since >= drain:
            return left
        stop.sleep(POLL)
