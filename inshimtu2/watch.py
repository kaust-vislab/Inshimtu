"""The files that a simulation writes into a directory."""
import contextlib
import errno
import itertools
import os
import re
import time
from dataclasses import dataclass, field

from .reader import lacks, pieces


@dataclass
class Item:
    path: str
    step: int | None = None         # None: the name has none
    time: float | None = None
    found: dict = field(default_factory=dict)       # its files, as they were when found to be whole

    def __post_init__(self):
        self.named = self.step is not None          # (else it gets a number, later)


def match(path, pattern):
    """The Item for a file whose whole name matches, else None."""
    m = pattern.fullmatch(os.path.basename(path))
    if m is None:
        return None
    named = m.groupdict()
    # (a group with another name, such as time or case, is not the step)
    unnamed = set(range(1, pattern.groups + 1)) - set(pattern.groupindex.values())
    step = named["step"] if "step" in named else m.group(min(unnamed)) if unnamed else None
    try:
        time = float((named.get("time") or "").replace("_", "?"))    # (float() takes 0_25 as 25)
    except ValueError:
        time = None
    # (isdecimal, not isdigit: int() refuses a "²")
    return Item(path, int(step) if step and step.isdecimal() else None, time)


def _natural(name):
    """Sorts s_9 before s_10."""
    return [(0, int(t), "") if t.isdecimal() else (1, 0, t) for t in re.split(r"(\d+)", name)]


def _file(entry):
    """A file, or a link to one that is not there: that fails, with its reason."""
    try:
        return entry.is_file() or entry.is_symlink() and not os.path.exists(entry.path)
    except OSError:                           # a link to itself, say
        return True


def there(directory, pattern):
    """The matching files in ``directory``, in step order, then in name order.
    OSError if it cannot be listed."""
    with os.scandir(directory) as entries:
        found = [match(e.path, pattern) for e in entries if _file(e)]
    return sorted((i for i in found if i),
                  key=lambda i: (i.step is None, i.step or 0, _natural(os.path.basename(i.path))))


def identity(path, *, strict=False, fresh=False):
    """Which file, and which writing of it, is at ``path``; None if that cannot be told
    (``strict``: only if there is none; OSError if there may be one).
    (``fresh``: NFS may give a state that is up to a minute old, unless the file is opened.)
    (st_ctime: a writing that keeps the size and sets the old time again changes it, too.
    Not st_dev: a network file system may get another one when it is mounted again.)"""
    if fresh:
        with contextlib.suppress(OSError):
            os.close(os.open(path, os.O_RDONLY | os.O_NONBLOCK))       # (a pipe put there: no wait)
    try:
        s = os.stat(path)
    except OSError as e:
        if strict and e.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG):
            raise
        return None
    return s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class Watch:
    """The new files in ``directory``, as soon as each is whole. As in the C++ version
    those there at the start are not new. One of them, and one that was given (or is in
    ``given``), is new again once it is written, touched, replaced or changed in any other way
    that the file system notes. A parallel file that was given is, too, once that happens to one
    of its pieces (for the last PIECES_OF files given: there may be thousands of each); of one
    that is there at the start only the header counts.
    OSError if a file there at the start cannot be looked at: later it could not be told
    whether it is new."""
    PIECES_OF = 100

    def __init__(self, directory, pattern, *, given=(), settle=1.0, clock=time.monotonic):
        self.directory, self.pattern = directory, pattern
        self.settle, self.clock = settle, clock
        # (by the path that the listing gives: that of ``given`` may go through a link)
        real = os.path.realpath(directory)
        given = list(dict.fromkeys(os.path.join(directory, os.path.basename(f)) for f in given
                                   if os.path.realpath(os.path.dirname(f)) == real))
        among = set(given)            # (there may be very many)
        # path -> the identities of its files as they were when it was given, or at the start; the last given last
        self._known = {i.path: {i.path: identity(i.path, strict=True)} for i in there(directory, pattern)
                       if i.path not in among}
        self.skipped = list(self._known)      # there already, in step order
        self._known.update((f, {f: identity(f)}) for f in given)
        for f in given[-self.PIECES_OF:]:             # (after it: it may be replaced just now)
            with contextlib.suppress(OSError):
                self._known[f].update((p, identity(p)) for p in pieces(f))
        self._last = None             # after scan(last=True): the only files that count
        self._final = set()           # and those of which no later writing counts
        # The time that counts, for --idle and for a file that stays the same, is that between the looks. What
        # holds up a look, or the listing for longer (a file system that hangs), holds up the writers, too.
        self._now = self._looked = clock()        # (_looked: the end of the last look, by the clock)
        self._failed = False          # the last look
        self.listed_at = self.found_at = None     # in that time: the last look, the last new file
        self._new = {}                # path of those found to be new, since they were last given -> identity
        self._seen = {}               # path -> the identities of its files, and since when
        self.waiting = {}             # path of a new file not given yet -> why
        self.gone = []                # those that waited at the look before and are no longer there
        self.owed = {}                # paths taken back (again) and not given since, in this order

    def scan(self, *, last=False, fresh=True):
        """The Items that have become whole since the last scan, in step order; but before
        them those that were taken back, the one that waits longest first: else others that
        are written again and again would always be before it.
        OSError if the directory cannot be listed: that is not "nothing new".
        ``last``: from the first such scan that can list the directory on, no files but
        those that are there then, and those taken back; what is written again later does not count.
        ``fresh``: that scan opens the known files, so that NFS gives their state of now."""
        if not self._failed:
            self._now += self.clock() - self._looked
        self._failed = True
        items = self._scan(last, fresh)
        self._failed, self._looked = False, self.clock()
        return items

    def _scan(self, last, fresh):
        listed = there(self.directory, self.pattern)
        self.listed_at = self._now
        last = last or self._last is not None
        if last and self._last is None:
            self._last = {i.path for i in listed} | self.owed.keys()
        self.gone = sorted(self.waiting.keys() - {i.path for i in listed})
        found, self.waiting = [], {}
        for item in listed:
            if item.path in self._known and item.path not in self._final:
                try:
                    again = self._written_again(item.path, last, fresh)
                except OSError as e:
                    self.waiting[item.path] = f"it cannot be looked at: {e.strerror}"
                    continue
                if last:
                    self._final.add(item.path)
                if again:
                    del self._known[item.path]
            if item.path in self._known:
                continue
            if self._last is not None and item.path not in self._last:
                continue
            now = identity(item.path)
            if item.path not in self._new or now not in (None, self._new[item.path]):
                self._new[item.path] = now
                self.found_at = self._now     # (or one that is still being written)
            why = self._not_yet(item.path)
            if why:
                self.waiting[item.path] = why
            else:
                found.append(item)
        turn = {path: n for n, path in enumerate(self.owed)}
        found.sort(key=lambda i: turn.get(i.path, len(turn)))
        for item in found:                    # (here: an error above loses none of them)
            if last:
                self._final.add(item.path)
            self.owed.pop(item.path, None)
            self._new.pop(item.path, None)
            self._known[item.path] = item.found = self._seen.pop(item.path)[0]
            for path in itertools.islice(reversed(self._known), self.PIECES_OF, self.PIECES_OF + 1):
                self._known[path] = {path: self._known[path][path]}
        return found

    def again(self, path):
        """Take back a file that was given and has changed, or gone, before it was read: wait for it anew."""
        self._known.pop(path, None)
        self.owed[path] = None
        self.waiting[path] = "it has changed" if os.path.lexists(path) else "it went away"

    def _written_again(self, path, last, fresh=True):
        """Whether a known file, or one of its pieces, is another one now or has changed.
        One that is gone, or cannot be looked at now, says nothing; but at the ``last``
        look, after which there is no other, OSError if it cannot. (With ``fresh`` that opens the
        files, but of the pieces only those of the file given last: there may be very many.)"""
        newest = path == next(reversed(self._known))
        return any(identity(file, strict=last, fresh=fresh and last and (newest or file == path)) not in (then, None)
                   for file, then in self._known[path].items())

    def _not_yet(self, path):
        """Why the file is not whole, as text, or None. Its content is not enough:
        most formats do not tell, and an old file may be written over in place.
        So it also has to stay the same for ``settle`` seconds, between two looks."""
        why = lacks(path)
        if why is None:
            try:
                now = {f: identity(f) for f in (path, *pieces(path))}
            except OSError as e:
                why = str(e)
        if why:
            self._seen.pop(path, None)
            return why
        before, since = self._seen.get(path, (None, None))
        if now != before or None in now.values():
            self._seen[path] = now, self._now
        else:
            # (time stamps in whole seconds, as on Lustre, do not show a second write in the same one)
            coarse = all(mtime % 10**9 == 0 for *_, mtime, _ in now.values())
            if self._now - since >= self.settle + coarse:
                return None
        return "it may still be written to"
