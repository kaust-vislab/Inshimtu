"""The files that a simulation writes into a directory."""
import contextlib
import errno
import itertools
import os
import re
import time
from dataclasses import dataclass, field

from .reader import lacks, pieces

# A marker may be older than its file by this much: the ranks that write the pieces and the marker
# may be on nodes whose clocks differ, and some file systems keep whole seconds
CLOCKS = 1.0                                  # seconds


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
    return in_order(i for i in found if i)


def in_order(items):
    return sorted(items, key=lambda i: (i.step is None, i.step or 0, _natural(os.path.basename(i.path))))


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


def _state(path):
    """The identities of a file and, if they can be told, its pieces."""
    state = {path: identity(path)}            # (before its pieces: it may be replaced just now)
    with contextlib.suppress(OSError):
        state.update((p, identity(p)) for p in pieces(path))
    return state


def unmarked(markers, state=None, used=None, why=None, clocks=CLOCKS):
    """Why a file is not whole, as text, or None: one marker is enough. ``markers``: path -> identity;
    ``state``: the identities of the file and its pieces, if they are to be compared;
    ``used``: the markers which were there for the writing before; ``why``: what to say if there are none."""
    why = why or "it has no marker"
    written = max((s[2] for s in state.values() if s), default=0) if state else 0
    for path, now in markers.items():
        if now is None:
            why = f"its marker {path} is not there, or cannot be looked at"
        elif used and now == used.get(path):
            why = f"its marker {path} is that of the writing before"
        elif now[2] < written - round(clocks * 1e9):      # (a float is not exact here)
            why = f"its marker {path} is older than the file"
        else:
            return None
    return why


def marked(directory, pattern, markers):
    """As there(), without the files that have no marker; and those: path -> why."""
    files, of = markers.split(there(directory, pattern), pattern)
    whole, not_whole = [], {}
    for path in (i.path for i in files):
        marks, state = {m: identity(m) for m in of[path]}, _state(path)
        if why := unmarked(marks, state, why=markers.none):
            not_whole[path] = why
        else:
            whole.append(markers.item(path, _own(marks, state), pattern))
    return in_order(whole), not_whole


def _own(marks, state, used=None, clocks=CLOCKS):
    """The markers that are for the file as it is."""
    return {m for m, s in marks.items() if not unmarked({m: s}, state, used, clocks=clocks)}


class Watch:
    """The new files in ``directory``, as soon as each is whole. As in the C++ version
    those there at the start are not new. One of them, and one that was given (or is in
    ``given``), is new again once it is written, touched, replaced or changed in any other way
    that the file system notes. A parallel file that was given is, too, once that happens to one
    of its pieces (for the last PIECES_OF files given: there may be thousands of each); of one
    that is there at the start only the header counts.
    With ``markers`` (see marker.py) a file is whole once its marker is there, and is new again
    once that changes, too; for each further writing the marker has to be written again, or
    another one. (Another one for the same writing says nothing new, as in the C++ version.)
    OSError if a file there at the start cannot be looked at: later it could not be told
    whether it is new."""
    PIECES_OF = 100

    def __init__(self, directory, pattern, *, given=(), settle=1.0, markers=None, clock=time.monotonic):
        self.directory, self.pattern, self.markers = directory, pattern, markers
        self._were = set()            # the paths that were a marker's: without its file it is none to process either
        self.settle, self.clock = settle, clock
        # (by the path that the listing gives: that of ``given`` may go through a link)
        real = os.path.realpath(directory)
        given = [(os.path.realpath(os.path.dirname(f)), os.path.basename(f)) for f in given]
        given = [os.path.join(directory if where == real else where, name) for where, name in given]
        given = list(dict.fromkeys(f for f in given if markers or os.path.dirname(f) == directory))
        among = set(given)            # (there may be very many)
        if markers:
            markers.given = among
        listed, self._there = self._listed()  # (and the paths of all that the last listing gave)
        # What is known of a file is its state when it was given, or at the start. First that of its markers (none:
        # not here, unless it was given: then the first one says nothing new): if the file is written after this
        # look, its marker is a new one. Then path -> the identities of the file and its pieces; the file that was
        # given last is the last one here.
        self._used = {f: {} for f in given}
        self._used.update((f, now) for f in self._marker if (now := self._marks(f, strict=True)))
        self._known = {i.path: {i.path: identity(i.path, strict=True)} for i in listed if i.path not in among}
        # there already, in step order (a signal may name a file that is not)
        self.skipped = [f for f, state in self._known.items() if state[f] or not self._marker.get(f)]
        self._known.update((f, {f: identity(f)}) for f in given[:-self.PIECES_OF])
        self._known.update((f, _state(f)) for f in given[-self.PIECES_OF:])
        # Of a file with more than one marker, those of its last writing. When another one is written for that,
        # too, that says nothing new. (None: that writing still waits for its first one, unless the file was given.)
        # (Of a file that was given with markers this looks at all pieces once; it will be read as a whole anyway.)
        self._own = {f: _own(now, _state(f) if now and f in among else self._known.get(f))
                     for f, now in self._used.items()}
        self._before = {}             # what giving a file changed in its self._used, as it was before that
        self._last = None             # after scan(last=True): the only files that count
        self._coming = set()          # or those whose marker was there without them, for the first time
        self._final = set()           # and those of which no later writing counts
        self._missed = set()          # what the last _written_again() did not find
        self._open = {}               # path -> what the first look after the stop did not find of a known file
        # The time that counts, for --idle and for a file that stays the same, is that between the looks. What
        # holds up a look, or the listing for longer (a file system that hangs), holds up the writers, too.
        self._now = self._looked = clock()        # (_looked: the end of the last look, by the clock)
        self._failed = False          # the last look
        self.listed_at = self.found_at = None     # in that time: the last look, the last new file
        self._new = {}                # path of those found to be new, since they were last given -> identity
        self._seen = {}               # path -> the identities of its files, and since when
        self.waiting = {}             # path of a new file not given yet -> why
        self.unsure = set()           # those of them, after scan(last=True), that may only have been deleted since
        self.gone = []                # those that waited at the look before and are no longer there
        self.owed = {}                # paths taken back (again) and not given since, in this order

    def scan(self, *, last=False, fresh=True):
        """The Items that have become whole since the last scan, in step order; but before
        them those that were taken back, the one that waits longest first: else others that
        are written again and again would always be before it.
        OSError if the directory cannot be listed: that is not "nothing new".
        ``last``: from the first such scan that can list the directory on, no files but those
        that are there then, and those taken back; what is written again later does not count.
        A known file of which the first did not find all is looked at in the second, too.
        ``fresh``: that scan opens the known files, so that NFS gives their state of now."""
        if not self._failed:
            self._now += self.clock() - self._looked
        self._failed = True
        items = self._scan(last, fresh)
        self._failed, self._looked = False, self.clock()
        return items

    def _listed(self):
        """The files, and the paths of all that is there."""
        items = there(self.directory, self.pattern)
        paths, self._marker = {i.path for i in items}, {}    # (path of a file -> those of its markers)
        if self.markers:
            items, self._marker = self.markers.split(items, self.pattern)
            bare = self.markers.bare(self.directory)         # (now: a link in the marker's path may be moved)
            self._were |= paths & {m for its in self._marker.values() for m in its}
            # (if a marker may have the name of a file, one that has a marker is a file: it was beside a temporary one)
            items = [i for i in items if i.path not in self._were
                     or bare and not paths.isdisjoint(self._marker[i.path])]
        return in_order(items), paths | {i.path for i in items}

    def _marks(self, path, **how):
        """The markers of a file that are there: path -> identity."""
        return {m: now for m in self._marker.get(path, ()) if (now := identity(m, **how))}

    def _scan(self, last, fresh):
        (listed, paths), before = self._listed(), self._there
        self.listed_at, self._there = self._now, paths
        last = last or self._last is not None
        if first := last and self._last is None:
            # (a listing may leave one out, such as a file that is being replaced)
            self._last = paths | self.owed.keys() | {path for path in before - paths if os.path.lexists(path)}
        self.gone = sorted(self.waiting.keys() - self.unsure - paths)
        found, self.waiting, self.unsure = [], {}, set()
        for item in listed:
            if item.path in self._known and item.path not in self._final:
                try:
                    again = self._written_again(item.path, last, fresh)
                except OSError as e:
                    self.waiting[item.path] = f"it cannot be looked at: {e.strerror or e}"
                    continue
                if first and self._missed:    # (what is there may not be found for a moment)
                    self._open[item.path] = self._missed
                elif last:
                    self._final.add(item.path)
                if again:
                    del self._known[item.path]
            if item.path in self._known:
                continue
            if last and item.path not in self._last and self._coming.isdisjoint(self._marker.get(item.path, ())):
                continue
            now = identity(item.path)
            if item.path not in self._new or now not in (None, self._new[item.path]):
                self._new[item.path] = now
                self.found_at = self._now     # (or one that is still being written)
            why = self._not_yet(item.path)
            if why:
                self.waiting[item.path] = why
            else:
                if self.markers:
                    state, marks = self._seen[item.path]
                    self._own[item.path] = own = _own(marks, state, self._used.get(item.path))
                    item = self.markers.item(item.path, own, self.pattern)
                found.append(item)
        if first:
            self._coming = set(self.waiting)
        turn = {path: n for n, path in enumerate(self.owed)}
        found = sorted(in_order(found), key=lambda i: turn.get(i.path, len(turn)))
        for item in found:                    # (here: an error above loses none of them)
            if last:
                self._final.add(item.path)
            self.owed.pop(item.path, None)
            self._new.pop(item.path, None)
            item.found, markers = self._seen.pop(item.path)
            self._known[item.path] = item.found
            if self.markers:
                used = self._used.setdefault(item.path, {})          # (changed in place: it may be long)
                self._before[item.path] = {m: used.get(m) for m in markers}
                used.update(markers)
                self._were.update(markers)    # (one may have come after the listing)
            for path in itertools.islice(reversed(self._known), self.PIECES_OF, self.PIECES_OF + 1):
                self._known[path] = {path: self._known[path][path]}
        return found

    def again(self, path):
        """Take back a file that was given and has changed, or gone, before it was read: wait for it anew."""
        self._known.pop(path, None)
        if path in self._before:              # (its marker counts once more, unless it is older than the file)
            self._used[path].update(self._before.pop(path))
        self.owed[path] = None
        self.waiting[path] = "it has changed" if os.path.lexists(path) else "it went away"

    def _written_again(self, path, last, fresh=True):
        """Whether a known file, one of its pieces or its marker is another one now or has changed.
        One that is gone, or cannot be looked at now, says nothing; but OSError if it cannot at the
        ``last`` look, after which there is no other, or if it has to be compared with a further
        marker, and no other one has changed.
        (With ``fresh`` that opens the files, but of the pieces only those of the file given last:
        there may be very many.) A further marker is for the writing that was processed already, or was
        whole at the start, unless there was none for that; but if the file is not there, it
        may be for a new one: then OSError at the ``last`` look, too (see ``unsure``)."""
        newest = path == next(reversed(self._known))
        fresh = fresh and last
        errors, self._missed = [], set()

        def look(file, fresh):
            state = None
            try:
                state = identity(file, strict=last, fresh=fresh)
            except OSError as e:
                errors.append(e)
            if state is None:
                self._missed.add(file)
            return state
        now, used = {m: s for m in self._marker.get(path, ()) if (s := look(m, fresh))}, self._used.get(path)
        # (or NFS does not show the new writing yet)
        further = {m: s for m, s in now.items() if s != (used or {}).get(m)}
        states = [(look(file, bool(further) or fresh and (newest or file == path)), then)
                  for file, then in self._known[path].items()]
        if changed := {file for file, (state, then) in zip(self._known[path], states) if state not in (then, None)}:
            # (not if one of them was still the same at the first look after the stop: that writing is a later one)
            return changed <= self._open.get(path, changed)
        whole = all(state for state, _ in states)
        processed = further and (path in self._before or path in self.markers.given)
        if further and (own := self._own.get(path)) and states[0][0]:
            # (what is known may be the header only: a marker that is older than a piece is not for this writing.
            # If it was there at the start, also one that is only a little older: better once more than not at all)
            state = {f: identity(f, strict=True, fresh=True) for f in (path, *pieces(path))}
            self._own[path] = _own({m: used.get(m) for m in own}, state, clocks=CLOCKS if processed else 0)
            if not self._own[path]:
                return True
            whole = whole and None not in state.values()
        if further and not processed and not self._own.get(path):
            return True
        # (one that was touched, but is older than the file, could not be looked at when that was given)
        own = _own(further, self._known[path])
        if own and own & self._own[path]:
            return True
        if errors:
            raise errors[0]
        if further and whole:                 # (else they may be for a new writing)
            used.update(further)
            self._own[path] |= own
        elif last and further:
            if processed:                     # (else it was there at the start only)
                self.unsure.add(path)
            raise FileNotFoundError(errno.ENOENT, "it has a new signal, but it is not there, or a piece of it")
        return False

    def _not_yet(self, path):
        """Why the file is not whole, as text, or None. Its content is not enough:
        most formats do not tell, and an old file may be written over in place.
        So it also has to stay the same for ``settle`` seconds, between two looks; or
        it has a marker."""
        why, marks = None, {}
        if self.markers:                      # (looked at first: a later one may be for the next writing)
            marks = {m: identity(m) for m in self._marker[path]}
            why = unmarked(marks, used=self._used.get(path), why=self.markers.none)
        why = why or lacks(path)
        if why is None:
            try:
                now = {f: identity(f) for f in (path, *pieces(path))}
            except OSError as e:
                why = str(e)
            else:
                if marks:
                    why = "it cannot be looked at" if None in now.values() else unmarked(
                        marks, now, self._used.get(path))
        if why:
            self._seen.pop(path, None)
            return why
        if marks:
            self._seen[path] = now, {m: s for m, s in marks.items() if s}
            return None
        before, since = self._seen.get(path, (None, None))
        if now != before or None in now.values():
            self._seen[path] = now, self._now
        else:
            # (time stamps in whole seconds, as on Lustre, do not show a second write in the same one)
            coarse = all(mtime % 10**9 == 0 for *_, mtime, _ in now.values())
            if self._now - since >= self.settle + coarse:
                return None
        return "it may still be written to"
