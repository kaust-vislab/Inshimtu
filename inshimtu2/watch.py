"""Find the files a simulation writes and decide when each one is complete.

A file is *ready* when every check below passes:

* its name matches the pattern (``re.fullmatch`` on the base name);
* for a parallel VTK header (``.pvti``, ``.pvtu``, ...) every piece it names exists,
  and for a ``.vtm``/``.vtpd``/``.vtpc`` every block file it names;
* for VTK XML files (header and pieces) the file ends with ``</VTKFile>``;
* with a marker template, the marker file exists, is not older than the file, and
  is not the marker that released the previous write of this name; otherwise the file and its pieces
  kept the same size and modification time over one scan, and have not changed
  for ``settle`` seconds (by Inshimtu's clock, so file system clock skew does not matter).

The step comes from the named group ``step`` in the pattern, else from group 1,
else from the order of arrival. The time comes from the named group ``time``, if any.
"""
from __future__ import annotations

import errno
import os
import re
import stat
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from . import legacy

XML_SUFFIXES = (".vti", ".vtr", ".vts", ".vtu", ".vtp", ".vtm",
                ".pvti", ".pvtr", ".pvts", ".pvtu", ".pvtp", ".vtpd", ".vtpc")
PARALLEL_SUFFIXES = (".pvti", ".pvtr", ".pvts", ".pvtu", ".pvtp")
COLLECTION_SUFFIXES = (".vtm", ".vtpd", ".vtpc")
XML_END = b"</VTKFile>"


@dataclass
class Item:
    path: str
    step: int
    time: float | None = None
    first_seen: float = 0.0          # wall time the name was first matched
    ready_at: float = 0.0            # wall time it was found ready
    # wall time this generation was first seen complete (then settled
    # unchanged until ready_at); 0: not known (ready_at stands for it)
    complete_at: float = 0.0
    found: int = 0                   # its discovery's number (Watcher.found; 0: not known)
    at_start: bool = False           # there when the watch started (--existing): not an arrival
    pieces: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)   # path -> file_generation() when handed out


def piece_files(path):
    """Paths of the files a VTK XML header names, in order: the pieces of a
    parallel file, or the block files of a .vtm, .vtpd or .vtpc. A header not
    yet complete, or whose encoding cannot be read, raises ValueError."""
    if path.endswith(PARALLEL_SUFFIXES):
        tag, attr = "Piece", "Source"
    elif path.endswith(COLLECTION_SUFFIXES):
        tag, attr = "DataSet", "file"
    else:
        return []
    names = []
    # opened without waiting, and only a regular file read: a FIFO put in the
    # header's place would block the parse (and the run) for good
    f = os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb")
    try:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise OSError(f"{path} is not a regular file")
        # an XML parser, not a pattern: single quotes, spaces around "=" and
        # entities (p&amp;q.vti) are all valid
        for _event, elem in ET.iterparse(f, events=("start",)):
            if elem.tag == tag and elem.get(attr):
                names.append(elem.get(attr))
    except ET.ParseError as e:
        raise ValueError(f"{path}: not complete XML ({e})") from e
    except (LookupError, UnicodeError) as e:
        # an encoding Python does not know: this header is unreadable, which
        # keeps it pending, not the end of the run
        raise ValueError(f"{path}: cannot read its XML ({e})") from e
    finally:
        f.close()
    base = os.path.dirname(path)
    return [os.path.join(base, s) for s in names]


def _uses_step(template):
    """Whether a marker template has a {step} field, formatted or not
    ({step:04d})."""
    import string

    def fields(text, depth=0):
        # a format spec can hold fields too: {path:{step}}
        for _t, f, spec, _c in string.Formatter().parse(text):
            if f is not None:
                yield f
            if spec and depth < 2:
                yield from fields(spec, depth + 1)
    try:
        return any(f == "step" or f.startswith(("step.", "step[")) for f in fields(template))
    except ValueError:
        return False


def _natural(text):
    # isdecimal, not isdigit: "²" is a digit int() refuses, and one such name
    # must not stop discovery for the whole directory
    return [(0, int(t), "") if t.isdecimal() else (1, 0, t) for t in re.split(r"(\d+)", text)]


def _number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _stat(path, dir_fd=None):
    """Which generation of a file this is: (device, inode, size, mtime). The
    inode tells an atomic replacement that kept the size and the time. For a
    symbolic link, the link's own inode too: a new link to the same target is
    a new file (replacing a link changes the link, not the target)."""
    st = os.stat(path, dir_fd=dir_fd)
    gen = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    link = os.lstat(path, dir_fd=dir_fd)
    if stat.S_ISLNK(link.st_mode):
        gen += (link.st_ino,)
    return gen


file_generation = _stat


def stats(files):
    """The generation (``_stat``) of each file."""
    return {f: _stat(f) for f in files}


def all_pieces(path, tolerant=False, headers=None):
    """``piece_files(path)``, as it lists them, followed by the pieces of
    those that are headers in turn (a .vtm naming a .pvti). Each header is
    followed once: one naming itself, or one that names it, does not loop.
    A nested header missing or not complete raises, or with ``tolerant`` is
    listed without its pieces. ``headers``: a dict given gets each nested
    header's generation, taken before it was read."""
    out, followed = [], {os.path.realpath(path)}

    def walk(header):
        pieces = piece_files(header)
        out.extend(pieces)
        for f in pieces:
            if f.endswith(PARALLEL_SUFFIXES + COLLECTION_SUFFIXES):
                real = os.path.realpath(f)
                if real in followed:
                    continue
                followed.add(real)
                try:
                    if headers is not None:
                        headers[f] = _stat(f)
                    walk(f)
                except (OSError, ValueError):
                    if not tolerant:
                        raise
    walk(path)
    return out


def _generation(path):
    """The header's stat and its pieces', to tell a rewrite even when only the
    pieces change. Pieces that cannot be listed or are missing count as unknown.
    OSError if the header changed while its pieces were listed (look again
    later)."""
    before = _stat(path)
    nested = {}
    try:
        # a nested header not there yet: listed (unknown), the rest kept
        pieces = all_pieces(path, tolerant=True, headers=nested)
    except (OSError, ValueError):
        pieces = []
    sig = []
    for f in pieces:
        try:
            sig.append(_stat(f))
        except OSError:
            sig.append(None)
    if _stat(path) != before or any(sig[i] != nested[f] for i, f in enumerate(pieces)
                                    if f in nested and sig[i] is not None):
        raise OSError(f"{path} (or a header it names) changed while its pieces were listed")
    return before, pieces, tuple(sig)


def _unchanged(path, gen):
    header, pieces, sig = gen
    if _stat(path) != header:
        return False
    for f, old in zip(pieces, sig):
        try:
            if _stat(f) != old:
                return False
        except OSError:
            # a piece gone (old output cleaned up, pieces first): the same
            # step, already handed out, not a new one; a piece put back is
            continue
    return True


def xml_complete(path):
    """True if a VTK XML file ends with its closing tag (trailing white space
    allowed, however much): the tag's text earlier in an unfinished file does
    not count."""
    try:
        # never waits: a FIFO is not complete (nor read), whatever names it
        f = os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb")
        with f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return False
            end = f.seek(0, os.SEEK_END)
            tail = b""
            while end > 0:
                # back a block at a time: past trailing white space, until
                # the text before it is long enough to hold the tag
                start = max(0, end - 4096)
                f.seek(start)
                tail = f.read(end - start) + tail
                end = start
                body = tail.rstrip()
                if not body:
                    tail = b""                   # white space only, so far
                elif len(body) >= len(XML_END) or end == 0:
                    return body.endswith(XML_END)
            return False
    except OSError:
        return False


def _complete(f):
    """Whether a file's own content says it is complete: VTK XML (its closing
    tag) and legacy VTK (every section whole); other formats cannot say.
    ``legacy.UNTERMINATED``: maybe (see there)."""
    if f.endswith(XML_SUFFIXES):
        return xml_complete(f)
    if f.lower().endswith(".vtk"):
        verdict = legacy.complete(f)
        return verdict if verdict == legacy.UNTERMINATED else verdict is not False
    return True


# errors that say a path is not there, or leads nowhere (a link to nothing, a
# link loop): not an input. Any other is not taken for "nothing there"
_NOT_THERE = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP)


class ListingError(OSError):
    """The watched directory (or a subdirectory) could not be listed: not
    the same as finding nothing there."""


def _gone(path):
    """Whether ``path`` is no longer an input: not there, or not a regular
    file (a dangling link, a directory, a FIFO). Any other error (EACCES,
    ESTALE, EIO) tells nothing: it is not taken for gone."""
    try:
        return not stat.S_ISREG(os.stat(path).st_mode)
    except OSError as e:
        return e.errno in _NOT_THERE


def _start_generation(path):
    """The generation of a file there at the start; None if it went, or was
    rewritten while its pieces were listed: either way one there later is
    new. Any other error stops the start (ListingError): a file there that
    cannot be told apart later would be taken for new, or for old, at random."""
    try:
        return _generation(path)
    except OSError as e:
        if e.errno is None or e.errno in _NOT_THERE:
            return None
        raise ListingError(e.errno, f"cannot look at {path}: {e.strerror}", path) from e


class Watcher:
    def __init__(self, directory, pattern, *, settle=0.0, marker=None, existing=False,
                 recursive=False, clock=time.time, strict=False, report=None):
        self.directory = directory
        # strict (replay): a listing error ends the run; otherwise a pass
        # that cannot list is skipped (reported once), never read as empty
        self.strict = strict
        self.report = report or (lambda m: print(f"inshimtu2: {m}", file=sys.stderr, flush=True))
        self._listing_failed = None
        self.rx = re.compile(pattern)
        self.settle = settle
        self.marker = marker
        self.existing = existing
        self.recursive = recursive
        self.clock = clock
        self.done = {}               # path -> generation (header and pieces) when handed out
        # when a matching file was last found, other than one there at the
        # start (--existing): what --idle and --slurm-job take as an arrival
        self.last_discovery = None
        self._at_start = {}          # --existing: path -> generation there at the start, not yet found
        self._found_at_start = set()  # ... and found (until it goes)
        self._first_seen = {}
        # discoveries are numbered: what a failure counted covers the ones
        # found up to then (Schedule), and a later one is a new input
        self.found = 0
        self._found_no = {}          # path -> the number of its current discovery
        self.vanished_found = {}     # path -> that number, for what vanished() reported
        self._pending = set()        # found, not handed out yet (see vanished())
        self._went = set()           # ... and missing from a listing since (gone then)
        self._last = {}              # path -> signature at the previous scan
        self._changed_at = {}        # path -> when we last saw that signature change
        self._settle_of = {}         # path -> the settle time its last check asked
        self._arrival_step = {}      # path -> step, when the name carries none
        self._arrivals = 0
        self._marker_used = {}       # path -> marker signature that released it last
        self._marker_seen = {}
        # (what is there at the start must be known: a listing or stat error
        # here stops the run, see ListingError and _start_generation)
        if existing:
            for path, name in self._candidates():
                if self.rx.fullmatch(name):
                    gen = _start_generation(path)
                    if gen is not None:      # (gone already: one there later is new)
                        self._at_start[path] = gen

        else:
            # Files already there are not new. A snapshot, not an mtime test, so
            # file system clock skew cannot hide new files or let old ones in.
            for path, name in self._candidates():
                m = self.rx.fullmatch(name)
                if m:
                    gen = _start_generation(path)
                    if gen is None:
                        continue
                    self.done[path] = gen
                    if marker:
                        # its marker is old too: a replacement needs a new one
                        step = self._name_step(m)
                        if step is not None or not _uses_step(marker):
                            try:
                                st = os.stat(self._marker_path(path, step))
                                self._marker_used[path] = (st.st_ino, st.st_size, st.st_mtime_ns)
                            except OSError:
                                pass

    # -- discovery ---------------------------------------------------------
    def _candidates(self, recursive=None):
        """(path, name) of the regular files (or links to one) in the
        directory, and with ``recursive`` (default: --recursive) in its
        subdirectories, not following links to directories. Not a FIFO or a
        device: opening one could block the scan for good."""
        recursive = self.recursive if recursive is None else recursive
        dirs = [self.directory]
        out = []
        while dirs:
            d = dirs.pop()
            try:
                entries = list(os.scandir(d))
            except OSError as e:
                # not there (yet, or a subdirectory removed during the scan):
                # nothing in it. Any other error is not "empty"
                if e.errno in _NOT_THERE:
                    continue
                raise ListingError(e.errno, f"cannot list {d}: {e.strerror}", d) from e
            for e in entries:
                try:
                    if recursive and e.is_dir(follow_symlinks=False):
                        dirs.append(e.path)
                    elif e.is_file():
                        out.append((e.path, e.name))
                except OSError as err:
                    if err.errno in _NOT_THERE:
                        continue         # (went during the scan)
                    raise ListingError(err.errno, f"cannot look at {e.path}: {err.strerror}",
                                       e.path) from err
        return out

    def _matches(self):
        """(matches, rewritten, listed_at): the matching paths not handed out
        (or handed out and rewritten since: those are in ``rewritten`` too),
        and when the listing saw them. Changes nothing (scan() records)."""
        # name order (numbers by value), so files without a step in the name
        # are numbered and processed in the order their names give
        listing = sorted(self._candidates(), key=lambda c: _natural(c[0]))
        listed_at = self.clock()             # when these files were seen
        out, rewritten = [], []
        for path, name in listing:
            m = self.rx.fullmatch(name)
            if not m:
                continue
            if path in self.done:
                try:
                    if _unchanged(path, self.done[path]):
                        continue
                except OSError:
                    continue
                # rewritten since we handed it out (a simulation that overwrites
                # its output each step, or only its pieces): it is a new file
                rewritten.append(path)
            out.append((path, m))
        return out, rewritten, listed_at

    def _listed(self):
        """_matches(), or None when the directory could not be listed (strict:
        the error is raised; otherwise reported once, and this pass skipped)."""
        try:
            got = self._matches()
        except ListingError as e:
            if self.strict:
                raise
            if self._listing_failed != str(e):
                self._listing_failed = str(e)
                self.report(f"{e} (looking again next pass)")
            return None
        if self._listing_failed is not None:
            self._listing_failed = None
            self.report(f"{self.directory} can be listed again")
        return got

    # -- readiness ---------------------------------------------------------
    def _signature(self, files):
        return tuple(_stat(f) for f in files)

    def _marker_path(self, path, step):
        stem = os.path.splitext(os.path.basename(path))[0]
        return self.marker.format(path=path, dir=os.path.dirname(path), stem=stem, step=step)

    def _snapshot(self, path):
        """(pieces, signature of the file and its pieces), with the piece list
        read from the generation the signature describes."""
        before = _stat(path)
        nested = {}
        pieces = all_pieces(path, headers=nested)   # a header's headers' too
        for f in pieces:
            # a FIFO (or a device) named as a piece: opening it to check or
            # read it could wait for a writer forever
            if not stat.S_ISREG(os.stat(f).st_mode):
                raise OSError(f"{f} is not a regular file")
        sig = self._signature([path] + pieces)
        if sig[0] != before or any(sig[1 + i] != nested[f]
                                   for i, f in enumerate(pieces) if f in nested):
            raise OSError("rewritten while its piece list was read")
        return pieces, sig

    def _marker_ok(self, path, step, files):
        """Whether the marker releases ``files``: it must be newer than the
        file (a file rewritten under the same name still has the previous
        step's marker beside it), and a marker counts once (file clocks can put
        a rewrite in the same second as the marker that released the previous
        write)."""
        try:
            st = os.stat(self._marker_path(path, step))
            msig = (st.st_ino, st.st_size, st.st_mtime_ns)
            ok = (st.st_mtime_ns >= max(os.stat(f).st_mtime_ns for f in files)
                  and msig != self._marker_used.get(path))
        except OSError:
            return False
        if ok:
            self._marker_seen[path] = msig     # used once the file is handed out
        return ok

    def _is_ready(self, path, step, now):
        """(ready, pieces, signature checked)."""
        try:
            pieces, sig = self._snapshot(path)
            files = [path] + pieces
            settle = self.settle
            for f in files:
                ok = _complete(f)
                if not ok:
                    return False, pieces, sig
                if ok == legacy.UNTERMINATED:
                    # its last value may still be being written: unchanged a
                    # while by our clock first (a marker says it is finished)
                    settle = max(settle, legacy.UNTERMINATED_SETTLE)
            if self.marker:
                return self._marker_ok(path, step, files), pieces, sig
        except (OSError, ValueError):
            return False, [], None
        if self._last.get(path) != sig:
            # Time changes by our own clock, not the file's mtime: a file
            # system whose clock runs ahead must not hold files back forever.
            # when this signature was seen, not when the scan began: a long
            # scan must not count as time the file was seen unchanged
            self._last[path] = sig
            self._changed_at[path] = self.clock()
            return False, pieces, sig
        self._settle_of[path] = settle
        return self.clock() - self._changed_at[path] >= settle, pieces, sig

    def scan(self, *, force=False):
        """Return newly ready items, sorted by step. ``force`` skips the
        stability wait (not the completeness checks): used for replay."""
        ready = []
        # a file handed out that is gone now: one put there later is new, even
        # with the same inode, size and time (a freed inode reused within one
        # tick of the file system's clock)
        for path in [p for p in self.done if _gone(p)]:
            self.forget(path)
        listed = self._listed()
        if listed is None:
            return []
        matches, rewritten, now = listed
        # a pending file a whole listing did not show went: that one is gone,
        # though a new file may be there by the time vanished() looks
        self._went |= self._pending - {path for path, _m in matches}
        for path in rewritten:
            # a new generation of a handed-out file: a new discovery, not
            # one there at the start
            del self.done[path]
            self._first_seen.pop(path, None)
            self._arrival_step.pop(path, None)
            self._found_at_start.discard(path)
        for path, m in matches:
            if path not in self._first_seen:
                # discovered now (when the listing saw it). There at the
                # start (--existing): not an arrival while it is that file
                self._first_seen[path] = now
                if path in self._at_start:
                    self._found_at_start.add(path)
                else:
                    self.last_discovery = now
                self.found += 1
                self._found_no[path] = self.found
            if path in self._found_at_start:
                # still the start-up generation? Replaced while pending (or
                # completed in place) is an arrival, whenever it happens
                try:
                    same = _generation(path) == self._at_start[path]
                except OSError:
                    same = True              # (cannot tell now: next pass)
                if not same:
                    self._found_at_start.discard(path)
                    del self._at_start[path]
                    self.last_discovery = now
            self._pending.add(path)
            step = self._step(m, path)
            if force:
                ok, pieces, checked = self._complete_only(path, step)
            else:
                ok, pieces, checked = self._is_ready(path, step, now)
            if not ok:
                continue
            try:
                handed = stats([path] + pieces)
            except OSError:
                continue                     # gone since the check: still pending
            if tuple(handed[f] for f in [path] + pieces) != checked:
                # rewritten between the readiness check and now, in any mode:
                # not the generation that passed it; look again next scan
                self._last.pop(path, None)
                continue
            # done only now that the hand-off succeeded, and from the same stats
            self.done[path] = (handed[path], pieces, tuple(handed[f] for f in pieces))
            self._pending.discard(path)
            self._last.pop(path, None)
            ready_at = self.clock()
            # complete: unchanged since it last changed, for the settle time
            # (when it was first seen ready, not when a later scan got to it)
            complete_at = min(ready_at, self._changed_at.pop(path, ready_at)
                              + self._settle_of.pop(path, 0.0))
            if path in self._marker_seen:
                self._marker_used[path] = self._marker_seen.pop(path)
            ready.append(Item(path=path, step=step, time=_number(m.groupdict().get("time")),
                              # when it passed, not when the scan began: a
                              # drain's deadline is judged by this
                              first_seen=self._first_seen[path], ready_at=ready_at,
                              complete_at=complete_at,
                              found=self._found_no.get(path, 0),
                              # handed out as the start-up generation itself
                              at_start=(path in self._found_at_start
                                        and self._at_start.pop(path, None) is not None),
                              pieces=pieces,
                              stats=handed))
        ready.sort(key=lambda it: (it.step, it.path))
        return ready

    def forget(self, path):
        """``path`` was handed out and is gone (removed by the simulation,
        say): a file put there later is a new one, whatever its stat."""
        self.done.pop(path, None)
        self._first_seen.pop(path, None)
        self._found_no.pop(path, None)       # a file there later is another discovery
        self._found_at_start.discard(path)
        self._at_start.pop(path, None)
        self._arrival_step.pop(path, None)

    def _complete_only(self, path, step=None):
        """(complete, pieces, signature checked): replay's check, no waiting for
        files to settle; a configured marker is still required."""
        try:
            pieces, sig = self._snapshot(path)       # OSError if a piece is missing
            for f in [path] + pieces:
                if not _complete(f):
                    return False, pieces, sig
            if self.marker:
                return self._marker_ok(path, step, [path] + pieces), pieces, sig
            return True, pieces, sig
        except (OSError, ValueError):
            return False, [], None

    def _name_step(self, m):
        """The step the name carries, or None."""
        gd = m.groupdict()
        if "step" in gd:
            text = gd["step"]
        elif m.groups() and 1 not in self.rx.groupindex.values():
            text = m.group(1)               # group 1, unless it is a named group
        else:
            text = None
        try:
            return int(text)
        except (TypeError, ValueError):
            return None

    def _step(self, m, path):
        step = self._name_step(m)
        if step is not None:
            return step
        if path not in self._arrival_step:
            self._arrival_step[path] = self._arrivals
            self._arrivals += 1
        return self._arrival_step[path]

    def waiting(self):
        """Paths that match but are not ready yet. (If the directory cannot
        be listed now: the ones found and still pending, so a drain does
        not end on a listing that failed.)"""
        listed = self._listed()
        if listed is None:
            return sorted(self._pending)
        return [p for p, _m in listed[0]]

    def found_no(self, path):
        """The number of the discovery of what is at ``path`` now (0: none)."""
        return self._found_no.get(path, 0)

    def waiting_steps(self):
        """The steps of the files that match but are not ready yet (as
        waiting())."""
        listed = self._listed()
        if listed is None:
            return [self._step(self.rx.fullmatch(os.path.basename(p)), p)
                    for p in sorted(self._pending)]
        return [self._step(m, p) for p, m in listed[0]]

    def vanished(self):
        """Files found but never handed out that are no longer there, each
        reported once: they were never visualized."""
        # (an input is a regular file, or a link to one, as found: one that
        # is now a dangling link, a directory or a FIFO is gone too)
        # (an error other than "not there" is not taken for gone: _gone)
        gone = sorted(p for p in self._pending if p in self._went or _gone(p))
        self._went.clear()
        for p in gone:
            self._pending.discard(p)
            self.vanished_found[p] = self._found_no.pop(p, 0)
            self._found_at_start.discard(p)
            self._at_start.pop(p, None)      # a file there later is new
            self._first_seen.pop(p, None)
            self._arrival_step.pop(p, None)  # a later file there is a new arrival
            self._last.pop(p, None)
            self._changed_at.pop(p, None)
            self._settle_of.pop(p, None)
        return gone
