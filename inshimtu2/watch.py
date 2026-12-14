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

import os
import re
import stat
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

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
    pieces: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)   # path -> file_generation() when handed out


def piece_files(path, partial=False):
    """Paths of the files a VTK XML header names, in order: the pieces of a
    parallel file, or the block files of a .vtm, .vtpd or .vtpc. A header not
    yet complete raises ValueError, or with ``partial`` gives the names so far."""
    if path.endswith(PARALLEL_SUFFIXES):
        tag, attr = "Piece", "Source"
    elif path.endswith(COLLECTION_SUFFIXES):
        tag, attr = "DataSet", "file"
    else:
        return []
    names = []
    try:
        # an XML parser, not a pattern: single quotes, spaces around "=" and
        # entities (p&amp;q.vti) are all valid. Start events: a header cut off
        # after <Piece Source="a.vti"> (not yet closed) names a.vti already
        for _event, elem in ET.iterparse(path, events=("start",)):
            if elem.tag == tag and elem.get(attr):
                names.append(elem.get(attr))
    except ET.ParseError as e:
        if not partial:
            raise ValueError(f"{path}: not complete XML ({e})") from e
    except (LookupError, UnicodeError) as e:
        # an encoding Python does not know: this header is unreadable, which
        # keeps it pending, not the end of the run
        if not partial:
            raise ValueError(f"{path}: cannot read its XML ({e})") from e
    base = os.path.dirname(path)
    return [os.path.join(base, s) for s in names]


# names Inshimtu gives files while deleting (cli): a claim (of an input, or
# of a piece), or a generation set aside unread. Never an input, whatever
# --pattern says
RESERVED = re.compile(r"\.inshimtu-(deleting-(piece-)?|unread-)\d+$")


def _uses_step(template):
    """Whether a marker template has a {step} field, formatted or not
    ({step:04d})."""
    import string
    try:
        return any(f == "step" or (f or "").startswith(("step.", "step["))
                   for _t, f, _s, _c in string.Formatter().parse(template))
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
    a new file (deleting removes the link, not the target)."""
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


def _generation(path):
    """The header's stat and its pieces', to tell a rewrite even when only the
    pieces change. Pieces that cannot be listed or are missing count as unknown.
    OSError if the header changed while its pieces were listed (look again
    later)."""
    before = _stat(path)
    try:
        pieces = piece_files(path)
    except (OSError, ValueError):
        pieces = []
    sig = []
    for f in pieces:
        try:
            sig.append(_stat(f))
        except OSError:
            sig.append(None)
    if _stat(path) != before:
        raise OSError(f"{path} changed while its pieces were listed")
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
            if old is not None:
                return False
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


class Watcher:
    def __init__(self, directory, pattern, *, settle=0.0, marker=None, existing=False,
                 recursive=False, clock=time.time):
        self.directory = directory
        self.rx = re.compile(pattern)
        self.settle = settle
        self.marker = marker
        self.existing = existing
        self.recursive = recursive
        self.clock = clock
        self.done = {}               # path -> generation (header and pieces) when handed out
        self.last_discovery = None   # when a new (or rewritten) matching file was last found
        self._first_seen = {}
        self._pending = set()        # found, not handed out yet (see vanished())
        self._last = {}              # path -> signature at the previous scan
        self._changed_at = {}        # path -> when we last saw that signature change
        self._arrival_step = {}      # path -> step, when the name carries none
        self._arrivals = 0
        self._marker_used = {}       # path -> marker signature that released it last
        self._marker_seen = {}
        self._pieces_named = {}      # header -> (its generation, the piece paths it names)
        self._owners = None          # the last piece_owners() inventory (see there)
        if not existing:
            # Files already there are not new. A snapshot, not an mtime test, so
            # file system clock skew cannot hide new files or let old ones in.
            for path, name in self._candidates():
                m = self.rx.fullmatch(name)
                if m:
                    try:
                        self.done[path] = _generation(path)
                    except OSError:
                        continue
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
        while dirs:
            d = dirs.pop()
            try:
                entries = list(os.scandir(d))
            except OSError:              # gone, or not readable: nothing there
                continue
            for e in entries:
                try:
                    if recursive and e.is_dir(follow_symlinks=False):
                        dirs.append(e.path)
                    elif e.is_file() and not RESERVED.search(e.name):
                        yield e.path, e.name
                except OSError:
                    continue

    def _matches(self):
        out = []
        # name order (numbers by value), so files without a step in the name
        # are numbered and processed in the order their names give
        for path, name in sorted(self._candidates(), key=lambda c: _natural(c[0])):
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
                del self.done[path]
                self._first_seen.pop(path, None)
                self._arrival_step.pop(path, None)
            out.append((path, m))
        return out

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
        pieces = piece_files(path)
        for f in pieces:
            # a FIFO (or a device) named as a piece: opening it to check or
            # read it could wait for a writer forever
            if not stat.S_ISREG(os.stat(f).st_mode):
                raise OSError(f"{f} is not a regular file")
        sig = self._signature([path] + pieces)
        if sig[0] != before:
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
            for f in files:
                if f.endswith(XML_SUFFIXES) and not xml_complete(f):
                    return False, pieces, sig
            if self.marker:
                return self._marker_ok(path, step, files), pieces, sig
        except (OSError, ValueError):
            return False, [], None
        if self._last.get(path) != sig:
            # Time changes by our own clock, not the file's mtime: a file
            # system whose clock runs ahead must not hold files back forever.
            self._last[path] = sig
            self._changed_at[path] = now
            return False, pieces, sig
        return now - self._changed_at[path] >= self.settle, pieces, sig

    def scan(self, *, force=False):
        """Return newly ready items, sorted by step. ``force`` skips the
        stability wait (not the completeness checks): used for replay."""
        now = self.clock()
        ready = []
        # a file handed out that is gone now: one put there later is new, even
        # with the same inode, size and time (a freed inode reused within one
        # tick of the file system's clock)
        for path in [p for p in self.done if not os.path.lexists(p)]:
            self.forget(path)
        for path, m in self._matches():
            if path not in self._first_seen:
                self._first_seen[path] = now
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
            self._changed_at.pop(path, None)
            if path in self._marker_seen:
                self._marker_used[path] = self._marker_seen.pop(path)
            ready.append(Item(path=path, step=step, time=_number(m.groupdict().get("time")),
                              # when it passed, not when the scan began: a
                              # drain's deadline is judged by this
                              first_seen=self._first_seen[path], ready_at=self.clock(),
                              pieces=pieces,
                              stats=handed))
        ready.sort(key=lambda it: (it.step, it.path))
        return ready

    def forget(self, path):
        """``path`` was handed out and is gone (deleted by --delete, say): a
        file put there later is a new one, whatever its stat."""
        self.done.pop(path, None)
        self._first_seen.pop(path, None)
        self._arrival_step.pop(path, None)

    def _complete_only(self, path, step=None):
        """(complete, pieces, signature checked): replay's check, no waiting for
        files to settle; a configured marker is still required."""
        try:
            pieces, sig = self._snapshot(path)       # OSError if a piece is missing
            for f in [path] + pieces:
                if f.endswith(XML_SUFFIXES) and not xml_complete(f):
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

    def piece_owners(self, fresh=False):
        """{real path of a piece: headers there now that name it}, for every
        VTK header in the directory, whether ``--pattern`` matches it or not.
        With --delete, a piece another header names is not deleted. Every
        subdirectory, with or without --recursive: cleanup follows a step's
        pieces into them, and a header there may name the same piece.

        Cheap to call before every file a cleanup deletes. The names a header
        gives are parsed once per generation of it. The tree is walked again
        (and every name looked up again) only if a directory in it or one of
        its headers changed since the last walk (or a directory changed in the
        last seconds, where a coarse mtime could hide it): a link in the tree
        changed is a directory changed. A name that leads through a link or
        out of the tree is looked up again with ``fresh`` too (a cleanup asks
        so when it starts): what it passes through outside the tree can change
        unseen. (One changed outside the tree during a cleanup is not seen.)"""
        cached = self._owners
        if cached is None or not self._owners_still(cached):
            cached = self._walk_owners()
        elif fresh and cached[3]:
            cached = cached[:4] + (cached[4], self._merge(cached[2], cached[3]))
            self._owners = cached
        return cached[5]

    @staticmethod
    def _merge(stable, volatile):
        """``stable`` plus where each (header, name) of ``volatile`` leads now."""
        if not volatile:
            return stable
        owners = {k: set(v) for k, v in stable.items()}
        for header, f in volatile:
            owners.setdefault(os.path.realpath(f), set()).add(header)
        return owners

    def _walk_owners(self):
        dirs, headers, named = {}, {}, {}
        stack = [self.directory]
        while stack:
            d = stack.pop()
            try:
                dirs[d] = os.stat(d).st_mtime_ns
                entries = list(os.scandir(d))
            except OSError:
                continue
            for e in entries:
                try:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                        continue
                    if (not e.name.endswith(PARALLEL_SUFFIXES + COLLECTION_SUFFIXES)
                            or RESERVED.search(e.name) or not e.is_file()):
                        continue
                    gen = _stat(e.path)
                    hit = self._pieces_named.get(e.path)
                    if hit is None or hit[0] != gen:
                        hit = (gen, piece_files(e.path, partial=True))
                except (OSError, ValueError):
                    continue
                named[e.path] = hit
                headers[e.path] = gen
        self._pieces_named = named           # headers gone since are dropped
        # a name in the tree reached without links: its real path is the
        # tree's real path plus the same rest, and stays so while no directory
        # in the tree changes; any other is looked up at every call
        top = os.path.abspath(self.directory)
        top_real = os.path.realpath(self.directory)
        stable, volatile = {}, []
        for header, (_gen, pieces) in named.items():
            for f in pieces:
                real, plain = os.path.realpath(f), os.path.abspath(f)
                rel = os.path.relpath(plain, top)
                if rel.startswith(os.pardir) or real != os.path.join(top_real, rel):
                    volatile.append((header, f))   # (only where it leads now counts)
                else:
                    stable.setdefault(real, set()).add(header)
        self._owners = (dirs, headers, stable, volatile, time.time_ns(),
                        self._merge(stable, volatile))
        return self._owners

    def _owners_still(self, cached):
        """Whether nothing an inventory saw has changed since."""
        dirs, headers, _stable, _volatile, taken, _owners = cached
        try:
            for d, mtime in dirs.items():
                now = os.stat(d).st_mtime_ns
                if now != mtime or now >= taken - 2_000_000_000:
                    return False
            for h, gen in headers.items():
                if _stat(h) != gen:
                    return False
        except OSError:
            return False
        return True

    def waiting(self):
        """Paths that match but are not ready yet."""
        return [p for p, _m in self._matches()]

    def waiting_steps(self):
        """The steps of the files that match but are not ready yet."""
        return [self._step(m, p) for p, m in self._matches()]

    def vanished(self):
        """Files found but never handed out that are no longer there, each
        reported once: they were never visualized."""
        gone = sorted(p for p in self._pending if not os.path.lexists(p))
        for p in gone:
            self._pending.discard(p)
            self._first_seen.pop(p, None)
            self._arrival_step.pop(p, None)  # a later file there is a new arrival
            self._last.pop(p, None)
            self._changed_at.pop(p, None)
        return gone
