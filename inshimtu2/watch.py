"""Find the files a simulation writes and decide when each one is complete.

A file is *ready* when every check below passes:

* its name matches the pattern (``re.fullmatch`` on the base name);
* for a parallel VTK header (``.pvti``, ``.pvtu``, ...) every piece it names exists;
* for VTK XML files (header and pieces) the file ends with ``</VTKFile>``;
* with a marker template, the marker file exists; otherwise the file and its pieces
  kept the same size and modification time over one scan, and have not changed
  for ``settle`` seconds (by Inshimtu's clock, so file system clock skew does not matter).

The step comes from the named group ``step`` in the pattern, else from group 1,
else from the order of arrival. The time comes from the named group ``time``, if any.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

XML_SUFFIXES = (".vti", ".vtr", ".vts", ".vtu", ".vtp", ".vtm",
                ".pvti", ".pvtr", ".pvts", ".pvtu", ".pvtp", ".vtpd", ".vtpc")
PARALLEL_SUFFIXES = (".pvti", ".pvtr", ".pvts", ".pvtu", ".pvtp")
XML_END = b"</VTKFile>"


@dataclass
class Item:
    path: str
    step: int
    time: float | None = None
    first_seen: float = 0.0          # wall time the name was first matched
    ready_at: float = 0.0            # wall time it was found ready
    pieces: list = field(default_factory=list)


def piece_files(path):
    """Paths of the pieces a parallel VTK XML header names, in piece order."""
    if not path.endswith(PARALLEL_SUFFIXES):
        return []
    with open(path, "r", errors="replace") as f:
        text = f.read()
    base = os.path.dirname(path)
    return [os.path.join(base, s) for s in re.findall(r'<Piece\b[^>]*\bSource="([^"]+)"', text)]


def _stat(path):
    st = os.stat(path)
    return st.st_size, st.st_mtime_ns


def xml_complete(path):
    """True if a VTK XML file has been written to its closing tag."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 256))
            return XML_END in f.read()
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
        self.done = {}               # path -> (size, mtime) when handed out
        self._first_seen = {}
        self._last = {}              # path -> signature at the previous scan
        self._changed_at = {}        # path -> when we last saw that signature change
        self._arrival_step = {}      # path -> step, when the name carries none
        self._arrivals = 0
        if not existing:
            # Files already there are not new. A snapshot, not an mtime test, so
            # file system clock skew cannot hide new files or let old ones in.
            for path, name in self._candidates():
                if self.rx.fullmatch(name):
                    try:
                        self.done[path] = _stat(path)
                    except OSError:
                        pass

    # -- discovery ---------------------------------------------------------
    def _candidates(self):
        if self.recursive:
            for root, _dirs, files in os.walk(self.directory):
                for name in files:
                    yield os.path.join(root, name), name
        else:
            try:
                entries = list(os.scandir(self.directory))
            except FileNotFoundError:
                return
            for e in entries:
                if e.is_file():
                    yield e.path, e.name

    def _matches(self):
        out = []
        for path, name in self._candidates():
            m = self.rx.fullmatch(name)
            if not m:
                continue
            if path in self.done:
                try:
                    if _stat(path) == self.done[path]:
                        continue
                except OSError:
                    continue
                # rewritten since we handed it out (a simulation that overwrites
                # its output each step): it is a new file
                del self.done[path]
                self._first_seen.pop(path, None)
                self._arrival_step.pop(path, None)
            out.append((path, m))
        return out

    # -- readiness ---------------------------------------------------------
    def _signature(self, files):
        sig = []
        for f in files:
            st = os.stat(f)
            sig.append((st.st_size, st.st_mtime_ns))
        return tuple(sig)

    def _marker_path(self, path, step):
        stem = os.path.splitext(os.path.basename(path))[0]
        return self.marker.format(path=path, dir=os.path.dirname(path), stem=stem, step=step)

    def _is_ready(self, path, step, now):
        try:
            pieces = piece_files(path)
            files = [path] + pieces
            for f in files:
                if f.endswith(XML_SUFFIXES) and not xml_complete(f):
                    return False, pieces
            if self.marker:
                # the marker must be newer than the file: a file rewritten under
                # the same name still has the previous step's marker beside it
                mk = self._marker_path(path, step)
                try:
                    newer = os.stat(mk).st_mtime_ns >= max(os.stat(f).st_mtime_ns for f in files)
                except OSError:
                    newer = False
                return newer, pieces
            sig = self._signature(files)
        except (OSError, ValueError):
            return False, []
        if self._last.get(path) != sig:
            # Time changes by our own clock, not the file's mtime: a file
            # system whose clock runs ahead must not hold files back forever.
            self._last[path] = sig
            self._changed_at[path] = now
            return False, pieces
        return now - self._changed_at[path] >= self.settle, pieces

    def scan(self, *, force=False):
        """Return newly ready items, sorted by step. ``force`` skips the
        stability wait (not the completeness checks): used for replay."""
        now = self.clock()
        ready = []
        for path, m in self._matches():
            if path not in self._first_seen:
                self._first_seen[path] = now
            step = self._step(m, path)
            if force:
                ok, pieces = self._complete_only(path)
            else:
                ok, pieces = self._is_ready(path, step, now)
            if not ok:
                continue
            try:
                self.done[path] = _stat(path)
            except OSError:
                continue
            self._last.pop(path, None)
            self._changed_at.pop(path, None)
            t = m.groupdict().get("time")
            ready.append(Item(path=path, step=step, time=float(t) if t is not None else None,
                              first_seen=self._first_seen[path], ready_at=now, pieces=pieces))
        ready.sort(key=lambda it: (it.step, it.path))
        return ready

    def _complete_only(self, path):
        try:
            pieces = piece_files(path)
            for f in [path] + pieces:
                if not os.path.exists(f):
                    return False, pieces
                if f.endswith(XML_SUFFIXES) and not xml_complete(f):
                    return False, pieces
            return True, pieces
        except (OSError, ValueError):
            return False, []

    def _step(self, m, path):
        gd = m.groupdict()
        if gd.get("step") is not None:
            return int(gd["step"])
        if m.groups() and m.group(1) is not None and "step" not in gd:
            try:
                return int(m.group(1))
            except ValueError:
                pass
        if path not in self._arrival_step:
            self._arrival_step[path] = self._arrivals
            self._arrivals += 1
        return self._arrival_step[path]

    def waiting(self):
        """Paths that match but are not ready yet."""
        return [p for p, _m in self._matches()]
