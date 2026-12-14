"""Whether a legacy VTK file (``.vtk``) is complete.

VTK's legacy reader gives no sign of a file that ends early: a data set cut
inside its point data comes back with every point and a full-length array,
most of it never read, and no error (probed with VTK 9.6, ASCII and binary).
So the watcher checks a legacy file itself before it is read: it follows the
file's sections (each says how many values follow) and checks the file is
long enough for every one. In a binary file the data is skipped by its size;
in an ASCII file its values are counted. The sections, their values and
what is always written together follow VTK 9.7.2's vtkDataWriter and the
type-specific writers (ParaView 6.2.1).

``complete(path)`` is True when every section the file declares is whole,
False when one ends early (or the file is not a legacy VTK file), and None
when the file holds something this does not follow (a data set type or
section it does not know): such a file is read as before, with only ``--settle`` or
``--marker`` to say it is complete. A file whose last line has no newline,
all its values there, is ``UNTERMINATED``: VTK reads it, but a writer may be
in the middle of its last value. ``long`` values, whose size is the
writer's platform's, are taken at the size after which the next section, or
the next array of a FIELD block, starts. One cut cannot be told from such a file
without its final newline: a ``long`` array cut at exactly half its length
(UNTERMINATED, so the watcher still waits for it to stay unchanged).

One case cannot be seen: a file cut exactly between two sections looks like a
complete file with fewer arrays. Writing the file under another name and
renaming it, or a ``--marker``, rules that out.
"""
import os
import stat

SIZES = {"bit": None, "char": 1, "signed_char": 1, "unsigned_char": 1, "short": 2,
         "unsigned_short": 2, "int": 4, "unsigned_int": 4, "float": 4, "double": 8,
         "vtktypeint64": 8, "vtktypeuint64": 8, "vtktypeint32": 4, "vtktypeuint32": 4,
         # vtkDataWriter writes vtkIdType as 4 bytes (it copies it to an int
         # array; the reader reads int); long's size is the writer's
         # platform's: the one after which the next section starts
         "vtkidtype": 4, "long": (4, 8), "unsigned_long": (4, 8)}
# arrays of a value per line (ASCII), or of length-prefixed values (binary
# strings); a variant is a "type value" line in both
TEXT_TYPES = {"string", "utf8_string", "variant"}
# every type name vtkDataWriter gives an array
ARRAY_TYPES = set(SIZES) | TEXT_TYPES
KEYWORDS = {"DATASET", "DIMENSIONS", "EXTENT", "ORIGIN", "SPACING", "ASPECT_RATIO", "POINTS",
            "X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES", "VERTICES", "LINES", "POLYGONS",
            "TRIANGLE_STRIPS", "CELLS", "CELL_TYPES", "POINT_DATA", "CELL_DATA", "FIELD",
            "METADATA", "SCALARS", "COLOR_SCALARS", "LOOKUP_TABLE", "VECTORS", "NORMALS",
            "TEXTURE_COORDINATES", "TENSORS", "TENSORS6", "GLOBAL_IDS", "PEDIGREE_IDS",
            "EDGE_FLAGS", "OFFSETS", "CONNECTIVITY"}
# the values on each section's own line (VTK 9.7 vtkDataWriter and the
# type-specific writers): a line with fewer is not one VTK wrote
ARITY = {"DATASET": 1, "DIMENSIONS": 3, "EXTENT": 6, "ORIGIN": 3, "SPACING": 3,
         "ASPECT_RATIO": 3, "POINTS": 2, "X_COORDINATES": 2, "Y_COORDINATES": 2,
         "Z_COORDINATES": 2, "VERTICES": 2, "LINES": 2, "POLYGONS": 2, "TRIANGLE_STRIPS": 2,
         "CELLS": 2, "CELL_TYPES": 1, "POINT_DATA": 1, "CELL_DATA": 1, "FIELD": 2,
         "METADATA": 0, "SCALARS": 2, "COLOR_SCALARS": 2, "LOOKUP_TABLE": 2, "VECTORS": 2,
         "NORMALS": 2, "TEXTURE_COORDINATES": 3, "TENSORS": 2, "TENSORS6": 2,
         "GLOBAL_IDS": 2, "PEDIGREE_IDS": 2, "EDGE_FLAGS": 2}
# what the writers always write for each data set type: one keyword of each
# set (a file cut before one of them would otherwise look complete). EXTENT
# instead of DIMENSIONS: the type-specific writers' SetWriteExtent(True).
# Checked at the end, so the order a file gives them in does not matter.
REQUIRED = {
    "STRUCTURED_POINTS": [{"DIMENSIONS", "EXTENT"}, {"ORIGIN"}, {"SPACING", "ASPECT_RATIO"}],
    "STRUCTURED_GRID": [{"DIMENSIONS", "EXTENT"}, {"POINTS"}],
    "RECTILINEAR_GRID": [{"DIMENSIONS", "EXTENT"}, {"X_COORDINATES"}, {"Y_COORDINATES"},
                         {"Z_COORDINATES"}],
    "POLYDATA": [{"POINTS"}],
    "UNSTRUCTURED_GRID": [{"POINTS"}],
}
# sections never written without another: (data set type, section) -> the other
TOGETHER = {("UNSTRUCTURED_GRID", "CELLS"): "CELL_TYPES"}


# complete() of a file whose last line has no newline: whole if the writer
# has finished, cut inside its last value if not (ASCII "0." of "0.5"); the
# watcher reads it once it has been unchanged for UNTERMINATED_SETTLE seconds
UNTERMINATED = "unterminated"
UNTERMINATED_SETTLE = 2.0


class _Unknown(Exception):
    """Something this does not follow: no verdict."""


class _Short(Exception):
    """The file ends inside a section."""


class _File:
    def __init__(self, f, size):
        self.f, self.size = f, size
        self.binary = False
        self.version = (0, 0)
        # the file's last line has no newline: VTK reads it, but a writer may
        # still be in the middle of it (UNTERMINATED: the watcher waits)
        self.unterminated = False

    def line(self, blank=False, data=False):
        """The next line (the next non-blank one unless ``blank``); _Short at
        the end of the file. Only a line of values (``data``) may end the
        file without its newline: any other line is then cut."""
        while True:
            raw = self.f.readline()
            if not raw:
                raise _Short()
            if not raw.endswith(b"\n"):
                if not data:
                    raise _Short()
                self.unterminated = True         # the end of the file
            text = raw.decode("latin-1").strip()
            if text or blank:
                return text

    def at_end(self):
        """Whether only white space is left."""
        while True:
            pos = self.f.tell()
            raw = self.f.readline()
            if not raw:
                return True
            if raw.strip():
                self.f.seek(pos)
                return False

    def values(self, n, kind):
        """Skip ``n`` values of type ``kind``."""
        kind = kind.lower()
        if n < 0:
            raise _Unknown()
        if kind in TEXT_TYPES:
            return self._texts(n, kind)
        if kind not in SIZES:
            raise _Unknown()
        if not self.binary:
            left = n
            while left > 0:
                words = self.line(data=True).split()
                if not _number(words[0]):
                    raise _Short()               # the next section: values missing
                left -= len(words)
            if left < 0:
                raise _Unknown()             # a line holds more than this section
            return
        size = SIZES[kind]
        ambiguous = isinstance(size, tuple)
        start, short, fits = self.f.tell(), False, []
        for each in size if ambiguous else (size,):
            end = start + ((n + 7) // 8 if each is None else n * each)
            if end > self.size:
                short = True
                continue
            if end == self.size:
                if ambiguous:
                    # (VTK puts a newline after the data: ending here, it is
                    # the shorter reading of a file cut, or a file VTK did not write)
                    raise _Short()
                # all its bytes, and not the newline the writer puts after them
                self.unterminated = True
                self.f.seek(end)
                return
            after = self._section_at(end) if ambiguous else True
            if after == "cut":
                raise _Short()               # (no other reading may then pass)
            if after:
                fits.append(end)
        if fits:
            self.f.seek(fits[0])
            return
        if short:
            raise _Short()
        raise _Unknown()

    def _texts(self, n, kind):
        """Skip ``n`` strings (a line each in ASCII, length-prefixed bytes
        in binary, then a newline) or variants (a "type value" line each)."""
        if kind == "variant" or not self.binary:
            for _ in range(n):
                self.line(blank=kind != "variant", data=True)
            return
        for _ in range(n):
            first = self.f.read(1)
            if not first:
                raise _Short()
            width = {3: 0, 2: 1, 1: 3, 0: 7}[first[0] >> 6]
            more = self.f.read(width)
            if len(more) < width:
                raise _Short()
            length = int.from_bytes(first + more, "big") & ((1 << (8 * (width + 1) - 2)) - 1) \
                if width < 7 else int.from_bytes(first + more, "big")
            if self.f.tell() + length > self.size:
                raise _Short()
            self.f.seek(length, os.SEEK_CUR)
        if self.f.tell() == self.size:
            self.unterminated = True         # (all its bytes, not the newline after them)

    def _section_at(self, pos):
        """Whether the file ends at ``pos`` (white space aside), or a section
        line or a FIELD array's line starts there; "cut" if the file ends
        inside the line there."""
        self.f.seek(pos)
        chunk = self.f.read(256)
        rest = chunk.lstrip()
        if not rest:
            # white space so far: read on to the first word, or to the end
            # (its newline then the end: whole; no newline: a line cut)
            self.f.seek(pos)
            newline = False
            while True:
                chunk = self.f.read(4096)
                if not chunk:
                    return True if newline else "cut"
                word = chunk.lstrip()
                if word:
                    return self._section_at(self.f.tell() - len(word))
                newline = newline or b"\n" in chunk
        if b"\n" not in rest and pos + len(chunk) >= self.size:
            return "cut"
        words = rest.split(b"\n", 1)[0].decode("latin-1").split()
        if words[0].upper() in KEYWORDS or words[0] == "NULL_ARRAY":
            return True
        # a FIELD array: name, components, tuples, type (any VTK writes,
        # strings too: this one need not be one the check follows)
        return (len(words) == 4 and words[1].isdecimal() and words[2].isdecimal()
                and words[3].lower() in ARRAY_TYPES)


_NOT_FINITE = {"nan", "-nan", "+nan", "inf", "-inf", "+inf", "infinity", "-infinity",
               "+infinity"}


def _number(token):
    """Whether a value line can start with ``token`` (a section line cannot:
    its first word is a name)."""
    return token[0] in "+-.0123456789" or token.lower() in _NOT_FINITE


def _float(token):
    try:
        return float(token)
    except ValueError:
        raise _Unknown() from None


def _int(token):
    try:
        return int(token)
    except ValueError:
        raise _Unknown() from None


def complete(path):
    try:
        f = os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb")
    except OSError:
        return False
    with f:
        try:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                return False
            r = _File(f, st.st_size)
            _check(r)
            return UNTERMINATED if r.unterminated else True
        except _Short:
            return False
        except _Unknown:
            return None
        except OSError:
            return False                     # (a read that failed tells nothing: not yet)
        except (ValueError, IndexError):
            return None


def _check(r):
    head = r.line()
    if not head.lower().startswith("# vtk datafile version"):
        raise _Short() if not head else _Unknown()
    try:
        r.version = tuple(int(x) for x in head.split()[-1].split(".")[:2])
    except ValueError:
        raise _Unknown() from None
    r.line(blank=True)                       # the title (may be empty)
    mode = r.line().upper()
    if mode not in ("ASCII", "BINARY"):
        raise _Unknown()
    r.binary = mode == "BINARY"
    count = None                             # tuples of the current POINT_DATA/CELL_DATA
    seen, dataset, empty = set(), None, None  # empty: a POINT_DATA/CELL_DATA with no array yet
    luts = set()                             # lookup tables SCALARS named, not there yet
    while not r.at_end():
        t = r.line().split()
        kw = t[0].upper()
        if len(t) - 1 < ARITY.get(kw, 0):
            raise _Unknown()                 # (a section line is whole: its newline is there)
        seen.add(kw)
        if kw not in ("POINT_DATA", "CELL_DATA", "DATASET", "FIELD", "METADATA"):
            empty = None
        if kw == "DATASET":
            dataset = t[1].upper()
            continue
        if kw in ("DIMENSIONS", "EXTENT"):
            for v in t[1:1 + ARITY[kw]]:
                _int(v)
            continue
        if kw in ("ORIGIN", "SPACING", "ASPECT_RATIO"):
            for v in t[1:4]:
                _float(v)
            continue
        ncomp = 1                            # (the components of the array read: its METADATA)
        if kw == "POINTS":
            r.values(3 * _int(t[1]), t[2])
            ncomp = 3
        elif kw in ("X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES"):
            r.values(_int(t[1]), t[2])
        elif kw in ("VERTICES", "LINES", "POLYGONS", "TRIANGLE_STRIPS", "CELLS"):
            if r.version >= (5, 0):
                for part, n in (("OFFSETS", _int(t[1])), ("CONNECTIVITY", _int(t[2]))):
                    u = r.line().split()
                    if u[0].upper() != part or len(u) < 2:
                        raise _Unknown()
                    r.values(n, u[1])
                    if part == "OFFSETS":
                        _metadata(r, 1)
            else:
                r.values(_int(t[2]), "int")
        elif kw == "CELL_TYPES":
            r.values(_int(t[1]), "int")
        elif kw in ("POINT_DATA", "CELL_DATA"):
            if empty is not None:
                raise _Unknown()             # one with no array: not what VTK writes
            count, empty = _int(t[1]), kw
        elif kw == "FIELD":
            if count is not None:
                empty = None
            for _ in range(_int(t[2])):
                u = r.line().split()
                if u[0] == "NULL_ARRAY":
                    continue
                if len(u) < 4:
                    raise _Unknown()
                r.values(_int(u[1]) * _int(u[2]), u[3])
                _metadata(r, _int(u[1]))
            continue
        elif kw == "METADATA":
            _skip_metadata(r, None)
            continue
        elif count is None:
            raise _Unknown()
        elif kw == "SCALARS":
            ncomp = _int(t[3]) if len(t) > 3 else 1
            u = r.line().split()
            if u[0].upper() != "LOOKUP_TABLE" or len(u) < 2:
                raise _Unknown()
            if u[1] != "default":
                luts.add(u[1])               # its table follows the values
            r.values(count * ncomp, t[2])
        elif kw == "COLOR_SCALARS":
            ncomp = _int(t[2])
            r.values(count * ncomp, "unsigned_char" if r.binary else "float")
        elif kw == "LOOKUP_TABLE":
            luts.discard(t[1])
            r.values(4 * _int(t[2]), "unsigned_char" if r.binary else "float")
            ncomp = 4
        elif kw in ("VECTORS", "NORMALS"):
            r.values(3 * count, t[2])
            ncomp = 3
        elif kw == "TEXTURE_COORDINATES":
            ncomp = _int(t[2])
            r.values(ncomp * count, t[3])
        elif kw == "TENSORS":
            r.values(9 * count, t[2])
            ncomp = 9
        elif kw == "TENSORS6":
            r.values(6 * count, t[2])
            ncomp = 6
        elif kw in ("GLOBAL_IDS", "PEDIGREE_IDS", "EDGE_FLAGS"):
            r.values(count, t[2])
        else:
            raise _Unknown()
        _metadata(r, ncomp)
    if dataset is None and "FIELD" in seen:
        return                               # (vtkDataObjectWriter: a FIELD block only, whole)
    if dataset not in REQUIRED:
        raise _Unknown() if dataset else _Short()
    if luts:
        raise _Short()                       # cut before a table its scalars named
    if any(not (one_of & seen) for one_of in REQUIRED[dataset]) or empty is not None:
        raise _Short()                       # cut before what it must hold
    if any(d == dataset and kw in seen and other not in seen
           for (d, kw), other in TOGETHER.items()):
        raise _Short()                       # (cells without their types, say)


def _metadata(r, ncomp):
    """A METADATA block may follow an array (of ``ncomp`` components)."""
    pos = r.f.tell()
    try:
        nxt = r.line()
    except _Short:
        r.f.seek(pos)
        return
    if nxt.upper() == "METADATA":
        _skip_metadata(r, ncomp)
    else:
        r.f.seek(pos)


def _skip_metadata(r, ncomp):
    """Up to the blank line that ends it, by count, as VTK's reader reads it:
    its lines may be blank themselves (an unnamed component, an empty
    string). COMPONENT_NAMES: a line per component; INFORMATION k: k keys."""
    while True:
        words = r.line(blank=True).split()
        if not words:
            return                           # the blank line that ends it
        if words[0] == "COMPONENT_NAMES" and ncomp is not None:
            for _ in range(ncomp):
                r.line(blank=True)
        elif words[0] == "INFORMATION" and len(words) == 2:
            _keys(r, _int(words[1]))
            return                           # (its last; _keys took the blank line)
        else:
            raise _Unknown()


def _keys(r, k):
    """``k`` information keys, then the blank line that ends the METADATA.
    Each is a "NAME n LOCATION l" line and a "DATA ..." line; a string
    vector key's "DATA m" is followed by m lines (any may be blank), which
    an integer key's "DATA m" is not: the reading that fits what follows
    (a NAME line or the end) is taken. Where the file ends inside the string
    reading and the integer one runs to its end, the file may be whole or
    cut: UNTERMINATED (the watcher waits for it to stay unchanged)."""
    for i in range(k):
        name = r.line(blank=True).split()
        if len(name) != 4 or name[0] != "NAME" or name[2] != "LOCATION":
            raise _Unknown()
        data = r.line(blank=True)
        if not data.startswith("DATA"):
            raise _Unknown()
        v = data[4:].split()
        if len(v) == 1 and v[0].isdecimal():
            pos = r.f.tell()
            try:
                for _ in range(int(v[0])):
                    r.line(blank=True)
                after = r.f.tell()
                nxt = r.line(blank=True).split()
                if (nxt[:1] == ["NAME"]) if i + 1 < k else not nxt:
                    r.f.seek(after)
                    continue                 # a string vector
                raise _Unknown()
            except _Unknown:
                r.f.seek(pos)                # an integer
            except _Short:
                r.f.seek(pos)
                try:
                    _keys(r, k - i - 1)
                    whole = r.at_end()
                except (_Short, _Unknown):
                    whole = False
                if not whole:
                    raise _Short() from None
                r.unterminated = True
                return
    if r.line(blank=True):
        raise _Unknown()
