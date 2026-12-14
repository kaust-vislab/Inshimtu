"""Whether a legacy VTK file (``.vtk``) is complete.

VTK's legacy reader gives no sign of a file that ends early: a data set cut
inside its point data comes back with every point and a full-length array,
most of it never read, and no error (probed with VTK 9.6, ASCII and binary).
So the watcher checks a legacy file itself before it is read: it follows the
file's sections (each says how many values follow) and checks the file is
long enough for every one. In a binary file the data is skipped by its size;
in an ASCII file its values are counted.

``complete(path)`` is True when every section the file declares is whole,
False when one ends early (or the file is not a legacy VTK file), and None
when the file holds something this does not follow (strings, ``long`` values
whose size depends on the writer, a section it does not know): such a file is
read as before, with only ``--settle`` or ``--marker`` to say it is complete.

One case cannot be seen: a file cut exactly between two sections looks like a
complete file with fewer arrays. Writing the file under another name and
renaming it, or a ``--marker``, rules that out.
"""
import os
import stat

SIZES = {"bit": None, "char": 1, "signed_char": 1, "unsigned_char": 1, "short": 2,
         "unsigned_short": 2, "int": 4, "unsigned_int": 4, "float": 4, "double": 8,
         "vtktypeint64": 8, "vtktypeuint64": 8, "vtktypeint32": 4, "vtktypeuint32": 4,
         # their size depends on how VTK was built (or on the platform): the
         # one after which the next section starts
         "vtkidtype": (4, 8), "long": (4, 8), "unsigned_long": (4, 8)}
KEYWORDS = {"DATASET", "DIMENSIONS", "ORIGIN", "SPACING", "ASPECT_RATIO", "POINTS",
            "X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES", "VERTICES", "LINES", "POLYGONS",
            "TRIANGLE_STRIPS", "CELLS", "CELL_TYPES", "POINT_DATA", "CELL_DATA", "FIELD",
            "METADATA", "SCALARS", "COLOR_SCALARS", "LOOKUP_TABLE", "VECTORS", "NORMALS",
            "TEXTURE_COORDINATES", "TENSORS", "TENSORS6", "GLOBAL_IDS", "PEDIGREE_IDS",
            "EDGE_FLAGS", "OFFSETS", "CONNECTIVITY"}
# what each data set type must hold (a file cut before one of them would
# otherwise look complete)
REQUIRED = {"STRUCTURED_POINTS": {"DIMENSIONS"}, "STRUCTURED_GRID": {"DIMENSIONS", "POINTS"},
            "RECTILINEAR_GRID": {"DIMENSIONS", "X_COORDINATES", "Y_COORDINATES",
                                 "Z_COORDINATES"},
            "POLYDATA": {"POINTS"}, "UNSTRUCTURED_GRID": {"POINTS"}}


class _Unknown(Exception):
    """Something this does not follow: no verdict."""


class _Short(Exception):
    """The file ends inside a section."""


class _File:
    def __init__(self, f, size):
        self.f, self.size = f, size
        self.binary = False
        self.version = (0, 0)

    def line(self, blank=False):
        """The next line (the next non-blank one unless ``blank``); _Short at
        the end of the file."""
        while True:
            raw = self.f.readline()
            if not raw.endswith(b"\n"):
                raise _Short()                   # every line the writer ends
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
        if kind not in SIZES:
            raise _Unknown()
        if n < 0:
            raise _Unknown()
        if not self.binary:
            left = n
            while left > 0:
                left -= len(self.line().split())
            if left < 0:
                raise _Unknown()             # a line holds more than this section
            return
        size = SIZES[kind]
        if isinstance(size, tuple):
            start, short = self.f.tell(), False
            for each in size:
                end = start + n * each
                if end >= self.size:
                    short = True
                elif self._section_at(end):
                    self.f.seek(end)
                    return
            if short:
                raise _Short()
            raise _Unknown()
        nbytes = (n + 7) // 8 if size is None else n * size
        end = self.f.tell() + nbytes
        if end >= self.size:
            raise _Short()                       # the writer ends binary data with a newline
        self.f.seek(end)

    def _section_at(self, pos):
        """Whether the file ends at ``pos`` (white space aside) or a section
        line starts there."""
        self.f.seek(pos)
        rest = self.f.read(64).lstrip()
        if not rest:
            return True                          # its newline, and the end of the file
        word = rest.split(None, 1)[0].decode("latin-1").upper()
        return word in KEYWORDS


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
            _check(_File(f, st.st_size))
            return True
        except _Short:
            return False
        except _Unknown:
            return None
        except (OSError, ValueError, IndexError):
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
    while not r.at_end():
        t = r.line().split()
        kw = t[0].upper()
        seen.add(kw)
        if kw not in ("POINT_DATA", "CELL_DATA", "DATASET", "FIELD", "METADATA"):
            empty = None
        if kw == "DATASET":
            dataset = t[1].upper()
            continue
        if kw in ("DIMENSIONS", "ORIGIN", "SPACING", "ASPECT_RATIO"):
            continue
        if kw == "POINTS":
            r.values(3 * _int(t[1]), t[2])
        elif kw in ("X_COORDINATES", "Y_COORDINATES", "Z_COORDINATES"):
            r.values(_int(t[1]), t[2])
        elif kw in ("VERTICES", "LINES", "POLYGONS", "TRIANGLE_STRIPS", "CELLS"):
            if r.version >= (5, 0):
                for part, n in (("OFFSETS", _int(t[1])), ("CONNECTIVITY", _int(t[2]))):
                    u = r.line().split()
                    if u[0].upper() != part:
                        raise _Unknown()
                    r.values(n, u[1])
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
                r.values(_int(u[1]) * _int(u[2]), u[3])
                _metadata(r)
            continue
        elif kw == "METADATA":
            _skip_metadata(r)
            continue
        elif count is None:
            raise _Unknown()
        elif kw == "SCALARS":
            comps = _int(t[3]) if len(t) > 3 else 1
            u = r.line().split()
            if u[0].upper() != "LOOKUP_TABLE":
                raise _Unknown()
            r.values(count * comps, t[2])
        elif kw == "COLOR_SCALARS":
            r.values(count * _int(t[2]), "unsigned_char" if r.binary else "float")
        elif kw == "LOOKUP_TABLE":
            r.values(4 * _int(t[2]), "unsigned_char" if r.binary else "float")
        elif kw in ("VECTORS", "NORMALS"):
            r.values(3 * count, t[2])
        elif kw == "TEXTURE_COORDINATES":
            r.values(_int(t[2]) * count, t[3])
        elif kw == "TENSORS":
            r.values(9 * count, t[2])
        elif kw == "TENSORS6":
            r.values(6 * count, t[2])
        elif kw in ("GLOBAL_IDS", "PEDIGREE_IDS", "EDGE_FLAGS"):
            r.values(count, t[2])
        else:
            raise _Unknown()
        _metadata(r)
    if dataset not in REQUIRED:
        raise _Unknown() if dataset else _Short()
    if REQUIRED[dataset] - seen or empty is not None:
        raise _Short()                       # cut before what it must hold


def _metadata(r):
    """A METADATA block may follow an array."""
    pos = r.f.tell()
    try:
        nxt = r.line()
    except _Short:
        r.f.seek(pos)
        return
    if nxt.upper() == "METADATA":
        _skip_metadata(r)
    else:
        r.f.seek(pos)


def _skip_metadata(r):
    """Up to the blank line that ends it."""
    while r.line(blank=True):
        pass
