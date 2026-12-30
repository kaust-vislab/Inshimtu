"""Read one step's file into VTK data, with VTK's own readers for its XML files;
and say what a file that is still being written lacks."""
import os
import re
import stat
from contextlib import contextmanager

READERS = ("vtkXMLImageDataReader", "vtkXMLPImageDataReader",               # .vti, .pvti
           "vtkXMLRectilinearGridReader", "vtkXMLPRectilinearGridReader")   # .vtr, .pvtr
# not an error: VTK stores a vector array's range with it, but cannot read back
# one that is nan or inf (a run that diverged); the values themselves are read
HARMLESS = "Error reading InformationKey element for vtkDataArray::L2_NORM_"


def read(path):
    """The data set in ``path``; OSError if it cannot be read whole."""
    with _open(path):                         # says why, if it cannot be opened
        pass
    r = _reader(path)
    if r is None:
        raise OSError(f"no reader for {path}: it is not a .vti, .pvti, .vtr or .pvtr file, or not a whole one")
    r.SetFileName(os.fsencode(path))
    # VTK only prints its errors (a missing or cut piece, say) and returns less data
    with _errors(r) as errors:
        r.Update()
    if errors or r.GetErrorCode() or r.GetOutput() is None:
        raise OSError(f"VTK could not read {path}" + (f": {'; '.join(errors)[:2000]}" if errors else ""))
    if r.GetNumberOfTimeSteps() > 1:          # VTK would give the first
        raise OSError(f"{path} holds {r.GetNumberOfTimeSteps()} time steps: only files with one are supported")
    return r.GetOutput()


def _open(path):
    if not stat.S_ISREG(os.stat(path).st_mode):      # (opening a pipe would wait for ever)
        raise OSError(f"{path} is not a regular file")
    return open(path, "rb")


def _reader(path):
    """VTK's reader for the file, by its content as in the C++ version (a name
    may end in anything), or None."""
    import vtkmodules.vtkIOXML as io
    readers = (getattr(io, r)() for r in READERS)
    # (bytes: VTK's Python takes only UTF-8 as text)
    return next((r for r in readers if r.CanReadFile(os.fsencode(path))), None)


def lacks(path):
    """What the file still lacks to be whole, as text; None if nothing that its
    content tells. VTK's XML files end with </VTKFile>, and a parallel one names
    its pieces, which have to be whole too. Other formats do not tell (but none that
    can be read starts with a zero byte), nor does a file that is written over an
    older one: that one's end is still there."""
    try:
        return _cut(path) or next((f"its piece {p}: {why}" for p in pieces(path) if (why := _cut(p))), None)
    except OSError as e:
        return str(e)


def _cut(path):
    """What this one file lacks, or None."""
    try:
        with _open(path) as f:
            start = f.read(4096).removeprefix(b"\xef\xbb\xbf")
            if not start.strip(b"\0"):        # (a writer may reserve the space first)
                return "it has no content yet"
            if start.startswith(b"\0"):
                return "it starts with a zero byte: its beginning may not be written yet"
            if start.lstrip()[:1] not in (b"", b"<"):
                return None                   # not XML
            # the first tag; if it is not there, only the end can tell
            tags = re.sub(rb"<!--.*?(-->|\Z)|<\?.*?(\?>|\Z)", b"", start, flags=re.S)
            root = re.search(rb"<([A-Za-z][\w.:-]*)[\s/>]", tags)
            if root and root[1] != b"VTKFile":
                return None
            return None if _ends(f) else "it does not end with </VTKFile>"
    except OSError as e:
        return e.strerror or "it is not a regular file"


def _ends(f):
    """Whether the last tag is </VTKFile>, with only white space, comments and <?..?>
    after it. From the end back, as far as it takes: a comment may be of any length."""
    start, tail, space = f.seek(0, os.SEEK_END), b"", b" \t\r\n\0"
    while True:
        tail = tail.rstrip(space)
        if extra := next((e for e in ((b"<!--", b"-->"), (b"<?", b"?>")) if tail.endswith(e[1])), None):
            begins, ended = (tail.rfind(mark, 0, -len(extra[1])) for mark in extra)
            if ended >= begins + len(extra[0]):       # an end without its beginning (<!--> is only one)
                return False
            if begins >= 0:
                keep = max(0, begins - 4096)          # (the rest is read again: copying it for each of many
                start += keep                         # comments would take long)
                tail, space = tail[keep:begins], b" \t\r\n"     # (zeros: only at the very end)
                continue
        elif tail and not tail.endswith(b">"):
            return False
        # (not back to the next "<": cut raw data may end with a ">", and hold no "<" at all)
        elif len(name := tail[:-1].rstrip(b" \t\r\n")) >= len(b"</VTKFile"):
            return name.endswith(b"</VTKFile")
        if not start:
            return False
        end, start = start, max(0, start - max(4096, len(tail)))     # (growing: else a long comment takes long)
        f.seek(start)
        tail = f.read(end - start) + tail


def pieces(path):
    """The paths of the files that VTK reads for a parallel one (.pvti, .pvtr),
    in its order; none for another file. OSError if they cannot be told."""
    from vtkmodules.vtkIOXML import vtkXMLPDataReader
    from vtkmodules.vtkIOXMLParser import vtkXMLDataParser
    with _open(path):                         # (the reader does not say so)
        pass
    if not isinstance(_reader(path), vtkXMLPDataReader):
        return []
    # with the parser that the reader uses, so what it finds is what will be read
    p = vtkXMLDataParser()
    p.SetFileName(os.fsencode(path))
    with _errors(p) as errors:
        whole = p.Parse()
    if errors or not whole:
        raise OSError(f"its XML cannot be read: {'; '.join(errors)[:2000]}")
    root = p.GetRootElement()
    grid = root.FindNestedElementWithName(root.GetAttribute("type"))
    found = []
    for e in [grid.GetNestedElement(i) for i in range(grid.GetNumberOfNestedElements())] if grid else []:
        name, x = e.GetAttribute("Source"), [0] * 6
        # (a piece without points, 0 -1 in a direction, is not read)
        empty = e.GetVectorAttribute("Extent", 6, x) == 6 and any(x[i + 1] < x[i] for i in (0, 2, 4))
        if e.GetName() == "Piece" and name and not empty:
            found.append(os.path.join(os.path.dirname(path), name))
    return found


@contextmanager
def _errors(algo):
    """The text of each error reported while reading: by ``algo`` itself, and
    by the readers it runs inside, which only reach VTK's output window."""
    from vtkmodules.util.misc import calldata_type
    from vtkmodules.util.vtkConstants import VTK_STRING
    from vtkmodules.vtkCommonCore import vtkCommand, vtkOutputWindow
    messages = []

    @calldata_type(VTK_STRING)
    def on_error(obj, event, text):
        text = " ".join(str(text or "an error").split())
        if text not in messages and HARMLESS not in text:
            messages.append(text)
    watched = [(o, o.AddObserver(vtkCommand.ErrorEvent, on_error))
               for o in (algo, vtkOutputWindow.GetInstance())]
    try:
        yield messages
    finally:
        for o, tag in watched:
            o.RemoveObserver(tag)
