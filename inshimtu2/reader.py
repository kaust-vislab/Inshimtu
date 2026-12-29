"""Read one step's file into VTK data, with VTK's own readers for its XML files."""
import os
import stat
from contextlib import contextmanager

READERS = ("vtkXMLImageDataReader", "vtkXMLPImageDataReader",               # .vti, .pvti
           "vtkXMLRectilinearGridReader", "vtkXMLPRectilinearGridReader")   # .vtr, .pvtr
# not an error: VTK stores a vector array's range with it, but cannot read back
# one that is nan or inf (a run that diverged); the values themselves are read
HARMLESS = "Error reading InformationKey element for vtkDataArray::L2_NORM_"


def read(path):
    """The data set in ``path``; OSError if it cannot be read whole."""
    import vtkmodules.vtkIOXML as io
    if not stat.S_ISREG(os.stat(path).st_mode):      # (opening a pipe would wait for ever)
        raise OSError(f"{path} is not a regular file")
    with open(path, "rb"):                    # says why, if it cannot be opened
        pass
    name = os.fsencode(path)                  # (VTK's Python takes only UTF-8 as text)
    # by content, as in the C++ version: a name may end in anything
    readers = (getattr(io, r)() for r in READERS)
    r = next((r for r in readers if r.CanReadFile(name)), None)
    if r is None:
        raise OSError(f"no reader for {path}: it is not a .vti, .pvti, .vtr or .pvtr file, or not a whole one")
    r.SetFileName(name)
    # VTK only prints its errors (a missing or cut piece, say) and returns less data
    with _errors(r) as errors:
        r.Update()
    if errors or r.GetErrorCode() or r.GetOutput() is None:
        raise OSError(f"VTK could not read {path}" + (f": {'; '.join(errors)[:2000]}" if errors else ""))
    if r.GetNumberOfTimeSteps() > 1:          # VTK would give the first
        raise OSError(f"{path} holds {r.GetNumberOfTimeSteps()} time steps: only files with one are supported")
    return r.GetOutput()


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
