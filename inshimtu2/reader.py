"""Read one step's file into VTK data.

VTK XML files are read with VTK's own readers. Any other format goes through
ParaView's reader factory, so whatever ParaView can open, Inshimtu can watch.

With several MPI ranks, each rank asks the reader for its piece of the data
(``UpdatePiece``), so a parallel file is read once, spread over the ranks, and
each rank gets one data set, which is what ParaView Catalyst expects. A reader
that cannot split its data is read by rank 0 only.
"""
from .watch import XML_SUFFIXES


def read(path, *, rank=0, size=1):
    """Return this rank's data set (plain or composite), or None if it has none."""
    if path.endswith(XML_SUFFIXES):
        return _read_xml(path, rank, size)
    return _read_any(path, rank, size)


def _result(algo):
    out = algo.GetOutputDataObject(0)
    if out is None:
        return None
    data = out.NewInstance()
    data.ShallowCopy(out)
    if data.IsA("vtkDataSet") and data.GetNumberOfPoints() == 0:
        return None
    return data


XML_READERS = {
    ".vti": "vtkXMLImageDataReader", ".vtr": "vtkXMLRectilinearGridReader",
    ".vts": "vtkXMLStructuredGridReader", ".vtu": "vtkXMLUnstructuredGridReader",
    ".vtp": "vtkXMLPolyDataReader", ".vtm": "vtkXMLMultiBlockDataReader",
    ".pvti": "vtkXMLPImageDataReader", ".pvtr": "vtkXMLPRectilinearGridReader",
    ".pvts": "vtkXMLPStructuredGridReader", ".pvtu": "vtkXMLPUnstructuredGridReader",
    ".pvtp": "vtkXMLPPolyDataReader", ".vtpd": "vtkXMLPartitionedDataSetReader",
    ".vtpc": "vtkXMLPartitionedDataSetCollectionReader",
}


def _read_xml(path, rank, size):
    """Read with the reader for this suffix. Its errors (a missing or truncated
    piece, say) come as error events; VTK would otherwise only print them and
    return less data, so they are raised here."""
    import vtkmodules.vtkIOXML as io
    from vtkmodules.vtkCommonCore import vtkCommand
    suffix = path[path.rfind("."):]
    r = getattr(io, XML_READERS[suffix])()
    errors = []
    r.AddObserver(vtkCommand.ErrorEvent, lambda *_: errors.append(True))
    r.SetFileName(path)
    if size > 1:
        r.UpdatePiece(rank, size, 0)   # all VTK XML readers honour piece requests
    else:
        r.Update()
    if errors or r.GetErrorCode() or r.GetOutputDataObject(0) is None:
        raise OSError(f"VTK could not read {path} (see the VTK error above)")
    return _result(r)


def _read_any(path, rank, size):
    """Read with the reader ParaView would choose for this file name."""
    _paraview_catalyst_workaround()
    from paraview import simple  # imported lazily: needs a ParaView session
    from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm
    try:
        proxy = simple.OpenDataFile(path)
    except RuntimeError as e:          # ParaView 6 raises for "no reader found"
        raise OSError(f"ParaView has no reader for {path}: {e}") from e
    if proxy is None:
        raise OSError(f"ParaView has no reader for {path}")
    try:
        algo = proxy.GetClientSideObject()
        if size > 1:
            algo.UpdateInformation()
            info = algo.GetOutputInformation(0)
            key = vtkAlgorithm.CAN_HANDLE_PIECE_REQUEST()
            if info.Has(key) and info.Get(key):
                algo.UpdatePiece(rank, size, 0)
            elif rank == 0:
                algo.Update()
            else:
                return None
        else:
            algo.Update()
        return _result(algo)
    finally:
        simple.Delete(proxy)


def _paraview_catalyst_workaround():
    """paraview.catalyst.detail imports vtkInSituInitializationHelper only when it
    is first imported from inside a running Catalyst script. Importing
    paraview.simple here, before the first script runs, imports it too early, and
    every Catalyst script then fails with a NameError (seen with ParaView 6.2).
    Give the module the name it expects."""
    import paraview.catalyst.detail as detail
    if not hasattr(detail, "vtkInSituInitializationHelper"):
        from paraview.modules.vtkPVInSitu import vtkInSituInitializationHelper
        detail.vtkInSituInitializationHelper = vtkInSituInitializationHelper
