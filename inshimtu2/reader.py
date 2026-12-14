"""Read one step's file into VTK data.

VTK XML files are read with VTK's own readers, NetCDF with VTK's CF reader. Any
other format goes through ParaView's reader factory, so whatever ParaView can
open, Inshimtu can watch. A file holding several times is read at its first.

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


def _watch_errors(algo):
    """``(messages, tag)``: the text of each error event ``algo`` raises from
    now on (an observer keeps VTK from printing it: it goes in our error)."""
    from vtkmodules.util.misc import calldata_type
    from vtkmodules.util.vtkConstants import VTK_STRING
    from vtkmodules.vtkCommonCore import vtkCommand
    messages = []

    @calldata_type(VTK_STRING)
    def on_error(obj, event, text):
        messages.append(" ".join(str(text or "").split()) or "an error")
    return messages, algo.AddObserver(vtkCommand.ErrorEvent, on_error)


def _why(messages):
    return ("; ".join(dict.fromkeys(messages)))[:2000]


def _read_xml(path, rank, size):
    """Read with the reader for this suffix. Its errors (a missing or truncated
    piece, say) come as error events; VTK would otherwise only print them and
    return less data, so they are raised here."""
    import vtkmodules.vtkIOXML as io
    suffix = path[path.rfind("."):]
    r = getattr(io, XML_READERS[suffix])()
    errors, _ = _watch_errors(r)
    r.SetFileName(path)
    if size > 1:
        r.UpdatePiece(rank, size, 0)   # all VTK XML readers honour piece requests
    else:
        r.Update()
    if errors or r.GetErrorCode() or r.GetOutputDataObject(0) is None:
        raise OSError(f"VTK could not read {path}" + (f": {_why(errors)}" if errors else ""))
    return _result(r)


# NetCDF: ParaView 6.2 picks its EAM reader for any .nc file, which fails on
# others; VTK's CF reader reads CF-convention files
NETCDF_SUFFIXES = (".nc", ".nc4", ".ncdf", ".cdf")


def _read_netcdf(path, rank, size):
    """A NetCDF file with VTK's CF reader. It reads the variables on one set
    of dimensions at a time: with several sets (``u(z, y, x)`` beside
    ``v(y, x)``), each is a block named after its dimensions (``z_y_x``)."""
    from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet, vtkMultiBlockDataSet
    from vtkmodules.vtkIONetCDF import vtkNetCDFCFReader

    def reader(dims=None):
        r = vtkNetCDFCFReader()
        r.SetFileName(path)
        r.UpdateInformation()
        if dims is not None:
            r.SetDimensions(dims)
        return r

    r = reader()
    sets = r.GetAllDimensions()
    sets = [sets.GetValue(i) for i in range(sets.GetNumberOfValues())] if sets is not None else []
    if len(sets) <= 1:
        return _update(r, path, rank, size)
    from vtkmodules.vtkCommonDataModel import vtkDataObject
    mb, any_data = vtkMultiBlockDataSet(), False
    key = vtkDataObject.DATA_TIME_STEP()
    for i, dims in enumerate(sets):
        data = _update(reader(dims), path, rank, size)
        mb.SetBlock(i, data)
        name = "_".join(d.strip() for d in dims.strip("()").split(","))
        mb.GetMetaData(i).Set(vtkCompositeDataSet.NAME(), name)
        any_data = any_data or data is not None
        info = data.GetInformation() if data is not None else None
        if info is not None and info.Has(key) and not mb.GetInformation().Has(key):
            # the file's time, as one set alone carries it
            mb.GetInformation().Set(key, info.Get(key))
    return mb if any_data else None


def _read_any(path, rank, size):
    """Read with the reader ParaView would choose for this file name (VTK's
    CF reader for NetCDF)."""
    if path.lower().endswith(NETCDF_SUFFIXES):
        return _read_netcdf(path, rank, size)
    _paraview_catalyst_workaround()
    from paraview import simple  # imported lazily: needs a ParaView session
    try:
        proxy = simple.OpenDataFile(path)
    except Exception as e:  # ParaView 6 raises for "no reader found"; a reader may fail here too
        raise OSError(f"ParaView has no reader for {path}: {type(e).__name__}: {e}") from e
    if proxy is None:
        raise OSError(f"ParaView has no reader for {path}")
    try:
        return _update(proxy.GetClientSideObject(), path, rank, size)
    finally:
        simple.Delete(proxy)


def _update(algo, path, rank, size):
    """This rank's part of what ``algo`` reads, at the first time it offers
    (so the data carries that time: DATA_TIME_STEP). A reader's error events
    fail the read, as for VTK XML files."""
    from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm, vtkStreamingDemandDrivenPipeline
    errors, tag = _watch_errors(algo)
    try:
        algo.UpdateInformation()
        info = algo.GetOutputInformation(0)
        steps = vtkStreamingDemandDrivenPipeline.TIME_STEPS()
        times = info.Get(steps) if info.Has(steps) else None
        piece, pieces = 0, 1
        if size > 1:
            key = vtkAlgorithm.CAN_HANDLE_PIECE_REQUEST()
            if info.Has(key) and info.Get(key):
                piece, pieces = rank, size
            elif rank != 0:
                return None              # rank 0 reads it whole
        if times:
            algo.UpdateTimeStep(times[0], piece, pieces, 0)
        elif pieces > 1:
            algo.UpdatePiece(piece, pieces, 0)
        else:
            algo.Update()
        if errors:
            raise OSError(f"the reader could not read {path}: {_why(errors)}")
        return _result(algo)
    finally:
        algo.RemoveObserver(tag)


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
