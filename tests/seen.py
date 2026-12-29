"""What there is in a data set, as plain values: to compare the one a script
gets from ParaView with the one that was sent."""


def seen(ds):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    out = {"class": ds.GetClassName(), "dims": list(ds.GetDimensions()), "bounds": list(ds.GetBounds())}
    if ds.IsA("vtkRectilinearGrid"):
        out["x type"] = ds.GetXCoordinates().GetDataTypeAsString()
    for where in ("CellData", "PointData", "FieldData"):
        fd = getattr(ds, f"Get{where}")()
        arrays = out[where] = {}
        for i in range(fd.GetNumberOfArrays()):
            a = fd.GetAbstractArray(i)
            if a.IsA("vtkStringArray"):
                arrays[a.GetName()] = a.GetValue(0)
                continue
            values = vtk_to_numpy(a)            # (as a script would: it fails on ParaView's odd types)
            arrays[a.GetName()] = [values.dtype.kind, values.dtype.itemsize, values.tolist()]
            active = fd.IsArrayAnAttribute(i) if where != "FieldData" else -1
            if active >= 0:
                out[f"active {where} {fd.GetAttributeTypeAsString(active)}"] = a.GetName()
    for kind in ("Point", "Cell"):
        out[f"{kind} ghosts"] = getattr(ds, f"Get{kind}GhostArray")() is not None
    return out
