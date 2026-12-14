"""A legacy grid cut before its cell types; degenerate polylines and strips."""

import pytest

from conftest import needs_vtk


@needs_vtk
@pytest.mark.parametrize("binary", [False, True])
def test_unstructured_grid_cut_before_cell_types_is_not_complete(tmp_path, binary):
    """CELLS without CELL_TYPES is never a whole unstructured grid (VTK would
    read the points and no cells: a point cloud)."""
    from vtkmodules.vtkFiltersCore import vtkAppendFilter
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOLegacy import vtkDataSetWriter
    from inshimtu2 import legacy
    s = vtkRTAnalyticSource()
    s.SetWholeExtent(0, 4, 0, 4, 0, 4)
    af = vtkAppendFilter()
    af.SetInputConnection(s.GetOutputPort())
    whole = tmp_path / "w.vtk"
    w = vtkDataSetWriter()
    w.SetInputConnection(af.GetOutputPort())
    w.SetFileName(str(whole))
    if binary:
        w.SetFileTypeToBinary()
    w.Write()
    data = whole.read_bytes()
    cut = tmp_path / "cut.vtk"
    cut.write_bytes(data[:data.index(b"CELL_TYPES")])
    assert legacy.complete(str(cut)) is not True


@needs_vtk
def test_degenerate_polyline_and_strip_keep_their_cell_data():
    """A one-point polyline and a two-point strip cannot be passed: with cell
    data, the step fails (as for a polygon that cannot be triangulated)
    rather than their values vanishing."""
    import numpy as np
    import catalyst_conduit as conduit
    import vtkmodules.vtkCommonCore as cc
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from inshimtu2 import blueprint
    pts = cc.vtkPoints()
    for i in range(6):
        pts.InsertNextPoint(i, 0, 0)
    pd = vtkPolyData()
    pd.SetPoints(pts)
    lines = vtkCellArray()
    lines.InsertNextCell(1)
    lines.InsertCellPoint(0)
    lines.InsertNextCell(3)
    for i in (1, 2, 3):
        lines.InsertCellPoint(i)
    strips = vtkCellArray()
    strips.InsertNextCell(2)
    strips.InsertCellPoint(4)
    strips.InsertCellPoint(5)
    pd.SetLines(lines)
    pd.SetStrips(strips)
    c = numpy_to_vtk(np.array([1.0, 2.0, 3.0]), deep=1)
    c.SetName("cid")
    pd.GetCellData().AddArray(c)
    n = conduit.Node()
    try:
        keep = blueprint.describe(pd, n)  # noqa: F841
    except blueprint.UnsupportedData:
        return                                   # failing the step is fine
    assert set(n["fields/cid/values"]) == {1.0, 2.0, 3.0}
