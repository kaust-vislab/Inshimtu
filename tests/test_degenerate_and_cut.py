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
    assert legacy.complete(str(cut)) is False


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


@needs_vtk
def test_bit_arrays_survive_merging_a_polyline_with_another_grid():
    """Partitions of one block: poly data with a polyline (split, its cell
    bits turned to bytes) and an unstructured triangle, both with the same
    bit cell array. The merge keeps it, with every value."""
    import numpy as np
    import vtkmodules.vtkCommonCore as cc
    from vtkmodules.vtkCommonDataModel import (vtkCellArray, vtkPartitionedDataSet, vtkPolyData,
                                               vtkUnstructuredGrid)
    from inshimtu2 import blueprint

    def bits(values):
        b = cc.vtkBitArray()
        b.SetName("flag")
        for v in values:
            b.InsertNextValue(v)
        return b
    pts = cc.vtkPoints()
    for i in range(3):
        pts.InsertNextPoint(i, 0, 0)
    lines = vtkCellArray()
    lines.InsertNextCell(3)
    for i in range(3):
        lines.InsertCellPoint(i)
    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    pd.GetCellData().AddArray(bits([1]))
    tri_pts = cc.vtkPoints()
    for x, y in ((0, 1), (1, 1), (0, 2)):
        tri_pts.InsertNextPoint(x, y, 0)
    ug = vtkUnstructuredGrid()
    ug.SetPoints(tri_pts)
    ids = cc.vtkIdList()
    for i in range(3):
        ids.InsertNextId(i)
    ug.InsertNextCell(5, ids)
    ug.GetCellData().AddArray(bits([0]))
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, pd)
    pds.SetPartition(1, ug)
    out = blueprint._merge(pds)
    flag = out.GetCellData().GetArray("flag")
    assert flag is not None
    assert list(np.asarray(blueprint.vtk_to_numpy(flag))) == [1, 1, 0]    # 2 segments, 1 triangle
    assert pd.GetCellData().GetArray("flag").GetDataType() == 1           # the input is unchanged


@needs_vtk
def test_particles_beside_a_line_keep_their_elements():
    """A .vtpd: two particles (points, no cells) and a line: merged, each
    particle is a vertex (it would otherwise be a point no element holds)."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPartitionedDataSet, vtkPolyData
    from inshimtu2 import blueprint
    particles = vtkPolyData()
    pts = vtkPoints()
    pts.InsertNextPoint(0, 0, 0)
    pts.InsertNextPoint(1, 0, 0)
    particles.SetPoints(pts)
    line = vtkPolyData()
    lp = vtkPoints()
    lp.InsertNextPoint(0, 1, 0)
    lp.InsertNextPoint(1, 1, 0)
    line.SetPoints(lp)
    cells = vtkCellArray()
    cells.InsertNextCell(2, [0, 1])
    line.SetLines(cells)
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, particles)
    pds.SetPartition(1, line)
    out = blueprint._merge(pds)
    assert out.GetNumberOfPoints() == 4 and out.GetNumberOfCells() == 3


@needs_vtk
def test_merged_image_partitions_keep_double_coordinates():
    """Two image partitions at x = 1e9 with spacing 1: merged, x = 1e9 and
    1e9 + 1 stay two coordinates (float would make them one)."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import (vtkCellArray, vtkImageData,
                                               vtkPartitionedDataSet, vtkPolyData)
    from inshimtu2 import blueprint
    pds = vtkPartitionedDataSet()
    for i in range(2):
        im = vtkImageData()
        im.SetOrigin(1e9 + i, 0, 0)
        im.SetDimensions(2, 2, 1)
        pds.SetPartition(i, im)
    tri = vtkPolyData()                      # (not all images: the append filter is used)
    pts = vtkPoints()
    pts.SetDataTypeToFloat()
    for xyz in ((0, 0, 0), (1, 0, 0), (0, 1, 0)):
        pts.InsertNextPoint(*xyz)
    tri.SetPoints(pts)
    c = vtkCellArray()
    c.InsertNextCell(3, [0, 1, 2])
    tri.SetPolys(c)
    pds.SetPartition(2, tri)
    out = blueprint._merge(pds)
    xs = {round(out.GetPoint(i)[0]) for i in range(out.GetNumberOfPoints())}
    assert {10 ** 9, 10 ** 9 + 1, 10 ** 9 + 2} <= xs


@needs_vtk
def test_a_string_cell_array_on_a_polyline_and_a_triangle_merges():
    """Both partitions (a polyline, a triangle of an unstructured grid)
    carry a string cell array 'labels' and a numeric 'id'. Converting the
    poly data splits the polyline and drops 'labels' (strings are never passed): the
    merge must not refuse the step for it, and 'id' must come through."""
    from vtkmodules.vtkCommonCore import vtkIntArray, vtkPoints, vtkStringArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPartitionedDataSet, vtkPolyData
    from inshimtu2 import blueprint

    def part(kind, n):
        pd = vtkPolyData()
        pts = vtkPoints()
        for i in range(n):
            pts.InsertNextPoint(i, i % 2, 0)
        pd.SetPoints(pts)
        ca = vtkCellArray()
        ca.InsertNextCell(n, list(range(n)))
        getattr(pd, kind)(ca)
        labels = vtkStringArray()
        labels.SetName("labels")
        labels.InsertNextValue("a")
        ids = vtkIntArray()
        ids.SetName("id")
        ids.InsertNextValue(7)
        pd.GetCellData().AddArray(labels)
        pd.GetCellData().AddArray(ids)
        return pd
    from vtkmodules.vtkCommonDataModel import VTK_TRIANGLE, vtkUnstructuredGrid
    tri = part("SetPolys", 3)
    ug = vtkUnstructuredGrid()                 # beside another grid: the poly data is converted
    ug.SetPoints(tri.GetPoints())
    ug.InsertNextCell(VTK_TRIANGLE, 3, [0, 1, 2])
    for i in range(tri.GetCellData().GetNumberOfArrays()):
        ug.GetCellData().AddArray(tri.GetCellData().GetAbstractArray(i))
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, part("SetLines", 3))
    pds.SetPartition(1, ug)
    out = blueprint._merge(pds)
    assert out.GetCellData().GetArray("id") is not None
