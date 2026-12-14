"""VTK -> Conduit Mesh Blueprint: every supported type must verify."""
import numpy as np
import pytest

from conftest import needs_vtk

pytestmark = needs_vtk


def verify(node):
    import catalyst_conduit.blueprint as bp
    import catalyst_conduit as conduit
    info = conduit.Node()
    ok = bp.mesh.verify(node, info)
    assert ok, str(info)


_KEEP = []          # the arrays the nodes point into, alive for the test session


def meshes(data, node=None):
    """describe_meshes for one rank holding all of ``data``."""
    import catalyst_conduit as conduit
    from inshimtu2 import blueprint
    node = conduit.Node() if node is None else node
    mine = blueprint.blocks(data)
    _KEEP.append((data, mine, blueprint.describe_meshes(
        mine, node, blueprint.layout([[(k, n) for k, n, _ in mine]]))))
    for name in node.child_names():
        verify(node[name])
    return node


def describe(ds):
    import catalyst_conduit as conduit
    from inshimtu2 import blueprint
    n = conduit.Node()
    keep = blueprint.describe(ds, n)
    verify(n)
    return n, keep


def wavelet(extent=(0, 4, 0, 5, 0, 6)):
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    s = vtkRTAnalyticSource()
    s.SetWholeExtent(*extent)
    s.Update()
    return s.GetOutput()


def test_image_data_with_offset_extent():
    img = wavelet((2, 6, 0, 5, 0, 6))
    img.SetSpacing(0.5, 1, 2)
    n, _ = describe(img)
    assert n["coordsets/coords/type"] == "uniform"
    assert [n[f"coordsets/coords/dims/{k}"] for k in "ijk"] == [5, 6, 7]
    assert n["coordsets/coords/origin/x"] == pytest.approx(1.0)   # extent start 2 * spacing 0.5
    vals = n["fields/RTData/values"]
    assert np.allclose(np.asarray(vals), np.asarray(img.GetPointData().GetArray("RTData")))


def test_zero_copy_fields():
    from vtkmodules.util.numpy_support import vtk_to_numpy
    img = wavelet()
    n, keep = describe(img)
    src = vtk_to_numpy(img.GetPointData().GetArray("RTData"))
    assert any(np.shares_memory(src, k) for k in keep if isinstance(k, np.ndarray))


def test_multicomponent_field():
    from vtkmodules.vtkFiltersGeneral import vtkGradientFilter  # noqa: F401
    from vtkmodules.vtkFiltersCore import vtkArrayCalculator
    img = wavelet()
    calc = vtkArrayCalculator()
    calc.SetInputData(img)
    calc.AddScalarArrayName("RTData")
    calc.SetFunction("RTData*iHat + 2*jHat + 3*kHat")
    calc.SetResultArrayName("vec")
    calc.Update()
    n, _ = describe(calc.GetOutput())
    assert sorted(n["fields/vec/values"].child_names()) == ["x", "y", "z"]
    assert np.allclose(np.asarray(n["fields/vec/values/y"]), 2)


def test_rectilinear_grid():
    from vtkmodules.vtkCommonDataModel import vtkRectilinearGrid
    from vtkmodules.util.numpy_support import numpy_to_vtk
    g = vtkRectilinearGrid()
    g.SetDimensions(3, 4, 2)
    for axis, n_ in zip("XYZ", (3, 4, 2)):
        getattr(g, f"Set{axis}Coordinates")(numpy_to_vtk(np.linspace(0, 1, n_) ** 2, deep=1))
    n, _ = describe(g)
    assert n["topologies/mesh/type"] == "rectilinear"


def test_structured_grid():
    from vtkmodules.vtkFiltersCore import vtkProbeFilter  # noqa: F401
    from vtkmodules.vtkCommonDataModel import vtkStructuredGrid
    from vtkmodules.vtkCommonCore import vtkPoints
    g = vtkStructuredGrid()
    g.SetDimensions(3, 2, 2)
    pts = vtkPoints()
    for k in range(2):
        for j in range(2):
            for i in range(3):
                pts.InsertNextPoint(i + 0.1 * j, j, k)
    g.SetPoints(pts)
    n, _ = describe(g)
    assert n["topologies/mesh/type"] == "structured"
    assert n["topologies/mesh/elements/dims/i"] == 2


def test_unstructured_single_shape():
    from vtkmodules.vtkFiltersCore import vtkTriangleFilter  # noqa: F401
    from vtkmodules.vtkFiltersGeneral import vtkDataSetTriangleFilter
    tf = vtkDataSetTriangleFilter()
    tf.SetInputData(wavelet())
    tf.Update()
    n, _ = describe(tf.GetOutput())
    assert n["topologies/mesh/elements/shape"] == "tet"


def test_unstructured_mixed_shapes():
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid, VTK_TETRA, VTK_HEXAHEDRON
    from vtkmodules.vtkCommonCore import vtkPoints
    ug = vtkUnstructuredGrid()
    pts = vtkPoints()
    for p in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
              (0, 0, 2)]:
        pts.InsertNextPoint(p)
    ug.SetPoints(pts)
    ug.InsertNextCell(VTK_HEXAHEDRON, 8, list(range(8)))
    ug.InsertNextCell(VTK_TETRA, 4, [4, 5, 7, 8])
    n, _ = describe(ug)
    e = n["topologies/mesh/elements"]
    assert e["shape"] == "mixed"
    assert list(np.asarray(e["shapes"])) == [VTK_HEXAHEDRON, VTK_TETRA]
    assert list(np.asarray(e["sizes"])) == [8, 4]
    assert list(np.asarray(e["offsets"])) == [0, 8]


def test_polydata_with_strips_and_cell_data():
    from vtkmodules.vtkFiltersSources import vtkSphereSource
    from vtkmodules.vtkFiltersCore import vtkStripper, vtkElevationFilter
    s = vtkSphereSource()
    st = vtkStripper()
    st.SetInputConnection(s.GetOutputPort())
    el = vtkElevationFilter()
    el.SetInputConnection(st.GetOutputPort())
    el.Update()
    pd = el.GetOutput()
    assert pd.GetNumberOfStrips() > 0
    n, _ = describe(pd)
    assert n["topologies/mesh/elements/shape"] == "tri"
    assert n["fields/Elevation/association"] == "vertex"


def test_polygons():
    from vtkmodules.vtkFiltersSources import vtkRegularPolygonSource
    s = vtkRegularPolygonSource()
    s.SetNumberOfSides(7)
    s.GeneratePolylineOff()
    s.Update()
    n, _ = describe(s.GetOutput())
    assert n["topologies/mesh/elements/shape"] == "polygonal"


def test_empty_mesh_verifies():
    import catalyst_conduit as conduit
    from inshimtu2 import blueprint
    n = conduit.Node()
    blueprint.describe_empty(n)
    verify(n)


def test_composite_is_one_mesh_per_named_leaf():
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkCompositeDataSet
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, wavelet())
    mb.GetMetaData(0).Set(vtkCompositeDataSet.NAME(), "fluid/core")
    mb.SetBlock(1, None)
    mb.SetBlock(2, wavelet((0, 2, 0, 2, 0, 2)))
    n = meshes(mb)
    # every leaf, the empty one too (as an empty mesh), so ranks line up
    assert list(n.child_names()) == ["fluid_core", "block_2", "block_3"]
    assert n["block_2/coordsets/coords/type"] == "explicit"
    assert n["block_3/coordsets/coords/type"] == "uniform"


def test_unknown_cell_type_is_refused():
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid, VTK_QUADRATIC_TETRA
    from vtkmodules.vtkCommonCore import vtkPoints
    from inshimtu2.blueprint import UnsupportedData
    ug = vtkUnstructuredGrid()
    pts = vtkPoints()
    for i in range(10):
        pts.InsertNextPoint(i, i % 2, i % 3)
    ug.SetPoints(pts)
    ug.InsertNextCell(VTK_QUADRATIC_TETRA, 10, list(range(10)))
    with pytest.raises(UnsupportedData):
        describe(ug)


def test_point_and_cell_arrays_with_the_same_name_both_survive():
    from vtkmodules.vtkFiltersCore import vtkPointDataToCellData
    img = wavelet()
    p2c = vtkPointDataToCellData()
    p2c.SetInputData(img)
    p2c.Update()
    both = img.NewInstance()
    both.DeepCopy(img)
    both.GetCellData().AddArray(p2c.GetOutput().GetCellData().GetArray("RTData"))
    n, _ = describe(both)
    assert n["fields/RTData/association"] == "vertex"
    assert n["fields/RTData_cell/association"] == "element"


def test_polygons_mixed_with_triangles_are_triangulated():
    from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray
    from vtkmodules.vtkCommonCore import vtkPoints
    pts = vtkPoints()
    for p in [(0, 0, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (3, 0, 0)]:
        pts.InsertNextPoint(p)
    polys = vtkCellArray()
    polys.InsertNextCell(5, [0, 1, 2, 3, 4])   # pentagon
    polys.InsertNextCell(3, [1, 5, 2])         # triangle
    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(polys)
    n, _ = describe(pd)
    assert n["topologies/mesh/elements/shape"] == "tri"


# -- more cases ------------------------------------------------------------
def points(coords):
    from vtkmodules.vtkCommonCore import vtkPoints
    pts = vtkPoints()
    for p in coords:
        pts.InsertNextPoint(p)
    return pts


def ug_with(cell_type, ids, coords):
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid
    ug = vtkUnstructuredGrid()
    ug.SetPoints(points(coords))
    ug.InsertNextCell(cell_type, len(ids), ids)
    return ug


CUBE = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]


def test_2d_image():
    n, _ = describe(wavelet((0, 9, 0, 4, 0, 0)))
    assert [n[f"coordsets/coords/dims/{k}"] for k in "ijk"] == [10, 5, 1]


def test_image_with_a_rotation_is_refused():
    from inshimtu2.blueprint import UnsupportedData
    img = wavelet()
    img.SetDirectionMatrix(0, -1, 0, 1, 0, 0, 0, 0, 1)
    with pytest.raises(UnsupportedData):
        describe(img)


def test_composite_passed_to_describe_is_refused():
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet
    from inshimtu2 import blueprint
    import catalyst_conduit as conduit
    with pytest.raises(blueprint.UnsupportedData):
        blueprint.describe(vtkMultiBlockDataSet(), conduit.Node())


def test_unsupported_data_object_is_refused():
    from vtkmodules.vtkCommonDataModel import vtkHyperTreeGrid
    from inshimtu2 import blueprint
    import catalyst_conduit as conduit
    with pytest.raises(blueprint.UnsupportedData):
        blueprint.describe(vtkHyperTreeGrid(), conduit.Node())


def test_composite_with_only_empty_leaves_sends_empty_meshes():
    """A rank may hold none of a file's blocks; it still sends every block."""
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkUnstructuredGrid
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, vtkUnstructuredGrid())
    mb.SetBlock(1, None)
    assert len(meshes(mb).child_names()) == 2


def test_composite_blocks_with_the_same_name_stay_apart():
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkCompositeDataSet
    mb = vtkMultiBlockDataSet()
    for i in range(3):
        mb.SetBlock(i, wavelet())
        mb.GetMetaData(i).Set(vtkCompositeDataSet.NAME(), "same name")
    node = meshes(mb)
    assert sorted(node.child_names()) == ["same_name", "same_name_", "same_name__"]


def test_unnamed_blocks_get_their_flat_index():
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, wavelet())
    mb.SetBlock(1, wavelet())
    node = meshes(mb)
    assert all(n.startswith("block_") for n in node.child_names()) and len(node.child_names()) == 2


def test_structured_grid_flat_in_a_middle_axis():
    """dims (4, 1, 3): the elements are 3 x 2, numbered over the two real axes."""
    from vtkmodules.vtkCommonDataModel import vtkStructuredGrid
    sg = vtkStructuredGrid()
    sg.SetDimensions(4, 1, 3)
    sg.SetPoints(points([(i, 0, k) for k in range(3) for i in range(4)]))
    n, _ = describe(sg)
    e = n["topologies/mesh/elements/dims"]
    assert (e["i"], e["j"]) == (3, 2) and not e.has_child("k")


def test_point_cloud_without_cells_is_a_point_mesh():
    """Particle output is often points with no cells."""
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkCommonCore import vtkFloatArray
    pd = vtkPolyData()
    pd.SetPoints(points([(0, 0, 0), (1, 2, 3), (4, 5, 6)]))
    mass = vtkFloatArray()
    mass.SetName("mass")
    for v in (1, 2, 3):
        mass.InsertNextValue(v)
    pd.GetPointData().AddArray(mass)
    n, _ = describe(pd)
    assert n["topologies/mesh/elements/shape"] == "point"
    assert list(np.asarray(n["topologies/mesh/elements/connectivity"])) == [0, 1, 2]
    assert list(np.asarray(n["fields/mass/values"])) == [1, 2, 3]


def test_voxel_becomes_hex_with_hex_node_order():
    from vtkmodules.vtkCommonDataModel import VTK_VOXEL
    n, _ = describe(ug_with(VTK_VOXEL, list(range(8)), CUBE))
    e = n["topologies/mesh/elements"]
    assert e["shape"] == "hex"
    assert list(np.asarray(e["connectivity"])) == [0, 1, 3, 2, 4, 5, 7, 6]


def test_pixel_becomes_quad_with_quad_node_order():
    from vtkmodules.vtkCommonDataModel import VTK_PIXEL
    n, _ = describe(ug_with(VTK_PIXEL, [0, 1, 2, 3], CUBE[:4]))
    e = n["topologies/mesh/elements"]
    assert e["shape"] == "quad"
    assert list(np.asarray(e["connectivity"])) == [0, 1, 3, 2]


def test_voxels_mixed_with_tets():
    from vtkmodules.vtkCommonDataModel import VTK_VOXEL, VTK_TETRA
    ug = ug_with(VTK_VOXEL, list(range(8)), CUBE + [(0, 0, 2)])
    ug.InsertNextCell(VTK_TETRA, 4, [4, 5, 6, 8])
    n, _ = describe(ug)
    e = n["topologies/mesh/elements"]
    assert e["shape"] == "mixed"
    assert list(np.asarray(e["shapes"])) == [12, 10]           # hex, tet
    assert list(np.asarray(e["connectivity"]))[:8] == [0, 1, 3, 2, 4, 5, 7, 6]


def test_array_name_with_a_slash():
    from vtkmodules.vtkCommonCore import vtkFloatArray
    img = wavelet()
    a = vtkFloatArray()
    a.SetName("u/v")
    a.SetNumberOfTuples(img.GetNumberOfPoints())
    a.Fill(1.0)
    img.GetPointData().AddArray(a)
    n, _ = describe(img)                                       # verify() inside
    assert n["fields"].has_child("u_v")


def test_bit_arrays_are_unpacked_and_string_arrays_skipped():
    from vtkmodules.vtkCommonCore import vtkBitArray, vtkStringArray
    img = wavelet()
    b = vtkBitArray()
    b.SetName("flags")
    for i in range(img.GetNumberOfPoints()):
        b.InsertNextValue(i % 3 == 0)
    img.GetPointData().AddArray(b)
    s = vtkStringArray()
    s.SetName("labels")
    s.SetNumberOfValues(img.GetNumberOfPoints())
    img.GetPointData().AddArray(s)
    n, _ = describe(img)
    assert sorted(n["fields"].child_names()) == ["RTData", "flags"]
    assert list(np.asarray(n["fields/flags/values"])[:4]) == [1, 0, 0, 1]


def test_unnamed_array_is_skipped():
    from vtkmodules.vtkCommonCore import vtkFloatArray
    img = wavelet()
    a = vtkFloatArray()
    a.SetNumberOfTuples(img.GetNumberOfPoints())
    img.GetPointData().AddArray(a)
    n, _ = describe(img)
    assert n["fields"].child_names() == ["RTData"]


def test_cell_array_named_like_the_renamed_one():
    """Point 'p', cell 'p' and cell 'p_cell': three distinct fields."""
    from vtkmodules.vtkCommonCore import vtkFloatArray
    img = wavelet((0, 2, 0, 2, 0, 2))

    def arr(name, n):
        a = vtkFloatArray()
        a.SetName(name)
        a.SetNumberOfTuples(n)
        a.Fill(len(name))
        return a
    img.GetPointData().AddArray(arr("p", img.GetNumberOfPoints()))
    img.GetCellData().AddArray(arr("p_cell", img.GetNumberOfCells()))
    img.GetCellData().AddArray(arr("p", img.GetNumberOfCells()))
    n, _ = describe(img)
    names = n["fields"].child_names()
    assert len(names) == len(set(names)) == 4                   # RTData, p, and two cell arrays


def test_two_component_and_tensor_fields():
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    img = wavelet((0, 2, 0, 2, 0, 2))
    for name, nc in (("uv", 2), ("stress", 9)):
        a = vtkDoubleArray()
        a.SetName(name)
        a.SetNumberOfComponents(nc)
        a.SetNumberOfTuples(img.GetNumberOfPoints())
        a.Fill(2.0)
        img.GetPointData().AddArray(a)
    n, _ = describe(img)
    assert n["fields/uv/values"].child_names() == ["x", "y"]
    assert n["fields/stress/values"].child_names() == [f"c{i}" for i in range(9)]


def test_integer_and_double_fields_keep_their_values():
    from vtkmodules.vtkCommonCore import vtkIntArray, vtkDoubleArray
    img = wavelet((0, 1, 0, 1, 0, 1))
    for cls, name in ((vtkIntArray, "i"), (vtkDoubleArray, "d")):
        a = cls()
        a.SetName(name)
        for v in range(img.GetNumberOfPoints()):
            a.InsertNextValue(v)
        img.GetPointData().AddArray(a)
    n, _ = describe(img)
    assert list(np.asarray(n["fields/i/values"])) == list(range(8))
    assert np.asarray(n["fields/d/values"]).dtype == np.float64


def test_unstructured_grid_without_points_is_refused():
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid
    from inshimtu2 import blueprint
    import catalyst_conduit as conduit
    with pytest.raises(blueprint.UnsupportedData):
        blueprint.describe(vtkUnstructuredGrid(), conduit.Node())


def test_lines_and_vertices():
    from vtkmodules.vtkCommonDataModel import VTK_LINE, VTK_VERTEX
    ug = ug_with(VTK_LINE, [0, 1], CUBE[:3])
    ug.InsertNextCell(VTK_VERTEX, 1, [2])
    n, _ = describe(ug)
    assert n["topologies/mesh/elements/shape"] == "mixed"


def test_describe_empty_verifies():
    import catalyst_conduit as conduit
    from inshimtu2 import blueprint
    n = conduit.Node()
    blueprint.describe_empty(n)
    verify(n)


def test_kept_arrays_stay_valid_after_the_source_is_gone():
    """The node points into the kept arrays: dropping the VTK object must not
    free memory the node still refers to while ``keep`` is alive."""
    import gc
    import catalyst_conduit as conduit
    from inshimtu2 import blueprint
    from vtkmodules.vtkFiltersSources import vtkSphereSource
    s = vtkSphereSource()
    s.SetThetaResolution(16)
    s.Update()
    pd = s.GetOutput()
    expect = np.array(pd.GetPoints().GetPoint(5))
    n = conduit.Node()
    keep = blueprint.describe(pd, n)
    del pd, s
    gc.collect()
    got = [float(np.asarray(n[f"coordsets/coords/values/{a}"])[5]) for a in "xyz"]
    assert np.allclose(got, expect)
    del keep


def test_layout_is_the_union_of_every_ranks_blocks_in_key_order():
    from inshimtu2.blueprint import layout
    r0 = [((1,), "fluid"), ((2,), None)]
    r1 = [((3,), "inlet"), ((2,), "solid")]
    r2 = []
    assert layout([r0, r1, r2]) == [((1,), "fluid"), ((2,), "solid"), ((3,), "inlet")]
    assert layout([r2, r1, r0]) == layout([r0, r1, r2])


def test_layout_names_are_safe_and_unique():
    from inshimtu2.blueprint import layout
    got = layout([[((1,), "a b/c"), ((2,), "a_b_c"), ((4,), None), ((5,), "block_4")]])
    assert [n for _k, n in got] == ["a_b_c", "a_b_c_", "block_4", "block_4_"]


def test_layout_of_nothing():
    from inshimtu2.blueprint import layout
    assert layout([[], []]) == []


def test_partitioned_collection_merges_partitions_per_data_set():
    from vtkmodules.vtkCommonDataModel import (vtkPartitionedDataSetCollection,
                                               vtkPartitionedDataSet, vtkCompositeDataSet)
    from inshimtu2 import blueprint
    pdc = vtkPartitionedDataSetCollection()
    a = vtkPartitionedDataSet()
    a.SetPartition(0, wavelet((0, 2, 0, 2, 0, 2)))
    a.SetPartition(1, wavelet((2, 4, 0, 2, 0, 2)))
    b = vtkPartitionedDataSet()
    pdc.SetPartitionedDataSet(0, a)
    pdc.SetPartitionedDataSet(1, b)
    pdc.GetMetaData(0).Set(vtkCompositeDataSet.NAME(), "two parts")
    mine = blueprint.blocks(pdc)
    assert [(k, n) for k, n, _ in mine] == [((0,), "two parts"), ((1,), None)]
    assert mine[0][2].GetNumberOfPoints() == 2 * 27 and mine[1][2] is None
    node = meshes(pdc)
    assert list(node.child_names()) == ["two_parts", "block_1"]


def test_partitioned_data_set_is_one_block():
    from vtkmodules.vtkCommonDataModel import vtkPartitionedDataSet
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, wavelet())
    assert list(meshes(pds).child_names()) == ["block_0"]


def test_unsupported_block_is_refused():
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkHyperTreeGrid
    from inshimtu2 import blueprint
    import catalyst_conduit as conduit
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, vtkHyperTreeGrid())
    mine = blueprint.blocks(mb)
    with pytest.raises(blueprint.UnsupportedData):
        blueprint.describe_meshes(mine, conduit.Node(), blueprint.layout([[(k, n) for k, n, _ in mine]]))


@pytest.mark.parametrize("kind", ["polyline", "polyvertex"])
def test_polylines_and_polyvertices_are_split(kind):
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    pts = vtkPoints()
    for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0)):
        pts.InsertNextPoint(p)
    cells = vtkCellArray()
    cells.InsertNextCell(3, [0, 1, 2])
    pd = vtkPolyData()
    pd.SetPoints(pts)
    (pd.SetLines if kind == "polyline" else pd.SetVerts)(cells)
    n, _ = describe(pd)
    assert n["topologies/mesh/elements/shape"] == ("line" if kind == "polyline" else "point")



@pytest.mark.parametrize("name", ["..", "."])
def test_a_block_named_like_a_path_step_is_renamed(name):
    from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet, vtkMultiBlockDataSet
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, wavelet())
    mb.GetMetaData(0).Set(vtkCompositeDataSet.NAME(), name)
    node = meshes(mb)
    assert list(node.child_names()) == [name.replace(".", "_")]


@pytest.mark.parametrize("name", ["..", "."])
def test_a_field_named_like_a_path_step_is_renamed(name):
    from vtkmodules.vtkCommonCore import vtkFloatArray
    ds = wavelet()
    arr = vtkFloatArray()
    arr.SetName(name)
    arr.SetNumberOfTuples(ds.GetNumberOfPoints())
    arr.Fill(1.0)
    ds.GetPointData().AddArray(arr)
    n, _ = describe(ds)
    assert n.has_path("fields/" + name.replace(".", "_") + "/values")



def test_a_one_point_structured_grid_is_a_point_mesh():
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkStructuredGrid
    pts = vtkPoints()
    pts.InsertNextPoint(1.0, 2.0, 3.0)
    sg = vtkStructuredGrid()
    sg.SetDimensions(1, 1, 1)
    sg.SetPoints(pts)
    from vtkmodules.vtkCommonCore import vtkFloatArray
    cell = vtkFloatArray()
    cell.SetName("c")
    cell.InsertNextValue(4.0)
    sg.GetCellData().AddArray(cell)                        # VTK gives it one cell
    assert sg.GetNumberOfCells() == 1
    n, _ = describe(sg)                                    # verified
    assert n["topologies/mesh/elements/shape"] == "point"
    assert np.ravel(n["topologies/mesh/elements/connectivity"]).tolist() == [0]
    assert n["fields/c/association"] == "element"
    assert np.ravel(n["fields/c/values"]).tolist() == [4.0]


def _poly(points, **cells):
    """Poly data from points and {"Lines": [[ids], ...], "Polys": ...}."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    pts = vtkPoints()
    for p in points:
        pts.InsertNextPoint(p)
    pd = vtkPolyData()
    pd.SetPoints(pts)
    for kind, lists in cells.items():
        ca = vtkCellArray()
        for ids in lists:
            ca.InsertNextCell(len(ids), ids)
        getattr(pd, "Set" + kind)(ca)
    return pd


def _cell_field(pd, values):
    from vtkmodules.util.numpy_support import numpy_to_vtk
    arr = numpy_to_vtk(np.asarray(values, dtype=np.float64), deep=1)
    arr.SetName("c")
    pd.GetCellData().AddArray(arr)
    return pd


SIX = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0), (3, 0, 0), (4, 1, 0)]
PENTAGON = [(0, 0, 0), (2, 0, 0), (3, 1, 0), (1, 2, 0), (-1, 1, 0)]


def test_a_polyline_beside_triangles_is_split():
    """vtkTriangleFilter's all-triangles fast path hands the polyline back
    whole; it must still become segments, with the polyline's cell data."""
    pd = _cell_field(_poly(SIX, Lines=[[3, 4, 5]], Polys=[[0, 1, 2]]), [7.0, 9.0])  # lines first
    n, _ = describe(pd)
    assert n["topologies/mesh/elements/shape"] == "mixed"
    assert sorted(n["fields/c/values"]) == [7.0, 7.0, 9.0]          # two segments, one triangle


def test_polyline_partitions_are_split_after_merging():
    from vtkmodules.vtkCommonDataModel import vtkPartitionedDataSet
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, _poly(SIX, Lines=[[0, 1, 2]]))
    pds.SetPartition(1, _poly(SIX, Lines=[[3, 4, 5]]))
    node = meshes(pds)
    assert node["block_0/topologies/mesh/elements/shape"] == "line"


def test_polygon_and_triangle_partitions_are_triangulated_together():
    """Each partition alone is one shape; merged they are polygons beside
    triangles, which Blueprint's mixed topology cannot hold."""
    from vtkmodules.vtkCommonDataModel import vtkPartitionedDataSet
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, _poly(PENTAGON, Polys=[[0, 1, 2, 3, 4]]))
    pds.SetPartition(1, _poly(SIX, Polys=[[0, 1, 2]]))
    node = meshes(pds)
    assert node["block_0/topologies/mesh/elements/shape"] == "tri"


def test_polygon_partition_beside_an_unstructured_one_is_triangulated():
    from vtkmodules.vtkCommonDataModel import vtkPartitionedDataSet
    from vtkmodules.vtkFiltersCore import vtkAppendFilter
    af = vtkAppendFilter()
    af.SetInputData(_poly(SIX, Polys=[[0, 1, 2]]))
    af.Update()
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, _poly(PENTAGON, Polys=[[0, 1, 2, 3, 4]]))
    pds.SetPartition(1, af.GetOutput())
    node = meshes(pds)
    assert node["block_0/topologies/mesh/elements/shape"] == "tri"


def test_split_cells_match_vtk_and_keep_their_cell_data():
    """Our split against vtkTriangleFilter's slow path (polygons present):
    the same cells, in the same order, with the same cell data."""
    from vtkmodules.vtkFiltersCore import vtkAppendFilter, vtkTriangleFilter
    from inshimtu2 import blueprint
    pts = SIX + [(5, 0, 0), (5, 1, 0)]
    pd = _cell_field(_poly(pts, Verts=[[0, 1, 2]], Lines=[[3, 4, 5, 6]],
                           Strips=[[0, 1, 2, 3, 4, 7]]), [1.0, 2.0, 3.0])

    def cells(ug):
        out = []
        for i in range(ug.GetNumberOfCells()):
            ids = ug.GetCell(i).GetPointIds()
            out.append((ug.GetCellType(i), tuple(ids.GetId(j) for j in range(ids.GetNumberOfIds())),
                        ug.GetCellData().GetArray("c").GetValue(i)))
        return out
    af = vtkAppendFilter()
    af.SetInputData(pd)
    af.Update()
    ours = cells(blueprint._split_cells(af.GetOutput()))
    tf = vtkTriangleFilter()
    tf.SetInputData(pd)
    tf.Update()
    af2 = vtkAppendFilter()
    af2.SetInputData(tf.GetOutput())
    af2.Update()
    assert ours == cells(af2.GetOutput())
    assert len(ours) == 3 + 3 + 4


def _ug(pd):
    from vtkmodules.vtkFiltersCore import vtkAppendFilter
    af = vtkAppendFilter()
    af.SetInputData(pd)
    af.Update()
    return af.GetOutput()


def test_a_polyline_in_an_unstructured_grid_is_split():
    """A .vtu may hold the multi-cells a .vtp does."""
    ug = _ug(_cell_field(_poly(SIX, Lines=[[3, 4, 5]], Polys=[[0, 1, 2]]), [7.0, 9.0]))
    n, _ = describe(ug)
    assert n["topologies/mesh/elements/shape"] == "mixed"
    assert sorted(n["fields/c/values"]) == [7.0, 7.0, 9.0]


def test_polygons_beside_other_shapes_in_an_unstructured_grid_are_triangulated():
    pts = PENTAGON + [(5, 0, 0), (6, 0, 0), (5, 1, 0)]
    ug = _ug(_cell_field(_poly(pts, Polys=[[0, 1, 2, 3, 4], [5, 6, 7]]), [4.0, 6.0]))
    n, _ = describe(ug)
    assert n["topologies/mesh/elements/shape"] == "tri"
    assert sorted(n["fields/c/values"]) == [4.0, 4.0, 4.0, 6.0]   # three triangles + one


def test_a_bit_array_keeps_its_values_when_cells_are_split():
    """Unpacked bit values are bytes: as VTK_BIT they were read as packed bits."""
    from vtkmodules.vtkCommonCore import vtkBitArray
    from inshimtu2 import blueprint
    pd = _poly(SIX, Lines=[[3, 4, 5]])
    bits = vtkBitArray()
    bits.SetName("b")
    bits.InsertNextValue(1)
    pd.GetCellData().AddArray(bits)
    out = blueprint._split_cells(_ug(pd))
    b = out.GetCellData().GetArray("b")
    assert [b.GetValue(i) for i in range(out.GetNumberOfCells())] == [1, 1]


def test_a_polygon_after_other_cells_is_triangulated_on_its_own_points():
    """Its point ids are not 0..n-1: TriangulateIds' grid ids must not be used
    as indices into the cell's points."""
    pts = [(5, 0, 0), (6, 0, 0), (5, 1, 0)] + PENTAGON
    ug = _ug(_cell_field(_poly(pts, Polys=[[0, 1, 2], [3, 4, 5, 6, 7]]), [6.0, 4.0]))
    n, _ = describe(ug)
    assert n["topologies/mesh/elements/shape"] == "tri"
    conn = np.asarray(n["topologies/mesh/elements/connectivity"]).reshape(-1, 3)
    assert sorted(set(conn[1:].ravel().tolist())) == [3, 4, 5, 6, 7]   # the pentagon's own


def test_layout_names_many_duplicates_as_before_and_quickly():
    """4000 blocks named "wall" (and names that collide with the suffixes):
    the same names as the plain search, without retrying every suffix."""
    import time
    from inshimtu2.blueprint import layout

    def plain(names):
        out, used = [], set()
        for n in names:
            while n in used:
                n += "_"
            used.add(n)
            out.append(n)
        return out
    names = ["wall"] * 4000 + ["wall__", "inlet", "wall", "inlet_", "inlet"]
    t = time.perf_counter()
    got = [n for _, n in layout([[((i,), n) for i, n in enumerate(names)]])]
    assert time.perf_counter() - t < 1.0
    assert got == plain(names)


COLLINEAR = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (0, 1, 0)]


@pytest.mark.parametrize("as_grid", [False, True])
def test_a_polygon_that_cannot_be_triangulated_fails_the_step(as_grid):
    """A collinear pentagon beside a triangle: VTK cannot triangulate it.
    Sending the triangle alone would drop the polygon and its cell data."""
    from inshimtu2.blueprint import UnsupportedData
    pd = _cell_field(_poly(COLLINEAR, Polys=[[0, 1, 2, 3, 4], [0, 1, 5]]), [1.0, 2.0])
    with pytest.raises(UnsupportedData, match="triangulated"):
        describe(_ug(pd) if as_grid else pd)


def test_two_component_bit_arrays_are_unpacked_whole():
    from vtkmodules.vtkCommonCore import vtkBitArray
    img = wavelet()
    b = vtkBitArray()
    b.SetName("flags")
    b.SetNumberOfComponents(2)
    b.SetNumberOfTuples(img.GetNumberOfPoints())
    want = [int(i % 3 == 0) for i in range(2 * img.GetNumberOfPoints())]
    for i, v in enumerate(want):
        b.SetValue(i, v)
    img.GetPointData().AddArray(b)
    n, _ = describe(img)
    assert list(np.asarray(n["fields/flags/values/x"])[:4]) == want[0:8:2]
    assert list(np.asarray(n["fields/flags/values/y"])[:4]) == want[1:8:2]


def test_a_partition_that_is_not_a_data_set_fails_the_step():
    """A hyper-tree grid partition beside an image: GetPartition() would give
    None for it, and the block would be sent as empty."""
    from vtkmodules.vtkCommonDataModel import (vtkHyperTreeGrid, vtkPartitionedDataSet,
                                               vtkPartitionedDataSetCollection)
    from inshimtu2 import blueprint
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, wavelet())
    pds.SetPartition(1, vtkHyperTreeGrid())
    pdc = vtkPartitionedDataSetCollection()
    pdc.SetPartitionedDataSet(0, pds)
    with pytest.raises(blueprint.UnsupportedData, match="vtkHyperTreeGrid"):
        blueprint.blocks(pdc)


def test_partitions_with_different_arrays_fail_the_step():
    """Merged, an array on one partition only would be dropped unseen."""
    from vtkmodules.vtkCommonDataModel import vtkPartitionedDataSet
    from inshimtu2 import blueprint
    pds = vtkPartitionedDataSet()
    pds.SetPartition(0, _cell_field(_poly(SIX, Polys=[[0, 1, 2]]), [1.0]))
    pds.SetPartition(1, _poly(SIX, Polys=[[3, 4, 5]]))
    with pytest.raises(blueprint.UnsupportedData, match="cell array 'c'"):
        blueprint.blocks(pds)
    # the same arrays on both: merged as before
    pds.SetPartition(1, _cell_field(_poly(SIX, Polys=[[3, 4, 5]]), [2.0]))
    node = meshes(pds)
    assert sorted(node["block_0/fields/c/values"]) == [1.0, 2.0]


def test_unsupported_cells_are_refused_before_any_is_rebuilt(monkeypatch):
    """A polyline beside a quadratic edge: the polyline would be split by
    VTK's own code first, with a shape this cannot send beside it."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid
    from inshimtu2 import blueprint
    pts = vtkPoints()
    for p in SIX:
        pts.InsertNextPoint(p)
    ug = vtkUnstructuredGrid()
    ug.SetPoints(pts)
    ug.InsertNextCell(4, 3, [0, 1, 2])              # VTK_POLY_LINE
    ug.InsertNextCell(21, 3, [3, 4, 5])             # VTK_QUADRATIC_EDGE

    def rebuilt(*a):
        raise AssertionError("rebuilt before the shapes were checked")
    monkeypatch.setattr(blueprint, "_split_cells", rebuilt)
    monkeypatch.setattr(blueprint, "_triangulate_polygons", rebuilt)
    with pytest.raises(blueprint.UnsupportedData, match="21"):
        describe(ug)
