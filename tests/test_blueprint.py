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
    import catalyst_conduit as conduit
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkCompositeDataSet
    from inshimtu2 import blueprint
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, wavelet())
    mb.GetMetaData(0).Set(vtkCompositeDataSet.NAME(), "fluid/core")
    mb.SetBlock(1, None)
    mb.SetBlock(2, wavelet((0, 2, 0, 2, 0, 2)))
    n = conduit.Node()
    blueprint.describe_meshes(mb, n)
    names = list(n.child_names())
    assert names[0] == "fluid_core" and names[1].startswith("block_") and len(names) == 2
    for name in names:
        verify(n[name])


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
