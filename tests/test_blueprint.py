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
    assert [np.asarray(n[f"coordsets/coords/values/{a}"]).size for a in "xyz"] == [3, 4, 2]
    assert np.allclose(np.asarray(n["coordsets/coords/values/x"]), [0, 0.25, 1])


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
    assert n["fields/RTData/association"] == "element"
    assert n["fields/RTData_vertex/association"] == "vertex"
    assert n["fields/RTData_vertex/display_name"] == "RTData"       # what a script sees


def test_2d_image():
    n, _ = describe(wavelet((0, 9, 0, 4, 0, 0)))
    assert [n[f"coordsets/coords/dims/{k}"] for k in "ijk"] == [10, 5, 1]


def test_image_with_a_rotation_is_refused():
    from inshimtu2.blueprint import UnsupportedData
    img = wavelet()
    img.SetDirectionMatrix(0, -1, 0, 1, 0, 0, 0, 0, 1)
    with pytest.raises(UnsupportedData):
        describe(img)


def test_unsupported_data_object_is_refused():
    from vtkmodules.vtkCommonDataModel import vtkHyperTreeGrid
    from inshimtu2 import blueprint
    import catalyst_conduit as conduit
    with pytest.raises(blueprint.UnsupportedData):
        blueprint.describe(vtkHyperTreeGrid(), conduit.Node())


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


def test_kept_arrays_stay_valid_after_the_source_is_gone():
    """The node points into the kept arrays: dropping the VTK object must not
    free memory the node still refers to while ``keep`` is alive."""
    import gc
    img = wavelet()
    expect = np.array(img.GetPointData().GetArray("RTData"))
    n, keep = describe(img)
    del img
    gc.collect()
    assert np.array_equal(np.asarray(n["fields/RTData/values"]), expect)
    del keep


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


def _image_with(array):
    from vtkmodules.vtkCommonDataModel import vtkImageData
    im = vtkImageData()
    im.SetExtent(0, 2, 0, 2, 0, 2)
    array.SetName("ids")
    for i in range(im.GetNumberOfPoints()):
        array.InsertNextValue(i)
    im.GetPointData().AddArray(array)
    return im


@pytest.mark.parametrize("cls", ["vtkIdTypeArray", "vtkTypeInt64Array", "vtkTypeUInt64Array",
                                 "vtkLongLongArray"])
def test_64_bit_integer_arrays_are_described(cls):
    import catalyst_conduit as conduit
    import vtkmodules.vtkCommonCore as core
    from inshimtu2 import blueprint
    n = conduit.Node()
    keep = blueprint.describe(_image_with(getattr(core, cls)()), n)
    assert list(n["fields/ids/values"]) == list(range(27))
    assert keep


def test_describing_again_leaves_nothing_of_the_last_data_set():
    import catalyst_conduit as conduit
    from inshimtu2 import blueprint
    n = conduit.Node()
    _first = blueprint.describe(wavelet(), n)
    _second = blueprint.describe(wavelet((0, 2, 0, 2, 0, 2)), n)
    assert n["fields"].child_names() == ["RTData"]
    assert np.asarray(n["fields/RTData/values"]).size == 27


def test_an_array_stored_by_component_is_described():
    from vtkmodules.vtkCommonCore import vtkSOATypeFloat32Array
    img = wavelet()
    a = vtkSOATypeFloat32Array()
    a.SetName("vec")
    a.SetNumberOfComponents(3)
    a.SetNumberOfTuples(img.GetNumberOfPoints())
    for c in range(3):
        a.FillComponent(c, c)
    img.GetPointData().AddArray(a)
    n, _keep = describe(img)
    assert [float(np.asarray(n[f"fields/vec/values/{c}"])[7]) for c in "xyz"] == [0, 1, 2]


def test_a_vector_is_passed_in_vtks_own_memory_layout():
    """One array per component makes ParaView build an array type some of its
    filters cannot read: each component is a
    stride through VTK's array, not a copy."""
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    from vtkmodules.util.numpy_support import vtk_to_numpy
    img = wavelet()
    a = vtkDoubleArray()
    a.SetName("vec")
    a.SetNumberOfComponents(3)
    for i in range(img.GetNumberOfPoints()):
        a.InsertNextTuple3(i, 2 * i, 3 * i)
    img.GetPointData().AddArray(a)
    n, _ = describe(img)
    got = np.asarray(n["fields/vec/values/y"])
    assert got.strides == (24,) and np.shares_memory(got, vtk_to_numpy(a))
    assert np.array_equal(got, 2.0 * np.arange(len(got)))


@pytest.mark.parametrize("where", ["GetPointData", "GetCellData"])
@pytest.mark.parametrize("extra", [3, -3])
def test_an_array_that_does_not_fit_the_mesh_is_refused(where, extra):
    """ParaView drops the whole mesh for it, and catalyst_execute still
    returns success: the scripts would run on nothing."""
    from vtkmodules.vtkCommonCore import vtkFloatArray
    from inshimtu2.blueprint import UnsupportedData
    img = wavelet()
    a = vtkFloatArray()
    a.SetName("odd one")
    a.SetNumberOfTuples((img.GetNumberOfPoints() if where == "GetPointData" else img.GetNumberOfCells()) + extra)
    a.Fill(1)
    getattr(img, where)().AddArray(a)
    with pytest.raises(UnsupportedData, match="'odd one'"):
        describe(img)


def test_ghosts_are_marked_for_points_and_cells():
    """As ParaView's own conversion marks them."""
    from vtkmodules.vtkCommonCore import vtkUnsignedCharArray
    img = wavelet()
    for data, count in ((img.GetPointData(), img.GetNumberOfPoints()), (img.GetCellData(), img.GetNumberOfCells())):
        g = vtkUnsignedCharArray()
        g.SetName("vtkGhostType")
        g.SetNumberOfTuples(count)
        g.Fill(1)
        data.AddArray(g)
    n, _ = describe(img)
    for path, assoc in (("vtkGhostType", "element"), ("vtkGhostType_vertex", "vertex")):
        assert n[f"fields/{path}/association"] == assoc
        assert n[f"state/metadata/vtk_fields/{path}/attribute_type"] == "Ghosts"


def test_an_empty_array_is_left_out():
    """ParaView skips one too: it must not cost the step."""
    from vtkmodules.vtkCommonCore import vtkFloatArray
    img = wavelet()
    a = vtkFloatArray()
    a.SetName("nothing")
    img.GetPointData().AddArray(a)
    n, _ = describe(img)
    assert n["fields"].child_names() == ["RTData"]


def test_rectilinear_coordinates_that_do_not_fit_are_refused():
    from vtkmodules.vtkCommonDataModel import vtkRectilinearGrid
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from inshimtu2.blueprint import UnsupportedData
    g = vtkRectilinearGrid()
    g.SetDimensions(4, 2, 2)
    for axis, count in zip("XYZ", (4, 3, 2)):
        getattr(g, f"Set{axis}Coordinates")(numpy_to_vtk(np.arange(float(count)), deep=1))
    with pytest.raises(UnsupportedData, match="3 y coordinates for 2 points"):
        describe(g)


def test_an_empty_rectilinear_grid_is_described():
    """VTK keeps one coordinate per axis for it."""
    from vtkmodules.vtkCommonDataModel import vtkRectilinearGrid
    n, _ = describe(vtkRectilinearGrid())
    assert n["topologies/mesh/type"] == "rectilinear"
    assert [np.size(n[f"coordsets/coords/values/{axis}"]) for axis in "xyz"] == [0, 0, 0]


@pytest.mark.parametrize("names, want", [(("a/b", "a_b", ".."), {"a_b_": 0, "a_b": 1, "__": 2}),
                                         (("a_b", "a/b", "a_b_"), {"a_b": 0, "a_b__": 1, "a_b_": 2})])
def test_field_data_names_with_a_slash_stay_apart(names, want):
    """An array whose name needs no change keeps it, wherever it stands."""
    from vtkmodules.vtkCommonCore import vtkFloatArray
    img = wavelet()
    for v, name in enumerate(names):
        a = vtkFloatArray()
        a.SetName(name)
        a.InsertNextValue(v)
        img.GetFieldData().AddArray(a)
    n, _keep = describe(img)
    got = {k: float(np.asarray(n[f"state/fields/{k}"]).flat[0]) for k in n["state/fields"].child_names()}
    assert got == want
