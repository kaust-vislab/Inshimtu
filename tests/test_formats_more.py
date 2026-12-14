"""More formats as they come: legacy FIELD blocks with string arrays, poly
data mixing polygons with vertices and lines, NetCDF variables on several
sets of dimensions."""
import json
import os
import struct
import subprocess

import numpy as np
import pytest

from conftest import ROOT, PIPELINES, needs_catalyst, needs_vtk, pvpython_or_skip

pytestmark = needs_vtk


# --- a complete binary legacy file: a vtkIdType FIELD array, then a string one
#     (vtkIdType FIELD array followed by a string FIELD array)

def _image_with_ids_then_strings(first_cls):
    import vtkmodules.vtkCommonCore as cc
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    src = vtkRTAnalyticSource()
    src.SetWholeExtent(0, 9, 0, 9, 0, 9)
    src.Update()
    img = src.GetOutput()
    n = img.GetNumberOfPoints()
    ids = getattr(cc, first_cls)()
    ids.SetName("ids")
    ids.SetNumberOfTuples(n)
    for i in range(n):
        ids.SetValue(i, i)
    img.GetPointData().AddArray(ids)           # not an attribute: a FIELD array
    s = cc.vtkStringArray()
    s.SetName("label")
    s.SetNumberOfTuples(n)
    for i in range(n):
        s.SetValue(i, "x")
    img.GetPointData().AddArray(s)             # the next FIELD array: type "string"
    return img


@pytest.mark.parametrize("version", [42, 51])
def test_binary_idtype_field_array_before_a_string_array_is_not_incomplete(tmp_path, version):
    """VTK reads the file in full; legacy.complete() says False (the 4-byte
    reading lands on 'label 1 1000 string', which _section_at does not take
    for a FIELD array line because 'string' is not in SIZES; the 8-byte
    reading runs past the end of the file, so _Short). The watcher then waits
    for it for ever; the docstring promises None ("read as before") for files
    with strings."""
    from vtkmodules.vtkIOLegacy import vtkDataSetWriter

    from inshimtu2 import legacy, reader
    from inshimtu2.watch import Watcher
    f = tmp_path / "s_1.vtk"
    w = vtkDataSetWriter()
    w.SetInputData(_image_with_ids_then_strings("vtkIdTypeArray"))
    w.SetFileName(str(f))
    w.SetFileTypeToBinary()
    w.SetFileVersion(version)
    w.Write()
    data = reader.read(str(f))
    assert data.GetPointData().GetArray("ids") is not None              # VTK reads it whole
    assert data.GetPointData().GetAbstractArray("label") is not None
    assert legacy.complete(str(f)) is not False
    wt = Watcher(str(tmp_path), r"s_(\d+)\.vtk", existing=True)
    assert [it.step for it in wt.scan(force=True)] == [1]


# --- poly data with a polygon beside vertices or lines: their cell
#     data reaches Catalyst wrong (or the step fails although nothing is wrong)

def _poly(verts, lines, polys, values):
    import vtkmodules.vtkCommonCore as cc
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    pd = vtkPolyData()
    pts = cc.vtkPoints()
    for x, y in [(0, 0), (1, 0), (0, 1), (2, 0), (3, 0), (3.5, 1), (3, 2), (2, 2)]:
        pts.InsertNextPoint(x, y, 0)
    pd.SetPoints(pts)
    for setter, cells in ((pd.SetVerts, verts), (pd.SetLines, lines), (pd.SetPolys, polys)):
        ca = vtkCellArray()
        for c in cells:
            ca.InsertNextCell(len(c))
            for q in c:
                ca.InsertCellPoint(q)
        setter(ca)
    a = cc.vtkDoubleArray()
    a.SetName("temperature")
    a.SetNumberOfTuples(len(values))
    for i, v in enumerate(values):
        a.SetValue(i, v)
    pd.GetCellData().AddArray(a)
    return pd


def _per_shape(node):
    """{Blueprint shape id: sorted values of 'temperature' on cells of that shape}."""
    shapes = np.asarray(node["topologies/mesh/elements/shapes"]).tolist()
    values = np.asarray(node["fields/temperature/values"]).tolist()
    out = {}
    for s, v in zip(shapes, values):
        out.setdefault(int(s), []).append(v)
    return {k: sorted(v) for k, v in out.items()}


def test_vertex_and_line_beside_a_polygon_keep_their_cell_data():
    """vtkTriangleFilter (VTK in ParaView 6.2.1) gives the vertex an
    uninitialized value and the line the vertex's; the _SOURCE_CELL check
    only counts distinct ids, so the garbage id passes. Catalyst received
    [4.7e-310, 300, 320, 320, 320] for this file end to end (record of a
    dump script), and the step counted as processed."""
    import catalyst_conduit as conduit

    from inshimtu2 import blueprint
    pd = _poly([[0]], [[1, 2]], [[3, 4, 5, 6, 7]], [300.0, 310.0, 320.0])
    n = conduit.Node()
    keep = blueprint.describe(pd, n)   # noqa: F841  (n points into these)
    assert _per_shape(n) == {1: [300.0], 3: [310.0], 5: [320.0, 320.0, 320.0]}


def test_two_vertices_and_two_lines_beside_a_polygon_are_described():
    """Same VTK behaviour; here the garbage ids collide and the step fails
    with 'cells [2, 3] cannot be triangulated', though the pentagon is fine
    and the lines are not polygons."""
    import catalyst_conduit as conduit

    from inshimtu2 import blueprint
    pd = _poly([[0], [1]], [[1, 2], [0, 2]], [[3, 4, 5, 6, 7]], [1.0, 2.0, 3.0, 4.0, 5.0])
    n = conduit.Node()
    keep = blueprint.describe(pd, n)   # noqa: F841
    assert _per_shape(n) == {1: [1.0, 2.0], 3: [3.0, 4.0], 5: [5.0, 5.0, 5.0]}


# --- NetCDF variables on several sets of dimensions

def _nc_name(s):
    b = s.encode()
    return struct.pack(">i", len(b)) + b + b"\0" * (-len(b) % 4)


def _write_netcdf_two_shapes(path):
    """NetCDF-3 classic: u(z, y, x) and v(y, x), doubles, no attributes."""
    dims = [("z", 2), ("y", 3), ("x", 4)]
    u = np.arange(24, dtype=">f8")
    v = np.arange(100, 112, dtype=">f8")
    variables = [("u", [0, 1, 2], u), ("v", [1, 2], v)]

    def header(begins):
        h = b"CDF\x01" + struct.pack(">i", 0)
        h += struct.pack(">ii", 0x0A, len(dims)) + b"".join(_nc_name(n) + struct.pack(">i", k)
                                                             for n, k in dims)
        h += struct.pack(">ii", 0, 0) + struct.pack(">ii", 0x0B, len(variables))
        for (n, dimids, data), begin in zip(variables, begins):
            h += _nc_name(n) + struct.pack(">i", len(dimids))
            h += b"".join(struct.pack(">i", d) for d in dimids)
            h += struct.pack(">ii", 0, 0) + struct.pack(">iii", 6, data.nbytes, begin)
        return h
    begins, pos = [], len(header([0] * len(variables)))
    for _n, _d, data in variables:
        begins.append(pos)
        pos += data.nbytes
    with open(path, "wb") as f:
        f.write(header(begins) + b"".join(d.tobytes() for _n, _d, d in variables))


def test_netcdf_variables_on_other_dimensions_are_a_block_each(tmp_path):
    """VTK's CF reader loads only the variables on the dimensions of the
    first variable with the most dimensions and skips the rest with a warning
    on stderr; the step succeeds without 'v' (a 2-D surface field beside 3-D
    ones, as T2 beside T). Either pass it or fail the read; README (Reading
    formats, Limitations) says nothing of it."""
    from inshimtu2 import reader
    f = tmp_path / "s_1.nc"
    _write_netcdf_two_shapes(str(f))
    data = reader.read(str(f))
    blocks = {data.GetMetaData(i).Get(data.NAME()): data.GetBlock(i)
              for i in range(data.GetNumberOfBlocks())}
    assert set(blocks) == {"z_y_x", "y_x"}
    u = blocks["z_y_x"].GetPointData().GetArray("u")
    v = blocks["y_x"].GetPointData().GetArray("v")
    assert u.GetNumberOfTuples() == 24 and u.GetValue(23) == 23
    assert v.GetNumberOfTuples() == 12 and v.GetValue(0) == 100


# --- a binary 8-byte 'long' array cut at half its length cannot be told from
#     a whole 4-byte one without its final newline: never complete, at most
#     UNTERMINATED (read once unchanged for 2 s)

def test_binary_long_array_cut_at_half_is_never_complete(tmp_path):
    import vtkmodules.vtkCommonCore as cc
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOLegacy import vtkDataSetWriter

    from inshimtu2 import legacy
    src = vtkRTAnalyticSource()
    src.SetWholeExtent(0, 3, 0, 3, 0, 3)
    src.Update()
    img = src.GetOutput()
    n = img.GetNumberOfPoints()
    a = cc.vtkLongArray()
    a.SetName("l")
    a.SetNumberOfTuples(n)
    for i in range(n):
        a.SetValue(i, 1000 + i)
    img.GetPointData().AddArray(a)
    whole = tmp_path / "whole.vtk"
    w = vtkDataSetWriter()
    w.SetInputData(img)
    w.SetFileName(str(whole))
    w.SetFileTypeToBinary()
    w.Write()
    data = whole.read_bytes()
    start = data.index(b"l 1 %d long\n" % n) + len(b"l 1 %d long\n" % n)
    cut = tmp_path / "cut.vtk"
    cut.write_bytes(data[:start + 4 * n])           # half of the 8-byte values
    assert legacy.complete(str(cut)) in (False, legacy.UNTERMINATED)


@needs_catalyst
def test_netcdf_with_two_sets_of_dimensions_end_to_end(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    _write_netcdf_two_shapes(str(w / "s_1.nc"))
    rec = tmp_path / "rec.jsonl"
    p = subprocess.run([pvpython_or_skip(), os.path.join(ROOT, "run_inshimtu2.py"), "--watch", str(w),
                        "--pattern", r"s_(\d+)\.nc", "--replay",
                        "--script", os.path.join(PIPELINES, "record.py"),
                        "--catalyst-lib", os.environ["INSHIMTU_CATALYST_LIB"]],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, INSHIMTU_TEST_RECORD=str(rec)))
    assert p.returncode == 0, p.stdout + p.stderr
    got = json.loads(rec.read_text().splitlines()[0])
    assert {"u", "v"} <= set(got["arrays"]), got
