"""Legacy VTK files: whether one is complete, from its own sections."""
import pytest

from conftest import needs_vtk

pytestmark = needs_vtk


def _datasets():
    from vtkmodules.vtkCommonCore import vtkDoubleArray, vtkFloatArray, vtkIntArray, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkRectilinearGrid, vtkStructuredGrid
    from vtkmodules.vtkFiltersCore import vtkPolyDataNormals, vtkStripper
    from vtkmodules.vtkFiltersGeneral import vtkRectilinearGridToTetrahedra
    from vtkmodules.vtkFiltersSources import vtkSphereSource
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource

    def arrays(ds, tensors=True):
        for where, k in ((ds.GetPointData(), ds.GetNumberOfPoints()),
                         (ds.GetCellData(), ds.GetNumberOfCells())):
            v = vtkFloatArray()
            v.SetName("vec")
            v.SetNumberOfComponents(3)
            v.SetNumberOfTuples(k)
            v.Fill(1.5)
            where.SetVectors(v)
            i = vtkIntArray()
            i.SetName("ids")
            i.SetNumberOfTuples(k)
            i.Fill(3)
            where.AddArray(i)
            if tensors:
                t = vtkDoubleArray()
                t.SetName("ten")
                t.SetNumberOfComponents(9)
                t.SetNumberOfTuples(k)
                t.Fill(0.25)
                where.SetTensors(t)
        f = vtkFloatArray()
        f.SetName("fd")
        f.SetNumberOfTuples(2)
        f.Fill(9)
        ds.GetFieldData().AddArray(f)
        return ds
    src = vtkRTAnalyticSource()
    src.SetWholeExtent(0, 5, 0, 4, 0, 3)
    src.Update()
    img = src.GetOutput()
    rg = vtkRectilinearGrid()
    rg.SetDimensions(4, 3, 2)
    for put, n in ((rg.SetXCoordinates, 4), (rg.SetYCoordinates, 3), (rg.SetZCoordinates, 2)):
        a = vtkDoubleArray()
        for x in range(n):
            a.InsertNextValue(x * 0.5)
        put(a)
    pts = vtkPoints()
    for k in range(2):
        for j in range(3):
            for i in range(4):
                pts.InsertNextPoint(i, j, k * 1.1)
    sg = vtkStructuredGrid()
    sg.SetDimensions(4, 3, 2)
    sg.SetPoints(pts)
    sph = vtkSphereSource()
    nrm = vtkPolyDataNormals()
    nrm.SetInputConnection(sph.GetOutputPort())
    strips = vtkStripper()
    strips.SetInputConnection(nrm.GetOutputPort())
    strips.Update()
    pd = strips.GetOutput()
    tet = vtkRectilinearGridToTetrahedra()
    tet.SetInputData(rg)
    tet.Update()
    ug = tet.GetOutput()
    ug.GetCellData().Initialize()
    return {"image": arrays(img), "rectilinear": arrays(rg), "structured": arrays(sg),
            "poly": arrays(pd, tensors=False), "unstructured": arrays(ug)}


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    from vtkmodules.vtkIOLegacy import vtkDataSetWriter
    d = tmp_path_factory.mktemp("legacy")
    out = []
    for name, ds in _datasets().items():
        for binary in (False, True):
            for version in (42, 51):
                f = d / f"{name}_{'bin' if binary else 'ascii'}_{version}.vtk"
                w = vtkDataSetWriter()
                w.SetInputData(ds)
                w.SetFileName(str(f))
                w.SetFileTypeToBinary() if binary else w.SetFileTypeToASCII()
                w.SetFileVersion(version)
                w.Write()
                out.append(f)
    return out


def _at_a_section_boundary(data, p):
    """A cut between two whole sections, which cannot be told from a
    complete file (documented)."""
    return data[:p].endswith(b"\n") and data[p:].lstrip()[:1].isalpha()


def test_every_file_vtk_writes_is_complete(written):
    from inshimtu2 import legacy
    assert {f.name: legacy.complete(str(f)) for f in written} == {f.name: True for f in written}


def test_a_file_cut_anywhere_inside_a_section_is_incomplete(written, tmp_path):
    """VTK reads such a file without an error: the arrays it could not read
    come back full length, or are missing (probed with VTK 9.6)."""
    from inshimtu2 import legacy
    cut = tmp_path / "cut.vtk"
    for f in written:
        data = f.read_bytes()
        for p in range(0, len(data), max(1, len(data) // 300)):
            cut.write_bytes(data[:p])
            if _at_a_section_boundary(data, p):
                continue
            got = legacy.complete(str(cut))
            # a cut is never complete; one inside the last value of a section
            # (ASCII "0." of "0.5") looks like a file without its final
            # newline: unterminated, which the watcher waits on (UNTERMINATED_SETTLE)
            where = (f.name, p, data[max(0, p - 30):p + 10])
            assert got is not True, where
            if got is not False:
                assert got == legacy.UNTERMINATED and not data[:p].endswith(b"\n"), where


def test_a_legacy_file_waits_until_it_is_complete(tmp_path):
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOLegacy import vtkDataSetWriter

    from inshimtu2.watch import Watcher
    src = vtkRTAnalyticSource()
    src.SetWholeExtent(0, 9, 0, 9, 0, 9)
    whole = tmp_path / "whole.vtk"
    w = vtkDataSetWriter()
    w.SetInputConnection(src.GetOutputPort())
    w.SetFileName(str(whole))
    w.Write()
    data = whole.read_bytes()
    whole.unlink()
    f = tmp_path / "s_1.vtk"
    f.write_bytes(data[:len(data) // 3])
    wt = Watcher(str(tmp_path), r"s_(\d+)\.vtk", existing=True)
    assert wt.scan(force=True) == [] and wt.waiting() == [str(f)]
    f.write_bytes(data)
    assert [it.step for it in wt.scan(force=True)] == [1]


def test_what_it_does_not_follow_is_read_as_before(tmp_path):
    from inshimtu2 import legacy
    f = tmp_path / "s.vtk"
    f.write_text("# vtk DataFile Version 3.0\nt\nASCII\nDATASET TABLE\nROW_DATA 1\n"
                 "FIELD FieldData 1\nc 1 1 float\n1\n")
    assert legacy.complete(str(f)) is None
    # (strings are followed: a line each)
    f.write_text("# vtk DataFile Version 3.0\nt\nASCII\nDATASET POLYDATA\nPOINTS 1 float\n0 0 0\n"
                 "POINT_DATA 1\nSCALARS names string\nLOOKUP_TABLE default\nabc\n")
    assert legacy.complete(str(f)) is True


def test_a_section_line_is_not_taken_for_ascii_values(tmp_path):
    """SCALARS u float 3 for one point, then (instead of its 3 values) the
    next section's line: its 3 words are not 3 floats."""
    from inshimtu2 import legacy
    head = ("# vtk DataFile Version 4.2\nt\nASCII\nDATASET POLYDATA\nPOINTS 1 float\n0 0 0\n"
            "POINT_DATA 1\nSCALARS u float 3\nLOOKUP_TABLE default\n")
    cut = tmp_path / "cut.vtk"
    cut.write_text(head + "FIELD FieldData 0\n")
    assert legacy.complete(str(cut)) is False
    whole = tmp_path / "whole.vtk"
    whole.write_text(head + "1 2 3\n")
    assert legacy.complete(str(whole)) is True
    last = tmp_path / "last.vtk"
    last.write_text(head + "1 2 nan")             # no final newline: may be cut there
    assert legacy.complete(str(last)) == legacy.UNTERMINATED


def test_structured_points_cut_after_dimensions_is_incomplete(tmp_path):
    from inshimtu2 import legacy
    head = "# vtk DataFile Version 4.2\nx\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\n"
    f = tmp_path / "a.vtk"
    f.write_text(head)
    assert legacy.complete(str(f)) is False
    f.write_text(head + "ORIGIN 5 5 0\nSPACING 0.5 0.5 1\n")
    assert legacy.complete(str(f)) is True
    f.write_text(head + "ASPECT_RATIO 0.5 0.5 1\nORIGIN 5 5 0\n")       # the old name
    assert legacy.complete(str(f)) is True


def test_a_file_cut_before_any_section_its_type_requires_is_incomplete(written, tmp_path):
    """The REQUIRED table, against every type VTK writes: a cut right before a
    required section (a cut between sections, otherwise invisible) is never
    complete, and every type in the table is exercised."""
    import re
    from inshimtu2 import legacy
    cut = tmp_path / "cut.vtk"
    types = set()
    for f in written:
        data = f.read_bytes()
        dataset = re.search(rb"^DATASET (\w+)", data, re.M).group(1).decode()
        types.add(dataset)
        needed = set().union(*legacy.REQUIRED[dataset])
        needed |= {other for (d, kw), other in legacy.TOGETHER.items() if d == dataset}
        for m in re.finditer(rb"^([A-Z_]+)\b", data, re.M):
            if m.group(1).decode() in needed:
                cut.write_bytes(data[:m.start()])
                assert legacy.complete(str(cut)) is False, (f.name, m.group(1))
    assert types == set(legacy.REQUIRED)


# -- the writers' table, from VTK 9.7.2's vtkDataWriter (CodeRabbit round 7;
# bytes trimmed from what ParaView 6.2.1's VTK wrote) --
import struct  # noqa: E402

from inshimtu2 import legacy  # noqa: E402

HEAD = b"# vtk DataFile Version 5.1\nvtk output\nASCII\nDATASET POLYDATA\nPOINTS 1 float\n0 0 0 \n"


def _check_bytes(tmp_path, data):
    f = tmp_path / "f.vtk"
    f.write_bytes(data)
    return legacy.complete(str(f))


def test_an_unnamed_component_does_not_end_metadata(tmp_path):
    # vtkFloatArray "pv" (3 comps), only component 2 named: VTK writes a blank line per unnamed one
    whole = (HEAD + b"POINT_DATA 1\nVECTORS pv float\n1.5 2.5 3.5 \n"
             b"METADATA\nCOMPONENT_NAMES\n\n\nz\n\nNORMALS n float\n0 0 1 \n")
    assert _check_bytes(tmp_path, whole) is True
    cut = whole[:whole.index(b"COMPONENT_NAMES\n") + len(b"COMPONENT_NAMES\n\n")]
    assert _check_bytes(tmp_path, cut) is False


def test_an_empty_string_in_an_information_key_does_not_end_metadata(tmp_path):
    whole = (HEAD + b"POINT_DATA 1\nVECTORS v float\n1 2 3 \nMETADATA\nINFORMATION 1\n"
             b"NAME INPUT_REQUIRED_DATA_TYPE LOCATION vtkAlgorithm\nDATA 2\n\nvtkX\n\n"
             b"NORMALS n float\n0 0 1 \n")
    assert _check_bytes(tmp_path, whole) is True
    # cut after "DATA 2" and its blank first string: an integer key ("DATA
    # 2") at the end of a whole file looks the same, so not True but maybe
    cut = whole[:whole.index(b"DATA 2\n") + len(b"DATA 2\n\n")]
    assert _check_bytes(tmp_path, cut) == legacy.UNTERMINATED
    # cut inside the strings, with more to come: no reading fits
    assert _check_bytes(tmp_path, whole[:whole.index(b"vtkX")]) is not True


def test_a_named_lookup_table_follows_its_scalars(tmp_path):
    scal = HEAD + b"POINT_DATA 1\nSCALARS lsc float \nLOOKUP_TABLE mylut\n1.5 \n"
    assert _check_bytes(tmp_path, scal) is False
    assert _check_bytes(tmp_path, scal + b"LOOKUP_TABLE mylut 1\n1 0 0 1\n\n") is True


def test_vtkidtype_is_always_four_bytes(tmp_path):
    head = (b"# vtk DataFile Version 5.1\nvtk output\nBINARY\nDATASET STRUCTURED_POINTS\n"
            b"DIMENSIONS 3 3 2\nSPACING 1 1 1\nORIGIN 0 0 0\nCELL_DATA 4\nGLOBAL_IDS gid vtkIdType\n"
            + struct.pack(">4i", 0, 1, 2, 3))
    assert _check_bytes(tmp_path, head + b"\nFIELD FieldData ") is False
    assert _check_bytes(tmp_path, head + b"\nFIELD FieldData") is False
    assert _check_bytes(tmp_path, head + b"\nFIELD FieldData 1\nf 1 4 float\n"
                 + struct.pack(">4f", 1, 1, 1, 1) + b"\n") is True


def test_extent_replaces_dimensions(tmp_path):
    # vtkStructuredPointsWriter.SetWriteExtent(True)
    head = (b"# vtk DataFile Version 4.2\nvtk output\nASCII\nDATASET STRUCTURED_POINTS\n"
            b"EXTENT 1 3 0 2 2 3\nSPACING 0.5 1 2\nORIGIN 1 2 3\nPOINT_DATA 18\nSCALARS s float\n"
            b"LOOKUP_TABLE default\n")
    vals = b"1 1 1 1 1 1 1 1 1 \n1 1 1 1 1 1 1 1 1 \n"
    assert _check_bytes(tmp_path, head + vals) is True
    assert _check_bytes(tmp_path, head + vals[:20]) is False
    assert _check_bytes(tmp_path, head.replace(b"EXTENT 1 3 0 2 2 3\n", b"")) is False


def test_a_section_line_has_all_its_values(tmp_path):
    f = (b"# vtk DataFile Version 4.2\nx\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\n"
         b"ORIGIN 0 0 0\nSPACING 1 1\n")
    assert _check_bytes(tmp_path, f) is not True


def test_a_cut_string_array_is_incomplete(tmp_path):
    # counted: a line per string (ASCII)
    head = (b"# vtk DataFile Version 4.2\nx\nASCII\nDATASET POLYDATA\nFIELD FieldData 1\n"
            b"names 1 3 string\nn0\nn1\n")
    assert _check_bytes(tmp_path, head) is False
    assert _check_bytes(tmp_path, head + b"n2\nPOINTS 1 float\n0 0 0 \n") is True


def test_a_cut_binary_string_array_is_incomplete(tmp_path):
    def s(v):
        return bytes([0xC0 | len(v)]) + v
    head = (b"# vtk DataFile Version 4.2\nx\nBINARY\nDATASET POLYDATA\nFIELD FieldData 1\n"
            b"names 1 3 string\n")
    vals = s(b"n0") + s(b"") + s(b"n2") + b"\n"
    tail = b"POINTS 1 float\n" + struct.pack(">3f", 0, 0, 0) + b"\n"
    assert _check_bytes(tmp_path, head + vals + tail) is True
    for n in range(len(vals) - 1):
        assert _check_bytes(tmp_path, head + vals[:n]) is False, n
    long = b"x" * 100                       # a two-byte length
    assert _check_bytes(tmp_path, head.replace(b"1 3", b"1 1") + bytes([0x80, 100]) + long
                        + b"\n" + tail) is True


def test_a_field_only_file_is_complete_when_its_field_is(tmp_path):
    """vtkDataObjectWriter: no DATASET, a FIELD block only."""
    whole = (b"# vtk DataFile Version 5.1\nvtk output\nASCII\nFIELD FieldData 1\n"
             b"a 1 2 float\n1 2 \n")
    assert _check_bytes(tmp_path, whole) is True
    assert _check_bytes(tmp_path, whole[:whole.index(b"1 2 \n")]) is False


def test_a_long_array_whose_shorter_reading_is_cut_is_incomplete(tmp_path):
    """long is 4 or 8 bytes; the 4-byte reading followed by a cut line is a
    cut file, whatever the 8-byte one says."""
    head = (b"# vtk DataFile Version 4.2\nx\nBINARY\nDATASET POLYDATA\nPOINTS 1 float\n"
            + struct.pack(">3f", 0, 0, 0) + b"\nPOINT_DATA 2\nSCALARS l long\nLOOKUP_TABLE default\n")
    assert _check_bytes(tmp_path, head + struct.pack(">2i", 1, 2) + b"\nVECTORS v float\n"
                        + struct.pack(">6f", *range(6)) + b"\n") is True
    assert _check_bytes(tmp_path, head + struct.pack(">2i", 1, 2) + b"\nVECTO") is False
    assert _check_bytes(tmp_path, head + struct.pack(">2q", 1, 2)) is False


def test_a_read_error_part_way_is_not_complete(tmp_path, monkeypatch):
    """An I/O error while the file is checked tells nothing: not yet (None
    would let it be read as if finished)."""
    f = tmp_path / "f.vtk"
    f.write_bytes(HEAD)

    def failing(r):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(legacy, "_check", failing)
    assert legacy.complete(str(f)) is False
