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
    f.write_text("# vtk DataFile Version 3.0\nt\nASCII\nDATASET POLYDATA\nPOINTS 1 float\n0 0 0\n"
                 "POINT_DATA 1\nSCALARS names string\nLOOKUP_TABLE default\nabc\n")
    assert legacy.complete(str(f)) is None


def test_a_section_line_is_not_taken_for_ascii_values(tmp_path):
    """SCALARS u float 3 for one point, then (instead of its 3 values) the
    next section's line: its 3 words are not 3 floats."""
    from inshimtu2 import legacy
    head = ("# vtk DataFile Version 4.2\nt\nASCII\nDATASET POLYDATA\nPOINTS 1 float\n0 0 0\n"
            "POINT_DATA 1\nSCALARS u float 3\nLOOKUP_TABLE default\n")
    cut = tmp_path / "cut.vtk"
    cut.write_text(head + "FIELD FieldData 0\n")
    assert legacy.complete(str(cut)) is not True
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
                assert legacy.complete(str(cut)) is not True, (f.name, m.group(1))
    assert types == set(legacy.REQUIRED)
