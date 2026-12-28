"""Files are read whole or refused, never in part."""
import os

import numpy as np
import pytest

from conftest import ROOT, needs_vtk

pytestmark = needs_vtk
SAMPLES = f"{ROOT}/testing/data"


def grid(kind="vtkImageData", **arrays):
    import vtkmodules.vtkCommonDataModel as dm
    from vtkmodules.util.numpy_support import numpy_to_vtk
    g = getattr(dm, kind)()
    g.SetExtent(0, 3, 0, 2, 0, 1)
    if kind == "vtkRectilinearGrid":
        for axis, n in zip("XYZ", (4, 3, 2)):
            getattr(g, f"Set{axis}Coordinates")(numpy_to_vtk(np.arange(float(n)) ** 2, deep=1))
    for name, values in (arrays or {"u": np.arange(24.0)}).items():
        a = numpy_to_vtk(values, deep=1)
        a.SetName(name)
        g.GetPointData().AddArray(a)
    return g


def write(g, path):
    import vtkmodules.vtkIOParallelXML as pio
    import vtkmodules.vtkIOXML as io
    w = {".vti": io.vtkXMLImageDataWriter, ".vtr": io.vtkXMLRectilinearGridWriter,
         ".pvti": pio.vtkXMLPImageDataWriter, ".pvtr": pio.vtkXMLPRectilinearGridWriter}[path.suffix]()
    w.SetInputData(g)
    w.SetFileName(str(path))
    if path.suffix.startswith(".p"):
        w.SetNumberOfPieces(2)
        w.SetStartPiece(0)
        w.SetEndPiece(1)
    assert w.Write()
    return str(path)


def halves(tmp_path):
    """s.pvti with two pieces, both needed (VTK's parallel writer, on one
    rank, gives every piece the whole grid)."""
    import vtkmodules.vtkIOXML as io
    header = []
    for i, extent in enumerate(((0, 2, 0, 2, 0, 1), (2, 3, 0, 2, 0, 1))):
        w = io.vtkXMLImageDataWriter()
        w.SetInputData(grid())
        w.SetFileName(str(tmp_path / f"s_{i}.vti"))
        w.SetWriteExtent(extent)
        assert w.Write()
        header.append(f'<Piece Extent="{" ".join(map(str, extent))}" Source="s_{i}.vti"/>')
    (tmp_path / "s.pvti").write_text(
        '<VTKFile type="PImageData" version="0.1"><PImageData WholeExtent="0 3 0 2 0 1" GhostLevel="0" '
        'Origin="0 0 0" Spacing="1 1 1"><PPointData><PDataArray type="Float64" Name="u"/></PPointData>'
        + "".join(header) + "</PImageData></VTKFile>")
    return str(tmp_path / "s.pvti")


def values(ds, name="u"):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    return vtk_to_numpy(ds.GetPointData().GetArray(name))


@pytest.mark.parametrize("kind, suffix", [("vtkImageData", "vti"), ("vtkImageData", "pvti"),
                                          ("vtkRectilinearGrid", "vtr"), ("vtkRectilinearGrid", "pvtr")])
def test_every_format_is_read(tmp_path, kind, suffix):
    from inshimtu2.reader import read
    ds = read(write(grid(kind), tmp_path / f"s.{suffix}"))
    assert ds.GetClassName() == kind and list(values(ds)) == list(range(24))


def test_the_samples_are_read():
    from inshimtu2.reader import read
    ds = read(f"{SAMPLES}/gray-scott/pvti/grayScott_step-000010.pvti")
    assert ds.GetDimensions() == (65, 65, 65)
    assert {ds.GetPointData().GetArrayName(i) for i in range(2)} == {"u", "v"}


@pytest.mark.parametrize("damage", ["cut", "empty", "missing", "not XML"])
@pytest.mark.parametrize("which", ["s.vti", "s.pvti", "piece"])
def test_a_damaged_file_or_piece_is_refused(tmp_path, damage, which):
    """VTK itself returns the rest of the data, with a message only."""
    from inshimtu2.reader import read
    path = halves(tmp_path) if which != "s.vti" else write(grid(), tmp_path / which)
    assert list(values(read(path))) == list(range(24))
    victim = tmp_path / ("s_1.vti" if which == "piece" else which)
    if damage == "missing":
        victim.unlink()
    else:
        whole = victim.read_bytes()
        victim.write_bytes({"cut": whole[:len(whole) // 2], "empty": b"", "not XML": b"\x00\x01 nothing"}[damage])
    known = damage == "cut" or which == "piece"               # by its first lines, still
    with pytest.raises(OSError, match="VTK could not read .*: .*" if known else "No such file" if damage == "missing"
                       else "no reader for .*, or not a whole one"):
        read(path)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_vector_that_is_not_finite_anywhere_is_read(tmp_path, bad):
    """The data of a run that diverged: VTK cannot read back the range it stored."""
    from inshimtu2.reader import read
    g = grid(vec=np.full((24, 3), bad), u=np.arange(24.0))
    g.GetPointData().GetArray("vec").GetRange(-1)            # known, so it is stored
    ds = read(write(g, tmp_path / "s.vti"))
    assert np.array_equal(values(ds, "vec"), np.full((24, 3), bad), equal_nan=True)
    assert list(values(ds)) == list(range(24))


@pytest.mark.parametrize("name", ["s", "s.xml", "s.vti.0001", "s.vtr", b"s_\xe9.vti"])
def test_a_file_is_known_by_its_content(tmp_path, name):
    """As in the C++ version, whatever its name (even one that is not UTF-8)."""
    from inshimtu2.reader import read
    path = os.path.join(tmp_path, os.fsdecode(name))
    os.rename(write(grid(), tmp_path / "s.vti"), path)
    assert list(values(read(path))) == list(range(24))


def test_a_file_that_may_not_be_read_says_so(tmp_path):
    from inshimtu2.reader import read
    path = write(grid(), tmp_path / "s.vti")
    os.chmod(path, 0)
    if os.access(path, os.R_OK):
        pytest.skip("root may read anything")
    with pytest.raises(PermissionError):
        read(path)


def test_a_file_with_several_time_steps_is_refused(tmp_path):
    """VTK gives the first one, with a warning only."""
    import vtkmodules.vtkIOXML as io
    from inshimtu2.reader import read
    w = io.vtkXMLImageDataWriter()
    w.SetInputData(grid())
    w.SetFileName(str(tmp_path / "s.vti"))
    w.SetNumberOfTimeSteps(3)
    w.Start()
    for t in range(3):
        w.WriteNextTime(t)
    w.Stop()
    with pytest.raises(OSError, match="holds 3 time steps"):
        read(str(tmp_path / "s.vti"))


def test_another_format_is_refused(tmp_path):
    from inshimtu2.reader import read
    (tmp_path / "s.vti").write_text("# vtk DataFile Version 3.0\n")
    with pytest.raises(OSError, match="no reader for"):
        read(str(tmp_path / "s.vti"))
