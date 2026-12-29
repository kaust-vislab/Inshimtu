"""Files are read whole or refused, never in part."""
import io
import os
import re
import struct
import time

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


# -- a file that is still being written ---------------------------------------
@pytest.mark.parametrize("kind, suffix", [("vtkImageData", "vti"), ("vtkRectilinearGrid", "vtr")])
def test_a_file_is_whole_at_its_last_tag_only(tmp_path, kind, suffix):
    """Cut anywhere, it lacks something; what follows the tag may be white space."""
    from inshimtu2.reader import lacks
    path = tmp_path / f"s.{suffix}"
    data = open(write(grid(kind), path), "rb").read().rstrip()
    for n in range(len(data)):
        path.write_bytes(data[:n])
        assert lacks(str(path)) in ("it has no content yet", "it does not end with </VTKFile>"), n
    for after in (b"", b"\n", b" \r\n" * 5000, b"\0" * 5000, b"\n<!-- by a > b -->\n", b"<!---->", b"<!-->-->",
                  *(b"<!--" + b"x" * n + b"-->" for n in (5000, *range(65520, 65540), 10**6)),
                  b"<!-- a > b --> \n" * 20000, b"<!-- </VTKFile -->\0\0", b"<!-- a -- b -->", b"<?a b?>\n<!-- c -->"):
        path.write_bytes(data + after)
        assert lacks(str(path)) is None, (after[:20], len(after))
    for after in (b"<", b"<!--", b"<!-- a --", b"<!-- a -->" * 30 + b"<!--", b"-->", b"a -->", b"<!-- a --> b -->",
                  b"<!-->", b"<a/>", b"\0<!-- a -->", b"a ?>", b"<?a?> b ?>", b"<?>"):
        path.write_bytes(data + after)
        assert lacks(str(path)) == "it does not end with </VTKFile>", after[:20]
    path.write_bytes(data[:-1] + b" \n>")
    assert lacks(str(path)) is None
    path.write_bytes(data[:-10] + b" " * 9000)
    assert lacks(str(path)) == "it does not end with </VTKFile>"


def test_the_end_of_a_large_file_is_told_from_a_few_reads():
    """Raw data that is cut may end with a ">": each float from 0.125 to 0.5 does."""
    from inshimtu2.reader import _ends

    class File(io.BytesIO):
        taken = 0

        def read(self, n):
            self.taken += n
            return super().read(n)
    f = File(struct.pack("<f", 0.3) * 10**6)
    assert not _ends(f) and f.taken <= 4096
    f = File(b"</VTKFile><!--" + b"x" * 10**7 + b"-->")
    reads = []
    f.seek, seek = lambda *a: reads.append(a) or seek(*a), f.seek
    assert _ends(f) and f.taken == len(f.getvalue()) and len(reads) < 16
    # (each short one copied what is before it. Not another n: the long one has to be a little longer
    # than a block that is read, or few short ones are in the one that holds its beginning)
    n = 2**19
    f = File(b"</VTKFile>" + b"<!--x-->" * n + b"<!--" + b"x" * 8 * n + b"-->")
    start = time.process_time()
    assert _ends(f) and f.taken < 3 * len(f.getvalue()) and time.process_time() - start < 4


@pytest.mark.parametrize("before", [
    b"\xef\xbb\xbf", b"<!-- made by <mycode v2> -->", b"<!--" + b"-+" * 5000 + b"-->", b" " * 5000,
    b"<?xml version='1.0'?>\n<?mycode <a > ?>", b"<!-- </VTKFile> -->"])
def test_what_stands_before_the_first_tag_does_not_matter(tmp_path, before):
    from inshimtu2.reader import lacks
    path = tmp_path / "s.vti"
    data = before + open(write(grid(), path), "rb").read().replace(b'<?xml version="1.0"?>\n', b"")
    path.write_bytes(data)
    assert lacks(str(path)) is None
    for n in (len(before), len(before) + 5, len(before) + 500, len(data) - 5):
        path.write_bytes(data[:n])
        assert lacks(str(path)), n


def test_space_reserved_for_a_file_is_not_its_content(tmp_path):
    """Written by several processes, say, the first of them last."""
    from inshimtu2.reader import lacks
    path = tmp_path / "s.vti"
    data = open(write(grid(), path), "rb").read()
    for start in (0, 10, len(data)):
        path.write_bytes(b"\0" * 5000 + data[start:])
        assert lacks(str(path)) == "it has no content yet"
    for start in (1, 100, 300):                              # (its first part is short)
        path.write_bytes(b"\0" * start + data[start:])
        assert lacks(str(path)) == "it starts with a zero byte: its beginning may not be written yet"


@pytest.mark.parametrize("damage, why", [
    ("missing", "No such file or directory"), ("empty", "it has no content yet"),
    ("cut", "it does not end with </VTKFile>"), ("a pipe", "it is not a regular file")])
@pytest.mark.parametrize("which", ["s.pvti", "s_0.vti", "s_1.vti"])
def test_a_parallel_file_is_whole_with_its_last_piece(tmp_path, which, damage, why):
    from inshimtu2.reader import lacks
    path, victim = halves(tmp_path), tmp_path / which
    assert lacks(path) is None
    data = victim.read_bytes()
    victim.unlink()
    if damage == "a pipe":
        os.mkfifo(victim)
    elif damage != "missing":
        victim.write_bytes(data[:len(data) // 2] if damage == "cut" else b"")
    assert lacks(path) == (why if which == "s.pvti" else f"its piece {victim}: {why}")


@pytest.mark.parametrize("old, new, name", [
    ('Source="s_0.vti"', "Source = 's_0.vti'", "s_0.vti"),
    ("s_0.vti", "a&amp;b.vti", "a&b.vti"),
    ("s_0.vti", "donn\u00e9es/s_0.vti", "donn\u00e9es/s_0.vti"),
    ("s_0.vti", "/other/s_0.vti", "/other/s_0.vti"),
    ("<Piece", '<!-- <Piece Source="no.vti"/> --><Piece', "s_0.vti"),
    ("<VTKFile", "<?xml version='1.0'?>\n<!--" + 5000 * "-+" + "-->\n<VTKFile", "s_0.vti")])
def test_the_pieces_are_the_ones_vtk_will_read(tmp_path, old, new, name):
    """Found by VTK's own XML parser, not by a pattern."""
    from inshimtu2.reader import pieces
    path = halves(tmp_path)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(old, new, 1))
    assert pieces(path) == [os.path.join(tmp_path, name), str(tmp_path / "s_1.vti")]
    assert pieces(str(tmp_path / "s_1.vti")) == []


@pytest.mark.parametrize("old, new", [
    ('Extent="0 2 0 2 0 1"', 'Extent="0 -1 0 -1 0 -1"'), ('Extent="0 2 0 2 0 1"', 'Extent="3 2 0 2 0 1"'),
    ("<PImageData", '<Extra><Piece Source="s_0.vti"/></Extra><PImageData'),
    ("</PImageData>", '</PImageData><PImageData><Piece Source="s_0.vti"/></PImageData>')])
def test_a_piece_that_vtk_does_not_read_is_not_waited_for(tmp_path, old, new):
    from inshimtu2.reader import lacks, pieces, read
    path = halves(tmp_path)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    # the second piece is the whole grid; the first is not needed
    text = text.replace("2 3 0 2 0 1", "0 3 0 2 0 1")
    write(grid(), tmp_path / "s_1.vti")
    if "Extent" not in old:
        text = text.replace('<Piece Extent="0 2 0 2 0 1" Source="s_0.vti"/>', "")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace(old, new, 1))
    (tmp_path / "s_0.vti").unlink()
    assert pieces(path) == [str(tmp_path / "s_1.vti")] and lacks(path) is None
    assert list(values(read(path))) == list(range(24))


@pytest.mark.parametrize("extent", ["a b c d e f", "0 2 0", ""])
def test_a_piece_with_a_broken_extent_is_left_to_the_reader(tmp_path, extent):
    from inshimtu2.reader import lacks, pieces
    path = halves(tmp_path)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace("0 2 0 2 0 1", extent, 1))
    assert len(pieces(path)) == 2 and lacks(path) is None


def test_the_pieces_of_a_file_that_is_not_there_are_an_error(tmp_path):
    from inshimtu2.reader import pieces
    with pytest.raises(FileNotFoundError):
        pieces(str(tmp_path / "s.pvti"))


@pytest.mark.parametrize("text, why", [
    ('<VTKFile type="PImageData"><PImageData></VTKFile>', "its XML cannot be read: .*mismatched tag"),
    ('<VTKFile type="PImageData"></VTKFile>', None),
    ("CDF\x01", None), ("# vtk DataFile Version 3.0\n", None), ('<Xdmf Version="3.0">', None),
    ('<?xml version="1.0" encoding="none such"?><VTKFile type="PImageData"></VTKFile>', None)])
def test_what_the_content_does_not_tell_is_not_said_to_lack(tmp_path, text, why):
    """Such a file goes to a reader, which says what is wrong with it."""
    from inshimtu2.reader import lacks
    (tmp_path / "s").write_text(text)
    said = lacks(str(tmp_path / "s"))
    assert said is None if why is None else re.match(why, said)
