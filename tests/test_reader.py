"""Reading one step's file, on one rank and split over several."""
import os

import pytest

from conftest import DATA, needs_vtk

pytestmark = needs_vtk
PVTI = os.path.join(DATA, "gray-scott", "pvti", "grayScott_step-000010.pvti")


def full():
    from inshimtu2.reader import read
    return read(PVTI)


def test_parallel_file_on_one_rank_is_whole():
    ds = full()
    assert ds.GetNumberOfPoints() > 0
    assert sorted(ds.GetPointData().GetArrayName(i) for i in range(ds.GetPointData().GetNumberOfArrays())) \
        == ["u", "v"]


@pytest.mark.parametrize("size", [2, 3, 4])
def test_parallel_file_is_split_over_ranks(size):
    from inshimtu2.reader import read
    whole = full()
    parts = [read(PVTI, rank=r, size=size) for r in range(size)]
    got = [p for p in parts if p is not None]
    assert got, "no rank got data"
    for p in got:
        assert p.GetNumberOfPoints() < whole.GetNumberOfPoints()
    # pieces share their boundary planes, so the sum is at least the whole
    assert sum(p.GetNumberOfPoints() for p in got) >= whole.GetNumberOfPoints()
    # and every cell is read exactly once
    assert sum(p.GetNumberOfCells() for p in got) == whole.GetNumberOfCells()


def write_vti(path):
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOXML import vtkXMLImageDataWriter
    s = vtkRTAnalyticSource()
    s.SetWholeExtent(0, 7, 0, 7, 0, 7)
    w = vtkXMLImageDataWriter()
    w.SetInputConnection(s.GetOutputPort())
    w.SetFileName(str(path))
    w.Write()


def test_serial_xml_file_split_over_ranks_reads_every_cell_once(tmp_path):
    from inshimtu2.reader import read
    write_vti(tmp_path / "w.vti")
    whole = read(str(tmp_path / "w.vti"))
    parts = [read(str(tmp_path / "w.vti"), rank=r, size=3) for r in range(3)]
    assert sum(p.GetNumberOfCells() for p in parts if p is not None) == whole.GetNumberOfCells()


def test_garbage_xml_is_an_error_or_nothing(tmp_path):
    from inshimtu2.reader import read
    bad = tmp_path / "bad.vti"
    bad.write_text("this is not VTK")
    try:
        assert read(str(bad)) is None
    except OSError:
        pass


def test_missing_file_is_an_error_or_nothing(tmp_path):
    from inshimtu2.reader import read
    try:
        assert read(str(tmp_path / "gone.vti")) is None
    except OSError:
        pass


def write_legacy(path):
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOLegacy import vtkDataSetWriter
    s = vtkRTAnalyticSource()
    s.SetWholeExtent(0, 5, 0, 5, 0, 5)
    w = vtkDataSetWriter()
    w.SetInputConnection(s.GetOutputPort())
    w.SetFileName(str(path))
    w.Write()


def test_other_formats_go_through_paraview(tmp_path):
    pytest.importorskip("paraview.simple")
    from inshimtu2.reader import read
    write_legacy(tmp_path / "w.vtk")
    ds = read(str(tmp_path / "w.vtk"))
    assert ds.GetNumberOfPoints() == 6 ** 3


def test_reader_that_cannot_split_is_read_by_rank_0_only(tmp_path):
    pytest.importorskip("paraview.simple")
    from inshimtu2.reader import read
    write_legacy(tmp_path / "w.vtk")
    parts = [read(str(tmp_path / "w.vtk"), rank=r, size=2) for r in range(2)]
    cells = [0 if p is None else p.GetNumberOfCells() for p in parts]
    assert sum(cells) == 5 ** 3                      # once, wherever it went


def test_unknown_format_is_an_error(tmp_path):
    pytest.importorskip("paraview.simple")
    from inshimtu2.reader import read
    f = tmp_path / "x.nosuchformat"
    f.write_text("?")
    with pytest.raises(OSError):
        read(str(f))


def test_empty_data_set_is_nothing(tmp_path):
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridWriter
    from inshimtu2.reader import read
    w = vtkXMLUnstructuredGridWriter()
    w.SetInputData(vtkUnstructuredGrid())
    w.SetFileName(str(tmp_path / "e.vtu"))
    w.Write()
    assert read(str(tmp_path / "e.vtu")) is None


def test_result_is_a_copy_not_the_readers_output():
    from inshimtu2.reader import read
    a, b = read(PVTI), read(PVTI)
    assert a is not b
    a.GetPointData().RemoveArray("u")
    assert b.GetPointData().GetArray("u") is not None


def test_missing_piece_is_an_error_on_the_rank_that_needs_it(tmp_path):
    """VTK only prints this error and returns less data: it must count as a failure."""
    import shutil
    from inshimtu2.reader import read
    src = os.path.join(DATA, "gray-scott", "pvti")
    shutil.copy(PVTI, tmp_path)
    shutil.copytree(os.path.join(src, "grayScott_step-000010"), tmp_path / "grayScott_step-000010")
    os.remove(tmp_path / "grayScott_step-000010" / "grayScott_step-000010_31.vti")
    path = str(tmp_path / "grayScott_step-000010.pvti")
    with pytest.raises(OSError):
        read(path)
    read(path, rank=0, size=2)                 # rank 0's half is all there
    with pytest.raises(OSError):
        read(path, rank=1, size=2)


@pytest.mark.parametrize("suffix", [".vti", ".vtr", ".vts", ".vtu", ".vtp", ".vtm",
                                    ".pvti", ".pvtr", ".pvts", ".pvtu", ".pvtp", ".vtpd", ".vtpc"])
def test_every_xml_suffix_has_a_reader(suffix):
    import vtkmodules.vtkIOXML as io
    from inshimtu2.reader import XML_READERS
    from inshimtu2.watch import XML_SUFFIXES
    assert suffix in XML_SUFFIXES
    assert getattr(io, XML_READERS[suffix])() is not None


def test_a_vtm_naming_a_pvti_block_is_a_read_error(tmp_path):
    """VTK (ParaView 6.2.1's) has no reader for a .pvti inside a .vtm: the
    step is a read error (it fails, and --delete keeps its files), not data
    with a block missing (README)."""
    import shutil
    from inshimtu2.reader import read
    shutil.copy(PVTI, tmp_path / "mesh.pvti")
    shutil.copytree(os.path.join(os.path.dirname(PVTI), "grayScott_step-000010"),
                    tmp_path / "grayScott_step-000010")
    (tmp_path / "s.vtm").write_text(
        '<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet" version="1.0">'
        '<vtkMultiBlockDataSet><DataSet index="0" file="mesh.pvti"/>'
        '</vtkMultiBlockDataSet></VTKFile>\n')
    with pytest.raises(OSError, match="mesh.pvti"):
        read(str(tmp_path / "s.vtm"))
