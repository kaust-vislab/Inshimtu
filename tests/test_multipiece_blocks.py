"""A .vtm block that is a multi-piece data set (what VTK's and ParaView's
multiblock writers make of one block held by several ranks: a <Piece
name="fluid"> element with one DataSet per rank).

README (Reading formats): "Multiblock and partitioned data are passed as one
mesh per block ... the partitions of one block that a rank holds are merged
into one"; block names come from the file. Its pieces are one mesh named
"fluid", not a mesh each named block_<flat index>, so a script that picks the
block by name (ExtractBlock '/Root/fluid') finds it.
"""
import json
import os
import subprocess

from conftest import ROOT, PIPELINES, needs_catalyst, needs_vtk, pvpython_or_skip


def _write(path):
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkMultiPieceDataSet
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOXML import vtkXMLMultiBlockDataWriter

    def img(ext):
        s = vtkRTAnalyticSource()
        s.SetWholeExtent(*ext)
        s.Update()
        return s.GetOutput()
    mp = vtkMultiPieceDataSet()
    for k in range(3):
        mp.SetPiece(k, img((3 * k, 3 * k + 3, 0, 3, 0, 3)))
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, mp)
    mb.GetMetaData(0).Set(mb.NAME(), "fluid")
    mb.SetBlock(1, img((0, 2, 0, 2, 10, 12)))
    mb.GetMetaData(1).Set(mb.NAME(), "solid")
    w = vtkXMLMultiBlockDataWriter()
    w.SetInputData(mb)
    w.SetFileName(path)
    w.Write()


@needs_vtk
def test_a_multipiece_block_is_one_mesh_with_its_name(tmp_path):
    from inshimtu2 import blueprint
    from inshimtu2.reader import read
    f = str(tmp_path / "m.vtm")
    _write(f)
    blocks = blueprint.blocks(read(f))
    names = [n for _k, n in blueprint.layout([[(k, n) for k, n, _ in blocks]])]
    assert names == ["fluid", "solid"], names
    cells = {n: ds.GetNumberOfCells() for (_k, n, ds) in blocks}
    assert cells["fluid"] == 81


@needs_catalyst
def test_catalyst_sees_the_block_name(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    _write(str(w / "s_1.vtm"))
    rec = tmp_path / "rec.jsonl"
    p = subprocess.run([pvpython_or_skip(), os.path.join(ROOT, "run_inshimtu2.py"), "--watch", str(w),
                        "--pattern", r"s_(\d+)\.vtm", "--replay",
                        "--script", os.path.join(PIPELINES, "record.py"),
                        "--catalyst-lib", os.environ["INSHIMTU_CATALYST_LIB"]],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, INSHIMTU_TEST_RECORD=str(rec)))
    assert p.returncode == 0, p.stdout + p.stderr
    got = json.loads(rec.read_text().splitlines()[0])
    assert "fluid" in [n for n, _pts in got["blocks"]], got["blocks"]
