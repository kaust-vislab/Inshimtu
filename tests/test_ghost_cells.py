"""Ghost cells stay ghost cells when the data also has point ghosts.

VTK marks ghosts with an array named vtkGhostType, in the point data and in
the cell data (vtkGhostCellsGenerator, ParaView's Ghost Cells filter and the
parallel unstructured ghost generators write both). The cell array must keep
that name (the point one is passed as vtkGhostType_point): renamed, ParaView
would take the ghost cells (copies of a neighbour piece's cells) for real
ones, counted twice.
"""
import json
import os
import subprocess
import textwrap

import pytest

from conftest import ROOT, needs_catalyst, needs_vtk, pvpython_or_skip


def _grid(point_ghosts):
    """Two hexahedra; the second is a ghost (a copy of another piece's cell)."""
    import numpy as np
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkFiltersCore import vtkAppendFilter
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    s = vtkRTAnalyticSource()
    s.SetWholeExtent(0, 2, 0, 1, 0, 1)
    af = vtkAppendFilter()
    af.SetInputConnection(s.GetOutputPort())
    af.Update()
    ug = af.GetOutput()
    g = numpy_to_vtk(np.array([0, 1], dtype=np.uint8), deep=1)
    g.SetName("vtkGhostType")
    ug.GetCellData().AddArray(g)
    if point_ghosts:
        x = np.array([ug.GetPoint(i)[0] for i in range(ug.GetNumberOfPoints())])
        pg = numpy_to_vtk((x > 1).astype(np.uint8), deep=1)
        pg.SetName("vtkGhostType")
        ug.GetPointData().AddArray(pg)
    return ug


@needs_vtk
def test_the_cell_ghost_array_keeps_its_name():
    import catalyst_conduit as conduit
    from inshimtu2 import blueprint
    n = conduit.Node()
    keep = blueprint.describe(_grid(point_ghosts=True), n)   # noqa: F841
    assert n["fields/vtkGhostType/association"] == "element", \
        "the cell ghost array went out as " + str([c for c in n["fields"].child_names()])


SCRIPT = textwrap.dedent('''
    import json, os
    from paraview import catalyst  # noqa
    from paraview.simple import TrivialProducer
    producer = TrivialProducer(registrationName="grid")
    def catalyst_execute(info):
        producer.UpdatePipeline(info.time)
        d = producer.GetClientSideObject().GetOutputDataObject(0)
        it = d.NewIterator(); it.InitTraversal(); ghosts = 0
        while not it.IsDoneWithTraversal():
            ds = it.GetCurrentDataObject()
            g = ds.GetCellGhostArray()
            ghosts += sum(1 for i in range(ds.GetNumberOfCells()) if g is not None and g.GetValue(i))
            it.GoToNextItem()
        with open(os.environ["GHOST_RECORD"], "w") as f:
            json.dump({"ghost_cells": ghosts}, f)
''')


@needs_catalyst
@pytest.mark.parametrize("point_ghosts", [False, True])
def test_catalyst_sees_the_ghost_cell(tmp_path, point_ghosts):
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridWriter
    w = tmp_path / "in"
    w.mkdir()
    wr = vtkXMLUnstructuredGridWriter()
    wr.SetInputData(_grid(point_ghosts))
    wr.SetFileName(str(w / "s_1.vtu"))
    wr.Write()
    script = tmp_path / "ghosts.py"
    script.write_text(SCRIPT)
    rec = tmp_path / "ghosts.json"
    p = subprocess.run([pvpython_or_skip(), os.path.join(ROOT, "run_inshimtu2.py"), "--watch", str(w),
                        "--pattern", r"s_(\d+)\.vtu", "--replay", "--script", str(script),
                        "--catalyst-lib", os.environ["INSHIMTU_CATALYST_LIB"]],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, GHOST_RECORD=str(rec)))
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(rec.read_text())["ghost_cells"] == 1     # with point ghosts: 0
