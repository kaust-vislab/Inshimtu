"""A script sees the data set that was sent: the same values, types, names,
active arrays, ghosts and field data. With a real Catalyst, in a child
process (Catalyst is initialized once per process)."""
import json
import os
import subprocess

import pytest

from conftest import ROOT, needs_catalyst, pvpython_or_skip
from seen import seen

pytestmark = needs_catalyst
HERE = os.path.dirname(os.path.abspath(__file__))

SCRIPT = f"""
import json, sys
sys.path.insert(0, {HERE!r})
from paraview.simple import *
from seen import seen
p = TrivialProducer(registrationName="mainGrid")
def catalyst_execute(info):
    p.UpdatePipeline()
    data = p.GetClientSideObject().GetOutputDataObject(0)
    with open("seen.json", "w") as f:
        json.dump(seen(data.GetPartition(0)), f)
"""


def _array(name, count, comps=1, kind="vtkFloatArray", at=0):
    import vtkmodules.vtkCommonCore as core
    a = getattr(core, kind)()
    a.SetName(name)
    a.SetNumberOfComponents(comps)
    a.SetNumberOfTuples(count)
    for i in range(count):
        for c in range(comps):
            a.SetComponent(i, c, (at + 3 * i + c) % 120)
    return a


def _fill(ds):
    """Every kind of thing a file can hold."""
    from vtkmodules.vtkCommonCore import vtkStringArray
    for at, (fd, count) in enumerate(((ds.GetPointData(), ds.GetNumberOfPoints()),
                                      (ds.GetCellData(), ds.GetNumberOfCells()))):
        for name in ("first", "T", "T_vertex", "T_element", "Température", "Temp_rature", "°C", "u/v", "u_v",
                     "..", "a.b", "two words", "\U0001F32A"):
            fd.AddArray(_array(name, count, at=at))
            at += 2
        fd.SetScalars(_array("rho", count, kind="vtkDoubleArray"))
        fd.SetVectors(_array("vel", count, 3))
        fd.SetTensors(_array("stress", count, 9))
        fd.SetGlobalIds(_array("ids", count, kind="vtkIdTypeArray"))
        fd.AddArray(_array("uv", count, 2))
        ghosts = _array("vtkGhostType", count, kind="vtkUnsignedCharArray")
        for i in range(count):
            ghosts.SetValue(i, int(i % 5 == 0))
        fd.AddArray(ghosts)
    fd = ds.GetFieldData()
    fd.AddArray(_array("TimeValue", 1, kind="vtkDoubleArray", at=3))
    fd.AddArray(_array("box", 2, 3))
    fd.AddArray(_array("°C", 2, at=50))
    fd.AddArray(_array("_C", 2))
    fd.AddArray(_array("städt", 3, 2))
    for name, text in (("code", "WRF"), ("place", "Thuwal, 22°N"), ("Daté", "Größe")):
        s = vtkStringArray()
        s.SetName(name)
        s.InsertNextValue(text)
        fd.AddArray(s)
    return ds


def image():
    from vtkmodules.vtkCommonDataModel import vtkImageData
    im = vtkImageData()
    im.SetExtent(2, 5, 0, 2, 1, 3)         # one piece of a larger grid
    im.SetOrigin(10, 20, 30)
    im.SetSpacing(0.5, 1, 2)
    return _fill(im)


def rectilinear():
    from vtkmodules.vtkCommonDataModel import vtkRectilinearGrid
    g = vtkRectilinearGrid()
    g.SetDimensions(4, 3, 3)
    for axis, n in zip("XYZ", (4, 3, 3)):
        getattr(g, f"Set{axis}Coordinates")(_array(axis, n))        # 32-bit, as WRF writes them
    return _fill(g)


def send(build):
    """In the child process: the data set, straight to Catalyst."""
    import catalyst
    import catalyst_conduit as conduit
    from inshimtu2 import blueprint
    n = conduit.Node()
    n["catalyst/scripts/s/filename"] = os.path.abspath("look.py")
    n["catalyst_load/implementation"] = "paraview"
    n["catalyst_load/search_paths/paraview"] = os.environ["INSHIMTU_CATALYST_LIB"]
    catalyst.initialize(n)
    n = conduit.Node()
    n["catalyst/state/timestep"] = 1
    n["catalyst/state/time"] = 1.0
    n["catalyst/channels/mainGrid/type"] = "mesh"
    _keep = blueprint.describe(build(), n["catalyst/channels/mainGrid/data"])
    catalyst.execute(n)
    catalyst.finalize(conduit.Node())


@pytest.mark.parametrize("build", [image, rectilinear])
def test_a_script_sees_what_was_sent(tmp_path, build):
    (tmp_path / "look.py").write_text(SCRIPT)
    code = (f"import sys; sys.path[:0] = [{ROOT!r}, {HERE!r}]\n"
            f"import test_as_a_script_sees_it as t; t.send(t.{build.__name__})")
    p = subprocess.run([pvpython_or_skip(), "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and (tmp_path / "seen.json").exists(), p.stdout + p.stderr
    got = json.loads((tmp_path / "seen.json").read_text())
    want = json.loads(json.dumps(seen(build())))
    assert set(got) == set(want)
    for part in want:
        assert got[part] == want[part], part
