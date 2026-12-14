"""The Ascent backend. The driver logic runs against a stand-in Ascent module
(Catalyst's Conduit serves as Conduit); the real renders need Ascent."""
import os

import numpy as np
import pytest

from conftest import needs_ascent, needs_vtk


class FakeAscent:
    instances = []

    def __init__(self):
        self.calls = []
        FakeAscent.instances.append(self)

    def open(self, opts):
        self.calls.append(("open", opts.to_yaml()))

    def publish(self, mesh):
        self.calls.append(("publish", mesh))

    def execute(self, actions):
        if getattr(self, "fail", False):
            raise RuntimeError("ascent says no")
        self.calls.append(("execute", actions.to_yaml()))

    def close(self):
        self.calls.append(("close", None))


class FakeModule:
    Ascent = FakeAscent
    __file__ = "/fake/ascent/__init__.py"


class FakeComm:
    def __init__(self, rank, size):
        self.rank, self.size = rank, size

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def py2f(self):
        return 7


def wavelet(extent=(0, 3, 0, 3, 0, 3)):
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    s = vtkRTAnalyticSource()
    s.SetWholeExtent(*extent)
    s.Update()
    return s.GetOutput()


@pytest.fixture
def actions(tmp_path):
    p = tmp_path / "actions.yaml"
    p.write_text('-\n  action: "add_scenes"\n  scenes:\n    s1:\n      plots:\n        p1:\n'
                 '          type: "pseudocolor"\n          field: "RTData"\n')
    return str(p)


def make(actions, comm=None):
    import catalyst_conduit
    from inshimtu2.ascent_driver import AscentDriver
    FakeAscent.instances.clear()
    d = AscentDriver(actions, comm=comm, modules=(FakeModule, catalyst_conduit))
    return d, FakeAscent.instances[-1]


pytestmark = needs_vtk


def test_open_options(actions):
    _, fake = make(actions, comm=FakeComm(0, 2))
    opts = fake.calls[0][1]
    assert 'exceptions: "forward"' in opts and "mpi_comm: 7" in opts
    assert 'actions_file: ""' in opts            # no stray ascent_actions.yaml takes over


def test_actions_from_yaml_and_json(actions, tmp_path):
    import catalyst_conduit
    from inshimtu2.ascent_driver import load_actions
    n = load_actions(catalyst_conduit, actions)
    assert n.child(0)["action"] == "add_scenes"
    j = tmp_path / "a.json"
    j.write_text('[{"action": "save_info"}]')
    n = load_actions(catalyst_conduit, str(j))         # keep the parent: a child is a view into it
    assert n.child(0)["action"] == "save_info"


def test_one_domain_per_rank_with_state(actions):
    d, fake = make(actions, comm=FakeComm(1, 3))
    d.execute(40, 2.5, wavelet())
    mesh = fake.calls[1][1]
    assert mesh.child_names() == ["domain_000001"]
    dom = mesh["domain_000001"]
    assert (dom["state/domain_id"], dom["state/cycle"], dom["state/time"]) == (1, 40, 2.5)
    assert dom["coordsets/coords/type"] == "uniform"
    assert fake.calls[2][0] == "execute"


def test_rank_without_data_publishes_no_domain(actions):
    d, fake = make(actions, comm=FakeComm(2, 3))
    d.execute(1, 1.0, None)
    assert fake.calls[1][1].number_of_children() == 0


def test_composite_domains_are_unique_across_ranks(actions):
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet
    from inshimtu2 import blueprint
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, wavelet())
    mb.SetBlock(1, None)
    mb.SetBlock(2, wavelet())
    blocks = blueprint.blocks(mb)
    layout = blueprint.layout([[(k, n) for k, n, _ in blocks]])
    ids = set()
    for rank in range(2):
        d, fake = make(actions, comm=FakeComm(rank, 2))
        d.execute(1, 1.0, blocks, composite=True, layout=layout)
        mesh = fake.calls[1][1]
        got = [mesh[c]["state/domain_id"] for c in mesh.child_names()]
        assert len(got) == 2                         # the empty block publishes nothing
        ids.update(got)
    assert len(ids) == 4


def test_errors_vote_no_and_raise(actions, monkeypatch):
    from inshimtu2 import blueprint
    from inshimtu2.catalyst_driver import ExecuteError
    d, fake = make(actions)

    def broken(*a):
        raise ValueError("bad data")
    monkeypatch.setattr(blueprint, "describe", broken)
    votes = []
    with pytest.raises(ExecuteError, match="bad data"):
        d.execute(1, 1.0, wavelet(), agree=lambda ok: votes.append(ok) or ok)
    assert votes == [False] and [c[0] for c in fake.calls] == ["open"]


def test_ascent_failure_with_several_ranks_ends_the_run(actions):
    """Past the vote, other ranks may wait for this one inside Ascent: not a
    step error (which would carry on), but one that makes main() abort."""
    from inshimtu2.catalyst_driver import ExecuteError
    d, fake = make(actions, comm=FakeComm(0, 2))
    fake.fail = True
    with pytest.raises(RuntimeError, match="rank 0") as e:
        d.execute(1, 1.0, wavelet(), agree=lambda ok: ok)
    assert not isinstance(e.value, ExecuteError)


def test_ascent_failure_is_an_execute_error(actions):
    from inshimtu2.catalyst_driver import ExecuteError
    d, fake = make(actions)
    fake.fail = True
    with pytest.raises(ExecuteError, match="ascent says no"):
        d.execute(1, 1.0, wavelet())


def test_finalize_closes(actions):
    d, fake = make(actions)
    d.finalize()
    assert fake.calls[-1][0] == "close"


def test_missing_modules_say_what_is_needed(monkeypatch):
    import builtins
    from inshimtu2 import ascent_driver
    real = builtins.__import__

    def no_ascent(name, *a, **kw):
        if name.startswith("ascent"):
            raise ImportError("No module named 'ascent'")
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_ascent)
    with pytest.raises(SystemExit, match="ENABLE_PYTHON"):
        ascent_driver._import_ascent(False)


# -- with the real Ascent ---------------------------------------------------
@needs_ascent
def test_real_ascent_renders_one_step(tmp_path, monkeypatch):
    from inshimtu2.ascent_driver import AscentDriver
    monkeypatch.chdir(tmp_path)
    actions = tmp_path / "a.yaml"
    actions.write_text('-\n  action: "add_scenes"\n  scenes:\n    s1:\n      plots:\n        p1:\n'
                       '          type: "pseudocolor"\n          field: "RTData"\n'
                       '      image_prefix: "img_%04d"\n')
    d = AscentDriver(str(actions))
    d.execute(3, 3.0, wavelet((0, 20, 0, 20, 0, 20)))
    d.finalize()
    from PIL import Image
    img = np.asarray(Image.open(tmp_path / "img_0003.png"))
    assert img.shape[0] > 100 and img.std() > 5         # a picture, not a blank


SLICE = """-
  action: "add_pipelines"
  pipelines:
    pl1:
      f1:
        type: "slice"
        params:
          point: {x: 0.5, y: 0.5, z: 0.5}
          normal: {x: 0.0, y: 0.0, z: 1.0}
-
  action: "add_scenes"
  scenes:
    s1:
      plots:
        p1:
          type: "pseudocolor"
          field: "RTData"
          pipeline: "pl1"
      image_prefix: "slice_%06d"
"""


def write_wavelet_pvti(path, step, pieces=4):
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOParallelXML import vtkXMLPImageDataWriter
    s = vtkRTAnalyticSource()
    s.SetWholeExtent(-20, 20, -20, 20, -20, 20)
    s.SetMaximum(200 + 10 * step)                     # a different picture per step
    w = vtkXMLPImageDataWriter()
    w.SetInputConnection(s.GetOutputPort())
    w.SetFileName(str(path / f"wave_{step}.pvti"))
    w.SetNumberOfPieces(pieces)
    w.SetStartPiece(0)
    w.SetEndPiece(pieces - 1)
    w.Write()


def _mpi_tools():
    import shlex
    import shutil

    from conftest import pvbin
    mpiexec = shlex.split(os.environ.get("INSHIMTU_MPIEXEC", "mpirun --oversubscribe"))
    return shutil.which(mpiexec[0]) is not None and pvbin("pvbatch") is not None


@needs_ascent
@pytest.mark.skipif(not _mpi_tools(), reason="needs pvbatch and the MPI launcher")
@pytest.mark.parametrize("ranks", [2, 4])
def test_ascent_images_do_not_depend_on_rank_count(tmp_path, ranks):
    """Renders are the acceptance test: the same pvti on 1 and N ranks (one
    domain per rank, a slice across the domain borders) gives the same image."""
    import shlex
    import subprocess
    from PIL import Image
    from conftest import ROOT, pvbin
    data = tmp_path / "data"
    data.mkdir()
    for step in (1, 2):
        write_wavelet_pvti(data, step)
    (tmp_path / "slice.yaml").write_text(SLICE)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_"))}
    env["OMP_NUM_THREADS"] = "2"
    runner = os.path.join(ROOT, "run_inshimtu2.py")
    opts = ["--watch", str(data), "--pattern", r"wave_(\d+)\.pvti", "--replay",
            "--backend", "ascent", "--actions", str(tmp_path / "slice.yaml")]
    mpiexec = shlex.split(os.environ.get("INSHIMTU_MPIEXEC", "mpirun --oversubscribe"))
    images = {}
    for n in (1, ranks):
        d = tmp_path / f"r{n}"
        d.mkdir()
        cmd = ([pvbin("pvpython"), runner] if n == 1
               else mpiexec + ["-np", str(n), pvbin("pvbatch"), "--sym", runner])
        p = subprocess.run(cmd + opts, cwd=d, env=env, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stdout + p.stderr
        images[n] = [np.asarray(Image.open(d / f"slice_{s:06d}.png").convert("RGB")).astype(int)
                     for s in (1, 2)]
    assert images[1][0].std() > 5 and np.abs(images[1][0] - images[1][1]).max() > 0
    for a, b in zip(images[1], images[ranks]):
        assert np.abs(a - b).max() <= 2


@needs_ascent
def test_an_ascent_actions_file_in_the_directory_is_not_used(tmp_path, monkeypatch):
    """Ascent 0.9.6 would replace --actions with ./ascent_actions.yaml."""
    from inshimtu2.ascent_driver import AscentDriver
    monkeypatch.chdir(tmp_path)
    scene = ('-\n  action: "add_scenes"\n  scenes:\n    s1:\n      plots:\n        p1:\n'
             '          type: "pseudocolor"\n          field: "RTData"\n      image_prefix: "{}_%04d"\n')
    (tmp_path / "mine.yaml").write_text(scene.format("mine"))
    (tmp_path / "ascent_actions.yaml").write_text(scene.format("stray"))
    d = AscentDriver(str(tmp_path / "mine.yaml"))
    d.execute(3, 3.0, wavelet((0, 8, 0, 8, 0, 8)))
    d.finalize()
    assert (tmp_path / "mine_0003.png").exists() and not (tmp_path / "stray_0003.png").exists()


def test_a_failed_step_keeps_what_ascent_was_given(actions):
    from inshimtu2.catalyst_driver import ExecuteError
    d, fake = make(actions)
    fake.fail = True
    data = wavelet()
    with pytest.raises(ExecuteError):
        d.execute(1, 1.0, data)
    assert d._held is not None and d._held[2] is data


def ghosted_wavelet(hidden=32, with_point_ghosts=False):
    """A wavelet whose first half of cells carries VTK ghost flags."""
    import numpy as np
    from vtkmodules.util.numpy_support import numpy_to_vtk
    ds = wavelet((0, 8, 0, 8, 0, 8))
    n = ds.GetNumberOfCells()
    flags = np.zeros(n, dtype=np.uint8)
    flags[: n // 2] = hidden
    arr = numpy_to_vtk(flags, deep=True)
    arr.SetName("vtkGhostType")
    ds.GetCellData().AddArray(arr)
    if with_point_ghosts:
        parr = numpy_to_vtk(np.zeros(ds.GetNumberOfPoints(), dtype=np.uint8), deep=True)
        parr.SetName("vtkGhostType")
        ds.GetPointData().AddArray(parr)
    return ds, flags


@pytest.mark.parametrize("with_point_ghosts", [False, True])
def test_vtk_ghost_cells_become_ascent_ghosts(actions, with_point_ghosts):
    import numpy as np
    d, fake = make(actions)
    ds, flags = ghosted_wavelet(with_point_ghosts=with_point_ghosts)
    d.execute(1, 1.0, ds)
    mesh = next(m for c, m in fake.calls if c == "publish")
    g = mesh["domain_000000/fields/ascent_ghosts"]
    assert g["association"] == "element"
    assert list(np.asarray(g["values"])) == [int(x != 0) for x in flags]


def test_a_failed_step_starts_a_fresh_ascent(actions):
    from inshimtu2.catalyst_driver import ExecuteError
    d, fake = make(actions)
    fake.fail = True
    with pytest.raises(ExecuteError):
        d.execute(1, 1.0, wavelet())
    assert d.ascent is not fake and ("close", None) in fake.calls
    assert d.ascent.calls[0][0] == "open"
    d.execute(2, 2.0, wavelet())                       # the new one runs the next step
    assert d.ascent.calls[-1][0] == "execute"


CONTOUR = ('-\n  action: "add_pipelines"\n  pipelines:\n    p:\n      f1:\n        type: "contour"\n'
           '        params:\n          field: "RTData"\n          levels: 3\n'
           '-\n  action: "add_scenes"\n  scenes:\n    s1:\n      plots:\n        p1:\n'
           '          type: "pseudocolor"\n          pipeline: "p"\n          field: "RTData"\n'
           '      image_prefix: "img_%04d"\n')


@needs_ascent
def test_after_a_bad_step_later_steps_render_as_on_a_fresh_ascent(tmp_path, monkeypatch):
    """A step whose data lacks the field the actions use (Ascent reports it, and
    may or may not raise): the next step renders exactly as a fresh Ascent would."""
    import numpy as np
    from PIL import Image
    from inshimtu2.ascent_driver import AscentDriver
    from inshimtu2.catalyst_driver import ExecuteError
    (tmp_path / "a.yaml").write_text(CONTOUR)
    for run in ("after", "fresh"):
        (tmp_path / run).mkdir()
        monkeypatch.chdir(tmp_path / run)
        d = AscentDriver(str(tmp_path / "a.yaml"))
        if run == "after":
            bad = wavelet((0, 8, 0, 8, 0, 8))
            bad.GetPointData().GetArray("RTData").SetName("Other")
            try:
                d.execute(1, 1.0, bad)
            except ExecuteError:
                pass
        d.execute(2, 2.0, wavelet((0, 8, 0, 8, 0, 8)))
        d.finalize()
    a, b = (np.asarray(Image.open(tmp_path / r / "img_0002.png").convert("RGB"), dtype=int)
            for r in ("after", "fresh"))
    assert np.abs(a - b).max() == 0
    assert (np.abs(b - b[0, 0]).max(axis=2) > 0).mean() > 0.05    # not an empty image


@needs_ascent
def test_hidden_cells_are_not_rendered(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    from inshimtu2.ascent_driver import AscentDriver
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.yaml").write_text(
        '-\n  action: "add_scenes"\n  scenes:\n    s1:\n      plots:\n        p1:\n'
        '          type: "pseudocolor"\n          field: "RTData"\n      image_prefix: "img_%04d"\n')
    d = AscentDriver(str(tmp_path / "a.yaml"))
    d.execute(1, 1.0, ghosted_wavelet(hidden=0)[0])
    d.execute(2, 2.0, ghosted_wavelet(hidden=32)[0])
    d.finalize()
    a = np.asarray(Image.open(tmp_path / "img_0001.png").convert("RGB"), dtype=int)
    b = np.asarray(Image.open(tmp_path / "img_0002.png").convert("RGB"), dtype=int)
    assert (np.abs(a - b).max(axis=2) > 16).mean() > 0.05   # half the volume is gone
