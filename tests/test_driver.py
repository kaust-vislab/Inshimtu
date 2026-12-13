"""The Catalyst driver, with a stand-in for the catalyst module: what it puts
in the nodes it passes, and how it reports a step that cannot run."""
import pytest

from conftest import needs_vtk
from inshimtu2.catalyst_driver import ExecuteError

pytestmark = needs_vtk


class FakeCatalyst:
    def __init__(self, fail_execute=False, about=None):
        self.calls = []
        self.fail_execute = fail_execute
        self.about_value = about

    def initialize(self, node):
        self.calls.append(("initialize", node.to_yaml()))

    def execute(self, node):
        self.calls.append(("execute", node))
        if self.fail_execute:
            raise ValueError("catalyst_execute returned 3")

    def finalize(self, node):
        self.calls.append(("finalize", None))

    def about(self, node):
        if self.about_value is None:
            raise RuntimeError("no about")
        node["catalyst/implementation"] = self.about_value


class FakeComm:
    def py2f(self):
        return 91


@pytest.fixture
def make(monkeypatch):
    import catalyst_conduit as conduit
    from inshimtu2 import catalyst_driver

    def make(fake=None, **kw):
        fake = fake or FakeCatalyst()
        monkeypatch.setattr(catalyst_driver, "_import_catalyst", lambda: (fake, conduit))
        return catalyst_driver.Driver(**kw), fake
    return make


def wavelet():
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    s = vtkRTAnalyticSource()
    s.SetWholeExtent(0, 3, 0, 3, 0, 3)
    s.Update()
    return s.GetOutput()


def test_initialize_node(make, tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    d, fake = make(scripts=[str(a), str(b)], script_args=["x=1", 2], search_path="/lib/cat",
                   implementation="paraview", comm=FakeComm())
    yaml = fake.calls[0][1]
    assert f"filename: \"{a}\"" in yaml and f"filename: \"{b}\"" in yaml
    assert yaml.count('"x=1"') == 2 and yaml.count('"2"') == 2        # args go to every script
    assert 'paraview: "/lib/cat"' in yaml
    assert "mpi_comm: 91" in yaml
    assert d.implementation_path is None                                # about() failed: fine


def test_relative_script_paths_become_absolute(make, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, fake = make(scripts=["s.py"])
    assert str(tmp_path / "s.py") in fake.calls[0][1]


def test_about_reports_the_implementation(make):
    d, _ = make(FakeCatalyst(about="/lib/catalyst/libcatalyst-paraview.so"), scripts=[])
    assert d.implementation_path.endswith("libcatalyst-paraview.so")


def test_execute_node_for_one_data_set(make):
    d, fake = make(scripts=[], channel="input")
    d.execute(7, 0.25, wavelet())
    node = fake.calls[-1][1]
    assert node["catalyst/state/timestep"] == 7
    assert node["catalyst/state/time"] == 0.25
    assert node["catalyst/channels/input/type"] == "mesh"
    assert node["catalyst/channels/input/data/coordsets/coords/type"] == "uniform"


def test_execute_without_data_sends_an_empty_mesh(make):
    d, fake = make(scripts=[])
    d.execute(1, 1.0, None)
    node = fake.calls[-1][1]
    assert node["catalyst/channels/grid/type"] == "mesh"
    assert node["catalyst/channels/grid/data/topologies/mesh/elements/shape"] == "point"


def test_composite_without_data_on_this_rank(make):
    d, fake = make(scripts=[])
    d.execute(1, 1.0, None, composite=True)
    node = fake.calls[-1][1]
    assert node["catalyst/channels/grid/type"] == "multimesh"
    assert node["catalyst/channels/grid/data"].number_of_children() == 0


def test_unsupported_data_raises_execute_error_and_ranks_agree_first(make):
    from inshimtu2.catalyst_driver import ExecuteError
    from vtkmodules.vtkCommonDataModel import vtkHyperTreeGrid
    d, fake = make(scripts=[])
    votes = []
    with pytest.raises(ExecuteError):
        d.execute(1, 1.0, vtkHyperTreeGrid(), agree=lambda ok: votes.append(ok) or ok)
    assert votes == [False]
    assert not any(c[0] == "execute" for c in fake.calls)


def test_any_error_describing_the_data_still_reaches_the_vote(make, monkeypatch):
    """Under MPI the other ranks wait in the vote: an unexpected error on one
    rank must vote 'no', not skip the vote."""
    from inshimtu2 import blueprint
    from inshimtu2.catalyst_driver import ExecuteError

    def broken(ds, mesh):
        raise ValueError("numpy said no")
    monkeypatch.setattr(blueprint, "describe", broken)
    d, _ = make(scripts=[])
    votes = []
    with pytest.raises(ExecuteError, match="numpy said no"):
        d.execute(1, 1.0, wavelet(), agree=lambda ok: votes.append(ok) or ok)
    assert votes == [False]


def test_another_rank_saying_no_stops_this_one(make):
    from inshimtu2.catalyst_driver import ExecuteError
    d, fake = make(scripts=[])
    with pytest.raises(ExecuteError, match="another rank"):
        d.execute(1, 1.0, wavelet(), agree=lambda ok: False)
    assert not any(c[0] == "execute" for c in fake.calls)


def test_catalyst_execute_failure_is_an_execute_error(make):
    from inshimtu2.catalyst_driver import ExecuteError
    d, _ = make(FakeCatalyst(fail_execute=True), scripts=[])
    with pytest.raises(ExecuteError, match="catalyst_execute failed"):
        d.execute(1, 1.0, wavelet())


def test_execute_returns_two_durations(make):
    d, _ = make(scripts=[])
    wrap, execute = d.execute(1, 1.0, wavelet())
    assert wrap >= 0 and execute >= 0


def test_finalize(make):
    d, fake = make(scripts=[])
    d.finalize()
    assert fake.calls[-1][0] == "finalize"


def test_missing_bindings_say_what_is_needed(monkeypatch):
    import builtins
    from inshimtu2 import catalyst_driver
    real = builtins.__import__

    def no_catalyst(name, *a, **kw):
        if name == "catalyst":
            raise ImportError("No module named 'catalyst'")
        return real(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", no_catalyst)
    with pytest.raises(catalyst_driver.MissingBindings, match="CATALYST_WRAP_PYTHON"):
        catalyst_driver._import_catalyst()


@pytest.mark.parametrize("name", ["TimeValue", "TIME", "time"])
def test_data_time(name):
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    from inshimtu2.catalyst_driver import data_time
    img = wavelet()
    assert data_time(img) is None
    a = vtkDoubleArray()
    a.SetName(name)
    a.InsertNextValue(3.5)
    img.GetFieldData().AddArray(a)
    assert data_time(img) == 3.5


def test_data_time_none_and_empty():
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    from inshimtu2.catalyst_driver import data_time
    assert data_time(None) is None
    img = wavelet()
    a = vtkDoubleArray()
    a.SetName("TimeValue")
    img.GetFieldData().AddArray(a)
    assert data_time(img) is None


def test_last_steps_data_is_kept_until_the_next_step_or_finalize(make):
    """ParaView's arrays point into the zero-copy memory without owning it."""
    import gc
    import weakref
    d, _ = make(scripts=[])
    first = wavelet()
    ref = weakref.ref(first)
    d.execute(1, 1.0, first)
    del first
    gc.collect()
    assert ref() is not None
    d.execute(2, 2.0, wavelet())
    gc.collect()
    assert ref() is None
    d.finalize()
    assert d._held is None


def test_release_drops_the_last_step(make):
    d, _ = make(scripts=[])
    d.execute(1, 1.0, wavelet())
    d.release()
    assert d._held is None


def test_a_failed_execute_keeps_what_catalyst_was_given(make):
    """execute installs the input before the scripts run: a script error after
    that must not free the memory ParaView points into."""
    d, fake = make(FakeCatalyst(fail_execute=True), scripts=[])
    data = wavelet()
    with pytest.raises(ExecuteError):
        d.execute(1, 1.0, data)
    assert d._held is not None and d._held[2] is data and d._held[0] is fake.calls[-1][1]


def test_with_several_ranks_a_script_failing_on_another_rank_ends_the_run(make):
    """This rank's script ran, another's failed: the pipelines differ, so the
    run cannot go on (the next step's collectives would not match)."""
    from inshimtu2.catalyst_driver import PipelinesDiverged
    d, _ = make(scripts=[])
    votes = []

    def agree(ok):          # describe agreed; execute: not on every rank
        votes.append(ok)
        return ok and len(votes) == 1
    with pytest.raises(PipelinesDiverged, match="several ranks .on another rank"):
        d.execute(1, 1.0, wavelet(), agree=agree)
    assert votes == [True, True]


def test_with_several_ranks_a_script_failing_everywhere_ends_the_run_too(make):
    """All failed, but each rank may have failed in another script (or at
    another point): nothing shows the pipelines still match."""
    from inshimtu2.catalyst_driver import PipelinesDiverged
    d, _ = make(FakeCatalyst(fail_execute=True), scripts=[])
    votes = []
    with pytest.raises(PipelinesDiverged, match="returned 3"):
        d.execute(1, 1.0, wavelet(), agree=lambda ok: votes.append(ok) or ok)
    assert votes == [True, False]


def test_with_one_rank_a_script_failure_fails_the_step_only(make):
    d, _ = make(FakeCatalyst(fail_execute=True), scripts=[])
    with pytest.raises(ExecuteError, match="returned 3"):
        d.execute(1, 1.0, wavelet())
