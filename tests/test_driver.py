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

    def Get_size(self):
        return 1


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
    a.write_text("")
    b.write_text("")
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
    (tmp_path / "s.py").write_text("")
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

    def broken(ds, mesh):
        raise ValueError("numpy said no")
    monkeypatch.setattr(blueprint, "describe", broken)
    d, _ = make(scripts=[])
    votes = []
    with pytest.raises(ExecuteError, match="numpy said no"):
        d.execute(1, 1.0, wavelet(), agree=lambda ok: votes.append(ok) or ok)
    assert votes == [False]


def test_another_rank_saying_no_stops_this_one(make):
    d, fake = make(scripts=[])
    with pytest.raises(ExecuteError, match="another rank"):
        d.execute(1, 1.0, wavelet(), agree=lambda ok: False)
    assert not any(c[0] == "execute" for c in fake.calls)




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


def test_data_time_skips_a_field_that_is_not_scalar():
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    from inshimtu2.catalyst_driver import data_time
    img = wavelet()
    pair = vtkDoubleArray()
    pair.SetName("TimeValue")
    pair.SetNumberOfComponents(2)
    pair.InsertNextTuple2(99, 100)
    t = vtkDoubleArray()
    t.SetName("TIME")
    t.InsertNextValue(3.5)
    img.GetFieldData().AddArray(pair)
    img.GetFieldData().AddArray(t)
    assert data_time(img) == 3.5


def test_data_time_skips_a_scalar_field_of_several_values():
    """[99, 100] says no one time: the one-value TIME is the step's."""
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    from inshimtu2.catalyst_driver import data_time
    img = wavelet()
    two = vtkDoubleArray()
    two.SetName("TimeValue")
    two.InsertNextValue(99)
    two.InsertNextValue(100)
    t = vtkDoubleArray()
    t.SetName("TIME")
    t.InsertNextValue(3.5)
    img.GetFieldData().AddArray(two)
    img.GetFieldData().AddArray(t)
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
    from inshimtu2.catalyst_driver import CatalystFailed
    d, fake = make(FakeCatalyst(fail_execute=True), scripts=[])
    data = wavelet()
    with pytest.raises(CatalystFailed):            # finalize still runs, and may use it
        d.execute(1, 1.0, data)
    assert d._held is not None and d._held[2] is data and d._held[0] is fake.calls[-1][1]


def test_with_several_ranks_a_script_failing_on_another_rank_ends_the_run(make):
    """This rank's script ran, another's failed: the pipelines differ, so the
    run cannot go on (the next step's collectives would not match)."""
    from inshimtu2.catalyst_driver import CatalystFailed
    d, _ = make(scripts=[])
    votes = []

    def agree(ok):          # describe agreed; execute: not on every rank
        votes.append(ok)
        return ok and len(votes) == 1
    with pytest.raises(CatalystFailed, match="failed on another rank"):
        d.execute(1, 1.0, wavelet(), agree=agree)
    assert votes == [True, True]


def test_with_several_ranks_a_script_failing_everywhere_ends_the_run_too(make):
    """All failed, but each rank may have failed in another script (or at
    another point): nothing shows the pipelines still match."""
    from inshimtu2.catalyst_driver import CatalystFailed
    d, _ = make(FakeCatalyst(fail_execute=True), scripts=[])
    votes = []
    with pytest.raises(CatalystFailed, match="returned 3"):
        d.execute(1, 1.0, wavelet(), agree=lambda ok: votes.append(ok) or ok)
    assert votes == [True, False]


def test_with_one_rank_a_script_failure_ends_the_run_too(make):
    """ParaView disables a script that raised, for the rest of the session:
    later steps would fail without it running (probed with ParaView 6.2.1)."""
    from inshimtu2.catalyst_driver import CatalystFailed
    d, _ = make(FakeCatalyst(fail_execute=True), scripts=[])
    with pytest.raises(CatalystFailed, match="returned 3"):
        d.execute(1, 1.0, wavelet())


def test_catalyst_runs_each_step_before_execute_returns(make):
    """Catalyst 2.1's background execution would count a step processed
    before its script ran: it is turned off at initialize."""
    _, fake = make(FakeCatalyst(), scripts=[])
    import re
    assert re.search(r"catalyst: *\n +async: *\n +enabled: 0\n", fake.calls[0][1]), fake.calls[0][1]


@pytest.mark.parametrize("step", [2**31, -2**31 - 1])
def test_a_step_paraview_cannot_hold_fails_that_step_only(make, step):
    d, fake = make(FakeCatalyst(), scripts=[])
    with pytest.raises(ExecuteError, match="outside the range"):
        d.execute(step, 1.0, wavelet())
    assert not [c for c in fake.calls if c[0] == "execute"]
    d.execute(2**31 - 1, 1.0, wavelet())                 # the largest it holds


@pytest.mark.parametrize("change", ["removed", "replaced"])
def test_a_script_gone_while_catalyst_starts_is_a_setup_error(make, tmp_path, change):
    """ParaView skips a script it cannot find with a warning only (probed
    with ParaView 6.2.1): every step would then succeed without running it."""
    from inshimtu2 import catalyst_driver
    script = tmp_path / "s.py"
    script.write_text("")

    class Changing(FakeCatalyst):
        def initialize(self, node):
            super().initialize(node)
            script.unlink()
            if change == "replaced":
                script.write_text("another")
    fake = Changing()
    with pytest.raises(catalyst_driver.ScriptNotLoaded, match="s.py"):
        make(fake, scripts=[str(script)])
    assert fake.calls[-1][0] == "finalize"


def test_paraview_says_which_scripts_it_registered(tmp_path):
    """With ParaView's Catalyst in this process its own list decides: a
    script missing when it started is not there (a real Catalyst, in a child
    process: Catalyst is initialized once per process)."""
    import subprocess
    from conftest import HAVE_CATALYST, ROOT, pvbin
    pvpython = pvbin("pvpython")
    if not HAVE_CATALYST or pvpython is None:
        pytest.skip("needs pvpython, Catalyst Python bindings and INSHIMTU_CATALYST_LIB")
    there = tmp_path / "s.py"
    there.write_text("def catalyst_execute(info):\n    pass\n")

    def fresh(*scripts):
        # each in a process of its own: the check is tried on a Catalyst
        # initialized once, as in a run
        code = ("import sys; sys.path.insert(0, %r)\n"
                "from inshimtu2.catalyst_driver import Driver, ScriptNotLoaded, _paraview_pipelines\n"
                "import os\n"
                "try:\n"
                "    Driver(%r, search_path=os.environ['INSHIMTU_CATALYST_LIB']).finalize()\n"
                "    print('loaded; ParaView list seen:', _paraview_pipelines() is not None)\n"
                "except ScriptNotLoaded as e:\n"
                "    print('refused:', e)\n") % (ROOT, [str(x) for x in scripts])
        out = subprocess.run([pvpython, "-c", code], capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr
        return out.stdout
    assert "loaded" in fresh(there)
    out = fresh(there, tmp_path / "no.py")
    assert "refused:" in out and "no.py" in out


@pytest.mark.parametrize("name", ["catalyst", "signal", "json", "sys"])
def test_a_script_named_like_a_loaded_module_is_refused(make, tmp_path, name):
    """ParaView imports a script as a module named after its file: a module
    of that name already loaded runs instead (probed with ParaView 6.2.1:
    signal.py and catalyst.py "registered", and never ran)."""
    from inshimtu2 import catalyst_driver
    script = tmp_path / f"{name}.py"
    script.write_text("def catalyst_execute(info):\n    pass\n")
    fake = FakeCatalyst()
    with pytest.raises(catalyst_driver.ScriptNotLoaded, match="rename"):
        make(fake, scripts=[str(script)])
    assert not [c for c in fake.calls if c[0] == "initialize"]


def test_a_script_named_like_no_loaded_module_is_taken(make, tmp_path):
    script = tmp_path / "my_pipeline_7.py"
    script.write_text("")
    make(FakeCatalyst(), scripts=[str(script)])


def test_a_script_missing_on_another_rank_stops_every_rank(make, tmp_path):
    """Every rank finalizes together: one rank alone would wait in the
    scripts' catalyst_finalize for ranks that went on."""
    from inshimtu2 import catalyst_driver
    script = tmp_path / "s.py"
    script.write_text("")

    class TwoRanks(FakeComm):
        def Get_size(self):
            return 2

        def allgather(self, mine):
            return [mine, "Catalyst did not load the script s.py"]
    fake = FakeCatalyst()
    with pytest.raises(catalyst_driver.ScriptNotLoaded, match="another rank"):
        make(fake, scripts=[str(script)], comm=TwoRanks())
    assert fake.calls[-1][0] == "finalize"
