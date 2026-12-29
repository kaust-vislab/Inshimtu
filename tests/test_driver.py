"""The Catalyst driver, with a stand-in for the catalyst module: what it puts
in the nodes it passes, and how it reports a step that cannot run."""

import os
import subprocess
import sys

import pytest

from conftest import ROOT, needs_catalyst, needs_vtk, pvpython_or_skip
from inshimtu2.catalyst_driver import ExecuteError

pytestmark = needs_vtk


class FakeCatalyst:
    def __init__(self, fail_execute=False):
        self.calls = []
        self.fail_execute = fail_execute

    def initialize(self, node):
        self.calls.append(("initialize", node.to_yaml()))

    def execute(self, node):
        self.calls.append(("execute", node))
        if self.fail_execute:
            raise ValueError("catalyst_execute returned 3")

    def finalize(self, node):
        self.calls.append(("finalize", None))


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
    _, fake = make(scripts=[str(a), str(b)], script_args=["x=1", 2], search_path="/lib/cat",
                   implementation="paraview")
    yaml = fake.calls[0][1]
    assert f"filename: \"{a}\"" in yaml and f"filename: \"{b}\"" in yaml
    assert yaml.count('"x=1"') == 2 and yaml.count('"2"') == 2        # args go to every script
    assert 'paraview: "/lib/cat"' in yaml


def test_relative_script_paths_become_absolute(make, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.py").write_text("")
    _, fake = make(scripts=["s.py"])
    assert str(tmp_path / "s.py") in fake.calls[0][1]


def test_execute_node_for_one_data_set(make):
    d, fake = make(scripts=[], channel="input")
    d.execute(7, 0.25, wavelet())
    node = fake.calls[-1][1]
    assert node["catalyst/state/timestep"] == 7
    assert node["catalyst/state/time"] == 0.25
    assert node["catalyst/channels/input/type"] == "mesh"
    assert node["catalyst/channels/input/data/coordsets/coords/type"] == "uniform"


def test_scripts_get_the_channel_and_the_variables_as_arguments(make, tmp_path):
    """As the C++ version passed them: its scripts, and others, look for them."""
    script = tmp_path / "a.py"
    script.write_text("")
    _, fake = make(scripts=[str(script)], channel="mainGrid", variables=["u,v", "w"], script_args=["x"])
    args = [line.strip()[2:].strip('"') for line in fake.calls[0][1].splitlines()
            if line.strip().startswith("- ")]
    assert args == ["--channel-name=mainGrid", "--variable-0=u,v", "--variable-1=w", "x"]


def test_unsupported_data_raises_execute_error(make):
    from vtkmodules.vtkCommonDataModel import vtkHyperTreeGrid
    d, fake = make(scripts=[])
    with pytest.raises(ExecuteError, match="vtkHyperTreeGrid"):
        d.execute(1, 1.0, vtkHyperTreeGrid())
    assert not any(c[0] == "execute" for c in fake.calls)


def test_any_error_describing_the_data_fails_that_step_only(make, monkeypatch):
    from inshimtu2 import blueprint

    def broken(ds, mesh):
        raise ValueError("numpy said no")
    monkeypatch.setattr(blueprint, "describe", broken)
    d, fake = make(scripts=[])
    with pytest.raises(ExecuteError, match="numpy said no"):
        d.execute(1, 1.0, wavelet())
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


def test_last_steps_data_is_kept_until_the_next_step_or_finalize(make, monkeypatch):
    """ParaView's arrays point into the zero-copy memory without owning it,
    those of the last step until the scripts have run on the next one."""
    import gc
    import weakref
    d, fake = make(scripts=[])
    first = wavelet()
    ref = weakref.ref(first)
    there = []
    monkeypatch.setattr(fake, "execute", lambda node: (gc.collect(), there.append(ref() is not None)))
    d.execute(1, 1.0, first)
    del first
    gc.collect()
    assert ref() is not None
    d.execute(2, 2.0, wavelet())
    gc.collect()
    assert ref() is None and there == [True, True]
    d.finalize()
    assert d._held == []


def test_a_failed_execute_keeps_what_catalyst_was_given(make):
    """execute installs the input before the scripts run: a script error after
    that must not free the memory ParaView points into."""
    from inshimtu2.catalyst_driver import CatalystFailed
    d, fake = make(scripts=[])
    data = [wavelet(), wavelet()]
    d.execute(0, 0.0, data[0])
    fake.fail_execute = True
    with pytest.raises(CatalystFailed):            # finalize still runs, and may use both
        d.execute(1, 1.0, data[1])
    assert [h[2] for h in d._held] == data and d._held[1][0] is fake.calls[-1][1]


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
    assert re.search(r"\n  async: *\n    enabled: 0\n", fake.calls[0][1]), fake.calls[0][1]


@pytest.mark.parametrize("step", [2**31, -2**31 - 1])
def test_a_step_paraview_cannot_hold_fails_that_step_only(make, step):
    d, fake = make(FakeCatalyst(), scripts=[])
    with pytest.raises(ExecuteError, match="outside the range"):
        d.execute(step, 1.0, wavelet())
    assert not [c for c in fake.calls if c[0] == "execute"]
    d.execute(2**31 - 1, 1.0, wavelet())                 # the largest it holds


@pytest.mark.parametrize("what, kw", [("--variables", {"variables": ["\udcc3\udca9"]}),
                                      ("--arg", {"script_args": ["\udcc3\udca9"]}),
                                      ("--scripts", {"scripts": ["/data/\udcc3\udca9.py"]}),
                                      ("--catalyst_lib", {"search_path": "/\udcc3\udca9"})])
def test_text_a_plain_c_locale_broke_is_refused(make, what, kw):
    """Python reads an accent there as lone surrogates."""
    from inshimtu2.catalyst_driver import SetupError
    fake = FakeCatalyst()
    with pytest.raises(SetupError, match=f"^{what} .*LC_ALL"):
        make(fake, **{"scripts": [], **kw})
    assert fake.calls == []


@pytest.mark.parametrize("channel", ["gître", "a/b", "", ".."])
def test_a_channel_that_is_no_name_is_refused_at_the_start(make, channel):
    from inshimtu2.catalyst_driver import SetupError
    fake = FakeCatalyst()
    with pytest.raises(SetupError, match="^--channel"):
        make(fake, scripts=[], channel=channel)
    assert fake.calls == []


# -- with a real Catalyst, each in a child process (it starts once per process)
CHILD = """
import os, sys
sys.path.insert(0, {root!r})
from vtkmodules.vtkCommonCore import vtkDoubleArray
from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
from inshimtu2.catalyst_driver import CatalystFailed, Driver, SetupError
source = vtkRTAnalyticSource()
source.Update()
image = source.GetOutput()
vec = vtkDoubleArray()
vec.SetName("vec")
vec.SetNumberOfComponents(3)
for i in range(image.GetNumberOfPoints()):
    vec.InsertNextTuple3(3, 4, 0)
image.GetPointData().AddArray(vec)
try:
    driver = Driver({scripts!r}, **{{"search_path": os.environ["INSHIMTU_CATALYST_LIB"], **{kw!r}}})
except SetupError as e:
    sys.exit(f"SetupError: {{e}}")
try:
    for step in (3, 4):
        driver.execute(step, step / 2, image)
except CatalystFailed as e:
    print("CatalystFailed:", e, file=sys.stderr)
driver.finalize()
"""


@pytest.fixture
def real(tmp_path):
    """real(scripts, **options): run two steps; what the child printed on
    stderr, and the lines the scripts wrote to the file "out"."""
    def go(*scripts, env=(), **kw):
        (tmp_path / "go.py").write_text(CHILD.format(root=ROOT, scripts=[str(s) for s in scripts], kw=kw))
        p = subprocess.run([pvpython_or_skip(), "go.py"], cwd=tmp_path, capture_output=True, text=True,
                           timeout=120, env=dict(os.environ, LC_ALL="C.UTF-8", **dict(env)))
        out = tmp_path / "out"
        return p.stderr, out.read_text().splitlines() if out.exists() else []
    return go


def script(path, execute="write(info.timestep)", top=""):
    """A script that writes to "out"; its directory is made."""
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"""
from paraview.catalyst import get_args
{top}
def write(*what):
    with open("out", "a") as f:
        print({path.parent.name + "/" + path.name!r}, *what, file=f)
def catalyst_execute(info):
    {execute}
""")
    return path


@needs_catalyst
def test_two_scripts_with_the_same_file_name_both_run(tmp_path, real):
    """The C++ version named each script's entry after its file: of two s.py
    in different directories only the last ran. (With accents, too.)"""
    what = "write(info.timestep, info.time, get_args())"
    err, out = real(script(tmp_path / "a" / "s.py", what), script(tmp_path / "données" / "s.py", what),
                    variables=["u,Température"])
    args = ["--channel-name=mainGrid", "--variable-0=u,Température"]
    assert out == [f"{d}/s.py {t} {t / 2} {args}" for t in (3, 4) for d in ("a", "données")], err


@needs_catalyst
def test_a_script_given_twice_runs_once(tmp_path, real):
    s = script(tmp_path / "a" / "s.py")
    assert real(s, "a/../a/s.py")[1] == ["a/s.py 3", "a/s.py 4"]


@needs_catalyst
@pytest.mark.parametrize("entry", ["{0}/lib", "lib"])
def test_a_script_is_found_in_pythonpath(tmp_path, real, entry):
    """ParaView looks there by file name."""
    script(tmp_path / "lib" / "s.py")
    path = f"{entry.format(tmp_path)}:{os.environ.get('PYTHONPATH', '')}"
    assert real("s.py", env={"PYTHONPATH": path})[1] == ["lib/s.py 3", "lib/s.py 4"]


@needs_catalyst
def test_a_script_can_be_a_package(tmp_path, real):
    script(tmp_path / "pkg" / "__init__.py")
    assert real("pkg")[1] == ["pkg/__init__.py 3", "pkg/__init__.py 4"]


@needs_catalyst
def test_a_script_can_be_a_zip(tmp_path, real):
    import zipfile
    s = script(tmp_path / "z" / "s.py")
    with zipfile.ZipFile(tmp_path / "s.zip", "w") as z:
        z.write(s, "s/__init__.py")
    assert real("s.zip")[1] == ["z/s.py 3", "z/s.py 4"]


@needs_catalyst
def test_a_missing_script_stops_the_start(tmp_path, real):
    """ParaView only warns, and runs the others."""
    err, out = real(script(tmp_path / "a" / "s.py"), "no.py")
    assert "SetupError: no such script" in err and "no.py" in err and out == []


@needs_catalyst
@pytest.mark.parametrize("pipe, given", [("a/s.py", "a/s.py"), ("pkg/__init__.py", "pkg")])
def test_a_script_that_is_a_pipe_stops_the_start(tmp_path, real, pipe, given):
    """ParaView would wait for ever for someone to write into it."""
    (tmp_path / pipe).parent.mkdir()
    os.mkfifo(tmp_path / pipe)
    err, out = real(given)
    assert "SetupError" in err and f"{pipe} is not a regular file" in err and out == []


@needs_catalyst
@pytest.mark.parametrize("name", ["catalyst", "json"])         # the driver itself loads these
def test_a_script_named_like_a_loaded_module_stops_the_start(tmp_path, real, name):
    """ParaView would run that module instead, and report success."""
    err, out = real(script(tmp_path / "a" / f"{name}.py"))
    assert "SetupError" in err and "rename the script" in err and out == []


def test_a_built_in_module_is_not_the_script_in_the_current_directory(tmp_path, monkeypatch):
    """It has no file: a package named time, run with --scripts . in it, was
    taken for Python's own, and refused only after the first step."""
    from inshimtu2.catalyst_driver import _is_from
    monkeypatch.chdir(tmp_path)
    assert not _is_from(sys.modules["time"], os.getcwd())


@needs_catalyst
def test_a_script_named_like_a_module_that_is_not_loaded_runs(tmp_path, real):
    """As in the C++ version. (Which modules are loaded depends on the Python:
    signal is under one ParaView 6.2.1 and not under another.)"""
    err, out = real(script(tmp_path / "a" / "colorsys.py"))
    assert out == ["a/colorsys.py 3", "a/colorsys.py 4"], err


@needs_catalyst
def test_a_script_named_like_a_module_another_one_loads_ends_the_run(tmp_path, real):
    """Not known before the first step: ParaView then runs Python's colorsys
    in place of the script, and reports success."""
    err, out = real(script(tmp_path / "a" / "first.py", top="import colorsys"), script(tmp_path / "b" / "colorsys.py"))
    assert "CatalystFailed" in err and "colorsys.py did not run" in err and out == ["a/first.py 3"]


@needs_catalyst
def test_a_script_that_fails_is_named_and_ends_the_run(tmp_path, real):
    err, out = real(script(tmp_path / "a" / "bad.py", "write(info.timestep); 1 / 0"))
    assert "CatalystFailed: step 3" in err and "script_bad.py" in err and out == ["a/bad.py 3"]


@needs_catalyst
def test_a_wrong_library_is_a_setup_error(tmp_path, real):
    err, _ = real(script(tmp_path / "a" / "s.py"), search_path=str(tmp_path))
    assert "SetupError: Catalyst could not start" in err and "Traceback" not in err


@needs_catalyst
def test_the_users_own_paraview_settings_do_not_count(tmp_path, real):
    """As in the C++ version: the pictures must not depend on them."""
    (tmp_path / "ParaView").mkdir()
    (tmp_path / "ParaView" / "ParaView-UserSettings.json").write_text(
        '{"views": {"RenderView": {"OrientationAxesVisibility": 0}},'
        ' "settings": {"ColorPalette": {"BackgroundColor": [1.0, 0.0, 0.0]}}}')
    s = script(tmp_path / "a" / "s.py", "v = CreateView('RenderView'); write(v.OrientationAxesVisibility, "
               "GetSettingsProxy('ColorPalette').GetProperty('BackgroundColor')[0] == 1)",
               top="from paraview.simple import *")
    assert real(s, env={"XDG_CONFIG_HOME": str(tmp_path)})[1] == ["a/s.py 1 False"] * 2


@needs_catalyst
def test_a_python_calculator_reads_a_vector(tmp_path, real):
    """With one array per component it failed inside ParaView and gave no
    result, without an error from Catalyst."""
    s = script(tmp_path / "a" / "s.py", "c.UpdatePipeline(); write(c.PointData.GetArray('len').GetRange())",
               top="from paraview.simple import *\nc = PythonCalculator(Input=TrivialProducer("
                   "registrationName='mainGrid'), Expression='mag(vec)', ArrayName='len')")
    assert real(s)[1] == ["a/s.py (5.0, 5.0)"] * 2
