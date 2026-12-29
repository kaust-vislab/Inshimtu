"""The command line: which files, in which order, as which step and time."""
import json
import os
import re
import shlex
import subprocess

import pytest

from conftest import ROOT, needs_catalyst, pvpython_or_skip
from inshimtu2 import cli
from inshimtu2.catalyst_driver import SetupError

SAMPLES = os.path.join(ROOT, "testing", "data", "gray-scott", "pvti")


def error(capsys, *argv):
    with pytest.raises(SystemExit) as e:
        cli.parse_args([str(a) for a in argv])
    assert e.value.code == 2
    return capsys.readouterr().err


def test_the_cpp_versions_names_are_taken(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = cli.parse_args(["-w", "out", "-f", r"s_\d+\.vti", "-i", "x.vti", "y.vti", "-s", "a.py", "b.py",
                        "--variables", "u,v", "w", "--catalyst_lib", "/pv/lib", "--replay"])
    assert (a.watch, a.initial) == (str(tmp_path / "out"), [str(tmp_path / "x.vti"), str(tmp_path / "y.vti")])
    assert (a.scripts, a.variables, a.catalyst_lib) == (["a.py", "b.py"], ["u,v", "w"], "/pv/lib")
    assert a.files.pattern == r"s_\d+\.vti" and a.channel == "mainGrid"
    b = cli.parse_args(["--w", "out", "--fi", "x", "--s", "a.py", "--sc", "b.py", "--cat", "/l", "--replay"])
    assert (b.scripts, b.files.pattern, b.catalyst_lib) == (["a.py", "b.py"], "x", "/l")       # its short forms too
    assert b.initial == [] and b.variables == []             # nothing kept from the call before


def test_what_does_not_go_together_is_refused(tmp_path, capsys):
    s = ["-s", "s.py"]
    assert "say what to process" in error(capsys, *s)
    assert "needs --replay" in error(capsys, "-w", tmp_path, *s)
    assert "need --watch" in error(capsys, "-i", "x", "-f", "y", *s)
    assert "need --watch" in error(capsys, "-i", "x", "--replay", *s)
    for bad in ("(", "[[:^digit:]]", "[[:nothing:]]", "s[[.hyphen.]]1", "[[=a=]]"):
        assert "--files: " in error(capsys, "-w", tmp_path, "--replay", "-f", bad, *s)
    assert "finite" in error(capsys, "-i", "x", "--dt", "nan", *s)
    assert "required" in error(capsys, "-i", "x")


@pytest.mark.parametrize("pattern, name, step, time", [
    (r"s_(\d+)\.vti", "s_0012.vti", 12, None),
    (r"(?P<case>\w+)_(?P<step>\d+)\.vti", "s_7.vti", 7, None),
    (r"s_(\d+)_(?P<time>.*)\.vti", "s_7_0.25.vti", 7, 0.25),
    (r"s_(\d+)_(?P<time>.*)\.vti", "s_7_x.vti", 7, None),
    (r"s_(?P<time>[\d.]+)_(\d+)\.vti", "s_1_20.vti", 20, 1),     # the time is not the step
    (r"s_(?P<time>\d+)\.vti", "s_12.vti", None, 12),
    (r"(?P<case>\d+)_(\d+)\.vti", "3_7.vti", 7, None),
    (r"s_\d+\.vti", "s_12.vti", None, None),                    # the C++ version's: numbered in order
    (r"\w*(.pvti)", "dataoutfile_QVAPOR_03.pvti", None, None),
    (r"s_(.*)\.vti", "s_².vti", None, None),
    (r"s_(\d+)_(?P<time>.*)\.vti", "s_7_0_25.vti", 7, None),     # (float("0_25") is 25)
])
def test_step_and_time_from_the_name(pattern, name, step, time):
    item = cli.match("/w/" + name, re.compile(pattern))
    assert (item.path, item.step, item.time) == ("/w/" + name, step, time)


def test_the_whole_name_has_to_match():
    assert cli.match("/w/s_1.vti.tmp", re.compile(r"s_(\d+)\.vti")) is None
    assert cli.match("/s_1.vti/x", re.compile(r"s_(\d+)\.vti")) is None


@pytest.mark.parametrize("pattern, name, other", [
    (r"[[:alpha:]_]+([[:digit:]]+)\.vti", "s_12.vti", "s_x.vti"),
    (r"s[[:punct:]][[:d:]]+\.vti", "s-1.vti", "sx1.vti"),
    (r"[^[:digit:][:blank:]]+", "s-[x]", "s 1"),
    (r"\<s\>.*", "s-1", "s1"),
    (r"s[.]vti", "s.vti", "s_vti"),
    (r"s[\[.]vti", "s[vti", "s_vti"),
    (r"s[[\d.]vti", "s[vti", "s_vti"),
    (r"[\<a]+", "<a", "b"),
    (r"\\<s", "\\<s", "s"),                                 # an escaped backslash, then "<"
    (r"s[-_[:alpha:]]+\.vti", "s_b-c.vti", "s1.vti"),
    (r"s[^-[:alpha:]-]+\.vti", "s1.vti", "s-.vti"),
    (r"s_[:digit:]\.vti", "s_d.vti", "s_0.vti"),            # one bracket: these characters, to Boost too
    (r"s_[:step:]\.vti", "s_:.vti", "s_0.vti"),
    (r"s_[\[:digit:]\.vti", "s_[.vti", "s_0.vti"),
])
def test_the_cpp_versions_patterns(pattern, name, other):
    """Python reads these in another way, without an error."""
    files = cli.parse_args(["-w", "x", "--replay", "-s", "s.py", "-f", pattern]).files
    assert files.fullmatch(name) and not files.fullmatch(other)


@pytest.mark.parametrize("pattern", [
    r"s_[[:digit:]\.vti", r"s_[^a[:digit:]+\.vti",          # no "]": a set of characters to Python
    r"s[_-[:alpha:]]+\.vti", "[^^-[:alpha:]]", "[[:blank:]-_]",       # these would become the ranges _-a, ^-a, \t-_
    "[[:step:]]", "[[.a.]]"])
def test_a_pattern_boost_refuses_or_python_cannot_do_is_an_error(pattern):
    with pytest.raises(SystemExit):
        cli.parse_args(["-w", "x", "--replay", "-s", "s.py", "-f", pattern])


def test_replay_order(tmp_path):
    for n in ("s_10.vti", "s_9.vti", "s_100.vti", "other"):
        (tmp_path / n).write_text("")
    (tmp_path / "s_1.vti").mkdir()                              # a directory is no file
    os.mkfifo(tmp_path / "s_2.vti")                             # (opening one would wait for ever)
    for pattern in (r"s_(\d+)\.vti", r"s_\d+\.vti"):
        got = [os.path.basename(i.path) for i in cli.there(str(tmp_path), re.compile(pattern))]
        assert got == ["s_9.vti", "s_10.vti", "s_100.vti"]


def test_a_link_to_a_file_that_is_gone_is_not_passed_over(tmp_path):
    (tmp_path / "s_1.vti").symlink_to(tmp_path / "purged")
    (tmp_path / "s_2.vti").symlink_to(tmp_path / "s_2.vti")
    assert [i.step for i in cli.there(str(tmp_path), re.compile(r"s_(\d+)\.vti"))] == [1, 2]


def test_a_directory_that_cannot_be_listed_is_an_error(tmp_path):
    with pytest.raises(SetupError, match="cannot list"):
        cli.there(str(tmp_path / "typo"), re.compile(".*"))


def test_nothing_that_matches_is_an_error(tmp_path):
    (tmp_path / "s.py").write_text("")
    for more in ([], ["-i", "s.vti"]):            # a typing error, with --initial too
        with pytest.raises(SystemExit, match="nothing to process"):
            cli.main(["-w", str(tmp_path), "-f", "x", "--replay", "-s", str(tmp_path / "s.py"), *more])


@pytest.mark.parametrize("file, commands", [("run_inshimtu2.py", 1), ("inshimtu2/README.md", 2)])
def test_the_documented_commands_are_taken(file, commands):
    with open(os.path.join(ROOT, file), encoding="utf-8") as f:
        found = re.findall(r"^ *pvbatch --sym run_inshimtu2\.py((?:\\\n|.)*)", f.read(), re.M)
    assert len(found) == commands
    for c in found:
        cli.parse_args(shlex.split(c))


# -- whole runs, with a real Catalyst ----------------------------------------
SCRIPT = """
import json, os
from paraview.catalyst import get_args
from paraview.simple import *
out = os.path.join(os.getcwd(), "out.jsonl")
p = TrivialProducer(registrationName="mainGrid")
def write(**kw):
    with open(out, "a") as f:
        f.write(json.dumps(kw) + "\\n")
def catalyst_execute(info):
    p.UpdatePipeline()
    if "render" in EXTRA:
        view = CreateView("RenderView")
        Show(p, view)
        Render(view)
    write(step=info.timestep, time=info.time, u=p.PointData["u"].GetRange()[0], args=get_args())
    if "raise" in EXTRA and info.timestep == 1:
        raise RuntimeError("the script's own")
    if EXTRA == "exit":
        import sys
        sys.exit(0)
def catalyst_finalize():
    write(finalized=True)
"""


def run(tmp_path, *argv, extra="", script=SCRIPT, python=("pvpython",)):
    (tmp_path / "s.py").write_text(script.replace("EXTRA", repr(extra)))
    # render without a display, as on a compute node
    env = {"VTK_DEFAULT_OPENGL_WINDOW": "vtkEGLRenderWindow", **os.environ}
    env.pop("DISPLAY", None)
    p = subprocess.run([pvpython_or_skip(python[0]), *python[1:], os.path.join(ROOT, "run_inshimtu2.py"), "-s", "s.py",
                        "--catalyst_lib", os.environ["INSHIMTU_CATALYST_LIB"], *map(str, argv)],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120, env=env)
    out = tmp_path / "out.jsonl"
    return p, [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []


def image(path, u, time=None):
    import numpy as np
    from test_reader import grid, write
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    g = grid(u=np.full(24, float(u)))
    if time is not None:
        t = vtkDoubleArray()
        t.SetName("TimeValue")
        t.InsertNextValue(time)
        g.GetFieldData().AddArray(t)
    return write(g, path)


@needs_catalyst
def test_initial_files_then_the_watched_ones(tmp_path):
    (tmp_path / "w").mkdir()
    image(tmp_path / "b.vti", 1)
    image(tmp_path / "a.vti", 2, time=0.5)
    image(tmp_path / "w" / "s_20.vti", 4)
    image(tmp_path / "w" / "s_3.vti", 3, time=9.5)
    p, seen = run(tmp_path, "-i", "b.vti", "a.vti", "-w", "w", "-f", r"s_(\d+)\.vti", "--replay",
                  "--variables", "u,v", "w")
    assert p.returncode == 0, p.stderr
    assert [(s["u"], s["step"], s["time"]) for s in seen[:-1]] == [(1, 0, 0), (2, 1, 0.5), (3, 3, 9.5), (4, 20, 20)]
    assert seen[0]["args"] == ["--channel-name=mainGrid", "--variable-0=u,v", "--variable-1=w"]
    assert seen[-1] == {"finalized": True}
    assert "done: processed 4, failed 0" in p.stdout


@needs_catalyst
def test_each_file_is_processed_once(tmp_path):
    """An initial file in the watched directory takes its step from its name, too."""
    for i in (0, 1, 10):
        image(tmp_path / f"s_{i}.vti", i)
    p, seen = run(tmp_path, "-i", "s_1.vti", "./s_1.vti", "-w", ".", "-f", r"s_(\d+)\.vti", "--replay")
    assert p.returncode == 0 and [(s["u"], s["step"]) for s in seen[:-1]] == [(1, 1), (0, 0), (10, 10)]


@needs_catalyst
def test_a_number_given_to_a_file_is_never_one_in_another_name(tmp_path):
    for i, n in enumerate(("a", "b", "s_0", "s_1", "s_10")):
        image(tmp_path / f"{n}.vti", i)
    p, seen = run(tmp_path, "-i", "a.vti", "b.vti", "-w", ".", "-f", r"s_(\d+)\.vti", "--replay")
    assert p.returncode == 0, p.stderr
    assert [(s["u"], s["step"]) for s in seen[:-1]] == [(0, 2), (1, 3), (2, 0), (3, 1), (4, 10)]


@needs_catalyst
def test_a_second_file_for_a_step_is_refused(tmp_path):
    """Its output would silently replace the first one's."""
    for n in ("a", "run2_s_0", "run2_s_1"):
        image(tmp_path / f"{n}.vti", 0)
    p, seen = run(tmp_path, "-i", "a.vti", "-w", ".", "-f", r"run(\d)_s_\d+\.vti", "--replay")
    assert p.returncode == 1 and [s.get("step") for s in seen] == [0, 2, None]
    assert re.search(r"step 2 failed: .*run2_s_1\.vti: .*run2_s_0\.vti was step 2 already", p.stderr)


@needs_catalyst
def test_a_file_name_that_is_not_utf8_and_a_stored_time_that_is_no_number(tmp_path):
    os.rename(image(tmp_path / "s.vti", 1, time=float("nan")), os.fsencode(tmp_path) + b"/s_\xe9.vti")
    image(tmp_path / "t.vti", 2)
    p, seen = run(tmp_path, "-w", ".", "-f", ".*vti", "--replay")
    assert p.returncode == 0, p.stderr
    assert [(s["u"], s["step"], s["time"]) for s in seen[:-1]] == [(1, 0, 0), (2, 1, 1)]


@needs_catalyst
def test_a_script_by_name_in_pythonpath(tmp_path, monkeypatch):
    image(tmp_path / "s.vti", 0)
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}/lib:{os.environ['PYTHONPATH']}")
    p, seen = run(tmp_path, "-i", "s.vti")
    assert p.returncode == 0 and len(seen) == 2
    (tmp_path / "lib").mkdir()
    (tmp_path / "s.py").rename(tmp_path / "lib" / "only_there.py")
    args = [pvpython_or_skip(), os.path.join(ROOT, "run_inshimtu2.py"), "-i", "s.vti", "--catalyst_lib",
            os.environ["INSHIMTU_CATALYST_LIB"], "-s"]
    for name, code in (("only_there.py", 0), ("nowhere.py", 1)):
        p = subprocess.run([*args, name], cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert p.returncode == code and ("no such script" in p.stderr) == bool(code), p.stderr


LATE = """
import numpy as np
from paraview.simple import *
from vtkmodules.util.numpy_support import vtk_to_numpy
p = TrivialProducer(registrationName="mainGrid")
calc = Calculator(Input=p, Function="u*1", ResultArrayName="r")
failed = False
def catalyst_execute(info):
    global failed
    if info.timestep == 1:
        failed = True
        raise RuntimeError("before the update")
    calc.UpdatePipeline()
def catalyst_finalize():
    # as they are, not updated: they point at the memory of the last step
    out = []
    for s in (p, calc):
        data = s.GetClientSideObject().GetOutputDataObject(0).GetPartition(0)
        out.append(np.unique(vtk_to_numpy(data.GetPointData().GetArray("u"))).tolist())
    with open("late.json", "w") as f:
        f.write(repr(out))
    if not failed:                 # (ParaView crashes on an update here if the last step had none)
        SaveData("last.vtpd", proxy=calc)
"""


@needs_catalyst
@pytest.mark.parametrize("last", ["missing", "rotated", "script fails"])
@pytest.mark.parametrize("kind, suffix", [("vtkImageData", "vti"), ("vtkRectilinearGrid", "vtr")])
def test_a_scripts_finalize_has_the_last_good_step(tmp_path, kind, suffix, last):
    """The last file is often a bad one. A large grid: its memory goes back to
    the system when it is freed, so that using it would crash."""
    import numpy as np
    import vtkmodules.vtkIOXML as io
    from test_reader import grid
    n = 160
    g = grid(kind, u=np.full(n ** 3, 2, dtype="f4"))
    g.SetExtent(0, n - 1, 0, n - 1, 0, n - 1)
    if suffix == "vtr":
        from vtkmodules.util.numpy_support import numpy_to_vtk
        for axis in "XYZ":
            getattr(g, f"Set{axis}Coordinates")(numpy_to_vtk(np.arange(float(n)), deep=1))
    w = {"vti": io.vtkXMLImageDataWriter, "vtr": io.vtkXMLRectilinearGridWriter}[suffix]()
    w.SetInputData(g)
    w.SetFileName(str(tmp_path / f"good.{suffix}"))
    w.SetCompressorTypeToNone()
    assert w.Write()
    if last == "rotated":                                 # it can be read, but not described
        g = grid()
        g.SetDirectionMatrix(0, -1, 0, 1, 0, 0, 0, 0, 1)
        w = io.vtkXMLImageDataWriter()
        w.SetInputData(g)
        w.SetFileName(str(tmp_path / "rotated"))
        assert w.Write()
    if last == "script fails":                            # before it takes the new step: it has the old one
        os.rename(image(tmp_path / "s.vti", 5), tmp_path / last)
    p, _ = run(tmp_path, "-i", f"good.{suffix}", last, script=LATE)
    assert p.returncode == 1, p.stderr
    assert "processed 1, failed 1" in p.stdout or "stopped: step 1" in p.stderr
    assert (tmp_path / "late.json").read_text() == "[[2.0], [2.0]]", p.stderr
    assert last == "script fails" or list(tmp_path.glob("last/*"))


@needs_catalyst
def test_the_number_after_one_out_of_range_is_a_small_one(tmp_path):
    for n in ("s_20260101000000", "b", "c"):
        image(tmp_path / f"{n}.vti", 0)
    p, seen = run(tmp_path, "-i", "s_20260101000000.vti", "b.vti", "c.vti", "-w", ".", "-f", r"s_(\d+)\.vti",
                  "--replay")
    assert p.returncode == 1 and [s.get("step") for s in seen] == [0, 1, None]


@needs_catalyst
@pytest.mark.parametrize("extra, code, steps", [
    ("", 0, [0, 1]), ("raise", 1, [0, 1]), ("exit", 1, [0]), ("render", 0, [0, 1]), ("render, raise", 1, [0, 1])])
def test_with_pvbatch(tmp_path, extra, code, steps):
    """The way README.md starts it: the exit status has to come through."""
    for i in range(2):
        image(tmp_path / f"s_{i}.vti", i)
    p, seen = run(tmp_path, "-i", "s_0.vti", "s_1.vti", extra=extra, python=("pvbatch", "--sym"))
    assert p.returncode == code and [s["step"] for s in seen if "step" in s] == steps, p.stderr


@needs_catalyst
@pytest.mark.parametrize("python", [("pvpython",), ("pvbatch", "--sym")])
def test_the_exit_status_after_a_script_has_rendered(tmp_path, python):
    """ParaView crashes as it is taken down then: that must not be the status."""
    image(tmp_path / "s.vti", 0)
    p, seen = run(tmp_path, "-i", "s.vti", "missing", extra="render", python=python)
    assert p.returncode == 1 and seen[-1] == {"finalized": True}, p.stderr
    assert "processed 1, failed 1" in p.stdout and "No such file" in p.stderr


@needs_catalyst
@pytest.mark.parametrize("python", [("pvpython",), ("pvbatch", "--sym")])
def test_a_failed_run_loses_nothing_a_script_wrote(tmp_path, python):
    """A file it holds open is written when Python ends: that has to happen."""
    image(tmp_path / "s.vti", 0)
    p, _ = run(tmp_path, "-i", "s.vti", "missing", python=python, script="""
log = open("log.txt", "w")
def catalyst_execute(info):
    print("printed")
    log.write("logged")
""")
    assert p.returncode == 1 and "printed" in p.stdout and (tmp_path / "log.txt").read_text() == "logged"
    assert "_Failed" not in p.stderr                      # how the process is ended is no news


@pytest.mark.parametrize("variable", ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_STEP_NUM_TASKS"])
def test_the_launchers_number_of_processes_counts(tmp_path, monkeypatch, variable):
    """Plain Python under mpirun: ParaView does not know of the others."""
    for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_STEP_NUM_TASKS"):
        monkeypatch.delenv(v, raising=False)
    assert cli._ranks() == 1
    monkeypatch.setenv(variable, "2")
    with pytest.raises(SystemExit, match="only one MPI process"):
        cli.main(["-i", "x.vti", "-s", str(tmp_path / "s.py")])


@needs_catalyst
def test_a_bad_file_fails_and_the_rest_is_processed(tmp_path):
    for i in range(3):
        image(tmp_path / f"s_{i}.vti", i, time=5)
    (tmp_path / "s_1.vti").write_text("<VTKFile")
    p, seen = run(tmp_path, "-w", ".", "-f", r"s_(\d+)\.vti", "--replay", "--dt", "0.1")
    assert p.returncode == 1
    assert [(s["step"], s["time"]) for s in seen[:-1]] == [(0, 0), (2, 0.2)]            # --dt before the file's time
    assert re.search(r"step 1 failed: .*s_1\.vti: no reader for", p.stderr)
    assert "processed 2, failed 1" in p.stdout


@needs_catalyst
def test_a_pipe_fails_and_the_rest_is_processed(tmp_path):
    """Opening one that nobody writes to would wait for ever; a link to a file is read."""
    os.mkfifo(tmp_path / "pipe.vti")
    image(tmp_path / "a.vti", 7)
    (tmp_path / "link.vti").symlink_to("a.vti")
    p, seen = run(tmp_path, "-i", "pipe.vti", "link.vti")
    assert p.returncode == 1 and "pipe.vti is not a regular file" in p.stderr
    assert [s.get("u") for s in seen] == [7, None]


@needs_catalyst
def test_a_step_number_or_time_out_of_range_fails_that_step(tmp_path):
    for n in ("s_1_x", "s_99999999999_x", f"s_{'9' * 200}_x", "s_2_inf"):
        image(tmp_path / f"{n}.vti", 0)
    p, seen = run(tmp_path, "-w", ".", "-f", r"s_(\d+)_(?P<time>.*)\.vti", "--replay", "--quiet")
    assert p.returncode == 1 and [s.get("step") for s in seen] == [1, None]
    assert p.stderr.count(" failed: ") == 3 and "not a finite number" in p.stderr
    assert "outside the range" in p.stderr


@needs_catalyst
def test_a_script_that_fails_ends_the_run(tmp_path):
    for i in range(3):
        image(tmp_path / f"s_{i}.vti", i)
    p, seen = run(tmp_path, "-w", ".", "-f", r"s_(\d+)\.vti", "--replay", extra="raise")
    assert p.returncode == 1 and "stopped: step 1" in p.stderr and "Traceback (most recent call last):\n  File \"" \
        + ROOT not in p.stderr
    assert [s.get("step") for s in seen] == [0, 1, None]


@needs_catalyst
def test_several_mpi_processes_are_refused(tmp_path, monkeypatch):
    """Each would send the whole data: a sum over it would be several times too large."""
    monkeypatch.setattr(cli, "_ranks", lambda: 2)
    with pytest.raises(SystemExit, match="only one MPI process"):
        cli.main(["-i", "s.vti", "-s", "s.py"])


@needs_catalyst
def test_a_script_that_exits_is_not_a_success(tmp_path):
    image(tmp_path / "s.vti", 0)
    p, _seen = run(tmp_path, "-i", "s.vti", extra="exit")
    assert p.returncode == 1 and "sys.exit" in p.stderr
    p, _seen = run(tmp_path, "-i", "s.vti", script="""
import io, sys
class Odd(io.TextIOBase):
    def flush(self):
        raise RuntimeError("no")
odd = Odd()
log = open("log.txt", "w")
def catalyst_execute(info):
    log.write("logged")
    sys.exit(0)
""")
    assert p.returncode == 1 and (tmp_path / "log.txt").read_text() == "logged"


def test_help_returns_normally(monkeypatch, capsys):
    """Under mpirun, pvbatch would skip MPI_Finalize on a sys.exit(0) and fail."""
    monkeypatch.setattr("sys.argv", ["inshimtu2", "--help"])
    assert cli.launch() is None and "--watch" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["inshimtu2", "--nonsense"])
    with pytest.raises(SystemExit) as e:
        cli.launch()
    assert e.value.code == 2


@needs_catalyst
def test_the_cpp_versions_sample_command(tmp_path):
    """Its own script and data (README.md), without waiting for a Live client."""
    with open(os.path.join(ROOT, "testing", "pipelines", "gridwriter.py")) as f:
        script = f.read()
    assert "options.EnableCatalystLive = 1" in script
    (tmp_path / "gridwriter.py").write_text(script.replace("EnableCatalystLive = 1", "EnableCatalystLive = 0"))
    p = subprocess.run([pvpython_or_skip(), os.path.join(ROOT, "run_inshimtu2.py"), "--variables", "u", "v",
                        "-s", "gridwriter.py", "-w", SAMPLES, "-f", r".*_step-\d+\.pvti", "--replay",
                        "--catalyst_lib", os.environ["INSHIMTU_CATALYST_LIB"]],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "processed 10, failed 0" in p.stdout, p.stdout + p.stderr
    assert [f for f in tmp_path.rglob("*") if f.suffix in (".vtpd", ".vti", ".pvti")]
