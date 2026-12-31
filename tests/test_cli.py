"""The command line: which files, in which order, as which step and time."""
import io
import json
import os
import re
import shlex
import signal
import subprocess
import time
from types import SimpleNamespace

import pytest

from conftest import ROOT, needs_catalyst, pvpython_or_skip
from inshimtu2 import cli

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
    c = cli.parse_args(["--p", "3", "-i", "x", "-s", "a.py"])
    assert c.pause == cli.parse_args(["-p3", "-i", "x", "-s", "a.py"]).pause == 3
    c = cli.parse_args(["--i", "x", "--i=y", "-w", "out", "-d", "stop", "-s", "a.py"])
    assert c.initial == [str(tmp_path / "x"), str(tmp_path / "y")] and c.done == str(tmp_path / "stop")
    assert cli.parse_args(["--in", "x", "-s", "a.py", "--arg=--i"]).arg == ["--i"]


def test_what_does_not_go_together_is_refused(tmp_path, capsys, monkeypatch):
    s = ["-s", "s.py"]
    assert "say what to process" in error(capsys, *s)
    assert "say when to stop" in error(capsys, "-w", tmp_path, *s)
    assert "stops by itself: without --idle" in error(capsys, "-w", tmp_path, "--replay", "--idle", 3, *s)
    for bad in (["--pid", 0],
                ["--pid", -1], ["--idle", -1], ["--idle", "nan"], ["--idle", 3, "--drain-timeout", "inf"],
                ["--idle", 3, "--pause", -1]):
        assert "must be" in error(capsys, "-w", tmp_path, *bad, *s)
    assert "need --watch" in error(capsys, "-i", "x", "--done", "d", *s)
    assert "must not be in --watch" in error(capsys, "-w", tmp_path, "-d", tmp_path / "done", *s)
    (tmp_path / "link").symlink_to(tmp_path)
    assert "must not be in --watch" in error(capsys, "-w", tmp_path, "-d", tmp_path / "link" / "done", *s)
    assert "must not be in --watch" in error(capsys, "-w", tmp_path, "-d", "x", "--ready-file", tmp_path / "r", *s)
    assert "must be two files" in error(capsys, "-w", tmp_path, "-d", "x", "--ready-file", "./x", *s)
    for other in (["-i", "x"], ["-w", tmp_path, "--replay"]):
        assert "--ready-file is for following" in error(capsys, *other, "--ready-file", "r", *s)
    assert "needs the name of a file" in error(capsys, "-w", tmp_path, "--done=", *s)
    cli.parse_args(["-w", str(tmp_path), "-f", "s_.*", "-d", str(tmp_path / "done"), *s])       # (not one to process)
    assert "need --watch" in error(capsys, "-i", "x", "-f", "y", *s)
    assert "need --watch" in error(capsys, "-i", "x", "--replay", *s)
    for bad in ("(", "[[:^digit:]]", "[[:nothing:]]", "s[[.hyphen.]]1", "[[=a=]]"):
        assert "--files: " in error(capsys, "-w", tmp_path, "--replay", "-f", bad, *s)
    assert "finite" in error(capsys, "-i", "x", "--dt", "nan", *s)
    for bad in ("", "every", "every:0", "every:-1", "every:x", "newest", "every:2.5"):
        assert "is not all, latest or every:N" in error(capsys, "-w", tmp_path, "--replay", "--policy", bad, *s)
    assert "need --watch" in error(capsys, "-i", "x", "--policy", "latest", *s)
    for n in ("--settle", "--poll"):
        assert f"{n} is for following" in error(capsys, "-w", tmp_path, "--replay", n, 2, *s)
        assert "must be a number of seconds" in error(capsys, "-w", tmp_path, "--idle", 3, n, "nan", *s)
    for bad in ("done", "{path}", "{nothing}", ""):
        assert "--marker: " in error(capsys, "-w", tmp_path, "--replay", "--marker", bad, *s)
    assert "--marker needs --watch" in error(capsys, "-i", "x", "--marker", "{path}.ok", *s)
    assert "no group of --files" in error(capsys, "-w", tmp_path, "--replay", "--marker", "{step}", "-f", "s", *s)
    cli.parse_args(["-w", str(tmp_path), "--replay", "--marker", "{step}", "-f", r"s(\d+)", *s])
    # (s_1.vti would be the marker of s_1.vti.tmp)
    assert "needs --files" in error(capsys, "-w", tmp_path, "--replay", "--marker", "{dir}/{stem}", *s)
    monkeypatch.chdir(tmp_path)
    assert "needs --files" in error(capsys, "-w", ".", "--replay", "--marker", "{stem}", *s)
    cli.parse_args(["-w", "elsewhere", "--replay", "--marker", "{stem}", *s])
    cli.parse_args(["-w", str(tmp_path), "--replay", "--marker", "{dir}/{stem}", "-f", ".*[.]vti", *s])
    cli.parse_args(["-w", str(tmp_path), "--replay", "--marker", "{dir}/{stem}.ok", *s])
    assert "--settle has no effect" in error(capsys, "-w", tmp_path, "--idle", 3, "--marker", "{path}.ok",
                                             "--settle", 3, *s)
    for bad in (0, 1e-300):
        assert "--poll must be at least 0.01" in error(capsys, "-w", tmp_path, "--idle", 3, "--poll", bad, *s)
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


def test_the_wait_after_the_stop_is_longer_than_a_file_has_to_stay_the_same():
    """Else each last file would fail."""
    args = ["-w", "out", "--idle", "3", "-s", "s.py"]
    a, b = cli.parse_args(args), cli.parse_args([*args, "--settle", "100"])
    assert (a.settle, a.poll, a.drain_timeout, b.drain_timeout) == (1, 1, 61, 160)
    assert cli.parse_args([*args, "--settle", "100", "--drain-timeout", "5"]).drain_timeout == 5


@pytest.fixture
def steps(monkeypatch):
    """steps(policy): a _Steps that processes nothing; ``ran`` has the (step, name) of each file it would have,
    ``bad`` the names that fail, ``changed`` those that have changed (once)."""
    def go(policy):
        s = cli._Steps(None, None, SimpleNamespace(by=None), cli._policy(policy))
        s.ran_, s.bad, s.changed, s.watch = [], set(), set(), SimpleNamespace(again=lambda path: None)

        def process(driver, item, dt):
            if item.path in s.bad:
                raise OSError("bad")
            if item.path in s.changed:
                s.changed.remove(item.path)
                raise cli._Changed
            s.ran_.append((item.step, item.path))
        monkeypatch.setattr(cli, "_process", process)

        def give(*names):
            del s.ran_[:]
            s.process([cli.match(n, re.compile(r"s(\d+)[xy]?|\w+")) for n in names])
            return list(s.ran_)
        return s, give
    return go


def test_policy_all(steps):
    s, give = steps("all")
    assert give("s1", "s5") == [(1, "s1"), (5, "s5")] and s.skipped == 0


def test_policy_latest_is_the_last_one_that_can_be_processed(steps):
    s, give = steps("latest")
    assert [give("s1", "s2", "s3"), give("s4"), give()] == [[(3, "s3")], [(4, "s4")], []]
    assert (s.good, s.failed, s.skipped) == (2, 0, 2)
    s.bad = {"s9"}                                           # not none for that
    s.changed = {"s8"}
    assert give("s6", "s7", "s8", "s9") == [(7, "s7")] and (s.failed, s.skipped) == (1, 3)
    assert give("s8") == [(8, "s8")]
    assert give("s22", "s21", "s20") == [(22, "s22")]        # (those taken back come in the order of that)
    for names in (("s23x", "s23y"), ("s24y", "s24x")):       # (of one step: the last one by name)
        assert give(*names) == [(int(names[0][1:3]), max(names))]
    s.stop.by = "SIGTERM"
    assert give("s30", "s31", "s32") == []
    assert (s.failed, s.skipped) == (2, 9)                   # (one file less, not three)


def test_policy_every_n_counts_files(steps):
    """Not steps: a simulation may write only each hundredth."""
    s, give = steps("every:3")
    assert give("s100", "s200") + give("s300", "s400", "s500") + give("s600", "s700") == [
        (100, "s100"), (400, "s400"), (700, "s700")]
    assert (s.good, s.skipped) == (3, 4)
    s.changed = {"s1000"}                                    # one that is waited for again is counted once
    assert give("s800", "s900", "s1000", "s1100") == [] and give("s1000", "s1200") == [(1000, "s1000")]
    assert give("s1300") == [(1300, "s1300")]
    assert give("s1300", "s1400", "s1300") == [(1300, "s1300")]    # (written again: a file like any other)


def test_files_without_a_step_are_numbered_before_some_are_skipped(steps):
    """The number says which of the simulation's files it is; one that comes back has its number."""
    assert [steps("latest")[1]("a", "b", "c"), steps("every:2")[1]("a", "b", "c")] == [
        [(2, "c")], [(0, "a"), (2, "c")]]
    s, give = steps("all")
    s.changed = {"b"}
    assert [give("a", "b", "c"), give("d"), give("b"), give("b")] == [
        [(0, "a"), (2, "c")], [(3, "d")], [(1, "b")], [(4, "b")]]


@pytest.mark.parametrize("later", [["s1", "b"], ["b", "s1"]])
def test_a_number_that_a_name_has_by_then_is_not_given_back(steps, later):
    """Else the file that comes back would fail, and be lost."""
    s, give = steps("all")
    s.changed = {"b"}
    assert give("a", "b") == [(0, "a")]                      # (b was to be 1)
    assert sorted(give(*later)) == [(1, "s1"), (2, "b")] and s.failed == 0


def test_a_file_that_comes_back_does_not_set_the_numbers_back(steps):
    s, give = steps("all")
    s.changed = {"b"}
    assert [give("a", "b", "s20", "c"), give("b", "d")] == [[(0, "a"), (20, "s20"), (21, "c")], [(1, "b"), (22, "d")]]


def test_very_many_files_are_numbered(steps):
    """It took the square of their number."""
    s, _ = steps("all")
    start = time.process_time()
    s.process([cli.Item(f"f{n}") for n in range(120000)])
    assert s.ran_[-1] == (119999, "f119999") and time.process_time() - start < 12


@pytest.mark.parametrize("policy, ran", [("latest", ["s_9", "s_1", "s_8"]), ("every:2", ["s_9", "s_1", "s_2", "s_4"])])
def test_the_policy_is_for_the_watched_files(tmp_path, monkeypatch, capsys, policy, ran):
    """Those of --initial are named one by one."""
    seen = []
    for n in (1, 2, 3, 4, 8, 9):
        (tmp_path / f"s_{n}").touch()
    monkeypatch.setattr(cli, "Driver", lambda *_, **__: SimpleNamespace(finalize=lambda: None))
    monkeypatch.setattr(cli, "_process", lambda driver, item, dt: seen.append(os.path.basename(item.path)))
    assert cli.main(["-w", str(tmp_path), "-f", r"s_(\d+)", "--replay", "--policy", policy, "-s", "s.py",
                     "-i", str(tmp_path / "s_9"), str(tmp_path / "s_1")]) == 0
    assert seen == ran and f"done: processed {len(ran)}, failed 0, skipped {6 - len(ran)}\n" in capsys.readouterr().out


def test_the_times_reach_the_look(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "Driver", lambda *_, **__: SimpleNamespace(finalize=lambda: None))
    monkeypatch.setattr(cli, "Watch", lambda *_, settle, **__: seen.append(settle) or SimpleNamespace(skipped=[]))
    monkeypatch.setattr(cli, "follow", lambda *_, poll, drain, **__: seen.extend([poll, drain]) or {})
    cli.main(["-w", str(tmp_path), "--idle", "1", "--settle", "7", "--poll", "0.2", "-s", "s.py"])
    assert seen == [7, 0.2, 67]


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
    with pytest.raises(SystemExit, match="cannot list .*typo: No such file"):
        cli.main(["-w", str(tmp_path / "typo"), "--replay", "-s", "s.py"])


def test_a_file_that_cannot_be_looked_at_at_the_start_is_named(tmp_path, monkeypatch):
    from inshimtu2 import watch
    (tmp_path / "s_1.vti").write_text("")

    def fails(path, **_):
        raise OSError(5, "Input/output error", path)
    monkeypatch.setattr(watch, "identity", fails)
    with pytest.raises(SystemExit, match=r"--watch: cannot look at .*s_1\.vti: Input/output error"):
        cli.main(["-w", str(tmp_path), "--idle", "1", "-s", "s.py"])


def test_nothing_that_matches_is_an_error(tmp_path):
    (tmp_path / "s.py").write_text("")
    for more in ([], ["-i", "s.vti"]):            # a typing error, with --initial too
        with pytest.raises(SystemExit, match="nothing to process"):
            cli.main(["-w", str(tmp_path), "-f", "x", "--replay", "-s", str(tmp_path / "s.py"), *more])


@pytest.mark.parametrize("file, commands", [("run_inshimtu2.py", 1), ("inshimtu2/README.md", 4)])
def test_the_documented_commands_are_taken(file, commands):
    with open(os.path.join(ROOT, file), encoding="utf-8") as f:
        found = re.findall(r"^ *pvbatch --sym run_inshimtu2\.py((?:\\\n|.)*)", f.read(), re.M)
    assert len(found) == commands
    for c in found:
        cli.parse_args(shlex.split(c.replace("\\\n", " ").removesuffix("&")))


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


def run(tmp_path, *argv, extra="", script=SCRIPT, python=("pvpython",), scripts=("-s", "s.py")):
    (tmp_path / "s.py").write_text(script.replace("EXTRA", repr(extra)))
    # render without a display, as on a compute node
    env = {"VTK_DEFAULT_OPENGL_WINDOW": "vtkEGLRenderWindow", **os.environ}
    env.pop("DISPLAY", None)
    p = subprocess.run([pvpython_or_skip(python[0]), *python[1:], os.path.join(ROOT, "run_inshimtu2.py"), *scripts,
                        "--catalyst_lib", os.environ["INSHIMTU_CATALYST_LIB"], *map(str, argv)],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120, env=env)
    out = tmp_path / "out.jsonl"
    return p, [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []


def image(path, u, time=None, cells=None):
    import numpy as np
    from test_reader import grid, write
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    g = grid(u=np.full(24, float(u)))
    if time is not None:
        t = vtkDoubleArray()
        t.SetName("TimeValue")
        t.InsertNextValue(time)
        g.GetFieldData().AddArray(t)
    if cells:
        c = vtkDoubleArray()
        c.SetName(cells)
        c.SetNumberOfTuples(g.GetNumberOfCells())
        c.Fill(0)
        g.GetCellData().AddArray(c)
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


# -- following a directory ----------------------------------------------------
@pytest.fixture
def following(tmp_path):
    """start(*argv): a run that follows tmp_path/out, once it does so."""
    (tmp_path / "out").mkdir()
    (tmp_path / "s.py").write_text(SCRIPT.replace("EXTRA", "''").replace(
        "def catalyst_execute(info):", "def catalyst_execute(info):\n    print('script has', info.timestep)"))
    env = {k: v for k, v in os.environ.items() if k != "DISPLAY"}
    log, err, started = tmp_path / "log", tmp_path / "err", []

    def start(*argv):
        with open(log, "w") as o, open(err, "w") as e:
            p = subprocess.Popen([pvpython_or_skip("pvpython"), os.path.join(ROOT, "run_inshimtu2.py"), "-s", "s.py",
                                  "--catalyst_lib", os.environ["INSHIMTU_CATALYST_LIB"], "-w", "out", *map(str, argv)],
                                 cwd=tmp_path, stdin=subprocess.DEVNULL, stdout=o, stderr=e, env=env,
                                 start_new_session=True)
        started.append(p)

        def said(text):
            """Waits until the log has it: while the run goes on."""
            end = time.monotonic() + 40
            while text not in log.read_text():
                assert p.poll() is None and time.monotonic() < end, (text, log.read_text(), err.read_text())
                time.sleep(0.05)

        def ended():
            code = p.wait(timeout=40)
            out = tmp_path / "out.jsonl"
            lines = map(json.loads, out.read_text().splitlines() if out.exists() else [])
            return code, log.read_text(), err.read_text(), [(x["step"], x["u"]) for x in lines if "step" in x]
        said("following ")
        return said, ended
    yield start
    for p in started:
        if p.poll() is None:                                 # (with the process that it may have started)
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def send(tmp_path, number):
    """To the run, not to what was started: Kitware's pvpython starts another process, and does not pass it on."""
    pid = int((tmp_path / "ready").read_text())
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        assert pid > 1 and b"run_inshimtu2.py" in f.read()
    os.kill(pid, number)


@needs_catalyst
def test_a_simulation_is_followed_until_its_done_file_is_touched(tmp_path, following):
    out = tmp_path / "out"
    image(out / "s_1.vti", 1)                                # there before: not new
    image(tmp_path / "first.vti", 7)
    (tmp_path / "done").write_text("")
    os.utime(tmp_path / "done", (1, 1))
    image(out / "s_5.vti", 5)
    said, ended = following("-f", r"s_(\d+)\.vti", "--done", "done", "-i", "first.vti", "out/s_5.vti")
    said("step 5 <- ")
    image(out / "s_0.vti", 0)
    said(f"step 0 <- {out / 's_0.vti'}")                     # in the log at once, and
    assert "script has 0" in (tmp_path / "log").read_text()  # what a script prints, too
    image(out / "s_2.vti", 2)
    os.utime(tmp_path / "done")
    code, log, err, ran = ended()                            # the last file, too: the C++ version lost it
    assert (code, ran) == (0, [(0, 7), (5, 5), (0, 0), (2, 2)])
    assert "stopping: the done file" in log and "done: processed 4, failed 0" in log
    assert f"step 0 was {tmp_path / 'first.vti'}, whose name has no step" in err
    assert f"there already and not processed, unless written again (--replay is for those): {out / 's_1.vti'}\n" in err
    assert f"{tmp_path / 'done'} is there already: the run stops when it is touched" in err


@needs_catalyst
def test_a_file_that_is_written_again_is_processed_again(tmp_path, following):
    """As the same step and time: the scripts' filters, too, have to see the new data."""
    script = (tmp_path / "s.py").read_text()
    script = script.replace('registrationName="mainGrid")', 'registrationName="mainGrid")\n'
                            'c = Calculator(Input=p, Function="u*2", ResultArrayName="r")')
    (tmp_path / "s.py").write_text(script.replace("p.UpdatePipeline()", "c.UpdatePipeline()").replace(
        'u=p.PointData["u"]', 'u=c.PointData["r"]'))
    out = tmp_path / "out"
    (tmp_path / "link").symlink_to("out")
    image(out / "s_1.vti", 1)
    said, ended = following("-f", r"s_0*(\d+)\.vti", "--done", "done", "-i", "link/s_1.vti")
    said("step 1 <- ")
    image(out / "s_1.vti", 2)
    said(f"step 1 <- {out / 's_1.vti'} (written again)")
    image(out / "s_01.vti", 3)                               # (another file with that step is still refused)
    wait_for_err(tmp_path, "s_01.vti: ")
    os.utime(out / "s_1.vti")
    (tmp_path / "done").write_text("")
    code, log, err, ran = ended()
    assert (code, ran) == (1, [(1, 2), (1, 4), (1, 4)]) and "processed 3, failed 1" in log
    assert re.search(r"step 1 failed: .*s_01\.vti: .*s_1\.vti was step 1 already", err)


@needs_catalyst
@pytest.mark.parametrize("how", ["option", "config"])
def test_a_file_is_processed_once_its_marker_is_there(tmp_path, following, how):
    """And again for each new marker."""
    out, args = tmp_path / "out", ["--marker", "{path}.ok"]
    if how == "config":                                      # (the C++ version's: --files has to match the signals)
        (tmp_path / "c.json").write_text(json.dumps({"input": {"output_ready_signal": {
            "match_regex": r"(.*)\.ok", "replace_formatstr": "$1"}}}))
        args = ["-c", "c.json"]
    image(out / "s_0.vti", 0)                                # (there at the start)
    said, ended = following("--done", "done", "--verbosity", "debug", "--drain-timeout", 2,
                            "-f", r"s_(\d+)\.vti(?:\.ok)?", *args)
    image(out / "s_1.vti", 1)
    said("waiting for ")
    (out / "s_1.vti.ok").touch()
    said("step 1 <- ")
    image(out / "s_1.vti", 2)
    said("is that of the writing before")
    (out / "s_1.vti.ok").touch()
    said("(written again)")
    image(out / "s_2.vti", 3)
    (tmp_path / "done").write_text("")
    code, log, err, ran = ended()
    assert (code, ran) == (1, [(1, 1), (1, 2)]) and "processed 2, failed 1" in log
    assert re.search(r"not processed: .*s_2\.vti: it", err)
    assert f"unless written again or marked (--replay is for those): {out / 's_0.vti'}\n" in err


@pytest.fixture
def processed(tmp_path, monkeypatch):
    """processed(*argv): the exit status, and the (step, time, path in tmp_path) of each file; none is read.
    ``during``: called with each path, while it is processed."""
    def go(*argv, during=lambda path: None):
        seen = []

        def process(driver, item, dt):
            seen.append((item.step, item.time, os.path.relpath(item.path, tmp_path)))
            during(item.path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(cli, "Driver", lambda *_, **__: SimpleNamespace(finalize=lambda: None))
        monkeypatch.setattr(cli, "_process", process)
        monkeypatch.setattr("inshimtu2.watch.pieces", lambda path: [])
        return cli.main([*argv, "-s", "s.py"]), seen
    return go


def signals(tmp_path, regex, form, **more):
    (tmp_path / "c.json").write_text(json.dumps({"input": {
        "output_ready_signal": {"match_regex": regex, "replace_formatstr": form}, **more}}))
    return "-c", "c.json"


def test_a_signal_that_is_given_stands_for_its_file(tmp_path, processed):
    """As in the C++ version's input.initial_files."""
    c = signals(tmp_path, r"(.*/)(.*)\.ok", "$1data/$2", initial_files=["a.ok", "b"])
    assert processed(*c) == (0, [(0, None, "data/a"), (1, None, "b")])


def test_a_signal_that_is_given_tells_the_step_as_a_watched_one_does(tmp_path, processed):
    """It ran as step 0, with --dt at another time."""
    c = signals(tmp_path, r"(.*/)step_.*\.ok", "$1latest.vti")
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "step_20.ok").touch()
    (tmp_path / "latest.vti").touch()
    files = "-w", "w", "--replay", "-f", r"step_(\d+)(?:_t(?P<time>\d+))?\.ok"
    assert processed(*c, *files, "-i", "step_10.ok", "x")[1] == [
        (10, None, "latest.vti"), (11, None, "x"), (20, None, "w/latest.vti")]
    # (more than one for a file: once, with the last)
    assert processed(*c, *files, "-i", "step_9_t3.ok", "step_10_t5.ok")[1] == [
        (10, 5, "latest.vti"), (20, None, "w/latest.vti")]


def test_a_file_at_the_new_place_of_a_link_is_another_one(tmp_path, processed):
    """While --initial is processed, a link to its directory is moved."""
    for d in "AB":
        (tmp_path / d).mkdir()
        (tmp_path / d / "s_1").touch()
    link = tmp_path / "link"

    def move(path):
        link.unlink()
        link.symlink_to("B")
    for args, code in ((["-w", "B", "--replay"], 1), (["-w", "B", "--replay", "--marker", "{path}.ok"], 1)):
        link.unlink(missing_ok=True)
        link.symlink_to("A")
        assert processed("-i", "link/s_1", "-f", r"s_(\d+)", *args, during=move) == (code, [(1, None, "link/s_1")])


@pytest.mark.parametrize("then, good", [("B/s_1", 1), ("A/s_1", 2), ("link/s_1", 2)])
def test_a_step_is_written_again_only_by_the_same_file(steps, tmp_path, then, good):
    """The one in the directory to which a link led, or the one at the same path, but not that at its new place."""
    s, _ = steps("all")
    for d in "AB":
        (tmp_path / d).mkdir()
    link = tmp_path / "link"
    for name, to in (("link/s_1", "A"), (then, "B")):
        link.unlink(missing_ok=True)
        link.symlink_to(to)
        s.process([cli.match(str(tmp_path / name), re.compile(r"s_(\d+)"))])
    assert (s.good, s.failed) == (good, 2 - good)


def test_replay_needs_the_markers_too(tmp_path, monkeypatch, capsys):
    """A file of --initial does not."""
    seen = []
    for name in ("a", "a.ok", "b", "c", "d", "d.ok"):
        (tmp_path / name).touch()
    monkeypatch.setattr(cli, "Driver", lambda *_, **__: SimpleNamespace(finalize=lambda: None))
    monkeypatch.setattr(cli, "_process", lambda driver, item, dt: seen.append(os.path.basename(item.path)))
    monkeypatch.setattr("inshimtu2.watch.pieces", lambda path: [])
    assert cli.main(["-w", str(tmp_path), "--replay", "--marker", "{path}.ok", "-s", "s.py",
                     "-i", str(tmp_path / "c")]) == 1
    out, err = capsys.readouterr()
    assert seen == ["c", "a", "d"] and "processed 3, failed 1" in out
    assert f"not processed: {tmp_path / 'b'}: its marker {tmp_path / 'b.ok'} is not there" in err


@needs_catalyst
def test_one_file_written_again_for_each_step_is_numbered(tmp_path, following):
    said, ended = following("-f", r"latest\.vti", "--done", "done")
    for n in (5, 6):
        os.replace(image(tmp_path / "new.vti", n), tmp_path / "out" / "latest.vti")
        said(f"step {n - 5} <- ")
    (tmp_path / "done").write_text("")
    code, _, err, ran = ended()
    assert (code, ran, err.count("inshimtu2: ")) == (0, [(0, 5), (1, 6)], 0)


@needs_catalyst
def test_a_run_that_finds_no_new_file_fails(tmp_path, following):
    """A wrong pattern, say: that is no success."""
    for n in (1, 2, 10):
        image(tmp_path / "out" / f"s_{n}.vti", n)
    said, ended = following("-f", r"s_(\d+)\.vti", "--done", "done")
    image(tmp_path / "out" / "other.vti", 3)
    (tmp_path / "done").write_text("")
    code, log, err, ran = ended()
    assert (code, ran) == (1, []) and "s_1.vti to " in err and "s_10.vti, 3 files" in err
    assert f"no new file in {tmp_path / 'out'} that matches 's_" in err


@needs_catalyst
def test_a_file_that_goes_away_before_it_is_whole_is_named(tmp_path, following):
    said, ended = following("-f", r"s_(\d+)\.vti", "--done", "done", "--verbosity", "debug")
    (tmp_path / "out" / "s_1.vti").write_text("<VTKFile ")
    said("waiting for ")
    os.unlink(tmp_path / "out" / "s_1.vti")
    end = time.monotonic() + 40
    while "went away" not in (tmp_path / "err").read_text() and time.monotonic() < end:
        time.sleep(0.05)
    (tmp_path / "done").write_text("")
    code, _, err, ran = ended()
    assert (code, ran) == (1, []) and err.count("s_1.vti was there, and went away before it was whole") == 1
    assert "that matches 's_" in err                         # (nothing at all was processed)


@pytest.fixture
def queued(tmp_path, following):
    """A run whose script has step 1 for 3 seconds, while s_2.vti waits for its turn."""
    script = (tmp_path / "s.py").read_text()
    (tmp_path / "s.py").write_text(script.replace("    write(step", "    import time; time.sleep(3)\n    write(step"))
    for n in (1, 2):
        image(tmp_path / f"s_{n}.vti", n)
    said, ended = following("-f", "s_[12].vti", "--done", "done", "--drain-timeout", 5)          # (steps are counted)
    os.link(tmp_path / "s_2.vti", tmp_path / "out" / "s_2.vti")        # (both found in one look)
    os.link(tmp_path / "s_1.vti", tmp_path / "out" / "s_1.vti")
    said("script has 0")
    return tmp_path / "out" / "s_2.vti", ended


def wait_for_err(tmp_path, what):
    end = time.monotonic() + 40
    while what not in (tmp_path / "err").read_text() and time.monotonic() < end:
        time.sleep(0.05)


@needs_catalyst
def test_a_file_that_changes_and_is_deleted_before_its_turn_fails_the_run(tmp_path, queued):
    """It was there whole, and nobody has seen it: that is no success."""
    f, ended = queued
    os.utime(f, (5, 5))
    wait_for_err(tmp_path, "s_2.vti has changed since")
    f.unlink()
    wait_for_err(tmp_path, "s_2.vti went away before its turn came (it is processed if it comes back)")
    (tmp_path / "done").write_text("")
    code, _, err, ran = ended()
    assert (code, ran) == (1, [(0, 1)]) and f"not processed: {f}: it was deleted before its turn came" in err


@needs_catalyst
def test_a_file_that_is_replaced_while_it_waits_for_its_turn_is_processed(tmp_path, queued):
    f, ended = queued
    f.unlink()                                               # (not in one step, as mv does it)
    wait_for_err(tmp_path, "s_2.vti went away since it was found to be whole")
    image(f, 7)
    (tmp_path / "done").write_text("")
    code, _, err, ran = ended()
    assert (code, ran) == (0, [(0, 1), (1, 7)]), err


@needs_catalyst
def test_a_file_that_changes_while_it_waits_for_its_turn_is_waited_for_again(tmp_path, queued):
    f, ended = queued
    os.utime(f, (5, 5))
    (tmp_path / "done").write_text("")
    code, _, err, ran = ended()
    assert (code, ran) == (0, [(0, 1), (1, 2)]) and "s_2.vti has changed since it was found to be whole" in err


@needs_catalyst
def test_a_file_that_is_cut_when_its_turn_comes_is_waited_for_again(tmp_path, monkeypatch):
    """Reading it fails: that is not its last word."""
    f, again = str(image(tmp_path / "s_1.vti", 1)), []
    item = cli.Item(f, 1, found={f: cli.identity(f)})
    steps = cli._Steps(None, None, cli.Stop())
    steps.watch = type("W", (), {"again": again.append})
    os.truncate(f, 300)
    steps.process([item])
    assert (again, steps.good, steps.failed) == ([f], 0, 0)
    os.unlink(f)                                             # (it may be about to be replaced)
    steps.process([item])
    assert (again, steps.failed) == ([f, f], 0)
    image(tmp_path / "s_1.vti", 1)
    os.utime(f, (5, 5))

    def broken(path):
        raise RuntimeError("the reader's own")
    with monkeypatch.context() as m:                         # (another error is not hidden)
        m.setattr(cli, "read", broken)
        with pytest.raises(RuntimeError, match="the reader's own"):
            steps.process([item])
    os.truncate(f, 300)
    item.found = {}                                          # (a file of --initial: there is no other look)
    steps.process([item])
    assert (len(again), steps.failed) == (2, 1)


def test_what_a_terminal_would_obey_is_escaped(tmp_path, capsys, monkeypatch):
    cli._say("a\x1b]0;b\x07\nc\udcff \u00e9")
    assert capsys.readouterr().out == "inshimtu2: a\\x1b]0;b\\x07\\nc\\udcff \u00e9\n"
    monkeypatch.setattr(cli.sys, "argv", ["x", "-w", str(tmp_path / "\x1b]0;b"), "--replay", "-s", "s.py"])
    monkeypatch.setattr(cli.sys, "excepthook", None)
    with pytest.raises(cli._Failed):
        cli.launch()
    assert "\\x1b]0;b" in (err := capsys.readouterr().err) and "\x1b" not in err


@needs_catalyst
def test_a_file_given_by_two_paths_is_run_once(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "link").symlink_to("d")
    image(tmp_path / "d" / "s_1.vti", 1)
    (tmp_path / "d" / "s_2.vti").symlink_to("s_1.vti")       # (another name is another step)
    p, out = run(tmp_path, "-w", "d", "--replay", "-i", "link/s_1.vti", "-f", r"s_(\d+)\.vti")
    assert p.returncode == 0 and [x["step"] for x in out if "step" in x] == [1, 2]


@needs_catalyst
def test_a_simulation_is_followed_until_its_process_has_ended(tmp_path, following):
    with subprocess.Popen(["cat"], stdin=subprocess.PIPE) as simulation:
        said, ended = following("-f", r"s_(\d+)\.vti", "--pid", simulation.pid)
        image(tmp_path / "out" / "s_3.vti", 3)
        said("step 3 <- ")
        image(tmp_path / "out" / "s_4.vti", 4)
        simulation.stdin.close()
        code, log, _, ran = ended()
    assert (code, ran) == (0, [(3, 3), (4, 4)]) and f"stopping: process {simulation.pid} has ended" in log


@needs_catalyst
def test_a_signal_ends_the_run_after_the_step(tmp_path, following):
    """Catalyst is finalized, and what was not processed is named."""
    for n in (1, 2, 3):
        image(tmp_path / f"s_{n}.vti", n)
    script = (tmp_path / "s.py").read_text()
    (tmp_path / "s.py").write_text(script.replace("    write(step", "    import time; time.sleep(2)\n    write(step"))
    said, ended = following("-f", r"s_(\d+)\.vti", "--idle", 1000, "--ready-file", "ready",
                            "-i", "s_1.vti", "s_2.vti", "s_3.vti")
    said("script has 1")
    send(tmp_path, signal.SIGTERM)
    code, log, err, ran = ended()
    assert (code, ran) == (1, [(1, 1)]) and "step 1 <- " in log and "stopping: signal SIGTERM" in log
    assert f"not processed after signal SIGTERM: {tmp_path / 's_2.vti'} and 1 more" in err
    assert "processed 1, failed 2" in log and "finalized" in (tmp_path / "out.jsonl").read_text()


@needs_catalyst
def test_a_signal_with_nothing_left_to_do_is_a_good_end(tmp_path, following):
    said, ended = following("-f", r"s_(\d+)\.vti", "--done", "done", "--ready-file", "ready")
    image(tmp_path / "out" / "s_1.vti", 1)
    said("step 1 <- ")
    send(tmp_path, signal.SIGINT)
    code, log, _, ran = ended()
    assert (code, ran) == (0, [(1, 1)]) and "stopping: signal SIGINT" in log


@needs_catalyst
def test_the_ready_file_and_the_pause(tmp_path, following):
    image(tmp_path / "first.vti", 7)
    said, ended = following("--idle", 1000, "--ready-file", "ready", "--pause", 1000, "-i", "first.vti")
    said("connect ParaView now: the first step comes in 1000 s")
    send(tmp_path, signal.SIGTERM)                           # it ends the pause
    code, _, err, ran = ended()
    assert (code, ran) == (1, []) and "not processed after signal SIGTERM: " in err


def test_a_done_file_written_while_the_run_starts_is_new(tmp_path, monkeypatch):
    """Else the run would wait for ever."""
    done, seen, Watch = tmp_path / "done", [], cli.Watch

    def slow(*a, **k):
        done.touch()
        return Watch(*a, **k)
    monkeypatch.setattr(cli, "Watch", slow)
    monkeypatch.setattr(cli, "Driver", lambda *_, **__: SimpleNamespace(finalize=lambda: None))
    monkeypatch.setattr(cli, "follow", lambda w, ending, *_, **__: seen.append(ending.reason(w)) or {})
    (tmp_path / "out").mkdir()
    cli.main(["-w", str(tmp_path / "out"), "--done", str(done), "-s", "s.py"])
    assert seen == [f"the done file {done} was written"]


@needs_catalyst
def test_a_ready_file_from_an_earlier_run_is_refused(tmp_path):
    """The simulation would start too early."""
    (tmp_path / "ready").write_text("old")
    (tmp_path / "out").mkdir()
    p, _ = run(tmp_path, "-w", "out", "--done", "d", "--ready-file", "ready")
    assert p.returncode == 1 and "ready is there already" in p.stderr and (tmp_path / "ready").read_text() == "old"
    (tmp_path / "ready").unlink()
    (tmp_path / "ready").symlink_to("nowhere")
    p, _ = run(tmp_path, "-w", "out", "--done", "d", "--ready-file", "ready")
    assert p.returncode == 1 and "ready is there already" in p.stderr


@needs_catalyst
def test_no_ready_file_if_the_run_does_not_start(tmp_path, monkeypatch):
    """Else the simulation runs with nobody watching."""
    (tmp_path / "out").mkdir()
    ready = tmp_path / "ready"
    argv = ["-w", str(tmp_path / "out"), "--done", str(tmp_path / "d"), "--ready-file", str(ready), "-s", "no_such.py"]
    p, _ = run(tmp_path, *argv)
    assert p.returncode == 1 and "no such script" in p.stderr and not ready.exists()

    class Driver:                                            # a signal comes while Catalyst starts
        def __init__(self, *_, **__):
            signal.raise_signal(signal.SIGTERM)

        def finalize(self):
            pass
    monkeypatch.setattr(cli, "Driver", Driver)
    assert cli.main(argv) == 1 and not ready.exists()


@pytest.mark.parametrize("fails", [None, "no links", "made all the same"])
def test_the_ready_file_is_there_once_it_is_written_and_replaces_no_other(tmp_path, monkeypatch, fails):
    ready, link, seen = tmp_path / "ready", os.link, []

    def linked(new, path):
        seen.append((open(new).read(), os.path.lexists(path)))
        if fails == "no links":
            raise OSError(1, "Operation not permitted")
        link(new, path)
        if fails:                                            # (NFS, if the first answer is lost)
            raise FileExistsError(17, "File exists")
    monkeypatch.setattr(os, "link", linked)
    cli._announce(str(ready))
    assert seen == [(f"{os.getpid()}\n", False)] and ready.read_text() == seen[0][0]
    assert os.listdir(tmp_path) == ["ready"]
    monkeypatch.setattr(os.path, "lexists", lambda _: False)
    for other in (lambda: ready.write_text("another"), lambda: ready.unlink() or ready.symlink_to("nowhere")):
        other()                                              # (made by another run since this one looked)
        was = os.lstat(ready)
        with pytest.raises(cli.SetupError, match="cannot create .*ready: "):
            cli._announce(str(ready))
        assert os.path.samestat(os.lstat(ready), was) and os.listdir(tmp_path) == ["ready"]


def test_a_left_over_of_the_ready_file_is_named(tmp_path):
    """In a container each run may have the same number."""
    (tmp_path / f"ready.{os.getpid()}").touch()
    with pytest.raises(cli.SetupError, match=f"cannot create .*ready.{os.getpid()}: File exists"):
        cli._announce(str(tmp_path / "ready"))


def test_no_ready_file_and_no_look_at_it_is_an_error(tmp_path, monkeypatch):
    """Else the job script waits for it for ever."""
    def gone(new, _):
        os.unlink(new)
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(os, "link", gone)
    with pytest.raises(cli.SetupError, match="cannot create .*ready: Input/output error"):
        cli._announce(str(tmp_path / "ready"))


@pytest.mark.parametrize("links", [True, False])
@pytest.mark.parametrize("when", ["write", "close"])         # (a network file system may say so at the end only)
def test_a_ready_file_that_cannot_be_written_is_not_left_there(tmp_path, monkeypatch, when, links):
    def fails(*_):
        raise OSError(28, "No space left on device")
    Full = type("Full", (io.StringIO,), {when: fails})
    ready, opened = str(tmp_path / "ready"), []

    def full(path, mode):
        opened.append(path)
        f = open(path, mode)
        if path != ready and not links:                      # (the first one can still be written)
            return f
        f.close()
        return Full()

    def none(*_):
        raise OSError(95, "Operation not supported")
    if not links:
        monkeypatch.setattr(os, "link", none)
    monkeypatch.setattr(cli, "open", full, raising=False)
    with pytest.raises(cli.SetupError, match="cannot create .*ready.*: No space left"):
        cli._announce(ready)
    assert os.listdir(tmp_path) == [] and (ready in opened) == (not links)       # (or the simulation would start)


@needs_catalyst
@pytest.mark.parametrize("argv, out, err", [
    ([], ["step 1 <-", "done: "], ["failed: "]), (["--quiet"], [], ["failed: "]),
    (["--verbosity", "info"], ["step 1 <-", "step 1: vtkImageData, 24 points, arrays u, rho; time 1234567.5; read in ",
                              "done: "], ["failed: "]),
    (["--verbosity", "error"], [], ["failed: "]), (["--verbosity", "fatal"], [], [])])
def test_how_much_is_said(tmp_path, argv, out, err):
    image(tmp_path / "s_1.vti", 1, time=1234567.5, cells="rho")
    p, _ = run(tmp_path, "-i", "s_1.vti", "gone.vti", "-f", r"s_(\d+)\.vti", "-w", ".", "--replay", *argv)
    assert p.returncode == 1
    for text, wanted in ((p.stdout, out), (p.stderr, err)):
        lines = [x for x in text.splitlines() if x.startswith("inshimtu2: ")]
        assert len(lines) == len(wanted) and all(w in x for w, x in zip(wanted, lines)), lines


LAUNCH = """
import sys, time
sys.path.insert(0, ROOT)
from inshimtu2 import cli
def main(after):
    print("first \\udcff")                 # (what a script prints)
    time.sleep(SECONDS)
    for n in range(3):
        print(n, "x" * 9000)
        cli._say("last")
    return 0
cli.main = main
cli.launch()
"""


def test_a_signal_after_the_end_changes_nothing(tmp_path):
    (tmp_path / "l.py").write_text(LAUNCH.replace("ROOT", repr(ROOT)).replace("SECONDS", "0").replace(
        "    return 0", "    with cli.Stop(after):\n        pass\n    import signal\n"
        "    signal.raise_signal(signal.SIGTERM)\n    signal.raise_signal(signal.SIGINT)\n    return 0"))
    p = subprocess.run([pvpython_or_skip("pvpython"), str(tmp_path / "l.py")], stdin=subprocess.DEVNULL, timeout=60)
    assert p.returncode == 0


@pytest.mark.parametrize("python", [("pvpython",), ("pvbatch", "--sym")])
def test_what_is_printed_is_in_the_log_at_once(tmp_path, python):
    """ParaView's own sys.stdout kept it to the end."""
    (tmp_path / "l.py").write_text(LAUNCH.replace("ROOT", repr(ROOT)).replace("SECONDS", "5"))
    with open(tmp_path / "log", "w") as log:
        p = subprocess.Popen([pvpython_or_skip(python[0]), *python[1:], str(tmp_path / "l.py")], stdout=log,
                             stdin=subprocess.DEVNULL)
    while not (said := (tmp_path / "log").read_text()):
        assert p.poll() is None
        time.sleep(0.05)
    assert said == "first \\udcff\n"                        # (and not what comes 5 s later)
    assert p.wait(timeout=60) == 0 and (tmp_path / "log").read_text().count("last") == 3


@pytest.mark.parametrize("reader", ["full disk", "gone"])
def test_a_log_that_cannot_be_written_does_not_end_the_run(tmp_path, reader):
    (tmp_path / "l.py").write_text(LAUNCH.replace("ROOT", repr(ROOT)).replace("SECONDS", "0"))
    if reader == "gone":
        r, w = os.pipe()
        os.close(r)
    else:
        w = os.open("/dev/full", os.O_WRONLY)
    p = subprocess.run([pvpython_or_skip("pvpython"), str(tmp_path / "l.py")], stdout=w, stderr=subprocess.PIPE,
                       stdin=subprocess.DEVNULL, text=True, timeout=60)
    os.close(w)
    assert p.returncode == 0 and p.stderr.count("standard output cannot be written") == 1, p.stderr


@needs_catalyst
def test_a_file_that_is_never_whole_fails(tmp_path, following):
    _, ended = following("-f", r"s_(\d+)\.vti", "--idle", 5, "--drain-timeout", 2)
    image(tmp_path / "whole.vti", 2)
    data = (tmp_path / "whole.vti").read_bytes()
    (tmp_path / "out" / "s_1.vti").write_bytes(data[:300])
    os.rename(tmp_path / "whole.vti", tmp_path / "out" / "s_2.vti")
    code, log, err, ran = ended()
    assert (code, ran) == (1, [(2, 2)]) and "processed 1, failed 1" in log
    assert "s_1.vti: it does not end with </VTKFile>" in err
