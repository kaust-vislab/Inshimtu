"""The C++ version's configuration files."""
import glob
import json
import os

import pytest

from conftest import ROOT, needs_catalyst
from inshimtu2 import cli

CONFIGS = sorted(glob.glob(os.path.join(ROOT, "testing", "configs", "*.json")))


def parse(tmp_path, content, *argv):
    f = tmp_path / "c.json"
    f.write_text(content if isinstance(content, str) else json.dumps(content))
    return cli.parse_args(["--config", str(f), *map(str, argv)])


def refused(capsys, tmp_path, content, *argv):
    with pytest.raises(SystemExit) as e:
        parse(tmp_path, content, *argv)
    assert e.value.code == 2
    return capsys.readouterr().err


ALL = {"input": {"watch": {"directory_path": "out", "files_regex": r"s_(\d+)\.vti"}, "initial_files": ["a", "b"]},
       "pipeline": {"scripts": ["p.py"], "variables": ["u,v", "w"]},
       "control": {"catalyst_lib": "/pv", "done_watchfile": "../end", "initial_connection_wait_secs": 10,
                   "catalyst_inporter_nodes": ["0"], "delete_processed_input_files": False}}


def test_each_key_is_its_option(tmp_path, monkeypatch):
    """Paths count from where the run is started, not from where the file is."""
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path / "run")
    a = parse(tmp_path, ALL)
    here = str(tmp_path / "run")
    assert (a.watch, a.files.pattern, a.initial) == (f"{here}/out", r"s_(\d+)\.vti", [f"{here}/a", f"{here}/b"])
    assert (a.scripts, a.variables, a.catalyst_lib) == (["p.py"], ["u,v", "w"], "/pv")
    assert (a.done, a.pause) == (str(tmp_path / "end"), 10)


def test_an_option_replaces_the_key(tmp_path, monkeypatch):
    """A list as a whole."""
    monkeypatch.chdir(tmp_path)
    a = parse(tmp_path, ALL, "-w", "w", "-f", "x", "-i", "i", "-s", "s.py", "--variables", "r", "-d", "d", "-p", 0,
              "--catalyst_lib", "/l")
    here = str(tmp_path)
    assert (a.watch, a.files.pattern, a.initial, a.done) == (f"{here}/w", "x", [f"{here}/i"], f"{here}/d")
    assert (a.scripts, a.variables, a.catalyst_lib, a.pause) == (["s.py"], ["r"], "/l", 0)
    assert parse(tmp_path, ALL, "--replay").done is None     # (its done file is for following)
    a = parse(tmp_path, ALL, "--files=", "--catalyst_lib=", "--done=", "--watch=")
    assert (a.watch, a.files.pattern, a.catalyst_lib) == (f"{here}/out", r"s_(\d+)\.vti", "/pv") and a.done


@pytest.mark.parametrize("file", CONFIGS, ids=os.path.basename)
def test_the_examples_are_taken(file, capsys):
    a = cli.parse_args(["-c", file])
    assert a.scripts and a.variables and capsys.readouterr().err == ""
    assert bool(a.watch and a.done) == ("watchDir" in file) != bool(a.initial)


def test_there_are_examples():
    assert len(CONFIGS) == 6


def test_what_the_cpp_versions_parser_takes(tmp_path):
    """Numbers as text; an empty value is none; a mark before the text that says it is UTF-8."""
    a = parse(tmp_path, {"input": {"initial_files": ["a"], "watch": {"directory_path": ""}},
                         "control": {"initial_connection_wait_secs": "3", "delete_processed_input_files": "false",
                                     "done_watchfile": "", "catalyst_lib": None}}, "-s", "p.py")
    assert (a.pause, a.watch, a.done, a.catalyst_lib) == (3, None, None, None)
    for off in (0, "0", False):
        parse(tmp_path, {"control": {"delete_processed_input_files": off}}, "-s", "p.py", "-i", "x")
    assert parse(tmp_path, '\ufeff{"input": {"initial_files": ["b"]}}', "-s", "p.py").initial[0].endswith("b")


def test_a_key_that_is_not_known_is_named_before_what_is_missing(tmp_path, capsys):
    content = {"pipeline": {"script": ["p.py"]}, "pipelines_off": [1], "input.initial_files": ["x"]}
    err = refused(capsys, tmp_path, content)
    for key in ("pipeline.script", "pipelines_off", r"input\.initial_files"):
        assert f"{key} is not known, so it has no effect" in err
    assert err.index("not known") < err.index("--scripts is required")
    assert "not known" not in refused(capsys, tmp_path, content, "--verbosity", "error")


@pytest.mark.parametrize("content, why", [
    ("{", "is not JSON: .*line 1"), ("[1]", "does not hold a JSON object"), ("[" * 100000, "is not JSON"),
    ({"pipeline": {"scripts": "p.py"}}, "pipeline.scripts must be a list of texts"),
    ({"pipeline": {"scripts": ["p.py", 1]}}, "pipeline.scripts must be a list of texts"),
    ({"input": {"watch": {"files_regex": ["x"]}}}, "files_regex must be a text"),
    ({"control": {"initial_connection_wait_secs": "soon"}}, "wait_secs must be a number"),
    ({"control": {"initial_connection_wait_secs": 10 ** 400}}, "wait_secs must be a number"),
    ({"control": {"initial_connection_wait_secs": {"a": 1}}}, "wait_secs must be a number"),
    ({"control": {"done_watchfile": {"0": "a"}}}, "done_watchfile must be a text"),
    ({"control": {"done_watchfile": 0}}, "done_watchfile must be a text"),
    ({"control": {"done_watchfile": "false\0"}}, "done_watchfile must be a text"),
    ({"input": {"watch": {"directory_path": "a\ud800b"}}}, "directory_path must be a text"),
    ({"pipeline": {"scripts": [""]}}, "pipeline.scripts must be a list of texts"),
    ({"pipeline": "p.py"}, "pipeline must be an object"), ({"input": {"watch": ["a"]}}, "input.watch must be an obj"),
    ('{"input": {"initial_files": ["a"], "initial_files": ["b"]}}', "c.json: initial_files is there twice"),
    ('{"input": {"initial_files": ["a"]}, "input": {}}', "c.json: input is there twice"),
    ({"control": {"initial_connection_wait_secs": True}}, "wait_secs must be a number"),
    ({"control": {"delete_processed_input_files": True}}, "delete_processed_input_files is not supported yet"),
    ({"pipelines": [{"name": "x"}]}, "pipelines is not supported yet"),
    ({"input": {"output_ready_signal": {"match_regex": "x"}}}, "must have both match_regex and replace_formatstr"),
    ({"input": {"output_ready_signal": {"match_regex": "(", "replace_formatstr": "$1"}}}, "output_ready_signal: "),
    ({"input": {"output_ready_signal": {"match_regex": "x", "replace_formatstr": "$x"}}}, "are supported"),
    ({"pipeline": {"commands": [{"cmd": "ls"}]}}, "pipeline.commands is not supported yet")])
def test_what_is_wrong_is_said(tmp_path, capsys, content, why):
    import re
    assert re.search(why, refused(capsys, tmp_path, content, "-i", "x", "-s", "p.py"))


def test_a_file_that_is_not_there(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.parse_args(["-c", str(tmp_path / "typo.json")])
    assert "cannot read" in capsys.readouterr().err


@needs_catalyst
def test_a_run_with_a_file_only(tmp_path):
    from test_cli import SCRIPT, image, run
    image(tmp_path / "s_1.vti", 4)
    (tmp_path / "c.json").write_text(json.dumps(
        {"input": {"initial_files": ["s_1.vti"], "wacth": {"x": 1}},
         "pipeline": {"scripts": ["s.py"], "variables": ["u"]}}))
    p, out = run(tmp_path, "--config", "c.json", script=SCRIPT, scripts=())
    assert p.returncode == 0 and out[0]["u"] == 4 and "--variable-0=u" in out[0]["args"]
    assert "input.wacth is not known, so it has no effect" in p.stderr
