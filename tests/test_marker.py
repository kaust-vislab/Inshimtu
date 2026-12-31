"""Markers: which file says that another one is whole, and when it does."""
import os
import re
import time

import pytest

from conftest import needs_vtk
from inshimtu2 import watch
from inshimtu2.marker import Signals, Template
from inshimtu2.watch import Watch, marked, match

STEP = re.compile(r"s_(\d+)\..*")


def split(markers, *paths, pattern=STEP):
    files, of = markers.split([match(p, pattern) for p in paths], pattern)
    return [(f.path, f.step) for f in files], {f: m[0] if len(m) == 1 else m or None for f, m in of.items()}


@pytest.mark.parametrize("text, marker", [
    ("{path}.done", "/o/s_7.vti.done"), ("{dir}/ok/{stem}", "/o/ok/s_7"), ("{dir}/done.{step:04d}", "/o/done.0007"),
    ("ok/{stem}.ok", "/start/ok/s_7.ok"), ("../{step}", "/start/../7"), ("{path}{{}}", "/o/s_7.vti{}")])
def test_the_markers_path(monkeypatch, tmp_path, text, marker):
    monkeypatch.setattr(os, "getcwd", lambda: "/start")
    t = Template(text)
    monkeypatch.setattr(os, "getcwd", lambda: "/a/script/went/here")
    assert split(t, "/o/s_7.vti") == ([("/o/s_7.vti", 7)], {"/o/s_7.vti": marker})


@pytest.mark.parametrize("text", ["done", "{dir}/done", "{dir}.done", "x{dir}_ok/y", "{path}", "{dir}/{stem}.x",
                                  "{name}", "{}", "{path", "{step:x!}", "{path.nothing}", "", "{path.__init__}",
                                  "{path[3]}", "{stem:.3}", "{path!r}", "{step:c}", "{step:99999d}", "}"])
def test_a_pattern_that_gives_no_marker_is_refused(text):
    """One for all files of a directory would have each of them processed again whenever it is written."""
    with pytest.raises(ValueError, match="no such pattern|a marker of its own"):
        Template(text)


def test_a_file_that_would_be_its_own_marker_is_waited_for():
    """Else no file would be processed, and none named."""
    for m in (Template("{dir}/{stem}.vti"), Signals(re.compile("(.*)"), "$1")):
        assert split(m, "/o/s_1.vti") == ([("/o/s_1.vti", 1)], {"/o/s_1.vti": None})


def test_one_marker_for_more_than_one_step_is_said_once():
    """Whenever it is written, all their files would be processed again."""
    said = []
    m = Template("{dir}/{stem}.ok", said.append)
    split(m, "/o/s_1.vti", "/o/s_1.vtr", "/o/s_2.vti")       # (two files of one step: it may be meant so)
    assert said == []
    for _ in range(2):
        split(m, "/o/s.1", "/o/s.2", pattern=re.compile(r"s\.(\d+)"))
    assert len(said) == 1 and "/o/s.ok is the marker of more than one file or step" in said[0]


def test_one_marker_for_files_without_a_step_is_said():
    """Each of them is a step of its own."""
    said = []
    m = Template("{dir}/{stem}.ok", said.append)
    split(m, "/o/a.vti", "/o/a.ok", "/o/b.vti", "/o/b.ok", pattern=re.compile(".*"))
    assert said == []
    split(m, "/o/wrfout.0000", "/o/wrfout.0001", "/o/wrfout.ok", pattern=re.compile(".*"))
    assert len(said) == 1 and "/o/wrfout.ok is the marker of more than one file or step" in said[0]


@pytest.mark.parametrize("of", ["signals", "template"])
def test_a_link_that_is_moved_later(tmp_path, of):
    """To the directory of the next phase: the file there was not looked at, but the old one once more."""
    for d in ("r1", "r2", "out"):
        (tmp_path / d).mkdir()
    link, out = tmp_path / "current", str(tmp_path / "out")
    m, there = ((Signals(re.compile(r"(.*)/out/(.*)\.ok"), "$1/current/$2"), [f"{out}/a.ok"]) if of == "signals"
                else (Template(f"{link}/{{stem}}.ok"), [f"{out}/a.vti"]))
    for d in ("r1", "r2", "out"):
        link.unlink(missing_ok=True)
        link.symlink_to(d)
        files, markers = m.split([match(p, re.compile(".*")) for p in there], re.compile(".*"))
        where = out if d == "out" else link   # (in the directory that is listed: as it is listed)
        if of == "signals":
            assert [i.path for i in files] == [f"{where}/a"]
        else:
            assert markers == {there[0]: (f"{where}/a.ok",)}


@needs_vtk
def test_a_marker_without_an_end_of_its_own_whose_directory_is_a_link_that_is_moved(tmp_path):
    """To the directory that is followed: then the marker of a temporary file has the name of the file itself."""
    out, link = tmp_path / "out", tmp_path / "current"
    for d in ("out", "before"):
        (tmp_path / d).mkdir()
    link.symlink_to("before")
    w = Watch(str(out), re.compile(".*"), markers=Template(f"{link}/{{stem}}"), clock=lambda: 0)
    link.unlink()
    link.symlink_to("out")
    write(out / "s_1.vtk.tmp")
    write(out / "s_1.vtk")
    w.scan()
    os.unlink(out / "s_1.vtk.tmp")
    write(out / "s_1")
    assert [os.path.basename(i.path) for i in w.scan()] == ["s_1.vtk"]


def test_very_many_files_and_markers():
    """At each look: it was the square of their number."""
    paths = [f"/o/s_{n}.vti{end}" for n in range(20000) for end in ("", ".ok")]
    start = time.process_time()
    files, _ = split(Template("{path}.ok"), *paths)
    assert len(files) == 20000 and time.process_time() - start < 12


@needs_vtk
def test_very_many_files_found_in_one_look(monkeypatch):
    """The set of the markers was copied for each of them."""
    paths = []
    monkeypatch.setattr(watch, "there", lambda *_: [match(p, re.compile(".*")) for p in paths])
    monkeypatch.setattr(watch, "identity", lambda *_, **__: (1, 2, 3, 4))
    monkeypatch.setattr(watch, "pieces", lambda path: [])
    monkeypatch.setattr(watch, "lacks", lambda path: None)
    w = Watch("/o", re.compile(".*"), markers=Template("{path}.ok"))
    paths += [f"/o/s_{n}{end}" for n in range(40000) for end in ("", ".ok")]
    start = time.process_time()
    assert len(w.scan()) == 40000 and time.process_time() - start < 15


def test_a_marker_in_the_directory_is_no_file_to_process():
    files, of = split(Template("{path}.ok"), "/o/s_1.vti", "/o/s_1.vti.ok", "/o/s_2.vti")
    assert files == [("/o/s_1.vti", 1), ("/o/s_2.vti", 2)]
    assert split(Template("{dir}/{step}"), "/o/x", pattern=re.compile(".*")) == ([("/o/x", None)], {"/o/x": None})


# (what Boost 1.85 makes of them, with the C++ version's call)
@pytest.mark.parametrize("regex, form, path, file", [
    (r"(.*)\.done", "$1", "/o/s_1.vti.done", "/o/s_1.vti"), (r"(.*)\.done", r"\1", "/o/s.done", "/o/s"),
    (r"(.*)/f(\d+)\.ok", "$1/s_${2}.vti", "/o/f12.ok", "/o/s_12.vti"),
    (r"(.*)\.done", "$&x", "/o/s.done", "/o/s.donex"),
    (r"(.*)\.done", "/$$1", "/o/s.done", "/$1"), (r"(.*)\.done", "/$2z", "/o/s.done", "/z"),
    (r"(.*)\.done", "/$10", "/o/s.done", "/"), (r"(.*)\.done", "/$100", "/o/s.done", "/"),
    (r"(.*)\.done", "$1&", "/o/s.done", "/o/s&"),
    (r"(.*)\.done", r"$1\.vti", "/o/s.done", "/o/s.vti"), (r"(.*)\.done", "$0y", "/o/s.done", "/o/s.doney"),
    (r"(.*)(x)?\.done", "$1$2", "/o/s.done", "/o/s"), (r"[^/]+/", "/$&", "/a/b/c", "/a/b/"),
    (r"([^/]*)\.done", "$1", "/o/s.done", "/start/s")])
def test_the_cpp_versions_signals(monkeypatch, regex, form, path, file):
    monkeypatch.setattr(os, "getcwd", lambda: "/start")
    files, of = split(Signals(re.compile(regex), form), path, pattern=re.compile(".*"))
    assert files == [(file, None)] and of == {file: path}


@pytest.mark.parametrize("form", ["$x", "a$", "${1", r"\x", r"\U$1", "$+{n}", "\\"])
def test_a_form_that_is_not_supported_is_refused(form):
    with pytest.raises(ValueError, match="are supported"):
        Signals(re.compile("(x)"), form)


def test_a_path_that_leads_to_the_directory_in_another_way_is_the_same(tmp_path):
    (tmp_path / "real" / "ok").mkdir(parents=True)
    (tmp_path / "link").symlink_to("real")
    file, signal = str(tmp_path / "link" / "s_1.vti"), str(tmp_path / "link" / "s_1.ok")
    s = Signals(re.compile(r".*/(.*)\.ok"), f"{tmp_path}/real/$1.vti")
    assert split(s, file, signal) == ([(file, 1)], {file: signal})
    files, of = split(Template("{dir}/ok/../{stem}.ok"), file, signal)
    assert files == [(file, 1)] and of[file] == signal
    _, of = split(Template("{dir}/../done/{stem}"), file)    # (.. is that of the real directory)
    assert of == {file: str(tmp_path / "link" / ".." / "done" / "s_1")}


def test_a_file_can_have_more_than_one_signal():
    s = Signals(re.compile(r"(.*)\.ok\d"), "$1")
    assert split(s, *(f"/o/s_1.vti.{n}" for n in ("ok2", "ok1")))[1] == {
        "/o/s_1.vti": ("/o/s_1.vti.ok1", "/o/s_1.vti.ok2")}


def test_a_signal_need_not_be_beside_its_file():
    """--files may name the signals only, or both; then a file without a signal is waited for."""
    s = Signals(re.compile(r"/o/s_(\d+)\.ok"), "/data/$1.vti")
    assert split(s, "/o/s_3.ok") == ([("/data/3.vti", 3)], {"/data/3.vti": "/o/s_3.ok"})
    s = Signals(re.compile(r"(.*)\.ok"), "$1")
    for paths in (["/o/s_1.vti", "/o/s_1.vti.ok"], ["/o/s_1.vti.ok", "/o/s_1.vti"]):
        assert split(s, *paths, "/o/s_2.vti") == ([("/o/s_1.vti", 1), ("/o/s_2.vti", 2)],
                                                  {"/o/s_1.vti": "/o/s_1.vti.ok", "/o/s_2.vti": None})


# -- following a directory ----------------------------------------------------
def write(path, content="# a format that does not tell\n", at=None):
    path.write_text(content)
    if at:
        os.utime(path, (at, at))


@pytest.fixture(params=["template", "signals"])
def follow(tmp_path, request):
    """follow(): the Watch, and look(): the names it gives. Time does not matter here."""
    def go(**how):
        m = Template("{path}.ok") if request.param == "template" else Signals(re.compile(r"(.*)\.ok"), "$1")
        w = Watch(str(tmp_path), STEP, markers=m, clock=lambda: 0, **how)
        return w, lambda **how: [os.path.basename(i.path) for i in w.scan(**how)]
    return go


@needs_vtk
def test_a_file_is_whole_once_its_marker_is_there(tmp_path, follow):
    w, look = follow()
    a = tmp_path / "s_1.txt"
    write(a)
    assert look() == look() == [] and "marker" in w.waiting[str(a)]
    write(tmp_path / "s_1.txt.ok")
    item, = w.scan()                                         # (at once: it need not stay the same)
    assert item.path == str(a) and list(item.found) == [str(a)] and look() == []        # (a marker may be deleted)
    os.unlink(tmp_path / "s_1.txt.ok")
    assert look() == [] and w.waiting == {}


@needs_vtk
def test_each_writing_needs_its_marker(tmp_path, follow):
    w, look = follow()
    a, ok = tmp_path / "s_1.txt", tmp_path / "s_1.txt.ok"
    write(a, at=100)
    write(ok, at=100)
    assert look() == ["s_1.txt"]
    write(a, "again", at=200)
    assert look() == [] and w.waiting[str(a)] == f"its marker {ok} is that of the writing before"
    write(ok, at=200)
    assert [look(), look()] == [["s_1.txt"], []]
    write(ok, at=300)                                        # touched, say: once more
    assert [look(), look()] == [["s_1.txt"], []]


@needs_vtk
def test_a_marker_that_is_older_than_the_file_is_not_its(tmp_path, follow):
    """That of an earlier run, say. (A second does not count: clocks differ from node to node.)"""
    w, look = follow()
    ok = tmp_path / "s_1.txt.ok"
    write(ok, at=100)
    write(tmp_path / "s_1.txt", at=102)
    assert look() == [] and "is older than the file" in w.waiting[str(tmp_path / "s_1.txt")]
    write(tmp_path / "s_1.txt", at=101)
    assert look() == ["s_1.txt"]


@needs_vtk
def test_what_is_there_at_the_start_with_its_marker_is_not_new(tmp_path, follow):
    for n in (1, 2, 3, 4):
        write(tmp_path / f"s_{n}.txt", at=100)
        write(tmp_path / f"s_{n}.txt.ok", at=100)
    os.unlink(tmp_path / "s_4.txt.ok")                       # (it was being written)
    w, look = follow(given=[str(tmp_path / "s_3.txt")])
    assert [os.path.basename(f) for f in w.skipped] == ["s_1.txt", "s_2.txt", "s_4.txt"] and look() == []
    write(tmp_path / "s_2.txt", at=200)                      # its old marker does not count
    assert look() == []
    for n in (2, 3, 4):
        write(tmp_path / f"s_{n}.txt.ok", at=200)
    assert [look(), look()] == [["s_2.txt", "s_3.txt", "s_4.txt"], []]


@needs_vtk
def test_a_file_that_is_taken_back_needs_no_other_marker_unless_it_was_written(tmp_path, follow):
    """It may only have got new access rights."""
    w, look = follow()
    a, ok = tmp_path / "s_1.txt", tmp_path / "s_1.txt.ok"
    write(a, at=100)
    write(ok, at=100)
    for _ in range(2):
        assert look() == ["s_1.txt"]
        w.again(str(a))
    write(a, at=200)
    assert look() == []
    write(ok, at=200)
    assert look() == ["s_1.txt"]


@needs_vtk
def test_a_vtk_file_with_a_marker_has_to_be_whole_too(tmp_path, monkeypatch):
    from test_reader import halves
    w = Watch(str(tmp_path), re.compile(r"s\.pvti"), markers=Template("{dir}/{stem}.ok"), clock=lambda: 0)
    halves(tmp_path)
    write(tmp_path / "s.ok")
    os.rename(tmp_path / "s_1.vti", tmp_path / "away")
    assert w.scan() == [] and "s_1.vti: No such file" in w.waiting[str(tmp_path / "s.pvti")]
    os.rename(tmp_path / "away", tmp_path / "s_1.vti")
    os.utime(tmp_path / "s_1.vti", (4e9, 4e9))               # (a piece counts for the marker's age)
    assert w.scan() == [] and "is older" in w.waiting[str(tmp_path / "s.pvti")]
    os.utime(tmp_path / "s_1.vti")
    assert len(w.scan()) == 1
    os.utime(tmp_path / "s_1.vti", (5, 5))
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path, **_: None)      # (nothing can be told now)
        assert w.scan() == []
    assert w.scan() == [] and "writing before" in w.waiting[str(tmp_path / "s.pvti")]


@needs_vtk
def test_a_file_without_a_step_that_its_marker_needs(tmp_path):
    w = Watch(str(tmp_path), re.compile(r"s_(.*)\.txt"), markers=Template("{dir}/{step}.ok"), clock=lambda: 0)
    write(tmp_path / "s_x.txt")
    assert w.scan() == [] and "gives no marker" in w.waiting[str(tmp_path / "s_x.txt")]


@needs_vtk
def test_a_marker_that_comes_first_is_no_file_that_went_away(tmp_path):
    """Without --files it is waited for, until its file is there."""
    w = Watch(str(tmp_path), re.compile(".*"), markers=Template("{path}.ok"), clock=lambda: 0)
    write(tmp_path / "a.ok")
    assert w.scan() == [] and len(w.waiting) == 1
    write(tmp_path / "a")
    assert [os.path.basename(i.path) for i in w.scan()] == ["a"] and w.gone == [] and w.waiting == {}


@needs_vtk
def test_a_file_that_was_given_does_not_need_its_first_marker(tmp_path, follow):
    """That one is for what was processed already."""
    a, ok = tmp_path / "s_1.txt", tmp_path / "s_1.txt.ok"
    write(a, at=100)
    w, look = follow(given=[str(a)])
    write(ok, at=100)
    assert [look(), look()] == [[], []]
    write(ok, at=200)
    assert [look(), look()] == [["s_1.txt"], []]
    os.unlink(ok)
    w, look = follow(given=[str(a)])                         # (written before its marker comes: new)
    write(a, "again", at=300)
    write(ok, at=300)
    assert look() == ["s_1.txt"]
    write(ok, at=400)                                        # (no longer the first one)
    assert [look(), look()] == [["s_1.txt"], []]


@needs_vtk
def test_the_first_marker_of_a_file_that_was_given_says_nothing_new(tmp_path, follow):
    """Also if there is an older one, of the writing before."""
    a, ok = tmp_path / "s_1.txt", tmp_path / "s_1.txt.ok"
    write(ok, at=100)
    write(a, at=200)
    _, look = follow(given=[str(a)])
    write(ok, at=200)
    assert look() == []
    write(ok, at=300)
    assert [look(), look()] == [["s_1.txt"], []]


@needs_vtk
@pytest.mark.parametrize("old", [False, True])
def test_the_first_marker_of_one_of_very_many_files_given_says_nothing_new(tmp_path, monkeypatch, old):
    """Only the header of the first of them is known later, but its marker may be older than a piece.
    (``old``: or not; then the next one is for a piece that was written again.)"""
    monkeypatch.setattr(Watch, "PIECES_OF", 1)
    monkeypatch.setattr(watch, "pieces", lambda path: [f"{path}.piece"] if path.endswith("s_1.pvti") else [])
    monkeypatch.setattr(watch, "lacks", lambda path: None)
    a, piece, *signals = (tmp_path / f"s_1.pvti{end}" for end in ("", ".piece", ".ok1", ".ok2"))
    write(a, at=100)
    write(signals[0], at=100)
    write(piece, at=100 if old else 200)
    write(tmp_path / "s_2.txt")
    w = Watch(str(tmp_path), re.compile(r"s_(\d+)\.(?!.*piece).*"), given=[str(a), str(tmp_path / "s_2.txt")],
              markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    write(piece, at=200)
    write(signals[1], at=200)
    assert [len(w.scan()), len(w.scan())] == [old, 0]
    write(signals[1], at=300)
    assert [len(w.scan()), len(w.scan())] == [1, 0]


@needs_vtk
def test_two_files_that_were_given_with_one_marker(tmp_path):
    a, b, ok = (tmp_path / n for n in ("s_1.a", "s_1.b", "1.ok"))
    write(a, at=100)
    write(b, at=100)
    w = Watch(str(tmp_path), STEP, given=[str(a), str(b)], markers=Template("{dir}/{step}.ok"), clock=lambda: 0)
    write(ok, at=100)
    assert w.scan() == []
    write(ok, at=200)
    assert [i.path for i in w.scan()] == [str(a), str(b)] and w.scan() == []


@needs_vtk
def test_one_file_written_over_with_another_signal_for_each_step(tmp_path):
    m = Signals(re.compile(r"(.*)/step_\d+\.ok"), "$1/latest.txt")
    w = Watch(str(tmp_path), re.compile(".*"), markers=m, clock=lambda: 0)
    for n in range(4):
        write(tmp_path / "latest.txt", f"{n}\n", at=100 * n)
        assert w.scan() == []                                # (those of the writings before do not count)
        write(tmp_path / f"step_{n}.ok", at=100 * n)
        assert [len(w.scan()), len(w.scan())] == [1, 0]


@needs_vtk
@pytest.mark.parametrize("given", [None, True, False])
def test_more_than_one_signal_for_each_writing(tmp_path, given):
    """Each writing is processed once, also if a look comes between the signals."""
    m = Signals(re.compile(r"(.*)\.ok\d"), "$1")
    a, signals = tmp_path / "a", [tmp_path / f"a.ok{n}" for n in range(3)]
    if given is not None:                                    # (there at the start: the last signals are still to come)
        write(a, at=100)
        write(signals[0], at=100)
        write(signals[1], at=50)
    w = Watch(str(tmp_path), re.compile(".*"), given=[str(a)] if given else [], markers=m, clock=lambda: 0)
    if given is not None:
        for s in signals[1:]:
            write(s, at=100)
            assert w.scan() == []
    for n in range(2, 6):
        write(a, f"{n}\n", at=100 * n)
        runs = [len(w.scan())]
        if n == 4:                                           # (it has changed when its turn comes)
            write(signals[0], at=100 * n)
            assert len(w.scan()) == 1
            a.chmod(0o600)
            w.again(str(a))
        for s in signals[n % 2:] + signals[:n % 2]:
            write(s, at=100 * n)
            runs.append(len(w.scan()))
        assert sum(runs) == 1 and w.scan() == [] and w.waiting == {}, n


@needs_vtk
@pytest.mark.parametrize("first", [0, 1, 2])
def test_a_file_there_at_the_start_whose_signals_are_all_old(tmp_path, first):
    """The simulation was about to write them: the first one counts, also if it is not one of the old ones."""
    a, signals = tmp_path / "a", [tmp_path / f"a.ok{n}" for n in (0, 1, 2)]
    for s in signals[1:]:
        write(s, at=100)
    write(a, at=200)
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    assert w.scan() == []
    write(signals.pop(first), at=200)
    assert [os.path.basename(i.path) for i in w.scan()] == ["a"]
    for s in signals:
        write(s, at=200)
        assert w.scan() == []


@needs_vtk
@pytest.mark.parametrize("newer", ["s_1.pvti", "piece"])
@pytest.mark.parametrize("gap", [0.3, 1, 1.1])
def test_a_file_there_at_the_start_that_was_written_right_after_its_signal(tmp_path, monkeypatch, newer, gap):
    """One that is a little older is no proof that this writing was whole: the next one counts."""
    monkeypatch.setattr(watch, "pieces", lambda path: [str(tmp_path / "piece")])
    monkeypatch.setattr(watch, "lacks", lambda path: None)
    for name in ("s_1.pvti", "piece", "s_1.pvti.ok1"):
        write(tmp_path / name, at=100 + gap * (name == newer))
    w = Watch(str(tmp_path), STEP, markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    assert w.scan() == []
    write(tmp_path / "s_1.pvti.ok2", at=100 + gap)
    assert [len(w.scan()), len(w.scan())] == [1, 0]


@needs_vtk
@pytest.mark.parametrize("older", [0, 1])
def test_a_file_there_at_the_start_with_a_signal_of_the_same_time_was_dealt_with(tmp_path, older):
    """What is written within one tick of the clock has the same time, to the nanosecond."""
    t = 1798640418094695818                                  # (as a float it would be a later time)
    w = None
    for name in ("s_1.txt", "s_1.txt.ok1", None, "s_1.txt.ok2"):
        if name is None:
            w = Watch(str(tmp_path), STEP, markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
            continue
        write(tmp_path / name)
        os.utime(tmp_path / name, ns=(t, t - older * name.endswith("1")))
    assert [len(w.scan()), len(w.scan())] == [older, 0]


@needs_vtk
def test_only_files_that_were_given_with_a_marker_have_all_their_pieces_looked_at_at_the_start(tmp_path, monkeypatch):
    """Of the others only the last ones: there may be thousands of files, with thousands of pieces each."""
    monkeypatch.setattr(Watch, "PIECES_OF", 1)
    looked, given = [], [str(tmp_path / f"s_{n}.txt") for n in range(4)]
    for name in ("s_0.txt", "s_1.txt", "s_2.txt", "s_3.txt", "s_1.txt.ok"):
        write(tmp_path / name)
    monkeypatch.setattr(watch, "pieces", lambda path: looked.append(path) or [])
    Watch(str(tmp_path), STEP, given=given, clock=lambda: 0)
    assert looked == given[3:]
    Watch(str(tmp_path), STEP, given=given, markers=Template("{path}.ok"), clock=lambda: 0)
    assert looked[1:] == [given[3], given[1]]


@needs_vtk
def test_a_signal_that_is_a_little_older_than_the_file_processed_is_its_own(tmp_path):
    """The clocks may differ: a further one says nothing new."""
    w = Watch(str(tmp_path), STEP, markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    write(tmp_path / "s_1.txt", at=100.5)
    write(tmp_path / "s_1.txt.ok1", at=100)
    assert len(w.scan()) == 1
    write(tmp_path / "s_1.txt.ok2", at=101)
    assert w.scan() == []


@needs_vtk
def test_a_new_signal_has_the_pieces_looked_at_anew(tmp_path, monkeypatch):
    """Of a file there at the start only the header is known; NFS may show the old state of a piece."""
    a, piece = tmp_path / "s_1.pvti", tmp_path / "piece"
    monkeypatch.setattr(watch, "pieces", lambda path: [str(piece)])
    monkeypatch.setattr(watch, "lacks", lambda path: None)
    for part in (a, piece, tmp_path / "s_1.pvti.ok1"):
        write(part, at=100)
    identity, old, opened = watch.identity, watch.identity(str(piece)), []
    write(piece, "new", at=200)
    w = Watch(str(tmp_path), STEP, markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    write(tmp_path / "s_1.pvti.ok2", at=200)

    def shown(path, *, strict=False, fresh=False):
        opened.extend([path] * fresh)
        return identity(path) if path != str(piece) or path in opened else old
    monkeypatch.setattr(watch, "identity", shown)
    assert [len(w.scan()), len(w.scan())] == [1, 0]


@needs_vtk
def test_what_was_taken_back_keeps_the_signals_of_the_writing_before(tmp_path):
    """Also if the two writings are so close that the times do not tell them apart."""
    a, first, second = (tmp_path / n for n in ("a", "a.ok1", "a.ok2"))
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    write(a, at=100)
    write(first, at=100)
    assert len(w.scan()) == 1
    write(a, "more\n", at=100.5)
    write(second, at=100.5)
    assert len(w.scan()) == 1
    a.chmod(0o600)
    w.again(str(a))
    assert len(w.scan()) == 1
    write(first, at=100.5)
    assert w.scan() == []


@needs_vtk
def test_a_signal_of_an_earlier_writing_that_could_not_be_looked_at(tmp_path, monkeypatch):
    """When it is written again, too, that is for the writing which was processed already."""
    identity, (a, first, second) = watch.identity, (tmp_path / n for n in ("a", "a.ok1", "a.ok2"))
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    write(second, at=100)
    write(a, at=200)
    write(first, at=200)
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path, **how: None if path == str(second) else identity(path, **how))
        assert len(w.scan()) == 1
    assert w.scan() == []
    write(second, at=200)
    assert w.scan() == []
    write(second, at=300)                                    # (touched)
    assert [len(w.scan()), len(w.scan())] == [1, 0]


@needs_vtk
def test_a_signal_that_could_not_be_looked_at_for_two_writings(tmp_path, monkeypatch):
    """Seen again it is still that of the first of them; written for the second it says nothing new."""
    identity, (a, first, second) = watch.identity, (tmp_path / n for n in ("a", "a.ok1", "a.ok2"))
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    for t in (100, 200, 300):
        with monkeypatch.context() as m:
            if t > 100:
                m.setattr(watch, "identity", lambda path, **how: None if path == str(first) else identity(path, **how))
            write(a, f"{t}\n", at=t)
            if t < 300:
                write(first, at=t)
            write(second, at=t)
            assert len(w.scan()) == 1
    assert w.scan() == []
    write(first, at=300)
    assert w.scan() == []


def test_the_step_is_that_of_the_last_signal():
    """Else each writing of the file would run as the first step, and replace its output."""
    m = Signals(re.compile(r"(.*)/step_\d+\.ok"), "$1/latest.txt")
    for n in (1, 2, 3):
        signals = [f"/o/step_{k}.ok" for k in range(n)]
        assert split(m, *signals, pattern=re.compile(r"step_(\d+)\.ok"))[0] == [("/o/latest.txt", n - 1)]
        for there in (["/o/latest.txt", *signals], [*signals, "/o/latest.txt"]):      # (that matches --files, too)
            assert split(m, *there, pattern=re.compile(r"step_(\d+)\.ok|latest\.txt"))[0] == [("/o/latest.txt", n - 1)]
    m = Signals(re.compile(r"(.*)/.*\.ok"), "$1/t0.5.txt")    # (a time of its own stays)
    pattern = re.compile(r"(\d+)\.ok|t(?P<time>.*)\.txt")
    files, _ = m.split([match("/o/7.ok", pattern)], pattern)
    assert [(i.step, i.time) for i in files] == [(7, 0.5)]


@needs_vtk
def test_the_step_is_that_of_the_new_signal(tmp_path):
    """Not that of a higher one which an earlier run left: each writing ran as that step, and replaced its output."""
    step = re.compile(r"step_(\d+)(?:_t(?P<time>\d+))?\.ok")
    m = Signals(re.compile(r"(.*)/step_.*\.ok"), "$1/latest.txt")
    write(tmp_path / "latest.txt", at=100)
    for n in (6, 10):
        write(tmp_path / f"step_{n}_t{n}.ok", at=100)
    w = Watch(str(tmp_path), step, markers=m, clock=lambda: 0)
    for t, new, given in ((200, [5], 5), (300, [6], 6), (400, [7, 8], 8)):
        write(tmp_path / "latest.txt", f"{t}\n", at=t)
        for n in new:
            write(tmp_path / f"step_{n}_t{n}.ok", at=t)
        assert [(i.step, i.time) for i in w.scan()] == [(given, given)]
        assert w.scan() == []
        assert [(i.step, i.time) for i in marked(str(tmp_path), step, m)[0]] == [(given, given)]


@needs_vtk
def test_files_are_in_the_order_of_their_new_signals(tmp_path):
    step = re.compile(r"[ab]_(\d+)\.ok")
    write(tmp_path / "a_9.ok", at=100)
    w = Watch(str(tmp_path), step, markers=Signals(re.compile(r"(.*/[ab])_.*\.ok"), "$1.txt"), clock=lambda: 0)
    for name in ("a.txt", "a_2.ok", "b.txt", "b_5.ok"):
        write(tmp_path / name, at=200)
    assert [(os.path.basename(i.path), i.step) for i in w.scan()] == [("a.txt", 2), ("b.txt", 5)]


@needs_vtk
def test_the_work_for_a_writing_does_not_grow_with_the_signals_before_it(tmp_path, monkeypatch):
    """One file and a signal for each step, of which the simulation keeps the last two: each writing went
    through all the signals there had been."""
    looks, unmarked = [], watch.unmarked
    monkeypatch.setattr(watch, "unmarked", lambda markers, *a, **k: looks.append(len(markers)) or unmarked(
        markers, *a, **k))
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)/step_\d+\.ok"), "$1/latest.txt"),
              clock=lambda: 0)
    work = []
    for n in range(1, 41):
        write(tmp_path / "latest.txt", f"{n}\n", at=100 * n)
        write(tmp_path / f"step_{n}.ok", at=100 * n)
        (tmp_path / f"step_{n - 2}.ok").unlink(missing_ok=True)
        del looks[:]
        assert [len(w.scan()), len(w.scan())] == [1, 0]
        work.append(sum(looks))
    assert max(work) == max(work[:5])
    write(tmp_path / "step_1.ok", at=100)                    # (one that comes back as it was is still an old one)
    os.utime(tmp_path / "latest.txt", (4000.5, 4000.5))
    assert w.scan() == []


@needs_vtk
def test_a_file_that_was_renamed_is_no_marker(tmp_path):
    """Its name may be that of the marker of the one it was before: it was passed over without a word."""
    w = Watch(str(tmp_path), re.compile(".*"), markers=Template("{dir}/{stem}"), clock=lambda: 0)
    write(tmp_path / "s_1.txt.tmp")
    assert w.scan() == []
    os.rename(tmp_path / "s_1.txt.tmp", tmp_path / "s_1.txt")
    write(tmp_path / "s_1")
    assert [os.path.basename(i.path) for i in w.scan()] == ["s_1.txt"]
    write(tmp_path / "s_1.txt.tmp", "more\n", at=2e9)        # (beside the old one)
    assert w.scan() == []
    os.rename(tmp_path / "s_1.txt.tmp", tmp_path / "s_1.txt")
    write(tmp_path / "s_1", at=2e9)
    assert [os.path.basename(i.path) for i in w.scan()] == ["s_1.txt"]


@needs_vtk
def test_more_signals_for_one_writing_say_nothing_new(tmp_path):
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    a, signals = tmp_path / "a", [tmp_path / f"a.ok{n}" for n in range(3)]
    write(a, at=100)
    write(signals[1], at=100)
    assert len(w.scan()) == 1
    write(signals[0], at=100)
    write(signals[2], at=100)
    assert w.scan() == []
    os.unlink(signals[1])                                    # (nor does it when one is deleted)
    assert w.scan() == []
    write(a, "half", at=100.5)                               # they do not count for what is written now
    assert w.scan() == [] and "writing before" in w.waiting[str(a)]
    write(signals[2], at=101)
    assert [len(w.scan()), len(w.scan())] == [1, 0]
    write(signals[0], at=200)                                # (it may be that of the last writing, too)
    assert w.scan() == []
    write(signals[0], at=300)                                # (touched)
    assert [len(w.scan()), len(w.scan())] == [1, 0]


@needs_vtk
@pytest.mark.parametrize("old_one", [False, True])
def test_a_new_signal_has_the_file_looked_at_anew(tmp_path, monkeypatch, old_one):
    """NFS may show the signal before the new state of its file: it would be taken for one of the old writing.
    Also one that was there already, but not for that writing."""
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    a = tmp_path / "a"
    if old_one:
        write(tmp_path / "a.ok2", at=50)
    write(a, at=100)
    write(tmp_path / "a.ok1", at=100)
    assert len(w.scan()) == 1
    identity, old, opened = watch.identity, watch.identity(str(a)), []
    write(a, "new", at=200)
    write(tmp_path / "a.ok2", at=200)

    def shown(path, *, strict=False, fresh=False):
        opened.extend([path] * fresh)
        return identity(path) if path != str(a) or path in opened else old
    monkeypatch.setattr(watch, "identity", shown)
    assert len(w.scan() + w.scan()) == 1


@needs_vtk
def test_a_new_signal_does_not_count_for_a_writing_that_cannot_be_looked_at(tmp_path, monkeypatch):
    """That may be a new one, which would wait for its signal for ever."""
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    a = tmp_path / "a"
    write(a, at=100)
    write(tmp_path / "a.ok1", at=100)
    assert len(w.scan()) == 1
    write(a, "new", at=200)
    write(tmp_path / "a.ok2", at=200)
    identity = watch.identity
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path, **how: None if path == str(a) else identity(path, **how))
        assert w.scan() == []
    assert len(w.scan()) == 1


@needs_vtk
def test_an_old_signal_that_could_not_be_looked_at_is_no_new_one(tmp_path, monkeypatch):
    """The file would wait for a newer one to the end."""
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    a, first, second = (tmp_path / n for n in ("a", "a.ok1", "a.ok2"))
    write(a, at=100)
    write(first, at=100)
    assert len(w.scan()) == 1
    write(first, at=150)                                     # (for a writing that nobody saw)
    write(a, "new", at=200)
    write(second, at=200)
    identity = watch.identity
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path, **how: None if path == str(first) else identity(path, **how))
        assert len(w.scan()) == 1
    assert w.scan() == [] and w.waiting == {}


@needs_vtk
def test_a_used_signal_that_could_not_be_looked_at_stays_used(tmp_path, monkeypatch):
    w = Watch(str(tmp_path), re.compile(".*"), markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    a, first = tmp_path / "a", tmp_path / "a.ok1"
    write(a, at=100)
    write(first, at=100)
    assert len(w.scan()) == 1
    write(a, "new", at=100.2)
    write(tmp_path / "a.ok2", at=100.2)
    identity = watch.identity
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path, **how: None if path == str(first) else identity(path, **how))
        assert len(w.scan()) == 1
    write(a, "half", at=100.5)
    assert w.scan() == []


@needs_vtk
def test_a_marker_that_comes_during_the_look_is_a_marker_later_too(tmp_path, monkeypatch):
    """It was not listed: if a script then deletes the file, it would be waited for."""
    w = Watch(str(tmp_path), re.compile(".*"), markers=Template("{path}.ok"), clock=lambda: 0)
    write(tmp_path / "a")
    there = watch.there
    with monkeypatch.context() as m:
        m.setattr(watch, "there", lambda *a: [there(*a), write(tmp_path / "a.ok")][0])
        assert len(w.scan()) == 1
    os.unlink(tmp_path / "a")
    assert w.scan() == [] and w.waiting == {}


@needs_vtk
def test_a_file_elsewhere_is_known_however_its_path_is_written(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "link").symlink_to("data")
    write(tmp_path / "data" / "a")
    for form in ("$1/../data/$2", "$1/../link/$2"):
        for where in ("data", "link", "out/../data"):
            m = Signals(re.compile(r"(.*)/(.*)\.ok"), form)
            w = Watch(str(tmp_path / "out"), re.compile(".*"), given=[str(tmp_path / where / "a")], markers=m)
            write(tmp_path / "out" / "a.ok")
            assert w.scan() == [] and w.waiting == {}
            os.unlink(tmp_path / "out" / "a.ok")


@needs_vtk
@pytest.mark.parametrize("given", [False, True])
def test_old_signals_after_a_link_was_moved_name_no_new_files(tmp_path, given):
    """The run would wait for files that never come, and fail."""
    for d in ("r1", "r2", "out"):
        (tmp_path / d).mkdir()
    link, out = tmp_path / "current", tmp_path / "out"
    link.symlink_to("r1")
    for n in "ab":
        write(link / n, at=100)
    w = Watch(str(out), re.compile(".*"), given=[str(link / n) for n in "ab"] if given else [],
              markers=Signals(re.compile(r"(.*)/out/(.*)\.ok"), "$1/current/$2"))
    for n in "ab":
        write(out / f"{n}.ok", at=100)
    assert len(w.scan()) == (0 if given else 2)
    link.unlink()
    link.symlink_to("r2")
    assert w.scan() == [] and w.waiting == {}
    write(link / "a", at=200)
    assert w.scan() == [] and list(w.waiting) == [str(link / "a")]
    write(out / "a.ok", at=200)
    assert [i.path for i in w.scan()] == [str(link / "a")] and w.waiting == {}


@needs_vtk
def test_the_file_given_is_not_taken_for_that_at_the_new_place_of_a_link(tmp_path):
    """Its old data would be processed again, as those of the new one."""
    for d in ("r1", "r2", "out"):
        (tmp_path / d).mkdir()
    link, signal = tmp_path / "current", tmp_path / "out" / "a.ok"
    link.symlink_to("r1")
    write(link / "a", at=100)
    write(signal, at=100)
    w = Watch(str(tmp_path / "out"), re.compile(".*"), given=[str(link / "a")],
              markers=Signals(re.compile(r"(.*)/out/(.*)\.ok"), "$1/current/$2"))
    assert w.scan() == []
    link.unlink()
    link.symlink_to("r2")
    assert w.scan() == [] and w.waiting == {}
    write(signal, at=200)                                    # (NFS may show it before its file)
    for _ in range(2):
        assert w.scan() == [] and list(w.waiting) == [str(link / "a")]
    write(link / "a", at=200)
    assert [i.path for i in w.scan()] == [str(link / "a")]
    os.unlink(link / "a")
    assert w.scan() == [] and w.waiting == {}


@needs_vtk
def test_a_marker_that_was_set_back_counts_when_it_is_touched(tmp_path, follow):
    """As one that was not: the first time already."""
    w, look = follow()
    write(tmp_path / "s_1.txt", at=100)
    write(tmp_path / "s_1.txt.ok", at=100)
    assert look() == ["s_1.txt"]
    os.utime(tmp_path / "s_1.txt.ok", (50, 50))              # (a copy that keeps an older time)
    assert look() == []
    os.utime(tmp_path / "s_1.txt.ok", (300, 300))
    assert look() == ["s_1.txt"]


@needs_vtk
def test_a_file_elsewhere_that_was_given_is_known_too(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "out").mkdir()
    write(tmp_path / "data" / "a")
    m = Signals(re.compile(r"(.*)/out/(.*)\.ok"), "$1/data/$2")
    w = Watch(str(tmp_path / "out"), re.compile(".*"), given=[str(tmp_path / "data" / "a")], markers=m)
    write(tmp_path / "out" / "a.ok")
    write(tmp_path / "out" / "b.ok")
    assert w.scan() == [] and list(w.waiting) == [str(tmp_path / "data" / "b")]
    w = Watch(str(tmp_path / "out"), re.compile(".*"), markers=m)
    assert w.skipped == [str(tmp_path / "data" / "a")]       # (b is not there)


@needs_vtk
def test_a_file_whose_marker_was_there_at_the_stop_counts(tmp_path):
    w = Watch(str(tmp_path), re.compile(".*"), markers=Template("{path}.ok"), clock=lambda: 0)
    write(tmp_path / "a.ok")
    assert w.scan(last=True) == [] and len(w.waiting) == 1
    write(tmp_path / "a")
    write(tmp_path / "b")
    assert [os.path.basename(i.path) for i in w.scan(last=True)] == ["a"] and w.waiting == {}


@needs_vtk
def test_a_file_that_comes_after_the_stop_does_not_count_for_an_old_marker(tmp_path):
    """Of an earlier run, or of a file that was processed and deleted: the run would wait, and fail."""
    write(tmp_path / "a.ok", at=100)
    w = Watch(str(tmp_path), re.compile(".*"), markers=Template("{path}.ok"), clock=lambda: 0)
    write(tmp_path / "b")
    write(tmp_path / "b.ok")
    write(tmp_path / "c")
    assert [os.path.basename(i.path) for i in w.scan()] == ["b"]
    os.unlink(tmp_path / "b")
    assert w.scan(last=True) == [] and list(w.waiting) == [str(tmp_path / "c")]
    write(tmp_path / "a")
    write(tmp_path / "b")
    assert w.scan(last=True) == [] and list(w.waiting) == [str(tmp_path / "c")]


@pytest.fixture
def hidden(monkeypatch):
    """The paths of files that NFS does not show yet."""
    paths, there, identity = set(), watch.there, watch.identity
    monkeypatch.setattr(watch, "there", lambda *how: [i for i in there(*how) if i.path not in paths])
    monkeypatch.setattr(watch, "identity", lambda path, **how: None if path in paths else identity(path, **how))
    return paths


@needs_vtk
@pytest.mark.parametrize("other", [False, True])
def test_a_known_file_that_is_not_there_at_the_stop_but_its_new_signal_is(tmp_path, hidden, other):
    """NFS may show the one before the other: the last writing was lost without a word."""
    a, first, new = tmp_path / "s_1.txt", tmp_path / "s_1.txt.ok1", tmp_path / f"s_1.txt.ok{1 + other}"
    for back in ("written again\n", "as it was", "not"):
        write(a, at=100)
        new.unlink(missing_ok=True)
        write(first, at=100)
        w = Watch(str(tmp_path), STEP, given=[str(a)], markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"),
                  clock=lambda: 0)
        assert w.scan() == []
        hidden.add(str(a))
        write(new, at=200)
        for _ in range(2):
            assert w.scan(last=True) == [] and list(w.waiting) == [str(a)] and w.gone == []
        assert w.unsure == ({str(a)} if other else set())    # (it may be a late one, of the first writing)
        if back == "not":
            break
        hidden.clear()
        if back != "as it was":
            write(a, back, at=200)
        # (another signal for the same writing says nothing new)
        assert len(w.scan(last=True)) == (back != "as it was" or not other) and w.waiting == {}
        write(a, "later\n", at=300)
        write(new, at=300)
        assert w.scan(last=True) == [] and w.waiting == {}    # (that one does not count)
    hidden.clear()
    write(a, "half", at=300)
    assert w.scan(last=True) == [] and list(w.waiting) == [str(a)] and not w.unsure       # (now it is clear)


@needs_vtk
def test_a_known_file_that_was_deleted_is_not_waited_for_at_the_stop(tmp_path, follow):
    """Its marker is that of the writing that was processed."""
    w, look = follow()
    for n in ("s_1.txt", "s_1.txt.ok"):
        write(tmp_path / n, at=100)
    assert look() == ["s_1.txt"]
    os.unlink(tmp_path / "s_1.txt")
    assert look(last=True) == [] and w.waiting == {}


@needs_vtk
@pytest.mark.parametrize("marker", ["{dir}/{stem}.ok", "{dir}/{stem}"])
def test_a_file_that_was_renamed_is_not_waited_for_at_the_stop(tmp_path, marker):
    """The marker of its last name may be that of its first one, too."""
    w = Watch(str(tmp_path), re.compile(".*"), markers=Template(marker), clock=lambda: 0)
    for look in ({}, {"last": True}):
        write(tmp_path / "s_1.txt.tmp", at=100)
        w = Watch(str(tmp_path), re.compile(".*"), markers=Template(marker), clock=lambda: 0)
        os.rename(tmp_path / "s_1.txt.tmp", tmp_path / "s_1.txt")
        write(tmp_path / marker.format(dir=".", stem="s_1"))
        assert [os.path.basename(i.path) for i in w.scan(**look)] == ["s_1.txt"]
        assert w.scan(last=True) == [] and w.waiting == {}
        for n in os.listdir(tmp_path):
            (tmp_path / n).unlink()


@needs_vtk
def test_a_parallel_file_that_is_written_anew_at_the_stop_is_waited_for(tmp_path, monkeypatch):
    """Its header is gone, its pieces are there, and its signal is still to come."""
    a, piece, ok = (tmp_path / n for n in ("s_1.txt", "piece", "s_1.txt.ok"))
    monkeypatch.setattr(watch, "pieces", lambda path: [str(piece)])
    for f in (a, piece, ok):
        write(f, at=100)
    w = Watch(str(tmp_path), STEP, given=[str(a)], markers=Signals(re.compile(r"(.*)\.ok"), "$1"), clock=lambda: 0)
    a.unlink()
    write(piece, "more\n", at=200)
    assert w.scan(last=True) == [] and list(w.waiting) == [str(a)] and not w.unsure
    write(a, "more\n", at=200)
    write(ok, at=200)
    assert len(w.scan(last=True)) == 1 and w.waiting == {}


@needs_vtk
@pytest.mark.parametrize("m", [Template("{path}.ok"), Signals(re.compile(r"(.*)\.ok"), "$1")])
def test_a_parallel_file_that_has_other_pieces_at_the_stop_is_processed(tmp_path, monkeypatch, m):
    """The simulation has deleted the old ones."""
    a, old, new, ok = (tmp_path / n for n in ("s_1.txt", "old", "new", "s_1.txt.ok"))
    monkeypatch.setattr(watch, "pieces", lambda path: [str(p) for p in (old, new) if p.exists()])
    for f in (a, old, ok):
        write(f, at=100)
    w = Watch(str(tmp_path), STEP, given=[str(a)], markers=m, clock=lambda: 0)
    old.unlink()
    for f in (new, a, ok):
        write(f, "more\n", at=200)
    assert len(w.scan(last=True)) == 1 and w.waiting == {}


@needs_vtk
def test_a_file_that_was_never_there_is_not_taken_for_a_deleted_one(tmp_path):
    """It has a signal of an earlier run; the simulation writes another one, but not the file: that is a failure."""
    write(tmp_path / "s_1.txt.ok1", at=100)
    w = Watch(str(tmp_path), STEP, markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    write(tmp_path / "s_1.txt.ok2", at=200)
    assert w.scan(last=True) == [] and list(w.waiting) == [str(tmp_path / "s_1.txt")] and not w.unsure


@needs_vtk
@pytest.mark.parametrize("how", ["given", "processed", "skipped"])
def test_only_a_file_of_this_run_can_have_been_deleted_since(tmp_path, how):
    """One that was there at the start was not processed: if it has a new signal and does not come, the run fails."""
    a, signals = tmp_path / "s_1.txt", [tmp_path / f"s_1.txt.ok{n}" for n in (1, 2)]
    w = Watch(str(tmp_path), STEP, markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    write(a, at=100)
    write(signals[0], at=100)
    if how == "processed":
        assert len(w.scan()) == 1
    else:
        w = Watch(str(tmp_path), STEP, given=[str(a)] if how == "given" else [], markers=w.markers, clock=lambda: 0)
    a.unlink()
    write(signals[1], at=200)
    assert w.scan(last=True) == [] and list(w.waiting) == [str(a)]
    assert w.unsure == (set() if how == "skipped" else {str(a)})
    for s in signals:                                        # (deleted, too: it did not go away before it was whole)
        s.unlink()
    assert w.scan(last=True) == [] and w.waiting == {} and w.gone == ([str(a)] if how == "skipped" else [])


@needs_vtk
def test_a_marker_whose_file_was_deleted_is_no_file(tmp_path):
    """A script may delete what was processed; without --files the marker would be waited for."""
    w = Watch(str(tmp_path), re.compile(".*"), markers=Template("{path}.ok"), clock=lambda: 0)
    write(tmp_path / "a")
    write(tmp_path / "a.ok")
    assert len(w.scan()) == 1
    os.unlink(tmp_path / "a")
    assert w.scan() == [] and w.waiting == {}


@needs_vtk
def test_a_marker_whose_file_was_there_at_the_start_and_is_deleted_is_no_file(tmp_path):
    write(tmp_path / "a")
    write(tmp_path / "a.ok")
    w = Watch(str(tmp_path), re.compile(".*"), markers=Template("{path}.ok"), clock=lambda: 0)
    os.unlink(tmp_path / "a")
    assert w.scan() == [] and w.waiting == {}


@needs_vtk
@pytest.mark.parametrize("m", [Template("{path}.ok"), Signals(re.compile(r"(.*)\.ok"), "$1")])
def test_a_marker_that_has_a_marker_is_no_file(tmp_path, m):
    w = Watch(str(tmp_path), re.compile(".*"), markers=m, clock=lambda: 0)
    for n in ("a", "a.ok", "a.ok.ok"):
        write(tmp_path / n)
    assert [os.path.basename(i.path) for i in w.scan()] == ["a"]
    os.unlink(tmp_path / "a")
    assert w.scan() == [] and "a.ok" not in map(os.path.basename, w.waiting)


@needs_vtk
@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("what", ["its old piece", "its old signal"])
def test_what_cannot_be_looked_at_does_not_hide_that_the_file_is_new(tmp_path, monkeypatch, what, last):
    """Such as a piece in the directory of the writing before, which is closed now."""
    a, old, new = (tmp_path / n for n in ("s_1.pvti", "old", "new"))
    signals = [tmp_path / f"s_1.pvti.ok{n}" for n in (1, 2)]
    w = Watch(str(tmp_path), STEP, markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    monkeypatch.setattr(watch, "pieces", lambda path: [str(old if a.read_text() == "1" else new)])
    monkeypatch.setattr(watch, "lacks", lambda path: None)
    for part in (a, old, signals[0]):
        write(part, "1", at=100)
    assert len(w.scan()) == 1
    for part in (a, new, signals[1]):
        write(part, "2", at=200)
    identity, closed = watch.identity, str(old if what == "its old piece" else signals[0])

    def look(path, *, strict=False, fresh=False):
        if path == closed and strict:
            raise PermissionError(13, "Permission denied", path)
        return None if path == closed else identity(path)
    monkeypatch.setattr(watch, "identity", look)
    assert [list(i.found) for i in w.scan(last=last)] == [[str(a), str(new)]] and w.waiting == {}


@needs_vtk
@pytest.mark.parametrize("why", ["Input/output error", "its XML cannot be read"])
def test_a_further_signal_at_the_stop_for_a_file_whose_pieces_cannot_be_told(tmp_path, monkeypatch, why):
    """Whether it is for a writing that is not processed yet cannot be told then: waited for, with the reason."""
    a, piece, signals = tmp_path / "s_1.pvti", tmp_path / "piece", [tmp_path / f"s_1.pvti.ok{n}" for n in (1, 2)]
    for part in (a, piece, signals[0]):
        write(part, at=100)
    w = Watch(str(tmp_path), STEP, markers=Signals(re.compile(r"(.*)\.ok\d"), "$1"), clock=lambda: 0)
    write(signals[1], at=200)
    identity = watch.identity

    def fails(*_):
        raise OSError(5, why) if why.startswith("Input") else OSError(why)
    monkeypatch.setattr(watch, "lacks", lambda path: None)
    monkeypatch.setattr(watch, "pieces", lambda path: [str(piece)] if why.startswith("Input") else fails())
    monkeypatch.setattr(watch, "identity", lambda path, *, strict=False, fresh=False:
                        fails() if path == str(piece) and strict else identity(path))
    assert w.scan(last=True) == [] and w.waiting == {str(a): f"it cannot be looked at: {why}"}
    monkeypatch.setattr(watch, "identity", identity)
    monkeypatch.setattr(watch, "pieces", lambda path: [str(piece)])
    assert w.scan(last=True) == [] and w.waiting == {}


@needs_vtk
@pytest.mark.parametrize("m", [Template("{path}.ok"), Signals(re.compile(r"(.*)\.ok"), "$1")])
def test_a_marker_that_has_a_marker_is_no_file_with_replay(tmp_path, m):
    for n in ("a", "a.ok", "a.ok.ok"):
        write(tmp_path / n)
    files, why = marked(str(tmp_path), re.compile(".*"), m)
    assert [os.path.basename(i.path) for i in files] == ["a"] and why == {}


@needs_vtk
def test_the_marked_files_of_a_directory(tmp_path):
    for n in (10, 9, 8):
        write(tmp_path / f"s_{n}.txt", at=100)
        write(tmp_path / f"s_{n}.txt.ok", at=100)
    os.unlink(tmp_path / "s_9.txt.ok")
    write(tmp_path / "s_7.txt.ok")
    for m in (Template("{path}.ok"), Signals(re.compile(r"(.*)\.ok"), "$1")):
        files, why = marked(str(tmp_path), STEP, m)
        assert [i.step for i in files] in ([8, 10], [7, 8, 10]) and str(tmp_path / "s_9.txt") in why
