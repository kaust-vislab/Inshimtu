"""Following a directory: each new file once, and only when it is whole."""
import os
import re

import pytest

from conftest import needs_vtk
from inshimtu2.watch import Watch

pytestmark = needs_vtk


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def follow(tmp_path):
    """follow(pattern): the Watch, and look(seconds): the names it gives after that time."""
    def go(pattern=r"s_(\d+)\..*"):
        clock = Clock()
        w = Watch(str(tmp_path), re.compile(pattern), settle=1.0, clock=clock)

        def look(seconds=1.0):
            clock.now += seconds
            return [os.path.basename(i.path) for i in w.scan()]
        return w, look
    return go


def text(path, content="# another format\n"):
    path.write_text(content)
    return path


def test_new_files_are_given_once_in_step_order(tmp_path, follow):
    w, look = follow()
    for n in (10, 9, 100):
        text(tmp_path / f"s_{n}.txt")
    text(tmp_path / "other.txt")
    (tmp_path / "s_1.txt").mkdir()
    os.mkfifo(tmp_path / "s_2.txt")
    assert look() == []
    assert set(w.waiting.values()) == {"it may still be written to"} and len(w.waiting) == 3
    assert look() == ["s_9.txt", "s_10.txt", "s_100.txt"] and w.waiting == {}
    text(tmp_path / "s_11.txt")
    assert [look(), look(), look()] == [[], ["s_11.txt"], []]
    text(tmp_path / "s_11.txt", "written again\n")
    os.replace(text(tmp_path / "new"), tmp_path / "s_9.txt")
    assert [look(), look()] == [[], []]


def test_after_the_stop_no_files_but_those_there_by_then(tmp_path, follow):
    """A simulation that goes on writing does not keep the run going for ever."""
    w, look = follow()
    text(tmp_path / "s_1.txt")
    assert w.scan() == [] and w.scan(last=True) == []
    text(tmp_path / "s_2.txt")
    assert [look(), look()] == [["s_1.txt"], []] and w.waiting == {}


def test_when_the_last_new_file_was_found(tmp_path, follow):
    """Found, not whole: --idle does not start again with each look at it."""
    w, look = follow()
    assert look() == [] and (w.found_at, w.listed_at) == (None, 101)
    text(tmp_path / "s_1.txt")
    look()
    text(tmp_path / "s_1.txt", "more\n")
    look()
    assert (w.found_at, w.listed_at) == (102, 103)


def test_a_file_that_was_processed_before_is_not_new(tmp_path):
    w = Watch(str(tmp_path), re.compile(".*"), given=[str(tmp_path / "a")], settle=0)
    for n in "ab":
        text(tmp_path / n)
    w.scan()
    assert [os.path.basename(i.path) for i in w.scan()] == ["b"]


def test_a_file_there_at_the_start_that_cannot_be_looked_at_for_a_moment_is_not_new(tmp_path, follow, monkeypatch):
    from inshimtu2 import watch
    text(tmp_path / "s_1.txt")
    _, look = follow()
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path: None)
        assert look() == []
    assert [look(), look()] == [[], []]


def test_a_file_there_at_the_start_is_new_only_once_it_changes(tmp_path, follow):
    """As in the C++ version. (Not by its time against this computer's clock:
    a file system's clock may be another.)"""
    for n in (1, 2, 3):
        text(tmp_path / f"s_{n}.txt")
    os.utime(tmp_path / "s_1.txt", (4e9, 4e9))
    _, look = follow()
    assert look() == look() == []
    text(tmp_path / "s_2.txt", "written again\n")
    os.replace(text(tmp_path / "new"), tmp_path / "s_3.txt")
    assert [look(), look()] == [[], ["s_2.txt", "s_3.txt"]]


def test_a_file_that_does_not_tell_has_to_stay_the_same_for_a_while(tmp_path, follow):
    """Two looks within a moment say nothing, however many."""
    w, look = follow()
    f = text(tmp_path / "s_1.txt")
    for _ in range(20):
        assert look(0.01) == []
    text(f, "more, so it was not whole\n")
    assert [look(0.9), look(0.9)] == [[], []]
    assert look(0.2) == ["s_1.txt"]


def test_a_vtk_file_waits_for_its_last_tag_and_its_pieces(tmp_path, follow):
    from test_reader import halves
    w, look = follow(r"s\.pvti")
    halves(tmp_path)
    whole = {n: (tmp_path / n).read_bytes() for n in ("s.pvti", "s_0.vti", "s_1.vti")}
    for n in whole:
        (tmp_path / n).unlink()
    for name in whole:
        (tmp_path / name).write_bytes(whole[name][:-20])
        assert look() == look() == []
        why, = w.waiting.values()
        assert "does not end with </VTKFile>" in why and (name == "s.pvti" or name in why)
        (tmp_path / name).write_bytes(whole[name])
    assert [look(), look(0.5), look(0.6)] == [[], [], ["s.pvti"]]


def test_a_piece_written_over_in_place_starts_the_wait_again(tmp_path, follow):
    """It ends with the last tag of the piece that was there before."""
    from test_reader import halves
    _, look = follow(r"s\.pvti")
    halves(tmp_path)
    assert look() == []
    with open(tmp_path / "s_1.vti", "r+b") as f:
        f.write(b"<VTKFile ")
    os.utime(tmp_path / "s_1.vti", (1, 1))
    assert [look(), look()] == [[], ["s.pvti"]]


def test_whole_seconds_as_time_stamps_need_a_second_more(tmp_path, follow):
    """A write in the same second as the one before it cannot be seen."""
    _, look = follow()
    f = text(tmp_path / "s_1.txt")
    os.utime(f, (5, 5))
    assert [look(0.05), look(1.01), look(0.9)] == [[], [], []]
    assert look(0.1) == ["s_1.txt"]


def test_a_slow_look_is_no_time_that_a_file_stayed_the_same(tmp_path, follow, monkeypatch):
    from inshimtu2 import watch
    w, look = follow()
    text(tmp_path / "s_1.txt")
    lacks = watch.lacks

    def slow(path):
        w.clock.now += 5
        return lacks(path)
    monkeypatch.setattr(watch, "lacks", slow)
    assert [look(0), look(0), look(1)] == [[], [], ["s_1.txt"]]


def test_a_file_whose_state_cannot_be_told_is_not_given(tmp_path, follow, monkeypatch):
    from inshimtu2 import watch
    _, look = follow()
    text(tmp_path / "s_1.txt")
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path: None)
        assert [look(), look(), look()] == [[], [], []]
    assert [look(), look()] == [[], ["s_1.txt"]]


def test_an_error_in_a_look_loses_no_file(tmp_path, follow, monkeypatch):
    from inshimtu2 import watch
    _, look = follow()
    for n in (1, 2, 3):
        text(tmp_path / f"s_{n}.txt")
    look()
    lacks = watch.lacks
    with monkeypatch.context() as m:
        m.setattr(watch, "lacks", lambda path: lacks(path) if "s_2" not in path else 1 / 0)
        with pytest.raises(ZeroDivisionError):
            look()
    assert look() == ["s_1.txt", "s_2.txt", "s_3.txt"]


def test_a_directory_that_cannot_be_listed_is_not_an_empty_one(tmp_path, follow):
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        Watch(str(out), re.compile(".*"))
    out.mkdir()
    clock = Clock()
    w = Watch(str(out), re.compile(".*"), clock=clock)
    text(out / "a")
    assert w.scan() == []
    os.rename(out, tmp_path / "away")
    with pytest.raises(FileNotFoundError):
        w.scan()
    assert list(w.waiting) == [str(out / "a")]
    os.rename(tmp_path / "away", out)
    clock.now += 1
    assert [os.path.basename(i.path) for i in w.scan()] == ["a"]


def test_an_entry_that_cannot_be_looked_at_holds_up_only_itself(tmp_path, follow):
    w, look = follow()
    (tmp_path / "other").symlink_to("other")
    (tmp_path / "s_1.txt").symlink_to("s_1.txt")
    (tmp_path / "s_2.txt").symlink_to("gone")
    text(tmp_path / "s_3.txt")
    os.chmod(text(tmp_path / "s_4.txt"), 0)
    look()
    assert "s_3.txt" in look()
    assert "symbolic links" in w.waiting[str(tmp_path / "s_1.txt")]
    assert w.waiting[str(tmp_path / "s_2.txt")] == "No such file or directory"
    text(tmp_path / "gone")
    assert [look(), look()] == [[], ["s_2.txt"]]
