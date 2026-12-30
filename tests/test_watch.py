"""Following a directory: each new file once, and only when it is whole."""
import errno
import os
import re
import time

import pytest

from conftest import needs_vtk
from inshimtu2.watch import Watch, identity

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

        def look(seconds=1.0, **how):
            clock.now += seconds
            return [os.path.basename(i.path) for i in w.scan(**how)]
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


def test_a_file_that_was_processed_before_is_known_by_another_path_too(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "link").symlink_to("out")
    for n in "ab":
        text(tmp_path / "out" / n)
    w = Watch(str(tmp_path / "out"), re.compile(".*"), given=[str(tmp_path / "link" / "a"), str(tmp_path / "b")],
              settle=0)
    assert w.skipped == [str(tmp_path / "out" / "b")]        # (another b)
    for n in "ab":
        text(tmp_path / "out" / n, "written again\n")
    w.scan()
    assert [i.path for i in w.scan()] == w.skipped


def test_what_a_look_takes_is_not_idle_time(tmp_path, follow, monkeypatch):
    """A file system that hangs holds up the simulation, too."""
    from inshimtu2 import watch
    w, look = follow()
    text(tmp_path / "s_1.txt")
    look()
    there = watch.there

    def hangs(*a):
        w.clock.now += 1000
        return there(*a)
    with monkeypatch.context() as m:
        m.setattr(watch, "there", hangs)
        look()
    look()
    assert w.listed_at - w.found_at == 2


def test_time_without_a_look_that_works_is_not_idle_time(tmp_path, follow, monkeypatch):
    """Nor one in which a file stayed the same: its writer was held up, too."""
    from inshimtu2 import watch
    w, look = follow()
    text(tmp_path / "s_1.txt")
    assert look() == []

    def fails(*a):
        w.clock.now += 5
        raise OSError(116, "Stale file handle")
    there = watch.there

    def hangs(*a):
        w.clock.now += 100
        return there(*a)
    with monkeypatch.context() as m:
        m.setattr(watch, "there", fails)
        for _ in range(9):
            with pytest.raises(OSError, match="Stale"):
                look(0.5)
    assert look(0.25) == [] and w.listed_at - w.found_at == 0.5
    with monkeypatch.context() as m:                         # (nor one that takes long and works)
        m.setattr(watch, "there", hangs)
        assert look(0.25) == [] and w.listed_at - w.found_at == 0.75
    assert look(0.25) == ["s_1.txt"] and w.listed_at - w.found_at == 1
    text(tmp_path / "s_2.txt")                               # each second look fails: it is given all the same
    given = look(0.5)
    for _ in range(3):
        with monkeypatch.context() as m, pytest.raises(OSError, match="Stale"):
            m.setattr(watch, "there", fails)
            look(0.5)
        given += look(0.5)
    assert given == ["s_2.txt"]


def test_a_file_that_goes_away_before_it_is_whole_is_told_once(tmp_path, follow):
    w, look = follow()
    text(tmp_path / "s_1.txt")
    assert look() == [] and w.gone == []
    (tmp_path / "s_1.txt").unlink()
    assert look() == [] and w.gone == [str(tmp_path / "s_1.txt")]
    assert look() == w.gone == []


def test_a_file_can_be_waited_for_again(tmp_path, follow):
    w, look = follow()
    f = str(text(tmp_path / "s_1.txt"))
    assert [look(), look()] == [[], ["s_1.txt"]]
    w.again(f)
    assert w.waiting == {f: "it has changed"} and w.owed == {f}
    assert [look(), look(), look()] == [[], ["s_1.txt"], []] and w.owed == set()
    w.again(f)
    os.unlink(f)
    assert look() == [] and w.gone == [f] and w.owed == {f}
    text(tmp_path / "s_1.txt")                               # (replaced, and not in one step)
    assert [look(), look()] == [[], ["s_1.txt"]] and w.owed == set()


def test_a_file_that_was_taken_back_counts_at_the_end_too_if_it_returns(tmp_path, follow):
    w, look = follow()
    f = str(text(tmp_path / "s_1.txt"))
    assert [look(), look()] == [[], ["s_1.txt"]]
    os.unlink(f)
    w.again(f)
    assert w.waiting == {f: "it went away"}
    assert look(last=True) == []
    text(tmp_path / "s_1.txt")
    text(tmp_path / "s_2.txt")                               # (this one comes too late)
    assert [look(last=True), look(last=True)] == [[], ["s_1.txt"]] and w.waiting == {}


def test_mounting_again_makes_no_file_new(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from inshimtu2 import watch
    f = str(text(tmp_path / "s_1.txt"))
    before, s = identity(f), os.stat(f)
    other = SimpleNamespace(**{n: getattr(s, n) for n in dir(s) if n.startswith("st_")})
    other.st_dev += 1
    monkeypatch.setattr(watch.os, "stat", lambda _: other)
    assert identity(f) == before


def test_a_file_there_at_the_start_that_cannot_be_looked_at_for_a_moment_is_not_new(tmp_path, follow, monkeypatch):
    from inshimtu2 import watch
    text(tmp_path / "s_1.txt")
    _, look = follow()
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path: None)
        assert look() == []
    assert [look(), look()] == [[], []]


def test_a_file_that_cannot_be_looked_at_at_the_start_is_an_error(tmp_path, monkeypatch):
    """Else it would be taken for a new one later, and its next writing be passed over."""
    text(tmp_path / "s_1.txt")
    stat = os.stat

    def fails(number):
        def look(path, **how):
            if str(path).endswith("s_1.txt"):
                raise OSError(number, os.strerror(number), path)
            return stat(path, **how)
        return look
    for number in (errno.EIO, errno.EACCES, errno.ESTALE):
        with monkeypatch.context() as m, pytest.raises(OSError, match="s_1.txt"):
            m.setattr(os, "stat", fails(number))
            Watch(str(tmp_path), re.compile(".*"))
    with monkeypatch.context() as m:                         # (its state does not matter if it is processed anyway)
        m.setattr(os, "stat", fails(errno.EIO))
        assert Watch(str(tmp_path), re.compile(".*"), given=[str(tmp_path / "s_1.txt")]).skipped == []
    with monkeypatch.context() as m:                         # deleted since it was listed: one that comes is new
        m.setattr(os, "stat", fails(errno.ENOENT))
        clock = Clock()
        w = Watch(str(tmp_path), re.compile(".*"), clock=clock)
    w.scan()
    clock.now += 1
    assert [os.path.basename(i.path) for i in w.scan()] == ["s_1.txt"]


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


def test_any_change_makes_a_file_new(tmp_path, follow):
    """A touch; also a writing that keeps the size and the time, as cp -p does."""
    for n in (1, 2, 3, 4):
        os.utime(text(tmp_path / f"s_{n}.txt", "old\n"), (5, 5))
    _, look = follow()
    time.sleep(0.05)                                         # (the clock of st_ctime may tick only each 10 ms)
    (tmp_path / "s_1.txt").touch()
    with open(tmp_path / "s_2.txt", "r+") as f:
        f.write("new\n")
    os.utime(tmp_path / "s_2.txt", (5, 5))
    os.chmod(tmp_path / "s_3.txt", 0o600)
    assert sorted(look() + look() + look() + look()) == ["s_1.txt", "s_2.txt", "s_3.txt"]      # (not s_4)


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
    assert [look(), look(0.5)] == [[], []]
    w.clock.now += 0.6
    item, = w.scan()
    assert item.found == {str(tmp_path / n): identity(str(tmp_path / n)) for n in whole}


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
    clock.now += 1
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
    (tmp_path / "s_5.txt").symlink_to(300 * "x")
    assert len(Watch(str(tmp_path), re.compile(r"s_(\d+)\..*")).skipped) == 3             # (no error at the start)
    text(tmp_path / "s_3.txt")
    os.chmod(text(tmp_path / "s_4.txt"), 0)
    look()
    assert "s_3.txt" in look()
    assert "symbolic links" in w.waiting[str(tmp_path / "s_1.txt")]
    assert w.waiting[str(tmp_path / "s_2.txt")] == "No such file or directory"
    text(tmp_path / "gone")
    assert [look(), look()] == [[], ["s_2.txt"]]
