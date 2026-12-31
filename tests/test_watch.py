"""Following a directory: each writing of a file once, and only when it is whole."""
import errno
import os
import re
import time

import pytest

from conftest import needs_vtk
from inshimtu2.marker import Signals, Template
from inshimtu2.watch import Watch, identity, match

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


def tick():
    """The clock of the file system's time stamps may go on only every 10 ms."""
    time.sleep(0.05)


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


def test_a_file_that_was_given_is_new_again_once_it_is_written_touched_or_replaced(tmp_path, follow):
    w, look = follow()
    for n in range(1, 6):
        text(tmp_path / f"s_{n}.txt")
    assert [len(look()), len(look()), len(look())] == [0, 5, 0]
    for _ in range(2):                                       # (each time)
        tick()
        text(tmp_path / "s_1.txt", "written again\n")
        (tmp_path / "s_2.txt").touch()
        s = os.stat(tmp_path / "s_3.txt")
        os.utime(text(tmp_path / "new"), ns=(s.st_atime_ns, s.st_mtime_ns))        # (the same size and time)
        os.replace(tmp_path / "new", tmp_path / "s_3.txt")
        (tmp_path / "s_4.txt").unlink()
        tick()
        assert look() == [] and len(w.waiting) == 3 and w.found_at == w.listed_at        # (--idle counts from here)
        text(tmp_path / "s_4.txt")
        assert [look(), look(), look()] == [["s_1.txt", "s_2.txt", "s_3.txt"], ["s_4.txt"], []]


@pytest.mark.parametrize("given", [False, True])
def test_any_change_makes_a_file_new(tmp_path, follow, given):
    """A touch; also a writing that keeps the size and the time, as cp -p does."""
    def write():
        for n in (1, 2, 3, 4, 5):
            os.utime(text(tmp_path / f"s_{n}.txt", "old\n"), (5, 5))
    if given:
        _, look = follow()
        write()
        assert len(look() + look() + look()) == 5
    else:                                                    # (there at the start)
        write()
        _, look = follow()
    tick()
    (tmp_path / "s_1.txt").touch()
    with open(tmp_path / "s_2.txt", "r+") as f:
        f.write("new\n")
    os.utime(tmp_path / "s_2.txt", (5, 5))
    os.chmod(tmp_path / "s_3.txt", 0o600)
    os.link(tmp_path / "s_4.txt", tmp_path / "backup")
    assert sorted(look() + look() + look() + look()) == [f"s_{n}.txt" for n in (1, 2, 3, 4)]      # (not s_5)


def test_a_file_that_was_given_and_cannot_be_looked_at_for_a_moment_is_not_new(tmp_path, follow, monkeypatch):
    from inshimtu2 import watch
    _, look = follow()
    text(tmp_path / "s_1.txt")
    assert [look(), look()] == [[], ["s_1.txt"]]
    with monkeypatch.context() as m:
        m.setattr(watch, "identity", lambda path, **_: None)
        assert look() == []
    assert [look(), look()] == [[], []]


def test_a_file_that_was_taken_back_comes_first(tmp_path, follow):
    """The one that waits longest. Of some that are written again and again, else, the last would never be processed."""
    w, look = follow()
    for n in range(4):
        text(tmp_path / f"s_{n}.txt")
    order = []
    for _ in range(8):                                       # (while one is processed the others change)
        first, *others = look() + look()
        assert len(others) == 3
        order.append(first)
        for name in others:
            w.again(str(tmp_path / name))
        tick()
        (tmp_path / first).touch()
    assert order == [f"s_{n}.txt" for n in (0, 1, 2, 3)] * 2


@pytest.mark.parametrize("missing", ["the look", "the listing"])
def test_what_is_missing_for_a_moment_at_the_stop_is_looked_at_again(tmp_path, monkeypatch, missing):
    """One look does not settle it; but what was deleted is not waited for."""
    a, b = tmp_path / "s_1.txt", tmp_path / "s_2.txt"
    for f in (a, b):
        text(f, "# old\n")
    w = Watch(str(tmp_path), re.compile(r"s_(\d+)\..*"), settle=0, clock=lambda: 0)
    assert w.scan() == []
    text(a, "# new and longer\n")
    with monkeypatch.context() as m:
        if missing == "the look":
            m.setattr("inshimtu2.watch.identity", lambda path, **how: None)
        else:
            m.setattr("inshimtu2.watch.there", lambda *_: [])
        assert w.scan(last=True) == [] and w.waiting == {}
    b.unlink()
    assert [i.path for i in w.scan() + w.scan()] == [str(a)] and w.waiting == {} and w.gone == []


@pytest.mark.parametrize("looks", [1, 3])
@pytest.mark.parametrize("marker", ["", ".ok"])
def test_processed_files_that_are_deleted_during_the_look_at_the_stop(tmp_path, monkeypatch, looks, marker):
    """Between the listing and the look at each: no failure (after a signal there is one look), and no warning."""
    names = [f"s_{n}.txt" for n in range(1, 5)]
    markers = Signals(re.compile(r"(.*)\.ok"), "$1") if marker else None
    w = Watch(str(tmp_path), re.compile(r"s_(\d+)\..*"), settle=0, markers=markers, clock=lambda: 0)
    for n in names:
        text(tmp_path / n)
        if marker:
            text(tmp_path / (n + marker))
    assert [os.path.basename(i.path) for i in w.scan() + w.scan()] == names
    listing = w._listed

    def listed():
        found = listing()
        for n in names[1:3]:
            if os.path.exists(tmp_path / n):
                os.unlink(tmp_path / n)
        return found
    monkeypatch.setattr(w, "_listed", listed)
    for _ in range(looks):
        assert w.scan(last=True) == [] and (w.waiting, w.gone, w.unsure) == ({}, [], set())


@pytest.mark.parametrize("markers", [None, Signals(re.compile(r"(.*)\.ok"), "$1")])
def test_a_link_to_nothing_is_not_waited_for_at_the_stop(tmp_path, markers):
    """It is listed, but never there: at the start, or since its file, elsewhere, was deleted."""
    target = text(tmp_path / "target")
    for name in ("s_1.txt", "s_1.txt.ok", "s_2.txt"):
        (tmp_path / name).symlink_to(tmp_path / "nothing" if name == "s_1.txt" else target)
    w = Watch(str(tmp_path), re.compile(r"s_(\d+)\..*"), settle=0, markers=markers, clock=lambda: 0)
    target.unlink()
    assert w.scan(last=True) == [] and w.waiting == {}


def test_a_known_file_that_cannot_be_looked_at_at_the_stop_is_waited_for(tmp_path, follow, monkeypatch):
    """There is no later look that would find that it was written again."""
    w, look = follow()
    a = str(text(tmp_path / "s_1.txt"))
    assert [look(), look()] == [[], ["s_1.txt"]]
    tick()
    text(tmp_path / "s_1.txt", "written again\n")
    text(tmp_path / "s_2.txt")
    stat = os.stat

    def fails(path, **how):
        if path == a:
            raise OSError(errno.EIO, "Input/output error", path)
        return stat(path, **how)
    with monkeypatch.context() as m:
        m.setattr(os, "stat", fails)
        assert [look(last=True), look(last=True)] == [[], ["s_2.txt"]]      # (it holds up no other)
        assert w.waiting == {a: "it cannot be looked at: Input/output error"}
    assert [look(last=True), look(last=True)] == [[], ["s_1.txt"]]
    tick()
    text(tmp_path / "s_1.txt", "once more\n")
    assert [look(last=True), look(last=True)] == [[], []] and w.waiting == {}


def test_the_look_at_the_stop_opens_the_files(tmp_path, monkeypatch):
    """NFS may otherwise give the state of a minute ago: the last writing would be lost."""
    from test_reader import halves
    halves(tmp_path)
    clock, opened, os_open = Clock(), [], os.open
    text(tmp_path / "t.pvti", (tmp_path / "s.pvti").read_text())
    w = Watch(str(tmp_path), re.compile(r".\.pvti"), given=[str(tmp_path / f"{n}.pvti") for n in "ts"], clock=clock)
    os.mkfifo(tmp_path / "pipe")
    os.replace(tmp_path / "pipe", tmp_path / "s_1.vti")      # (no wait for one that writes to it)
    monkeypatch.setattr(os, "open", lambda path, *a: opened.append(os.path.basename(path)) or os_open(path, *a))
    w._written_again(str(tmp_path / "t.pvti"), False)
    assert opened == []
    for n in "ts":
        w._written_again(str(tmp_path / f"{n}.pvti"), True)
    assert opened == ["t.pvti", "s.pvti", "s_0.vti", "s_1.vti"]       # (t is not the one given last)
    del opened[:]
    w.scan(last=True, fresh=False)
    assert opened == []


def test_a_piece_written_again_makes_its_parallel_file_new_again(tmp_path, follow):
    """The header may be written long before its pieces, over those of the step before."""
    from test_reader import halves
    w, look = follow(r"s\.pvti")
    halves(tmp_path)
    assert [look(), look()] == [[], ["s.pvti"]]
    whole = (tmp_path / "s_1.vti").read_bytes()
    (tmp_path / "s_1.vti").write_bytes(whole[:-20])
    assert look() == look() == [] and "s_1.vti: it does not end with" in w.waiting[str(tmp_path / "s.pvti")]
    (tmp_path / "s_1.vti").write_bytes(whole)
    assert [look(), look(), look()] == [[], ["s.pvti"], []]
    (tmp_path / "s_1.vti").unlink()                          # old output that is cleaned up
    assert [look(), look()] == [[], []]
    tick()
    (tmp_path / "s_1.vti").write_bytes(whole)
    assert [look(), look(), look()] == [[], ["s.pvti"], []]


def test_the_pieces_of_the_last_files_given_are_looked_at(tmp_path, follow, monkeypatch):
    """Not of all: that may be a million files at each look."""
    from test_reader import halves
    monkeypatch.setattr(Watch, "PIECES_OF", 2)
    header = open(halves(tmp_path)).read()
    w, look = follow(r"t_(\d)\.pvti")
    for n in (1, 2, 3):
        text(tmp_path / f"t_{n}.pvti", header)
        assert [look(), look()] == [[], [f"t_{n}.pvti"]]
    assert [len(w._known[str(tmp_path / f"t_{n}.pvti")]) for n in (1, 2, 3)] == [1, 3, 3]
    tick()
    (tmp_path / "s_0.vti").touch()
    assert [look(), look()] == [[], ["t_2.pvti", "t_3.pvti"]]
    tick()
    (tmp_path / "t_1.pvti").touch()
    assert [look(), look()] == [[], ["t_1.pvti"]]
    w = Watch(str(tmp_path), re.compile(".*"), given=[str(tmp_path / f"t_{n}.pvti") for n in (3, 1, 2)])
    assert [len(w._known[str(tmp_path / f"t_{n}.pvti")]) for n in (3, 1, 2)] == [1, 3, 3]


def test_after_the_stop_no_files_but_those_there_by_then(tmp_path, follow):
    """A simulation that goes on writing does not keep the run going for ever."""
    w, look = follow()
    text(tmp_path / "s_1.txt")
    assert w.scan() == [] and w.scan(last=True) == []
    text(tmp_path / "s_2.txt")
    assert [look(), look()] == [["s_1.txt"], []] and w.waiting == {}
    text(tmp_path / "s_1.txt", "written again\n")
    assert [look(last=True), look(last=True)] == [[], []] and w.waiting == {}


def test_what_is_written_again_right_after_the_look_at_the_stop_does_not_count(tmp_path, follow):
    """Of a file that was processed before, nor of one that was whole at that look."""
    w, look = follow()
    text(tmp_path / "s_1.txt")
    assert [look(), look()] == [[], ["s_1.txt"]]
    text(tmp_path / "s_2.txt")
    assert look() == []
    assert look(last=True) == ["s_2.txt"]
    tick()
    text(tmp_path / "s_1.txt", "written again\n")
    text(tmp_path / "s_2.txt", "written again\n")
    assert [look(last=True), look(last=True)] == [[], []] and w.waiting == {}


@pytest.mark.parametrize("marked", [False, True])
def test_what_is_written_again_after_the_look_at_the_stop_does_not_count_if_that_missed_something(tmp_path, marked):
    """An old file that never had a marker, or whose marker was removed: the run would wait, and fail."""
    text(tmp_path / "s_1.txt")
    w = Watch(str(tmp_path), re.compile(r"s_(\d+)\.txt"), settle=0, markers=Template("{path}.ok"), clock=lambda: 0)
    assert w.scan() == w.scan(last=True) == [] and w.waiting == {}
    text(tmp_path / "s_1.txt", "written again\n")
    if marked:
        text(tmp_path / "s_1.txt.ok")
    for _ in range(2):
        assert w.scan(last=True) == [] and w.waiting == {}


def test_what_is_written_again_before_the_stop_counts(tmp_path, follow):
    w, look = follow()
    text(tmp_path / "s_1.txt")
    assert [look(), look()] == [[], ["s_1.txt"]]
    text(tmp_path / "s_1.txt", "written again\n")
    assert look(last=True) == [] and list(w.waiting) == [str(tmp_path / "s_1.txt")]
    assert [look(last=True), look(last=True)] == [["s_1.txt"], []]


def test_when_the_last_new_file_was_found(tmp_path, follow):
    """Found, not whole: --idle does not start again with each look at it."""
    w, look = follow()
    assert look() == [] and (w.found_at, w.listed_at) == (None, 101)
    text(tmp_path / "s_1.txt")
    look()
    text(tmp_path / "s_1.txt", "more\n")
    look()
    assert (w.found_at, w.listed_at) == (103, 103)           # (it is still being written)
    look(0.5)
    assert (w.found_at, w.listed_at) == (103, 103.5)


def test_a_file_that_is_still_being_written_is_not_idle_time(tmp_path, follow):
    """One that takes longer than --idle, or that is written over again and again."""
    w, look = follow()
    for n in range(4):
        text(tmp_path / "s_1.txt", "x" * n)
        assert look() == [] and w.found_at == w.listed_at
    assert look() == ["s_1.txt"] and w.found_at == w.listed_at - 1


def test_very_many_files_that_were_given(tmp_path, monkeypatch):
    """It took the square of their number."""
    from inshimtu2 import watch
    paths = [str(tmp_path / f"s_{n}") for n in range(100000)]
    monkeypatch.setattr(watch, "there", lambda *_: [match(p, re.compile(".*")) for p in paths])
    monkeypatch.setattr(watch, "identity", lambda *_, **__: (1, 2, 3, 4))
    monkeypatch.setattr(watch, "pieces", lambda path: [])
    start = time.process_time()
    Watch(str(tmp_path), re.compile(".*"), given=paths)
    assert time.process_time() - start < 30


def test_a_file_that_was_processed_before_is_not_new(tmp_path):
    """Until it is written again; one that was not there yet is new when it comes."""
    for n in "ab":
        text(tmp_path / n)
    w = Watch(str(tmp_path), re.compile(".*"), given=[str(tmp_path / n) for n in "abd"], settle=0)
    assert w.skipped == []
    for n in "bcd":
        text(tmp_path / n, "written again\n")
    w.scan()
    assert [os.path.basename(i.path) for i in w.scan()] == ["b", "c", "d"]


def test_the_pieces_of_a_file_that_was_processed_before_count(tmp_path):
    from test_reader import halves
    w = Watch(str(tmp_path), re.compile(r".*\.pvti"), given=[halves(tmp_path)], settle=0)
    assert w.scan() == w.scan() == []
    tick()
    (tmp_path / "s_1.vti").touch()
    w.scan()
    assert [os.path.basename(i.path) for i in w.scan()] == ["s.pvti"]


def test_a_file_that_was_processed_before_is_known_by_another_path_too(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "link").symlink_to("out")
    for n in "ab":
        text(tmp_path / "out" / n)
    w = Watch(str(tmp_path / "out"), re.compile(".*"), given=[str(tmp_path / "link" / "a"), str(tmp_path / "b")],
              settle=0)
    assert w.skipped == [str(tmp_path / "out" / "b")]        # (another b)
    for n in "ba":
        text(tmp_path / "out" / n, "written again\n")
        w.scan()
        assert [i.path for i in w.scan()] == [str(tmp_path / "out" / n)]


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
    assert w.waiting == {f: "it has changed"} and list(w.owed) == [f]
    assert [look(), look(), look()] == [[], ["s_1.txt"], []] and not w.owed
    w.again(f)
    os.unlink(f)
    assert look() == [] and w.gone == [f] and list(w.owed) == [f]
    text(tmp_path / "s_1.txt")                               # (replaced, and not in one step)
    assert [look(), look()] == [[], ["s_1.txt"]] and not w.owed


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
        m.setattr(watch, "identity", lambda path, **_: None)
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
    for n in (1, 2, 3, 4):
        text(tmp_path / f"s_{n}.txt")
    os.utime(tmp_path / "s_1.txt", (4e9, 4e9))
    _, look = follow()
    assert look() == look() == []
    text(tmp_path / "s_2.txt", "written again\n")
    os.replace(text(tmp_path / "new"), tmp_path / "s_3.txt")
    os.utime(tmp_path / "s_4.txt", (5, 5))
    assert sorted(look() + look() + look()) == ["s_2.txt", "s_3.txt", "s_4.txt"]       # (s_4: whole seconds)


def test_a_file_that_does_not_tell_has_to_stay_the_same_for_a_while(tmp_path, follow):
    """Two looks within a moment say nothing, however many."""
    w, look = follow()
    f = text(tmp_path / "s_1.txt")
    for _ in range(20):
        assert look(0.01) == []
    text(f, "more, so it was not whole\n")
    assert [look(0.9), look(0.9)] == [[], []]
    assert look(0.2) == ["s_1.txt"]


@pytest.mark.parametrize("time", [None, (5, 5)], ids=["as it is", "whole seconds"])
@pytest.mark.parametrize("settle, looks, coarse", [(0, 1, 2), (3.5, 7, 9)])
def test_how_long_a_file_has_to_stay_the_same(tmp_path, settle, looks, coarse, time):
    """At least from one look to the next; a second more if its time does not tell more than that."""
    clock = Clock()
    w = Watch(str(tmp_path), re.compile(".*"), settle=settle, clock=clock)
    os.utime(text(tmp_path / "a"), time)
    if os.stat(tmp_path / "a").st_mtime_ns % 10**9 == 0:
        looks = coarse
    for _ in range(looks):
        assert w.scan() == []
        clock.now += 0.5
    assert len(w.scan()) == 1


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
        m.setattr(watch, "identity", lambda path, **_: None)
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
