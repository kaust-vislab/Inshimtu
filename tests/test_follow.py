"""When following a directory stops, and what is still processed then."""
import errno
import os
import signal
import subprocess
import time
from types import SimpleNamespace

import pytest

from inshimtu2.catalyst_driver import SetupError
from inshimtu2.follow import Ending, Stop, follow
from inshimtu2.watch import Item


class Clock:
    now = 100.0

    def __call__(self):
        return self.now

    by = None                                                # (as a Stop, too)

    def sleep(self, seconds):
        self.now += seconds


NEVER = SimpleNamespace(found_at=None, listed_at=None)


def test_the_done_file_appears_or_is_touched(tmp_path):
    done = tmp_path / "done"
    e = Ending(done=str(done))
    assert e.reason(NEVER) is None
    done.write_text("")
    assert "done file" in e.reason(NEVER)
    e = Ending(done=str(done))                               # (there already: not a stop)
    assert e.reason(NEVER) is None
    os.utime(done, (5, 5))
    assert "done file" in e.reason(NEVER)


def test_a_done_file_that_is_neither_written_nor_touched_is_no_stop(tmp_path):
    """New access rights or a further hard link (a backup makes some) do not say that the simulation is done."""
    done = tmp_path / "done"
    done.write_text("")
    e = Ending(done=str(done))
    time.sleep(0.05)                                         # (the clock of st_ctime may tick only each 10 ms)
    done.chmod(0o600)
    os.link(done, tmp_path / "backup")
    assert e.reason(NEVER) is None
    done.touch()
    assert "done file" in e.reason(NEVER)


def test_a_done_file_that_goes_away_is_no_stop_until_it_is_back(tmp_path):
    done = tmp_path / "done"
    done.write_text("")
    e = Ending(done=str(done))
    done.unlink()
    assert e.reason(NEVER) is None
    done.write_text("again")
    assert "done file" in e.reason(NEVER)


def test_a_done_file_that_cannot_be_looked_at_is_refused(tmp_path):
    (tmp_path / "loop").symlink_to("loop")
    with pytest.raises(SetupError, match="--done: cannot look at .*loop"):
        Ending(done=str(tmp_path / "loop"))
    with pytest.raises(SetupError, match="not a regular file"):
        Ending(done=str(tmp_path))
    Ending(done=str(tmp_path / "not_there_yet" / "done"))


def test_a_done_file_that_cannot_be_looked_at_for_a_moment_is_refused(tmp_path, monkeypatch):
    """Else it would be taken for a new one at the next look, and stop the run."""
    (tmp_path / "done").touch()
    stat, calls = os.stat, []

    def once(path, **how):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(5, "Input/output error", path)
        return stat(path, **how)
    monkeypatch.setattr(os, "stat", once)
    with pytest.raises(SetupError, match="cannot look at .*done: Input/output error"):
        Ending(done=str(tmp_path / "done"))


def test_the_process_has_ended():
    """Also while the one that started it has not taken note of that."""
    with subprocess.Popen(["cat"], stdin=subprocess.PIPE) as p:
        e = Ending(pid=p.pid)
        assert e.reason(NEVER) is None
        p.stdin.close()
        os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOWAIT)
        assert e.reason(NEVER) == f"process {p.pid} has ended"
        with pytest.raises(SetupError, match="no process"):
            Ending(pid=p.pid)
    assert e.reason(NEVER) == f"process {p.pid} has ended"


def test_a_process_whose_first_thread_has_ended_goes_on():
    code = """if True:
        import ctypes, sys, threading
        threading.Thread(target=sys.stdin.read).start()
        print("up", flush=True)
        ctypes.CDLL(None).pthread_exit(None)
    """
    with subprocess.Popen(["python3", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        e = Ending(pid=p.pid)
        p.stdout.readline()
        for _ in range(200):
            with open(f"/proc/{p.pid}/stat") as f:
                if f.read().rpartition(")")[2].split()[0] == "Z":
                    break
            time.sleep(0.05)
        else:
            pytest.fail("its first thread has not ended")
        assert e.reason(NEVER) is None


def test_the_process_is_watched_also_when_no_more_files_can_be_opened(monkeypatch):
    """After a script that leaks open files, say: it has not ended for that, and its end is still seen."""
    def fails(*_, **__):
        raise OSError(24, "Too many open files")
    with subprocess.Popen(["cat"], stdin=subprocess.PIPE) as p:
        e = Ending(pid=p.pid)
        with monkeypatch.context() as m:
            m.setattr(os, "open", fails)
            m.setattr("builtins.open", fails)
            assert e.reason(NEVER) is None
            with pytest.raises(SetupError, match="cannot look at process .*: Too many open files"):
                Ending(pid=p.pid)
            p.stdin.close()
            p.wait()
            assert e.reason(NEVER) == f"process {p.pid} has ended"


def test_a_process_that_has_ended_leaves_no_file_open():
    with subprocess.Popen(["true"]) as p:
        os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOWAIT)  # (a zombie: it is still in /proc)
        before = os.listdir("/proc/self/fd")
        with pytest.raises(SetupError, match=f"no process {p.pid} runs"):
            Ending(pid=p.pid)
        assert os.listdir("/proc/self/fd") == before


def test_idle_counts_from_the_last_file_that_was_found():
    clock = Clock()
    e = Ending(idle=10, clock=clock)
    assert e.reason(SimpleNamespace(found_at=None, listed_at=1e6)) is None      # none yet: the simulation starts
    assert e.reason(SimpleNamespace(found_at=100, listed_at=109)) is None
    clock.now = 1e6                                          # the scripts ran for long: that is not idle time
    assert e.reason(SimpleNamespace(found_at=100, listed_at=109)) is None
    assert e.reason(SimpleNamespace(found_at=100, listed_at=110)) == "no new file for 10 s"


def test_idle_is_not_judged_on_a_look_that_failed():
    clock = Clock()
    e = Ending(idle=10, clock=clock)
    long_ago = SimpleNamespace(found_at=0, listed_at=50)
    assert e.reason(long_ago, listed=False) is None
    clock.now += 9
    assert e.reason(long_ago, listed=False) is None
    clock.now += 1                                           # (but it does not go on for ever)
    assert "could not be listed" in e.reason(long_ago, listed=False)
    e.reason(SimpleNamespace(found_at=50, listed_at=50))     # one that worked: counted anew
    assert e.reason(long_ago, listed=False) is None


def test_a_signal_is_noted_and_ends_a_wait(monkeypatch):
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    start = time.monotonic()
    with Stop() as stop:
        stop.sleep(0.3)
        assert stop.by is None and time.monotonic() - start >= 0.3
        with monkeypatch.context() as m:                     # (a second one a second later would end pytest)
            m.setattr(time, "monotonic", Clock())
            signal.raise_signal(signal.SIGTERM)              # (to this process only)
            signal.raise_signal(signal.SIGINT)
        stop.sleep(100)
    assert stop.by == "SIGTERM" and time.monotonic() - start < 50
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before


def test_a_signal_does_not_need_standard_error(monkeypatch):
    """With `2>&1 | tee log`, Ctrl-C ends tee, too: the step must not get the error of that."""
    def gone(*_):
        raise BrokenPipeError(32, "Broken pipe")
    with Stop() as stop:
        monkeypatch.setattr(os, "write", gone)
        signal.raise_signal(signal.SIGINT)
    assert stop.by == "SIGINT"


def test_a_second_signal_ends_the_run_at_once(monkeypatch):
    """A second later: one that came through the launcher, too, is still the first."""
    sent, clock = [], Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    with Stop() as stop:
        signal.raise_signal(signal.SIGINT)
        monkeypatch.setattr(signal, "raise_signal", sent.append)
        clock.now += 0.9
        stop._note(signal.SIGINT, None)
        assert sent == []
        clock.now += 0.1
        stop._note(signal.SIGTERM, None)
        assert sent == [signal.SIGTERM] and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_what_a_signal_does_afterwards():
    both = signal.SIGTERM, signal.SIGINT
    before = [signal.getsignal(s) for s in both]
    try:
        for after, then in ((signal.SIG_IGN, signal.SIG_IGN), (None, signal.SIG_IGN),
                            (signal.SIG_DFL, signal.SIG_DFL), (None, signal.SIG_DFL)):
            with Stop(after):
                pass
            assert [signal.getsignal(s) for s in both] == [then, then], (after, then)
    finally:
        for s, handler in zip(both, before, strict=True):
            signal.signal(s, handler)


class Script:
    """A Watch whose looks give what ``looks`` says: (Items, waiting) or an error."""
    directory = "/out"

    def __init__(self, *looks):
        self.looks, self.waiting, self.gone, self.lasts = list(looks), {}, [], []
        self.owed, self.unsure, self.fresh = set(), set(), []

    def scan(self, *, last=False, fresh=True):
        self.lasts.append(last)
        self.fresh.append(fresh)
        look = self.looks.pop(0) if len(self.looks) > 1 else self.looks[0]
        if isinstance(look, Exception):
            raise look
        items, self.waiting = look
        return items


def go(watch, stop_after, took=0.0, drain=5.0, signal_after=None, level=(None, "warning")):
    """What follow() processed, said, and returned; stopped after so many looks."""
    clock, processed, said = Clock(), [], []

    def process(items):
        processed.extend(i.path for i in items)
        if len(watch.lasts) == signal_after:
            clock.by = "SIGTERM"
        clock.now += took * len(items)
    ending = SimpleNamespace(reason=lambda w, listed: "enough" if len(w.lasts) >= stop_after else None)

    def say(message, at=None):
        if at in level:
            said.append(message)
    left = follow(watch, ending, process, say, clock, drain=drain, clock=clock)
    return processed, said, left


def test_what_is_there_at_the_stop_is_still_processed():
    """In a last look after the stop, and in further ones for a file that is not whole yet."""
    w = Script(([Item("a")], {}), ([Item("b")], {"c": "cut", "d": "cut"}), ([Item("c")], {"d": "cut"}),
               ([Item("d")], {}))
    assert go(w, 1) == (["a", "b", "c", "d"], ["stopping: enough"], {})
    assert w.lasts == [False, True, True, True]


def test_the_time_between_two_looks():
    """After the stop at most a second: else there may be too few of them in the wait."""
    for poll, times in ((0.25, [100, 100.25, 100.5, 100.5, 100.75]), (30, [100, 130, 160, 160, 161])):
        w, clock, looks = Script(*[([], {"c": "cut"})] * 4, ([], {})), Clock(), []
        scan = w.scan
        w.scan = lambda looks=looks, scan=scan, clock=clock, **k: looks.append(clock.now) or scan(**k)
        ending = SimpleNamespace(reason=lambda w, **_: "enough" if len(w.lasts) == 3 else None)
        follow(w, ending, lambda _: None, lambda *_: None, clock, poll=poll, drain=5.0, clock=clock)
        assert looks == times


def test_the_stop_does_not_wait_for_the_next_look():
    clock, looks = Clock(), []
    w = SimpleNamespace(directory="", waiting={}, unsure=set(), gone=[], owed={},
                        scan=lambda **k: looks.append(clock.now) or [])
    ending = SimpleNamespace(reason=lambda w, **_: "enough" if clock.now >= 642.5 else None)
    follow(w, ending, lambda _: None, lambda *_: None, clock, poll=500, clock=clock)
    assert looks == [100, 600, 643, 644]


@pytest.mark.parametrize("poll", [30, 1])
def test_one_look_that_fails_does_not_end_the_run(poll):
    """However long it is to the next one: --idle needs two."""
    clock, looks = Clock(), []

    def scan(**_):
        looks.append(clock.now)
        if len(looks) in (1, 3, 4):
            raise OSError(5, "Input/output error")
        return []
    said = []
    w = SimpleNamespace(directory="/out", waiting={}, unsure=set(), gone=[], owed={}, scan=scan,
                        found_at=None, listed_at=None)
    follow(w, Ending(idle=poll / 2, clock=clock), lambda _: None, lambda m, *_: said.append(m), clock, poll=poll,
           clock=clock)
    assert looks[:4] == [100, 100 + poll, 100 + 2 * poll, 100 + 3 * poll]
    assert f"stopping: the directory could not be listed for {poll / 2:g} s" in said


def test_there_are_two_looks_after_the_stop():
    """In one of them a file may be missing for a moment; also one that is waited for."""
    cut = ([], {"a": "cut"})
    for looks in ([([], {}), ([], {}), ([Item("a")], {})], [cut, cut, "gone", ([Item("a")], {})]):
        w = Script(*looks)
        scan = w.scan

        def look(w=w, scan=scan, **how):
            gone = w.looks[0] == "gone"
            if gone:
                w.looks[0] = ([], {})
            items = scan(**how)
            w.gone = ["a"] * gone
            return items
        w.scan = look
        assert go(w, 1)[0] == ["a"] and len(w.lasts) == len(looks)


def test_a_listing_that_fails_is_not_one_of_the_two_looks():
    error = OSError(5, "Input/output error")
    w = Script(([], {}), error, ([], {}), ([Item("a")], {}))
    assert go(w, 1)[0] == ["a"]
    w = Script(([], {}), error)                              # (but it does not go on for ever)
    assert list(go(w, 1, drain=0)[2]) == ["/out"] and len(w.lasts) == 3


@pytest.mark.parametrize("drain", [0, 60])
def test_a_directory_that_is_gone_after_a_look_that_left_nothing_is_no_failure(drain):
    """A job script may move the output away as soon as the simulation has ended."""
    error = OSError(2, "No such file or directory")
    w = Script(([], {}), ([Item("a")], {}), error)
    said = ["stopping: enough", "cannot list /out once more: No such file or directory"]
    assert go(w, 1, drain=drain) == (["a"], said, {}) and len(w.lasts) == (3 if drain == 0 else 62)
    w = Script(([], {}), ([], {"a": "cut"}), error)
    assert list(go(w, 1, drain=drain)[2]) == ["a", "/out"]
    assert list(go(Script(([], {}), error), 1, drain=drain)[2]) == ["/out"]           # (no look since the stop)


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ENOTDIR, errno.EIO, errno.ESTALE, errno.ETIMEDOUT])
def test_a_directory_that_cannot_be_listed_once_more_is_tried_again(code):
    """The first look may have missed a file."""
    error = OSError(code, "no answer")
    assert go(Script(([], {}), ([], {}), error, error, ([Item("a")], {}), ([], {})), 1)[::2] == (["a"], {})
    left = {} if code in (errno.ENOENT, errno.ENOTDIR) else {"/out": "cannot be listed: no answer"}
    assert go(Script(([], {}), ([], {}), error), 1)[2] == left


def test_after_a_signal_the_files_are_not_opened():
    """There may be very many, and little time: the job ends."""
    looks = [([Item("a")], {}), ([], {"c": "cut"}), ([], {})]
    w = Script(*looks)
    go(w, 9, signal_after=1)
    assert (w.lasts, w.fresh) == ([False, True], [True, False])
    w = Script(*looks)
    go(w, 1)
    assert (w.lasts, w.fresh) == ([False, True, True], [True, True, True])


def test_after_a_signal_there_is_one_last_look_and_no_wait():
    """The last look names what is there; ``process`` runs none of it (test_cli.py)."""
    cut = ([], {"c": "cut"})
    processed, said, left = go(Script(([Item("a")], {}), ([Item("b")], {"c": "cut"}), cut), 99, signal_after=1)
    assert (processed, said, left) == (["a", "b"], ["stopping: signal SIGTERM"], {"c": "cut"})
    w = Script(*[cut] * 9)                                   # during the wait after another stop: it is over
    said = ["stopping: enough", "signal SIGTERM: not waiting any longer"]
    assert go(w, 1, signal_after=3) == ([], said, {"c": "cut"}) and len(w.lasts) == 3


def test_why_a_file_is_waited_for_is_said_once():
    looks = [([], {"c": "empty"})] * 3 + [([], {"c": "cut"})] * 3
    for stop_after in (6, 1):                                # (in the wait after the stop, too)
        said = go(Script(*looks), stop_after, level=["debug"])[1]
        assert said == ["waiting for c: empty", "waiting for c: cut"]
    said = go(Script(([Item("a")], {"c": "cut"}), ([], {})), 1, level=["trace"])[1]
    assert said == ["looked at /out: whole now 1, not whole 1"] + ["looked at /out: whole now 0, not whole 0"] * 2


def test_the_wait_ends_and_names_what_is_not_whole():
    processed, _, left = go(Script(([], {"c": "it is cut"})), 1)
    assert processed == [] and left == {"c": "it is cut"}


def test_a_processed_file_that_may_only_have_been_deleted_is_no_failure():
    """A script deletes what was processed, then a second signal for it comes: waited for, and named."""
    for signal_after, looks in ((None, 7), (1, 2)):
        w = Script(([], {"a": "it is not there", "b": "it is not there", "c": "it is cut"}))
        w.unsure = {"a", "b", "d"}
        _, said, left = go(w, 1 if signal_after is None else 9, signal_after=signal_after)
        assert left == {"c": "it is cut"} and said[-1].startswith("deleted since, or written again")
        assert said[-1].endswith(": a to b, 2 files") and len(said) == 2
        assert len(w.lasts) == looks


def test_very_many_processed_files_that_may_only_have_been_deleted():
    """The time was the square of their number."""
    paths = [f"s_{n}" for n in range(40000)]
    w = Script(([], dict.fromkeys(paths, "it is not there")))
    w.unsure = set(paths)
    start = time.process_time()
    assert go(w, 1)[2] == {} and time.process_time() - start < 5


def test_a_file_that_was_whole_and_is_gone_is_waited_for_too():
    """It may be about to be replaced; if it does not come back, it is named."""
    w = Script(([], {}))
    w.owed = {"b", "c"}
    assert go(w, 1)[2] == dict.fromkeys("bc", "it was deleted before its turn came") and len(w.lasts) == 7
    w = Script(([], {}))
    w.owed = {"b"}
    assert list(go(w, 9, signal_after=1)[2]) == ["b"] and w.lasts == [False, True]       # (not after a signal)
    w = Script(([], {}), ([], {}), ([], {}), ([Item("b")], {}))
    w.owed = {"b"}
    scan = w.scan

    def back(**k):
        items = scan(**k)
        w.owed -= {i.path for i in items}
        return items
    w.scan = back
    assert go(w, 1) == (["b"], ["stopping: enough"], {}) and len(w.lasts) == 4
    w = Script(([], {"c": "cut"}))
    w.owed = {"c"}
    assert go(w, 1)[2] == {"c": "cut"}                       # (still there: why it is not whole)


def test_what_the_scripts_take_does_not_use_up_the_wait():
    cut = {"c": "cut"}
    looks = [([], {})] + [([Item(str(n))], cut) for n in range(5)] + [([], cut)] * 3 + [([Item("c")], {})]
    processed, _, left = go(Script(*looks), 1, took=100.0)
    assert processed[-1] == "c" and left == {}


def test_a_file_that_changes_each_time_does_not_keep_the_wait_going():
    w, clock, reads = Script(([Item("c")], {})), Clock(), []

    def process(items):
        clock.now += 1
        reads.append(1)
        assert len(reads) < 100
        w.waiting = w.looks[0][1]
        w.waiting["c"] = "it has changed"                    # (Watch.again)
    ending = SimpleNamespace(reason=lambda *_, **__: "enough")
    assert follow(w, ending, process, lambda *_: None, clock, drain=5.0, clock=clock) == {"c": "it has changed"}


@pytest.mark.parametrize("second", [([], {"c": "cut"}), OSError(5, "Input/output error")])
def test_a_look_that_takes_long_does_not_use_up_the_wait(second):
    """On a file system that hangs, say; whether the look then works or not."""
    w, clock = Script(([], {"c": "cut"}), second, ([Item("c")], {}), ([], {})), Clock()
    scan, processed = w.scan, []

    def slow(**k):
        clock.now += 100
        return scan(**k)
    w.scan = slow
    ending = SimpleNamespace(reason=lambda *_, **__: "enough")
    left = follow(w, ending, processed.extend, lambda *_: None, clock, drain=5.0, clock=clock)
    assert (left, processed) == ({}, [Item("c")])


@pytest.mark.parametrize("between", [[], [([], {"c": "cut"})]])
def test_slow_looks_that_fail_again_do_use_up_the_wait(between):
    """A file system that is gone would hold the job for hours."""
    fails = OSError(110, "Connection timed out")
    w, clock = Script(fails, fails, *between, fails), Clock()
    scan = w.scan

    def slow(**k):
        clock.now += 100
        return scan(**k)
    w.scan = slow
    ending = SimpleNamespace(reason=lambda *_, **__: "enough")
    left = follow(w, ending, lambda _: None, lambda *_: None, clock, drain=60.0, clock=clock)
    assert left["/out"] == "cannot be listed: Connection timed out" and len(w.lasts) == 3 + len(between)


def test_a_slow_look_that_fails_counts_anew_after_a_file_became_whole():
    cut, fails = {"c": "cut"}, OSError(110, "Connection timed out")
    w, clock, processed = Script(([], cut), fails, ([Item("b")], cut), fails, ([Item("c")], {})), Clock(), []
    scan = w.scan

    def slow(**k):
        clock.now += 100
        return scan(**k)
    w.scan = slow
    ending = SimpleNamespace(reason=lambda *_, **__: "enough")
    left = follow(w, ending, processed.extend, lambda *_: None, clock, drain=60.0, clock=clock)
    assert (left, processed) == ({}, [Item("b"), Item("c")])


def test_a_directory_that_cannot_be_listed():
    """Said once; and at the end it is not a run without files."""
    gone = FileNotFoundError(2, "No such file or directory", "/out")
    processed, said, left = go(Script(gone, gone, ([Item("a")], {}), gone, ([], {})), 5)
    assert processed == ["a"] and left == {}
    assert said == ["cannot list /out: No such file or directory (trying again)"] * 2 + ["stopping: enough"]
    _, _, left = go(Script(([], {"b": "cut"}), gone), 1)
    assert left == {"b": "cut", "/out": "cannot be listed: No such file or directory"}
