"""When following a directory stops, and what is still processed then."""
import os
import subprocess
import time
from types import SimpleNamespace

import pytest

from inshimtu2.catalyst_driver import SetupError
from inshimtu2.follow import Ending, follow
from inshimtu2.watch import Item


class Clock:
    now = 100.0

    def __call__(self):
        return self.now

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


def test_another_process_with_its_number_is_not_the_process():
    e = Ending(pid=os.getpid())
    assert e.reason(NEVER) is None
    e._started = b"1"
    assert "has ended" in e.reason(NEVER)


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


class Script:
    """A Watch whose looks give what ``looks`` says: (Items, waiting) or an error."""
    directory = "/out"

    def __init__(self, *looks):
        self.looks, self.waiting, self.lasts = list(looks), {}, []

    def scan(self, *, last=False):
        self.lasts.append(last)
        look = self.looks.pop(0) if len(self.looks) > 1 else self.looks[0]
        if isinstance(look, Exception):
            raise look
        items, self.waiting = look
        return items


def go(watch, stop_after, took=0.0, drain=5.0):
    """What follow() processed, said, and returned; stopped after so many looks."""
    clock, processed, said = Clock(), [], []

    def process(items):
        processed.extend(i.path for i in items)
        clock.now += took * len(items)
    ending = SimpleNamespace(reason=lambda w, listed: "enough" if len(w.lasts) >= stop_after else None)
    left = follow(watch, ending, process, said.append, drain=drain, clock=clock, sleep=clock.sleep)
    return processed, said, left


def test_what_is_there_at_the_stop_is_still_processed():
    """In a last look after the stop, and in further ones for a file that is not whole yet."""
    w = Script(([Item("a")], {}), ([Item("b")], {"c": "cut", "d": "cut"}), ([Item("c")], {"d": "cut"}),
               ([Item("d")], {}))
    assert go(w, 1) == (["a", "b", "c", "d"], ["stopping: enough"], {})
    assert w.lasts == [False, True, True, True]


def test_the_wait_ends_and_names_what_is_not_whole():
    processed, _, left = go(Script(([], {"c": "it is cut"})), 1)
    assert processed == [] and left == {"c": "it is cut"}


def test_what_the_scripts_take_does_not_use_up_the_wait():
    cut = {"c": "cut"}
    looks = [([], {})] + [([Item(str(n))], cut) for n in range(5)] + [([], cut)] * 3 + [([Item("c")], {})]
    processed, _, left = go(Script(*looks), 1, took=100.0)
    assert processed[-1] == "c" and left == {}


def test_a_directory_that_cannot_be_listed():
    """Said once; and at the end it is not a run without files."""
    gone = FileNotFoundError(2, "No such file or directory", "/out")
    processed, said, left = go(Script(gone, gone, ([Item("a")], {}), gone, ([], {})), 5)
    assert processed == ["a"] and left == {}
    assert said == ["cannot list /out: No such file or directory (trying again)"] * 2 + ["stopping: enough"]
    _, _, left = go(Script(([], {"b": "cut"}), gone), 1)
    assert left == {"b": "cut", "/out": "cannot be listed: No such file or directory"}
