import os
import subprocess
import sys

from inshimtu2.ending import Ending


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_done_file_appears(tmp_path):
    e = Ending(done=str(tmp_path / "done"))
    assert e.check() is None
    (tmp_path / "done").write_text("")
    assert "done file" in e.check()


def test_done_file_touched_when_it_already_existed(tmp_path):
    d = tmp_path / "done"
    d.write_text("")
    os.utime(d, (1, 1))
    e = Ending(done=str(d))
    assert e.check() is None
    os.utime(d, None)
    assert e.check() is not None


def test_pid_exit():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    e = Ending(pid=p.pid)
    assert e.check() is None
    p.kill()
    p.wait()
    assert "exited" in e.check()


def test_idle_counts_from_last_arrival():
    clock = Clock(100)
    e = Ending(idle=10, clock=clock)
    assert e.check(last_arrival=None) is None   # nothing arrived yet: keep waiting
    assert e.check(last_arrival=95) is None
    clock.t = 106
    assert "no new file" in e.check(last_arrival=95)


def test_reason_sticks():
    clock = Clock(100)
    e = Ending(idle=1, clock=clock)
    clock.t = 200
    r = e.check(last_arrival=0)
    assert r and e.check(last_arrival=199) == r
