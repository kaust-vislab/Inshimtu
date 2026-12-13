"""File discovery and readiness (no VTK needed)."""
import os
import time

from inshimtu2.watch import Watcher, piece_files, xml_complete

XML = '<?xml version="1.0"?>\n<VTKFile type="ImageData">\n</VTKFile>\n'


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def write(path, text=XML, mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def test_step_from_group_and_named_groups(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    w2 = Watcher(str(tmp_path), r"b_s(?P<step>\d+)_t(?P<time>[\d.]+)\.vti", clock=clock)
    write(tmp_path / "a-7.vti", mtime=clock.t)
    write(tmp_path / "b_s3_t1.5.vti", mtime=clock.t)
    assert w.scan() == []                       # first sighting: not yet stable
    [it] = w.scan()
    assert it.step == 7 and it.time is None
    w2.scan()
    [it] = w2.scan()
    assert (it.step, it.time) == (3, 1.5)


def test_step_from_arrival_order_when_name_has_none(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"out\w+\.vti", clock=clock)
    write(tmp_path / "outB.vti", mtime=clock.t)
    w.scan()
    write(tmp_path / "outA.vti", mtime=clock.t)
    first = w.scan()
    second = w.scan()
    assert [(i.path.endswith("outB.vti"), i.step) for i in first] == [(True, 0)]
    assert [(i.path.endswith("outA.vti"), i.step) for i in second] == [(True, 1)]


def test_incomplete_xml_is_not_ready(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"s-(\d+)\.vti", clock=clock)
    write(tmp_path / "s-1.vti", XML[:-12], mtime=clock.t)   # no closing tag yet
    assert w.scan() == [] and w.scan() == []
    write(tmp_path / "s-1.vti", mtime=clock.t)
    w.scan()
    assert [i.step for i in w.scan()] == [1]


def test_parallel_header_waits_for_every_piece(tmp_path):
    clock = Clock()
    header = ('<?xml version="1.0"?>\n<VTKFile type="PImageData">\n'
              '<Piece Extent="0 1 0 1 0 1" Source="d/p_0.vti"/>\n'
              '<Piece Extent="1 2 0 1 0 1" Source="d/p_1.vti"/>\n</VTKFile>\n')
    w = Watcher(str(tmp_path), r"p-(\d+)\.pvti", clock=clock)
    write(tmp_path / "p-5.pvti", header, mtime=clock.t)
    write(tmp_path / "d" / "p_0.vti", mtime=clock.t)
    assert len(piece_files(str(tmp_path / "p-5.pvti"))) == 2
    assert w.scan() == [] and w.scan() == []
    write(tmp_path / "d" / "p_1.vti", mtime=clock.t)
    w.scan()
    [it] = w.scan()
    assert it.step == 5 and len(it.pieces) == 2


def test_growing_file_is_not_ready_until_unchanged_for_a_scan(tmp_path):
    clock = Clock()
    p = tmp_path / "g-1.raw"
    w = Watcher(str(tmp_path), r"g-(\d+)\.raw", clock=clock)
    write(p, "a", mtime=clock.t)
    assert w.scan() == []
    write(p, "ab", mtime=clock.t + 1)
    assert w.scan() == []                       # changed since the last scan
    assert [i.step for i in w.scan()] == [1]


def test_settle_seconds(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"g-(\d+)\.raw", settle=5, clock=clock)
    write(tmp_path / "g-1.raw", "x", mtime=clock.t)
    w.scan()
    clock.t += 4
    assert w.scan() == []
    clock.t += 1
    assert [i.step for i in w.scan()] == [1]


def test_file_clock_ahead_of_ours_still_becomes_ready(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"f-(\d+)\.raw", clock=clock)
    write(tmp_path / "f-1.raw", "x", mtime=clock.t + 3600)   # file server clock runs ahead
    w.scan()
    assert [i.step for i in w.scan()] == [1]


def test_marker(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"m-(\d+)\.raw", marker="{path}.done", clock=clock)
    write(tmp_path / "m-2.raw", "x", mtime=clock.t)
    assert w.scan() == [] and w.scan() == []
    write(tmp_path / "m-2.raw.done", "")
    assert [i.step for i in w.scan()] == [2]


def test_files_from_before_start_are_ignored_unless_existing(tmp_path):
    old = time.time() - 3600
    write(tmp_path / "o-1.vti", mtime=old)
    w = Watcher(str(tmp_path), r"o-(\d+)\.vti")
    w.scan()
    assert w.scan() == []
    w = Watcher(str(tmp_path), r"o-(\d+)\.vti", existing=True)
    w.scan()
    assert [i.step for i in w.scan()] == [1]


def test_force_skips_the_stability_wait_but_not_completeness(tmp_path):
    write(tmp_path / "r-2.vti")
    write(tmp_path / "r-1.vti")
    write(tmp_path / "r-3.vti", XML[:-12])
    w = Watcher(str(tmp_path), r"r-(\d+)\.vti", existing=True)
    assert [i.step for i in w.scan(force=True)] == [1, 2]
    assert [os.path.basename(p) for p in w.waiting()] == ["r-3.vti"]


def test_xml_complete(tmp_path):
    p = tmp_path / "x.vti"
    write(p)
    assert xml_complete(str(p))
    write(p, XML[:-12])
    assert not xml_complete(str(p))
    assert not xml_complete(str(tmp_path / "missing.vti"))


def test_new_file_with_old_mtime_is_still_new(tmp_path):
    w = Watcher(str(tmp_path), r"n-(\d+)\.vti")
    write(tmp_path / "n-1.vti", mtime=time.time() - 3600)  # file server clock runs behind
    w.scan()
    assert [i.step for i in w.scan()] == [1]


def test_rewritten_file_is_processed_again(tmp_path):
    clock = Clock()
    p = tmp_path / "last.vti"
    w = Watcher(str(tmp_path), r"last\.vti", clock=clock)
    write(p, mtime=clock.t)
    w.scan()
    assert [i.step for i in w.scan()] == [0]
    assert w.scan() == []                        # unchanged: not again
    write(p, XML + " ", mtime=clock.t + 10)      # the simulation overwrote it
    w.scan()
    assert [i.step for i in w.scan()] == [1]     # a new arrival, a new step


def test_marker_from_the_previous_write_does_not_count(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"m\.raw", marker="{path}.done", clock=clock)
    write(tmp_path / "m.raw", "1", mtime=100)
    write(tmp_path / "m.raw.done", "", mtime=101)
    assert [i.step for i in w.scan()] == [0]
    write(tmp_path / "m.raw", "22", mtime=200)   # rewritten; old marker still there
    assert w.scan() == []
    write(tmp_path / "m.raw.done", "", mtime=201)
    assert [i.step for i in w.scan()] == [1]
