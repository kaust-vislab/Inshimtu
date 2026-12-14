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


# -- more cases ------------------------------------------------------------
import pytest  # noqa: E402

from inshimtu2 import watch as watch_mod  # noqa: E402


def ready_now(w):
    """Two scans: the first records the signature, the second finds it unchanged."""
    w.scan()
    return w.scan()


def test_missing_directory_finds_nothing(tmp_path):
    w = Watcher(str(tmp_path / "not-yet"), r".*", clock=Clock())
    assert w.scan() == [] and w.waiting() == []


def test_directory_created_after_start_is_watched(tmp_path):
    clock = Clock()
    d = tmp_path / "later"
    w = Watcher(str(d), r"x-(\d+)\.raw", clock=clock)
    write(d / "x-1.raw", "a")
    assert [i.step for i in ready_now(w)] == [1]


def test_name_must_match_in_full(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    write(tmp_path / "a-1.vti.tmp")
    write(tmp_path / "xa-1.vti")
    assert ready_now(w) == []


def test_directory_named_like_a_file_is_ignored(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    (tmp_path / "a-1.vti").mkdir()
    assert ready_now(w) == []


def test_recursive_finds_files_in_subdirectories(tmp_path):
    clock = Clock()
    flat = Watcher(str(tmp_path), r"r-(\d+)\.raw", clock=clock)
    deep = Watcher(str(tmp_path), r"r-(\d+)\.raw", recursive=True, clock=clock)
    write(tmp_path / "a" / "b" / "r-4.raw", "z")
    assert ready_now(flat) == []
    [it] = ready_now(deep)
    assert it.step == 4 and it.path.endswith(os.path.join("a", "b", "r-4.raw"))


def test_items_come_sorted_by_step(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"s-(\d+)\.raw", clock=clock)
    for s in (30, 4, 100, 21):
        write(tmp_path / f"s-{s}.raw", "q")
    assert [i.step for i in ready_now(w)] == [4, 21, 30, 100]


def test_each_file_is_handed_out_once(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"o-(\d+)\.raw", clock=clock)
    write(tmp_path / "o-1.raw", "q")
    assert len(ready_now(w)) == 1
    assert w.scan() == [] and w.scan() == [] and w.waiting() == []


def test_waiting_lists_files_not_ready_yet(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"v-(\d+)\.vti", clock=clock)
    write(tmp_path / "v-1.vti", '<VTKFile type="ImageData">')     # still being written
    w.scan()
    assert [os.path.basename(p) for p in w.waiting()] == ["v-1.vti"]


def test_time_group_that_is_not_a_number_gives_no_time(tmp_path):
    """A pattern's time group can match text that is not a number: that file
    must still be processed, just without a time, not crash the scan."""
    clock = Clock()
    w = Watcher(str(tmp_path), r"t_(?P<step>\d+)_(?P<time>\w+)\.raw", clock=clock)
    write(tmp_path / "t_3_abc.raw", "q")
    write(tmp_path / "t_4_2.5.raw".replace("2.5", "25"), "q")
    items = ready_now(w)
    assert [(i.step, i.time) for i in items] == [(3, None), (4, 25.0)]


def test_step_group_that_is_not_a_number_falls_back_to_arrival_order(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"u_(?P<step>\w+)\.raw", clock=clock)
    write(tmp_path / "u_first.raw", "q")
    [it] = ready_now(w)
    assert it.step == 0


def test_a_named_time_group_is_not_taken_for_the_step(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"w_(?P<time>\d+)\.raw", clock=clock)
    write(tmp_path / "w_250.raw", "q")
    write(tmp_path / "w_500.raw", "q")
    items = ready_now(w)
    assert sorted(i.step for i in items) == [0, 1]      # arrival order, not the time
    assert sorted(i.time for i in items) == [250.0, 500.0]


def test_scientific_time(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"e_(?P<step>\d+)_t(?P<time>[-+.\deE]+)\.raw", clock=clock)
    write(tmp_path / "e_7_t1.5e-03.raw", "q")
    [it] = ready_now(w)
    assert it.time == pytest.approx(1.5e-3)


def test_marker_template_fields(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"k-(\d+)\.raw", marker="{dir}/ok/{stem}.{step}", clock=clock)
    write(tmp_path / "k-9.raw", "x", mtime=1)
    assert w.scan() == []
    write(tmp_path / "ok" / "k-9.9", "")
    assert [i.step for i in w.scan()] == [9]


def test_marker_also_waits_for_xml_to_be_complete(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"j-(\d+)\.vti", marker="{path}.done", clock=clock)
    write(tmp_path / "j-1.vti", '<VTKFile type="ImageData">', mtime=1)
    write(tmp_path / "j-1.vti.done", "")
    assert w.scan() == []


def test_force_waits_for_missing_pieces(tmp_path):
    clock = Clock()
    header = ('<VTKFile type="PImageData">\n<Piece Source="f_0.vti"/>\n'
              '<Piece Source="f_1.vti"/>\n</VTKFile>\n')
    write(tmp_path / "f-1.pvti", header)
    write(tmp_path / "f_0.vti")
    w = Watcher(str(tmp_path), r"f-(\d+)\.pvti", existing=True, clock=clock)
    assert w.scan(force=True) == []
    write(tmp_path / "f_1.vti")
    assert [i.step for i in w.scan(force=True)] == [1]


def test_file_vanishing_mid_scan_is_skipped(tmp_path, monkeypatch):
    clock = Clock()
    w = Watcher(str(tmp_path), r"g-(\d+)\.raw", clock=clock)
    write(tmp_path / "g-1.raw", "q")
    w.scan()
    real = watch_mod._stat

    def gone(path):
        os.remove(path)
        return real(path)
    monkeypatch.setattr(watch_mod, "_stat", gone)
    assert w.scan() == []


def test_existing_files_are_taken_when_asked(tmp_path):
    clock = Clock()
    write(tmp_path / "h-1.raw", "q")
    w = Watcher(str(tmp_path), r"h-(\d+)\.raw", existing=True, clock=clock)
    assert [i.step for i in ready_now(w)] == [1]


def test_first_seen_and_ready_at(tmp_path):
    clock = Clock(10)
    w = Watcher(str(tmp_path), r"i-(\d+)\.raw", settle=5, clock=clock)
    write(tmp_path / "i-1.raw", "q")
    w.scan()
    clock.t = 16
    [it] = w.scan()
    assert (it.first_seen, it.ready_at) == (10, 16)


def test_piece_sources_with_absolute_paths_and_subdirectories(tmp_path):
    absolute = tmp_path / "abs_0.vti"
    header = (f'<VTKFile type="PUnstructuredGrid">\n<Piece Source="{absolute}"/>\n'
              '<Piece Source="sub/rel_1.vtu"/>\n</VTKFile>\n')
    write(tmp_path / "q.pvtu", header)
    assert piece_files(str(tmp_path / "q.pvtu")) == [str(absolute), str(tmp_path / "sub" / "rel_1.vtu")]


def test_multiblock_waits_for_the_files_it_names(tmp_path):
    """A .vtm (and .vtpd/.vtpc) names its blocks' files with DataSet file=...;
    the header can be complete before those are."""
    clock = Clock()
    vtm = ('<VTKFile type="vtkMultiBlockDataSet">\n<vtkMultiBlockDataSet>\n'
           '<DataSet index="0" name="a" file="mb/mb_0.vtu"/>\n'
           '<DataSet index="1" name="b" file="mb/mb_1.vtu"/>\n'
           '</vtkMultiBlockDataSet>\n</VTKFile>\n')
    w = Watcher(str(tmp_path), r"mb-(\d+)\.vtm", clock=clock)
    write(tmp_path / "mb-3.vtm", vtm)
    write(tmp_path / "mb" / "mb_0.vtu")
    write(tmp_path / "mb" / "mb_1.vtu", '<VTKFile type="UnstructuredGrid">')   # half written
    assert ready_now(w) == []
    write(tmp_path / "mb" / "mb_1.vtu")
    [it] = ready_now(w)
    assert len(it.pieces) == 2


def test_xml_complete_ignores_trailing_whitespace_and_handles_tiny_files(tmp_path):
    write(tmp_path / "a.vti", "</VTKFile>\n\n   \n")
    write(tmp_path / "b.vti", "")
    assert xml_complete(str(tmp_path / "a.vti"))
    assert not xml_complete(str(tmp_path / "b.vti"))
    assert not xml_complete(str(tmp_path / "missing.vti"))


def test_without_a_step_in_the_name_files_go_in_name_order(tmp_path):
    clock = Clock()
    for n in ("c.raw", "a.raw", "b10.raw", "b9.raw"):
        write(tmp_path / n, "q")
    w = Watcher(str(tmp_path), r"\w+\.raw", existing=True, clock=clock)
    items = ready_now(w)
    assert [os.path.basename(i.path) for i in items] == ["a.raw", "b9.raw", "b10.raw", "c.raw"]
    assert [i.step for i in items] == [0, 1, 2, 3]


def test_a_marker_counts_once(tmp_path):
    """File clocks can put a rewritten file in the same second as the old marker:
    a marker that already released this name must change before it counts again."""
    clock = Clock()
    w = Watcher(str(tmp_path), r"n-(\d+)\.raw", marker="{path}.done", clock=clock)
    write(tmp_path / "n-1.raw", "first", mtime=100)
    write(tmp_path / "n-1.raw.done", "", mtime=100)
    assert [i.step for i in w.scan()] == [1]
    write(tmp_path / "n-1.raw", "second step", mtime=100)       # same second
    assert w.scan() == []
    write(tmp_path / "n-1.raw.done", "", mtime=101)
    assert [i.step for i in w.scan()] == [1]


PVTI = """<?xml version="1.0"?>
<VTKFile type="PImageData" version="0.1">
  <PImageData WholeExtent="0 1 0 1 0 1">
    {pieces}
  </PImageData>
</VTKFile>
"""


def test_piece_names_are_read_as_xml(tmp_path):
    """Single quotes, spaces around '=' and entities are all valid XML."""
    pieces = ("<Piece Extent='0 1 0 1 0 1' Source='a.vti'/>\n"
              '<Piece Source = "b c.vti"/>\n<Piece Source="p&amp;q.vti"/>')
    write(tmp_path / "h.pvti", PVTI.format(pieces=pieces))
    assert [os.path.basename(p) for p in piece_files(str(tmp_path / "h.pvti"))] == \
        ["a.vti", "b c.vti", "p&q.vti"]
    vtm = ('<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>'
           "<DataSet index='0' file='m/b0.vti'/></vtkMultiBlockDataSet></VTKFile>")
    write(tmp_path / "m.vtm", vtm)
    assert piece_files(str(tmp_path / "m.vtm")) == [os.path.join(str(tmp_path), "m/b0.vti")]


def test_single_quoted_piece_is_waited_for(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"h-(\d+)\.pvti", clock=clock)
    write(tmp_path / "h-1.pvti", PVTI.format(pieces="<Piece Source='h1.vti'/>"), mtime=clock.t)
    assert w.scan(force=True) == []                     # the piece is not there yet
    write(tmp_path / "h1.vti", mtime=clock.t)
    assert [it.step for it in w.scan(force=True)] == [1]


def test_pieces_rewritten_under_an_unchanged_header_are_a_new_step(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"state\.pvti", clock=clock)
    write(tmp_path / "s0.vti", mtime=clock.t)
    write(tmp_path / "state.pvti", PVTI.format(pieces='<Piece Source="s0.vti"/>'), mtime=clock.t)
    assert len(w.scan(force=True)) == 1
    assert w.scan(force=True) == []                     # unchanged: not again
    write(tmp_path / "s0.vti", XML + " ", mtime=clock.t + 5)   # only the piece changes
    assert len(w.scan(force=True)) == 1


def test_items_carry_the_generation_handed_out(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    write(tmp_path / "a-1.vti", mtime=clock.t)
    it = w.scan(force=True)[0]
    st = os.stat(tmp_path / "a-1.vti")
    assert it.stats[it.path] == (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def test_discovery_is_recorded_before_a_file_is_ready(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    assert w.last_discovery is None
    write(tmp_path / "a-1.vti", '<?xml version="1.0"?>\n<VTKFile>')    # never completes
    assert w.scan() == []
    assert w.last_discovery == clock.t


def test_atomic_replacement_with_the_same_size_and_time_is_new(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    write(tmp_path / "a-1.vti", mtime=clock.t)
    assert len(w.scan(force=True)) == 1
    write(tmp_path / "tmp", XML.replace("ImageData", "ImageDatA"), mtime=clock.t)  # same size
    os.replace(tmp_path / "tmp", tmp_path / "a-1.vti")
    assert len(w.scan(force=True)) == 1


def test_a_failed_hand_off_stays_pending(tmp_path, monkeypatch):
    from inshimtu2 import watch
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    write(tmp_path / "a-1.vti", mtime=clock.t)
    real = watch.stats

    def gone(files):
        raise FileNotFoundError(files[0])
    monkeypatch.setattr(watch, "stats", gone)
    assert w.scan(force=True) == []
    assert w.waiting() == [str(tmp_path / "a-1.vti")]       # not marked done
    monkeypatch.setattr(watch, "stats", real)
    assert len(w.scan(force=True)) == 1


def test_a_rewrite_between_check_and_hand_off_is_not_handed_out(tmp_path, monkeypatch):
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    write(tmp_path / "a-1.vti", mtime=clock.t)
    assert w.scan() == []                                   # first sighting
    clock.t += 1
    real = w._is_ready

    def then_rewrite(path, step, now):
        out = real(path, step, now)
        write(tmp_path / "a-1.vti", XML + "  ", mtime=clock.t + 7)   # after the check
        return out
    monkeypatch.setattr(w, "_is_ready", then_rewrite)
    assert w.scan() == []
    monkeypatch.setattr(w, "_is_ready", real)
    clock.t += 1
    assert w.scan() == []                                   # new generation: settle again
    clock.t += 1
    items = w.scan()
    assert len(items) == 1 and items[0].stats[items[0].path][2] == len(XML) + 2


def test_waiting_steps(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock)
    write(tmp_path / "a-3.vti", '<?xml version="1.0"?>\n<VTKFile>')
    assert w.waiting_steps() == [3]


@pytest.mark.parametrize("pattern,marker", [(r"m-(\d+)\.raw", "{path}.done"),
                                            (r"m-(\d+)\.raw", "{dir}/m.{step}.ok"),
                                            (r"m\.raw", "{path}.done")])
def test_a_marker_there_at_start_does_not_release_a_replacement(tmp_path, pattern, marker):
    """A file and its marker there at start are old. The file replaced with
    its time kept: the old marker must not release it; a new one does."""
    name = "m-7.raw" if "\\d" in pattern else "m.raw"
    mk = marker.format(path=str(tmp_path / name), dir=str(tmp_path), step=7, stem="")
    write(tmp_path / name, "1", mtime=100)
    write(mk, "", mtime=101)
    clock = Clock()
    w = Watcher(str(tmp_path), pattern, marker=marker, clock=clock)
    write(tmp_path / "tmp", "22", mtime=100)
    os.replace(tmp_path / "tmp", tmp_path / name)        # a new inode, the old time
    assert w.scan() == []
    os.remove(mk)
    write(mk, "", mtime=102)
    assert len(w.scan()) == 1


def test_numbering_by_arrival_is_not_used_up_by_files_there_at_start(tmp_path):
    write(tmp_path / "a.raw", "1")
    w = Watcher(str(tmp_path), r".*\.raw", marker="{path}.done", clock=Clock())
    write(tmp_path / "b.raw", "2", mtime=100)
    write(tmp_path / "b.raw.done", "", mtime=101)
    assert [i.step for i in w.scan()] == [0]


@pytest.mark.parametrize("mode", ["marker", "replay"])
def test_a_rewrite_between_check_and_hand_off_is_not_handed_out_in_any_mode(tmp_path, monkeypatch,
                                                                            mode):
    """Marker and replay modes keep no settle signature: the hand-off must
    still compare with what the check saw."""
    from inshimtu2 import watch
    clock = Clock()
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=clock,
                marker="{path}.done" if mode == "marker" else None)
    write(tmp_path / "a-1.vti", mtime=clock.t)
    write(tmp_path / "a-1.vti.done", "", mtime=clock.t + 1)
    check = "_is_ready" if mode == "marker" else "_complete_only"
    real = getattr(w, check)

    def then_rewrite(*args):
        out = real(*args)
        write(tmp_path / "a-1.vti", XML + "  ", mtime=clock.t + 2)   # after the check
        write(tmp_path / "a-1.vti.done", "", mtime=clock.t + 3)
        return out
    monkeypatch.setattr(w, check, then_rewrite)
    assert w.scan(force=mode == "replay") == []
    monkeypatch.setattr(w, check, real)
    items = w.scan(force=mode == "replay")
    assert [it.step for it in items] == [1]
    assert items[0].stats == watch.stats([str(tmp_path / "a-1.vti")])   # the new generation


def test_a_header_rewritten_while_its_pieces_are_listed_is_not_ready(tmp_path, monkeypatch):
    from inshimtu2 import watch
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", clock=Clock())
    write(tmp_path / "a-1.vti", mtime=1000)
    real = watch.piece_files

    def rewrite_after_listing(path):
        out = real(path)
        write(tmp_path / "a-1.vti", XML + "  ", mtime=2000)
        return out
    monkeypatch.setattr(watch, "piece_files", rewrite_after_listing)
    assert w.scan(force=True) == []


def test_replay_requires_a_configured_marker(tmp_path):
    """A run stopped mid-write can leave complete XML that was never released."""
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", marker="{path}.done", existing=True)
    write(tmp_path / "a-1.vti", mtime=1000)
    assert w.scan(force=True) == []
    write(tmp_path / "a-1.vti.done", "", mtime=1001)
    assert [it.step for it in w.scan(force=True)] == [1]


PVTI_OF = ('<?xml version="1.0"?>\n<VTKFile type="PImageData"><PImageData>'
           '{}</PImageData></VTKFile>\n')


def test_a_name_with_a_superscript_digit_does_not_stop_discovery(tmp_path):
    write(tmp_path / "f1²2.vti")                        # "²": isdigit, but not int()
    write(tmp_path / "a-1.vti")
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", existing=True)
    assert [it.step for it in w.scan(force=True)] == [1]


def test_the_closing_tag_must_end_the_file(tmp_path):
    from inshimtu2.watch import xml_complete
    write(tmp_path / "a.vti", '<VTKFile><!-- </VTKFile> -->\n<ImageData>')   # still open
    assert not xml_complete(str(tmp_path / "a.vti"))
    write(tmp_path / "b.vti", XML + "\n  \n")
    assert xml_complete(str(tmp_path / "b.vti"))


def test_a_header_replaced_while_the_start_snapshot_lists_its_pieces_stays_pending(tmp_path,
                                                                               monkeypatch):
    """The snapshot must not pair the new header with the old one's pieces:
    that would hide the new header for good."""
    from inshimtu2 import watch
    write(tmp_path / "a-1.pvti", PVTI_OF.format('<Piece Source="old.vti"/>'), mtime=1000)
    write(tmp_path / "old.vti")
    real = watch.piece_files

    def replaced_meanwhile(path):
        out = real(path)
        write(tmp_path / "a-1.pvti", PVTI_OF.format('<Piece Source="new.vti"/>'), mtime=2000)
        return out
    monkeypatch.setattr(watch, "piece_files", replaced_meanwhile)
    w = Watcher(str(tmp_path), r"a-(\d+)\.pvti")
    monkeypatch.setattr(watch, "piece_files", real)
    assert str(tmp_path / "a-1.pvti") not in w.done
    write(tmp_path / "new.vti")
    assert [it.step for it in w.scan(force=True)] == [1]


def test_much_trailing_white_space_after_the_tag_is_complete(tmp_path):
    from inshimtu2.watch import xml_complete
    write(tmp_path / "a.vti", XML + " " * 10000)
    assert xml_complete(str(tmp_path / "a.vti"))
    write(tmp_path / "b.vti", "<VTKFile>" + " " * 10000)
    assert not xml_complete(str(tmp_path / "b.vti"))
    write(tmp_path / "c.vti", "")
    assert not xml_complete(str(tmp_path / "c.vti"))


def test_a_formatted_step_marker_with_arrival_numbering_starts(tmp_path):
    """{step:04d} is a step field too: at start there is no step to fill in."""
    write(tmp_path / "m.raw")
    w = Watcher(str(tmp_path), r"m\.raw", marker="{path}.{step:04d}.done")
    assert w.scan() == []


def test_a_found_file_that_disappears_is_reported_once(tmp_path):
    write(tmp_path / "a-1.pvti", PVTI_OF.format('<Piece Source="missing.vti"/>'))
    w = Watcher(str(tmp_path), r"a-(\d+)\.pvti", existing=True)
    assert w.scan(force=True) == [] and w.vanished() == []
    os.remove(tmp_path / "a-1.pvti")
    assert w.vanished() == [str(tmp_path / "a-1.pvti")]
    assert w.vanished() == []


def test_a_handed_out_file_that_disappears_is_not_reported(tmp_path):
    write(tmp_path / "a-1.vti")
    w = Watcher(str(tmp_path), r"a-(\d+)\.vti", existing=True)
    assert len(w.scan(force=True)) == 1
    os.remove(tmp_path / "a-1.vti")
    assert w.vanished() == []


def test_a_file_that_comes_back_after_it_vanished_is_a_new_arrival(tmp_path):
    clock = Clock()
    w = Watcher(str(tmp_path), r"m\.raw", settle=5, clock=clock)
    write(tmp_path / "m.raw", "x")
    assert w.scan() == []                                        # found, settling
    os.remove(tmp_path / "m.raw")
    assert w.vanished() == [str(tmp_path / "m.raw")]
    write(tmp_path / "m.raw", "y")
    assert w.scan() == []
    clock.t += 10
    assert [it.step for it in w.scan()] == [1]                  # not the lost one's 0


@pytest.mark.parametrize("replay", [False, True])
def test_a_fifo_named_as_a_piece_never_blocks(tmp_path, replay):
    import threading
    os.mkfifo(tmp_path / "p.vti")
    write(tmp_path / "h.pvti", PVTI_OF.format('<Piece Source="p.vti"/>'))
    w = Watcher(str(tmp_path), r"h\.pvti", existing=True, settle=0)
    done = []

    def go():
        done.append(w.scan(force=True) if replay else (w.scan(), w.scan()))
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(10)
    assert done and not any(done[0])


def test_a_file_gone_and_back_with_the_same_stat_is_new(tmp_path, monkeypatch):
    """Found by the property test: a file handed out, removed, and a new one
    under its name that got the freed inode, the same size and the same mtime
    (one tick of a coarse clock) was taken for the one already handed out."""
    from inshimtu2 import watch
    f = tmp_path / "s_1.vti"
    write(f, XML)
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True)
    assert [it.step for it in w.scan(force=True)] == [1]
    same = watch._stat(str(f))
    real = watch._stat
    monkeypatch.setattr(watch, "_stat", lambda p, dir_fd=None: (
        same if p == str(f) else real(p, dir_fd=dir_fd)))
    f.unlink()
    assert w.scan(force=True) == []                  # it is gone: forgotten
    write(f, XML)                                    # back, with the same stat
    assert [it.step for it in w.scan(force=True)] == [1]


def test_a_fifo_in_a_headers_place_does_not_block(tmp_path):
    """Opening a FIFO waits for a writer: the parse would hang the run."""
    import threading
    os.mkfifo(tmp_path / "h-1.pvti")
    out = []

    def parse():
        try:
            piece_files(str(tmp_path / "h-1.pvti"))
        except (OSError, ValueError) as e:
            out.append(e)
    t = threading.Thread(target=parse, daemon=True)
    t.start()
    t.join(5)
    if t.is_alive():                       # unblock the thread before failing
        fd = os.open(tmp_path / "h-1.pvti", os.O_WRONLY | os.O_NONBLOCK)
        os.close(fd)
    assert not t.is_alive() and out


def test_step_inside_a_format_spec_counts(tmp_path):
    assert watch_mod._uses_step("{path:{step}}")
    assert not watch_mod._uses_step("{path:>{width}}")


def test_the_settle_time_starts_when_the_change_is_seen(tmp_path):
    """A scan that took long must not count as time the file sat unchanged."""
    clock = Clock()
    w = Watcher(str(tmp_path), r"g-(\d+)\.raw", settle=5, clock=clock)
    write(tmp_path / "g-1.raw", "x", mtime=clock.t)
    start = clock.t
    clock.t += 10                          # the scan began at start; it is now later
    w._is_ready(str(tmp_path / "g-1.raw"), 1, start)
    assert not w._is_ready(str(tmp_path / "g-1.raw"), 1, clock.t)[0]


def test_a_legacy_file_without_its_final_newline_is_read_once_it_stays_unchanged(tmp_path):
    """All its values are there, but the last one may still be being written
    ("0." of "0.5"): read once unchanged for UNTERMINATED_SETTLE by our clock."""
    from inshimtu2 import legacy
    clock = Clock()
    w = Watcher(str(tmp_path), r"s_(\d+)\.vtk", clock=clock)
    write(tmp_path / "s_1.vtk", "# vtk DataFile Version 4.2\nt\nASCII\nDATASET POLYDATA\n"
          "POINTS 1 float\n0 0 0.5", mtime=clock.t)
    assert w.scan() == []
    clock.t += legacy.UNTERMINATED_SETTLE - 0.5
    assert w.scan() == []
    clock.t += 1
    assert [i.step for i in w.scan()] == [1]


def test_a_file_replaced_before_the_first_scan_is_an_arrival(tmp_path):
    """--existing --idle: the producer replaces the one file there at the
    start before the first scan. The new one came after the start: --idle
    starts counting."""
    write(tmp_path / "s_1.vti")
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True)
    os.remove(tmp_path / "s_1.vti")
    write(tmp_path / "s_1.vti", "<VTKFile>new</VTKFile>")
    items = w.scan(force=True)
    assert [i.step for i in items] == [1] and not items[0].at_start
    assert w.last_discovery is not None


def test_files_there_at_the_start_are_handed_out_but_are_not_arrivals(tmp_path):
    """--existing: they are processed, but --idle and --slurm-job count only
    files that came after the start (a later one there is new)."""
    write(tmp_path / "s_1.vti")
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True)
    items = w.scan(force=True)
    assert [i.step for i in items] == [1] and items[0].at_start
    assert w.last_discovery is None
    write(tmp_path / "s_2.vti")
    items = w.scan(force=True)
    assert [i.step for i in items] == [2] and not items[0].at_start
    assert w.last_discovery is not None


def test_a_header_named_by_a_header_is_followed(tmp_path):
    """step-1.vtm names block.pvti, which names p.vti: the step is not ready
    while p.vti is missing, and is once it is there (its pieces are the
    .pvti and p.vti)."""
    from inshimtu2.watch import all_pieces
    write(tmp_path / "step-1.vtm",
          '<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>'
          '<DataSet index="0" file="block.pvti"/></vtkMultiBlockDataSet></VTKFile>\n')
    write(tmp_path / "block.pvti", PVTI.format(pieces='<Piece Source="p.vti"/>'))
    w = Watcher(str(tmp_path), r"step-(\d+)\.vtm", existing=True)
    assert w.scan(force=True) == []                       # p.vti missing
    write(tmp_path / "p.vti")
    items = w.scan(force=True)
    assert [os.path.basename(p) for p in items[0].pieces] == ["block.pvti", "p.vti"]
    # a header naming itself (or one that names it) does not loop
    write(tmp_path / "loop.vtm",
          '<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>'
          '<DataSet index="0" file="loop.vtm"/></vtkMultiBlockDataSet></VTKFile>\n')
    assert all_pieces(str(tmp_path / "loop.vtm")) == [str(tmp_path / "loop.vtm")]


def test_a_nested_header_not_there_yet_keeps_the_other_pieces_in_the_generation(tmp_path):
    """s-1.vtm names x.vti and nope.pvti (not written yet): its generation
    still lists both (nope unknown), so the .pvti arriving is a change."""
    from inshimtu2.watch import _generation
    write(tmp_path / "x.vti")
    write(tmp_path / "s-1.vtm",
          '<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>'
          '<DataSet index="0" file="x.vti"/><DataSet index="1" file="nope.pvti"/>'
          '</vtkMultiBlockDataSet></VTKFile>\n')
    g = _generation(str(tmp_path / "s-1.vtm"))
    assert len(g[1]) == 2 and g[2][0] is not None and g[2][1] is None
    write(tmp_path / "nope.pvti", PVTI.format(pieces=""))
    assert _generation(str(tmp_path / "s-1.vtm")) != g


def test_a_nested_header_rewritten_while_it_is_read_is_not_handed_out(tmp_path, monkeypatch):
    """block.pvti is replaced right after its piece list was read: the
    snapshot's piece list is the old generation's, so the step waits."""
    write(tmp_path / "step-1.vtm",
          '<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>'
          '<DataSet index="0" file="block.pvti"/></vtkMultiBlockDataSet></VTKFile>\n')
    write(tmp_path / "block.pvti", PVTI.format(pieces='<Piece Source="p.vti"/>'))
    write(tmp_path / "p.vti")
    w = Watcher(str(tmp_path), r"step-(\d+)\.vtm", existing=True)
    real = watch_mod.piece_files
    done = []

    def piece_files(path, *a, **k):
        out = real(path, *a, **k)
        if path.endswith("block.pvti") and not done:
            done.append(1)                       # the producer replaces it now
            os.remove(path)
            write(path, PVTI.format(pieces='<Piece Source="q_other.vti"/>'))
        return out
    monkeypatch.setattr(watch_mod, "piece_files", piece_files)
    with pytest.raises(OSError):
        w._snapshot(str(tmp_path / "step-1.vtm"))


def test_a_header_in_an_encoding_python_lacks_stays_pending(tmp_path):
    """LookupError from the parser must not escape: one header, not the run."""
    write(tmp_path / "a-1.pvti", '<?xml version="1.0" encoding="x-no-such"?>\n'
          '<VTKFile><PImageData><Piece Source="p.vti"/></PImageData></VTKFile>\n')
    w = Watcher(str(tmp_path), r"a-(\d+)\.pvti", existing=True)
    assert w.scan(force=True) == []
    assert w.waiting() == [str(tmp_path / "a-1.pvti")]


@pytest.mark.parametrize("recursive", [False, True])
def test_a_fifo_never_blocks_the_scan(tmp_path, recursive):
    """A FIFO with no writer that matches the pattern: opening it would wait
    for a writer forever."""
    import threading
    (tmp_path / "sub").mkdir()
    os.mkfifo(tmp_path / "sub" / "input.vti")
    os.mkfifo(tmp_path / "top.vti")
    w = Watcher(str(tmp_path), r".*\.vti", existing=True, recursive=recursive, settle=0)
    done = []
    t = threading.Thread(target=lambda: done.append((w.scan(), w.scan())), daemon=True)
    t.start()
    t.join(10)
    assert done and done[0] == ([], [])


# -- one discovery rule; a listing error is not "empty" (CodeRabbit round 7) --
def _replace(path, text=XML):
    write(str(path) + ".tmp", text)
    os.replace(str(path) + ".tmp", path)


def test_a_start_up_file_replaced_while_pending_is_an_arrival(tmp_path):
    """--existing: s_1 is there, incomplete; it is then replaced. Its
    hand-off is an arrival (--idle counts from it), not the start-up file."""
    write(tmp_path / "s_1.vti", XML[:-12])
    c = Clock()
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True, clock=c)
    assert w.scan() == [] and w.last_discovery is None
    c.t += 5
    _replace(tmp_path / "s_1.vti")
    w.scan()
    c.t += 1
    [it] = w.scan()
    assert not it.at_start and w.last_discovery == 1005.0


def test_a_start_up_file_handed_out_unchanged_is_at_start(tmp_path):
    write(tmp_path / "s_1.vti")
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True)
    [it] = w.scan(force=True)
    assert it.at_start and w.last_discovery is None


def test_a_start_up_file_rewritten_after_hand_off_is_not_at_start(tmp_path):
    write(tmp_path / "s_1.vti")
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True)
    [it] = w.scan(force=True)
    assert it.at_start
    _replace(tmp_path / "s_1.vti", XML + " ")
    [it] = w.scan(force=True)
    assert not it.at_start and w.last_discovery is not None


def test_discovery_time_is_when_the_listing_saw_the_file(tmp_path, monkeypatch):
    """A slow listing (a large directory, a slow file system): the time is
    when the file was seen, not when the scan began."""
    from inshimtu2 import watch
    c = Clock()
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", clock=c)
    write(tmp_path / "s_1.vti")
    real = os.scandir

    def slow(d):
        c.t += 30
        return real(d)
    monkeypatch.setattr(watch.os, "scandir", slow)
    w.scan()
    assert w.last_discovery == 1030.0
    assert w._first_seen[str(tmp_path / "s_1.vti")] == 1030.0


def test_an_unlistable_watch_directory_stops_the_start(tmp_path):
    from inshimtu2.watch import ListingError
    write(tmp_path / "s_1.vti")
    os.chmod(tmp_path, 0o300)
    try:
        with pytest.raises(ListingError):
            Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True)
    finally:
        os.chmod(tmp_path, 0o700)


def test_an_unlistable_subdirectory_stops_a_strict_scan(tmp_path):
    from inshimtu2.watch import ListingError
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True, recursive=True, strict=True)
    write(tmp_path / "sub" / "s_1.vti")
    os.chmod(tmp_path / "sub", 0o300)
    try:
        with pytest.raises(ListingError):
            w.scan(force=True)
    finally:
        os.chmod(tmp_path / "sub", 0o700)


def test_a_live_scan_that_cannot_list_is_skipped_and_said_once(tmp_path):
    """Live: the pass is skipped (not "nothing there"), what was pending
    stays waiting, and the error is reported once until listing works."""
    said = []
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", report=said.append)
    write(tmp_path / "s_1.vti", XML[:-12])
    w.scan()
    os.chmod(tmp_path, 0o300)
    try:
        assert w.scan() == [] and w.scan() == []
        assert w.waiting() == [str(tmp_path / "s_1.vti")] and w.waiting_steps() == [1]
    finally:
        os.chmod(tmp_path, 0o700)
    w.scan()
    assert len(said) == 2 and "cannot list" in said[0] and "again" in said[1], said


def test_a_missing_watch_directory_is_waited_for_and_an_empty_one_is_fine(tmp_path):
    w = Watcher(str(tmp_path / "later"), r"s_(\d+)\.vti")
    assert w.scan() == []
    write(tmp_path / "later" / "s_1.vti")
    w.scan()
    assert len(w.scan()) == 1
    assert Watcher(str(tmp_path), r"x").scan() == []


def test_a_failed_stat_does_not_hand_a_start_up_file_out(tmp_path, monkeypatch):
    """One stat error (EACCES, ESTALE) on a file there at the start is not
    "gone": it is not forgotten and then handed out as new."""
    from inshimtu2 import watch
    write(tmp_path / "s_1.vti")
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti")
    w.done[str(tmp_path / "s_1.vti")]          # (there at the start)
    real = os.stat
    state = {"done": False}

    def flaky(p, *a, **k):
        if str(p).endswith("s_1.vti") and not state["done"]:
            state["done"] = True
            raise PermissionError(13, "Permission denied", str(p))
        return real(p, *a, **k)
    monkeypatch.setattr(watch.os, "stat", flaky)
    assert w.scan() + w.scan() + w.scan() == []


def test_a_pending_file_a_stat_fails_on_is_not_vanished(tmp_path, monkeypatch):
    from inshimtu2 import watch
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti")
    write(tmp_path / "s_1.vti", XML[:-12])
    w.scan()
    real = os.stat

    def denied(p, *a, **k):
        if str(p).endswith("s_1.vti"):
            raise PermissionError(13, "Permission denied", str(p))
        return real(p, *a, **k)
    monkeypatch.setattr(watch.os, "stat", denied)
    assert w.vanished() == []


def test_a_link_loop_or_a_dangling_link_is_not_an_input_nor_an_error(tmp_path):
    os.symlink(tmp_path / "s_1.vti", tmp_path / "s_1.vti")       # loops on itself
    os.symlink(tmp_path / "nowhere", tmp_path / "s_2.vti")
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", existing=True, strict=True)
    write(tmp_path / "s_3.vti")
    assert [it.step for it in w.scan(force=True)] == [3]


def test_a_pending_file_a_scan_found_gone_is_vanished_though_replaced_since(tmp_path):
    """Removed (a scan's listing did not show it), then written again before
    vanished() looked: the first one went, the new one is a new input."""
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti")
    write(tmp_path / "s_1.vti", XML[:-12])
    w.scan()
    first = w.found_no(str(tmp_path / "s_1.vti"))
    os.remove(tmp_path / "s_1.vti")
    w.scan()
    write(tmp_path / "s_1.vti", XML[:-12])
    assert w.vanished() == [str(tmp_path / "s_1.vti")]
    w.scan()
    assert w.found_no(str(tmp_path / "s_1.vti")) > first


def test_complete_at_is_when_the_settle_time_ran_out(tmp_path):
    """--settle: a file is complete once unchanged for the settle time, not
    when it stopped changing (the drain's deadline is checked against it);
    nor later, when a slow scan got to it."""
    c = Clock()
    w = Watcher(str(tmp_path), r"s_(\d+)\.vti", settle=5, clock=c)
    write(tmp_path / "s_1.vti")
    assert w.scan() == []                    # seen at 1000
    c.t = 1003
    assert w.scan() == []
    c.t = 1020                               # (a scan long after it settled)
    [it] = w.scan()
    assert it.complete_at == 1005.0 and it.ready_at == 1020.0
