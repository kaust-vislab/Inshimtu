"""Inputs that go (pieces after a step, a pending file replaced by a link):
every step ends exactly once, and one already processed does not fail."""
import os


from inshimtu2 import cli, watch

# Each test stops the run with a done file its own hook writes, once the
# event it tests has happened (not --idle: files there at the start, with
# --existing, are not new, so --idle alone would wait forever; not a timer:
# a slow scan would start the drain before the event).


def _done(tmp_path):
    (tmp_path / "done").write_text("")


SCANS = 200      # a budget: past it, the event never came (the test fails, not hangs)


def _budget(monkeypatch):
    """Fail the run, with what was seen, if the watcher scans SCANS times
    without the test's event having ended it."""
    real = watch.Watcher.scan
    n = {"scans": 0}

    def scan(self, **kw):
        n["scans"] += 1
        if n["scans"] > SCANS:
            raise AssertionError(f"{SCANS} scans and the tested event never happened "
                                 f"(pending: {sorted(self._pending)}, done: {sorted(self.done)})")
        return real(self, **kw)
    monkeypatch.setattr(watch.Watcher, "scan", scan)


class _FakeData:
    def IsA(self, name):
        return False

    def GetFieldData(self):
        return None


def _pvti(d, name, *pieces):
    body = "".join(f'<Piece Source="{p}"/>' for p in pieces)
    (d / name).write_text(f'<VTKFile type="PImageData"><PImageData>{body}</PImageData></VTKFile>')
    for p in pieces:
        if not (d / p).exists():
            (d / p).write_text("<VTKFile></VTKFile>")


def _real_run(tmp_path, monkeypatch, args, on_execute=None, on_read=None):
    executed = []
    _budget(monkeypatch)

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, step, t, data, **kw):
            executed.append(step)
            if on_execute:
                on_execute(step)
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            pass

    def read(path, rank=0, size=1):
        if on_read:
            on_read(path)
        return _FakeData()

    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "read", read)
    perf = tmp_path / "perf"
    rc = cli.main(["--watch", str(tmp_path / "w"), "--script", __file__, "--poll", "0.02",
                   "--quiet", "--perf-dir", str(perf)] + list(args))
    import json
    import glob
    summ = {}
    for f in glob.glob(str(perf / "**" / "*summary*.json"), recursive=True):
        summ = json.load(open(f))
    return rc, executed, summ


def test_piece_removed_after_processing_is_not_a_failure(tmp_path, monkeypatch):
    """A simulation that keeps a rolling window removes an old step's pieces
    (then its header) after Inshimtu visualized it: one input, processed."""
    w = tmp_path / "w"
    w.mkdir()
    _pvti(w, "h_1.pvti", "p_1.vti")

    def on_execute(step):
        os.remove(w / "p_1.vti")             # the producer's own cleanup, piece first
        _done(tmp_path)
    rc, executed, summ = _real_run(tmp_path, monkeypatch,
                                   ["--pattern", r"h_(\d+)\.pvti", "--existing",
                                    "--done", str(tmp_path / "done"), "--drain-timeout", "0.3"],
                                   on_execute=on_execute)
    assert executed == [1]
    assert rc == 0, summ


def test_piece_gone_before_read_counts_once(tmp_path, monkeypatch, capsys):
    """A piece gone between the scan and the read: one failure, not two."""
    w = tmp_path / "w"
    w.mkdir()
    _pvti(w, "h_1.pvti", "p_1.vti")
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        os.remove(w / "p_1.vti")             # gone between the scan and the read
        _done(tmp_path)
        return it
    monkeypatch.setattr(watch, "Item", item)
    rc, executed, summ = _real_run(tmp_path, monkeypatch,
                                   ["--pattern", r"h_(\d+)\.pvti", "--existing",
                                    "--done", str(tmp_path / "done"), "--drain-timeout", "0.3"])
    err = capsys.readouterr().err
    assert executed == []
    assert summ.get("failed") == 1, (summ, err)


def test_pending_file_replaced_by_a_dangling_link_is_counted(tmp_path, monkeypatch, capsys):
    """An input found, never complete, then a dangling link: counted as gone."""
    w = tmp_path / "w"
    w.mkdir()
    (w / "s_1.vti").write_text("<VTKFile>")          # incomplete: pending
    calls = {"n": 0}
    real_vanished = watch.Watcher.vanished

    def vanished(self):
        calls["n"] += 1
        if calls["n"] == 2:
            os.remove(w / "s_1.vti")
            os.symlink("nowhere", w / "s_1.vti")
            _done(tmp_path)
        return real_vanished(self)
    monkeypatch.setattr(watch.Watcher, "vanished", vanished)
    rc, executed, summ = _real_run(tmp_path, monkeypatch,
                                   ["--pattern", r"s_(\d+)\.vti", "--existing",
                                    "--done", str(tmp_path / "done"), "--drain-timeout", "0.2"])
    err = capsys.readouterr().err
    assert summ.get("failed") == 1, (summ, err)
