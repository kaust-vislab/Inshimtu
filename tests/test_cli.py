import time

import pytest

from inshimtu2.cli import Policy, parse_args
from inshimtu2.watch import Item

BASE = ["--watch", "w", "--pattern", "x", "--script", __file__]


@pytest.fixture(autouse=True)
def _a_sigterm_never_ends_pytest():
    """Tests here send SIGTERM (some from a timer): one that comes while no
    Inshimtu handler is in place must not end the test run."""
    import signal
    old = signal.signal(signal.SIGTERM, lambda signum, frame: None)
    yield
    signal.signal(signal.SIGTERM, old)


def items(n):
    return [Item(path=f"f{i}", step=i) for i in range(n)]


def test_policy_all():
    keep, skip = Policy("all", 1).select(items(3))
    assert [i.step for i in keep] == [0, 1, 2] and skip == []


def test_policy_latest():
    keep, skip = Policy("latest", 1).select(items(3))
    assert [i.step for i in keep] == [2] and [i.step for i in skip] == [0, 1]


def test_policy_every_counts_across_scans():
    p = Policy("every:3", 3)
    a, _ = p.select(items(2))
    b, _ = p.select(items(5)[2:])
    assert [i.step for i in a + b] == [0, 3]


def test_needs_a_stop_condition():
    with pytest.raises(SystemExit):
        parse_args(BASE)
    assert parse_args(BASE + ["--done", "d"]).done == "d"


def test_replay_implies_existing():
    a = parse_args(BASE + ["--replay"])
    assert a.existing


@pytest.mark.parametrize("bad", ["every:0", "every:x", "newest"])
def test_bad_policy(bad):
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--done", "d", "--policy", bad])


def test_bad_pattern_is_refused_up_front(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--watch", "w", "--pattern", "(", "--script", __file__, "--done", "d"])
    assert "--pattern" in capsys.readouterr().err


def test_cli_imports_without_vtk():
    """Option parsing must work where VTK is missing (plain Python, CI)."""
    import subprocess
    import sys

    from conftest import ROOT
    code = ("import sys; sys.modules['vtkmodules'] = None; "
            "from inshimtu2.cli import parse_args; print('ok')")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0 and "ok" in p.stdout, p.stderr


# -- more cases ------------------------------------------------------------
import os  # noqa: E402
import re  # noqa: E402

from inshimtu2 import cli, deletion  # noqa: E402


def _handed_item(**kw):
    """An Item as the watcher hands it out: with the generation of each of
    its files that is there."""
    from inshimtu2 import watch
    from inshimtu2.watch import file_generation
    it = watch.Item(**kw)                    # (as patched by a test)
    for f in [it.path] + list(it.pieces):
        try:
            it.stats[f] = file_generation(f)
        except OSError:
            pass
    return it


def _remove_if_unchanged(f, expected, still=None, at=deletion.HERE, piece=False):
    """One file through deletion.delete_file, as a step handed it out
    (``expected``: its generation then); whether it was removed."""
    path = at.show(f) if at.fd is not None else f
    # a piece's header is the one this cleanup removed: not there
    header = path + ".removed-header.pvti" if piece else path
    it = Item(path=header, step=0, pieces=[path] if piece else [], stats={path: expected})
    return deletion.delete_file(
        it, path, at.root, None, role=deletion.PIECE if piece else deletion.INPUT,
        at=at if at.fd is not None else None) == deletion.DELETE


@pytest.fixture(autouse=True)
def _deleting_afresh(monkeypatch):
    """--delete's stop state is per run: a test that sets it must not leave it
    set for the next (main() resets it; direct calls do not)."""
    monkeypatch.setattr(deletion, "stopped", None)


def test_defaults():
    a = parse_args(BASE + ["--idle", "5"])
    assert (a.policy, a.every, a.settle, a.poll, a.channel, a.mpi) == ("all", 1, 0.0, 1.0, "grid", "auto")
    assert not a.existing and not a.delete and a.script_arg == []


@pytest.mark.parametrize("stop", [["--done", "d"], ["--pid", "1"], ["--idle", "0"], ["--replay"]])
def test_each_stop_condition_is_enough(stop):
    parse_args(BASE + stop)


def test_repeatable_options():
    a = parse_args(BASE + ["--script", __file__, "--script-arg", "a", "--script-arg", "b=c", "--replay"])
    assert len(a.script) == 2 and a.script_arg == ["a", "b=c"]


@pytest.mark.parametrize("opt,value", [("--settle", "-1"), ("--poll", "0"), ("--poll", "-2"),
                                       ("--idle", "-1"), ("--drain-timeout", "-5"),
                                       ("--policy", "every:0"), ("--policy", "every:x"),
                                       ("--policy", "every:-2")])
def test_bad_numbers_are_refused(opt, value):
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--replay", opt, value])


@pytest.mark.parametrize("marker", ["{nope}.done", "{0}.done", "{path", "{path.x}", "{step[0]}"])
def test_bad_marker_template_is_refused_up_front(marker):
    """A bad template would otherwise raise in the middle of a run, on rank 0 only."""
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--replay", "--marker", marker])


def test_good_marker_template():
    parse_args(BASE + ["--replay", "--marker", "{dir}/{stem}.{step}.ok"])


def test_missing_script_is_refused_up_front(tmp_path):
    argv = ["--watch", "w", "--pattern", "x", "--replay", "--script", str(tmp_path / "nope.py")]
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_slurm_job_without_squeue(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--slurm-job", "1"])


def test_policy_every_one_keeps_all():
    keep, skip = Policy("every:1", 1).select(items(4))
    assert len(keep) == 4 and skip == []


def test_policy_latest_with_one_or_none():
    p = Policy("latest", 1)
    assert p.select(items(1)) == (items(1), [])
    assert p.select([]) == ([], [])


def test_policy_every_with_nothing_ready():
    p = Policy("every:2", 2)
    assert p.select([]) == ([], [])
    keep, _ = p.select(items(3))
    assert [i.step for i in keep] == [0, 2]


@pytest.mark.parametrize("var", ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE"])
def test_launcher_ranks(monkeypatch, var):
    for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS", "SLURM_NTASKS"):
        monkeypatch.delenv(v, raising=False)
    assert cli._launcher_ranks() == 1
    monkeypatch.setenv(var, "4")
    assert cli._launcher_ranks() == 4
    monkeypatch.setenv(var, "junk")
    assert cli._launcher_ranks() == 1


def test_the_jobs_task_count_alone_is_not_several_ranks(monkeypatch):
    """One process run straight from a batch script of a 128-task job sees
    SLURM_NTASKS=128; it is still one rank, and needs no mpi4py."""
    for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("SLURM_NTASKS", "128")
    assert cli._launcher_ranks() == 1


def test_no_mpi_unless_asked_or_launched(monkeypatch):
    for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS", "SLURM_NTASKS"):
        monkeypatch.delenv(v, raising=False)
    assert cli._comm("off") is None
    assert cli._comm("auto") is None
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "8")
    assert cli._comm("off") is None


def _tree(root, files):
    for f in files:
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")


def test_delete_removes_file_pieces_and_their_empty_directory(tmp_path):
    _tree(tmp_path, ["s.pvti", "s/p_0.vti", "s/p_1.vti"])
    it = _handed_item(path=str(tmp_path / "s.pvti"), step=1,
              pieces=[str(tmp_path / "s" / "p_0.vti"), str(tmp_path / "s" / "p_1.vti")])
    deletion.delete(it)
    assert sorted(os.listdir(tmp_path)) == []


def test_delete_keeps_directories_with_other_files_and_the_watch_directory(tmp_path):
    _tree(tmp_path, ["s.pvti", "s/p_0.vti", "s/other.txt", "keep.txt"])
    it = _handed_item(path=str(tmp_path / "s.pvti"), step=1, pieces=[str(tmp_path / "s" / "p_0.vti")])
    deletion.delete(it)
    assert sorted(os.listdir(tmp_path)) == ["keep.txt", "s"]
    assert os.listdir(tmp_path / "s") == ["other.txt"]


def test_delete_tolerates_files_already_gone(tmp_path):
    _tree(tmp_path, ["a.raw"])
    it = _handed_item(path=str(tmp_path / "a.raw"), step=1, pieces=[str(tmp_path / "gone.vti")])
    deletion.delete(it)
    deletion.delete(it)
    assert os.listdir(tmp_path) == []


def test_delete_removes_nested_piece_directories_deepest_first(tmp_path):
    _tree(tmp_path, ["m.vtm", "m/a/b_0.vtu", "m/b_1.vtu"])
    it = _handed_item(path=str(tmp_path / "m.vtm"), step=0,
              pieces=[str(tmp_path / "m" / "a" / "b_0.vtu"), str(tmp_path / "m" / "b_1.vtu")])
    deletion.delete(it)
    assert os.listdir(tmp_path) == []


def test_delete_problem_is_reported_not_raised(tmp_path, capsys):
    """Under MPI an exception on rank 0 alone would leave the others waiting."""
    _tree(tmp_path, ["ro/a.raw"])
    (tmp_path / "ro").chmod(0o500)
    try:
        deletion.delete(_handed_item(path=str(tmp_path / "ro" / "a.raw"), step=1), root=str(tmp_path))
    finally:
        (tmp_path / "ro").chmod(0o700)
    if os.geteuid() != 0:
        assert (tmp_path / "ro" / "a.raw").exists()
        assert "cannot delete" in capsys.readouterr().err


def test_delete_never_touches_files_outside_the_watched_directory(tmp_path):
    _tree(tmp_path, ["watch/h.pvti", "watch/h/p_0.vti", "elsewhere/p_1.vti"])
    it = _handed_item(path=str(tmp_path / "watch" / "h.pvti"), step=1,
              pieces=[str(tmp_path / "watch" / "h" / "p_0.vti"),
                      str(tmp_path / "watch" / ".." / "elsewhere" / "p_1.vti")])
    deletion.delete(it, root=str(tmp_path / "watch"))
    assert os.listdir(tmp_path / "watch") == []
    assert (tmp_path / "elsewhere" / "p_1.vti").exists()


class FakeComm:
    def __init__(self, rank=0, size=2):
        self.rank, self.size, self.aborted = rank, size, None

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def Abort(self, code):
        self.aborted = code
        raise SystemExit(code)


def test_unexpected_error_on_one_rank_aborts_every_rank(tmp_path, monkeypatch):
    """With several ranks, an error on one must end them all (MPI_Abort), not
    leave the others waiting in a collective forever."""
    comm = FakeComm()
    monkeypatch.setattr(cli, "_comm", lambda mode: comm)

    def broken(*a, **kw):
        raise PermissionError("cannot watch")
    monkeypatch.setattr(cli, "Watcher", broken)
    with pytest.raises(SystemExit):
        cli.main(BASE[:1] + [str(tmp_path)] + BASE[2:] + ["--replay"])
    assert comm.aborted == 1


def test_unexpected_error_on_one_rank_is_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_comm", lambda mode: None)

    def broken(*a, **kw):
        raise PermissionError("cannot watch")
    monkeypatch.setattr(cli, "Watcher", broken)
    with pytest.raises(PermissionError):
        cli.main(BASE[:1] + [str(tmp_path)] + BASE[2:] + ["--replay"])


def test_controller_ranks_is_one_outside_pvbatch():
    assert cli._controller_ranks() == 1


def test_python_dash_m(tmp_path):
    import subprocess
    import sys

    from conftest import ROOT
    p = subprocess.run([sys.executable, "-m", "inshimtu2", "--version"], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.startswith("inshimtu2 ")
    p = subprocess.run([sys.executable, "-m", "inshimtu2"], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 2 and "--watch" in p.stderr


def test_unexpected_error_mid_run_skips_the_collective_finalize(tmp_path, monkeypatch):
    """Catalyst's finalize may wait for the other ranks, which are stuck in a
    collective: with several ranks, abort without it."""
    comm = FakeComm()
    calls = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            calls.append("finalize")

    class BrokenWatcher:
        def __init__(self, *a, **kw):
            pass

        def vanished(self):
            return []

        def scan(self, force=False):
            raise OSError("watch directory gone")

    monkeypatch.setattr(cli, "_comm", lambda mode: comm)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", BrokenWatcher)
    with pytest.raises(SystemExit):
        cli.main(BASE[:1] + [str(tmp_path)] + BASE[2:] + ["--replay"])
    assert comm.aborted == 1 and calls == []


def test_unexpected_error_on_one_rank_alone_still_finalizes(tmp_path, monkeypatch):
    calls = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            calls.append("finalize")

    class BrokenWatcher:
        def __init__(self, *a, **kw):
            pass

        def vanished(self):
            return []

        def scan(self, force=False):
            raise OSError("watch directory gone")

    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", BrokenWatcher)
    with pytest.raises(OSError):
        cli.main(BASE[:1] + [str(tmp_path)] + BASE[2:] + ["--replay"])
    assert calls == ["finalize"]


def test_delete_leaves_a_newer_generation(tmp_path):
    """The simulation replaced the file while Catalyst used the old one: the
    replacement has not been visualized and must stay."""
    from inshimtu2.watch import stats
    f = tmp_path / "last.vti"
    f.write_text("A")
    it = Item(path=str(f), step=1, stats=stats([str(f)]))
    tmp = tmp_path / "new"
    tmp.write_text("BB")
    os.replace(tmp, f)                                  # an atomic replace: a new inode
    deletion.delete(it, str(tmp_path))
    assert f.read_text() == "BB"
    it = Item(path=str(f), step=2, stats=stats([str(f)]))
    deletion.delete(it, str(tmp_path))
    assert not f.exists()


def test_delete_leaves_a_file_replaced_while_it_is_being_deleted(tmp_path, monkeypatch):
    """The simulation replaces the file right after Inshimtu checked it: the
    replacement must survive."""
    from inshimtu2.watch import file_generation, stats
    f = tmp_path / "last.vti"
    f.write_text("A")
    it = Item(path=str(f), step=1, stats=stats([str(f)]))

    calls = []

    def check_then_replace(path, dir_fd=None):
        gen = file_generation(path, dir_fd=dir_fd)
        if not calls:                                   # the check before the claim
            calls.append(path)
            tmp = tmp_path / "new"
            tmp.write_text("BB")
            os.replace(tmp, f)                          # the producer, between check and claim
        return gen
    monkeypatch.setattr(deletion, "file_generation", check_then_replace)
    deletion.delete(it, str(tmp_path))
    assert f.read_text() == "BB"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["last.vti"]    # no claim left over


def test_delete_puts_back_a_newer_generation_it_claimed(tmp_path):
    from inshimtu2.watch import stats
    f = tmp_path / "last.vti"
    f.write_text("A")
    it = Item(path=str(f), step=1, stats=stats([str(f)]))
    f.write_text("BB")                                  # rewritten in place
    ino = os.stat(f).st_ino
    deletion.delete(it, str(tmp_path))
    assert f.read_text() == "BB" and os.stat(f).st_ino == ino
    assert sorted(p.name for p in tmp_path.iterdir()) == ["last.vti"]


def test_delete_never_replaces_an_even_newer_file(tmp_path, monkeypatch):
    from inshimtu2.watch import file_generation, stats
    f = tmp_path / "last.vti"
    f.write_text("A")
    it = Item(path=str(f), step=1, stats=stats([str(f)]))
    f.write_text("BB")                                  # newer than handed out

    calls = []

    def check_then_write(path, dir_fd=None):
        calls.append(path)
        if len(calls) == 1:
            return it.stats[str(f)]                     # the check before the claim missed "BB"
        gen = file_generation(path, dir_fd=dir_fd)
        if len(calls) == 2:
            f.write_text("CCC")                         # newer still, after the claim
        return gen
    monkeypatch.setattr(deletion, "file_generation", check_then_write)
    deletion.delete(it, str(tmp_path))
    assert f.read_text() == "CCC"
    # "BB" was never read either: it stays, under the claim name, to be looked at
    claims = [p for p in tmp_path.iterdir() if p.name != "last.vti"]
    assert len(claims) == 1 and claims[0].read_text() == "BB"
    assert ".inshimtu-unread-" in claims[0].name          # never restored by a later run


def test_delete_keeps_pieces_another_header_needs(tmp_path):
    shared, own = tmp_path / "shared.vtu", tmp_path / "own.vtu"
    for p in (shared, own):
        p.write_text("x")
    (tmp_path / "a.vtm").write_text("x")
    it = _handed_item(path=str(tmp_path / "a.vtm"), step=1, pieces=[str(shared), str(own)])
    deletion.delete(it, str(tmp_path), keep=deletion.Keep(needed={os.path.realpath(shared)}))
    assert shared.exists() and not own.exists() and not (tmp_path / "a.vtm").exists()


def test_ascent_backend_needs_actions_and_no_scripts(tmp_path):
    actions = tmp_path / "a.yaml"
    actions.write_text("-\n  action: save_info\n")
    base = ["--watch", "w", "--pattern", "x", "--replay"]
    a = parse_args(base + ["--backend", "ascent", "--actions", str(actions)])
    assert (a.backend, a.actions, a.script) == ("ascent", str(actions), [])
    for bad in (["--backend", "ascent"],
                ["--backend", "ascent", "--actions", str(tmp_path / "missing.yaml")],
                ["--backend", "ascent", "--actions", str(actions), "--script", __file__],
                ["--backend", "ascent", "--actions", str(actions), "--script-arg", "x=1"],
                ["--backend", "ascent", "--actions", str(actions), "--channel", "mesh"],
                ["--backend", "ascent", "--actions", str(actions), "--implementation", "other"],
                ["--backend", "ascent", "--actions", str(actions), "--catalyst-lib", "/x"],
                ["--actions", str(actions), "--script", __file__],
                []):
        with pytest.raises(SystemExit):
            parse_args(base + bad)


@pytest.mark.parametrize("opt", ["--settle", "--idle", "--drain-timeout", "--poll"])
@pytest.mark.parametrize("value", ["nan", "inf"])
def test_timers_must_be_finite(opt, value):
    with pytest.raises(SystemExit):
        parse_args(["--watch", "w", "--pattern", "x", "--script", __file__, "--replay", opt, value])


def test_delete_keeps_a_skipped_file_another_header_names(tmp_path):
    """Step 1's piece matches the pattern and is skipped; step 2's header,
    which is kept, names it."""
    piece = tmp_path / "s_1.vti"
    piece.write_text("x")
    it = _handed_item(path=str(piece), step=1)
    deletion.delete(it, str(tmp_path), keep=deletion.Keep(needed={os.path.realpath(piece)}))
    assert piece.exists()


class _FakeData:
    def IsA(self, name):
        return False

    def GetFieldData(self):
        return None


def _scripted_run(tmp_path, monkeypatch, scans, *args, ending=None, read=None, finalize=None,
                  time_of=float, comm=None, on_execute=None, ready_at=None):
    """Run cli.main in-process. ``scans`` is a list of (ready steps, waiting
    steps) per scan, or a callable returning that; the last entry repeats.
    ``time_of(step)`` is the time a file's name gives (None: none)."""
    import os
    executed = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, step, t, data, **kw):
            if on_execute:
                on_execute(step, kw)
            executed.append(step)
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            if finalize:
                finalize()

    class FakeWatcher:
        rx = re.compile(r"s_(\d+)\.vti")

        def __init__(self, *a, **kw):
            self.n = 0
            self.ready_at = ready_at or (lambda s: 0.0)
            self.last_discovery = None
            self._waiting = []

        def _path(self, s):
            return os.path.join(str(tmp_path), f"s_{s}.vti")

        def scan(self, force=False):
            entry = scans[min(self.n, len(scans) - 1)]
            self.n += 1
            ready, waiting, *gone = entry() if callable(entry) else entry
            self._waiting = list(waiting)
            self._gone = list(gone[0]) if gone else []
            if ready or waiting:
                self.last_discovery = time.time()
            return [_handed_item(path=self._path(s), step=s, time=time_of(s),
                                 ready_at=self.ready_at(s)) for s in ready]

        def waiting(self):
            return [self._path(s) for s in self._waiting]

        def waiting_steps(self):
            return list(self._waiting)

        def pending(self):
            return self.waiting()

        def waiting_pieces(self):
            return set()

        def forget(self, path):
            pass

        def piece_owners(self, fresh=False):
            return {}

        def vanished(self):
            # (an optional third entry per scan: steps gone since it)
            gone, self._gone = getattr(self, "_gone", []), []
            return [self._path(s) for s in gone]

    monkeypatch.setattr(cli, "_comm", lambda mode: comm)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", FakeWatcher)
    monkeypatch.setattr(cli, "read", read or (lambda path, rank=0, size=1: _FakeData()))
    if ending is not None:
        monkeypatch.setattr(cli, "Ending", ending)
    rc = cli.main(["--watch", str(tmp_path), "--pattern", "x", "--script", __file__,
                   "--poll", "0.01", "--quiet"] + list(args))
    return rc, executed


def test_replay_keeps_step_order_while_an_earlier_step_completes(tmp_path, monkeypatch):
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([2], [1]), ([1], [])], "--replay")
    assert executed == [1, 2] and rc == 0


def test_replay_runs_later_steps_once_the_drain_gives_up(tmp_path, monkeypatch):
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([2], [1]), ([], [1])], "--replay",
                                 "--drain-timeout", "0.3")
    assert executed == [2] and rc == 1                     # step 1 failed: never complete


def test_signal_during_discovery_stops_before_the_first_step(tmp_path, monkeypatch):
    import os
    import signal

    def scan_then_signal():
        os.kill(os.getpid(), signal.SIGTERM)               # arrives while scanning
        return [1, 2], []
    rc, executed = _scripted_run(tmp_path, monkeypatch, [scan_then_signal], "--replay")
    assert executed == [] and rc == 1


def test_idle_is_judged_after_the_scan_that_found_a_file(tmp_path, monkeypatch):
    """A file found in the scan that crosses the idle deadline postpones it."""
    calls = []

    class FakeEnding:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            calls.append(last_arrival)
            return "idle" if last_arrival is None or len(calls) > 2 else None
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([2], []), ([], [])],
                                 "--idle", "1", ending=FakeEnding)
    assert executed == [1, 2] and rc == 0


def test_replay_held_steps_keep_their_pieces(tmp_path, monkeypatch):
    """Step 3 is held for step 2 while step 1 runs; with --delete, a block
    file both name must outlive step 1."""
    shared = tmp_path / "shared.vti"
    shared.write_text("x")
    for st in (1, 2, 3):
        (tmp_path / f"s_{st}.vti").write_text("x")   # pieces go once the header is removed
    from inshimtu2 import watch
    real_item = watch.Item

    def item_with_pieces(**kw):
        kw.setdefault("pieces", []).append(str(shared))
        return real_item(**kw)
    monkeypatch.setattr(watch, "Item", item_with_pieces)
    reads = []

    def read(path, rank=0, size=1):
        if not shared.exists():
            raise OSError("block file gone")
        reads.append(path)
        return _FakeData()
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 3], [2]), ([2], [])],
                                 "--replay", "--delete", read=read)
    assert executed == [1, 2, 3] and rc == 0
    assert not shared.exists()                           # deleted after the last step



def test_delete_keeps_a_file_that_is_a_step_of_its_own(tmp_path, monkeypatch):
    """Step 1 names step 2's file as a piece; step 2 runs after it in the same
    batch: deleting step 1 must not take step 2's file."""
    import os
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        if kw["step"] == 1:
            kw["pieces"] = [os.path.join(str(tmp_path), "s_2.vti")]
        return real_item(**kw)
    monkeypatch.setattr(watch, "Item", item)
    for s in (1, 2):
        (tmp_path / f"s_{s}.vti").write_text("x")

    def read(path, rank=0, size=1):
        if not os.path.exists(path):
            raise OSError("gone")
        return _FakeData()
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], [])], "--replay", "--delete",
                                 read=read)
    assert executed == [1, 2] and rc == 0


@pytest.mark.parametrize("drain", range(1, 12))
def test_a_held_replay_step_is_never_lost_at_the_drain_deadline(tmp_path, monkeypatch, drain):
    """Step 3 waits behind step 2, which never completes. Whatever pass the
    drain deadline falls in, step 3 runs (or is counted)."""
    import types
    clock = {"t": 1000.0}

    def tick():
        clock["t"] += 1.0                                 # every reading of the clock moves it
        return clock["t"]
    monkeypatch.setattr(cli, "time", types.SimpleNamespace(time=tick, sleep=lambda s: None,
                                                           monotonic=tick))
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 3], [2]), ([], [2])], "--replay",
                                 "--drain-timeout", str(drain))
    assert executed == [1, 3] and rc == 1                 # step 2 failed: never complete


def _rewrite_once(tmp_path, monkeypatch, when):
    """Items carry their hand-out stats; the first one handed out is rewritten
    by the "producer" right after hand-out or during its read."""
    import os
    from inshimtu2 import watch
    real_item = watch.Item
    done = []

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        if when == "after hand-out" and not done:
            done.append(it.step)
            os.replace(_new_file(tmp_path), it.path)
        return it
    monkeypatch.setattr(watch, "Item", item)

    def read(path, rank=0, size=1):
        if when.startswith("during") and not done:
            done.append(path)
            os.replace(_new_file(tmp_path), path)
            if when == "during a failing read":
                raise OSError("the reader saw half a file")
        return _FakeData()
    return read


@pytest.mark.parametrize("when", ["after hand-out", "during the read", "during a failing read"])
def test_a_rewritten_file_runs_as_its_new_generation(tmp_path, monkeypatch, when):
    """The old generation is not run (nor counted as failed); the new one,
    found again, is."""
    (tmp_path / "s_1.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, when)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([1], []), ([], [])],
                                 "--replay", read=read)
    assert executed == [1] and rc == 0


def test_replay_keeps_step_order_when_a_step_is_rewritten(tmp_path, monkeypatch):
    """Step 1 is rewritten during its read: step 2 waits for the new step 1."""
    for st in (1, 2):
        (tmp_path / f"s_{st}.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")
    rc, executed = _scripted_run(tmp_path, monkeypatch,
                                 [([1, 2], []), ([], [1]), ([1], []), ([], [])],
                                 "--replay", read=read)
    assert executed == [1, 2] and rc == 0


def test_a_live_run_does_not_end_on_a_pass_that_dropped_a_rewritten_step(tmp_path, monkeypatch):
    """The stop condition held already: the step found again still runs."""
    (tmp_path / "s_1.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")

    class Now:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            return "done file"
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([1], []), ([], [])],
                                 "--done", str(tmp_path / "d"), read=read, ending=Now)
    assert executed == [1] and rc == 0


def test_catalyst_is_finalized_when_the_ready_file_cannot_be_made(tmp_path, monkeypatch):
    finalized = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            finalized.append(True)

    class Watcher:
        def __init__(self, *a, **kw):
            pass
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", Watcher)
    with pytest.raises(OSError):
        cli.main(["--watch", str(tmp_path), "--pattern", "x", "--script", __file__, "--replay",
                  "--ready-file", str(tmp_path / "missing" / "ready")])
    assert finalized == [True]


def _new_file(tmp_path):
    p = tmp_path / "new"
    p.write_text("a new generation")
    return p


def _sigterm_once_running(delay):
    """A stop condition that never fires, and that sends SIGTERM ``delay`` s
    after the run first asks it: the CLI's handler is in place by then (a
    signal before it would end pytest itself). Returns (class, timers)."""
    import os
    import signal
    import threading
    timers = []

    class Never:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            if not timers:
                timers.append(threading.Timer(delay, os.kill, (os.getpid(), signal.SIGTERM)))
                timers[0].start()
            return None
    return Never, timers


def _join(timers):
    for t in timers:
        t.cancel()
        t.join()


def test_a_signal_wakes_the_wait_between_scans(tmp_path, monkeypatch):
    never, timers = _sigterm_once_running(0.3)
    t0 = time.time()
    try:
        _scripted_run(tmp_path, monkeypatch, [([], [])], "--done", str(tmp_path / "never"),
                      "--poll", "30", ending=never)
    finally:
        _join(timers)
    assert timers and time.time() - t0 < 10


def test_the_wait_between_scans_ends_at_the_drain_deadline(tmp_path, monkeypatch):
    class Now:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            return "done file"
    t0 = time.time()
    rc, _ = _scripted_run(tmp_path, monkeypatch, [([], [1])], "--done", str(tmp_path / "d"),
                          "--poll", "30", "--drain-timeout", "0.3", ending=Now)
    assert time.time() - t0 < 10 and rc == 1               # step 1 never complete


def test_a_file_deleted_after_hand_out_counts_as_failed(tmp_path, monkeypatch):
    import os
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        os.remove(it.path)                                 # the producer cleans up
        return it
    monkeypatch.setattr(watch, "Item", item)
    (tmp_path / "s_1.vti").write_text("x")

    def read(path, rank=0, size=1):
        raise OSError("gone")
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], [])], "--replay", read=read)
    assert executed == [] and rc == 1


def test_a_step_rewritten_on_every_read_stops_at_the_drain_deadline(tmp_path, monkeypatch):
    """A producer that rewrites the file during every read must not keep a
    finished run going: after the deadline it counts as failed."""
    import os
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        return it
    monkeypatch.setattr(watch, "Item", item)
    (tmp_path / "s_1.vti").write_text("old")

    def read(path, rank=0, size=1):
        time.sleep(0.01)                                   # 50 reads pass the deadline
        os.replace(_new_file(tmp_path), path)
        return _FakeData()
    passes = [([1], [])] * 50 + [([], [])]                 # found again, then no more
    rc, executed = _scripted_run(tmp_path, monkeypatch, passes, "--replay",
                                 "--drain-timeout", "0.2", read=read)
    assert executed == [] and rc == 1


def test_a_signal_before_any_drain_ends_the_run(tmp_path, monkeypatch):
    """A signal sets the reason with no drain deadline: the pass must not trip
    over the missing deadline."""
    never, timers = _sigterm_once_running(0.2)
    try:
        rc, executed = _scripted_run(tmp_path, monkeypatch, [([], [])], "--done",
                                     str(tmp_path / "never"), ending=never)
    finally:
        _join(timers)
    assert timers and executed == [] and rc == 0


def test_a_non_finite_dt_is_refused():
    for bad in ("nan", "inf"):
        with pytest.raises(SystemExit):
            parse_args(BASE + ["--done", "d", "--dt", bad])


def test_a_file_gone_after_its_read_is_not_used(tmp_path, monkeypatch):
    """Nothing proves which generation the read saw: counted failed."""
    import os
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        return it
    monkeypatch.setattr(watch, "Item", item)
    (tmp_path / "s_1.vti").write_text("x")

    def read(path, rank=0, size=1):
        os.remove(path)
        return _FakeData()
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay", read=read)
    assert executed == [] and rc == 1


def test_every_n_picks_a_handed_back_step_once(tmp_path, monkeypatch):
    """every:2 picks steps 1 and 3; step 1 is rewritten during its read, so
    step 3 waits for it. The policy must not count either of them again."""
    for st in range(1, 5):
        (tmp_path / f"s_{st}.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2, 3, 4], []), ([1], []), ([], [])],
                                 "--replay", "--policy", "every:2", "--delete", read=read)
    assert executed == [1, 3] and rc == 0
    assert (tmp_path / "s_3.vti").exists() is False          # run, then deleted


def test_catalyst_is_finalized_when_timing_setup_fails(tmp_path, monkeypatch):
    perf = tmp_path / "perf" / "inshimtu_timers"
    (perf / "metadata.json.tmp").mkdir(parents=True)          # cannot be written
    finalized = []
    with pytest.raises(OSError):
        _scripted_run(tmp_path, monkeypatch, [([], [])], "--replay", "--perf-dir",
                      str(tmp_path / "perf"), finalize=lambda: finalized.append(True))
    assert finalized == [True]


def test_the_summary_is_written_when_finalize_fails(tmp_path, monkeypatch):
    import json

    def fail():
        raise RuntimeError("catalyst_finalize failed")
    with pytest.raises(RuntimeError):
        _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay", "--perf-dir",
                      str(tmp_path / "perf"), finalize=fail)
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["processed"] == 1


def test_delete_does_not_resolve_every_remaining_path_per_step(tmp_path, monkeypatch):
    """A replay of N files with --delete resolved the paths of all the steps
    after each one: N^2 / 2 resolutions. Now each is resolved a few times."""
    import os
    n = 300
    for st in range(1, n + 1):
        (tmp_path / f"s_{st}.vti").write_text("x")
    calls = [0]
    real = os.path.realpath

    def counting(p, *a, **kw):
        calls[0] += 1
        return real(p, *a, **kw)
    monkeypatch.setattr(os.path, "realpath", counting)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [(list(range(1, n + 1)), []), ([], [])],
                                 "--replay", "--delete")
    assert len(executed) == n and rc == 0
    assert calls[0] < 10 * n, calls[0]


def _pvti(tmp_path, name, *pieces):
    from test_watch import PVTI_OF, XML, write
    for p in pieces:
        write(tmp_path / p, XML)
    write(tmp_path / name, PVTI_OF.format("".join(f'<Piece Source="{p}"/>' for p in pieces)))
    return str(tmp_path / name)


def test_delete_keeps_a_piece_another_header_there_names(tmp_path):
    """Steps sharing a piece: deleting one must not take what the other,
    present but not handed out, still reads."""
    from inshimtu2.watch import Watcher, piece_files, stats
    a = _pvti(tmp_path, "a-1.pvti", "shared.vti", "p1.vti")
    _pvti(tmp_path, "a-2.pvti", "shared.vti")
    w = Watcher(str(tmp_path), r"a-(\d+)\.pvti", existing=True)
    owners = w.piece_owners()
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    assert deletion.delete(it, str(tmp_path), deletion.Keep(owners=owners, header=a))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a-2.pvti", "shared.vti"]


def test_a_header_deleted_this_pass_no_longer_holds_its_pieces(tmp_path):
    from inshimtu2.watch import Watcher, piece_files, stats
    a = _pvti(tmp_path, "a-1.pvti", "shared.vti")
    b = _pvti(tmp_path, "a-2.pvti", "shared.vti")
    owners = Watcher(str(tmp_path), r"a-(\d+)\.pvti", existing=True).piece_owners
    for h in (a, b):
        it = Item(path=h, step=1, pieces=piece_files(h), stats=stats([h] + piece_files(h)))
        assert deletion.delete(it, str(tmp_path), deletion.Keep(owners=owners, header=h))
    assert list(tmp_path.iterdir()) == []


def test_a_pvd_outside_the_pattern_keeps_the_pieces_it_names(tmp_path):
    """archive.pvd (not an input) names shared.vti, which step a-1.pvti also
    names: deleting a-1's pieces would leave the archive unreadable."""
    from inshimtu2.watch import Watcher, piece_files, stats
    a = _pvti(tmp_path, "a-1.pvti", "shared.vti")
    (tmp_path / "archive.pvd").write_text(
        '<?xml version="1.0"?>\n<VTKFile type="Collection"><Collection>'
        '<DataSet timestep="0" file="shared.vti"/></Collection></VTKFile>\n')
    owners = Watcher(str(tmp_path), r"a-(\d+)\.pvti", existing=True).piece_owners
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    deletion.delete(it, str(tmp_path), deletion.Keep(owners=owners, header=a))
    assert (tmp_path / "shared.vti").exists() and (tmp_path / "archive.pvd").exists()


def test_a_header_in_an_unknown_encoding_keeps_every_piece(tmp_path):
    """Another header that Python cannot decode may name the piece: it is
    unreadable, not "names nothing"."""
    from inshimtu2.watch import UNREADABLE, Watcher, piece_files, stats
    a = _pvti(tmp_path, "a-1.pvti", "shared.vti")
    (tmp_path / "b-1.pvti").write_bytes(
        b'<?xml version="1.0" encoding="x-no-such"?>\n<VTKFile type="PImageData">'
        b'<PImageData><Piece Source="shared.vti"/></PImageData></VTKFile>\n')
    w = Watcher(str(tmp_path), r"a-(\d+)\.pvti", existing=True)
    assert str(tmp_path / "b-1.pvti") in w.piece_owners().get(UNREADABLE, ())
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    deletion.delete(it, str(tmp_path), deletion.Keep(owners=w.piece_owners, header=a))
    assert (tmp_path / "shared.vti").exists()


def test_a_header_replaced_before_cleanup_keeps_its_pieces(tmp_path):
    """The simulation closed and replaced the header after the last check; the
    new one names the same (unchanged) pieces."""
    from inshimtu2.watch import piece_files, stats
    a = _pvti(tmp_path, "a-1.pvti", "p1.vti")
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    # a copy of the header put in its place; p1.vti itself is not touched
    new = tmp_path / "new.tmp"
    new.write_text(open(a).read())
    os.replace(new, a)
    assert deletion.delete(it, str(tmp_path)) is False
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a-1.pvti", "p1.vti"]


def test_pieces_go_only_after_the_header(tmp_path, monkeypatch):
    """A cleanup that cannot remove the header leaves its pieces: never a
    header without them."""
    from inshimtu2.watch import piece_files, stats
    a = _pvti(tmp_path, "a-1.pvti", "p1.vti")
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    real = deletion.delete_file

    def header_fails(item, f, *rest, **kw):
        if f == item.path:
            return deletion.KEEP                       # (a read-only directory, say)
        return real(item, f, *rest, **kw)
    monkeypatch.setattr(deletion, "delete_file", header_fails)
    assert deletion.delete(it, str(tmp_path)) is False
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a-1.pvti", "p1.vti"]


_REAL_LSTAT = os.lstat


def _rename_noreplace(src, dst, dir_fd=None):
    """deletion._rename_noreplace for tests, whatever the file system offers
    (one test at a time: the check and the rename are not one step; the
    real lstat, which a test may have replaced)."""
    try:
        _REAL_LSTAT(dst, dir_fd=dir_fd)
    except FileNotFoundError:
        os.rename(src, dst, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        return
    raise FileExistsError(17, "File exists", dst)


def test_restore_without_hard_links_never_replaces_a_newer_file(tmp_path, monkeypatch):
    """The fallback used to check the name was free, then rename over it: a
    file published in between was lost."""
    f, claim = tmp_path / "s.vti", tmp_path / "s.vti.inshimtu-deleting-1"
    claim.write_text("claimed")

    def no_links(*a, **kw):
        raise PermissionError(1, "hard links not supported")
    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(deletion, "_rename_noreplace", _rename_noreplace)
    real_exists = os.path.exists
    monkeypatch.setattr(os.path, "exists",
                        lambda p: False if str(p) == str(f) else real_exists(p))
    f.write_text("newest")                                  # published "after the check"
    assert deletion._restore(str(claim), str(f)) == "taken"
    assert f.read_text() == "newest"


def test_restore_without_hard_links_puts_the_file_back(tmp_path, monkeypatch):
    f, claim = tmp_path / "s.vti", tmp_path / "s.vti.inshimtu-deleting-1"
    claim.write_text("claimed")

    def no_links(*a, **kw):
        raise PermissionError(1, "hard links not supported")
    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(deletion, "_rename_noreplace", _rename_noreplace)
    assert deletion._restore(str(claim), str(f)) == "restored"
    assert f.read_text() == "claimed" and not claim.exists()


def _dead_pid():
    import subprocess
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_claims_of_a_stopped_run_are_put_back(tmp_path):
    claim = tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("data")
    deletion.recover_claims(str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s_1.vti"]


def test_a_claim_is_left_when_a_newer_file_has_its_name(tmp_path):
    claim = tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("old")
    (tmp_path / "s_1.vti").write_text("new")
    ino = claim.stat().st_ino
    deletion.recover_claims(str(tmp_path))
    assert (tmp_path / "s_1.vti").read_text() == "new" and not claim.exists()
    # under a name no later run restores, and no watch takes as input
    assert (tmp_path / f"s_1.vti.inshimtu-unread-{ino}").read_text() == "old"


def test_a_set_aside_generation_is_not_restored_once_the_newer_one_is_gone(tmp_path):
    claim = tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("old")
    (tmp_path / "s_1.vti").write_text("new")
    deletion.recover_claims(str(tmp_path))
    (tmp_path / "s_1.vti").unlink()                  # processed and deleted by that run
    deletion.recover_claims(str(tmp_path))
    assert not (tmp_path / "s_1.vti").exists()


def test_a_claim_of_a_live_run_is_left_alone(tmp_path, monkeypatch):
    import subprocess
    import sys
    monkeypatch.setattr(deletion, "stopped", None)
    run = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "run_inshimtu2.py"])
    try:
        claim = tmp_path / f"s_1.vti.inshimtu-deleting-{run.pid}"
        claim.write_text("data")
        deletion.recover_claims(str(tmp_path))
        assert claim.exists() and not (tmp_path / "s_1.vti").exists()
        # unresolved: a newer s_1.vti must not be deleted this run, or a later
        # run could put this older generation back as new
        assert deletion.stopped
    finally:
        run.kill()
        run.wait()


def test_a_run_with_delete_puts_back_claims_a_stopped_run_left(tmp_path, monkeypatch):
    (tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}").write_text("data")
    _scripted_run(tmp_path, monkeypatch, [([], [])], "--replay", "--delete")
    assert (tmp_path / "s_1.vti").read_text() == "data"


def test_a_run_without_delete_leaves_claims_where_they_are(tmp_path, monkeypatch):
    claim = tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("data")
    _scripted_run(tmp_path, monkeypatch, [([], [])], "--replay")
    assert claim.exists() and not (tmp_path / "s_1.vti").exists()


def test_a_fatal_error_is_recorded_in_the_summary(tmp_path, monkeypatch):
    """The counters alone (0 failed) must not read as a finished run."""
    import json

    def broken(item):
        raise RuntimeError("internal error")               # outside the per-file handling
    monkeypatch.setattr(cli, "_generation", broken)
    with pytest.raises(RuntimeError):
        _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                      "--perf-dir", str(tmp_path / "perf"))
    timers = tmp_path / "perf" / "inshimtu_timers"
    s = json.loads((timers / "summary.json").read_text())
    assert s["complete"] is False and s["ended_because"].startswith("fatal error: RuntimeError")
    assert s["run_id"] == json.loads((timers / "metadata.json").read_text())["run_id"]


def test_a_clean_run_is_recorded_complete(tmp_path, monkeypatch):
    import json
    rc, _ = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                          "--perf-dir", str(tmp_path / "perf"))
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert rc == 0 and s["complete"] is True and s["finalized"] is True


def test_a_run_with_delete_keeps_a_piece_an_older_header_names(tmp_path, monkeypatch):
    """a-2 was there at start (so not processed); a-1 arrives, is processed and
    deleted: the piece they share stays for a-2."""
    from inshimtu2 import watch
    _pvti(tmp_path, "a-2.pvti", "shared.vti")

    class Arrives(watch.Watcher):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            # after the snapshot; shared.vti is not rewritten (that would make
            # a-2 a new step)
            from test_watch import PVTI_OF, XML, write
            write(tmp_path / "p1.vti", XML)
            write(tmp_path / "a-1.pvti", PVTI_OF.format('<Piece Source="shared.vti"/>'
                                                        '<Piece Source="p1.vti"/>'))

    class DoneAfterTwoChecks:
        n = 0

        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            DoneAfterTwoChecks.n += 1
            return "done file" if DoneAfterTwoChecks.n > 2 else None
    executed = []

    class FakeDriver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, step, t, data, **kw):
            executed.append(step)
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            pass
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", FakeDriver)
    monkeypatch.setattr(cli, "Watcher", Arrives)
    monkeypatch.setattr(cli, "Ending", DoneAfterTwoChecks)
    monkeypatch.setattr(cli, "read", lambda path, rank=0, size=1: _FakeData())
    rc = cli.main(["--watch", str(tmp_path), "--pattern", r"a-(\d+)\.pvti", "--script", __file__,
                   "--done", str(tmp_path / "done"), "--poll", "0.01", "--quiet", "--delete"])
    assert rc == 0 and executed == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a-2.pvti", "shared.vti"]


def test_a_claim_that_cannot_be_put_back_safely_is_reported_as_left(tmp_path, monkeypatch, capsys):
    """Neither hard links nor a no-replace rename: the file stays under the
    claim name, and the message must not say it was put back."""
    claim = tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("data")

    def no(*a, **kw):
        raise PermissionError(1, "not supported")
    monkeypatch.setattr(os, "link", no)
    monkeypatch.setattr(deletion, "_rename_noreplace", no)
    deletion.recover_claims(str(tmp_path))
    err = capsys.readouterr().err
    assert claim.exists() and not (tmp_path / "s_1.vti").exists()
    assert "put back" not in err and str(claim) in err
    # still recoverable: a newer s_1.vti must not be deleted this run
    assert deletion.stopped


def test_a_header_published_again_during_cleanup_keeps_the_pieces(tmp_path, monkeypatch):
    """The old header is gone; a new one with the same name appears before the
    pieces are removed: it may name them."""
    from inshimtu2.watch import piece_files, stats
    a = _pvti(tmp_path, "a-1.pvti", "p1.vti", "p2.vti")
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    header = open(a).read()
    real = deletion.delete_file

    def then_publish(item, f, *rest, **kw):
        out = real(item, f, *rest, **kw)
        if f == item.path:
            with open(a, "w") as h:                    # the header only: the pieces
                h.write(header)                        # keep their generation
        return out
    monkeypatch.setattr(deletion, "delete_file", then_publish)
    deletion.delete(it, str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a-1.pvti", "p1.vti", "p2.vti"]


def test_replay_without_a_marker_is_allowed():
    """Replaying a finished run's files is the main use: a marker is checked
    when one is given, not required."""
    a = parse_args(["--watch", "w", "--pattern", "x", "--script", __file__, "--replay"])
    assert a.replay and a.marker is None


@pytest.mark.parametrize("pid", ["0", "-1", "2147483648", str(10 ** 30)])
def test_pid_must_name_a_process(pid):
    with pytest.raises(SystemExit):
        parse_args(BASE + ["--pid", pid])


def test_a_directory_named_like_a_claim_is_not_recovered(tmp_path):
    d = tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    d.mkdir()
    deletion.recover_claims(str(tmp_path))
    assert d.is_dir() and not (tmp_path / "s_1.vti").exists()


def test_a_new_hand_off_replaces_a_held_entry_before_the_policy(tmp_path, monkeypatch):
    """every:2 over steps 1-4 runs 1 and 3. Step 3, held behind step 2, is
    handed out again: the stale entry must not take a policy slot."""
    rc, executed = _scripted_run(tmp_path, monkeypatch,
                                 [([1, 3], [2]), ([3], [2]), ([2, 4], []), ([], [])],
                                 "--replay", "--policy", "every:2")
    assert executed == [1, 3] and rc == 0


def test_a_restored_file_is_reported_restored_when_the_claim_cannot_be_removed(tmp_path,
                                                                                monkeypatch):
    claim = tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("data")
    real_remove = os.remove

    def remove(p, *a, **kw):
        if str(p) == str(claim):
            raise PermissionError(1, "read-only")
        return real_remove(p, *a, **kw)
    monkeypatch.setattr(os, "remove", remove)
    monkeypatch.setattr(deletion, "stopped", None)
    assert deletion._restore(str(claim), str(tmp_path / "s_1.vti")) == "restored"
    assert (tmp_path / "s_1.vti").read_text() == "data"
    # the claim name still holds it: deleting it under its own name would let a
    # later run find the name free and put this processed generation back
    assert deletion.stopped and "cannot remove" in deletion.stopped


def test_a_setup_failure_still_writes_a_summary(tmp_path):
    """--watch is a regular file: setup fails after the timings were opened."""
    import json
    (tmp_path / "w").write_text("not a directory")
    perf = tmp_path / "perf"
    with pytest.raises(OSError):
        cli.main(["--watch", str(tmp_path / "w"), "--pattern", "x", "--script", __file__,
                  "--perf-dir", str(perf), "--quiet", "--mpi", "off", "--replay"])
    s = json.loads((perf / "inshimtu_timers" / "summary.json").read_text())
    assert s["complete"] is False and s["finalized"] is False
    assert s["ended_because"].startswith("fatal error:")


def test_a_rewritten_step_whose_new_file_disappears_counts_as_failed(tmp_path, monkeypatch):
    (tmp_path / "s_1.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")

    def gone():
        if (tmp_path / "s_1.vti").exists():
            os.remove(tmp_path / "s_1.vti")             # the producer removes it
        return [], []
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), gone], "--replay", read=read)
    assert executed == [] and rc == 1


def test_a_time_that_is_not_finite_fails_the_step(tmp_path, monkeypatch):
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])], "--replay",
                                 "--dt", "1e308", time_of=lambda s: None)
    assert executed == [1] and rc == 1        # step 2: 2e308 is infinite


def test_a_step_number_too_big_for_a_float_fails_that_step_only(tmp_path, monkeypatch):
    big = 10 ** 400                              # a name with 401 digits
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, big], []), ([], [])], "--replay",
                                 time_of=lambda s: None)
    assert executed == [1] and rc == 1


def _with_stats(monkeypatch):
    """Items handed out carry their files' stats, as the real watcher's do."""
    from inshimtu2 import watch
    real_item = watch.Item

    def item(**kw):
        it = real_item(**kw)
        it.stats = watch.stats([it.path])
        return it
    monkeypatch.setattr(watch, "Item", item)


def test_missing_bindings_write_a_summary_and_say_what_is_missing(tmp_path, monkeypatch):
    import json
    from inshimtu2 import catalyst_driver

    def missing():
        raise catalyst_driver.MissingBindings("inshimtu2 needs Catalyst 2 ... CATALYST_WRAP_PYTHON")
    monkeypatch.setattr(catalyst_driver, "_import_catalyst", missing)
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    perf = tmp_path / "perf"
    with pytest.raises(SystemExit, match="CATALYST_WRAP_PYTHON"):
        cli.main(["--watch", str(tmp_path / "w"), "--pattern", "x", "--script", __file__,
                  "--perf-dir", str(perf), "--quiet", "--replay"])
    s = json.loads((perf / "inshimtu_timers" / "summary.json").read_text())
    assert s["complete"] is False and "MissingBindings" in s["ended_because"]


def test_a_replacement_link_whose_target_is_not_there_yet_is_put_back(tmp_path):
    from inshimtu2.watch import file_generation
    f = tmp_path / "p1.vti"
    f.write_text("old")
    expected = file_generation(str(f))
    f.unlink()
    os.symlink("not-yet.vti", f)                         # the producer's replacement
    assert _remove_if_unchanged(str(f), expected) is False
    assert os.path.islink(f) and os.readlink(f) == "not-yet.vti"
    assert [p.name for p in tmp_path.iterdir()] == ["p1.vti"]


def test_a_claimed_link_is_put_back_as_the_link(tmp_path):
    (tmp_path / "target.vti").write_text("data")
    claim = tmp_path / f"p.vti.inshimtu-deleting-{_dead_pid()}"
    os.symlink("target.vti", claim)
    assert deletion._restore(str(claim), str(tmp_path / "p.vti")) == "restored"
    assert os.path.islink(tmp_path / "p.vti")


def test_a_claim_in_a_piece_subdirectory_is_recovered(tmp_path):
    sub = tmp_path / "step-000010"
    sub.mkdir()
    claim = sub / f"piece_0.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("data")
    deletion.recover_claims(str(tmp_path))
    assert (sub / "piece_0.vti").read_text() == "data" and not claim.exists()


def test_a_lost_retry_gives_its_policy_pick_back(tmp_path, monkeypatch):
    """every:2: step 1 is picked, rewritten during its read, then removed. A
    new file under its name later is a new arrival, counted by the policy."""
    for st in (2, 3):
        (tmp_path / f"s_{st}.vti").write_text("x")
    (tmp_path / "s_1.vti").write_text("old")
    read = _rewrite_once(tmp_path, monkeypatch, "during the read")

    def gone():
        if (tmp_path / "s_1.vti").exists():
            os.remove(tmp_path / "s_1.vti")
        return [], []

    def again():
        (tmp_path / "s_1.vti").write_text("new arrival")
        return [1, 2, 3], []
    checks = []

    class AfterThree:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            checks.append(1)
            return "done file" if len(checks) > 3 else None
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), gone, again, ([], [])],
                                 "--done", str(tmp_path / "d"), "--policy", "every:2",
                                 read=read, ending=AfterThree)
    assert executed == [2] and rc == 1


def test_a_held_file_that_is_gone_takes_no_policy_pick(tmp_path, monkeypatch):
    """--policy latest: step 3 waits behind step 1 and is removed meanwhile;
    step 1, which is there, must run (not be skipped for the missing one)."""
    for st in (1, 3):
        (tmp_path / f"s_{st}.vti").write_text("x")
    _with_stats(monkeypatch)

    def remove_3():
        os.remove(tmp_path / "s_3.vti")
        return [1], []
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([3], [1]), remove_3, ([], [])],
                                 "--replay", "--policy", "latest", "--delete")
    assert executed == [1] and rc == 1
    assert not (tmp_path / "s_1.vti").exists()            # run, then deleted


def test_a_rewrite_found_after_the_drain_deadline_is_not_read_again(tmp_path, monkeypatch):
    (tmp_path / "s_1.vti").write_text("old")
    slow = _rewrite_once(tmp_path, monkeypatch, "during the read")

    def read(path, rank=0, size=1):
        time.sleep(0.5)                                   # the deadline passes meanwhile
        return slow(path, rank, size)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([1], []), ([], [])],
                                 "--replay", "--drain-timeout", "0.2", read=read)
    assert executed == [] and rc == 1


def test_a_signal_during_discovery_deletes_no_skipped_file(tmp_path, monkeypatch):
    import signal
    for st in (1, 2):
        (tmp_path / f"s_{st}.vti").write_text("x")

    def scan_then_signal():
        os.kill(os.getpid(), signal.SIGTERM)
        return [1, 2], []
    rc, executed = _scripted_run(tmp_path, monkeypatch, [scan_then_signal, ([], [])],
                                 "--replay", "--policy", "latest", "--delete")
    assert executed == [] and rc == 1
    assert (tmp_path / "s_1.vti").exists() and (tmp_path / "s_2.vti").exists()


def test_a_found_file_that_disappears_before_a_signal_counts_as_failed(tmp_path, monkeypatch):
    """Found incomplete, then removed: it was never visualized."""
    import signal
    from test_watch import PVTI_OF, write
    write(tmp_path / "a-1.pvti", PVTI_OF.format('<Piece Source="missing.vti"/>'))
    calls = []

    class RemoveThenSignal:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival=None):
            calls.append(1)
            if len(calls) == 1:
                os.remove(tmp_path / "a-1.pvti")
                os.kill(os.getpid(), signal.SIGTERM)
            return None

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            pass
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", Driver)
    monkeypatch.setattr(cli, "Ending", RemoveThenSignal)
    rc = cli.main(["--watch", str(tmp_path), "--pattern", r"a-(\d+)\.pvti", "--script", __file__,
                   "--existing", "--done", str(tmp_path / "d"), "--poll", "0.01", "--quiet"])
    assert rc == 1


def test_pieces_a_header_names_by_cleanup_time_are_kept(tmp_path, monkeypatch):
    """A header outside --pattern that appears during Catalyst names a piece
    of the step: cleanup must see it."""
    from test_watch import PVTI_OF, write
    _pvti(tmp_path, "a-1.pvti", "p1.vti", "p2.vti")

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, *a, **kw):
            write(tmp_path / "archive.pvti", PVTI_OF.format('<Piece Source="p1.vti"/>'))
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            pass
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", Driver)
    monkeypatch.setattr(cli, "read", lambda path, rank=0, size=1: _FakeData())
    rc = cli.main(["--watch", str(tmp_path), "--pattern", r"a-(\d+)\.pvti", "--script", __file__,
                   "--existing", "--replay", "--delete", "--poll", "0.01", "--quiet"])
    assert rc == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["archive.pvti", "p1.vti"]


def test_without_delete_a_claim_is_reported_not_put_back(tmp_path, capsys):
    claim = tmp_path / f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("data")
    deletion.recover_claims(str(tmp_path), restore=False)
    assert claim.exists() and not (tmp_path / "s_1.vti").exists()
    assert "--delete" in capsys.readouterr().err


def test_a_claim_with_this_processs_pid_is_an_earlier_processs(tmp_path):
    """Recovery runs before this process claims anything: a reused pid."""
    claim = tmp_path / f"s_1.vti.inshimtu-deleting-{os.getpid()}"
    claim.write_text("data")
    deletion.recover_claims(str(tmp_path))
    assert (tmp_path / "s_1.vti").read_text() == "data" and not claim.exists()


@pytest.mark.parametrize("noreplace", [True, False])
def test_a_claim_never_replaces_an_earlier_claim(tmp_path, monkeypatch, noreplace):
    from inshimtu2.watch import file_generation
    if not noreplace:                                       # a file system without it
        def unsupported(*a):
            raise OSError(38, "not supported")
        monkeypatch.setattr(deletion, "_rename_noreplace", unsupported)
    f = tmp_path / "s_1.vti"
    f.write_text("this run's")
    earlier = tmp_path / f"s_1.vti.inshimtu-deleting-{os.getpid()}"
    earlier.write_text("an earlier run's only copy")
    assert _remove_if_unchanged(str(f), file_generation(str(f))) is False
    assert f.read_text() == "this run's" and earlier.read_text() == "an earlier run's only copy"


def test_a_header_stays_when_a_piece_was_rewritten_under_it(tmp_path):
    """The watcher counts a rewritten piece under an unchanged header as a
    new step, found through the header: cleanup must not take the header."""
    from inshimtu2.watch import piece_files, stats
    from test_watch import write
    a = _pvti(tmp_path, "a-1.pvti", "p1.vti", "p2.vti")
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    write(tmp_path / "p1.vti", "<VTKFile>new generation</VTKFile>\n", mtime=4000)
    assert deletion.delete(it, str(tmp_path)) is False
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a-1.pvti", "p1.vti", "p2.vti"]


class OneRank(FakeComm):
    """mpi4py with one rank: collectives return what they are given."""

    def __init__(self):
        super().__init__(rank=0, size=1)

    def bcast(self, obj, root=0):
        return obj

    def allreduce(self, obj, op=None):
        return obj

    def allgather(self, obj):
        return [obj]

    def gather(self, obj, root=0):
        return [obj]

    def Barrier(self):
        pass


def test_one_mpi_rank_has_no_vote(tmp_path, monkeypatch):
    """--mpi on with one rank: no collective vote on each step."""
    agrees = []
    monkeypatch.setattr(cli, "_mpi_op", lambda name: name)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])], "--replay",
                                 comm=OneRank(), on_execute=lambda s, kw: agrees.append(kw["agree"]))
    assert executed == [1, 2] and agrees == [None, None] and rc == 0


def test_a_rewrite_rejected_at_the_deadline_is_not_read_again(tmp_path, monkeypatch):
    """Its new generation is handed out once more: it is not read (it was
    counted as failed), nor deleted as a skipped file."""
    (tmp_path / "s_1.vti").write_text("old")
    slow = _rewrite_once(tmp_path, monkeypatch, "during the read")
    reads = []

    def read(path, rank=0, size=1):
        reads.append(path)
        time.sleep(0.4)                                   # the deadline passes meanwhile
        return slow(path, rank, size)
    # step 2 never completes: the drain goes on to its deadline
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], [2]), ([1], [2]), ([], [2])],
                                 "--replay", "--drain-timeout", "0.1", "--delete", read=read)
    assert len(reads) == 1 and executed == [] and rc == 1
    assert (tmp_path / "s_1.vti").exists()


def test_a_header_republished_in_the_same_batch_protects_its_pieces(tmp_path, monkeypatch):
    """a-1 is cleaned up; during step 2, a new a-1.pvti names the shared
    piece again: step 2's cleanup must keep it."""
    from test_watch import PVTI_OF, write
    _pvti(tmp_path, "a-1.pvti", "shared.vti")
    _pvti(tmp_path, "a-2.pvti", "shared.vti")

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, step, *a, **kw):
            if step == 2:                       # incomplete: it stays pending, naming the piece
                assert not (tmp_path / "a-1.pvti").exists()   # step 1's cleanup removed it
                write(tmp_path / "a-1.pvti",
                      PVTI_OF.format('<Piece Source="shared.vti"/><Piece Source="later.vti"/>'))
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            pass
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", Driver)
    monkeypatch.setattr(cli, "read", lambda path, rank=0, size=1: _FakeData())
    cli.main(["--watch", str(tmp_path), "--pattern", r"a-(\d+)\.pvti", "--script", __file__,
              "--existing", "--replay", "--delete", "--drain-timeout", "0.3", "--poll", "0.01",
              "--quiet"])
    # step 2's cleanup ran (its header went) and kept the piece the new a-1 names
    assert not (tmp_path / "a-2.pvti").exists()
    assert (tmp_path / "a-1.pvti").exists() and (tmp_path / "shared.vti").exists()


def test_a_claim_whose_pid_is_now_another_program_is_put_back(tmp_path):
    import subprocess
    p = subprocess.Popen(["sleep", "30"])                # a live process, not Inshimtu
    try:
        claim = tmp_path / f"s_1.vti.inshimtu-deleting-{p.pid}"
        claim.write_text("data")
        deletion.recover_claims(str(tmp_path))
        assert (tmp_path / "s_1.vti").read_text() == "data"
    finally:
        p.kill()
        p.wait()


def test_a_path_rejected_at_the_deadline_is_counted_once(tmp_path, monkeypatch):
    """Rejected (rewritten after the deadline), then its replacement is still
    incomplete when the deadline's accounting runs: two inputs, two failures."""
    import json
    (tmp_path / "s_1.vti").write_text("old")
    slow = _rewrite_once(tmp_path, monkeypatch, "during the read")

    def read(path, rank=0, size=1):
        time.sleep(0.4)
        return slow(path, rank, size)
    _scripted_run(tmp_path, monkeypatch, [([1], [2]), ([], [1, 2])], "--replay",
                  "--drain-timeout", "0.1", "--perf-dir", str(tmp_path / "perf"), read=read)
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["failed"] == 2, s


def test_a_header_republished_during_skip_cleanup_protects_its_pieces(tmp_path, monkeypatch):
    """--policy latest skips a-1 and a-2 (sharing a piece); a new a-1 that
    names the piece appears after a-1's cleanup: a-2's cleanup must keep it."""
    from test_watch import PVTI_OF, write
    _pvti(tmp_path, "a-1.pvti", "shared.vti")
    _pvti(tmp_path, "a-2.pvti", "shared.vti")
    _pvti(tmp_path, "a-3.pvti", "own.vti")
    real = deletion.delete

    def then_republish(item, root=None, keep=()):
        out = real(item, root, keep)
        if item.path.endswith("a-1.pvti"):       # incomplete: it stays pending
            assert out and not (tmp_path / "a-1.pvti").exists()   # the cleanup removed it
            write(tmp_path / "a-1.pvti",
                  PVTI_OF.format('<Piece Source="shared.vti"/><Piece Source="later.vti"/>'))
        return out

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def execute(self, *a, **kw):
            return 0.0, 0.0

        def release(self):
            pass

        def finalize(self):
            pass
    monkeypatch.setattr(deletion, "delete", then_republish)
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", Driver)
    monkeypatch.setattr(cli, "read", lambda path, rank=0, size=1: _FakeData())
    cli.main(["--watch", str(tmp_path), "--pattern", r"a-(\d+)\.pvti", "--script", __file__,
              "--existing", "--replay", "--policy", "latest", "--delete", "--drain-timeout", "0.3",
              "--poll", "0.01", "--quiet"])
    # a-2's cleanup ran (its header went) and kept the piece the new a-1 names
    assert not (tmp_path / "a-2.pvti").exists() and (tmp_path / "shared.vti").exists()


def test_a_piece_in_a_linked_directory_is_not_deleted(tmp_path):
    """Reached through a link to a directory: kept (deletion goes from the
    watched directory without following links)."""
    from inshimtu2.watch import piece_files, stats
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "p1.vti").write_text("piece")
    os.symlink("real", tmp_path / "linked")
    from test_watch import PVTI_OF, write
    write(tmp_path / "a-1.pvti", PVTI_OF.format('<Piece Source="linked/p1.vti"/>'))
    a = str(tmp_path / "a-1.pvti")
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    assert deletion.delete(it, str(tmp_path)) is True                  # the header goes
    assert (real_dir / "p1.vti").exists()


def test_a_claimed_piece_is_reported_not_put_back(tmp_path, monkeypatch, capsys):
    """Its header was deleted first: nothing would read it again."""
    sub = tmp_path / "step-000010"
    sub.mkdir()
    claim = sub / f"piece_0.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("data")
    _scripted_run(tmp_path, monkeypatch, [([], [])], "--replay", "--delete")
    assert claim.exists() and not (sub / "piece_0.vti").exists()
    assert "--pattern" in capsys.readouterr().err


def test_a_ready_file_that_cannot_take_the_drain_line_does_not_end_the_run(tmp_path, monkeypatch):
    """The 'stopping:' line is a courtesy: a ready file made read-only (or
    removed with its directory) must not turn a finished run into a failure."""
    ready = tmp_path / "flags" / "ready"
    ready.parent.mkdir()

    done = []

    def lock(step, kw):
        ready.unlink()
        ready.parent.rmdir()                     # the append then has nowhere to go
        done.append(step)

    class AfterStep1:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival):
            return "done file" if done else None
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])],
                                 "--done", str(tmp_path / "done"), "--ready-file", str(ready),
                                 on_execute=lock, ending=AfterStep1)
    assert executed == [1] and rc == 0


class RankZeroOfTwo(OneRank):
    """Rank 0 of two; rank 1 agrees with everything, and reports ``peer`` at
    the end of the run."""

    def __init__(self, peer):
        super().__init__()
        self.size, self.peer = 2, peer

    def allgather(self, obj):
        return [obj, obj]

    def gather(self, obj, root=0):
        return [obj, self.peer]


@pytest.mark.parametrize("peer,field", [((True, "OSError: [Errno 28] disk full"), "step_log_error"),
                                        ((False, None), "finalized")])
def test_the_summary_covers_every_rank(tmp_path, monkeypatch, peer, field):
    """Rank 1 could not close its step log, or its finalize failed: rank 0's
    summary must not say complete."""
    import json
    monkeypatch.setattr(cli, "_mpi_op", lambda name: name)
    _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                  "--perf-dir", str(tmp_path / "perf"), comm=RankZeroOfTwo(peer))
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["complete"] is False, s
    if field == "step_log_error":
        assert s["step_log_error"] == {"1": peer[1]} and s["finalized"] is True
    else:
        assert s["finalized"] is False and "step_log_error" not in s


def test_a_file_counted_at_the_deadline_is_not_counted_again_when_it_vanishes(tmp_path, monkeypatch):
    """Never complete by the deadline (one failure), then gone before the
    run's last accounting: still one failure."""
    import json
    # --drain-timeout 0: the first pass is the deadline's; the file goes
    # between its scan and the run's last accounting
    _scripted_run(tmp_path, monkeypatch, [([], [1], [1])], "--replay", "--drain-timeout", "0",
                  "--perf-dir", str(tmp_path / "perf"))
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["failed"] == 1, s


def test_recovery_never_follows_a_directory_swapped_for_a_link(tmp_path, monkeypatch):
    """The walk saw a directory; by the time of the restore it is a link to
    somewhere outside the watched directory: nothing there is touched."""
    monkeypatch.setattr(deletion, "stopped", None)    # (set here; restored after)
    watched, outside = tmp_path / "watched", tmp_path / "outside"
    watched.mkdir()
    outside.mkdir()
    name = f"s_1.vti.inshimtu-deleting-{_dead_pid()}"
    (outside / name).write_text("data")
    os.symlink(outside, watched / "sub")
    monkeypatch.setattr(cli.os, "walk",
                        lambda root: iter([(str(watched / "sub"), [], [name])]))
    deletion.recover_claims(str(watched))
    assert (outside / name).exists() and not (outside / "s_1.vti").exists()


def _summary(tmp_path):
    import json
    return json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())


def test_a_signal_counts_a_held_step_waiting_again_once(tmp_path, monkeypatch):
    """Replay holds step 2 behind step 1; a newer, incomplete step 2 is then
    waiting too when SIGTERM comes: two inputs, two failures."""
    import signal
    calls = []

    def scan():
        calls.append(1)
        if len(calls) == 1:
            return [2], [1]
        if len(calls) == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return [], [1, 2]
    rc, executed = _scripted_run(tmp_path, monkeypatch, [scan], "--replay",
                                 "--perf-dir", str(tmp_path / "perf"))
    assert executed == [] and _summary(tmp_path)["failed"] == 2


def test_a_file_complete_only_after_the_deadline_is_not_admitted(tmp_path, monkeypatch):
    """Step 2 runs past the drain's deadline; step 1 becomes ready after it:
    too late, as the deadline would have found it incomplete."""
    class Now:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival):
            return "done file"
    rc, executed = _scripted_run(
        tmp_path, monkeypatch, [([2], [1]), ([1], []), ([], [])],
        "--done", str(tmp_path / "done"), "--drain-timeout", "0.2", "--perf-dir",
        str(tmp_path / "perf"), ending=Now, on_execute=lambda s, kw: time.sleep(0.4))
    assert executed == [2] and rc == 1 and _summary(tmp_path)["failed"] == 1


def test_a_held_header_whose_piece_went_is_counted_once_at_the_deadline(tmp_path, monkeypatch):
    """Replay holds step 2; a piece of it goes. It fails then, once (the
    watcher keeps a header handed out as done while only a piece is
    missing), and step 1 fails at the deadline."""
    (tmp_path / "s_2.vti").write_text("header")
    monkeypatch.setattr(cli, "_generation", lambda it: "gone")
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([2], [1]), ([], [1])], "--replay",
                                 "--drain-timeout", "0.2", "--perf-dir", str(tmp_path / "perf"))
    assert executed == [] and _summary(tmp_path)["failed"] == 2


def test_no_rank_can_abort_before_the_summary_is_written(tmp_path, monkeypatch):
    """Rank 1 failed to finalize: it raises (and the job aborts) only after
    the barrier that follows rank 0's summary."""
    seen = []

    class Watching(RankZeroOfTwo):
        def Barrier(self):
            seen.append((tmp_path / "perf" / "inshimtu_timers" / "summary.json").exists())
    monkeypatch.setattr(cli, "_mpi_op", lambda name: name)
    _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                  "--perf-dir", str(tmp_path / "perf"), comm=Watching((False, None)))
    assert seen and seen[-1] is True


def test_a_blank_mpi_launcher_still_lets_the_end_to_end_tests_load(tmp_path):
    import subprocess
    import sys
    from conftest import ROOT
    env = dict(os.environ, INSHIMTU_MPIEXEC="  ")
    env.pop("PYTEST_ADDOPTS", None)          # the parent's selection (-k) is not the child's
    p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p",
                        "no:cacheprovider", os.path.join("tests", "test_end_to_end.py")],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


def test_a_claim_that_cannot_be_set_aside_stops_deleting(tmp_path, monkeypatch):
    """An unread generation still under its claim name: a later run would put
    it back once the newer file was deleted, so nothing more is deleted."""
    from inshimtu2.watch import stats
    monkeypatch.setattr(deletion, "stopped", None)
    f = tmp_path / "last.vti"
    f.write_text("A")
    it = Item(path=str(f), step=1, stats=stats([str(f)]))
    f.write_text("BB")                                  # newer than handed out
    real_lstat = os.lstat

    calls = []

    def check_then_write(path, dir_fd=None):
        calls.append(path)
        if len(calls) == 1:
            return it.stats[str(f)]                     # the check before the claim missed "BB"
        if len(calls) == 2:
            f.write_text("CCC")                         # newer still: the name is taken
        return ("not", "what was handed out")

    def lstat(path, *a, **kw):
        if ".inshimtu-deleting-" in str(path):
            raise PermissionError(1, "no")
        return real_lstat(path, *a, **kw)
    monkeypatch.setattr(deletion, "file_generation", check_then_write)
    # the claim is taken whatever the file system offers; setting it aside fails
    monkeypatch.setattr(deletion, "_rename_noreplace", _rename_noreplace)
    monkeypatch.setattr(os, "lstat", lstat)
    deletion.delete(it, str(tmp_path))
    monkeypatch.setattr(os, "lstat", real_lstat)
    assert deletion.stopped
    other = tmp_path / "other.vti"
    other.write_text("x")
    assert deletion.delete(Item(path=str(other), step=2, stats=stats([str(other)])),
                       str(tmp_path)) is False
    assert other.exists()


def test_each_run_starts_deleting_afresh(tmp_path, monkeypatch):
    monkeypatch.setattr(deletion, "stopped", "an earlier run's")
    (tmp_path / "s_1.vti").write_text("x")
    _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay", "--delete")
    assert not (tmp_path / "s_1.vti").exists()


def test_piece_cleanup_stops_when_deleting_stops_midway(tmp_path, monkeypatch):
    """The first piece is put back but its claim name stays: --delete stops,
    and the second piece is not deleted."""
    from inshimtu2.watch import piece_files, stats
    monkeypatch.setattr(deletion, "stopped", None)
    a = _pvti(tmp_path, "a-1.pvti", "p1.vti", "p2.vti")
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    real = deletion.delete_file

    def p1_stops(item, f, *rest, **kw):
        if f.endswith("p1.vti"):
            deletion.stop("p1.vti put back, its claim name stays")
            return deletion.KEEP
        return real(item, f, *rest, **kw)
    monkeypatch.setattr(deletion, "delete_file", p1_stops)
    deletion.delete(it, str(tmp_path))
    assert (tmp_path / "p2.vti").exists()


def test_a_step_log_error_does_not_replace_a_catalyst_failure(tmp_path, monkeypatch):
    """The CatalystFailed in flight is what main() must see (with several
    ranks it is the agreed one: every rank waits for rank 0's summary)."""
    from inshimtu2.catalyst_driver import CatalystFailed
    from inshimtu2.perf import PerfLog

    def fail(step, kw):
        raise CatalystFailed(f"step {step}: catalyst_execute failed")
    errors = [OSError(28, "disk full")]                 # once: then it is closed
    monkeypatch.setattr(PerfLog, "close_steps", lambda self: errors.pop() if errors else None)
    with pytest.raises(CatalystFailed):
        _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                      "--perf-dir", str(tmp_path / "perf"), on_execute=fail)
    s = _summary(tmp_path)
    assert s["complete"] is False and "disk full" in s["step_log_error"]["0"]


def test_a_link_replaced_by_a_new_link_to_the_same_target_is_kept(tmp_path):
    """The simulation publishes each step as a new symbolic link to the same
    file: the new link has not been visualized, and deleting removes links."""
    from inshimtu2.watch import stats
    (tmp_path / "data.vti").write_text("A")
    link = tmp_path / "last.vti"
    os.symlink("data.vti", link)
    it = Item(path=str(link), step=1, stats=stats([str(link)]))
    os.symlink("data.vti", tmp_path / "new.lnk")
    os.replace(tmp_path / "new.lnk", link)
    assert deletion.delete(it, str(tmp_path)) is False
    assert link.is_symlink() and os.readlink(link) == "data.vti"


def test_an_input_replaced_by_a_dangling_link_before_the_claim_is_put_back(tmp_path, monkeypatch):
    """The producer replaces the input by a link to a file not there yet,
    after the first check and before the claim's rename: the link is the
    producer's, so it is put back under its name, not left as the claim."""
    from inshimtu2.watch import stats
    f = tmp_path / "s_1.vti"
    f.write_text("A")
    it = Item(path=str(f), step=1, stats=stats([str(f)]))
    real_take = deletion._take

    def take(src, claim, at=deletion.HERE):
        os.remove(f)
        os.symlink("not_yet.vti", f)                 # replaced in between
        return real_take(src, claim, at)
    monkeypatch.setattr(deletion, "_take", take)
    assert deletion.delete(it, str(tmp_path)) is False
    assert f.is_symlink() and os.readlink(f) == "not_yet.vti"
    assert [p.name for p in tmp_path.iterdir()] == ["s_1.vti"]      # no claim left


def test_an_unchanged_link_is_still_deleted(tmp_path):
    from inshimtu2.watch import stats
    (tmp_path / "data.vti").write_text("A")
    link = tmp_path / "last.vti"
    os.symlink("data.vti", link)
    it = Item(path=str(link), step=1, stats=stats([str(link)]))
    assert deletion.delete(it, str(tmp_path)) is True
    assert not os.path.lexists(link) and (tmp_path / "data.vti").exists()


def test_replay_keeps_order_when_a_released_step_must_be_found_again(tmp_path, monkeypatch):
    """Steps 2 and 3 wait for step 1; when they are released, step 2 has been
    rewritten: step 3 must wait for its new generation, not run first."""
    real = cli._generation
    seen = []

    def step2_rewritten_once(it):
        if it.step == 2 and not seen:
            seen.append(1)
            return "changed"
        return real(it)
    monkeypatch.setattr(cli, "_generation", step2_rewritten_once)
    for st in (1, 2, 3):
        (tmp_path / f"s_{st}.vti").write_text("x")       # a deferred file must be there
    rc, executed = _scripted_run(tmp_path, monkeypatch,
                                 [([2, 3], [1]), ([1], []), ([2], []), ([], [])], "--replay")
    assert executed == [1, 2, 3] and rc == 0


def test_a_new_generation_of_a_held_step_after_the_deadline_is_late(tmp_path, monkeypatch):
    """Step 3 waits behind step 2; step 1 runs past the deadline; a new step 3
    then becomes ready: it passed readiness too late, so it does not run."""
    rc, executed = _scripted_run(
        tmp_path, monkeypatch, [([1, 3], [2]), ([3], [2]), ([], [2])], "--replay",
        "--drain-timeout", "0.2", "--perf-dir", str(tmp_path / "perf"),
        on_execute=lambda s, kw: time.sleep(0.4))
    assert executed == [1] and _summary(tmp_path)["failed"] == 2


@pytest.mark.parametrize("replaced", [False, True])
def test_nothing_is_changed_in_a_directory_moved_out_of_the_watch(tmp_path, replaced):
    """The pinned directory was moved out of the watched tree (and, perhaps,
    a new one made at its path) after it was opened: its file stays."""
    from inshimtu2.watch import file_generation
    watched, sub = tmp_path / "watched", tmp_path / "watched" / "sub"
    sub.mkdir(parents=True)
    (sub / "p.vti").write_text("piece")
    gen = file_generation(str(sub / "p.vti"))
    at = deletion.At(deletion.open_dir_in(str(watched), str(sub)), str(sub), str(watched))
    try:
        os.rename(sub, tmp_path / "moved")
        if replaced:
            sub.mkdir()
        try:
            removed = _remove_if_unchanged("p.vti", gen, at=at)
        except OSError:
            removed = False
    finally:
        os.close(at.fd)
    assert removed is False and (tmp_path / "moved" / "p.vti").read_text() == "piece"
    assert [p.name for p in (tmp_path / "moved").iterdir()] == ["p.vti"]     # no claim left


def test_a_file_that_passed_readiness_after_the_deadline_is_late(tmp_path, monkeypatch):
    """The scan began before the deadline, but the file passed its check
    after it (a slow scan): too late."""
    class Now:
        def __init__(self, **kw):
            pass

        def check(self, last_arrival):
            return "done file"
    rc, executed = _scripted_run(
        tmp_path, monkeypatch, [([], [1]), ([1], []), ([], [])], "--done", str(tmp_path / "done"),
        "--drain-timeout", "0.5", "--perf-dir", str(tmp_path / "perf"), ending=Now,
        ready_at=lambda s: time.time() + 10)
    assert executed == [] and rc == 1 and _summary(tmp_path)["failed"] == 1


def test_no_restore_in_a_directory_moved_out_after_the_claim(tmp_path):
    """The directory moves after the file was claimed: the claim is not put
    back there (nothing more is changed in it), and --delete stops."""
    watched, sub = tmp_path / "watched", tmp_path / "watched" / "sub"
    sub.mkdir(parents=True)
    (sub / "p.vti").write_text("piece")
    at = deletion.At(deletion.open_dir_in(str(watched), str(sub)), str(sub), str(watched))
    real = deletion.file_generation

    calls = []

    def move_then(path, dir_fd=None):
        calls.append(path)
        if len(calls) == 2:                             # on the claimed file
            os.rename(sub, tmp_path / "moved")
        return real(path, dir_fd=dir_fd)
    try:
        deletion.file_generation, saved = move_then, deletion.file_generation
        try:
            assert _remove_if_unchanged("p.vti", real(str(sub / "p.vti")), at=at) is False
        finally:
            deletion.file_generation = saved
    finally:
        os.close(at.fd)
    names = [p.name for p in (tmp_path / "moved").iterdir()]
    assert len(names) == 1 and ".inshimtu-deleting-" in names[0]
    assert deletion.stopped and "moved" in deletion.stopped
    assert real is deletion.file_generation


def test_a_piece_a_header_in_a_subdirectory_names_is_kept_without_recursive(tmp_path):
    """step-1.pvti names sub/shared.vti; sub/archive.pvti (not watched without
    --recursive) names it too: it stays."""
    from inshimtu2.watch import Watcher, piece_files, stats
    _pvti(tmp_path, "step-1.pvti", "sub/shared.vti")
    _pvti(tmp_path / "sub", "archive.pvti", "shared.vti")
    w = Watcher(str(tmp_path), r"step-(\d+)\.pvti", existing=True, recursive=False)
    a = str(tmp_path / "step-1.pvti")
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    assert deletion.delete(it, str(tmp_path), deletion.Keep(owners=w.piece_owners(), header=a))
    assert (tmp_path / "sub" / "shared.vti").exists()


# -- the deletion path, from an audit of it --------------------------------
def _hdr(path, pieces):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<?xml version="1.0"?>\n<VTKFile type="PImageData"><PImageData>'
                    + "".join(f'<Piece Source="{p}"/>' for p in pieces)
                    + "</PImageData></VTKFile>\n")


def _handed(root, pattern, recursive=False):
    from inshimtu2.watch import Watcher
    w = Watcher(str(root), pattern, existing=True, recursive=recursive)
    return w, w.scan(force=True)[0]


def test_a_header_written_during_the_cleanup_protects_a_later_piece(tmp_path, monkeypatch):
    """a.pvti names a0.vti and shared.vti; b.pvti, naming shared.vti, is
    written after a0.vti went: shared.vti stays for b."""
    for p in ("a0.vti", "shared.vti"):
        (tmp_path / p).write_text("<VTKFile></VTKFile>")
    _hdr(tmp_path / "a.pvti", ["a0.vti", "shared.vti"])
    w, it = _handed(tmp_path, r"a\.pvti")
    real = deletion.delete_file

    def then_b(item, f, *a, **kw):
        out = real(item, f, *a, **kw)
        if f.endswith("a0.vti"):
            _hdr(tmp_path / "b.pvti", ["shared.vti"])
        return out
    monkeypatch.setattr(deletion, "delete_file", then_b)
    deletion.delete(it, str(tmp_path), deletion.Keep(owners=w.piece_owners, header=it.path))
    assert (tmp_path / "shared.vti").exists() and not (tmp_path / "a0.vti").exists()


def test_a_header_whose_directory_was_renamed_keeps_its_pieces(tmp_path, monkeypatch):
    """run/ is renamed to run_old/ during the cleanup: the header was not
    removed (it moved), so the piece it names stays."""
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "x.vti").write_text("<VTKFile></VTKFile>")
    _hdr(tmp_path / "run" / "h.pvti", ["../p/x.vti"])
    w, it = _handed(tmp_path, r"h\.pvti", recursive=True)
    real, moved = deletion._take, []

    def take(f, claim, at=deletion.HERE):
        if not moved:
            moved.append(1)
            os.rename(tmp_path / "run", tmp_path / "run_old")
        return real(f, claim, at)
    monkeypatch.setattr(deletion, "_take", take)
    assert deletion.delete(it, str(tmp_path), deletion.Keep(owners=w.piece_owners, header=it.path)) is False
    assert (tmp_path / "p" / "x.vti").exists() and (tmp_path / "run_old" / "h.pvti").exists()


def test_a_failed_directory_check_claims_nothing(tmp_path):
    """sub/ moved out and a link put at its path: the check fails (ELOOP or
    ENOTDIR), and no claim is made in the moved directory."""
    from inshimtu2.watch import file_generation
    root, out = tmp_path / "w", tmp_path / "outside"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "p.vti").write_text("x")
    gen = file_generation(str(root / "sub" / "p.vti"))
    at = deletion.At(deletion.open_dir_in(str(root), str(root / "sub")), str(root / "sub"), str(root))
    try:
        os.rename(root / "sub", out)
        os.symlink(out, root / "sub")
        assert _remove_if_unchanged("p.vti", gen, None, at) is False
    finally:
        os.close(at.fd)
    assert sorted(p.name for p in out.iterdir()) == ["p.vti"]


def test_a_claim_name_with_an_impossible_pid_is_left_not_a_crash(tmp_path):
    (tmp_path / "sub").mkdir()
    claim = tmp_path / "sub" / "x.vti.inshimtu-deleting-4294967296"
    claim.write_text("x")
    for restore in (False, True):
        deletion.recover_claims(str(tmp_path), restore=restore)
    assert claim.exists()


def test_a_path_through_a_linked_directory_and_dotdot_is_not_deleted(tmp_path):
    """A.pvti names sub/../p.vti with sub -> a/b: it reads a/p.vti, and must
    not delete p.vti (B's piece), even if the two are hard links."""
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "p.vti").write_text("<VTKFile></VTKFile>")
    os.link(tmp_path / "a" / "p.vti", tmp_path / "p.vti")
    os.symlink("a/b", tmp_path / "sub")
    _hdr(tmp_path / "A.pvti", ["sub/../p.vti"])
    _hdr(tmp_path / "B.pvti", ["p.vti"])
    w, it = _handed(tmp_path, r"A\.pvti")
    deletion.delete(it, str(tmp_path), deletion.Keep(owners=w.piece_owners, header=it.path))
    assert (tmp_path / "p.vti").exists()


def test_recovery_never_restores_a_reserved_name(tmp_path, monkeypatch):
    """--pattern '.*' takes 'h.pvti.inshimtu-unread-77': still never put back
    (a real run, with a real watcher)."""
    claim = tmp_path / "h.pvti.inshimtu-unread-77.inshimtu-deleting-999999"
    claim.write_text("x")

    class Driver:
        implementation_path = None

        def __init__(self, *a, **kw):
            pass

        def finalize(self):
            pass
    monkeypatch.setattr(cli, "_comm", lambda mode: None)
    monkeypatch.setattr(cli, "Driver", Driver)
    monkeypatch.setattr(deletion, "_maybe_inshimtu", lambda pid: False)
    cli.main(["--watch", str(tmp_path), "--pattern", ".*", "--script", __file__, "--replay",
              "--delete", "--quiet", "--poll", "0.01"])
    assert claim.exists() and not (tmp_path / "h.pvti.inshimtu-unread-77").exists()


def test_a_piece_that_is_a_waiting_input_is_kept(tmp_path):
    """a.pvti names s_2.vti, which is itself an input not processed yet."""
    (tmp_path / "s_2.vti").write_text("<VTKFile></VTKFile>")   # an input still waiting
    _hdr(tmp_path / "a.pvti", ["s_2.vti"])
    w, it = _handed(tmp_path, r"a\.pvti")
    keep = deletion.Keep(owners=w.piece_owners, header=it.path, waiting=[str(tmp_path / "s_2.vti")])
    deletion.delete(it, str(tmp_path), keep)
    assert (tmp_path / "s_2.vti").exists()


def test_the_owner_inventory_forgets_headers_that_went(tmp_path):
    from inshimtu2.watch import Watcher
    _hdr(tmp_path / "a.pvti", ["p.vti"])
    w = Watcher(str(tmp_path), r"x", existing=True)
    assert w.piece_owners()
    os.remove(tmp_path / "a.pvti")
    assert w.piece_owners() == {} and w._pieces_named == {}


def test_replay_counts_a_held_step_whose_replacement_vanished_once(tmp_path, monkeypatch):
    """Step 2 is held for step 1; an incomplete replacement of its file
    appears, then disappears: one failure, not a second one when the held
    hand-off is released."""
    rc, executed = _scripted_run(
        tmp_path, monkeypatch, [([2], [1]), ([], [1, 2]), ([], [1], [2]), ([1], [])],
        "--replay", "--perf-dir", str(tmp_path / "perf"))
    assert executed == [1] and rc == 1 and _summary(tmp_path)["failed"] == 1


def test_a_claim_that_cannot_be_removed_stops_deleting(tmp_path, monkeypatch):
    """Claimed and unchanged, but the unlink fails: the claim stays under its
    name, so deleting stops."""
    from inshimtu2.watch import file_generation
    f = tmp_path / "s_1.vti"
    f.write_text("x")
    gen = file_generation(str(f))
    real = os.remove

    def no_claim_removal(path, *a, **kw):
        if ".inshimtu-deleting-" in str(path):
            raise PermissionError(1, "not permitted")
        return real(path, *a, **kw)
    monkeypatch.setattr(os, "remove", no_claim_removal)
    assert _remove_if_unchanged(str(f), gen) is False
    assert deletion.stopped and "cannot remove" in deletion.stopped


def test_an_unresolved_claim_the_pattern_does_not_take_stops_deleting(tmp_path):
    claim = tmp_path / f"p.vti.inshimtu-deleting-{_dead_pid()}"
    claim.write_text("old")
    deletion.recover_claims(str(tmp_path), takes=lambda d, name: name.endswith(".pvti"))
    assert claim.exists() and not (tmp_path / "p.vti").exists()
    assert deletion.stopped


def test_a_piece_claim_is_named_so_and_never_put_back(tmp_path, capsys):
    """Even by a run whose --pattern takes the piece's name."""
    from inshimtu2.watch import RESERVED, file_generation
    p = tmp_path / "p.vti"
    p.write_text("x")
    names = []
    real = deletion._take

    def note(f, claim, at=deletion.HERE):
        names.append(claim)
        return real(f, claim, at)
    deletion._take, saved = note, deletion._take
    try:
        assert _remove_if_unchanged(str(p), file_generation(str(p)), piece=True)
    finally:
        deletion._take = saved
    assert ".inshimtu-deleting-piece-" in names[0] and RESERVED.search(names[0])
    claim = tmp_path / f"q.vti.inshimtu-deleting-piece-{_dead_pid()}"
    claim.write_text("old")
    deletion.recover_claims(str(tmp_path), takes=lambda d, name: True)
    assert claim.exists() and not (tmp_path / "q.vti").exists()
    assert "is a piece" in capsys.readouterr().err and not deletion.stopped


def test_a_restore_by_link_checks_the_directory_again_before_the_unlink(tmp_path):
    """The directory moves after the claim is linked back: the claim is not
    removed there, and deleting stops."""
    watched, sub = tmp_path / "w", tmp_path / "w" / "sub"
    sub.mkdir(parents=True)
    (sub / "c.claim").write_text("x")
    at = deletion.At(deletion.open_dir_in(str(watched), str(sub)), str(sub), str(watched))
    calls = []
    real = at.check

    def check():
        calls.append(1)
        if len(calls) == 2:
            os.rename(sub, tmp_path / "moved")
        return real()
    at.check = check
    try:
        assert deletion._restore("c.claim", "c.vti", at) == "restored"
    finally:
        os.close(at.fd)
    assert sorted(p.name for p in (tmp_path / "moved").iterdir()) == ["c.claim", "c.vti"]
    assert deletion.stopped


def test_a_piece_directory_made_again_is_not_removed(tmp_path, monkeypatch):
    """The directory the pieces left is replaced by a new, empty one (the
    simulation's next step): it stays."""
    _tree(tmp_path, ["s.pvti", "d/p_0.vti"])
    it = _handed_item(path=str(tmp_path / "s.pvti"), step=1, pieces=[str(tmp_path / "d" / "p_0.vti")])
    real = deletion.delete_file

    def then_remake(item, f, *a, **kw):
        out = real(item, f, *a, **kw)
        if f.endswith("p_0.vti"):
            os.rmdir(tmp_path / "d")
            os.mkdir(tmp_path / "d")
        return out
    monkeypatch.setattr(deletion, "delete_file", then_remake)
    deletion.delete(it, str(tmp_path))
    assert (tmp_path / "d").is_dir() and not (tmp_path / "s.pvti").exists()


def test_a_piece_directory_stays_open_until_it_is_removed(tmp_path, monkeypatch):
    """Open, its inode cannot go to a directory made anew at that path (ext4
    reuses inodes): the identity check then tells the two apart."""
    _tree(tmp_path, ["s.pvti", "d/p_0.vti"])
    it = _handed_item(path=str(tmp_path / "s.pvti"), step=1, pieces=[str(tmp_path / "d" / "p_0.vti")])
    real, open_then = deletion._remove_dir, []

    def remove_dir(d, recorded, root):
        held = set()
        for fd in os.listdir("/proc/self/fd"):
            try:
                st = os.fstat(int(fd))
                held.add((st.st_dev, st.st_ino))
            except OSError:
                pass
        open_then.append(recorded in held)
        return real(d, recorded, root)
    monkeypatch.setattr(deletion, "_remove_dir", remove_dir)
    deletion.delete(it, str(tmp_path))
    assert open_then == [True] and not (tmp_path / "d").exists()


def test_a_link_outside_the_tree_repointed_since_the_last_inventory_protects(tmp_path):
    """b.pvti names out/link/a.pvti, outside the watched tree (a collection
    may name another step's header). The link is pointed at the watched
    directory after the last inventory, with nothing in the tree changed:
    a's cleanup must look again, and keep a.pvti (and so its pieces)."""
    w, out = tmp_path / "w", tmp_path / "out"
    w.mkdir()
    out.mkdir()
    (out / "elsewhere").mkdir()
    os.symlink(out / "elsewhere", out / "link")
    (w / "a0.vti").write_text("<VTKFile></VTKFile>")
    _hdr(w / "a.pvti", ["a0.vti"])
    _hdr(w / "b.pvti", ["../out/link/a.pvti"])
    old = time.time() - 60
    os.utime(w, (old, old))                  # (not "changed in the last seconds")
    watcher, it = _handed(w, r"a\.pvti")
    assert str(w / "a.pvti") not in watcher.piece_owners()    # the inventory, then
    os.remove(out / "link")
    os.symlink(w, out / "link")
    deletion.delete(it, str(w), deletion.Keep(owners=watcher.piece_owners, header=it.path))
    assert (w / "a.pvti").exists() and (w / "a0.vti").exists()


def _linked_out(tmp_path):
    """w/ with b.pvti naming ../out/link/x.vti, link -> w (x.vti is b's)."""
    w, out = tmp_path / "w", tmp_path / "out"
    w.mkdir()
    out.mkdir()
    (out / "elsewhere").mkdir()
    os.symlink(w, out / "link")
    (w / "x.vti").write_text("<VTKFile></VTKFile>")
    _hdr(w / "b.pvti", ["../out/link/x.vti"])
    old = time.time() - 60
    os.utime(w, (old, old))
    return w, out


def test_a_target_a_link_no_longer_leads_to_is_not_protected(tmp_path):
    from inshimtu2.watch import Watcher
    w, out = _linked_out(tmp_path)
    watcher = Watcher(str(w), r"x", existing=True)
    assert str(w / "x.vti") in watcher.piece_owners()
    os.remove(out / "link")
    os.symlink(out / "elsewhere", out / "link")
    assert str(w / "x.vti") not in watcher.piece_owners(fresh=True)


def test_names_through_links_are_looked_up_once_per_cleanup(tmp_path, monkeypatch):
    """Not at every file: that would be every name for every piece."""
    from inshimtu2.watch import Watcher
    w, _out = _linked_out(tmp_path)
    watcher = Watcher(str(w), r"x", existing=True)
    first = watcher.piece_owners(fresh=True)
    calls = []
    real = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p, *a, **kw: calls.append(p) or real(p, *a, **kw))
    assert watcher.piece_owners() is first and calls == []
    watcher.piece_owners(fresh=True)
    assert calls


def test_a_piece_claim_is_not_promised_back_without_delete(tmp_path, capsys):
    claim = tmp_path / f"q.vti.inshimtu-deleting-piece-{_dead_pid()}"
    claim.write_text("old")
    deletion.recover_claims(str(tmp_path), restore=False)
    err = capsys.readouterr().err
    assert "is a piece" in err and "put back" not in err


def test_a_header_put_back_while_a_piece_is_claimed_keeps_it(tmp_path, monkeypatch):
    """Found by the property test: the header is deleted, and a new one under
    its name (still being written) names the piece just as it is claimed."""
    from test_watch import XML

    from inshimtu2.watch import Watcher, piece_files, stats
    a = _pvti(tmp_path, "a-1.pvti", "p1.vti")
    w = Watcher(str(tmp_path), r"a-(\d+)\.pvti", existing=True)
    it = Item(path=a, step=1, pieces=piece_files(a), stats=stats([a] + piece_files(a)))
    header = open(a).read()
    real = deletion._take

    def write_header_then(f, claim, at=deletion.HERE):
        if f == "p1.vti":
            with open(a, "w") as h:
                h.write(header[:header.index("</")])     # not complete yet
        return real(f, claim, at)
    monkeypatch.setattr(deletion, "_take", write_header_then)
    deletion.delete(it, str(tmp_path), deletion.Keep(owners=w.piece_owners, header=a))
    assert (tmp_path / "p1.vti").read_text() == XML
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a-1.pvti", "p1.vti"]


def test_latest_deletes_a_skipped_file_only_once_the_picked_step_ran(tmp_path, monkeypatch):
    """Step 2 is picked over step 1 and cannot be read: step 1 stays, the
    newest data that is still there."""
    for st in (1, 2):
        (tmp_path / f"s_{st}.vti").write_text("x")
    _with_stats(monkeypatch)

    def read(path, rank=0, size=1):
        if path.endswith("s_2.vti"):
            raise OSError("cannot read it")
        return _FakeData()
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])],
                                 "--replay", "--policy", "latest", "--delete", read=read)
    assert executed == [] and rc == 1
    assert (tmp_path / "s_1.vti").exists()


class SignalOnRankOne(RankZeroOfTwo):
    """Rank 1 gets a SIGTERM once the files are found; rank 0 does not."""

    def __init__(self):
        super().__init__((True, None))
        self.asked = 0

    def allgather(self, obj):
        if obj is not None:
            return [obj, obj]
        self.asked += 1                      # the pass start, then before each step
        return [None, "SIGTERM" if self.asked > 1 else None]


def test_a_signal_on_any_rank_stops_every_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_mpi_op", lambda name: name)
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])], "--replay",
                                 comm=SignalOnRankOne())
    assert executed == [] and rc == 1


def test_a_signal_during_finalize_still_gets_its_summary(tmp_path, monkeypatch):
    """Inshimtu's handler stays until the summary is written."""
    import json
    import signal
    got = []
    old = signal.signal(signal.SIGTERM, lambda s, f: got.append(s))
    try:
        rc, _ = _scripted_run(tmp_path, monkeypatch, [([1], []), ([], [])], "--replay",
                              "--perf-dir", str(tmp_path / "perf"),
                              finalize=lambda: os.kill(os.getpid(), signal.SIGTERM))
    finally:
        signal.signal(signal.SIGTERM, old)
    assert got == []
    assert json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())


def test_an_input_rewritten_since_its_hand_off_is_not_deleted_as_a_piece(tmp_path, monkeypatch):
    """Step 1 was rewritten (its new generation is still to be read); step 2
    names its file as a piece: step 2's cleanup must keep it."""
    from inshimtu2 import watch
    for s in (1, 2):
        (tmp_path / f"s_{s}.vti").write_text("x")
    real_item = watch.Item

    def item(**kw):
        if kw["step"] == 2:
            kw["pieces"] = [str(tmp_path / "s_1.vti")]
        it = real_item(**kw)
        it.stats = watch.stats([it.path] + it.pieces)
        return it
    monkeypatch.setattr(watch, "Item", item)
    monkeypatch.setattr(cli, "_generation", lambda it: "changed" if it.step == 1 else "same")
    rc, executed = _scripted_run(tmp_path, monkeypatch, [([1, 2], []), ([], [])],
                                 "--idle", "0.2", "--drain-timeout", "0.1", "--delete")
    assert executed == [2]
    assert (tmp_path / "s_1.vti").exists()


def test_a_step_deletes_the_pieces_of_a_header_among_its_pieces(tmp_path):
    """step-1.vtm names block.pvti, which names p.vti: --delete removes all
    three (the .pvti, the step's own, does not protect p.vti)."""
    from inshimtu2.watch import Watcher, all_pieces, stats
    vtm = tmp_path / "step-1.vtm"
    vtm.write_text('<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet">'
                   '<vtkMultiBlockDataSet><DataSet index="0" file="block.pvti"/>'
                   '</vtkMultiBlockDataSet></VTKFile>\n')
    _pvti(tmp_path, "block.pvti", "p.vti")
    a = str(vtm)
    w = Watcher(str(tmp_path), r"step-(\d+)\.vtm", existing=True)
    pieces = all_pieces(a)
    it = Item(path=a, step=1, pieces=pieces, stats=stats([a] + pieces))
    assert deletion.delete(it, str(tmp_path), deletion.Keep(owners=w.piece_owners, header=a,
                                                            own=pieces))
    assert list(tmp_path.iterdir()) == []


def test_only_pieces_are_asked_whether_no_scan_found_them(tmp_path):
    """The step's header is handed out (and one put in its place is told by
    its generation): never kept as an input not found yet. Found by the
    property test: it was, and the replaced header was counted twice."""
    h, p = str(tmp_path / "h_1.pvti"), str(tmp_path / "p_1.vti")
    keep = deletion.Keep(header=h, unseen=lambda path: True)
    assert keep.facts(os.path.realpath(h), h)[1] is False
    assert keep.facts(os.path.realpath(p), p)[1] is True
