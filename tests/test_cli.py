import pytest

from inshimtu2.cli import Policy, parse_args
from inshimtu2.watch import Item

BASE = ["--watch", "w", "--pattern", "x", "--script", __file__]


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


def test_bad_pattern_is_refused_up_front():
    with pytest.raises(SystemExit):
        parse_args(["--watch", "w", "--pattern", "(", "--script", "s.py", "--done", "d"])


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

from inshimtu2 import cli  # noqa: E402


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


@pytest.mark.parametrize("var", ["OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "SLURM_NTASKS"])
def test_launcher_ranks(monkeypatch, var):
    for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS", "SLURM_NTASKS"):
        monkeypatch.delenv(v, raising=False)
    assert cli._launcher_ranks() == 1
    monkeypatch.setenv(var, "4")
    assert cli._launcher_ranks() == 4
    monkeypatch.setenv(var, "junk")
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
    it = Item(path=str(tmp_path / "s.pvti"), step=1,
              pieces=[str(tmp_path / "s" / "p_0.vti"), str(tmp_path / "s" / "p_1.vti")])
    cli._delete(it)
    assert sorted(os.listdir(tmp_path)) == []


def test_delete_keeps_directories_with_other_files_and_the_watch_directory(tmp_path):
    _tree(tmp_path, ["s.pvti", "s/p_0.vti", "s/other.txt", "keep.txt"])
    it = Item(path=str(tmp_path / "s.pvti"), step=1, pieces=[str(tmp_path / "s" / "p_0.vti")])
    cli._delete(it)
    assert sorted(os.listdir(tmp_path)) == ["keep.txt", "s"]
    assert os.listdir(tmp_path / "s") == ["other.txt"]


def test_delete_tolerates_files_already_gone(tmp_path):
    _tree(tmp_path, ["a.raw"])
    it = Item(path=str(tmp_path / "a.raw"), step=1, pieces=[str(tmp_path / "gone.vti")])
    cli._delete(it)
    cli._delete(it)
    assert os.listdir(tmp_path) == []


def test_delete_removes_nested_piece_directories_deepest_first(tmp_path):
    _tree(tmp_path, ["m.vtm", "m/a/b_0.vtu", "m/b_1.vtu"])
    it = Item(path=str(tmp_path / "m.vtm"), step=0,
              pieces=[str(tmp_path / "m" / "a" / "b_0.vtu"), str(tmp_path / "m" / "b_1.vtu")])
    cli._delete(it)
    assert os.listdir(tmp_path) == []


def test_delete_problem_is_reported_not_raised(tmp_path, capsys):
    """Under MPI an exception on rank 0 alone would leave the others waiting."""
    _tree(tmp_path, ["ro/a.raw"])
    (tmp_path / "ro").chmod(0o500)
    try:
        cli._delete(Item(path=str(tmp_path / "ro" / "a.raw"), step=1), root=str(tmp_path))
    finally:
        (tmp_path / "ro").chmod(0o700)
    if os.geteuid() != 0:
        assert (tmp_path / "ro" / "a.raw").exists()
        assert "cannot delete" in capsys.readouterr().err


def test_delete_never_touches_files_outside_the_watched_directory(tmp_path):
    _tree(tmp_path, ["watch/h.pvti", "watch/h/p_0.vti", "elsewhere/p_1.vti"])
    it = Item(path=str(tmp_path / "watch" / "h.pvti"), step=1,
              pieces=[str(tmp_path / "watch" / "h" / "p_0.vti"),
                      str(tmp_path / "watch" / ".." / "elsewhere" / "p_1.vti")])
    cli._delete(it, root=str(tmp_path / "watch"))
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
    cli._delete(it, str(tmp_path))
    assert f.read_text() == "BB"
    it = Item(path=str(f), step=2, stats=stats([str(f)]))
    cli._delete(it, str(tmp_path))
    assert not f.exists()


def test_delete_keeps_pieces_another_header_needs(tmp_path):
    shared, own = tmp_path / "shared.vtu", tmp_path / "own.vtu"
    for p in (shared, own):
        p.write_text("x")
    it = Item(path=str(tmp_path / "a.vtm"), step=1, pieces=[str(shared), str(own)])
    (tmp_path / "a.vtm").write_text("x")
    cli._delete(it, str(tmp_path), keep={os.path.realpath(shared)})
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
