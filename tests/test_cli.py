import pytest

from inshimtu2.cli import Policy, parse_args
from inshimtu2.watch import Item

BASE = ["--watch", "w", "--pattern", "x", "--script", "s.py"]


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
