import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _have(*mods):
    try:
        for m in mods:
            __import__(m)
        return True
    except ImportError:
        return False


HAVE_VTK = _have("vtkmodules.vtkCommonDataModel", "catalyst_conduit")
HAVE_CATALYST = HAVE_VTK and _have("catalyst") and bool(os.environ.get("INSHIMTU_CATALYST_LIB"))
needs_vtk = pytest.mark.skipif(not HAVE_VTK, reason="needs VTK and catalyst_conduit (run under pvpython)")
needs_catalyst = pytest.mark.skipif(
    not HAVE_CATALYST, reason="needs Catalyst Python bindings and INSHIMTU_CATALYST_LIB")


def pvbin(name):
    exe = shutil.which(name)
    if exe is None and os.environ.get("PARAVIEW_INSTALL"):
        exe = os.path.join(os.environ["PARAVIEW_INSTALL"], "bin", name)
    return exe if exe and os.path.exists(exe) else None


def pvpython_or_skip(name="pvpython"):
    """pvpython (or pvbatch) to start, or a skip (bindings importable, but no launcher;
    with INSHIMTU_TESTS_NO_SKIP that skip fails the run)."""
    exe = pvbin(name)
    if exe is None:
        pytest.skip(f"needs {name} on PATH or under PARAVIEW_INSTALL")
    return exe


_SKIPPED = []


def pytest_runtest_logreport(report):
    """Every skip, from the reports themselves (not the terminal reporter,
    which ``-p no:terminal`` turns off)."""
    if report.skipped and not hasattr(report, "wasxfail"):
        _SKIPPED.append(report)


def pytest_collectreport(report):
    """A module skipped as it is collected (pytest.importorskip at its top:
    hypothesis missing, say) is a skip too."""
    if report.skipped:
        _SKIPPED.append(report)


def pytest_sessionfinish(session, exitstatus):
    """With INSHIMTU_TESTS_NO_SKIP set (the ParaView CI job), a skipped test is
    a failure: that job exists to run every test."""
    if not os.environ.get("INSHIMTU_TESTS_NO_SKIP") or not _SKIPPED:
        return
    for r in _SKIPPED:
        why = r.longrepr[-1] if isinstance(r.longrepr, tuple) else r.longrepr
        print(f"SKIPPED (not allowed here): {r.nodeid}: {why}")
    session.exitstatus = 1
