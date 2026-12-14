import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "tests", "data")
PIPELINES = os.path.join(ROOT, "tests", "pipelines")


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


HAVE_ASCENT = HAVE_VTK and _have("ascent", "conduit")
# Ascent is an optional backend: CI without it may skip these
needs_ascent = pytest.mark.skipif(not HAVE_ASCENT, reason="optional: needs Ascent's and Conduit's Python modules")


def pvbin(name):
    exe = shutil.which(name)
    if exe is None and os.environ.get("PARAVIEW_INSTALL"):
        exe = os.path.join(os.environ["PARAVIEW_INSTALL"], "bin", name)
    return exe if exe and os.path.exists(exe) else None


def pvpython_or_skip():
    """pvpython to start, or a skip (bindings importable, but no launcher;
    with INSHIMTU_TESTS_NO_SKIP that skip fails the run)."""
    exe = pvbin("pvpython")
    if exe is None:
        pytest.skip("needs pvpython on PATH or under PARAVIEW_INSTALL")
    return exe


def pytest_sessionfinish(session, exitstatus):
    """With INSHIMTU_TESTS_NO_SKIP set (the ParaView CI job), a skipped test is
    a failure: that job exists to run every test."""
    if not os.environ.get("INSHIMTU_TESTS_NO_SKIP"):
        return
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = tr.stats.get("skipped", []) if tr else []
    # tests of optional backends may skip, unless INSHIMTU_TESTS_NO_SKIP=all
    if os.environ["INSHIMTU_TESTS_NO_SKIP"] != "all":
        skipped = [r for r in skipped if "optional:" not in str(r.longrepr)]
    if skipped:
        for r in skipped:
            print(f"SKIPPED (not allowed here): {r.nodeid}: {r.longrepr[-1] if r.longrepr else ''}")
        session.exitstatus = 1
