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


def pvbin(name):
    exe = shutil.which(name)
    if exe is None and os.environ.get("PARAVIEW_INSTALL"):
        exe = os.path.join(os.environ["PARAVIEW_INSTALL"], "bin", name)
    return exe if exe and os.path.exists(exe) else None
