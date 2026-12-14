"""Values reach Catalyst as the file stores them: 64-bit integer arrays, and
the time a composite file keeps in its blocks."""
import os
import subprocess

import pytest

from conftest import ROOT, PIPELINES, needs_catalyst, needs_vtk, pvpython_or_skip


def _image_with(array):
    from vtkmodules.vtkCommonDataModel import vtkImageData
    im = vtkImageData()
    im.SetExtent(0, 2, 0, 2, 0, 2)
    array.SetName("ids")
    for i in range(im.GetNumberOfPoints()):
        array.InsertNextValue(i)
    im.GetPointData().AddArray(array)
    return im


@needs_vtk
@pytest.mark.parametrize("cls", ["vtkIdTypeArray", "vtkTypeInt64Array", "vtkTypeUInt64Array",
                                 "vtkLongLongArray"])
def test_64_bit_integer_arrays_are_described(cls):
    import catalyst_conduit as conduit
    import vtkmodules.vtkCommonCore as core
    from inshimtu2 import blueprint
    n = conduit.Node()
    keep = blueprint.describe(_image_with(getattr(core, cls)()), n)   # TypeError: Unsupported type
    assert list(n["fields/ids/values"]) == list(range(27))
    assert keep


@needs_catalyst
def test_a_vti_with_an_int64_array_is_processed(tmp_path):
    from vtkmodules.vtkCommonCore import vtkTypeInt64Array
    from vtkmodules.vtkIOXML import vtkXMLImageDataWriter
    w = tmp_path / "in"
    w.mkdir()
    wr = vtkXMLImageDataWriter()
    wr.SetInputData(_image_with(vtkTypeInt64Array()))
    wr.SetFileName(str(w / "s_1.vti"))
    wr.Write()
    p = subprocess.run([pvpython_or_skip(), os.path.join(ROOT, "run_inshimtu2.py"), "--watch", str(w),
                        "--pattern", r"s_(\d+)\.vti", "--replay",
                        "--script", os.path.join(PIPELINES, "record.py"),
                        "--catalyst-lib", os.environ["INSHIMTU_CATALYST_LIB"]],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr


@needs_vtk
def test_time_stored_in_a_vtm_is_used(tmp_path):
    """VTK's writers put TimeValue in each leaf's field data; a .vtm has no
    top-level field data, so data_time finds nothing and the step is sent."""
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    from vtkmodules.vtkCommonDataModel import vtkImageData, vtkMultiBlockDataSet
    from vtkmodules.vtkIOXML import vtkXMLMultiBlockDataWriter
    from inshimtu2.catalyst_driver import data_time
    from inshimtu2.reader import read
    im = vtkImageData()
    im.SetExtent(0, 2, 0, 2, 0, 2)
    t = vtkDoubleArray()
    t.SetName("TimeValue")
    t.InsertNextValue(12.5)
    im.GetFieldData().AddArray(t)
    mb = vtkMultiBlockDataSet()
    mb.SetBlock(0, im)
    w = vtkXMLMultiBlockDataWriter()
    w.SetInputData(mb)
    w.SetFileName(str(tmp_path / "m.vtm"))
    w.Write()
    assert data_time(read(str(tmp_path / "m.vtm"))) == 12.5          # None
