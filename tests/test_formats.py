"""Formats as they come: legacy .vtk files without a final newline or with
64-bit arrays in FIELD blocks, the time a ParaView reader gives, NetCDF."""
import json
import os
import struct
import subprocess

import numpy as np
import pytest

from conftest import ROOT, PIPELINES, needs_catalyst, needs_vtk, pvpython_or_skip


# --- a legacy file VTK reads in full, without a final newline

_LEGACY_LINES = ["# vtk DataFile Version 3.0", "written by a script", "ASCII",
                 "DATASET STRUCTURED_POINTS", "DIMENSIONS 3 2 1", "ORIGIN 0 0 0",
                 "SPACING 1 1 1", "POINT_DATA 6", "SCALARS u float 1", "LOOKUP_TABLE default",
                 "0 1 2 3 4 5"]


def _no_final_newline(tmp_path, binary):
    f = tmp_path / ("s_1_bin.vtk" if binary else "s_1.vtk")
    if binary:
        head = "\n".join(_LEGACY_LINES[:-1]).replace("ASCII", "BINARY") + "\n"
        f.write_bytes(head.encode() + struct.pack(">6f", *range(6)))   # no "\n" after the data
    else:
        f.write_text("\n".join(_LEGACY_LINES))                         # "\n".join: no final "\n"
    return f


@needs_vtk
@pytest.mark.parametrize("binary", [False, True])
def test_legacy_file_without_a_final_newline_is_not_incomplete(tmp_path, binary):
    """VTK reads every value of these files; legacy.complete() says False, so
    the watcher waits for them forever (and --replay holds every later step
    until the drain gives up, then counts the file as failed)."""
    from inshimtu2 import legacy, reader
    from vtkmodules.util.numpy_support import vtk_to_numpy
    f = _no_final_newline(tmp_path, binary)
    data = reader.read(str(f))
    assert list(vtk_to_numpy(data.GetPointData().GetArray("u"))) == [0, 1, 2, 3, 4, 5]
    assert legacy.complete(str(f)) is not False


@needs_vtk
def test_legacy_file_without_a_final_newline_is_handed_out(tmp_path):
    from inshimtu2.watch import Watcher
    _no_final_newline(tmp_path, binary=False)
    wt = Watcher(str(tmp_path), r"s_(\d+)\.vtk", existing=True)
    assert [it.step for it in wt.scan(force=True)] == [1]


# --- a binary legacy FIELD block with a vtkIdType or long array is still checked

def _image_with_field_arrays(first_cls):
    import vtkmodules.vtkCommonCore as core
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    src = vtkRTAnalyticSource()
    src.SetWholeExtent(0, 19, 0, 19, 0, 19)
    src.Update()
    img = src.GetOutput()
    n = img.GetNumberOfPoints()
    ids = getattr(core, first_cls)()        # vtkIdTypeArray, or vtkLongArray (numpy int64)
    ids.SetName("cell_id")
    ids.SetNumberOfTuples(n)
    for i in range(n):
        ids.SetValue(i, i)
    img.GetPointData().AddArray(ids)        # not an attribute: written in a FIELD block
    temp = numpy_to_vtk(np.linspace(0, 1, n), deep=1)
    temp.SetName("temperature")
    img.GetPointData().AddArray(temp)       # the next array of that FIELD block
    return img


@needs_vtk
@pytest.mark.parametrize("version", [42, 51])
@pytest.mark.parametrize("first_cls", ["vtkIdTypeArray", "vtkLongArray"])
def test_binary_field_block_with_an_idtype_or_long_array_is_still_checked(tmp_path, version,
                                                                       first_cls):
    """legacy.complete() answers None ("not followed": read as before) for the
    whole file and for one cut inside the next array; VTK then reads the cut
    file without an error event, 'temperature' full length, its tail garbage."""
    from inshimtu2 import legacy
    from vtkmodules.vtkIOLegacy import vtkDataSetWriter
    whole = tmp_path / "whole.vtk"
    w = vtkDataSetWriter()
    w.SetInputData(_image_with_field_arrays(first_cls))
    w.SetFileName(str(whole))
    w.SetFileTypeToBinary()
    w.SetFileVersion(version)
    w.Write()
    data = whole.read_bytes()
    assert legacy.complete(str(whole)) is True
    cut = tmp_path / "cut.vtk"
    cut.write_bytes(data[:len(data) - 2000])       # inside 'temperature' (8000 doubles)
    assert legacy.complete(str(cut)) is False


# --- the time a ParaView reader gives the data

def _pvd(tmp_path, t):
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOXML import vtkXMLImageDataWriter
    src = vtkRTAnalyticSource()
    src.SetWholeExtent(0, 3, 0, 3, 0, 3)
    src.Update()
    w = vtkXMLImageDataWriter()
    w.SetInputData(src.GetOutput())
    w.SetFileName(str(tmp_path / "piece.vti"))
    w.Write()
    f = tmp_path / "s_7.pvd"
    f.write_text('<VTKFile type="Collection" version="0.1"><Collection>\n'
                 f'<DataSet timestep="{t}" file="piece.vti"/>\n</Collection></VTKFile>\n')
    return f


@needs_catalyst
def test_data_time_uses_the_time_a_paraview_reader_gives(tmp_path):
    """A .pvd (read through ParaView's reader factory) whose one data set is at
    t=0.5: the reader's output carries no DATA_TIME_STEP after a plain
    Update(), so data_time() is None and Catalyst gets the step (7.0)."""
    from inshimtu2 import reader
    from inshimtu2.catalyst_driver import data_time
    assert data_time(reader.read(str(_pvd(tmp_path, 0.5)))) == 0.5


# --- NetCDF (CF conventions)

def _name(s):
    b = s.encode()
    return struct.pack(">i", len(b)) + b + b"\0" * (-len(b) % 4)


def _atts(atts):
    if not atts:
        return struct.pack(">ii", 0, 0)
    out = struct.pack(">ii", 0x0C, len(atts))
    for k, v in atts.items():
        b = v.encode()
        out += _name(k) + struct.pack(">ii", 2, len(b)) + b + b"\0" * (-len(b) % 4)
    return out


def write_cf_netcdf(path, time_value, values):
    """A NetCDF-3 classic CF file (no netCDF4 needed): T2(time=1, lat, lon)."""
    nlat, nlon = values.shape
    dims = [("time", 1), ("lat", nlat), ("lon", nlon)]
    variables = [
        ("time", [0], 6, {"units": "hours since 2000-01-01 00:00:00", "standard_name": "time",
                          "axis": "T"}, np.array([time_value], ">f8")),
        ("lat", [1], 6, {"units": "degrees_north", "standard_name": "latitude"},
         np.arange(nlat, dtype=">f8")),
        ("lon", [2], 6, {"units": "degrees_east", "standard_name": "longitude"},
         np.arange(nlon, dtype=">f8")),
        ("T2", [0, 1, 2], 5, {"units": "K"}, values.astype(">f4").reshape(1, nlat, nlon))]

    def header(begins):
        h = b"CDF\x01" + struct.pack(">i", 0)
        h += struct.pack(">ii", 0x0A, len(dims)) + b"".join(_name(n) + struct.pack(">i", n_)
                                                             for n, n_ in dims)
        h += _atts({}) + struct.pack(">ii", 0x0B, len(variables))
        for (n, dimids, typ, atts, data), begin in zip(variables, begins):
            h += _name(n) + struct.pack(">i", len(dimids)) + b"".join(struct.pack(">i", d)
                                                                     for d in dimids)
            h += _atts(atts) + struct.pack(">iii", typ, data.nbytes + (-data.nbytes % 4), begin)
        return h
    begins, pos = [], len(header([0] * len(variables)))
    for v in variables:
        begins.append(pos)
        pos += v[4].nbytes + (-v[4].nbytes % 4)
    body = b"".join(v[4].tobytes() + b"\0" * (-v[4].nbytes % 4) for v in variables)
    with open(path, "wb") as f:
        f.write(header(begins) + body)


@needs_catalyst
def test_a_cf_netcdf_file_is_read(tmp_path):
    """VTK's CF reader reads this file; ParaView 6.2.1's OpenDataFile picks the
    EAM reader (paraview/algorithms/eam_reader.py) for any .nc and fails with
    AttributeError 'FileName1', so every NetCDF step fails."""
    from vtkmodules.vtkIONetCDF import vtkNetCDFCFReader
    from inshimtu2 import reader
    f = tmp_path / "cf_3.nc"
    write_cf_netcdf(str(f), 42.0, np.arange(20, dtype=float).reshape(4, 5))
    r = vtkNetCDFCFReader()
    r.SetFileName(str(f))
    r.Update()
    assert r.GetOutputDataObject(0).GetNumberOfPoints() == 30      # the file is fine
    data = reader.read(str(f))
    assert data is not None and data.GetNumberOfPoints() == 30


@needs_catalyst
def test_netcdf_end_to_end(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    write_cf_netcdf(str(w / "cf_3.nc"), 42.0, np.arange(20, dtype=float).reshape(4, 5))
    p = subprocess.run([pvpython_or_skip(), os.path.join(ROOT, "run_inshimtu2.py"), "--watch", str(w),
                        "--pattern", r"cf_(\d+)\.nc", "--replay",
                        "--script", os.path.join(PIPELINES, "record.py"),
                        "--catalyst-lib", os.environ["INSHIMTU_CATALYST_LIB"]],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, INSHIMTU_TEST_RECORD=str(tmp_path / "rec.jsonl")))
    assert p.returncode == 0, p.stdout + p.stderr
    # (exit 0 alone would also be a replay that found no file)
    got = [json.loads(line) for line in (tmp_path / "rec.jsonl").read_text().splitlines()]
    assert [r["step"] for r in got] == [3], got
    assert "T2" in got[0]["arrays"] + got[0]["cell_arrays"], got
