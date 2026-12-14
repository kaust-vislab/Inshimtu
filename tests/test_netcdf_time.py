"""NetCDF with variables on two sets of dimensions keeps the file's time.

README (Options): the time given to Catalyst is "the time ParaView's reader
gives the data (other formats), or the step". With two sets of dimensions the
reader builds a multiblock (a block per set): it must carry the reader's time
(42.0), not leave Catalyst the step (7).
"""
import json
import os
import struct
import subprocess

import numpy as np
import pytest

from conftest import ROOT, PIPELINES, needs_catalyst, needs_vtk, pvpython_or_skip
from test_formats import _atts, _name  # noqa: E402


def write(path, t, two_sets):
    nz, nlat, nlon = 2, 4, 5
    dims = [("time", 1), ("z", nz), ("lat", nlat), ("lon", nlon)]
    variables = [
        ("time", [0], 6, {"units": "hours since 2000-01-01 00:00:00", "standard_name": "time",
                          "axis": "T"}, np.array([t], ">f8")),
        ("z", [1], 6, {"units": "m", "axis": "Z", "positive": "up"}, np.arange(nz, dtype=">f8")),
        ("lat", [2], 6, {"units": "degrees_north", "standard_name": "latitude"},
         np.arange(nlat, dtype=">f8")),
        ("lon", [3], 6, {"units": "degrees_east", "standard_name": "longitude"},
         np.arange(nlon, dtype=">f8")),
        ("T", [0, 1, 2, 3], 6, {"units": "K"}, np.arange(nz * nlat * nlon, dtype=">f8")),
    ]
    if two_sets:   # a surface field beside the 3-D one (T2 beside T)
        variables.append(("T2", [0, 2, 3], 6, {"units": "K"}, np.arange(nlat * nlon, dtype=">f8")))

    def header(begins):
        h = b"CDF\x01" + struct.pack(">i", 0)
        h += struct.pack(">ii", 0x0A, len(dims)) + b"".join(_name(n) + struct.pack(">i", k)
                                                             for n, k in dims)
        h += _atts({}) + struct.pack(">ii", 0x0B, len(variables))
        for (n, dimids, typ, atts, data), begin in zip(variables, begins):
            h += _name(n) + struct.pack(">i", len(dimids)) + b"".join(struct.pack(">i", d)
                                                                     for d in dimids)
            h += _atts(atts) + struct.pack(">iii", typ, data.nbytes, begin)
        return h
    begins, pos = [], len(header([0] * len(variables)))
    for v in variables:
        begins.append(pos)
        pos += v[4].nbytes
    with open(path, "wb") as f:
        f.write(header(begins) + b"".join(v[4].tobytes() for v in variables))


@needs_vtk
@pytest.mark.parametrize("two_sets", [False, True])
def test_netcdf_time_is_found(tmp_path, two_sets):
    from inshimtu2.catalyst_driver import data_time
    from inshimtu2.reader import read
    f = tmp_path / "s_7.nc"
    write(str(f), 42.0, two_sets)
    assert data_time(read(str(f))) == 42.0        # two sets: None


@needs_catalyst
def test_netcdf_with_two_sets_reaches_catalyst_with_its_time(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    write(str(w / "s_7.nc"), 42.0, True)
    rec = tmp_path / "rec.jsonl"
    p = subprocess.run([pvpython_or_skip(), os.path.join(ROOT, "run_inshimtu2.py"), "--watch", str(w),
                        "--pattern", r"s_(\d+)\.nc", "--replay",
                        "--script", os.path.join(PIPELINES, "record.py"),
                        "--catalyst-lib", os.environ["INSHIMTU_CATALYST_LIB"]],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, INSHIMTU_TEST_RECORD=str(rec)))
    assert p.returncode == 0, p.stdout + p.stderr
    got = json.loads(rec.read_text().splitlines()[0])
    assert got["time"] == 42.0, got                  # 7.0: the step
