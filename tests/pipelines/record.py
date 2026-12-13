"""Test Catalyst script: append one JSON line per step describing what arrived.

Written to $INSHIMTU_TEST_RECORD (default record.jsonl) by rank 0, and to
<that>.rankN by rank N > 0: what each rank holds. Arguments: channel=<name>
(default grid); sleep=<s> makes each step take that long; live=<host:port>
connects to a Catalyst Live client there; fail=<rank> (or fail=all) makes the
step raise on that rank.
"""
import json
import os

from paraview import catalyst
from paraview.catalyst import get_args
from paraview.simple import TrivialProducer

channel = "grid"
pause = 0.0
live_url = None
fail = None
for a in get_args():
    if a.startswith("channel="):
        channel = a.split("=", 1)[1]
    elif a.startswith("sleep="):
        pause = float(a.split("=", 1)[1])
    elif a.startswith("fail="):
        fail = a.split("=", 1)[1]
    elif a.startswith("live="):
        live_url = a.split("=", 1)[1]

if live_url:
    options = catalyst.Options()
    options.EnableCatalystLive = 1
    options.CatalystLiveURL = live_url
    options.CatalystLiveTrigger = "TimeStep"

producer = TrivialProducer(registrationName=channel)


def catalyst_execute(info):
    import time
    from vtkmodules.vtkParallelCore import vtkMultiProcessController
    time.sleep(pause)
    producer.UpdatePipeline(info.time)
    di = producer.GetDataInformation()
    pdi = di.GetPointDataInformation()
    arrays = sorted(pdi.GetArrayInformation(i).GetName() for i in range(pdi.GetNumberOfArrays()))
    cdi = di.GetCellDataInformation()
    cell_arrays = sorted(cdi.GetArrayInformation(i).GetName() for i in range(cdi.GetNumberOfArrays()))
    c = vtkMultiProcessController.GetGlobalController()
    rank = c.GetLocalProcessId() if c is not None else 0
    if fail is not None and fail in ("all", str(rank)):
        raise RuntimeError(f"test script fails on rank {rank}")
    rec = {"step": info.timestep, "time": info.time, "class": di.GetDataClassName(),
           "bounds": list(di.GetBounds()), "points": di.GetNumberOfPoints(),
           "partitions": di.GetNumberOfDataSets(), "arrays": arrays, "cell_arrays": cell_arrays,
           "ranks": c.GetNumberOfProcesses() if c is not None else 1,
           "blocks": _blocks(producer.GetClientSideObject().GetOutputDataObject(0))}
    path = os.environ.get("INSHIMTU_TEST_RECORD", "record.jsonl")
    if rank:
        path += f".rank{rank}"
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _blocks(data):
    """This rank's blocks, for multimesh input: [name, points] per block, in order."""
    if data is None or not data.IsA("vtkPartitionedDataSetCollection"):
        return None
    from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet
    out = []
    for i in range(data.GetNumberOfPartitionedDataSets()):
        md = data.GetMetaData(i) if data.HasMetaData(i) else None
        name = md.Get(vtkCompositeDataSet.NAME()) if md and md.Has(vtkCompositeDataSet.NAME()) else None
        pds = data.GetPartitionedDataSet(i)
        out.append([name, int(pds.GetNumberOfPoints()) if pds is not None else 0])
    return out
