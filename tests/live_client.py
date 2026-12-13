"""A Catalyst Live client without the GUI, steered by files in OUTDIR.

    pvpython live_client.py PORT OUTDIR

Listens on PORT as the ParaView GUI would, then: writes client_ready; on
"extract", pulls the channel "grid" and keeps writing its point count to
extract.json; on "pause" / "resume", pauses or resumes the simulation and
writes "paused" / "resumed"; stops on "client_stop" or after 120 s.
"""
import json
import os
import sys
import time

from paraview import live

port, outdir = int(sys.argv[1]), sys.argv[2]


def f(n):
    return os.path.join(outdir, n)


link = live.ConnectToCatalyst('localhost', port)
open(f("client_ready"), "w").close()
extract = None
t0 = time.time()
while time.time() - t0 < 120 and not os.path.exists(f("client_stop")):
    live.ProcessServerNotifications()
    if os.path.exists(f("pause")) and not os.path.exists(f("paused")):
        live.PauseCatalyst(link, True)
        open(f("paused"), "w").close()
    if os.path.exists(f("resume")) and not os.path.exists(f("resumed")):
        live.PauseCatalyst(link, False)
        open(f("resumed"), "w").close()
    if os.path.exists(f("extract")) and extract is None:
        try:
            extract = live.ExtractCatalystData(link, "grid")
        except Exception as e:
            print("extract failed", e, flush=True)
    if extract is not None:
        try:
            extract.UpdatePipeline()
            di = extract.GetDataInformation()
            with open(f("extract.json"), "w") as fh:
                json.dump({"points": di.GetNumberOfPoints(), "t": time.time()}, fh)
        except Exception as e:
            print("update failed", e, flush=True)
    time.sleep(0.2)
print("client done", flush=True)
