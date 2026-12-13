"""Hand data to ParaView Catalyst 2 through its Python bindings."""
import os
import time

from . import blueprint


def _import_catalyst():
    try:
        import catalyst
        import catalyst_conduit as conduit
    except ImportError as e:
        raise SystemExit(
            "inshimtu2 needs Catalyst 2 built with Python bindings (CATALYST_WRAP_PYTHON=ON) "
            f"on PYTHONPATH: {e}")
    return catalyst, conduit


class Driver:
    def __init__(self, scripts, *, channel="grid", implementation="paraview",
                 search_path=None, script_args=(), comm=None):
        self.catalyst, self.conduit = _import_catalyst()
        self.channel = channel
        node = self.conduit.Node()
        for i, s in enumerate(scripts):
            name = f"catalyst/scripts/script{i}"
            node[f"{name}/filename"] = os.path.abspath(s)
            for j, a in enumerate(script_args):
                node[f"{name}/args/{j:03d}"] = a
        node["catalyst_load/implementation"] = implementation
        if search_path:
            node[f"catalyst_load/search_paths/{implementation}"] = search_path
        if comm is not None:
            node["catalyst/mpi_comm"] = comm.py2f()
        self.catalyst.initialize(node)
        self.implementation_path = self._about()

    def _about(self):
        about = self.conduit.Node()
        try:
            self.catalyst.about(about)
        except Exception:  # about() is optional for an implementation
            return None
        if about.has_path("catalyst/implementation"):
            return str(about["catalyst/implementation"])
        return None

    def execute(self, step, sim_time, data, *, composite=False):
        """Run the Catalyst scripts on this rank's ``data`` (None: no data here).

        ``composite`` must be the same on every rank: it selects the
        ``multimesh`` channel type, one mesh per block.
        Returns the seconds spent describing the data and in ``catalyst_execute``.
        """
        t0 = time.time()
        ex = self.conduit.Node()
        ex["catalyst/state/timestep"] = int(step)
        ex["catalyst/state/time"] = float(sim_time)
        ch = ex[f"catalyst/channels/{self.channel}"]
        ch["type"] = "multimesh" if composite else "mesh"
        if composite:
            keep = blueprint.describe_meshes(data, ch["data"]) if data is not None else []
            if data is None:
                ch["data"].set(self.conduit.Node())   # no meshes on this rank
        elif data is None:
            keep = blueprint.describe_empty(ch["data"])
        else:
            keep = blueprint.describe(data, ch["data"])
        t1 = time.time()
        self.catalyst.execute(ex)
        t2 = time.time()
        del keep
        return t1 - t0, t2 - t1

    def finalize(self):
        self.catalyst.finalize(self.conduit.Node())


def data_time(data):
    """A time value stored in the data's field data, if any."""
    fd = data.GetFieldData() if data is not None else None
    if fd is None:
        return None
    for name in ("TimeValue", "TIME", "time"):
        arr = fd.GetArray(name)
        if arr is not None and arr.GetNumberOfTuples() > 0:
            return float(arr.GetTuple1(0))
    return None
