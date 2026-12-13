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
            f"on PYTHONPATH: {e}") from e
    return catalyst, conduit


class ExecuteError(Exception):
    """A step could not be handed to Catalyst; the run can go on."""


class Driver:
    def __init__(self, scripts, *, channel="grid", implementation="paraview",
                 search_path=None, script_args=(), comm=None):
        self.catalyst, self.conduit = _import_catalyst()
        self.channel = channel
        node = self.conduit.Node()
        for i, s in enumerate(scripts):
            name = f"catalyst/scripts/script{i}"
            node[f"{name}/filename"] = os.path.abspath(s)
            for a in script_args:
                node[f"{name}/args"].append().set(str(a))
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

    def execute(self, step, sim_time, data, *, composite=False, agree=None):
        """Run the Catalyst scripts on this rank's ``data`` (None: no data here).

        ``composite`` must be the same on every rank: it selects the
        ``multimesh`` channel type, one mesh per block. ``agree(ok)`` returns
        True only if every rank could describe its data (an MPI allreduce), so
        that no rank enters ``catalyst_execute`` alone.

        Returns the seconds spent describing the data and in ``catalyst_execute``.
        Raises ExecuteError if this step could not be run.
        """
        t0 = time.time()
        ex = self.conduit.Node()
        ex["catalyst/state/timestep"] = int(step)
        ex["catalyst/state/time"] = float(sim_time)
        ch = ex[f"catalyst/channels/{self.channel}"]
        ch["type"] = "multimesh" if composite else "mesh"
        keep, problem = [], None
        try:
            if composite:
                if data is None:
                    ch["data"].set(self.conduit.Node())   # no meshes on this rank
                else:
                    keep = blueprint.describe_meshes(data, ch["data"])
            elif data is None:
                keep = blueprint.describe_empty(ch["data"])
            else:
                keep = blueprint.describe(data, ch["data"])
        except blueprint.UnsupportedData as e:
            problem = str(e)
        ok = problem is None
        if agree is not None:
            ok = agree(ok)
        if not ok:
            raise ExecuteError(problem or "another rank could not describe its data")
        t1 = time.time()
        try:
            self.catalyst.execute(ex)
        except Exception as e:  # the bindings raise ValueError for a failed status
            raise ExecuteError(f"catalyst_execute failed: {e}") from e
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
