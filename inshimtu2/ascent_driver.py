"""Run Ascent actions on each step, through Ascent's Python module.

The data is described as Conduit Mesh Blueprint exactly as for Catalyst, then
published to Ascent as a multi-domain mesh: one domain per rank (or one per
block of a composite data set). A rank with no data publishes no domain, which
Ascent allows. The actions come from a YAML or JSON file, as Ascent's own
``ascent_actions.yaml``.
"""
import os
import time

from . import blueprint
from .catalyst_driver import ExecuteError


def _import_ascent(mpi):
    try:
        import conduit
        if mpi:
            import ascent.mpi as ascent_module
        else:
            import ascent as ascent_module
    except ImportError as e:
        raise SystemExit(
            "inshimtu2 --backend ascent needs Ascent's and Conduit's Python modules "
            f"(built with ENABLE_PYTHON=ON) on PYTHONPATH: {e}") from e
    return ascent_module, conduit


def load_actions(conduit, path):
    """An actions file as a Conduit node; YAML unless it ends in .json."""
    with open(path) as f:
        text = f.read()
    node = conduit.Node()
    node.parse(text, "json" if path.endswith(".json") else "yaml")
    return node


class AscentDriver:
    def __init__(self, actions, *, comm=None, options=None, modules=None):
        self.ascent_module, self.conduit = modules or _import_ascent(comm is not None)
        self.comm = comm
        self.rank = comm.Get_rank() if comm is not None else 0
        self.size = comm.Get_size() if comm is not None else 1
        self.actions = load_actions(self.conduit, actions)
        opts = self.conduit.Node()
        opts["exceptions"] = "forward"       # errors as Python exceptions, not aborts
        # Ascent otherwise replaces the actions given to execute() with an
        # ascent_actions.json/.yaml it finds in the working directory
        opts["actions_file"] = ""
        for key, value in (options or {}).items():
            opts[key] = value
        if comm is not None:
            opts["mpi_comm"] = comm.py2f()
        self._opts = opts
        self.ascent = self.ascent_module.Ascent()
        self.ascent.open(opts)
        self._held = None
        self.implementation_path = "ascent " + os.path.dirname(self.ascent_module.__file__)

    def execute(self, step, sim_time, data, *, composite=False, agree=None, layout=None):
        """Publish this rank's data and run the actions. Same contract as the
        Catalyst driver: every rank calls it, ``agree`` votes before Ascent
        runs, and ExecuteError means this step could not be run."""
        t0 = time.time()
        mesh = self.conduit.Node()
        keep, problem = [], None
        try:
            if composite:
                if layout is None:
                    layout = blueprint.layout([[(k, n) for k, n, _ in data or []]])
                mine = {k: ds for k, _n, ds in data or []}
                for index, (key, _name) in enumerate(layout):
                    ds = mine.get(key)
                    if ds is not None:
                        keep += self._domain(mesh, ds, index * self.size + self.rank, step, sim_time)
            elif data is not None:
                keep += self._domain(mesh, data, self.rank, step, sim_time)
        except Exception as e:  # must still reach the vote below
            problem = f"{type(e).__name__}: {e}"
        ok = problem is None
        if agree is not None:
            ok = agree(ok)
        if not ok:
            raise ExecuteError(problem or "another rank could not describe its data")
        t1 = time.time()
        # Ascent may point into this memory from publish on, failure or not
        self._held = (mesh, keep, data)
        try:
            self.ascent.publish(mesh)
            self.ascent.execute(self.actions)
        except Exception as e:
            if self.size > 1:
                # past the vote: other ranks may be waiting in Ascent's
                # compositing for this one. Not a step error: the run ends
                # (main() aborts every rank).
                raise RuntimeError(f"Ascent failed on rank {self.rank}: {e}") from e
            # Ascent 0.9.6 keeps the failed actions as its last ones, and skips
            # rebuilding its pipeline when the same actions come again: later
            # steps would render nothing. A fresh Ascent starts clean.
            self._reopen()
            raise ExecuteError(f"Ascent failed: {e}") from e
        t2 = time.time()
        return t1 - t0, t2 - t1

    def _domain(self, mesh, ds, domain_id, step, sim_time):
        dom = mesh[f"domain_{domain_id:06d}"]
        keep = blueprint.describe(ds, dom)
        for name in ("vtkGhostType", "vtkGhostType_cell"):   # _cell: a point array has the name
            f = f"fields/{name}"
            if dom.has_path(f) and dom[f + "/association"] == "element":
                # VTK marks ghost and hidden cells with a bit mask; Ascent strips
                # the cells where its own ghost field is not 0
                import numpy as np
                ghosts = (np.asarray(dom[f + "/values"]) != 0).astype(np.int32)
                dom["fields/ascent_ghosts/association"] = "element"
                dom["fields/ascent_ghosts/topology"] = dom[f + "/topology"]
                dom["fields/ascent_ghosts/values"] = ghosts
                keep.append(ghosts)
                break
        dom["state/domain_id"] = int(domain_id)
        dom["state/cycle"] = int(step)
        dom["state/time"] = float(sim_time)
        return keep

    def _reopen(self):
        try:
            self.ascent.close()
        except Exception:  # it failed already; a new one is what matters
            pass
        self.ascent = self.ascent_module.Ascent()
        self.ascent.open(self._opts)

    def release(self):
        self._held = None

    def finalize(self):
        self.ascent.close()
        self._held = None
