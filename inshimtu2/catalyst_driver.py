"""Hand data to ParaView Catalyst 2 through its Python bindings."""
import os
import sys
import time

from . import blueprint


class SetupError(RuntimeError):
    """The run cannot start (it writes its summary and ends with this
    message, no traceback)."""


class MissingBindings(SetupError):
    """Catalyst's Python bindings cannot be imported."""


class ScriptNotLoaded(SetupError):
    """A Catalyst script was not registered: ParaView skips a script it cannot
    find with only a warning, and every step would then "succeed" without it."""


def _import_catalyst():
    try:
        import catalyst
        import catalyst_conduit as conduit
    except ImportError as e:
        raise MissingBindings(
            "inshimtu2 needs Catalyst 2 built with Python bindings (CATALYST_WRAP_PYTHON=ON) "
            f"on PYTHONPATH: {e}") from e
    return catalyst, conduit


class ExecuteError(Exception):
    """A step could not be handed to Catalyst; the run can go on."""


TIMESTEP_MIN, TIMESTEP_MAX = -2**31, 2**31 - 1   # what ParaView's timestep (an int) holds


class CatalystFailed(RuntimeError):
    """catalyst_execute failed: the run cannot go on. ParaView disables a
    script that raised, for the rest of the session (later steps fail without
    running it), and with several ranks nothing shows that their pipelines
    still match (the next step's collectives could hang). With several ranks
    every rank raises it together."""
    agreed = True


def _identity(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _paraview_pipelines():
    """ParaView's in-situ helper, if this process's ParaView is the one
    Catalyst initialized (pvpython with ParaView's Catalyst); else None."""
    try:
        from paraview.modules.vtkPVInSitu import vtkInSituInitializationHelper as helper
    except Exception:  # not pvpython, or a ParaView without in-situ support
        return None
    return helper if helper.IsInitialized() else None


# top-level modules ParaView's Catalyst loads in its own Python before it
# imports the scripts (besides the ones loaded here too)
_CATALYST_LOADS = ("catalyst", "catalyst_conduit", "conduit", "paraview", "vtk", "vtkmodules",
                   "numpy")


def _shadowed(script):
    """Why ParaView would not run ``script``, or None. It imports a script
    as a module named after its file (s.py: "s"); a module of that name
    already loaded in its Python (the standard library's signal or json,
    Catalyst's own "catalyst") is what it gets instead, and ParaView reports
    the script registered all the same. Its Python is not this one, so what
    is loaded here, Python's built-ins and Catalyst's packages stand for it."""
    name = os.path.splitext(os.path.basename(script))[0]
    if name in sys.modules or name in sys.builtin_module_names or name in _CATALYST_LOADS:
        return (f"Catalyst would not run the script {script}: ParaView imports it as the "
                f"module {name!r}, which is already a module it has loaded; rename the script")
    return None


def _check_registered(scripts, before):
    """Raise ScriptNotLoaded unless every script was registered. ParaView's
    own list where this process can see it (its scripts are named scriptN);
    else each script must be the same file after initialize as before it:
    one there before and after was there when Catalyst looked."""
    helper = _paraview_pipelines()
    for i, (s, was) in enumerate(zip(scripts, before)):
        # the same file after initialize as before it (one there before and
        # after was there when Catalyst looked); and, where this process can
        # see ParaView's own list, in it
        ok = was is not None and _identity(s) == was
        if helper is not None:
            ok = ok and helper.GetPipeline(f"script{i}") is not None
        if not ok:
            raise ScriptNotLoaded(f"Catalyst did not load the script {s} (it was missing, or "
                                  "replaced, when Catalyst started): no step would run it")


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
        # Catalyst 2.1 can run steps in the background (CATALYST_ASYNC_ENABLED):
        # execute would then return before the scripts ran, and a step would
        # count as processed before a script failed on it. This setting takes
        # precedence over the environment; Catalyst 2.0 ignores it.
        node["catalyst/async/enabled"] = 0
        scripts = [os.path.abspath(s) for s in scripts]
        if implementation == "paraview":
            for s in scripts:
                why = _shadowed(s)
                if why:
                    raise ScriptNotLoaded(why)
        before = [_identity(s) for s in scripts]
        self.catalyst.initialize(node)
        self._held = None
        self.implementation_path = self._about()
        try:
            _check_registered(scripts, before)
            problem = None
        except ScriptNotLoaded as e:
            problem = e
        # every rank decides together: one rank finalizing alone could wait
        # in the scripts' catalyst_finalize for ranks that went on
        if comm is not None and comm.Get_size() > 1:
            bad = [p for p in comm.allgather(str(problem) if problem else None) if p]
            if bad and problem is None:
                problem = ScriptNotLoaded(f"{bad[0]} (on another rank)")
        if problem is not None:
            try:
                self.catalyst.finalize(self.conduit.Node())
            except Exception:  # the run ends with the setup error either way
                pass
            raise problem

    def _about(self):
        about = self.conduit.Node()
        try:
            self.catalyst.about(about)
        except Exception:  # about() is optional for an implementation
            return None
        if about.has_path("catalyst/implementation"):
            return str(about["catalyst/implementation"])
        return None

    def execute(self, step, sim_time, data, *, composite=False, agree=None, layout=None):
        """Run the Catalyst scripts on this rank's ``data`` (None: no data here).

        ``composite`` must be the same on every rank: it selects the
        ``multimesh`` channel type, one mesh per block of ``layout`` (from
        ``blueprint.layout``, the same on every rank); ``data`` is then this
        rank's ``blueprint.blocks``. ``agree(ok)`` returns
        True only if every rank could describe its data (an MPI allreduce), so
        that no rank enters ``catalyst_execute`` alone.

        Returns the seconds spent describing the data and in ``catalyst_execute``.
        Raises ExecuteError if this step could not be described (the run can
        go on), CatalystFailed if catalyst_execute failed (it cannot).
        """
        if not TIMESTEP_MIN <= int(step) <= TIMESTEP_MAX:
            # ParaView reads it as a C int: 2147483648 arrives as -2147483648
            # (probed with ParaView 6.2.1). The same step on every rank, so
            # every rank fails it here, before the vote
            raise ExecuteError(f"step {step} is outside the range Catalyst passes on "
                               f"({TIMESTEP_MIN}..{TIMESTEP_MAX})")
        t0 = time.time()
        ex = self.conduit.Node()
        ex["catalyst/state/timestep"] = int(step)
        ex["catalyst/state/time"] = float(sim_time)
        ch = ex[f"catalyst/channels/{self.channel}"]
        ch["type"] = "multimesh" if composite else "mesh"
        keep, problem = [], None
        try:
            if composite:
                if layout is None:
                    layout = blueprint.layout([[(k, n) for k, n, _ in data or []]])
                keep = blueprint.describe_meshes(data or [], ch["data"], layout)
            elif data is None:
                keep = blueprint.describe_empty(ch["data"])
            else:
                keep = blueprint.describe(data, ch["data"])
        except blueprint.UnsupportedData as e:
            problem = str(e)
        except Exception as e:  # anything else must still reach the vote below
            problem = f"{type(e).__name__}: {e}"
        ok = problem is None
        if agree is not None:
            ok = agree(ok)
        if not ok:
            raise ExecuteError(problem or "another rank could not describe its data")
        t1 = time.time()
        # ParaView's arrays point into this memory without owning it, from the
        # moment execute installs it (even if a script then fails), and a script
        # may use it again (in catalyst_finalize, or from Catalyst Live, which
        # runs inside execute): keep it until the next step is read (``release``)
        self._held = (ex, keep, data)
        error = None
        try:
            self.catalyst.execute(ex)
        except Exception as e:  # the bindings raise ValueError for a failed status
            error = f"catalyst_execute failed: {e}"
        if agree is not None and not agree(error is None):
            # with several ranks, on every rank or some: even when all failed,
            # each may have failed in another script or at another point
            raise CatalystFailed(f"step {step}: "
                                 + (error if error else "catalyst_execute failed on another rank"))
        if error:
            # one rank: ParaView has disabled the script that raised, so later
            # steps would only fail without it running
            raise CatalystFailed(f"step {step}: {error}")
        t2 = time.time()
        return t1 - t0, t2 - t1

    def release(self):
        """Drop the last step's data, before the next step is read, so that two
        steps are never in memory together (Inshimtu shares the node with the
        simulation). No Catalyst code runs until the next ``execute`` replaces
        what ParaView holds, except a script's ``catalyst_finalize`` when the
        last read failed: a script should not use the data there."""
        self._held = None

    def finalize(self):
        """catalyst_finalize. ParaView logs an error raised in a script's own
        ``catalyst_finalize`` and still returns success: this raises only when
        the call itself fails."""
        self.catalyst.finalize(self.conduit.Node())
        self._held = None


def data_time(data):
    """The time stored with the data, if any: in its field data (the first of
    the names below that is a scalar with a value), else in a block's field
    data (VTK's writers put it there in a composite file), else the time a
    reader gave it (``DATA_TIME_STEP``: ParaView's readers of other formats)."""
    if data is None:
        return None
    t = _field_time(data)
    if t is None and data.IsA("vtkCompositeDataSet"):
        it = data.NewIterator()
        it.InitTraversal()
        while t is None and not it.IsDoneWithTraversal():
            t = _field_time(it.GetCurrentDataObject())
            it.GoToNextItem()
    if t is None and hasattr(data, "GetInformation"):
        # (VTK's data only: imported here, so nothing else needs VTK)
        from vtkmodules.vtkCommonDataModel import vtkDataObject
        info = data.GetInformation()
        key = vtkDataObject.DATA_TIME_STEP()
        if info is not None and info.Has(key):
            t = float(info.Get(key))
    return t


def _field_time(data):
    fd = data.GetFieldData() if data is not None else None
    if fd is None:
        return None
    for name in ("TimeValue", "TIME", "time"):
        arr = fd.GetArray(name)
        # one value: GetTuple1 of a 2-tuple warns and returns its first, and
        # of two values which would be the time is not known
        if arr is not None and arr.GetNumberOfComponents() == 1 and arr.GetNumberOfTuples() == 1:
            return float(arr.GetTuple1(0))
    return None
