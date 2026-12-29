"""Hand data to ParaView Catalyst 2 through its Python bindings."""
import contextlib
import json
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


def _utf8(what, text):
    """``text``, or a SetupError: with a plain "C" locale Python cannot read
    an accent on the command line, and Catalyst would get broken text."""
    try:
        str(text).encode()
    except UnicodeEncodeError as e:
        raise SetupError(f"{what} {ascii(str(text))} cannot be read in this locale: "
                         "set LC_ALL=C.UTF-8") from e
    return str(text)


class ExecuteError(Exception):
    """A step could not be handed to Catalyst; the run can go on."""


TIMESTEP_MIN, TIMESTEP_MAX = -2**31, 2**31 - 1   # what ParaView's timestep (an int) holds


class CatalystFailed(RuntimeError):
    """catalyst_execute failed: the run cannot go on. ParaView disables a
    script that raised, for the rest of the session (later steps would fail
    without running it)."""


def _paraview_scripts():
    """ParaView's list of scripts (it runs in this process), or None for
    another Catalyst implementation or a ParaView without such a list."""
    try:
        from paraview.modules.vtkPVInSitu import vtkInSituInitializationHelper as helper
    except ImportError:
        return None
    return helper if helper.IsInitialized() else None


def _forget_user_settings():
    """Started by pvpython or pvbatch, ParaView has read the user's own
    settings, and the pictures would depend on them. Before Catalyst starts:
    it copies some of them (the background, say) as it does."""
    try:
        from paraview.modules.vtkRemotingServerManager import vtkSMSettings
    except ImportError:
        return
    vtkSMSettings.GetInstance().ClearAllSettings()


def _is_from(module, path):
    """Whether a loaded module is the script ``path`` (a file, a package's
    directory or a .zip). One built into Python has no file."""
    f = getattr(module, "__file__", None)
    return bool(f) and (os.path.abspath(f) + os.sep).startswith(path + os.sep)


def _imported():
    """Module name -> file of the scripts ParaView has imported (the files it
    really used: on the other MPI ranks a .zip is a temporary copy)."""
    try:
        from paraview.catalyst.importers import _path_finder_instance as finder
    except ImportError:
        return {}
    return getattr(finder, "_registered_files", {})


class Driver:
    """Catalyst, initialized with ``scripts``. Each script gets the same
    arguments (``paraview.catalyst.get_args()``): the channel's name as
    ``--channel-name=``, each of ``variables`` as ``--variable-0=``,
    ``--variable-1=`` and so on, then ``script_args`` as they are.

    A script is a file, a package's directory or a .zip; one that is not
    there is looked for by its name in PYTHONPATH (ParaView does that)."""

    def __init__(self, scripts, *, channel="mainGrid", variables=(), implementation="paraview",
                 search_path=None, script_args=()):
        self.catalyst, self.conduit = _import_catalyst()
        if not channel or blueprint._path_safe(channel) != channel:
            raise SetupError(f"--channel {ascii(channel)}: a channel's name is ASCII text without \"/\"")
        self.channel = channel
        # by name as in ParaView's messages; a script given twice runs once
        self._scripts = {}
        for s in dict.fromkeys(os.path.abspath(s) for s in scripts):
            name = "script_" + _utf8("--scripts", os.path.basename(s))
            while name in self._scripts:
                name += "_"
            self._scripts[name] = _utf8("--scripts", s)
        args = [f"--channel-name={channel}"]
        args += [_utf8("--variables", f"--variable-{i}={v}") for i, v in enumerate(variables)]
        args += [_utf8("--arg", a) for a in script_args]
        setup = {
            "catalyst": {
                "scripts": {name: {"filename": s, "args": args} for name, s in self._scripts.items()},
                # Catalyst 2.1 can run steps in the background (CATALYST_ASYNC_ENABLED):
                # execute would then return before the scripts ran, and a step would
                # count as processed before a script failed on it. This setting takes
                # precedence over the environment; Catalyst 2.0 ignores it.
                "async": {"enabled": 0}},
            "catalyst_load": {"implementation": _utf8("implementation", implementation)}}
        if search_path:
            setup["catalyst_load"]["search_paths"] = {
                implementation: _utf8("--catalyst_lib", search_path)}
        # from JSON: the Python bindings end the process on text outside ASCII
        node = self.conduit.Node()
        self.conduit.Generator(json.dumps(setup), "json").walk(node)
        if implementation == "paraview":
            _forget_user_settings()
        try:
            self.catalyst.initialize(node)
        except Exception as e:            # the bindings' own (no such library, say)
            raise SetupError(f"Catalyst could not start: {e}") from e
        self._held = []
        self._to_check = False            # until the first step
        try:
            if implementation == "paraview":
                self._check_scripts()
        except ScriptNotLoaded:
            with contextlib.suppress(Exception):       # the run ends with the setup error either way
                self.catalyst.finalize(self.conduit.Node())
            raise

    def _check_scripts(self):
        """Raise ScriptNotLoaded unless ParaView will run every script. It
        skips one it cannot find with only a warning. And it imports a script
        as a module named after its file: a module of that name already loaded
        (json, signal, catalyst itself) would be used in its place."""
        paraview = _paraview_scripts()
        if paraview is None:
            return
        for name, script in self._scripts.items():
            pipeline = paraview.GetPipeline(name)
            if pipeline is None:
                raise ScriptNotLoaded(f"no such script: {script}")
            path = os.path.abspath(pipeline.GetFileName())
            pipeline.SetFileName(path)    # (from a relative PYTHONPATH entry it is relative)
            code = os.path.join(path, "__init__.py") if os.path.isdir(path) else path
            if os.path.exists(code) and not os.path.isfile(code):    # (ParaView would wait for ever on a pipe)
                raise ScriptNotLoaded(f"ParaView cannot run {script}: {code} is not a regular file")
            module = os.path.splitext(os.path.basename(path))[0]
            if module in sys.modules and not _is_from(sys.modules[module], path):
                raise ScriptNotLoaded(f"ParaView cannot run {script}: a Python module named {module!r} "
                                      "is loaded already; rename the script")
        self._to_check = True

    def _check_they_ran(self):
        """After the first step: a script may itself have loaded the module
        another one is named after."""
        for name, path in _imported().items() if self._to_check else ():
            if name in sys.modules and not _is_from(sys.modules[name], path):
                raise CatalystFailed(f"{path} did not run: ParaView used another Python module named "
                                     f"{name!r}; rename the script")
        self._to_check = False

    def _node(self, step, sim_time, data):
        """What catalyst_execute takes, and the arrays it points to."""
        ex = self.conduit.Node()
        ex["catalyst/state/timestep"] = int(step)
        ex["catalyst/state/time"] = float(sim_time)
        ch = ex[f"catalyst/channels/{self.channel}"]
        ch["type"] = "mesh"
        return ex, blueprint.describe(data, ch["data"])

    def execute(self, step, sim_time, data):
        """Run the Catalyst scripts on ``data`` (a VTK data set).

        Returns the seconds spent describing the data and in ``catalyst_execute``.
        Raises ExecuteError if this step could not be described (the run can
        go on), CatalystFailed if catalyst_execute failed (it cannot).
        """
        if not TIMESTEP_MIN <= int(step) <= TIMESTEP_MAX:
            # ParaView reads it as a C int: 2147483648 arrives as -2147483648
            # (probed with ParaView 6.2.1)
            raise ExecuteError(f"step {step} is outside the range Catalyst passes on "
                               f"({TIMESTEP_MIN}..{TIMESTEP_MAX})")
        t0 = time.time()
        try:
            ex, keep = self._node(step, sim_time, data)
        except blueprint.UnsupportedData as e:
            raise ExecuteError(str(e)) from e
        except Exception as e:  # one file's data must not end the run
            raise ExecuteError(f"{type(e).__name__}: {e}") from e
        t1 = time.time()
        # ParaView's arrays point into this memory without owning it, from the
        # moment execute installs it (even if a script then fails), and a script
        # may use it again: from Catalyst Live, or in catalyst_finalize, which
        # can come after a file that could not be read. So the last step is kept
        # until the scripts have run on the next one, and with it if one failed:
        # that script's filters may still have the earlier step's arrays
        self._held.append((ex, keep, data))
        try:
            self.catalyst.execute(ex)
        except Exception as e:  # the bindings raise ValueError for a failed status
            raise CatalystFailed(f"step {step}: a script failed, see ParaView's message above ({e})") from e
        del self._held[:-1]
        self._check_they_ran()
        t2 = time.time()
        return t1 - t0, t2 - t1

    def finalize(self):
        """catalyst_finalize. ParaView logs an error raised in a script's own
        ``catalyst_finalize`` and still returns success: this raises only when
        the call itself fails."""
        self.catalyst.finalize(self.conduit.Node())
        self._held = []


def data_time(data):
    """The time stored with the data, if any: in its field data (the first of
    the names below that is a scalar with a value), else the time a reader
    gave it (``DATA_TIME_STEP``)."""
    if data is None:
        return None
    t = _field_time(data)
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
