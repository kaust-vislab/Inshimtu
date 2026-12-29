"""inshimtu2: run Catalyst scripts on the files a simulation writes.

Reads each file and hands it to ParaView Catalyst 2, which runs ordinary Catalyst
scripts on it as if the simulation had been instrumented. Run it with pvbatch --sym,
with Catalyst's Python bindings on PYTHONPATH.
"""
import argparse
import atexit
import contextlib
import gc
import io
import itertools
import math
import os
import re
import string
import sys
from dataclasses import dataclass

from . import __version__
from .catalyst_driver import TIMESTEP_MAX, CatalystFailed, Driver, ExecuteError, SetupError, data_time
from .reader import read


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="inshimtu2", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=f"inshimtu2 {__version__}")
    # (the C++ version's names; the others leave its short forms, such as --cat, unambiguous)
    many = {"nargs": "+", "action": "extend", "default": []}
    g = p.add_argument_group("files")
    g.add_argument("-i", "--initial", metavar="FILE", **many,
                   help="files to process first, in this order")
    g.add_argument("-w", "--watch", metavar="DIR", help="directory the simulation writes into")
    g.add_argument("-f", "--files", metavar="REGEX",
                   help="regular expression for the whole name of the files in --watch (default: "
                        "every file). If its group 'step' (else its first group without a name) is a "
                        "number, that is the simulation step; else the files are numbered 0, 1, 2 and so on. A "
                        "group 'time' is the time")
    g.add_argument("--replay", action="store_true",
                   help="process the files already in --watch, in step order, then stop")
    g.add_argument("--dt", type=float,
                   help="time = step * dt, when the name has no time (default: the time stored in "
                        "the file, else the step)")
    g = p.add_argument_group("Catalyst")
    g.add_argument("-s", "--scripts", metavar="SCRIPT", required=True, **many,
                   help="Catalyst scripts: files, packages (a directory or .zip), or names in PYTHONPATH")
    g.add_argument("--variables", metavar="SET", **many,
                   help="sets of variables (u,v w): the scripts get --variable-0=u,v --variable-1=w")
    g.add_argument("--arg", metavar="ARG", action="append", default=[],
                   help="a further argument for the scripts (repeatable; --arg=--x for one that starts with a dash)")
    g.add_argument("--channel", default="mainGrid", help="Catalyst channel (default mainGrid)")
    g.add_argument("--catalyst_lib", metavar="DIR",
                   help="directory with ParaView's Catalyst library, <ParaView>/lib/catalyst "
                        "(else CATALYST_IMPLEMENTATION_PATHS)")
    p.add_argument("--quiet", action="store_true", help="no line per processed file")
    a = p.parse_args(argv)
    if not (a.initial or a.watch):
        p.error("say what to process: --initial or --watch")
    if a.watch and not a.replay:
        p.error("--watch needs --replay: following a directory is not there yet")
    if (a.files or a.replay) and not a.watch:
        p.error("--files and --replay need --watch")
    try:
        a.files = re.compile(_from_boost(a.files or ".*"))
    except re.error as e:
        p.error(f"--files: {e}")
    if a.dt is not None and not math.isfinite(a.dt):
        p.error("--dt must be a finite number")
    # a script that changes directory must not move them
    a.initial = [os.path.abspath(f) for f in a.initial]
    a.watch = os.path.abspath(a.watch) if a.watch else None
    return a


def _from_boost(pattern):
    """A pattern as the C++ version (Boost) takes it, for Python: that has no
    [[:digit:]], \\< and the like, and would read them as something else."""
    known = {"alpha": "a-zA-Z", "digit": r"\d", "lower": "a-z", "upper": "A-Z", "space": r"\s", "word": r"\w",
             "alnum": "a-zA-Z0-9", "xdigit": "0-9a-fA-F", "blank": r" \t", "punct": re.escape(string.punctuation)}
    known.update({n[0]: known[n] for n in ("digit", "lower", "upper", "space", "word")})
    words = {r"\<": r"\b(?=\w)", r"\>": r"\b(?<=\w)"}

    def named(m):
        if m[1] not in known:
            raise re.error(f"{m[0]} is not supported")
        return known[m[1]]

    def one(m):
        if m[0][0] != "[":
            return words.get(m[0], m[0])
        inside = m[0][1:-1]                   # ([:digit:] alone is these characters, to Boost too)
        # its form: an escaped character as x, a class as a null character
        form = re.sub(r"\\.|\[:\^?\w+:\]", lambda c: "x" if c[0][0] == "\\" else "\0",
                      inside.removeprefix("^"), flags=re.S)
        if re.search(r"\[[.:=]", form):       # [[.hyphen.]], [[=a=]], [[:digit:]
            raise re.error(f"{m[0]}: what [. [= or [: starts there is not supported, or lacks a bracket")
        if re.search(".-\0|\0-.", form, re.S):       # [_-[:alpha:]] would be the range _-a
            raise re.error(f"{m[0]}: a - beside a class has to be the first or the last character there")
        return "[" + re.sub(r"\[:(\^?\w+):\]", named, inside) + "]"
    # a whole [...], or an escaped character
    return re.sub(r"\[\^?\]?(?:\[:\^?\w+:\]|\\.|[^]\\])*\]|\\.", one, pattern, flags=re.S)


@dataclass
class Item:
    path: str
    step: int | None = None         # None: the name has none
    time: float | None = None


def match(path, pattern):
    """The Item for a file whose whole name matches, else None."""
    m = pattern.fullmatch(os.path.basename(path))
    if m is None:
        return None
    named = m.groupdict()
    # (a group with another name, such as time or case, is not the step)
    unnamed = set(range(1, pattern.groups + 1)) - set(pattern.groupindex.values())
    step = named["step"] if "step" in named else m.group(min(unnamed)) if unnamed else None
    try:
        time = float((named.get("time") or "").replace("_", "?"))    # (float() takes 0_25 as 25)
    except ValueError:
        time = None
    # (isdecimal, not isdigit: int() refuses a "²")
    return Item(path, int(step) if step and step.isdecimal() else None, time)


def _natural(name):
    """Sorts s_9 before s_10."""
    return [(0, int(t), "") if t.isdecimal() else (1, 0, t) for t in re.split(r"(\d+)", name)]


def _file(entry):
    """A file, or a link to one that is not there: that fails, with its reason."""
    try:
        return entry.is_file() or entry.is_symlink() and not os.path.exists(entry.path)
    except OSError:                           # a link to itself, say
        return True


def there(watch, pattern):
    """The matching files in ``watch``, in step order, then in name order."""
    try:
        with os.scandir(watch) as entries:
            found = [match(e.path, pattern) for e in entries if _file(e)]
    except OSError as e:
        raise SetupError(f"--watch: cannot list {watch}: {e.strerror}") from e
    return sorted((i for i in found if i),
                  key=lambda i: (i.step is None, i.step or 0, _natural(os.path.basename(i.path))))


def main(argv=None):
    a = parse_args(argv)

    def cut_off():
        # a Catalyst script that calls sys.exit() ends the process from inside
        # ParaView: no exception comes back here, and the exit code is its own
        print("inshimtu2: ended before the run was over (does a Catalyst script call sys.exit?)",
              file=sys.stderr, flush=True)
        try:
            for f in gc.get_objects():        # what the script wrote to files still open
                if issubclass(type(f), io.IOBase):
                    with contextlib.suppress(Exception):
                        f.flush()
        finally:
            os._exit(1)
    atexit.register(cut_off)
    try:
        return _run(a)
    except SetupError as e:
        raise SystemExit(f"inshimtu2: {e}") from e      # what is wrong, not a traceback
    finally:
        atexit.unregister(cut_off)


class _Failed(Exception):
    """Ends the process with status 1."""


def launch():
    """main(), then end the process with its exit status."""
    try:
        rc = main()
    except SystemExit as e:
        if not e.code:                        # --help, --version
            return
        if not isinstance(e.code, str):       # argparse: before ParaView has started
            raise
        print(e.code, file=sys.stderr, flush=True)
        rc = 1
    # No sys.exit: under pvbatch it skips MPI_Finalize (mpirun then reports an
    # abnormal exit) and, once a script has rendered, crashes, with the crash's
    # status. After an error, too, pvbatch ends in its usual way, with status 1.
    if rc:
        sys.excepthook = lambda *_: None      # (all has been said)
        raise _Failed


def _say(msg, file=None):
    file = file or sys.stdout
    # (a file name may hold what the output cannot: escaped)
    enc = getattr(file, "encoding", None) or "utf-8"
    print(f"inshimtu2: {msg}".encode(enc, "backslashreplace").decode(enc), file=file, flush=True)


def _ranks():
    """How many MPI processes this run was started with."""
    try:
        from vtkmodules.vtkParallelCore import vtkMultiProcessController
        c = vtkMultiProcessController.GetGlobalController()
    except ImportError:                       # (the driver says what is missing)
        c = None
    # plain Python has no controller yet: what the launcher says (Open MPI, MPICH, srun)
    said = [os.environ.get(v, "") for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_STEP_NUM_TASKS")]
    return max([c.GetNumberOfProcesses() if c else 1] + [int(n) for n in said if n.isdecimal()])


def _run(a):
    """Process every file; the exit status: 1 if one failed."""
    found = [match(f, a.files) or Item(f) for f in a.initial]
    if a.watch:
        watched = there(a.watch, a.files)
        if not watched:
            raise SetupError(f"no file in {a.watch} matches {a.files.pattern!r}: nothing to process")
        found += watched
    items = {}
    for i in found:
        items.setdefault(i.path, i)           # each file once
    items = list(items.values())
    if _ranks() > 1:                          # each would hand over the whole of every file
        raise SetupError("only one MPI process is supported so far: start it without mpirun")
    driver = Driver(a.scripts, channel=a.channel, variables=a.variables,
                    search_path=a.catalyst_lib, script_args=a.arg)
    failed = 0
    ran = {}                                  # step -> its file
    taken = {i.step for i in items}
    last = -1
    try:
        for item in items:
            if item.step is None:             # the next number that no name has
                item.step = next(n for n in itertools.count(last + 1) if n not in taken)
                taken.add(item.step)
            if item.step <= TIMESTEP_MAX:     # (a larger one is refused: no number follows it)
                last = item.step
            try:
                if item.step in ran:          # its output would replace the other's
                    raise ExecuteError(f"{ran[item.step]} was step {item.step} already "
                                       "(is it the step that the group in --files finds?)")
                _process(driver, item, a.dt)
                ran[item.step] = item.path
            except (OSError, ExecuteError) as e:       # one bad file does not stop the run
                failed += 1
                _say(f"step {item.step} failed: {item.path}: {e}", sys.stderr)
            else:
                if not a.quiet:
                    _say(f"step {item.step} <- {item.path}")
    except CatalystFailed as e:
        raise SetupError(f"stopped: {e}") from e
    finally:
        driver.finalize()
    if not a.quiet:
        _say(f"done: processed {len(items) - failed}, failed {failed}")
    return 1 if failed else 0


def _process(driver, item, dt):
    data = read(item.path)
    time = item.time
    try:
        if time is None and dt is not None:
            time = item.step * dt
        if time is None:
            time = data_time(data)
            if time is None or not math.isfinite(time):
                time = float(item.step)
    except OverflowError:                     # a step number of hundreds of digits
        time = math.inf
    if not math.isfinite(time):
        raise ExecuteError(f"its time, {time}, is not a finite number")
    driver.execute(item.step, time, data)
