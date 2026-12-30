"""inshimtu2: run Catalyst scripts on the files a simulation writes.

Reads each file and hands it to ParaView Catalyst 2, which runs ordinary Catalyst
scripts on it as if the simulation had been instrumented. Run it with pvbatch --sym,
with Catalyst's Python bindings on PYTHONPATH.
"""
import argparse
import atexit
import contextlib
import errno
import gc
import io
import itertools
import math
import os
import re
import signal
import string
import sys
import time as clock

from . import __version__, config
from .catalyst_driver import TIMESTEP_MAX, CatalystFailed, Driver, ExecuteError, SetupError, data_time
from .follow import Ending, Stop, follow
from .marker import Signals, Template
from .reader import read
from .watch import Item, Watch, identity, marked, match, there


# (as in the C++ version)
LEVELS = ("trace", "debug", "info", "warning", "error", "fatal")
_shown = {"level": "warning", "quiet": False}


def parse_args(argv=None):
    # the C++ version's short forms of --initial, --pause and --scripts, which --idle, --pid and --settle have too
    argv = sys.argv[1:] if argv is None else argv
    argv = [re.sub(r"\A--([ips])(?==|\Z)", lambda m: {"i": "--initial", "p": "--pause", "s": "--scripts"}[m[1]], a)
            for a in argv]
    p = argparse.ArgumentParser(prog="inshimtu2", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=f"inshimtu2 {__version__}")
    p.add_argument("-c", "--config", metavar="FILE",
                   help="JSON file of the C++ version with such options; one given here replaces that in the file")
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
    g.add_argument("--policy", type=_policy, default="all", metavar="WHICH",
                   help="which files in --watch to process: all (default); latest, of those that are whole at the "
                        "same look only the one that comes last; or every:N, the first one and then each Nth")
    g.add_argument("--dt", type=float,
                   help="time = step * dt, when the name has no time (default: the time stored in "
                        "the file, else the step)")
    g.add_argument("--marker", metavar="PATTERN",
                   help="a file in --watch is whole once this file is there: {path}.done, say, or {dir}/{stem}.ok "
                        "({stem}: the name without its suffix) or {dir}/done.{step}. For one that is written again it "
                        "has to be written again, too, after it")
    g = p.add_argument_group("how to follow --watch")
    g.add_argument("--settle", type=float, metavar="SECONDS",
                   help="a file has to stay the same for so long before it is processed (default 1): longer than the "
                        "simulation may pause while it writes one")
    p.set_defaults(signal_regex=None, signal_form=None)       # (only in a --config file)
    g.add_argument("--poll", type=float, metavar="SECONDS",
                   help="time between two looks at --watch (default 1, at least 0.01)")
    g = p.add_argument_group("when to stop following --watch (the first that happens)")
    g.add_argument("-d", "--done", metavar="FILE",
                   help="this file appears or is touched: the simulation is done (in --watch, its name "
                        "must not match --files)")
    g.add_argument("--pid", type=int, help="this process, on this computer, has ended")
    g.add_argument("--idle", type=float, metavar="SECONDS",
                   help="no new file, nor a change of one that is not whole yet, for so long (counted from the first "
                        "one, without the time that the looks at --watch take), or --watch cannot be listed for "
                        "so long")
    g.add_argument("--drain-timeout", type=float, metavar="SECONDS",
                   help="then wait for the files found but not whole yet, or deleted when their turn came, until "
                        "none of them has become whole for so long (default 60 more than --settle; a value below "
                        "--settle + 2 may lose the last file)")
    g = p.add_argument_group("Catalyst")
    g.add_argument("-s", "--scripts", metavar="SCRIPT", **many,
                   help="Catalyst scripts: files, packages (a directory or .zip), or names in PYTHONPATH")
    g.add_argument("--variables", metavar="SET", **many,
                   help="sets of variables (u,v w): the scripts get --variable-0=u,v --variable-1=w")
    g.add_argument("--arg", metavar="ARG", action="append", default=[],
                   help="a further argument for the scripts (repeatable; --arg=--x for one that starts with a dash)")
    g.add_argument("--channel", default="mainGrid", help="Catalyst channel (default mainGrid)")
    g.add_argument("--catalyst_lib", metavar="DIR",
                   help="directory with ParaView's Catalyst library, <ParaView>/lib/catalyst "
                        "(else CATALYST_IMPLEMENTATION_PATHS)")
    g.add_argument("-p", "--pause", type=float, metavar="SECONDS",
                   help="wait before the first step, for ParaView to connect")
    g = p.add_argument_group("run")
    g.add_argument("--ready-file", metavar="FILE",
                   help="create this file once new files in --watch are noticed: start the simulation then")
    g.add_argument("--quiet", action="store_true", help="no lines about the progress of the run")
    g.add_argument("--verbosity", metavar="LEVEL", choices=LEVELS, default="warning",
                   help="trace, debug, info, warning (default), error or fatal: say what is as important as that "
                        "or more. info adds what each file holds and the time it took, debug why a file is "
                        "waited for, trace each look at --watch; error leaves out the progress, too")
    a = p.parse_args(argv)
    _shown.update(level=a.verbosity, quiet=a.quiet)
    if a.config:
        try:
            options, remarks = config.load(a.config)
        except ValueError as e:
            p.error(f"--config: {e}")
        for remark in remarks:                # (now: it may be why something else is missing)
            _say(remark, "warning")
        if a.replay:                          # (that one is only for following)
            options.pop("done", None)
        for name, value in options.items():
            if getattr(a, name) in (None, [], ""):       # ("": a shell variable that is not set)
                setattr(a, name, value)
    a.pause = a.pause or 0.0
    if not a.scripts:
        p.error("say what to run: --scripts is required")
    if not (a.initial or a.watch):
        p.error("say what to process: --initial or --watch")
    stops = [n for n in ("done", "pid", "idle") if getattr(a, n) is not None]
    if a.ready_file is not None and not stops:
        p.error("--ready-file is for following a directory: with --watch and --done, --pid or --idle")
    for n in ("settle", "poll"):
        if getattr(a, n) is not None and not stops:
            p.error(f"--{n} is for following a directory: with --watch and --done, --pid or --idle")
    if (a.files or a.replay or stops or a.policy != ALL) and not a.watch:
        p.error("--files, --policy, --replay, --done, --pid and --idle need --watch")
    if a.watch and not (a.replay or stops):
        p.error("--watch: say when to stop: --done, --pid or --idle; or --replay for the files already there")
    if a.replay and stops:
        p.error(f"--replay stops by itself: without --{stops[0]}")
    if a.pid is not None and a.pid < 1:
        p.error("--pid must be the number of a process")
    if a.marker is not None and not a.watch:
        p.error("--marker needs --watch")
    if a.marker is None and bool(a.signal_regex) != bool(a.signal_form):
        p.error("--config: input.output_ready_signal must have both match_regex and replace_formatstr")
    if a.settle is not None and (a.marker is not None or a.signal_regex):
        p.error("--settle has no effect if there are markers: a file is taken once its marker is there")
    a.settle = 1.0 if a.settle is None else a.settle
    a.poll = 1.0 if a.poll is None else a.poll
    a.drain_timeout = 60 + a.settle if a.drain_timeout is None else a.drain_timeout
    for n in ("idle", "settle", "poll", "drain_timeout", "pause"):
        if getattr(a, n) is not None and not 0 <= getattr(a, n) < math.inf:
            p.error(f"--{n.replace('_', '-')} must be a number of seconds")
    if a.poll < 0.01:                         # (it would keep a processor and the file system busy)
        p.error("--poll must be at least 0.01 seconds")
    every_file = not a.files
    try:
        a.files = re.compile(_from_boost(a.files or ".*"))
    except re.error as e:
        p.error(f"--files: {e}")
    try:
        a.markers = None
        if a.marker is not None:
            a.markers = Template(a.marker, lambda message: _say(message, "warning"))
            if every_file and a.markers.bare(os.path.abspath(a.watch)):
                p.error(f"--marker {a.marker!r} needs --files, with a pattern that matches only the files: "
                        "s_1.vti would be the marker of s_1.vti.tmp")
            if a.markers.needs_step and not ("step" in a.files.groupindex or a.files.groups > len(a.files.groupindex)):
                p.error("--marker has {step}, but no group of --files finds one")
        elif a.signal_regex:
            a.markers = Signals(re.compile(_from_boost(a.signal_regex)), a.signal_form)
    except (ValueError, re.error) as e:
        p.error(f"{'--config: input.output_ready_signal' if a.marker is None else '--marker'}: {e}")
    if a.dt is not None and not math.isfinite(a.dt):
        p.error("--dt must be a finite number")
    # a script that changes directory must not move them
    a.initial = [os.path.abspath(f) for f in a.initial]
    a.watch = os.path.abspath(a.watch) if a.watch else None
    for n in ("done", "ready_file"):
        f, option = getattr(a, n), f"--{n.replace('_', '-')}"
        if f == "":                           # (a shell variable that is not set)
            p.error(f"{option} needs the name of a file")
        if f is not None:
            setattr(a, n, f := os.path.abspath(f))
            if match(f, a.files) and os.path.realpath(os.path.dirname(f)) == os.path.realpath(a.watch):
                p.error(f"{option}: this file would be taken as one to process: it must not be in --watch")
    if a.done and a.ready_file and os.path.realpath(a.done) == os.path.realpath(a.ready_file):
        p.error("--done and --ready-file must be two files")
    return a


ALL = 1, False                                # of --policy: the N of every:N, and whether only the latest


def _policy(text):
    n = re.fullmatch(r"every:0*([1-9]\d*)", text, re.A)
    if not n and text not in ("all", "latest"):
        raise argparse.ArgumentTypeError(f"{text!r} is not all, latest or every:N")
    return (int(n[1]), False) if n else (1, text == "latest")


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


def main(argv=None, after=None):
    """The exit status. ``after``: what SIGTERM and SIGINT do from the end of the run on."""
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
        with Stop(after) as stop:                  # (to the last line: a signal does not cut that off)
            return _run(a, stop)
    except SetupError as e:
        raise SystemExit(f"inshimtu2: {e}") from e      # what is wrong, not a traceback
    finally:
        atexit.unregister(cut_off)


class _Failed(Exception):
    """Ends the process with status 1."""


class _Log(io.TextIOWrapper):
    """Standard output. If it cannot be written (a full disk, a reader that has
    gone), the run goes on without it, as it did with ParaView's."""
    lost = False

    def write(self, text):
        try:
            return super().write(text)
        except OSError as e:
            self._lose(e)
            return len(text)

    def flush(self):
        try:
            super().flush()
        except OSError as e:
            self._lose(e)

    def _lose(self, e):
        if not self.lost:
            self.lost = True
            _say(f"standard output cannot be written, some of it is lost: {e.strerror}", "warning")


def launch():
    """main(), then end the process with its exit status."""
    # ParaView's sys.stdout keeps all lines to the end of the run, unless they go
    # to a terminal: the log of a job would stay empty. Python's own does not
    if sys.__stdout__ is not None and not isinstance(sys.stdout, io.IOBase):
        sys.stdout = _Log(sys.__stdout__.buffer, encoding=sys.__stdout__.encoding,
                          errors="backslashreplace", line_buffering=True)
    try:
        # (all is done and said then: a signal must not make a failure of it)
        rc = main(after=signal.SIG_IGN)
    except SystemExit as e:
        if not e.code:                        # --help, --version
            return
        if not isinstance(e.code, str):       # argparse: before ParaView has started
            raise
        print("\n".join(map(_printable, e.code.split("\n"))), file=sys.stderr, flush=True)
        rc = 1
    # No sys.exit: under pvbatch it skips MPI_Finalize (mpirun then reports an
    # abnormal exit) and, once a script has rendered, crashes, with the crash's
    # status. After an error, too, pvbatch ends in its usual way, with status 1.
    if rc:
        sys.excepthook = lambda *_: None      # (all has been said)
        raise _Failed


def _printable(text):
    """A file name may hold what the output cannot, or what a terminal obeys: escaped."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def _say(msg, level=None):
    """``level``: one of LEVELS, or None for the progress of the run."""
    if LEVELS.index(level or "warning") < LEVELS.index(_shown["level"]) or level is None and _shown["quiet"]:
        return
    file = sys.stderr if level in ("warning", "error", "fatal") else sys.stdout
    enc = getattr(file, "encoding", None) or "utf-8"
    print(f"inshimtu2: {_printable(msg)}".encode(enc, "backslashreplace").decode(enc), file=file, flush=True)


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


def _run(a, stop):
    """Process every file; the exit status: 1 if one failed."""
    items = [match(f, a.files) or Item(f) for f in a.initial]
    if isinstance(a.markers, Signals):        # (one that is given stands for its file, and tells its step)
        items, _ = a.markers.split(items, a.files)
    if _ranks() > 1:                          # each would hand over the whole of every file
        raise SetupError("only one MPI process is supported so far: start it without mpirun")
    watch, watched, unmarked = None, [], {}
    if a.watch:
        try:
            if a.replay:
                if a.markers:
                    watched, unmarked = marked(a.watch, a.files, a.markers)
                else:
                    watched = there(a.watch, a.files)
            else:                             # (what comes while --initial is processed is new)
                # (the done file first: one that is written while the directory is listed is new)
                ending = Ending(done=a.done, pid=a.pid, idle=a.idle)
                watch = Watch(a.watch, a.files, given=[i.path for i in items], settle=a.settle, markers=a.markers)
                if a.ready_file and os.path.lexists(a.ready_file):
                    raise SetupError(f"--ready-file: {a.ready_file} is there already (from an earlier run?)")
        except OSError as e:
            what = f"list {a.watch}" if e.filename in (None, a.watch) else f"look at {e.filename}"
            raise SetupError(f"--watch: cannot {what}: {e.strerror}") from e
        if a.replay:
            if not watched and not unmarked:
                raise SetupError(f"no file in {a.watch} matches {a.files.pattern!r}: nothing to process")
        else:
            _say(f"following {a.watch}")
            if old := watch.skipped:
                _say(f"there already and not processed, unless written again{' or marked' if a.markers else ''} "
                     f"(--replay is for those): {old[0]}"
                     + (f" to {old[-1]}, {len(old)} files" if len(old) > 1 else ""), "warning")
            if a.done and ending.done_is_there:
                _say(f"{a.done} is there already: the run stops when it is touched again", "warning")
    driver = Driver(a.scripts, channel=a.channel, variables=a.variables,
                    search_path=a.catalyst_lib, script_args=a.arg)
    steps = _Steps(driver, a.dt, stop, a.policy)
    try:
        if a.ready_file and not stop.by:
            _announce(a.ready_file)
        if a.pause and not stop.by:
            _say(f"connect ParaView now: the first step comes in {a.pause:g} s")
            stop.sleep(a.pause)
        # each file once, also if a link leads to its directory (as it leads now: a script may move it)
        once, given = {}, {_place(i.path) for i in items}
        unmarked = {path: why for path, why in unmarked.items() if _place(path) not in given}
        for i in items + watched:
            once.setdefault(_place(i.path), i)
        once = {id(i) for i in once.values()}
        steps.names |= {i.step for i in watched if i.named}
        steps.process([i for i in items if id(i) in once], ALL)
        steps.process([i for i in watched if id(i) in once])
        for path, why in unmarked.items():
            steps.fail(f"not processed: {path}: {why}")
        if watch:
            steps.watch, before = watch, steps.good + steps.failed
            for path, why in follow(watch, ending, steps.process, _say, stop, poll=a.poll,
                                    drain=a.drain_timeout).items():
                steps.fail(f"not processed: {path}: {why}")
            if steps.good + steps.failed == before and not (stop.by and before):
                steps.fail(f"no new file in {a.watch} that matches {a.files.pattern!r} was processed")
    except CatalystFailed as e:
        raise SetupError(f"stopped: {e}") from e
    finally:
        driver.finalize()
    _say(f"done: processed {steps.good}, failed {steps.failed}" + (f", skipped {n}" if (n := steps.skipped) else ""))
    return 1 if steps.failed else 0


def _announce(path):
    """Makes the file that says that the simulation may start. Never over another, and it is there
    only once it is written: if the disk is full, this run ends, so nothing may start. (Without hard
    links it is there a moment before that, when one like it has just been written.)"""
    new = making = f"{path}.{os.getpid()}"
    try:
        _write_number(new)
        making = path
        try:
            os.link(new, path)                # (fails if there is one)
        except OSError as e:
            if e.errno in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
                _write_number(path)           # a file system without hard links
            elif not (made := identity(path)) or made != identity(new):       # (NFS can fail and have made it)
                raise
        finally:
            with contextlib.suppress(OSError):
                os.unlink(new)
    except OSError as e:
        raise SetupError(f"--ready-file: cannot create {making}: {e.strerror}") from e


def _write_number(path):
    """A new file with the number of this process; none if it cannot be written."""
    f = open(path, "x")
    try:
        with f:
            f.write(f"{os.getpid()}\n")
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise


class _Changed(Exception):
    """A file is not as it was when it was found to be whole."""


class _Steps:
    """Runs the scripts on files, and counts."""

    def __init__(self, driver, dt, stop, policy=(1, False)):
        self.driver, self.dt, self.stop, self.policy = driver, dt, stop, policy
        self.good = self.failed = self.skipped = 0
        self.ran = {}                         # step -> its file, whether that has it in its name, and its _place() then
        self.names, self.given = set(), set()         # the steps in the names seen so far, and those given
        self.last = -1
        self.watch = None                     # what the items come from, if it can give one again
        self.back = {}                        # path of a file that is waited for again -> the step it had
        self.count = 0                        # files that --policy was asked about

    def fail(self, message, count=1):
        self.failed += count
        _say(message, "error")

    def process(self, items, policy=None):
        """Run the scripts on those that --policy (or ``policy``) says, in this order."""
        self.names |= {i.step for i in items if i.named}
        for item in items:
            if not item.named:                # the number it had, if no name has that by now; else the next free one
                item.step = self.back.get(item.path)
                if item.step is None or item.step in self.names:
                    item.step = next(n for n in itertools.count(self.last + 1)
                                     if n not in self.names and n not in self.given)
                self.given.add(item.step)
            if item.step <= TIMESTEP_MAX:     # (a larger one is refused: no number follows it)
                self.last = max(self.last, item.step)         # (it may be one that comes back)
        every, latest = policy or self.policy
        chosen = [i for i in items if self._turn(i, every)]
        if latest:                            # (the items may begin with those that were taken back)
            chosen.sort(key=lambda i: i.step, reverse=True)
        for n, item in enumerate(chosen):
            if self.stop.by:
                rest = 1 if latest else len(chosen) - n
                self.fail(f"not processed after signal {self.stop.by}: {item.path}"
                          + (f" and {rest - 1} more" if rest > 1 else ""), rest)
            elif not (self._run(item) and latest):    # (latest: the one before it, if it failed)
                continue
            if latest:
                for other in chosen[n + 1:]:
                    self._skip(other)
            break

    def _turn(self, item, every):
        """Whether it is one of each ``every`` files. (One that comes back was.)"""
        if self.back.pop(item.path, None) is not None or every == 1:
            return True
        self.count += 1
        if self.count % every != 1:
            self._skip(item)
        return self.count % every == 1

    def _skip(self, item):
        self.skipped += 1
        _say(f"step {item.step} skipped (--policy): {item.path}", "info")

    def _run(self, item):
        """Whether it was processed."""
        before, before_named, where = self.ran.get(item.step, (None, False, None))
        place = _place(item.path)             # (now: a link to its directory may be moved later)
        again = before and item.named and (item.path == before or place == where)       # (it was written again)
        try:
            if before and before_named and not again:       # its output would replace the other's
                raise ExecuteError(f"{before} was step {item.step} already "
                                   "(is it the step that the group in --files finds?)")
            if before and not again:          # (that one got the number before this one was there)
                _say(f"step {item.step} was {before}, whose name has no step: its output may be replaced", "warning")
            details = _process(self.driver, item, self.dt)
        except _Changed:                      # (it may have been half the old and half the new)
            what = "has changed" if os.path.lexists(item.path) else "went away"
            _say(f"{item.path} {what} since it was found to be whole: waiting for it again", "warning")
            self.back[item.path] = item.step
            self.watch.again(item.path)
            return False
        except (OSError, ExecuteError) as e:  # one bad file does not stop the run
            self.fail(f"step {item.step} failed: {item.path}: {e}")
            return False
        self.ran[item.step] = item.path, item.named, place
        self.good += 1
        _say(f"step {item.step} <- {item.path}" + (" (written again)" if again else ""))
        _say(f"step {item.step}: {details}", "info")
        return True


def _place(path):
    """The same for each path to a file that differs only in how it leads to the directory."""
    return os.path.realpath(os.path.dirname(path)), os.path.basename(path)


def _process(driver, item, dt):
    """Runs the scripts on the file. What it holds and the time it took, as text."""
    start = clock.monotonic()
    failed = data = None
    try:
        data = read(item.path)
    except OSError as e:
        failed = e
    if any(identity(path) != state for path, state in item.found.items()):
        raise _Changed
    if failed:
        raise failed
    was_read = clock.monotonic()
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
    names = ", ".join(f"{of.GetArrayName(i)}" for of in (data.GetPointData(), data.GetCellData())
                      for i in range(of.GetNumberOfArrays()))
    return (f"{data.GetClassName()}, {data.GetNumberOfPoints()} points, arrays {names or 'none'}; time {time}; "
            f"read in {was_read - start:.3f} s, scripts {clock.monotonic() - was_read:.3f} s")
