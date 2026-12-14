"""inshimtu2: in situ visualization from the files a simulation already writes.

Watches a directory, waits until each matching file is complete, reads it, and
hands it to ParaView Catalyst 2, which runs ordinary Catalyst scripts on it as if
the simulation had been instrumented. Run it beside the simulation under pvpython
(one rank) or pvbatch (MPI), with Catalyst's Python bindings on PYTHONPATH.
"""
import argparse
import math
import os
import re
import shutil
import select
import signal
import stat
import sys
import time
import traceback

from . import __version__, blueprint
from .catalyst_driver import Driver, ExecuteError, MissingBindings, data_time
from .ending import Ending
from .perf import PerfLog
from .reader import read
from .watch import RESERVED, Watcher, file_generation


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="inshimtu2", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=f"inshimtu2 {__version__}")
    g = p.add_argument_group("what to watch")
    g.add_argument("--watch", required=True, help="directory the simulation writes into")
    g.add_argument("--pattern", required=True,
                   help="regular expression for file names (whole base name). The named group "
                        "'step' (else group 1) is the simulation step; 'time', if present, the time")
    g.add_argument("--recursive", action="store_true", help="also look in subdirectories")
    g.add_argument("--existing", action="store_true",
                   help="also process matching files already there at start")
    g = p.add_argument_group("when a file is complete")
    g.add_argument("--settle", type=float, default=0.0,
                   help="seconds a file must be unchanged before it is read (default 0: "
                        "one unchanged scan is enough)")
    g.add_argument("--marker",
                   help="instead, wait for this marker file; {path}, {dir}, {stem} and {step} "
                        "are filled in, e.g. '{path}.done'")
    g.add_argument("--poll", type=float, default=1.0, help="seconds between scans (default 1)")
    g = p.add_argument_group("when to stop (any one)")
    g.add_argument("--done", help="stop when this file appears or is touched")
    g.add_argument("--pid", type=int, help="stop when this process exits (same node)")
    g.add_argument("--slurm-job", help="stop when this Slurm job or step (123 or 123.4) ends")
    g.add_argument("--idle", type=float, help="stop after this many seconds without a new file")
    g.add_argument("--replay", action="store_true",
                   help="process the files already there, in step order, then stop (finished files: "
                        "--settle is not waited for; a --marker, if given, still is)")
    g.add_argument("--drain-timeout", type=float, default=60.0,
                   help="after a stop, seconds to wait for files still being written (default 60)")
    g = p.add_argument_group("what to process")
    g.add_argument("--policy", default="all",
                   help="'all' (default); 'latest': when several files are ready, only the newest; "
                        "'every:N': every Nth ready file")
    g.add_argument("--dt", type=float,
                   help="time = step * dt, when the name carries no time (it overrides a time "
                        "stored in the data)")
    g.add_argument("--delete", action="store_true",
                   help="delete each file (and its pieces) once it has been visualized, and "
                        "each file the policy skips (see README, Deleting)")
    g = p.add_argument_group("backend")
    g.add_argument("--backend", choices=("catalyst", "ascent"), default="catalyst",
                   help="'catalyst' (default): Catalyst scripts; 'ascent': Ascent actions")
    g.add_argument("--actions", help="Ascent actions file (YAML, or JSON if it ends in .json)")
    g = p.add_argument_group("Catalyst")
    g.add_argument("--script", action="append", default=[], help="Catalyst script (repeatable)")
    g.add_argument("--script-arg", action="append", default=[],
                   help="argument passed to every script (repeatable)")
    g.add_argument("--channel", default="grid", help="channel name the scripts expect (default grid)")
    g.add_argument("--implementation", default="paraview", help="Catalyst implementation")
    g.add_argument("--catalyst-lib",
                   help="directory with the implementation library (else CATALYST_IMPLEMENTATION_PATHS)")
    g = p.add_argument_group("run")
    g.add_argument("--mpi", choices=("auto", "on", "off"), default="auto",
                   help="use mpi4py: 'auto' when the launcher says there are several ranks")
    g.add_argument("--perf-dir", help="write timings under this directory (inshimtu_timers/)")
    g.add_argument("--ready-file",
                   help="create this file once watching starts; start the simulation after it "
                        "appears (files already there are not processed without --existing). "
                        "A line 'stopping: <reason>' is added when the drain begins")
    g.add_argument("--quiet", action="store_true", help="no line per processed file")
    a = p.parse_args(argv)
    if a.replay:
        a.existing = True
    a.every = 1
    if a.policy.startswith("every:"):
        try:
            a.every = int(a.policy.split(":", 1)[1])
        except ValueError:
            p.error("--policy every:N needs an integer N")
        if a.every < 1:
            p.error("--policy every:N needs N >= 1")
    elif a.policy not in ("all", "latest"):
        p.error("--policy is all, latest or every:N")
    try:
        re.compile(a.pattern)
    except re.error as e:
        p.error(f"--pattern: {e}")
    if a.pid is not None and a.pid <= 0:
        # 0 and negative numbers name process groups (ours included), not a process
        p.error("--pid must be a process id (> 0)")
    if a.slurm_job and not shutil.which("squeue"):
        p.error("--slurm-job needs squeue on PATH")
    if not (a.replay or a.done or a.pid is not None or a.slurm_job or a.idle is not None):
        p.error("say when to stop: --done, --pid, --slurm-job, --idle or --replay")
    for name in ("settle", "idle", "drain_timeout", "poll", "dt"):
        v = getattr(a, name)
        if v is not None and not math.isfinite(v):
            p.error(f"--{name.replace('_', '-')} must be a finite number")
    for name in ("settle", "idle", "drain_timeout"):
        v = getattr(a, name)
        if v is not None and v < 0:
            p.error(f"--{name.replace('_', '-')} must be >= 0")
    if a.poll <= 0:
        p.error("--poll must be > 0")
    if a.marker:
        try:
            a.marker.format(path="p", dir="d", stem="s", step=0)
        except (KeyError, IndexError, ValueError, AttributeError, TypeError) as e:
            p.error(f"--marker: bad template ({e!r}); use {{path}}, {{dir}}, {{stem}}, {{step}}")
    if a.backend == "catalyst":
        if not a.script:
            p.error("--script is needed (or --backend ascent with --actions)")
        if a.actions:
            p.error("--actions is for --backend ascent")
    else:
        if not a.actions:
            p.error("--backend ascent needs --actions")
        catalyst_only = [opt for opt, given in (
            ("--script", a.script), ("--script-arg", a.script_arg),
            ("--channel", a.channel != "grid"), ("--implementation", a.implementation != "paraview"),
            ("--catalyst-lib", a.catalyst_lib is not None)) if given]
        if catalyst_only:
            p.error(f"{', '.join(catalyst_only)}: for --backend catalyst; Ascent takes --actions")
        if not os.path.isfile(a.actions):
            p.error(f"--actions: no such file: {a.actions}")
    for s in a.script:
        if not os.path.isfile(s):
            p.error(f"--script: no such file: {s}")
    return a


def _launcher_ranks():
    for var in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS",
                "SLURM_NTASKS"):
        v = os.environ.get(var)
        if v and v.isdigit():
            return int(v)
    return 1


def _controller_ranks():
    """Ranks as ParaView sees them: pvbatch has set up MPI whatever the launcher."""
    try:
        from vtkmodules.vtkParallelCore import vtkMultiProcessController
    except ImportError:
        return 1
    c = vtkMultiProcessController.GetGlobalController()
    return c.GetNumberOfProcesses() if c is not None else 1


def _comm(mode):
    if mode == "off" or (mode == "auto" and _launcher_ranks() <= 1 and _controller_ranks() <= 1):
        return None
    from mpi4py import MPI
    return MPI.COMM_WORLD


class Policy:
    def __init__(self, name, every):
        self.name, self.every, self.count = name, every, 0

    def select(self, items):
        """Return (to process, skipped)."""
        if self.name == "latest" and len(items) > 1:
            return items[-1:], items[:-1]
        if self.every > 1:
            keep, skip = [], []
            for it in items:
                (keep if self.count % self.every == 0 else skip).append(it)
                self.count += 1
            return keep, skip
        return items, []


def _open_dir_in(root, d):
    """A file descriptor for directory ``d``, opened from ``root`` one name at
    a time without following links: what it names stays under ``root`` even
    if a link is put in place of a directory meanwhile. PermissionError if
    ``d`` is not under ``root``; OSError (ELOOP, ENOTDIR) through a link."""
    root, d = os.path.abspath(root), os.path.abspath(d)
    rel = os.path.relpath(d, root)
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        raise PermissionError(1, f"outside {root}", d)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in ([] if rel == os.curdir else rel.split(os.sep)):
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd


class _DirMoved(PermissionError):
    """A pinned directory is no longer the one at its path under the watched
    directory (never "the file is gone": nothing is known about the file)."""


class _At:
    """A directory to work in: names are relative to its descriptor (from
    ``_open_dir_in``), or plain paths when there is none."""

    def __init__(self, fd=None, shown="", root=None):
        self.fd, self.shown, self.root = fd, shown, root

    def show(self, name):
        return os.path.join(self.shown, name)

    def check(self):
        """Raise OSError unless the directory is still the one at its path
        under ``root``: one moved out of the tree keeps its descriptor, and
        nothing is changed there. (Checked just before each change: a move in
        between is left to the trust README Deleting describes.)"""
        if self.fd is None or self.root is None:
            return
        try:
            now = _open_dir_in(self.root, self.shown)
        except OSError as e:
            raise _DirMoved(1, f"no longer reachable under {self.root} ({e})", self.shown) from e
        try:
            a, b = os.fstat(now), os.fstat(self.fd)
        finally:
            os.close(now)
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
            raise _DirMoved(1, f"no longer that directory under {self.root}", self.shown)


_HERE = _At()

# why --delete has stopped for the rest of this run, if it has: a claim name
# that could not be retired. While that name exists, the file it holds must
# not be deleted under its own name, or a later run would find the name free
# and put an older (or already processed) generation back as new
_deletion_stopped = None


def _stop_deleting(why):
    global _deletion_stopped
    if _deletion_stopped is None:
        _deletion_stopped = why
        print(f"inshimtu2: --delete stops for the rest of this run: {why}", file=sys.stderr,
              flush=True)


def _take(f, claim, at=_HERE):
    """Rename ``f`` to ``claim``, never over a file already named ``claim``
    (an earlier run's claim, one whose process had this pid: it may hold the
    only copy of a generation). FileNotFoundError if ``f`` is gone;
    FileExistsError if the claim name is taken."""
    at.check()                               # _DirMoved: nothing is done
    try:
        _rename_noreplace(f, claim, at.fd)
        return
    except (FileNotFoundError, FileExistsError, PermissionError):
        raise
    except OSError:
        pass                                 # no RENAME_NOREPLACE on this file system
    try:
        os.lstat(claim, dir_fd=at.fd)
        raise FileExistsError(17, "an earlier claim has the name", at.show(claim))
    except FileNotFoundError:
        pass
    os.rename(f, claim, src_dir_fd=at.fd, dst_dir_fd=at.fd)   # this pid claims one at a time


def _remove_if_unchanged(f, expected, still=None, at=_HERE, piece=False):
    """Remove ``f`` only if it is still the generation handed out (stats from
    when it was found ready): a newer one has not been visualized yet. There is
    no atomic compare-and-delete, so the file is first claimed by a rename. A
    file the simulation writes under the name after that is a new file, and is
    not touched; a claimed file that turns out newer is linked back, or, if an
    even newer one has taken the name, left under the claim name and reported
    (it was never read). ``still()``, if given, is checked once the file is
    claimed: if it is false the file is put back. Returns whether it was
    removed."""
    # (in the watched directory: a pattern such as '.*' may see it for the
    # moment it exists, and finds it gone at the next scan)
    # a piece's claim says so: a later run never puts a piece back as an
    # input (its header went first), whatever its --pattern takes
    claim = f"{f}.inshimtu-deleting-{'piece-' if piece else ''}{os.getpid()}"
    try:
        _take(f, claim, at)                  # FileNotFoundError: already gone
    except FileExistsError:
        print(f"inshimtu2: not deleting {at.show(f)}: {at.show(claim)} (an earlier run's) "
              "is in the way", file=sys.stderr, flush=True)
        return False
    try:
        # a rename keeps inode, size and mtime
        same = file_generation(claim, dir_fd=at.fd) == expected
    except OSError:
        # cannot tell (a link whose target is not there yet): not ours to delete
        same = False
    why = "rewritten since it was read"
    if same and still is not None and not still():
        same, why = False, "a piece it names was rewritten since it was read"
    if same:
        try:
            at.check()
        except OSError:
            same, why = False, "its directory moved"
        else:
            try:
                os.remove(claim, dir_fd=at.fd)
                return True
            except FileNotFoundError:
                return True
            except OSError as e:
                # visualized, but left under the claim name: deleting more
                # could let a later run put an older generation back
                _stop_deleting(f"cannot remove {at.show(claim)} ({e}): it is left under that "
                               "name")
                return False
    print(f"inshimtu2: not deleting {at.show(f)}: {why}", file=sys.stderr, flush=True)
    if _restore(claim, f, at) == "taken":
        # an even newer file has the name; the claimed one was never read
        # either: it is kept for you to look at, under a name no run restores
        print(f"inshimtu2: {at.show(_set_aside(claim, f, at))} holds a generation of "
              f"{at.show(f)} that was not read (a newer one has the name): left for you to check",
              file=sys.stderr, flush=True)
    return False


def _set_aside(claim, f, at=_HERE):
    """Rename a claim whose name has been taken to ``NAME.inshimtu-unread-INODE``:
    a run that starts later restores interrupted claims, and must not put this
    older generation back once the newer one is gone. Returns the name it has
    (the claim name if it could not be renamed)."""
    try:
        at.check()
        aside = f"{f}.inshimtu-unread-{os.lstat(claim, dir_fd=at.fd).st_ino}"
        try:
            _rename_noreplace(claim, aside, at.fd)
        except FileExistsError:
            raise
        except OSError:
            # no RENAME_NOREPLACE: a hard link never replaces either
            os.link(claim, aside, src_dir_fd=at.fd, dst_dir_fd=at.fd, follow_symlinks=False)
            at.check()                       # (a change of its own: checked again)
            os.remove(claim, dir_fd=at.fd)
        return aside
    except OSError as e:
        _stop_deleting(f"cannot rename {at.show(claim)} to show it was not read ({e})")
        return claim


CLAIM = re.compile(r"(.+)\.inshimtu-deleting-(piece-)?(\d+)$")


def _restore(claim, f, at=_HERE):
    """Put ``claim`` back under ``f``, never replacing a file there (one the
    simulation published meanwhile). Returns "restored"; "taken" if a file has
    the name; or "left" where the file system can do neither safely, or the
    directory is no longer the one under the watched directory, with the claim
    left under its name and reported (it may be the only copy). "left" stops
    --delete for the run (see ``_stop_deleting``)."""
    try:
        at.check()
    except OSError as e:
        _stop_deleting(f"{at.show(claim)} left under that name: its directory moved ({e})")
        return "left"
    try:
        # never replaces a file already there; a claimed link is put back as
        # the link (not as its target, which may not even be there yet)
        os.link(claim, f, src_dir_fd=at.fd, dst_dir_fd=at.fd, follow_symlinks=False)
    except FileExistsError:
        return "taken"
    except OSError:
        pass                                 # no hard links on this file system
    else:
        try:
            at.check()                       # (a change of its own: checked again)
            os.remove(claim, dir_fd=at.fd)
        except FileNotFoundError:
            pass
        except OSError as e:
            # the file is back under its name, and still under the claim name
            _stop_deleting(f"put {at.show(f)} back, but cannot remove {at.show(claim)} ({e})")
        return "restored"
    try:
        _rename_noreplace(claim, f, at.fd)
        return "restored"
    except FileExistsError:
        return "taken"
    except OSError as e:
        _stop_deleting(f"cannot put {at.show(claim)} back as {at.show(f)} without risking a "
                       f"newer file ({e}); it is left under that name")
        return "left"


def _rename_noreplace(src, dst, dir_fd=None):
    """rename(2) that fails with FileExistsError instead of replacing ``dst``
    (Linux renameat2 RENAME_NOREPLACE; names relative to ``dir_fd`` if given);
    OSError where that is not available."""
    import ctypes
    import errno
    libc = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libc, "renameat2", None)
    if fn is None:
        raise OSError(errno.ENOSYS, "renameat2 is not available")
    AT_FDCWD, RENAME_NOREPLACE = -100, 1
    at = AT_FDCWD if dir_fd is None else dir_fd
    if fn(at, os.fsencode(src), at, os.fsencode(dst), RENAME_NOREPLACE) != 0:
        err = ctypes.get_errno()
        raise (FileExistsError if err == errno.EEXIST else OSError)(err, os.strerror(err), dst)


def _recover_claims(root, restore=True, takes=None):
    """Files an earlier run claimed for deletion (``*.inshimtu-deleting-PID``)
    and never finished with, because it was stopped: put back under their
    name if it is free, else reported (a newer file has the name). Anywhere
    under ``root``, with or without --recursive: deleting follows a step's
    pieces into subdirectories. Only with ``restore`` (--delete: the run may
    change the directory), and only names ``takes(dir, name)`` accepts (the
    files the watch would process: a claimed piece's header went first, so no
    header names it); others are reported. Called before this
    process claims anything, so a claim with its own pid is an earlier
    process's (pids are reused)."""
    for d, _dirs, names in os.walk(root):
        for name in names:
            m = CLAIM.fullmatch(name)
            if not m:
                continue
            claim = os.path.join(d, name)
            if os.path.isdir(claim) and not os.path.islink(claim):
                continue                     # only files are ever claimed
            pid = int(m.group(3))
            if pid != os.getpid() and _maybe_inshimtu(pid):
                print(f"inshimtu2: {claim} belongs to process {pid}, which may still be "
                      "running: left as it is", file=sys.stderr, flush=True)
                if restore:
                    # unresolved: deleting the file under its name could let a
                    # later run put this older generation back as new
                    _stop_deleting(f"{claim} was left as it is")
                continue
            f = os.path.join(d, m.group(1))
            if m.group(2):
                # a piece: its header was deleted first, so nothing names it;
                # never put back, where a --pattern could take it as an input
                print(f"inshimtu2: {claim} is a piece a run that was stopped was deleting (its "
                      "header was deleted first): left for you to check", file=sys.stderr,
                      flush=True)
                continue
            if not restore:
                print(f"inshimtu2: {claim} was left by a run that was stopped while deleting; "
                      f"rename it back to {os.path.basename(f)}, or run with --delete to have "
                      "it put back", file=sys.stderr, flush=True)
                continue
            if takes is not None and not takes(d, m.group(1)):
                # not a file this watch processes: nothing would read it, so
                # not put back; unresolved, so deleting stops (deleting a
                # newer file under its name would let a run with another
                # --pattern put this older one back later)
                print(f"inshimtu2: {claim} was left by a run that was stopped while deleting "
                      f"(not a file --pattern takes): left for you to check", file=sys.stderr,
                      flush=True)
                _stop_deleting(f"{claim} was left as it is")
                continue
            # from the watched directory, without following links: a directory
            # swapped for a link since the walk cannot send this elsewhere
            try:
                at = _At(_open_dir_in(root, d), d, root)
            except OSError as e:
                print(f"inshimtu2: {claim} left as it is: its directory is not under {root} "
                      f"without links ({e})", file=sys.stderr, flush=True)
                _stop_deleting(f"{claim} was left as it is")
                continue
            try:
                try:
                    at.check()
                except OSError as e:
                    print(f"inshimtu2: {claim} left as it is: its directory moved ({e})",
                          file=sys.stderr, flush=True)
                    _stop_deleting(f"{claim} was left as it is")
                    continue
                outcome = _restore(name, m.group(1), at)
                if outcome == "restored":
                    print(f"inshimtu2: put back {f}, left claimed by a run that was stopped "
                          "(if this run stops before processing it, replay it or use "
                          "--existing)", file=sys.stderr, flush=True)
                elif outcome == "taken":
                    # kept, under a name no later run restores (once the newer
                    # file is processed and deleted, this older one must not
                    # come back as if new)
                    print(f"inshimtu2: {at.show(_set_aside(name, m.group(1), at))} was left by a "
                          f"run that was stopped, and {f} has been written since: left for you "
                          "to check", file=sys.stderr, flush=True)
            finally:
                os.close(at.fd)


def _maybe_inshimtu(pid):
    """Whether ``pid`` may be a running Inshimtu (the run a claim names). A
    pid reused by an unrelated process is not: where /proc shows its command
    line, that must mention inshimtu."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass                                 # alive, someone else's
    except (OverflowError, ValueError):
        # not a pid this system has (a name Inshimtu did not make): cannot
        # tell whose it is, so it is left alone and reported
        return True
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"inshimtu" in f.read().lower()
    except OSError:
        return True                          # cannot tell: leave the claim alone


def _generation(item):
    """Whether a step's file and pieces are still the generation handed out
    (``item.stats``): "same"; "changed" if one was rewritten (the new one will
    be found again); "gone" if one is missing and none was rewritten (nothing
    to find again, and nothing proves what was read)."""
    gone = False
    for f, gen in item.stats.items():
        try:
            if file_generation(f) != gen:
                return "changed"
        except OSError:
            gone = True
    return "gone" if gone else "same"


class _Needed:
    """The real paths that steps still to run read (their files and pieces),
    counted, so that taking one step out is cheap: a file stays while any
    step needs it."""

    def __init__(self, items):
        self._count, self._of = {}, {}
        for it in items:
            paths = {os.path.realpath(f) for f in [it.path] + list(it.pieces)}
            self._of[id(it)] = paths
            for p in paths:
                self._count[p] = self._count.get(p, 0) + 1

    def drop(self, it):
        for p in self._of.pop(id(it), ()):
            self._count[p] -= 1
            if not self._count[p]:
                del self._count[p]

    def __contains__(self, path):
        return path in self._count


class _AnyOf:
    def __init__(self, *sets):
        self.sets = sets

    def __contains__(self, x):
        return any(x in s for s in self.sets)


def _delete(item, root=None, keep=()):
    """Delete a file and then its pieces, and the piece directories left empty.
    Only under ``root`` (the watched directory): a header may name files
    elsewhere. Not a file in ``keep`` (real paths another step needs), and not
    a file rewritten since it was handed out (``item.stats``): that newer
    generation has not been visualized yet. The header goes first, and the
    pieces only once it is gone: a header the simulation replaced meanwhile
    may name the same pieces, and a cleanup that is interrupted leaves pieces
    no header names rather than a header without its pieces. Problems are
    reported, not raised: under MPI only rank 0 deletes. Returns whether the
    file itself is gone."""
    def pieces_unchanged():
        # a piece rewritten under an unchanged header is a new step: the
        # header is how it is found, so it stays (see README, Deleting)
        for f in item.pieces:
            if f in item.stats:
                try:
                    if file_generation(f) != item.stats[f]:
                        return False
                except OSError:
                    pass                     # gone: nothing to find under the header
        return True

    if _deletion_stopped is not None:
        print(f"inshimtu2: not deleting {item.path}: --delete has stopped ({_deletion_stopped})",
              file=sys.stderr, flush=True)
        return False
    if not _delete_one(item, item.path, root, keep, still=pieces_unchanged, removed=True):
        return False
    dirs = {}                                # path -> (device, inode) of a directory a piece left
    for f in item.pieces:
        if _deletion_stopped is not None:
            # stopped by this cleanup (a piece put back whose claim name stays)
            print(f"inshimtu2: not deleting the rest of {item.path}'s pieces: --delete has "
                  f"stopped ({_deletion_stopped})", file=sys.stderr, flush=True)
            break
        if os.path.lexists(item.path):
            # a header published again under the name since: it may name
            # these pieces (checked before each one; see README, Deleting)
            print(f"inshimtu2: not deleting the rest of {item.path}'s pieces: a new "
                  f"{os.path.basename(item.path)} appeared", file=sys.stderr, flush=True)
            break
        _delete_one(item, f, root, keep, emptied=dirs)
    base = os.path.dirname(os.path.abspath(item.path))
    for d in sorted(set(dirs) - {base}, key=len, reverse=True):
        try:
            up = os.path.dirname(d)
            at = _At(_open_dir_in(root, up), up, root) if root is not None else _HERE
        except OSError:
            continue
        try:
            # the directory a piece left, not one made again under its name
            # since (the simulation's next step may be about to write there)
            name = os.path.basename(d) if root is not None else d
            st = os.stat(name, dir_fd=at.fd, follow_symlinks=False)
            if (st.st_dev, st.st_ino) == dirs[d] and stat.S_ISDIR(st.st_mode):
                at.check()
                os.rmdir(name, dir_fd=at.fd)  # only if empty
        except OSError:
            pass
        finally:
            if at.fd is not None:
                os.close(at.fd)
    return True


def _delete_one(item, f, root, keep, still=None, removed=False, emptied=None):
    """Delete one file of a step; True if it is gone. With ``removed`` (the
    header), True only if this call removed it: a header that is not there
    may have moved (its directory renamed), and its pieces must stay. Under
    ``root``, the file's directory is reached from ``root`` without following
    links, and every operation is made in it (see ``_open_dir_in``). A
    directory this call removed a file from goes into ``emptied`` with its
    identity (device, inode), under its path."""
    if os.path.realpath(f) in keep:          # another step needs it
        return False
    d, name = os.path.split(os.path.abspath(f))
    if root is not None and os.path.realpath(os.path.dirname(f) or ".") != os.path.realpath(d):
        # "sub/../p.vti" through a link "sub": the file read is not the one at
        # the plain path, which may be another step's
        print(f"inshimtu2: not deleting {f}: its path leads elsewhere through a link",
              file=sys.stderr, flush=True)
        return False
    at = _HERE
    if root is not None:
        try:
            at = _At(_open_dir_in(root, d), d, root)
        except FileNotFoundError:
            return not removed               # its directory is gone, and it with it
        except OSError as e:
            print(f"inshimtu2: not deleting {f}: not under {root} without links ({e})",
                  file=sys.stderr, flush=True)
            return False
    else:
        name = f
    try:
        if f in item.stats:
            gone = _remove_if_unchanged(name, item.stats[f], still, at, piece=not removed)
            if gone:
                _note_left(emptied, d, at)
            return gone
        if still is not None and not still():
            return False
        at.check()
        os.remove(name, dir_fd=at.fd)
        _note_left(emptied, d, at)
        return True
    except FileNotFoundError:
        return not removed                   # gone already (not by this call)
    except OSError as e:
        print(f"inshimtu2: cannot delete {f}: {e}", file=sys.stderr, flush=True)
        return False
    finally:
        if at.fd is not None:
            os.close(at.fd)


def _note_left(emptied, d, at):
    """Record the identity of the directory a file was just removed from."""
    if emptied is None:
        return
    try:
        st = os.fstat(at.fd) if at.fd is not None else os.stat(d)
    except OSError:
        return
    emptied[d] = (st.st_dev, st.st_ino)


class _NamedByOthers:
    """Pieces a header there now names, other than the step's own header and
    the headers this run has deleted: with --delete, a piece shared between
    steps stays while any of them is left."""

    def __init__(self, owners, gone, header, waiting=()):
        # owners: the inventory, or a function giving it (watcher.piece_owners,
        # asked for each file: a header written during the cleanup protects too)
        self.owners, self.gone, self.header = owners, gone, header
        # inputs found but not processed yet: a piece that is one is kept
        self.waiting = {os.path.realpath(p) for p in waiting}
        self._fresh = True                   # the first look of this cleanup

    def __contains__(self, path):
        if path in self.waiting:
            return True
        owners = self.owners
        if callable(owners):
            # where names through links lead: looked up again when a cleanup
            # starts (the tree's own changes are seen at every call)
            owners, self._fresh = owners(fresh=self._fresh), False
        return any(h != self.header and h not in self.gone for h in owners.get(path, ()))


def main(argv=None):
    a = parse_args(argv)
    comm = _comm(a.mpi)
    try:
        return _run(a, comm)
    except Exception as e:
        if comm is not None and comm.Get_size() > 1:
            traceback.print_exc()
            sys.stderr.flush()
            if getattr(e, "agreed", False):
                comm.Barrier()           # all ranks are here: rank 0's summary is written
            # the other ranks may be waiting in a collective: end them all
            comm.Abort(1)
        if isinstance(e, MissingBindings):
            raise SystemExit(str(e)) from e      # what is missing, not a traceback
        raise


def _run(a, comm):
    global _deletion_stopped
    _deletion_stopped = None
    rank = comm.Get_rank() if comm else 0
    size = comm.Get_size() if comm else 1

    def say(msg):
        if rank == 0 and not a.quiet:
            print(f"inshimtu2: {msg}", flush=True)

    def bcast(obj):
        return comm.bcast(obj, root=0) if comm else obj

    t_setup = time.time()
    perf = PerfLog(a.perf_dir, rank, size, comm=comm)
    watcher = ending = None
    try:
        if rank == 0:
            if not os.path.isdir(a.watch):
                os.makedirs(a.watch, exist_ok=True)
            watcher = Watcher(a.watch, a.pattern, settle=a.settle, marker=a.marker,
                              existing=a.existing, recursive=a.recursive)
            # after the watcher's snapshot: a file put back is processed again
            # (it may be a generation the stopped run never visualized)
            _recover_claims(a.watch, restore=a.delete,
                            takes=lambda d, name: bool(watcher.rx.fullmatch(name))
                            and not RESERVED.search(name) and (a.recursive or d == a.watch))
            ending = Ending(done=a.done, pid=a.pid, slurm_job=a.slurm_job, idle=a.idle)
        if a.backend == "ascent":
            from .ascent_driver import AscentDriver
            driver = AscentDriver(a.actions, comm=comm)
        else:
            driver = Driver(a.script, channel=a.channel, implementation=a.implementation,
                            search_path=a.catalyst_lib, script_args=a.script_arg, comm=comm)
    except Exception as e:
        # setup failed: no backend to finalize, but a --perf-dir still says
        # this run did not happen (and why), not an older run's summary
        perf.summary(processed=0, skipped=0, failed=0, wall_s=time.time() - t_setup,
                     ended_because=f"fatal error: {type(e).__name__}: {e}", ranks=size,
                     complete=False, finalized=False)
        raise
    # from here on, the backend is finalized however the run ends (setup included)
    stop = {}
    previous = {}
    wake = None                  # (read end, write end, the wakeup fd it replaced)

    def on_signal(signum, _frame):
        stop.setdefault("signal", signal.Signals(signum).name)

    t_start = time.time()
    crashed = False
    processed = skipped = failed = 0
    last_arrival = None
    reason = None
    drain_until = None
    signalled = False
    held = []                    # replay: ready steps waiting for an earlier one
    chosen = set()               # paths the policy picked, not yet consumed: picked once
    deferred = {}                # rank 0: rewritten paths, until handed out again
    # rank 0: counted as failed at the drain deadline (rewritten after it, or
    # never complete): not read again, and not counted again
    rejected = set()

    def account_lost():
        """Rank 0: files found, or rewritten, that disappeared before they were
        read. They were never visualized: each counts as failed, once."""
        nonlocal failed, held
        lost = set(watcher.vanished())
        lost.update(p for p in deferred if not os.path.lexists(p))
        lost -= rejected                     # counted at the deadline already
        # replay: a hand-off still held under the name is the same loss (its
        # replacement came and went); a later file there is a new arrival
        held = [h for h in held if h.path not in lost]
        for p in sorted(lost):
            deferred.pop(p, None)
            chosen.discard(p)                # a later file under the name is a new pick
            failed += 1
            print(f"inshimtu2: {os.path.basename(p)} disappeared before it was read: "
                  "not processed", file=sys.stderr, flush=True)

    def rewritten(i, it, when):
        """A step's file changed since it passed the readiness check: it is not
        run now, and the new generation is found again, unless the drain's
        deadline has passed (then it counts as failed). In replay the steps
        after it in this batch wait for it, to keep step order. Returns whether
        the batch stops here."""
        nonlocal held, failed, again, late
        # the deadline may have passed since the pass began (a long read)
        late = late or bcast(rank == 0 and drain_until is not None and time.time() >= drain_until)
        if late:
            if rank == 0:
                rejected.add(it.path)
                print(f"inshimtu2: {os.path.basename(it.path)} was rewritten {when}, after the "
                      "drain deadline: not processed", file=sys.stderr, flush=True)
            failed += 1
            return False
        again = True
        chosen.add(it.path)              # its new generation keeps the policy's pick
        if rank == 0:
            deferred[it.path] = it.step
        say(f"step {it.step} ({os.path.basename(it.path)}) was rewritten {when}; "
            "it is read again when complete")
        if a.replay:
            if rank == 0:
                held = sorted(items[i + 1:] + held, key=lambda x: (x.step, x.path))
            return True
        return False

    try:
        perf.metadata(options=vars(a), ranks=size, catalyst_implementation=driver.implementation_path)
        policy = Policy(a.policy, a.every)
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, on_signal)
        # a signal also writes a byte here, which ends rank 0's wait between
        # scans (a handler must not take a lock the interrupted code may hold)
        r, w = os.pipe()
        wake = (r, w, None)                  # closed in the cleanup from here on
        os.set_blocking(r, False)
        os.set_blocking(w, False)
        wake = (r, w, signal.set_wakeup_fd(w))
        if rank == 0:
            say(f"watching {a.watch} for {a.pattern} on {size} rank(s)")
            if a.ready_file:
                # files written before this point count as already there
                with open(a.ready_file, "w") as f:
                    f.write(f"{os.getpid()}\n")
        while True:
            items, skip, finished = [], [], False
            again = False                # a step to find again: do not stop this pass
            if rank == 0:
                account_lost()
                if "signal" in stop and not signalled:
                    # a scheduler's SIGTERM leaves little time: finish the step in
                    # hand only, even during a drain the done file started
                    signalled = True
                    reason = f"signal {stop['signal']}" + (f" (after {reason})" if reason else "")
                    say(f"stopping: {reason}")
                    # a path both held and waiting (a newer generation of a held
                    # step) is one input: counted once
                    left = [p for p in dict.fromkeys(watcher.waiting() + [it.path for it in held])
                            if p not in rejected]
                    rejected.update(left)
                    for p in left:
                        print(f"inshimtu2: {os.path.basename(p)} not processed: stopped by a signal",
                              file=sys.stderr, flush=True)
                    failed += len(left)              # not visualized: not a success
                    held = []
                    finished = True
                # the drain's deadline passed before this scan (a long step):
                # files that become ready now are too late, as the deadline
                # would have found them incomplete
                expired = reason is not None and drain_until is not None and time.time() >= drain_until
                ready = [] if finished else watcher.scan(force=a.replay)
                if reason is not None and drain_until is not None and ready:
                    # a hand-off that passed readiness after the deadline (the
                    # whole scan, if it began after it; else by when each file
                    # was found ready), a new generation of a held step too
                    # (the held one, replaced, is not run: this counts for it)
                    late = [it for it in ready if it.path not in rejected
                            and (expired or it.ready_at >= drain_until)]
                    for it in late:
                        print(f"inshimtu2: {os.path.basename(it.path)} became complete after the "
                              "drain's deadline: not processed", file=sys.stderr, flush=True)
                    failed += len(late)
                    rejected.update(it.path for it in late)
                    held = [it for it in held if it.path not in rejected]
                    ready = [it for it in ready if it.path not in rejected]
                if ready:
                    last_arrival = time.time()
                for it in ready:
                    deferred.pop(it.path, None)
                # counted as failed already: neither read nor deleted as skipped
                ready = [it for it in ready if it.path not in rejected]
                if watcher.last_discovery is not None:
                    # idle counts from the last file found, ready or not: a file
                    # that never completes must not keep the run waiting forever
                    last_arrival = max(last_arrival or 0.0, watcher.last_discovery)
                if not finished and reason is None:
                    # after the scan, so a file found in it counts for --idle
                    reason = "replay finished" if a.replay else ending.check(last_arrival)
                    if reason:
                        drain_until = time.time() + a.drain_timeout
                        say(f"stopping: {reason}; finishing pending files")
                        if a.ready_file and rank == 0:
                            # (a test, or a script, can see the drain begin;
                            # a courtesy: a file that cannot take it is no failure)
                            try:
                                with open(a.ready_file, "a") as f:
                                    f.write(f"stopping: {reason}\n")
                            except OSError as e:
                                print(f"inshimtu2: cannot add to {a.ready_file}: {e}",
                                      file=sys.stderr, flush=True)
                now = time.time()            # one deadline decision per pass
                if a.replay and not finished:
                    # replay keeps step order: a step waits while an earlier one
                    # is still incomplete, until the drain gives up on it
                    # a new hand-off of a held file replaces the stale entry (it
                    # keeps that file's policy pick, by path)
                    fresh = {it.path for it in ready}
                    held = sorted([it for it in held if it.path not in fresh] + ready,
                                  key=lambda it: (it.step, it.path))
                    blocked = watcher.waiting_steps()
                    if blocked and now < drain_until:
                        first = min(blocked)
                        ready = [it for it in held if it.step < first]
                        held = [it for it in held if it.step >= first]
                    else:
                        ready, held = held, []
                    # what was held may be gone or rewritten since it was handed
                    # out: it must not take a policy pick from a file that is there
                    released = []
                    for i, it in enumerate(ready):
                        state = "same" if it.path in fresh else _generation(it)
                        if state == "same":
                            released.append(it)
                        elif state == "changed" or os.path.lexists(it.path):
                            # rewritten, or a piece gone while the header is
                            # there: the watcher waits for it again, and that
                            # wait (or the deadline) decides it, once
                            deferred[it.path] = it.step
                            if state != "changed":
                                chosen.discard(it.path)   # incomplete: it takes no pick
                            if now < drain_until:
                                # step order: the later steps wait for it again
                                # (they keep their policy picks, by path)
                                held = sorted(ready[i + 1:] + held, key=lambda h: (h.step, h.path))
                                break
                        else:
                            failed += 1
                            chosen.discard(it.path)
                            print(f"inshimtu2: {it.path} (or a piece) is gone: not processed",
                                  file=sys.stderr, flush=True)
                    ready = released
                # the policy picks each file once: one handed back (a later step
                # of a batch whose earlier step must be found again) keeps its pick
                picked, skip = policy.select([it for it in ready if it.path not in chosen])
                picked = {id(it) for it in picked}
                items = [it for it in ready if it.path in chosen or id(it) in picked]
                chosen.update(it.path for it in items)
                if reason and not finished:
                    left = [p for p in watcher.waiting() if p not in rejected]   # counted already
                    if not left and not held:
                        finished = True
                    elif now >= drain_until:
                        for p in left:
                            print(f"inshimtu2: {os.path.basename(p)} never became complete",
                                  file=sys.stderr, flush=True)
                        failed += len(left)          # not visualized: not a success
                        rejected.update(left)
                        finished = True
                keep = _Needed(items + held) if a.delete and skip else set()
                for it in skip:
                    say(f"skipped step {it.step} ({os.path.basename(it.path)}): policy {a.policy}")
                    if a.delete and "signal" in stop:
                        # stopping: delete nothing more (the policy's choice
                        # assumed the picked step would run)
                        print(f"inshimtu2: not deleting {it.path}: stopped by a signal",
                              file=sys.stderr, flush=True)
                    elif a.delete:
                        # who names which pieces now: only headers there now,
                        # so one republished during this cleanup protects too
                        _delete(it, a.watch, _AnyOf(keep, _NamedByOthers(
                            watcher.piece_owners, set(), it.path, watcher.waiting())))
                skipped += len(skip)
                if finished:
                    account_lost()
                if finished and deferred:
                    # still there but not found again in time (the waiting
                    # files above are counted already)
                    counted = set(watcher.waiting())
                    for p in deferred:
                        if p not in counted:
                            failed += 1
                            print(f"inshimtu2: {os.path.basename(p)} was rewritten and not "
                                  "read again: not processed", file=sys.stderr, flush=True)
                    deferred.clear()
            late = rank == 0 and drain_until is not None and now >= drain_until
            items, finished, late = bcast((items, finished, late))
            needed = _Needed(items + held) if a.delete and rank == 0 else None

            halted = False
            for i, it in enumerate(items):
                chosen.discard(it.path)          # consumed now, unless handed back
                if needed is not None:
                    needed.drop(it)              # now: what items[i + 1:] and held read
                if bcast(rank == 0 and "signal" in stop):
                    # a signal before this step: it and the rest are not run
                    if rank == 0:
                        for rest in items[i:]:
                            print(f"inshimtu2: {os.path.basename(rest.path)} not processed: "
                                  "stopped by a signal", file=sys.stderr, flush=True)
                    failed += len(items) - i
                    halted = True                # the next pass records why and stops
                    break
                state = bcast(_generation(it) if rank == 0 else None)
                if state == "changed":
                    # not the generation that passed the readiness check
                    if rewritten(i, it, "before it was read"):
                        break
                    continue
                if state == "gone":
                    failed += 1
                    if rank == 0:
                        print(f"inshimtu2: {it.path} (or a piece) is gone: not processed",
                              file=sys.stderr, flush=True)
                    continue
                driver.release()                 # the previous step, before reading this one
                t0 = time.time()
                ok, data, blocks = True, None, None
                try:
                    data = read(it.path, rank=rank, size=size)
                    if data is not None and data.IsA("vtkCompositeDataSet"):
                        blocks = blueprint.blocks(data)
                except Exception as e:  # a bad file must not stop the run
                    ok = False
                    print(f"inshimtu2: rank {rank}: cannot read {it.path}: {e}", file=sys.stderr,
                          flush=True)
                composite = blocks is not None
                if composite:
                    got = any(ds is not None for _k, _n, ds in blocks)
                else:
                    got = data is not None
                if comm:
                    ok = comm.allreduce(ok, op=_mpi_op("LAND"))
                    composite = comm.allreduce(composite, op=_mpi_op("LOR"))
                    got = comm.allreduce(got, op=_mpi_op("LOR"))
                if ok and not got:
                    # VTK readers report many bad files only on stderr, with an empty result
                    ok = False
                    if rank == 0:
                        print(f"inshimtu2: no data read from {it.path}", file=sys.stderr, flush=True)
                # a read that overlapped a rewrite (failed or not) does not count
                state = bcast(_generation(it) if rank == 0 else None)
                if state == "changed":
                    if rewritten(i, it, "while it was read"):
                        break
                    continue
                if state == "gone" and ok:
                    ok = False                   # nothing proves which generation was read
                    if rank == 0:
                        print(f"inshimtu2: {it.path} (or a piece) went away while it was read: "
                              "not used", file=sys.stderr, flush=True)
                if not ok:
                    failed += 1
                    continue
                t1 = time.time()
                t = it.time
                if t is None and a.dt is not None:
                    t = it.step * a.dt
                if t is None:
                    t = data_time(data) if data is not None else None
                    if comm:                         # the first rank holding a time wins
                        t = next((x for x in comm.allgather(t) if x is not None), None)
                if t is None:
                    t = float(it.step)
                if not math.isfinite(t):
                    # e.g. a huge --dt: JSON and Catalyst need a number
                    failed += 1
                    if rank == 0:
                        print(f"inshimtu2: step {it.step} ({it.path}): time {t} is not finite: "
                              "not processed", file=sys.stderr, flush=True)
                    continue
                layout = None
                if composite:
                    # every rank must send the same blocks in the same order
                    blocks = blocks or []
                    mine = [(k, n) for k, n, _ in blocks]
                    layout = blueprint.layout(comm.allgather(mine) if comm else [mine])
                try:
                    wrap, execute = driver.execute(
                        it.step, t, blocks if composite else data, composite=composite, layout=layout,
                        agree=((lambda ok: comm.allreduce(ok, op=_mpi_op("LAND")))
                               if comm and size > 1 else None))
                except ExecuteError as e:
                    failed += 1
                    if rank == 0:
                        print(f"inshimtu2: step {it.step} ({it.path}): {e}", file=sys.stderr, flush=True)
                    continue
                t2 = time.time()
                del data, blocks
                t3 = t2
                if a.delete:
                    if comm:
                        comm.Barrier()
                    if rank == 0:
                        # who names which pieces: asked again for each file
                        # (headers may come or change during the cleanup too);
                        # only headers there then, so one under a name this
                        # run deleted is a replacement, and protects too
                        _delete(it, a.watch, _AnyOf(needed, _NamedByOthers(
                            watcher.piece_owners, set(), it.path, watcher.waiting())))
                    t3 = time.time()
                processed += 1
                rec = dict(step=it.step, time=t, file=os.path.basename(it.path), read=t1 - t0,
                           wrap=wrap, execute=execute, delete=t3 - t2)
                if rank == 0:   # first_seen is rank 0's clock: lag means nothing on other nodes
                    rec.update(wait_ready=it.ready_at - it.first_seen, lag=t3 - it.first_seen)
                perf.step(**rec)
                say(f"step {it.step} <- {os.path.basename(it.path)} "
                    f"(read {t1 - t0:.2f} s, catalyst {execute:.2f} s, lag {t3 - it.first_seen:.2f} s)")

            if finished and not halted and not again:
                break
            if not items:
                if rank == 0:
                    # a signal wakes it; a drain does not wait past its deadline
                    wait = a.poll
                    if reason and drain_until is not None:
                        wait = min(wait, max(0.0, drain_until - time.time()))
                    select.select([wake[0]], [], [], wait)
                    try:
                        while os.read(wake[0], 64):
                            pass
                    except BlockingIOError:
                        pass
                else:
                    time.sleep(a.poll)           # (then waits in the broadcast for rank 0)
    except KeyboardInterrupt:
        reason = "interrupted"
        failed += 1
    except Exception as e:
        crashed = True
        reason = f"fatal error: {type(e).__name__}: {e}"
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if wake is not None:
            if wake[2] is not None:
                signal.set_wakeup_fd(wake[2])
            os.close(wake[0])
            os.close(wake[1])
        finalized = False
        try:
            if not (crashed and size > 1):
                # with several ranks, Catalyst's finalize may wait for ranks that
                # are stuck in a collective: main() aborts them all instead
                driver.finalize()
                finalized = True
        finally:
            # also when finalize fails: the counts still describe the run, and
            # "complete" says whether they are the whole of it
            wall = time.time() - t_start
            log_error = perf.close_steps()
            mine = f"{type(log_error).__name__}: {log_error}" if log_error else None
            together = comm is not None and size > 1 and not crashed
            if together:
                # a shutdown every rank reaches: rank 0's summary speaks for
                # all of them (finalize and step log on each). Not after a
                # crash: main() aborts, and a collective could hang
                results = comm.gather((finalized, mine), root=0)
            else:
                results = [(finalized, mine)]
            if rank == 0:
                every = all(f for f, _ in results)
                errors = {str(r if len(results) > 1 else rank): e
                          for r, (_, e) in enumerate(results) if e}
            else:
                every, errors = finalized, ({str(rank): mine} if mine else {})
            try:
                perf.summary(processed=processed, skipped=skipped, failed=failed, wall_s=wall,
                             ended_because=reason, ranks=size, complete=not crashed and every,
                             finalized=every, step_log_error=errors)
            finally:
                if together:
                    # no rank raises its own error (finalize, step log), which
                    # aborts the job, before rank 0 has written the summary
                    comm.Barrier()
            if log_error is not None:
                if crashed:
                    # the error in flight (an agreed CatalystFailed, say) is the
                    # one main() must see; this one is in the summary
                    print(f"inshimtu2: cannot close the step log: {mine}", file=sys.stderr,
                          flush=True)
                else:
                    raise log_error
    say(f"processed {processed}, skipped {skipped}, failed {failed} in {wall:.1f} s")
    failed = bcast(failed)          # rank 0 also counts files never handed out
    return 0 if failed == 0 else 1


def _mpi_op(name):
    from mpi4py import MPI
    return getattr(MPI, name)


if __name__ == "__main__":
    sys.exit(main())
