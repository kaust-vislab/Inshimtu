"""--delete: removing a step's files once it has been visualized, and putting
back what a stopped run left claimed (README, Deleting).

Every decision to delete a file is made by one pure function, ``verdict``,
from the generation the step handed out and a snapshot (``Seen``) of the file
as it is now: where it is, which generation it is, and who else needs it. The
rest of this module gathers those facts and carries the verdict out. A file
is claimed by a rename, the same verdict is reached again on the claimed file
(with every fact looked at again), and only then is it removed; otherwise it
is put back. Other decisions are pure functions too: whether to remove a
directory a step's pieces left (``dir_verdict``), and what to do with a claim
a stopped run left (``recovery_verdict``).

Only rank 0 deletes. Problems are reported, never raised: under MPI an
exception on rank 0 alone would leave the other ranks waiting.
"""
import os
import re
import stat
import sys
from dataclasses import dataclass

from .watch import COLLECTION_SUFFIXES, PARALLEL_SUFFIXES, UNREADABLE, file_generation

HEADER_SUFFIXES = PARALLEL_SUFFIXES + COLLECTION_SUFFIXES

DELETE, KEEP, GONE = "delete", "keep", "gone"
INPUT, PIECE = "input", "piece"

# a claim: an input's (a step's file or header), or a piece's. A piece's is
# never put back: its header went first, so nothing would read it, and a
# later --pattern that takes its name must not make it an input
CLAIM = re.compile(r"(.+)\.inshimtu-deleting-(piece-)?(\d+)$")


@dataclass(frozen=True)
class Verdict:
    action: str                  # DELETE, KEEP or GONE
    why: str = ""                # for KEEP: the reason, for the message
    quiet: bool = False          # KEEP for an expected reason: nothing to report


@dataclass(frozen=True)
class Seen:
    """A file of a step as it is now: everything a deletion decision rests on."""
    generation: tuple = None     # file_generation() now; None if it is not there
    in_tree: bool = True         # its directory is under the watched one, reached without links
    same_place: bool = True      # its path leads to the same directory with and without links
    moved: bool = False          # its directory is no longer the one at that path
    needed: bool = False         # a step still to run in this pass reads it
    waiting: bool = False        # an input found and not processed yet
    named_by: frozenset = frozenset()   # other headers there now that name it
    unreadable: frozenset = frozenset()  # parts of the tree whose headers cannot be read


def verdict(handed, seen, *, role=INPUT, stopped=None, header_removed=True,
            header_back=False, pieces_same=True):
    """Whether a file of a step may be deleted: DELETE only if it is the
    generation the step handed out (``handed``, None if not known) and nothing
    else needs it. ``role``: the step's own file (INPUT) or a piece its header
    names (PIECE: only once this cleanup removed the header, and while no new
    header has appeared under its name). ``pieces_same``: for the header,
    whether its pieces are still the generations read (a piece rewritten under
    an unchanged header is a new step, found through the header). ``stopped``:
    why --delete has stopped, if it has."""
    if stopped is not None:
        return Verdict(KEEP, f"--delete has stopped ({stopped})", quiet=True)
    if role == PIECE and not header_removed:
        return Verdict(KEEP, "its header was not removed", quiet=True)
    if role == PIECE and header_back:
        return Verdict(KEEP, "a new header appeared under its header's name")
    if seen.needed:
        return Verdict(KEEP, "a step still to run reads it", quiet=True)
    if seen.waiting:
        return Verdict(KEEP, "it is an input not processed yet", quiet=True)
    if seen.named_by:
        return Verdict(KEEP, f"{sorted(seen.named_by)[0]} names it", quiet=True)
    if seen.unreadable:
        return Verdict(KEEP, f"{sorted(seen.unreadable)[0]} cannot be read, and a header there "
                       "may name it")
    if not seen.in_tree:
        return Verdict(KEEP, "not under the watched directory without links")
    if not seen.same_place:
        return Verdict(KEEP, "its path leads elsewhere through a link")
    if seen.moved:
        return Verdict(KEEP, "its directory moved")
    if seen.generation is None:
        return Verdict(GONE)
    if handed is None:
        return Verdict(KEEP, "which generation was read is not known")
    if seen.generation != handed:
        return Verdict(KEEP, "rewritten since it was read")
    if role == INPUT and not pieces_same:
        return Verdict(KEEP, "a piece it names was rewritten since it was read")
    return Verdict(DELETE)


def dir_verdict(recorded, now):
    """Whether to remove a directory a step's pieces left (if it is empty):
    only the very directory they were deleted from (``recorded``: its device
    and inode), not one made again under its name since (``now``: (device,
    inode, is a directory), or None if nothing is there)."""
    return now is not None and now[2] and tuple(now[:2]) == tuple(recorded)


def recovery_verdict(*, role, restore, owner_may_run, takes):
    """What to do with a claim a stopped run left: "leave" (its run may still
    be going: left; with ``restore``, --delete stops), "report" (left for you
    to check), "report-stop" (the same, and --delete stops: a newer file
    deleted under its name would let a later run put this older one back),
    or "restore" (put back if the name is free, else set aside).
    ``restore``: this run deletes (--delete); ``takes``: --pattern takes the
    name (and --recursive its directory)."""
    if owner_may_run:
        return "leave"
    if role == PIECE or not restore:
        return "report"
    if not takes:
        return "report-stop"
    return "restore"


# -- stopping -------------------------------------------------------------

# why --delete has stopped for the rest of this run, if it has: a claim name
# that could not be retired. While that name exists, the file it holds must
# not be deleted under its own name, or a later run would find the name free
# and put an older (or already processed) generation back as new
stopped = None


def reset():
    global stopped
    stopped = None


def stop(why):
    global stopped
    if stopped is None:
        stopped = why
        _say(f"--delete stops for the rest of this run: {why}")


def _say(msg):
    print(f"inshimtu2: {msg}", file=sys.stderr, flush=True)


# -- directories ----------------------------------------------------------

def open_dir_in(root, d):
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


class DirMoved(PermissionError):
    """A pinned directory is no longer the one at its path under the watched
    directory (never "the file is gone": nothing is known about the file)."""


class At:
    """A directory to work in: names are relative to its descriptor (from
    ``open_dir_in``), or plain paths when there is none."""

    def __init__(self, fd=None, shown="", root=None):
        self.fd, self.shown, self.root = fd, shown, root

    def show(self, name):
        return os.path.join(self.shown, name)

    def check(self):
        """Raise DirMoved unless the directory is still the one at its path
        under ``root``: one moved out of the tree keeps its descriptor, and
        nothing is changed there. (Checked just before each change: a move in
        between is left to the trust README Deleting describes.)"""
        if self.fd is None or self.root is None:
            return
        try:
            now = open_dir_in(self.root, self.shown)
        except OSError as e:
            raise DirMoved(1, f"no longer reachable under {self.root} ({e})", self.shown) from e
        try:
            a, b = os.fstat(now), os.fstat(self.fd)
        finally:
            os.close(now)
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
            raise DirMoved(1, f"no longer that directory under {self.root}", self.shown)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


HERE = At()


def _pin(root, d):
    """``d`` as an At under ``root`` (plain paths without a root)."""
    if root is None:
        return At()
    return At(open_dir_in(root, d), d, root)


# -- the one place files are removed --------------------------------------

def _unlink(at, name):
    os.remove(name, dir_fd=at.fd)


def _rmdir(at, name):
    os.rmdir(name, dir_fd=at.fd)


# -- what needs a file ----------------------------------------------------

class Needed:
    """The real paths that steps still to run read (their files and pieces),
    counted, so that taking one step out is cheap: a file stays while any
    step needs it."""

    def __init__(self, items=()):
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


class Keep:
    """Who else needs a file, by its real path: steps still to run in this
    pass (``needed``), inputs found but not processed yet (``waiting``), and
    other headers there now that name it (``owners``: the inventory
    {real path: headers}, or a function giving it, asked for each file, so a
    header written during the cleanup counts too). ``header``: the step's own
    header (it names its own pieces). ``unseen(path)``: whether a file is an
    input no scan has found yet (one that came after the scan listed the
    directory): kept for the next scan, as one waiting."""

    def __init__(self, needed=(), waiting=(), owners=None, header=None, unseen=None,
                 own=()):
        self.needed = needed
        self.waiting = {os.path.realpath(p) for p in waiting}
        self.owners, self.header, self.unseen = owners, header, unseen
        # the step's own headers: its header, and headers among its pieces
        # (a .vtm's .pvti): they name the step's own pieces
        self._own = {os.path.realpath(h) for h in [header, *own]
                     if h is not None and h.endswith(HEADER_SUFFIXES)}
        self._header_real = os.path.realpath(header) if header is not None else None
        self._fresh = True                   # the first look of this cleanup

    def facts(self, real, path=None):
        """(needed, waiting, named_by, unreadable) for the file at ``real``
        (``path``: its name as the step gives it)."""
        owners = self.owners
        if callable(owners):
            # where names through links lead: looked up again when a cleanup
            # starts (the tree's own changes are seen at every call)
            owners, self._fresh = owners(fresh=self._fresh), False
        owners = owners or {}
        named = frozenset(h for h in owners.get(real, ())
                          if h != self.header and os.path.realpath(h) not in self._own)
        # a part of the tree that could not be read may hold a header naming
        # anything: nothing is deleted while it is so
        # (a piece: the step's header is handed out, and one replacing it is
        # told by its generation)
        waiting = real in self.waiting or bool(
            self.unseen is not None and path is not None
            and os.path.realpath(path) != self._header_real and self.unseen(path))
        return (real in self.needed, waiting, named, frozenset(owners.get(UNREADABLE, ())))


# -- looking at a file ----------------------------------------------------

def _seen(f, name, at, keep, real, moved=False):
    """The snapshot of a file of a step: ``name`` in ``at`` (the file, or its
    claim), whose plain path is ``f`` and real path ``real``."""
    needed, waiting, named, unreadable = (keep.facts(real, f) if keep is not None else
                                          (False, False, frozenset(), frozenset()))
    d = os.path.dirname(os.path.abspath(f))
    try:
        same = os.path.realpath(os.path.dirname(f) or ".") == os.path.realpath(d)
    except OSError:
        same = False
    try:
        gen = file_generation(name, dir_fd=at.fd)
    except FileNotFoundError:
        try:
            os.lstat(name, dir_fd=at.fd)     # a link whose target is not there:
            gen = ()                         # there, but not the file handed out
        except FileNotFoundError:
            gen = None
        except OSError:
            gen = ()
    except OSError:
        gen = ()                             # there, but cannot tell which: never deleted
    if not moved:
        try:
            at.check()
        except DirMoved:
            moved = True
    return Seen(generation=gen, same_place=same, moved=moved, needed=needed, waiting=waiting,
                named_by=named, unreadable=unreadable)


# -- deleting -------------------------------------------------------------

def delete(item, root=None, keep=None):
    """Delete a step's file, then the pieces it names, then the piece
    directories they left empty; under ``root`` (the watched directory) only.
    Each file by ``verdict``. The header goes first, and the pieces only once
    this cleanup has removed it: a header replaced meanwhile may name the same
    pieces, and a cleanup that is interrupted leaves pieces no header names
    rather than a header without its pieces. Returns whether the step's own
    file was removed."""
    if stopped is not None:
        _say(f"not deleting {item.path}: --delete has stopped ({stopped})")
        return False
    if delete_file(item, item.path, root, keep, role=INPUT) != DELETE:
        return False
    # directory -> ((device, inode), an fd open on it) a piece left: open
    # until the decision, so a directory made anew there cannot have its inode
    emptied = {}
    try:
        for f in item.pieces:
            header_back = os.path.lexists(item.path)
            if stopped is not None or header_back:
                why = (f"--delete has stopped ({stopped})" if stopped is not None else
                       f"a new {os.path.basename(item.path)} appeared")
                _say(f"not deleting the rest of {item.path}'s pieces: {why}")
                break
            delete_file(item, f, root, keep, role=PIECE, emptied=emptied)
        base = os.path.dirname(os.path.abspath(item.path))
        for d in sorted(set(emptied) - {base}, key=len, reverse=True):
            _remove_dir(d, emptied[d][0], root)
    finally:
        for _ident, fd in emptied.values():
            if fd is not None:
                os.close(fd)
    return True


def _remove_dir(d, recorded, root):
    try:
        at = _pin(root, os.path.dirname(d))
    except OSError:
        return
    try:
        name = os.path.basename(d) if at.fd is not None else d
        try:
            st = os.stat(name, dir_fd=at.fd, follow_symlinks=False)
            now = (st.st_dev, st.st_ino, stat.S_ISDIR(st.st_mode))
        except FileNotFoundError:
            now = None
        if dir_verdict(recorded, now):
            at.check()
            _rmdir(at, name)                 # only if empty
    except OSError:
        pass
    finally:
        at.close()


def _pieces_same(item):
    for f in item.pieces:
        if f in item.stats:
            try:
                if file_generation(f) != item.stats[f]:
                    return False
            except OSError:
                pass                         # gone: nothing to find under the header
    return True


def delete_file(item, f, root, keep, role=INPUT, emptied=None, at=None):
    """Delete one file of a step if ``verdict`` allows, before and after it is
    claimed. Returns DELETE (removed by this call), KEEP or GONE. ``at``: its
    directory, pinned already (else pinned here, from ``root``)."""
    real = os.path.realpath(f)
    d, name = os.path.split(os.path.abspath(f))
    if root is None and at is None:
        name = f
    mine = at is None
    try:
        if mine:
            at = _pin(root, d)
    except FileNotFoundError:
        return GONE                          # its directory is gone, and it with it
    except OSError as e:
        v = verdict(item.stats.get(f), Seen(in_tree=False, generation=()), role=role,
                    stopped=stopped)
        if not v.quiet:
            _say(f"not deleting {f}: {v.why} ({e})")
        return KEEP
    try:
        def judge(on, moved=False):
            seen = _seen(f, on, at, keep, real, moved=moved)
            # a header put back under the step's own name names its pieces
            # too (the owners leave that name out): looked at every time
            return verdict(item.stats.get(f), seen, role=role, stopped=stopped,
                           header_back=role == PIECE and os.path.lexists(item.path),
                           pieces_same=_pieces_same(item) if role == INPUT else True)
        v = judge(name)
        if v.action != DELETE:
            if v.action == KEEP and not v.quiet:
                _say(f"not deleting {at.show(name) if root else f}: {v.why}")
            return v.action
        claim = f"{name}.inshimtu-deleting-{'piece-' if role == PIECE else ''}{os.getpid()}"
        try:
            _take(name, claim, at)
        except FileNotFoundError:
            return GONE
        except FileExistsError:
            _say(f"not deleting {at.show(name)}: {at.show(claim)} (an earlier run's) is in the way")
            return KEEP
        except OSError as e:
            _say(f"cannot delete {f}: {e}")
            return KEEP
        # the same decision on the claimed file, every fact looked at again
        # (a rename keeps inode, size and mtime)
        v = judge(claim)
        if v.action == DELETE:
            try:
                at.check()
                _unlink(at, claim)
            except FileNotFoundError:
                pass
            except DirMoved:
                v = judge(claim, moved=True)
            except OSError as e:
                # visualized, but left under the claim name: deleting more
                # could let a later run put an older generation back
                stop(f"cannot remove {at.show(claim)} ({e}): it is left under that name")
                return KEEP
            else:
                _note_left(emptied, d, at)
                return DELETE
        if v.action == GONE:
            return GONE                      # the claim itself went: nothing to put back
        if not v.quiet:
            _say(f"not deleting {at.show(name)}: {v.why}")
        if _restore(claim, name, at) == "taken":
            # an even newer file has the name; the claimed one was never read
            # either: kept for you to look at, under a name no run restores
            _say(f"{at.show(_set_aside(claim, name, at))} holds a generation of {at.show(name)} "
                 "that was not read (a newer one has the name): left for you to check")
        return KEEP
    finally:
        if mine:
            at.close()


def _note_left(emptied, d, at):
    """Record the identity of the directory a file was just removed from, and
    keep it open (its inode stays allocated: no new directory gets it)."""
    if emptied is None or d in emptied:
        return
    try:
        if at.fd is not None:
            fd = os.dup(at.fd)
            st = os.fstat(fd)
        else:
            fd, st = None, os.stat(d)
    except OSError:
        return
    emptied[d] = ((st.st_dev, st.st_ino), fd)


# -- claims ---------------------------------------------------------------

def _take(f, claim, at=HERE):
    """Rename ``f`` to ``claim``, never over a file already named ``claim``
    (an earlier run's claim, one whose process had this pid: it may hold the
    only copy of a generation). FileNotFoundError if ``f`` is gone;
    FileExistsError if the claim name is taken."""
    at.check()                               # DirMoved: nothing is done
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


def _set_aside(claim, f, at=HERE):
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
            _unlink(at, claim)
        return aside
    except OSError as e:
        stop(f"cannot rename {at.show(claim)} to show it was not read ({e})")
        return claim


def _restore(claim, f, at=HERE):
    """Put ``claim`` back under ``f``, never replacing a file there (one the
    simulation published meanwhile). Returns "restored"; "taken" if a file has
    the name; or "left" where the file system can do neither safely, or the
    directory is no longer the one under the watched directory, with the claim
    left under its name and reported (it may be the only copy). "left" stops
    --delete for the run (see ``stop``)."""
    try:
        at.check()
    except OSError as e:
        stop(f"{at.show(claim)} left under that name: its directory moved ({e})")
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
            _unlink(at, claim)
        except FileNotFoundError:
            pass
        except OSError as e:
            # the file is back under its name, and still under the claim name
            stop(f"put {at.show(f)} back, but cannot remove {at.show(claim)} ({e})")
        return "restored"
    try:
        _rename_noreplace(claim, f, at.fd)
        return "restored"
    except FileExistsError:
        return "taken"
    except OSError as e:
        stop(f"cannot put {at.show(claim)} back as {at.show(f)} without risking a newer file "
             f"({e}); it is left under that name")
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


def recover_claims(root, restore=True, takes=None):
    """Claims an earlier run left (``*.inshimtu-deleting-[piece-]PID``),
    stopped before it finished with them, anywhere under ``root`` (deleting
    follows pieces into subdirectories), each as ``recovery_verdict`` says.
    ``restore``: this run deletes (--delete); ``takes(dir, name)``: the files
    the watch processes. Called before this process claims anything, so a
    claim with its own pid is an earlier process's (pids are reused)."""
    for d, _dirs, names in os.walk(root):
        for name in names:
            m = CLAIM.fullmatch(name)
            if not m:
                continue
            claim = os.path.join(d, name)
            if os.path.isdir(claim) and not os.path.islink(claim):
                continue                     # only files are ever claimed
            pid = int(m.group(3))
            role = PIECE if m.group(2) else INPUT
            what = recovery_verdict(
                role=role, restore=restore,
                owner_may_run=pid != os.getpid() and _maybe_inshimtu(pid),
                takes=takes is None or takes(d, m.group(1)))
            f = os.path.join(d, m.group(1))
            if what == "leave":
                _say(f"{claim} belongs to process {pid}, which may still be running: left as it is")
                if restore:
                    # unresolved: deleting the file under its name could let a
                    # later run put this older generation back as new
                    stop(f"{claim} was left as it is")
                continue
            if what == "report":
                if role == PIECE:
                    _say(f"{claim} is a piece a run that was stopped was deleting (its header "
                         "was deleted first): left for you to check")
                else:
                    _say(f"{claim} was left by a run that was stopped while deleting; rename it "
                         f"back to {os.path.basename(f)}, or run with --delete to have it put back")
                continue
            if what == "report-stop":
                _say(f"{claim} was left by a run that was stopped while deleting (not a file "
                     "--pattern takes): left for you to check")
                stop(f"{claim} was left as it is")
                continue
            # from the watched directory, without following links: a directory
            # swapped for a link since the walk cannot send this elsewhere
            try:
                at = At(open_dir_in(root, d), d, root)
            except OSError as e:
                _say(f"{claim} left as it is: its directory is not under {root} without links ({e})")
                stop(f"{claim} was left as it is")
                continue
            try:
                outcome = _restore(name, m.group(1), at)
                if outcome == "restored":
                    _say(f"put back {f}, left claimed by a run that was stopped (if this run "
                         "stops before processing it, replay it or use --existing)")
                elif outcome == "taken":
                    # kept, under a name no later run restores (once the newer
                    # file is processed and deleted, this older one must not
                    # come back as if new)
                    _say(f"{at.show(_set_aside(name, m.group(1), at))} was left by a run that was "
                         f"stopped, and {f} has been written since: left for you to check")
            finally:
                at.close()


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
