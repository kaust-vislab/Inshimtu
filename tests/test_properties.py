"""Property tests: random sequences of what a simulation (or anyone) does to
the watched directory, at every point of a real run, and the promises that
must hold whatever the sequence: every input that was there to be found ends
exactly once (processed, skipped by the policy, or reported as failed).

The run is the real one (watcher, schedule), in-process, with Catalyst and
the reader replaced; the world acts before each scan, during each read and
each Catalyst call. Set INSHIMTU_PROPERTY_EXAMPLES for a longer search.
"""
import os
import shutil
import signal
import tempfile
import time

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, event, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from inshimtu2 import cli  # noqa: E402
from inshimtu2.watch import PARALLEL_SUFFIXES, Watcher, file_generation, piece_files  # noqa: E402

EXAMPLES = int(os.environ.get("INSHIMTU_PROPERTY_EXAMPLES", "60"))
XML = '<?xml version="1.0"?>\n<VTKFile type="ImageData"><ImageData></ImageData></VTKFile>\n'
CUT = '<?xml version="1.0"?>\n<VTKFile type="ImageData"><ImageData>'   # not complete
INPUTS = ["s_1.vti", "s_2.vti", "s_3.vti", "h_4.pvti", "h_5.pvti", "h_6.pvti"]
PIECES = ["p_a.vti", "p_b.vti", "sub/p_c.vti"]
# headers that are no input (outside --pattern, or in a subdirectory without
# --recursive), whose pieces must be kept all the same
OTHERS = ["x_9.pvti", "sub/h_8.pvti"]
PATTERN = r"[sh]_(?P<step>\d+)\.p?vti"


def header_text(pieces, complete=True):
    body = ('<?xml version="1.0"?>\n<VTKFile type="PImageData"><PImageData>'
            + "".join(f'<Piece Source="{p}"/>' for p in pieces))
    return body + ("</PImageData></VTKFile>\n" if complete else "")


complete = st.integers(0, 4).map(bool)      # mostly complete files
inputs = st.sampled_from(INPUTS[:3] + PIECES)
common = st.one_of(
    st.tuples(st.just("write"), inputs, complete),
    st.tuples(st.just("replace"), inputs, complete),
    st.tuples(st.just("header"), st.sampled_from(INPUTS[3:] + OTHERS),
              st.lists(st.sampled_from(PIECES), min_size=1, max_size=3, unique=True),
              complete, st.booleans()),
)
rare = st.one_of(
    st.tuples(st.just("remove"), st.sampled_from(INPUTS + PIECES + OTHERS)),
    st.tuples(st.just("link"), st.sampled_from(PIECES), st.sampled_from(PIECES)),
)
# a signal ends the run: rare, so that most runs get somewhere first
actions = st.integers(0, 39).flatmap(
    lambda r: common if r < 30 else rare if r < 39 else st.just(("signal",)))


def _same_step(now, before):
    """Whether an input is still the generation ``before``, as the watcher
    tells them apart: the same file, and each piece the same or gone (old
    output cleaned up, pieces first, is not a new step; a piece put back that
    differs is)."""
    return (now[0] == before[0] and len(now[1]) == len(before[1])
            and all(n is None or n == b for n, b in zip(now[1], before[1])))


class World:
    """The watched directory, what was done to it, and the checks."""

    def __init__(self, root, script):
        # what happens at each point the world may act, drawn in advance: the
        # draws must not depend on timing (how many scans a run makes)
        self.root, self.script, self.budget = root, list(script), len(script)
        self.log = []
        self.acting = True
        # a generation is (serial, value): two files can have the same value
        # (a freed inode reused, same size, same coarse mtime) and still be two
        self.serial = 0
        self.gens = {}           # input path -> its generation now (header and pieces)
        self.uncovered = {}      # input path -> generations written and not yet accounted for
        self.seen = set()        # serials of generations there when a scan ran
        # input path -> its last generation, while it is missing, and whether
        # the run can know it went (missing at a scan): only
        # then is a file there later with the same stat a new one to it
        self.gone = {}
        # input path -> the generation the watcher last handed out, while it
        # holds it as done (a scan that finds it changed finds a new input)
        self.handed = {}
        self.history = {}        # input path -> every generation it had, in order
        # input path -> serial of the last generation there when a scan saw
        # the path empty: those generations went as inputs of their own (a
        # later file's outcome does not account for them; their failure does)
        self.vanish_seen = {}
        self.violations = []
        self.counts = dict(processed=0, skipped=0, failed=0, signal=0, acts=0)
        self.done = os.path.join(root, "..", os.path.basename(root) + ".done")

    def path(self, name):
        return os.path.join(self.root, name)

    # -- the world acting -------------------------------------------------

    def act(self, where):
        if not self.acting:
            return
        if self.budget <= 0:
            self.acting = False
            open(self.done, "w").close()
            return
        self.budget -= 1
        batch = self.script.pop(0) if self.script else []
        self.log.append((where, batch))
        for a in batch:
            self.counts["acts"] += 1
            self.apply(a)
        self.note()

    def apply(self, a):
        op = a[0]
        if op == "signal":
            # only while the run listens (not before it starts, not after)
            if signal.getsignal(signal.SIGTERM) not in (signal.SIG_DFL, signal.SIG_IGN, None):
                self.counts["signal"] += 1
                os.kill(os.getpid(), signal.SIGTERM)
            return
        f = self.path(a[1])
        os.makedirs(os.path.dirname(f), exist_ok=True)
        try:
            if op == "write":
                with open(f, "w") as h:              # in place: same inode
                    h.write(XML if a[2] else CUT)
            elif op == "replace":
                tmp = f + ".tmp"
                with open(tmp, "w") as h:
                    h.write(XML if a[2] else CUT)
                os.replace(tmp, f)
            elif op == "header":
                pieces = [os.path.relpath(self.path(p), os.path.dirname(f)) for p in a[2]]
                tmp = f + ".tmp" if a[4] else f
                with open(tmp, "w") as h:
                    h.write(header_text(pieces, a[3]))
                if tmp != f:
                    os.replace(tmp, f)
            elif op == "remove":
                if os.path.lexists(f):
                    os.remove(f)
            elif op == "link":
                target = self.path(a[2])
                if target != f:
                    tmp = f + ".tmp"
                    os.symlink(os.path.relpath(target, os.path.dirname(f)), tmp)
                    os.replace(tmp, f)
        except OSError:
            pass                                     # (a directory a cleanup removed, say)

    def generation(self, name):
        """An input's generation as the watcher tells them apart: the file's
        and, for a header, its pieces' (None for one missing)."""
        f = self.path(name)
        try:
            gen = file_generation(f)
        except OSError:
            return None
        sig = []
        try:
            pieces = piece_files(f) if f.endswith(PARALLEL_SUFFIXES) else []
        except (OSError, ValueError):            # (not complete yet: its own stat tells)
            pieces = []
        for p in pieces:
            try:
                sig.append(file_generation(p))
            except OSError:
                sig.append(None)
        return (gen, tuple(sig))

    def note(self):
        """Record each input's new generations (written, or a piece changed)."""
        for name in INPUTS:
            f = self.path(name)
            g = self.generation(name)
            now = self.gens.get(f)
            if g is None:
                if now is not None:
                    self.gone[f] = (now, False)
                self.gens[f] = None
            elif now is None and f in self.gone and not self.gone[f][1] \
                    and self.gone[f][0][1] == g:
                # back, looking just the same, and no one saw the gap: the
                # same file as far as anyone can tell (a known limit)
                self.gens[f] = self.gone.pop(f)[0]
            elif f in self.handed and None in g[1] and _same_step(g, self.handed[f][1]):
                # a piece of a step handed out is gone: what the watcher
                # holds is that step still (one between, never scanned, was
                # replaced before anyone could see it)
                self.gens[f] = self.handed[f]
            elif now is None or not _same_step(g, now[1]):
                self.gone.pop(f, None)
                self.serial += 1
                self.gens[f] = (self.serial, g)
                self.uncovered.setdefault(f, []).append(self.gens[f])
                self.history.setdefault(f, []).append(self.gens[f])

    def scanned(self):
        for f, g in self.gens.items():
            if g is not None:
                self.seen.add(g[0])
                if f in self.handed and not _same_step(g[1], self.handed[f][1]):
                    del self.handed[f]       # found changed: a new input
            elif f in self.gone:
                self.gone[f] = (self.gone[f][0], True)
                self.handed.pop(f, None)     # found gone: forgotten
                # (a generation no scan saw was never found: not an input)
                found = [g[0] for g in self.uncovered.get(f, []) if g[0] in self.seen]
                if found:
                    self.vanish_seen.setdefault(f, found[-1])

    def handed_out(self, items):
        for it in items:
            value = self.handed_generation(it)
            same = [g for g in self.history.get(it.path, []) if g[1] == value]
            if same:
                self.handed[it.path] = same[-1]

    # -- accounting -------------------------------------------------------

    def handed_generation(self, it):
        sig = tuple(it.stats.get(p) for p in it.pieces)
        return (it.stats.get(it.path), sig)

    def outcome(self, kind, path, it=None):
        if path is None:
            return
        left = self.uncovered.get(path, [])
        self.counts[kind] += 1
        if it is not None:
            g = self.handed_generation(it)
            at = [i for i, (_n, v) in enumerate(left) if v == g]
            if not at:
                self.violations.append(f"{kind} {path} {g}: not a generation left to account for "
                                       f"(counted twice?)")
                return
            # it, and the generations before it (replaced before they were
            # read); the newest of equal values (a freed inode reused within
            # one mtime tick looks the same as before: it is the later file).
            # Not ones that went before a scan saw the path empty: they are
            # inputs of their own, and need their own failure
            cut = self.vanish_seen.get(path)
            self.uncovered[path] = ([g for g in left[:at[-1] + 1] if g[0] <= cut] if cut else []) \
                + left[at[-1] + 1:]
        else:
            if not left:
                self.violations.append(f"failed {path}: nothing left to account for (counted twice?)")
                return
            cut = self.vanish_seen.pop(path, None)
            # a failure with no hand-off: the generations that went (up to
            # what a scan saw go), or, with none seen to go, all of them
            self.uncovered[path] = [g for g in left if g[0] > cut] if cut else []

    def check_end(self):
        for f, gens in self.uncovered.items():
            missed = [g for g in gens if g[0] in self.seen]
            if missed:
                self.violations.append(f"{f}: {len(missed)} generation(s) found by a scan and never "
                                       "accounted for")

def run_world(script, mode, policy, settle=0.0):
    root = tempfile.mkdtemp(prefix="inshimtu-prop-")
    try:
        w = World(root, script)
        w.act("start")                                    # what is there before the run
        args = ["--watch", root, "--pattern", PATTERN, "--script", __file__,
                "--poll", "0.005", "--drain-timeout", "0.05", "--quiet", "--settle", str(settle)]
        args += ["--replay"] if mode == "replay" else ["--existing", "--done", w.done]
        if policy == "latest":
            args += ["--policy", "latest"]
        elif policy == "every":
            args += ["--policy", "every:2"]

        class World_Watcher(Watcher):
            def scan(self, force=False):
                w.act("before a scan")
                w.scanned()
                items = super().scan(force=force)
                w.handed_out(items)
                return items

            def waiting_steps(self):
                # between the scan and the schedule's decisions (a hand-off
                # replaced or removed right after it)
                w.act("while steps are released")
                return super().waiting_steps()

            def waiting(self):
                # the schedule lists what still waits (at the drain's deadline,
                # say): a hand-off replaced or removed right after the scan
                w.act("while waiting files are listed")
                return super().waiting()

        class Driver:
            implementation_path = None

            def __init__(self, *a, **kw):
                pass

            def execute(self, *a, **kw):
                w.act("during Catalyst")
                return 0.0, 0.0

            def release(self):
                pass

            def finalize(self):
                pass

        def read(path, rank=0, size=1):
            w.act("during the read")
            from test_cli import _FakeData
            return _FakeData()

        class Recorded(cli.Schedule):
            # every outcome is credited where the schedule commits it
            # (_outcome), with the generation it was for when there is one
            def done(self, it):
                self._mine = it
                try:
                    super().done(it)
                finally:
                    self._mine = None

            def failed_step(self, it, why=""):
                # the generation it handed out (a later one, a header whose
                # piece went, say, is a new input to account for), recorded
                # only if the schedule counts it (one the drain counted
                # already, it does not)
                self._mine = it
                try:
                    super().failed_step(it, why)
                finally:
                    self._mine = None

            def _outcome(self, kind, path, why=""):
                mine = getattr(self, "_mine", None)
                if kind == "skipped":
                    self._skipped.append(path)   # (its item: plan() below)
                elif mine is not None and mine.path == path:
                    w.outcome(kind, path, mine)
                else:
                    w.outcome(kind, path)
                super()._outcome(kind, path, why)

            def plan(self, **kw):
                self._skipped = []
                p = super().plan(**kw)
                by_path = {it.path: it for it in p.skip}
                for path in self._skipped:
                    w.outcome("skipped", path, by_path.get(path))
                return p

        before = signal.signal(signal.SIGTERM, signal.SIG_DFL)
        saved = (cli.Watcher, cli.Driver, cli.read, cli.Schedule, cli._comm)
        cli.Watcher, cli.Driver, cli.read, cli.Schedule = World_Watcher, Driver, read, Recorded
        cli._comm = lambda mode: None
        try:
            t0 = time.time()
            cli.main(args)
            assert time.time() - t0 < 60, "the run did not end"
        finally:
            (cli.Watcher, cli.Driver, cli.read, cli.Schedule, cli._comm) = saved
            signal.signal(signal.SIGTERM, before)
        w.check_end()
        return w
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(root + ".done", ignore_errors=True)
        try:
            os.remove(os.path.join(os.path.dirname(root), os.path.basename(root) + ".done"))
        except OSError:
            pass


@settings(max_examples=EXAMPLES, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(script=st.lists(st.lists(actions, max_size=2), min_size=1, max_size=25),
       mode=st.sampled_from(["live", "replay"]), policy=st.sampled_from(["all", "latest", "every"]),
       settle=st.sampled_from([0.0, 0.0, 0.01]))
def test_whatever_happens_to_the_directory_the_promises_hold(script, mode, policy, settle):
    w = run_world(script, mode, policy, settle)
    for what, n in sorted(w.counts.items()):
        event(f"{what}: {'none' if n == 0 else '1' if n == 1 else 'several'}")
    assert not w.violations, "\n".join(w.violations + [f"{a}: {b}" for a, b in w.log])
