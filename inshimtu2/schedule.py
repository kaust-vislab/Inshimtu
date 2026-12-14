"""What to run, and the count of what happened to each input (rank 0).

``Schedule`` holds the run's bookkeeping: steps held back for step order in
replay, the policy's picks, files to find again, the drain and its deadline.
It makes every decision from what it is told (scan results, whether a file is
still the generation handed out, the time); it reads no files itself, so the
same decisions can be driven, and checked, without a directory.

Every input ends exactly once, as one ``outcome``: "processed", "skipped" (by
the policy) or "failed" (never complete, gone, rewritten too late, stopped by
a signal, or not readable). A path whose outcome has been given is a new
input if a file appears under its name later.
"""
import os
import sys
from dataclasses import dataclass, field


class Policy:
    def __init__(self, name, every):
        self.name, self.every, self.count = name, every, 0

    @property
    def picks(self):
        """Whether it may skip a file (else it runs them all)."""
        return self.name == "latest" or self.every > 1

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


@dataclass
class Plan:
    """One pass's decisions."""
    items: list = field(default_factory=list)     # to run now, in order
    skip: list = field(default_factory=list)      # skipped by the policy
    finished: bool = False                         # nothing more will be run after these
    drain_started: str = None                      # why the run is stopping, if that began now


def _name(path):
    return os.path.basename(path)


class Schedule:
    """Rank 0's decisions and counts. ``replay``: keep step order, holding a
    step while an earlier one is incomplete. ``policy``: a Policy.
    ``drain_timeout``: how long to wait for incomplete files once the run is
    stopping. ``report(msg)``: where messages go."""

    def __init__(self, *, replay, policy, drain_timeout, report=None, record=False):
        self.replay, self.policy, self.drain_timeout = replay, policy, drain_timeout
        self.report = report or (lambda m: print(f"inshimtu2: {m}", file=sys.stderr, flush=True))
        self.held = []           # replay: ready steps waiting for an earlier one
        self.chosen = set()      # paths the policy picked, not yet consumed: picked once
        self.deferred = {}       # rewritten paths, until handed out again -> discovery number
        # counted as failed (rewritten after the deadline, never complete,
        # stopped): not read again, and not counted again
        self.rejected = set()
        self.reason = None       # why the run is stopping
        self.drain_until = None
        self.signalled = False
        self.last_arrival = None
        # (kind, path, why), one per input: kept only when asked (tests), as
        # a watch may run for a long time
        self.outcomes = [] if record else None
        self.late = False        # the drain's deadline has passed (as of the last pass)
        # one input, one outcome. The watcher numbers each discovery (a
        # rewrite is found anew). A failure counted for a path covers the
        # generation it is for and those of it found since, up to the one
        # there now (a held step and its newer generation are one input); a
        # failed hand-off covers its own generation only; a failure for a
        # generation covered already is not counted again. Needs the
        # watcher's numbers (``discoveries``: found_no(), vanished_found);
        # without them, or for a discovery not numbered (0), every failure counts.
        self.discoveries = None
        self.counted_upto = {}   # path -> the discovery number a failure covers up to
        self.counted_handoffs = {}   # path -> discovery numbers of failed hand-offs
        self.processed = self.skipped = self.failed = 0

    # -- outcomes ---------------------------------------------------------

    def _outcome(self, kind, path, why=""):
        if self.outcomes is not None:
            self.outcomes.append((kind, path, why))
        if kind == "processed":
            self.processed += 1
        elif kind == "skipped":
            self.skipped += 1
        else:
            self.failed += 1
            if why:
                self.report(why)

    def _fail(self, path, why, found=None):
        """Count a failure for the generation ``found`` (its discovery number;
        None: the one at ``path`` now) and those of the path found since,
        unless one counted already covers it. Returns whether it counted."""
        if self.discoveries is not None:
            now_there = self._found(path)
            if found is None:
                found = now_there
            if found and found <= self.counted_upto.get(path, 0):
                return False
            if found or now_there:
                self.counted_upto[path] = max(found, now_there, self.counted_upto.get(path, 0))
        self._outcome("failed", path, why)
        return True

    def _found(self, path):
        return self.discoveries.found_no(path) if self.discoveries is not None else None

    def done(self, it):
        """Step ``it`` was visualized."""
        self._outcome("processed", it.path)

    def failed_step(self, it, why=""):
        """Step ``it`` was handed out and could not be visualized: a failure for
        that generation only (one found since stays its own input)."""
        if self.discoveries is not None and it.found:
            if (it.found <= self.counted_upto.get(it.path, 0)
                    or it.found in self.counted_handoffs.get(it.path, ())):
                return                       # counted already (the deadline, say)
            self.counted_handoffs.setdefault(it.path, set()).add(it.found)
        self._outcome("failed", it.path, why)

    def failed_other(self, why):
        """A failure with no input of its own (an interrupted run)."""
        self._outcome("failed", None, why)

    # -- the pass ---------------------------------------------------------

    def lost(self, vanished, exists):
        """Files found, or rewritten, that disappeared before they were read
        (``vanished``: the watcher's; ``exists(path)``): never visualized,
        each a failure, once."""
        lost = set(vanished)
        lost.update(p for p in self.deferred if not exists(p))
        lost -= self.rejected                # counted already
        # replay: a hand-off still held under the name is the same loss (its
        # replacement came and went); a later file there is a new arrival
        self.held = [h for h in self.held if h.path not in lost]
        known = self.discoveries.vanished_found if self.discoveries is not None else {}
        for p in sorted(lost):
            # the discovery that went: the hand-off's, if it was deferred
            found = self.deferred.pop(p, None) or known.get(p, 0)
            known.pop(p, None)
            self.chosen.discard(p)           # a later file under the name is a new pick
            self._fail(p, f"{_name(p)} disappeared before it was read: not processed", found)

    def plan(self, *, now, signal, scan, waiting, waiting_steps, last_discovery, ending,
             generation, exists, vanished):
        """One pass. ``now()``: the time. ``signal``: the signal that asked
        the run to stop, if one has. ``scan()``: the files ready now (Items).
        ``waiting()``: paths found and not complete; ``waiting_steps()``: their
        steps. ``last_discovery``: when a file was last found (after the scan).
        ``ending(last_arrival)``: why the run should stop, if it should.
        ``generation(item)``: "same", "changed" or "gone" (``exists(path)``).
        ``vanished()``: files found and never handed out that are gone."""
        p = Plan()
        self.lost(vanished(), exists)
        if signal and not self.signalled:
            # a scheduler's SIGTERM leaves little time: finish the step in
            # hand only, even during a drain the done file started
            self.signalled = True
            self.reason = f"signal {signal}" + (f" (after {self.reason})" if self.reason else "")
            p.drain_started = self.reason
            # a path both held and waiting (a newer generation of a held
            # step) is one input: counted once
            left = [q for q in dict.fromkeys(waiting() + [it.path for it in self.held])
                    if q not in self.rejected]
            self.rejected.update(left)
            for q in left:
                self._fail(q, f"{_name(q)} not processed: stopped by a signal")
            self.held = []
            p.finished = True
        scanned_at = now()
        ready = [] if p.finished else scan()
        if self.reason is not None and self.drain_until is not None and ready:
            # a hand-off first seen complete after the deadline is too late (a
            # new generation of a held step too: the held one, replaced, is
            # not run; this counts for it). One complete before it is not,
            # though a long batch kept the scan that hands it out until after
            # the deadline: the drain waits for files still being written,
            # not for Catalyst
            late = [it for it in ready if it.path not in self.rejected
                    and _complete_at(it, scanned_at) >= self.drain_until]
            for it in late:
                self.rejected.add(it.path)
                self._fail(it.path, f"{_name(it.path)} became complete after the drain's deadline: "
                           "not processed", it.found)
            self.held = [it for it in self.held if it.path not in self.rejected]
        ready = [it for it in ready if it.path not in self.rejected]
        found = last_discovery()
        if found is None and any(not getattr(it, "at_start", False) for it in ready):
            # (no discovery time from the watcher: the hand-off is the
            # arrival; a file there when the watch started, --existing, did
            # not arrive)
            self.last_arrival = now()
        for it in ready:
            self.deferred.pop(it.path, None)
        if found is not None:
            # idle counts from the last file found, ready or not (not from
            # its hand-off, which settling delays): a file that never
            # completes must not keep the run waiting forever
            self.last_arrival = max(self.last_arrival or 0.0, found)
        if not p.finished and self.reason is None:
            # after the scan, so a file found in it counts for --idle
            self.reason = "replay finished" if self.replay else ending(self.last_arrival)
            if self.reason:
                self.drain_until = now() + self.drain_timeout
                p.drain_started = self.reason
        t = now()                            # one deadline decision per pass
        if self.replay and not p.finished:
            ready = self._release(ready, waiting_steps(), t, generation, exists)
        # the policy picks each file once: one handed back (a later step of a
        # batch whose earlier step must be found again) keeps its pick. It
        # picks among the files still there as handed out: "latest" must not
        # skip step 1 for a step 2 that is gone already
        fresh = [it for it in ready if it.path not in self.chosen]
        if self.policy.picks and not (self.replay and not p.finished):
            # (replay: _release has just checked every file, and one rewritten
            # holds the later steps; a second check here would defer it and
            # let a later step take its pick)
            fresh = self._still_there(fresh, generation)
            ready = [it for it in ready if it.path in self.chosen] + fresh
            ready.sort(key=lambda it: (it.step, it.path))
        picked, p.skip = self.policy.select(fresh)
        picked = {id(it) for it in picked}
        p.items = [it for it in ready if it.path in self.chosen or id(it) in picked]
        self.chosen.update(it.path for it in p.items)
        for it in p.skip:
            self._outcome("skipped", it.path)
        if self.reason and not p.finished:
            left = [q for q in waiting() if q not in self.rejected]
            # (a rewritten file, deferred, is found again: the drain waits
            # for it as for one still being written)
            if not left and not self.held and not self.deferred:
                p.finished = True
            elif t >= self.drain_until:
                self.rejected.update(left)
                for q in left:
                    self._fail(q, f"{_name(q)} never became complete")
                # one outcome per input: a path counted here (a generation
                # handed out this pass, rewritten since and still being
                # written) is not also run
                p.items = [it for it in p.items if it.path not in self.rejected]
                self.chosen.difference_update(left)
                p.finished = True
        if p.finished:
            self.lost(vanished(), exists)
            # still there but not found again in time: each counted here
            # unless it has its outcome already (a path waiting now but not
            # rejected above has none: it is counted here too)
            for q, found in list(self.deferred.items()):
                if q not in self.rejected:
                    self.rejected.add(q)
                    self._fail(q, f"{_name(q)} was rewritten and not read again: not processed",
                               found or 0)
            self.deferred.clear()
        self.late = self.drain_until is not None and t >= self.drain_until
        return p

    def _still_there(self, items, generation):
        """``items`` that are still the generation handed out; one rewritten
        is found again (deferred), one gone fails now."""
        out = []
        for it in items:
            state = generation(it)
            if state == "same":
                out.append(it)
            elif state == "changed":
                self.deferred[it.path] = it.found
            else:
                self._fail(it.path, f"{it.path} (or a piece) is gone: not processed", it.found)
        return out

    def _release(self, ready, blocked, t, generation, exists):
        """Replay keeps step order: a step waits while an earlier one is still
        incomplete, until the drain gives up on it."""
        # a new hand-off of a held file replaces the stale entry (it keeps
        # that file's policy pick, by path)
        fresh = {it.path for it in ready}
        held = sorted([it for it in self.held if it.path not in fresh] + ready,
                      key=lambda it: (it.step, it.path))
        if blocked and (self.drain_until is None or t < self.drain_until):
            first = min(blocked)
            out = [it for it in held if it.step < first]
            self.held = [it for it in held if it.step >= first]
        else:
            out, self.held = held, []
        # what was held may be gone or rewritten since it was handed out: it
        # must not take a policy pick from a file that is there
        released = []
        for i, it in enumerate(out):
            # a fresh hand-off too: one rewritten since the scan holds the
            # steps after it, before the policy picks among them
            state = generation(it)
            if state == "same":
                released.append(it)
            elif state == "changed":
                # rewritten: the watcher finds the new generation, and that
                # wait (or the deadline) decides it, once
                self.deferred[it.path] = it.found
                if self.drain_until is None or t < self.drain_until:
                    # step order: the later steps wait for it again (they keep
                    # their policy picks, by path)
                    self.held = sorted(out[i + 1:] + self.held, key=lambda h: (h.step, h.path))
                    break
            else:
                self.chosen.discard(it.path)
                self._fail(it.path, f"{it.path} (or a piece) is gone: not processed", it.found)
        return released

    # -- events during a batch ---------------------------------------------

    def consumed(self, it):
        self.chosen.discard(it.path)         # consumed now, unless handed back

    def halted(self, rest):
        """A signal before step ``rest[0]``: it and the rest are not run."""
        for it in rest:
            self.chosen.discard(it.path)
            self.rejected.add(it.path)       # a newer file there: counted already
            self._fail(it.path, f"{_name(it.path)} not processed: stopped by a signal", it.found)

    def rewritten(self, rest, late, when):
        """Step ``rest[0]`` changed since it passed the readiness check: not
        run now, and its new generation is found again, unless the drain's
        deadline has passed (then it fails). In replay the steps after it in
        this batch (``rest[1:]``) wait for it, to keep step order. Returns
        whether the batch stops here."""
        it = rest[0]
        if late:
            self.rejected.add(it.path)
            self._fail(it.path, f"{_name(it.path)} was rewritten {when}, after the drain "
                       "deadline: not processed", it.found)
            return False
        self.chosen.add(it.path)             # its new generation keeps the policy's pick
        self.deferred[it.path] = it.found
        if self.replay:
            self.held = sorted(list(rest[1:]) + self.held, key=lambda x: (x.step, x.path))
            return True
        return False


def _complete_at(it, scanned_at):
    """When ``it`` was first seen complete; not known: when it was found
    ready; not known either: the scan that found it."""
    return getattr(it, "complete_at", 0.0) or getattr(it, "ready_at", 0.0) or scanned_at
