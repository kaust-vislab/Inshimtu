"""Many random histories of a directory, against what a run promises.

The file system and the clock are made up: no time passes, and each history can be had again by its number.
What looks at the files, waits, numbers and processes is the program's own."""
import errno
import itertools
import os
import random
import re
from types import SimpleNamespace

import pytest

from inshimtu2 import cli, watch
from inshimtu2.follow import follow
from inshimtu2.marker import Signals, Template

D = "/sim"
FILES = {f"{D}/s_1.vti": [], f"{D}/s_2.txt": [], f"{D}/s_12.txt": [], f"{D}/x.txt": [], f"{D}/y.vti": [],
         f"{D}/s_7.pvti": [f"{D}/p_0", f"{D}/p_1"]}          # path -> its pieces
PATTERN = re.compile(r"s_(\d+)\.[a-z]*|[xy]\.[a-z]*")
SECOND = 10**9


class Simulation:
    """The files, and what will be done to them: it happens as the time goes on."""

    def __init__(self, seed, *, markers=False, coarse=False, fails=False, goes_on=False):
        self.random = r = random.Random(seed)
        self.now, self.by, self.coarse, self.fails = 1000.0, None, coarse, False
        self.files = {}                       # path -> [ino, size, mtime, ctime, whether whole, number of the writing]
        self.count, self.ran = 0, []
        self.markers = markers
        self.ends = [".ok"] if seed % 2 == 0 else [".ok", ".ok1", ".ok2"]      # (Template: one marker for a file)
        self.settle, self.poll = r.choice((1, 1, 3)), r.choice((0.1, 0.4, 1))
        self.marked, self.looked = [], 0      # (the writing, when) of each first marker; the last look
        self.todo = []
        for path in r.sample(sorted(FILES), r.randint(1, len(FILES))):
            if r.random() < 0.3:              # there at the start
                self.now = 990.0
                for part in (path, *FILES[path]):
                    self._write(part, whole=True)
                self.now = 1000.0
            self._plan(path, r.randint(1, 4))
        self.todo.sort(key=lambda e: e[0])
        end = max(t for t, *_ in self.todo)
        self.stop_at = r.uniform(1001, end) if goes_on else end + r.choice((0, 0, 0.5, 20))
        self.at_start = {p: list(s) for p, s in self.files.items()}
        self.given = [p for p in FILES if p in self.files and r.random() < 0.3]
        self.runs = False                     # (nothing happens, or fails, while the Watch is made)
        self.fail_later = fails

    def _plan(self, path, writings):
        r, t = self.random, 1000 + r_after(self.random)
        for _ in range(writings):
            how = r.random()
            parts = [path, *FILES[path]]
            r.shuffle(parts)
            # (without markers, a pause is shorter than --settle)
            pause = 5 if self.markers else 0.9 * self.settle
            if how < 0.6:                     # written in place, in several goes
                for part in parts:
                    self.todo.append((t, self._write, part, False))
                    for _ in range(r.randint(0, 3)):
                        t += r.uniform(0, pause)
                        self.todo.append((t, self._write, part, False))
                    self.todo.append((t, self._write, part, True))
                    t += r.uniform(0, pause)
            elif how < 0.75:                  # replaced at once
                for part in parts:
                    self.todo.append((t, self._replace, part))
            elif how < 0.9:                   # touched, or new access rights
                # (new rights show no time: a late signal of the writing before may then count, for the same content)
                self.todo.append((t, self._touch, r.choice(parts), r.random() < 0.5 and len(self.ends) == 1))
            else:
                self.todo.append((t, self._delete, path))
                t += r_after(r)
                continue
            if self.markers:
                ends = r.sample(self.ends, r.randint(1, len(self.ends)))
                for n, end in enumerate(ends):               # (more than one signal for a writing)
                    t += r.choice((0, r.uniform(0, 5)))
                    self.todo.append((t, self._mark, path, end, n == 0))
            t += 2.5 + r_after(r)             # (more than CLOCKS, also with whole seconds)

    def _time(self):
        return int(self.now) * SECOND if self.coarse else int(self.now * 1000) * 10**6 + 1

    def _write(self, path, whole):
        self.count += 1
        ino = self.files[path][0] if path in self.files else self.count
        self.files[path] = [ino, self.random.randint(0, 2), self._time(), self._time(), whole, self.count]

    def _replace(self, path):
        self.files.pop(path, None)
        self._write(path, True)

    def _touch(self, path, rights):
        if path in self.files:
            self.files[path][3] = self._time()
            if not rights:
                self.files[path][2] = self._time()

    def _delete(self, path):
        self.files.pop(path, None)

    def _mark(self, path, end, first):
        if path in self.files:
            if first and all(p in self.files for p in FILES[path]):
                self.marked.append((writing(self.state(path)), self.now))
            self._write(path + end, True)

    def sleep(self, seconds):
        end = self.now + seconds * self.runs
        while self.todo and self.todo[0][0] <= end:
            self.now, do, *how = self.todo.pop(0)
            do(*how)
        self.now = end

    def clock(self):
        return self.now

    def state(self, path):
        return {p: tuple(self.files[p]) for p in (path, *FILES[path])}

    def whole(self, path):
        return all(p in self.files and self.files[p][4] for p in (path, *FILES[path]))

    # -- what the program asks the file system
    def _may_fail(self, path):
        # (not for ever: a file that has to stay the same for 30 looks would never be whole)
        if self.fails and self.now < self.stop_at + 20 and self.random.random() < 0.03:
            raise OSError(errno.EIO, "Input/output error", path)

    def there(self, directory, pattern):
        self.sleep(self.random.choice((0, 0, 0.3, 2)))
        self.looked = self.now
        self._may_fail(directory)
        return watch.in_order(i for i in (watch.match(p, pattern) for p in self.files) if i)

    def identity(self, path, *, strict=False, fresh=False):
        self.sleep(self.random.choice((0, 0, 0, 0.01)))
        try:
            self._may_fail(path)
        except OSError:
            if strict:
                raise
            return None
        return tuple(self.files[path][:4]) if path in self.files else None

    def lacks(self, path):
        for p in (path, *FILES[path]):
            if p not in self.files:
                return f"{p}: No such file"
        return "no last tag" if path.endswith(".vti") and not self.files[path][4] else None

    def pieces(self, path):
        if path not in self.files:
            raise OSError(errno.ENOENT, "No such file", path)
        return FILES[path]

    def read(self, path):
        data = {}
        for p in (path, *FILES[path]):
            if p not in self.files:
                raise OSError(errno.ENOENT, "No such file", p)
            data[p] = tuple(self.files[p])
            self.sleep(self.random.choice((0, 0.1, 1)))
        none = SimpleNamespace(GetNumberOfArrays=lambda: 0)
        return SimpleNamespace(path=path, state=data, GetPointData=lambda: none, GetCellData=lambda: none,
                               GetClassName=lambda: "", GetNumberOfPoints=lambda: 0)

    def execute(self, step, time, data):
        self.ran.append((data.path, step, data.state, self.looked, self.now))
        self.sleep(self.random.choice((0, 0.1, 3, 8)))

    def reason(self, watch, listed=True):
        return "it is done" if self.now >= self.stop_at else None


def writing(state):
    """Which writing of a file and its pieces this is (new rights are none)."""
    return tuple((p, mtime, number) for p, (_, _, mtime, _, _, number) in sorted(state.items()))


def r_after(r):
    return r.choice((0.01, r.uniform(0, 3), r.uniform(0, 20)))


@pytest.fixture
def run(monkeypatch, capsys):
    def go(sim, seed):
        monkeypatch.setattr(watch, "there", sim.there)
        monkeypatch.setattr(watch, "identity", sim.identity)
        monkeypatch.setattr(cli, "identity", sim.identity)
        monkeypatch.setattr(watch, "lacks", sim.lacks)
        monkeypatch.setattr(watch, "pieces", sim.pieces)
        monkeypatch.setattr(cli, "read", sim.read)
        monkeypatch.setattr(cli, "data_time", lambda data: None)
        monkeypatch.setattr(os.path, "lexists", lambda path: path in sim.files)
        markers = [Template("{path}.ok"), Signals(re.compile(r"(.*)\.ok\d?"), "$1")][seed % 2] if sim.markers else None
        pattern = re.compile(f"(?:{PATTERN.pattern})(?:\\.ok\\d?)?") if sim.markers else PATTERN
        w = watch.Watch(D, pattern, given=sim.given, markers=markers, settle=sim.settle, clock=sim.clock)
        sim.runs, sim.fails = True, sim.fail_later
        steps = cli._Steps(sim, None, sim)
        steps.watch = w
        left = follow(w, sim, steps.process, lambda *_: None, sim, poll=sim.poll, clock=sim.clock)
        assert steps.failed == 0
        return left
    return go


@pytest.mark.parametrize("how", [{}, {"coarse": True}, {"fails": True}, {"markers": True},
                                 {"markers": True, "coarse": True}, {"markers": True, "fails": True}],
                         ids=lambda how: "-".join(how) or "plain")
def test_the_last_writing_of_each_file_is_processed_whole_and_none_twice(run, how):
    for seed in range(400):
        sim = Simulation(seed, **how)
        left = run(sim, seed)
        promises(sim, seed)
        # (what is left over is not whole, or a marker of a file that came and went between two looks)
        done = {path for path, *_ in sim.ran}
        of = {f: re.sub(r"\.ok\d?\Z", "", f) for f in left if f != D}
        assert not [f for f in of if sim.whole(of[f]) or of[f] in done and f not in FILES], (seed, left)
        for path in FILES:
            if not sim.whole(path):
                continue
            last = [state for p, _, state, *_ in sim.ran if p == path][-1:]
            # (of one that was there at the start only the header counts, until it is processed)
            parts = (path, *FILES[path]) if path in sim.given else [path]
            if last or any(sim.files[p] != sim.at_start.get(p) for p in parts):
                assert last == [sim.state(path)], (seed, path)


@pytest.mark.parametrize("how", [{}, {"coarse": True}, {"fails": True}, {"markers": True}],
                         ids=lambda how: "-".join(how) or "plain")
def test_a_simulation_that_goes_on_after_the_stop(run, how):
    """What it writes then does not count, but nothing is processed that is not whole, and the run ends."""
    for seed in range(400):
        sim = Simulation(seed, goes_on=True, **how)
        run(sim, seed)
        promises(sim, seed)


H, P = f"{D}/latest.pvti", f"{D}/piece"
A, B = f"{D}/step_1.ok", f"{D}/step_2.ok"


@pytest.mark.parametrize("given", [False, True], ids=["found", "given"])
@pytest.mark.parametrize("looks", ["often", "at the stop", "taken back", "one fails", "one is missing",
                                   "one is missing at the stop"])
def test_every_order_of_header_piece_signals_and_start(monkeypatch, given, looks):
    """One file with two signals; "-" deletes its header. All that is done to it in up to four goes, before and after
    the start: what has got its first signal after the start is processed, and nothing else."""
    files, orders, fails = {}, 0, [0]         # path -> the time of its writing; which look at a file fails

    def identity(path, *, strict=False, **_):
        fails[0] -= 1
        if fails[0] == 0 and strict and looks == "one fails":
            raise OSError(errno.EIO, "Input/output error", path)
        return (1, 1, *[files[path]] * 2) if path in files and fails[0] else None
    monkeypatch.setattr(watch, "there", lambda d, pattern: watch.in_order(
        i for i in (watch.match(p, pattern) for p in files) if i))
    monkeypatch.setattr(watch, "identity", identity)
    monkeypatch.setattr(watch, "lacks", lambda path: next((f"{p}: not there" for p in (H, P) if p not in files), None))
    monkeypatch.setattr(watch, "pieces", lambda path: [P])
    monkeypatch.setattr(os.path, "lexists", lambda path: path in files)
    for n in range(1, 5):
        todo = [(order, start, 1) for order in itertools.product((H, P, A, B, "-"), repeat=n) for start in range(n + 1)
                if "one" not in looks or "-" not in order and order[-1] in (A, B)]
        for order, start, failing in todo:    # (more are added: each look at a file fails in one of them)
            files.clear()
            fails[0] = 0
            # (signals: those since it was written; dealt: what is not new at the start; told: how many of the
            # signals were there when it was given last, or at the start)
            w, ran, content, signals, dealt, told = None, [], (None, None), [], None, 0
            case = [os.path.basename(p) for p in order], start, failing
            for i, what in enumerate((*order, None)):
                if i == start:
                    w = watch.Watch(D, re.compile(r"latest\..*|step_(?P<step>\d+)\.ok"), given=[H] if given else [],
                                    markers=Signals(re.compile(r"(.*)/step_\d\.ok"), "$1/latest.pvti"), clock=lambda: 0)
                    dealt, told = content if given or signals else None, len(signals)
                    fails[0] = failing * ("one" in looks)
                if what == "-":
                    files.pop(H, None)
                elif what:
                    files[what] = (i + 1) * 10 * SECOND
                if what in (A, B):
                    signals.append(what)
                elif what:
                    content, signals, told = (files.get(H), files.get(P)), [], 0
                if i < start or what and "at the stop" in looks:
                    continue
                for last in (False,) if what else ("one" in looks and "stop" in looks, True, True):
                    found = w.scan(last=last)
                    if found and looks == "taken back":
                        w.again(H)
                        found = w.scan(last=last)
                        assert found, case
                    for item in found:
                        assert None not in content and signals and item.step in {int(s[-4]) for s in signals}, case
                        # (once, and once more if one of its signals was written again since)
                        assert content not in (dealt, *ran) or any(
                            s in signals[:n] for n, s in enumerate(signals) if n >= told), case
                        ran.append(content)
                        told = len(signals)
            if "one" in looks and fails[0] <= 0:
                todo.append((order, start, failing + 1))
            orders += failing == 1
            if signals and None not in content and content != dealt:
                assert ran[-1:] == [content], case
            elif H in order[start:] and H in files and content not in ran and content != dealt:
                assert H in w.waiting, case
    assert orders == (796 if "one" in looks else 3710)


def promises(sim, seed):
    seen, steps = {}, {}                  # writing -> the look that gave it last
    for path, step, state, looked, now in sim.ran:
        assert all(whole for *_, whole, _ in state.values()), (seed, path, "half-written")
        if sim.markers:
            # (its marker may have been touched alone: then it is new once more, if that was after the look)
            this = writing(state)
            assert any(w == this and seen.get(w, 0) < t <= now for w, t in sim.marked), (seed, path, "no new marker")
            seen[this] = looked
        else:
            assert (path, *sorted(state.items())) not in seen, (seed, path, "twice")
            seen[(path, *sorted(state.items()))] = looked
        name = re.search(r"s_(\d+)", path)
        assert name is None or step == int(name[1]), (seed, path, step)
        assert name or step not in steps, (seed, path, "the number of", steps.get(step))
        steps[step] = path
