"""Run inshimtu2 for real: Catalyst, ParaView and the bundled Gray-Scott files."""
import glob
import json
import os
import shlex
import shutil
import signal
import subprocess
import time

import pytest

from conftest import DATA, PIPELINES, ROOT, needs_catalyst, pvbin

pytestmark = needs_catalyst
GS = os.path.join(DATA, "gray-scott", "pvti")
STEPS = list(range(10, 101, 10))
PATTERN = r"grayScott_step-(\d+)\.pvti"
# MPICH (as in the ParaView binaries) has no --oversubscribe and needs none.
# (blank counts as unset: an empty launcher would stop the module from loading)
MPIEXEC = shlex.split(os.environ.get("INSHIMTU_MPIEXEC", "").strip() or "mpirun --oversubscribe")


def copy_step(dst, step):
    name = f"grayScott_step-{step:06d}"
    shutil.copytree(os.path.join(GS, name), os.path.join(dst, name))
    shutil.copy(os.path.join(GS, name + ".pvti"), os.path.join(dst, name + ".pvti"))


_started = []                       # background runs: ended after each test


@pytest.fixture(autouse=True)
def _no_run_outlives_its_test():
    """A test that fails before finish() must not leave a watcher polling
    (it has its own process group, so pytest would not end it)."""
    yield
    while _started:
        proc = _started.pop()
        signal_group(proc, signal.SIGKILL)       # its group may outlive the launcher
        if proc.poll() is None:
            proc.communicate()


def run(tmp_path, *args, ranks=1, background=False, timeout=180, pvpython=None):
    rec = tmp_path / "record.jsonl"
    env = dict(os.environ, INSHIMTU_TEST_RECORD=str(rec))
    if ranks > 1:
        # pytest runs inside pvpython, which may have started MPI: a child mpirun
        # must not inherit that process's MPI environment
        env = {k: v for k, v in env.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_"))}
    launcher = os.path.join(ROOT, "run_inshimtu2.py")
    common = ["--script", os.path.join(PIPELINES, "record.py"),
              "--catalyst-lib", os.environ["INSHIMTU_CATALYST_LIB"], "--poll", "0.2",
              "--ready-file", str(tmp_path / "ready")]
    if ranks == 1:
        exe = pvpython or pvbin("pvpython")
        if exe is None:
            # (bindings importable, but no launcher to start; with
            # INSHIMTU_TESTS_NO_SKIP this skip fails the run)
            pytest.skip("needs pvpython on PATH or under PARAVIEW_INSTALL")
        cmd = [exe, launcher]
    else:
        cmd = MPIEXEC + ["-np", str(ranks), pvbin("pvbatch"), "--sym", launcher]
    cmd += list(args) + common
    if background:
        # its own process group: signal_group() reaches the real pvpython even
        # behind a launcher, as Ctrl-C or Slurm would
        proc = subprocess.Popen(cmd, cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, start_new_session=True)
        _started.append(proc)
        return proc, rec
    # its own process group here too: a timeout must also end the real pvpython
    # behind Kitware's launcher, not only the launcher
    proc = subprocess.Popen(cmd, cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException:
        # a timeout, or Ctrl-C (which the run's own group does not get)
        signal_group(proc, signal.SIGKILL)
        proc.communicate()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err), rec


def wait_until_watching(tmp_path, proc, timeout=120):
    """Wait for --ready-file. Files written before it are treated as already
    there, and ignored. (pvpython holds back its standard output, so a printed
    line cannot be waited for.)"""
    ready = tmp_path / "ready"
    deadline = time.time() + timeout
    while not ready.exists():
        if proc.poll() is not None:
            raise AssertionError(f"inshimtu2 exited early: {proc.communicate()[0]}")
        if time.time() > deadline:
            signal_group(proc, signal.SIGKILL)
            raise AssertionError("inshimtu2 did not start watching")
        time.sleep(0.1)


def signal_group(proc, sig):
    """Signal a background run's whole process group. Kitware's ParaView
    binaries start pvpython-real from a bin/pvpython launcher that does not pass
    signals on, so signalling the launcher's pid alone never reaches Inshimtu."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def assert_stopped_by(proc, out, sig):
    """Inshimtu stopped cleanly on signal ``sig``. Behind Kitware's launcher
    (pvpython-real beside pvpython), which is signalled too and dies of it once
    its child has finished, the exit code is the signal's, not Inshimtu's."""
    assert f"stopping: signal {sig}" in out, out
    signum = getattr(signal, sig)
    ok = {0}
    if os.path.exists(pvbin("pvpython") + "-real"):
        ok |= {-signum, 128 + signum}
    assert proc.returncode in ok, out


def finish(proc, timeout=180):
    """Wait for a background run; one still running after ``timeout`` (even
    with its summary written) fails the test, after its group is ended."""
    try:
        return proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        signal_group(proc, signal.SIGKILL)        # the launcher and what it started
        proc.communicate()
        raise


def records(rec):
    if not os.path.exists(rec):
        return []
    with open(rec) as f:
        return [json.loads(line) for line in f]


def test_replay(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    for s in STEPS:
        copy_step(w, s)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay",
                 "--perf-dir", str(tmp_path / "perf"))
    assert p.returncode == 0, p.stdout + p.stderr
    r = records(rec)
    assert [x["step"] for x in r] == STEPS
    assert [x["time"] for x in r] == [float(s) for s in STEPS]   # no --dt, no time in data
    assert r[0]["arrays"] == ["u", "v"]
    assert r[0]["bounds"] == pytest.approx([0, 6.4, 0, 6.4, 0, 6.4])
    t = tmp_path / "perf" / "inshimtu_timers"
    summary = json.loads((t / "summary.json").read_text())
    assert summary["processed"] == 10 and summary["failed"] == 0
    assert json.loads((t / "metadata.json").read_text())["tool"] == "inshimtu2"
    steps = [json.loads(x) for x in (t / "steps" / "rank_00000.jsonl").read_text().splitlines()]
    assert [s["step"] for s in steps] == STEPS
    assert {"read", "wrap", "execute", "lag", "wait_ready"} <= set(steps[0])


def test_dt_sets_time(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    copy_step(w, 20)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay", "--dt", "0.5")
    assert p.returncode == 0, p.stdout + p.stderr
    assert [x["time"] for x in records(rec)] == [10.0]


def test_burst_then_done_processes_every_file_once(tmp_path):
    """The old C++ shim dropped the files seen in its last poll and
    processed the previous batch twice."""
    w = tmp_path / "in"
    w.mkdir()
    done = tmp_path / "done.flag"
    proc, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--done", str(done),
                    background=True)
    wait_until_watching(tmp_path, proc)
    for s in STEPS:
        copy_step(w, s)
    done.write_text("")
    out, _ = finish(proc)
    assert proc.returncode == 0, out
    assert [x["step"] for x in records(rec)] == STEPS


def test_live_with_delete(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    done = tmp_path / "done.flag"
    proc, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--done", str(done),
                    "--delete", background=True)
    wait_until_watching(tmp_path, proc)
    for s in STEPS[:4]:
        copy_step(w, s)
        time.sleep(0.5)
    done.write_text("")
    out, _ = finish(proc)
    assert proc.returncode == 0, out
    assert [x["step"] for x in records(rec)] == STEPS[:4]
    assert os.listdir(w) == []          # headers, pieces and piece folders all gone


def test_policy_latest_skips_older_ready_files(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    for s in STEPS:
        copy_step(w, s)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay",
                 "--policy", "latest", "--perf-dir", str(tmp_path / "perf"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert [x["step"] for x in records(rec)] == [100]
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert (s["processed"], s["skipped"]) == (1, 9)


def test_overwritten_file_is_processed_each_time(tmp_path):
    """Gray-Scott's overwrite_last_step writes every step to the same name."""
    w = tmp_path / "in"
    w.mkdir()
    done = tmp_path / "done.flag"
    proc, rec = run(tmp_path, "--watch", str(w), "--pattern", r"last\.vti", "--done", str(done),
                    background=True)
    wait_until_watching(tmp_path, proc)
    src = os.path.join(GS, "grayScott_step-000010", "grayScott_step-000010_0.vti")
    for i in range(3):
        tmp = w / "tmp.part"
        shutil.copy(src, tmp)
        os.replace(tmp, w / "last.vti")         # a new inode each time: a new generation
        # the next generation only once this one was processed (rewrites
        # between two scans may be seen as one)
        deadline = time.time() + 60
        while len(records(rec)) <= i:
            assert time.time() < deadline and proc.poll() is None, f"generation {i} not processed"
            time.sleep(0.1)
    done.write_text("")
    out, _ = finish(proc)
    assert proc.returncode == 0, out
    assert [x["step"] for x in records(rec)] == [0, 1, 2]


def test_with_one_rank_a_script_failure_ends_the_run(tmp_path):
    """ParaView disables a script that raised: later steps would fail without
    it running, so the run ends at the first failure."""
    w = tmp_path / "in"
    w.mkdir()
    for s in STEPS[:3]:
        copy_step(w, s)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay",
                 "--script-arg", "fail=0", "--perf-dir", str(tmp_path / "perf"))
    assert p.returncode != 0
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["processed"] == 0 and s["complete"] is False, s
    assert "catalyst_execute failed" in s["ended_because"], s


def test_other_formats_go_through_paraview_readers(tmp_path):
    from vtkmodules.vtkIOLegacy import vtkDataSetWriter
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    w = tmp_path / "in"
    w.mkdir()
    src = vtkRTAnalyticSource()
    for i in range(2):
        wr = vtkDataSetWriter()
        wr.SetInputConnection(src.GetOutputPort())
        wr.SetFileName(str(w / f"wave_{i}.vtk"))
        wr.Write()
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", r"wave_(\d+)\.vtk", "--replay")
    assert p.returncode == 0, p.stdout + p.stderr
    r = records(rec)
    assert [x["step"] for x in r] == [0, 1] and r[0]["arrays"] == ["RTData"]


def test_unreadable_file_is_reported_and_the_run_goes_on(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    copy_step(w, 10)
    (w / "grayScott_step-000005.pvti").write_text(
        '<?xml version="1.0"?>\n<VTKFile type="PImageData"><garbage/>\n</VTKFile>\n')
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay")
    assert p.returncode == 1
    assert [x["step"] for x in records(rec)] == [10]


@pytest.mark.skipif(shutil.which(MPIEXEC[0]) is None or pvbin("pvbatch") is None,
                    reason=f"needs {MPIEXEC[0]} and pvbatch")
@pytest.mark.parametrize("ranks", [2, 3])
def test_mpi_ranks_share_one_copy_of_the_data(tmp_path, ranks):
    w = tmp_path / "in"
    w.mkdir()
    for s in STEPS[:3]:
        copy_step(w, s)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay", "--mpi", "on",
                 "--perf-dir", str(tmp_path / "perf"), ranks=ranks)
    assert p.returncode == 0, p.stdout + p.stderr
    per_rank = [records(rec)] + [records(f"{rec}.rank{i}") for i in range(1, ranks)]
    for r in per_rank:
        assert [x["step"] for x in r] == STEPS[:3]
        assert all(x["ranks"] == ranks for x in r)
    first = [r[0] for r in per_rank]
    # together the ranks cover the grid ...
    lo = [min(x["bounds"][2 * a] for x in first) for a in range(3)]
    hi = [max(x["bounds"][2 * a + 1] for x in first) for a in range(3)]
    assert lo == pytest.approx([0, 0, 0]) and hi == pytest.approx([6.4, 6.4, 6.4])
    # ... each holding a part: its box of grid points, all of them together
    # (a plane missing between two slabs would not show in the point total
    # if another plane were counted twice)
    import numpy as np
    covered = np.zeros((65, 65, 65), dtype=bool)
    for x in first:
        box = [(round(x["bounds"][2 * a] / 0.1), round(x["bounds"][2 * a + 1] / 0.1))
               for a in range(3)]
        assert 0 < x["points"] < 65 ** 3
        assert x["points"] == np.prod([hi - lo + 1 for lo, hi in box])
        covered[tuple(slice(lo, hi + 1) for lo, hi in box)] = True
    assert covered.all()
    # and about one copy in all (slabs share a plane)
    assert sum(x["points"] for x in first) < 1.1 * 65 ** 3
    assert len(glob.glob(str(tmp_path / "perf" / "inshimtu_timers" / "steps" / "rank_*.jsonl"))) == ranks


@pytest.mark.skipif(shutil.which(MPIEXEC[0]) is None or pvbin("pvbatch") is None,
                    reason=f"needs {MPIEXEC[0]} and pvbatch")
@pytest.mark.parametrize("fail", ["all", "1"])
def test_with_several_ranks_a_script_failure_ends_the_run(tmp_path, fail):
    """On one rank or on all: nothing shows the ranks' pipelines still match,
    so the run ends at the first step (and does not hang)."""
    w = tmp_path / "in"
    w.mkdir()
    for s in STEPS[:3]:
        copy_step(w, s)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay", "--mpi", "on",
                 "--script-arg", f"fail={fail}", "--perf-dir", str(tmp_path / "perf"), ranks=2,
                 timeout=120)
    assert p.returncode != 0
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["processed"] == 0
    assert s["complete"] is False and "CatalystFailed" in s["ended_because"], s


def test_wrf_replay(tmp_path):
    w = tmp_path / "in"
    shutil.copytree(os.path.join(DATA, "wrf", "pvti"), w)
    n = len(glob.glob(str(w / "*.pvti")))
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", r"dataoutfile_QVAPOR_(\d+)\.pvti",
                 "--replay")
    assert p.returncode == 0, p.stdout + p.stderr
    r = records(rec)
    assert len(r) == n and [x["step"] for x in r] == sorted(x["step"] for x in r)
    assert r[0]["cell_arrays"] == ["QVAPOR"]


def test_script_args_reach_the_script(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    copy_step(w, 10)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay",
                 "--channel", "mesh2", "--script-arg", "channel=mesh2")
    assert p.returncode == 0, p.stdout + p.stderr
    assert [x["step"] for x in records(rec)] == [10]   # record.py found channel mesh2


def test_unsupported_cells_fail_that_file_only(tmp_path):
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid, VTK_QUADRATIC_TETRA
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridWriter
    w = tmp_path / "in"
    w.mkdir()
    ug = vtkUnstructuredGrid()
    pts = vtkPoints()
    for i in range(10):
        pts.InsertNextPoint(i, i % 2, i % 3)
    ug.SetPoints(pts)
    ug.InsertNextCell(VTK_QUADRATIC_TETRA, 10, list(range(10)))
    wr = vtkXMLUnstructuredGridWriter()
    wr.SetInputData(ug)
    wr.SetFileName(str(w / "grayScott_step-000005.vtu"))
    wr.Write()
    copy_step(w, 10)
    p, rec = run(tmp_path, "--watch", str(w),
                 "--pattern", r"grayScott_step-(\d+)\.(pvti|vtu)", "--replay")
    assert p.returncode == 1, p.stdout + p.stderr
    assert [x["step"] for x in records(rec)] == [10]


def write_multiblock(path, names):
    """A .vtm with one small image block per name; the pieces in path_dir/."""
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet, vtkCompositeDataSet
    from vtkmodules.vtkImagingCore import vtkRTAnalyticSource
    from vtkmodules.vtkIOXML import vtkXMLMultiBlockDataWriter
    mb = vtkMultiBlockDataSet()
    for i, name in enumerate(names):
        s = vtkRTAnalyticSource()
        s.SetWholeExtent(0, 3 + i, 0, 3, 0, 3)
        s.Update()
        img = s.GetOutput()
        mb.SetBlock(i, img)
        mb.GetMetaData(i).Set(vtkCompositeDataSet.NAME(), name)
    w = vtkXMLMultiBlockDataWriter()
    w.SetInputData(mb)
    w.SetFileName(str(path))
    w.Write()


def block_records(rec, ranks):
    out = []
    for r in range(ranks):
        path = str(rec) + (f".rank{r}" if r else "")
        out.append([json.loads(line)["blocks"] for line in open(path)])
    return out


def test_multiblock_on_one_rank(tmp_path):
    w = tmp_path / "in"
    w.mkdir()
    write_multiblock(w / "mb_1.vtm", ["fluid", "solid", "inlet"])
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", r"mb_(\d+)\.vtm", "--replay")
    assert p.returncode == 0, p.stdout + p.stderr
    [[blocks]] = block_records(rec, 1)
    assert [b[0] for b in blocks] == ["fluid", "solid", "inlet"]
    assert all(b[1] > 0 for b in blocks)


@pytest.mark.skipif(shutil.which(MPIEXEC[0]) is None or pvbin("pvbatch") is None,
                    reason=f"needs {MPIEXEC[0]} and pvbatch")
@pytest.mark.parametrize("names,ranks", [(["fluid", "solid", "inlet"], 2), (["a", "b"], 4)])
def test_multiblock_has_the_same_layout_on_every_rank(tmp_path, names, ranks):
    """ParaView places each mesh of a multimesh channel by its position, so every
    rank must send the same blocks in the same order, empty where it has none of
    that block, and a rank with no blocks at all must not fail the step."""
    w = tmp_path / "in"
    w.mkdir()
    write_multiblock(w / "mb_1.vtm", names)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", r"mb_(\d+)\.vtm", "--replay",
                 "--mpi", "on", ranks=ranks)
    assert p.returncode == 0, p.stdout + p.stderr
    per_rank = [steps[0] for steps in block_records(rec, ranks)]
    for blocks in per_rank:
        assert [b[0] for b in blocks] == names
    # every block is somewhere, read once: the points add up to the block's
    # (write_multiblock: block i is a (4 + i) x 4 x 4 image)
    for i in range(len(names)):
        assert sum(blocks[i][1] for blocks in per_rank) == (4 + i) * 4 * 4


def test_policy_skipped_files_are_deleted_too(tmp_path):
    """With --delete, files a policy skips must go as well, or the disk fills."""
    w = tmp_path / "in"
    w.mkdir()
    for s in STEPS[:4]:
        copy_step(w, s)
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay",
                 "--policy", "latest", "--delete")
    assert p.returncode == 0, p.stdout + p.stderr
    assert [x["step"] for x in records(rec)] == [40]
    assert os.listdir(w) == []


def test_file_never_completed_is_a_failure(tmp_path):
    """A file still incomplete when the drain timeout ends was not visualized:
    the run must not report success."""
    w = tmp_path / "in"
    w.mkdir()
    copy_step(w, 10)
    copy_step(w, 20)
    os.remove(w / "grayScott_step-000020" / "grayScott_step-000020_3.vti")
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--replay",
                 "--drain-timeout", "1", "--perf-dir", str(tmp_path / "perf"))
    assert p.returncode == 1, p.stdout + p.stderr
    assert [x["step"] for x in records(rec)] == [10]
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert (s["processed"], s["failed"]) == (1, 1)


@pytest.mark.parametrize("behind_launcher", [False, True], ids=["direct", "launcher"])
@pytest.mark.parametrize("sig", ["SIGTERM", "SIGINT"])
def test_signal_stops_cleanly(tmp_path, sig, behind_launcher):
    """Slurm sends SIGTERM at the time limit or on scancel: finish the step in
    hand, finalize Catalyst and write the summary. Also behind a launcher that
    does not pass signals on, as Kitware's binaries have."""
    w = tmp_path / "in"
    w.mkdir()
    pvpython = None
    if behind_launcher:
        if pvbin("pvpython") is None:
            pytest.skip("needs pvpython on PATH or under PARAVIEW_INSTALL")
        pvpython = tmp_path / "pvpython"
        # like Kitware's bin/pvpython: run the real one as a child, do not forward
        pvpython.write_text(f"#!/bin/bash\ntrap 'true' TERM INT\n{shlex.quote(pvbin('pvpython'))} \"$@\"\n")
        pvpython.chmod(0o755)
    proc, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--idle", "600",
                    "--perf-dir", str(tmp_path / "perf"), background=True, pvpython=pvpython)
    wait_until_watching(tmp_path, proc)
    copy_step(w, 10)
    deadline = time.time() + 60
    while not records(rec) and time.time() < deadline:
        time.sleep(0.2)
    signum = getattr(signal, sig)
    signal_group(proc, signum)
    out, _ = finish(proc, timeout=60)
    assert_stopped_by(proc, out, sig)
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    assert s["processed"] == 1 and sig in s["ended_because"]


def test_multiblock_whose_blocks_cannot_be_read_is_a_failure(tmp_path):
    """Block files that exist and end like VTK XML but hold nothing readable:
    every block comes back empty, which must not count as success."""
    w = tmp_path / "in"
    w.mkdir()
    write_multiblock(w / "mb_1.vtm", ["a", "b"])
    for root, _dirs, files in os.walk(w / "mb_1"):
        for f in files:
            with open(os.path.join(root, f), "w") as fh:
                fh.write("not VTK at all </VTKFile>")
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", r"mb_(\d+)\.vtm", "--replay")
    assert p.returncode == 1, p.stdout + p.stderr
    assert records(rec) == []


def test_idle_counts_from_a_file_that_never_completes(tmp_path):
    """With only --idle, a file found but never complete must still end the run
    (as failed), not keep it waiting forever."""
    w = tmp_path / "in"
    w.mkdir()
    proc, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--idle", "2",
                    "--drain-timeout", "1", background=True)
    wait_until_watching(tmp_path, proc)
    (w / "grayScott_step-000010.pvti").write_text('<?xml version="1.0"?>\n<VTKFile>')
    out, _ = finish(proc, timeout=60)
    assert proc.returncode == 1, out
    assert "never became complete" in out


def test_signal_cuts_a_done_file_drain_short(tmp_path):
    """The done file starts a drain (default 60 s, here 600) for a file still
    being written; a SIGTERM then must not wait it out."""
    w = tmp_path / "in"
    w.mkdir()
    done = tmp_path / "done.flag"
    proc, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--done", str(done),
                    "--drain-timeout", "600", "--perf-dir", str(tmp_path / "perf"), background=True)
    wait_until_watching(tmp_path, proc)
    (w / "grayScott_step-000010.pvti").write_text('<?xml version="1.0"?>\n<VTKFile>')
    time.sleep(1)
    done.write_text("")
    # the drain has begun once the ready file says so (stdout is held back)
    deadline = time.time() + 60
    while "stopping: done file" not in (tmp_path / "ready").read_text():
        assert time.time() < deadline and proc.poll() is None, "the drain never began"
        time.sleep(0.1)
    t0 = time.time()
    signal_group(proc, signal.SIGTERM)
    out, _ = finish(proc, timeout=60)
    assert time.time() - t0 < 30, out
    assert "not processed: stopped by a signal" in out
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    # the signal came during the drain the done file started, not before it
    assert s["ended_because"].startswith("signal SIGTERM (after done file"), s
    assert s["failed"] == 1


def test_signal_between_steps_stops_a_batch(tmp_path):
    """A replay hands out every step at once; a SIGTERM during the first must
    not run the other nine."""
    proc, rec = run(tmp_path, "--watch", GS, "--pattern", PATTERN, "--replay",
                    "--script-arg", "sleep=1", "--perf-dir", str(tmp_path / "perf"), background=True)
    deadline = time.time() + 120
    while not records(rec):
        assert time.time() < deadline and proc.poll() is None, "the first step never ran"
        time.sleep(0.1)
    signal_group(proc, signal.SIGTERM)
    out, _ = finish(proc, timeout=60)
    s = json.loads((tmp_path / "perf" / "inshimtu_timers" / "summary.json").read_text())
    # the step running when the signal came is finished; the rest are not run
    assert 1 <= s["processed"] <= 2 and s["processed"] + s["failed"] == 10, out
    assert "SIGTERM" in s["ended_because"]


def test_policy_latest_delete_keeps_a_shared_block(tmp_path):
    """Two .vtm headers naming the same block file: deleting the skipped one
    must not take the block the selected one still needs."""
    w = tmp_path / "in"
    w.mkdir()
    write_multiblock(w / "mb_1.vtm", ["a"])
    text = (w / "mb_1.vtm").read_text()
    (w / "mb_2.vtm").write_text(text)                   # names the same block file
    p, rec = run(tmp_path, "--watch", str(w), "--pattern", r"mb_(\d+)\.vtm", "--existing",
                 "--replay", "--policy", "latest", "--delete")
    assert p.returncode == 0, p.stdout + p.stderr
    assert [r["step"] for r in records(rec)] == [2]


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def wait_for(cond, timeout=60):
    deadline = time.time() + timeout
    while not cond():
        if time.time() > deadline:
            return False
        time.sleep(0.2)
    return True


def test_catalyst_live_connect_extract_pause_resume(tmp_path):
    """The ParaView GUI's Catalyst Live, played by a script: it sees the data,
    and pausing it holds Inshimtu at the step in hand until it resumes."""
    port = free_port()
    client = subprocess.Popen([pvbin("pvpython"), os.path.join(ROOT, "tests", "live_client.py"),
                               str(port), str(tmp_path)], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
    proc = None
    try:
        assert wait_for(lambda: (tmp_path / "client_ready").exists()), "Live client did not start"
        w = tmp_path / "in"
        w.mkdir()
        proc, rec = run(tmp_path, "--watch", str(w), "--pattern", PATTERN, "--idle", "600",
                        "--script-arg", f"live=localhost:{port}", background=True)
        wait_until_watching(tmp_path, proc)
        copy_step(w, 10)
        assert wait_for(lambda: len(records(rec)) == 1)
        (tmp_path / "extract").write_text("")
        copy_step(w, 20)
        assert wait_for(lambda: len(records(rec)) == 2)

        def extracted():
            try:
                return json.loads((tmp_path / "extract.json").read_text())["points"]
            except (OSError, ValueError):
                return None
        # the client sees the whole grid (it updates its extract as steps arrive)
        assert wait_for(lambda: extracted() == 65 ** 3), extracted()

        (tmp_path / "pause").write_text("")
        assert wait_for(lambda: (tmp_path / "paused").exists())
        copy_step(w, 30)
        copy_step(w, 40)
        time.sleep(4)
        held = len(records(rec))
        assert held <= 3                                # the step in hand may finish its script
        time.sleep(2)
        assert len(records(rec)) == held                # and nothing more while paused
        (tmp_path / "resume").write_text("")
        assert wait_for(lambda: len(records(rec)) == 4)
        assert [x["step"] for x in records(rec)] == [10, 20, 30, 40]

        signal_group(proc, signal.SIGTERM)
        out, _ = finish(proc, timeout=60)
        assert_stopped_by(proc, out, "SIGTERM")
    finally:
        if proc is not None and proc.poll() is None:   # a failed assertion: do not leave it running
            signal_group(proc, signal.SIGKILL)
            proc.communicate()
        (tmp_path / "client_stop").write_text("")
        try:
            client.wait(timeout=30)
        except subprocess.TimeoutExpired:
            client.kill()
