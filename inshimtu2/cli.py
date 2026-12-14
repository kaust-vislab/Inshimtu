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
import sys
import time
import traceback

from . import __version__, blueprint, deletion
from .catalyst_driver import Driver, ExecuteError, SetupError, data_time
from .ending import Ending
from .perf import PerfLog
from .reader import read
from .schedule import Policy, Schedule
from .watch import RESERVED, Watcher, file_generation


def _times(step, dt):
    """``step * dt`` as a float; inf when it does not fit one (a step number
    of hundreds of digits in a name), which fails that step only."""
    try:
        return float(step) * dt
    except OverflowError:
        return math.inf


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
    if a.pid is not None and not 0 < a.pid < 2 ** 31:
        # 0 and negative numbers name process groups (ours included), not a
        # process; kill() takes a C int, so a larger number is no process id
        p.error("--pid must be a process id (1 to 2147483647)")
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
    # set for each process an MPI launcher (srun too) started; not the
    # job's SLURM_NTASKS: one process run from the batch script is one rank
    for var in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MPI_LOCALNRANKS"):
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
        if isinstance(e, SetupError):
            raise SystemExit(str(e)) from e      # what is missing, not a traceback
        raise


def _run(a, comm):
    deletion.reset()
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
            deletion.recover_claims(a.watch, restore=a.delete,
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

    def signalled():
        """The signal that stops the run, if any rank has had one (every
        rank calls this together; a handler must not enter a collective)."""
        mine = stop.get("signal")
        if comm is None or size == 1:
            return mine
        name = next((n for n in comm.allgather(mine) if n), None)
        if name:
            stop.setdefault("signal", name)
        return name

    t_start = time.time()
    crashed = False
    ended = None                 # why the run ended, if not the schedule's reason
    # rank 0 decides what runs and counts what happened to each input (the
    # other ranks follow its broadcasts; the summary and exit status are its)
    sched = (Schedule(replay=a.replay, policy=Policy(a.policy, a.every),
                      drain_timeout=a.drain_timeout) if rank == 0 else None)
    if sched is not None and hasattr(watcher, "found"):
        sched.discoveries = watcher          # which generations a failure covers

    def cleanup(it, needed):
        """--delete, rank 0: who else needs which file is asked for each one
        (headers may come or change during the cleanup too); only headers
        there then, so one under a name this run deleted is a replacement,
        and protects too."""
        if deletion.delete(it, a.watch, deletion.Keep(needed=needed,
                                                       # found and not handed out,
                                                       # rewritten since, or failed:
                                                       # not processed
                                                       waiting=(watcher.pending() + list(sched.deferred)
                                                                + list(sched.unprocessed)),
                                                       owners=watcher.piece_owners,
                                                       header=it.path,
                                                       own=it.pieces,
                                                       unseen=getattr(watcher, "unseen_input", None))):
            # removed: a file there before the next scan is new, even if it
            # looks the same (an inode reused within one mtime tick)
            watcher.forget(it.path)

    def rewritten(items, i, when):
        """Whether the batch stops at ``items[i]``, changed since it
        passed the readiness check (see Schedule.rewritten)."""
        nonlocal late, again
        # the deadline may have passed since the pass began (a long read)
        late = late or bcast(rank == 0 and sched.drain_until is not None
                             and time.time() >= sched.drain_until)
        if rank == 0:
            sched.rewritten(items[i:], late, when)
        if late:
            return False
        again = True
        say(f"step {items[i].step} ({os.path.basename(items[i].path)}) was rewritten "
            f"{when}; it is read again when complete")
        return a.replay

    late = False

    try:
        perf.metadata(options=vars(a), ranks=size, catalyst_implementation=driver.implementation_path)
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
            items, finished = [], False
            again = False                # a step to find again: do not stop this pass
            policy_skipped, ran = [], set()   # rank 0: skipped by the policy; processed this pass
            signalled()                  # a signal any rank had: every rank stops
            if rank == 0:
                plan = sched.plan(
                    now=time.time, signal=stop.get("signal"),
                    scan=lambda: watcher.scan(force=a.replay), waiting=lambda: watcher.waiting(),
                    waiting_steps=lambda: watcher.waiting_steps(),
                    last_discovery=lambda: watcher.last_discovery, ending=ending.check,
                    generation=_generation, exists=os.path.isfile,
                    vanished=lambda: watcher.vanished())
                if plan.drain_started and "signal" in stop:
                    say(f"stopping: {plan.drain_started}")
                elif plan.drain_started:
                    say(f"stopping: {plan.drain_started}; finishing pending files")
                    if a.ready_file:
                        # (a test, or a script, can see the drain begin; a
                        # courtesy: a file that cannot take it is no failure)
                        try:
                            with open(a.ready_file, "a") as f:
                                f.write(f"stopping: {plan.drain_started}\n")
                        except OSError as e:
                            print(f"inshimtu2: cannot add to {a.ready_file}: {e}",
                                  file=sys.stderr, flush=True)
                for it in plan.skip:
                    say(f"skipped step {it.step} ({os.path.basename(it.path)}): policy {a.policy}")
                policy_skipped = plan.skip
                items, finished = plan.items, plan.finished
            items, finished, late = bcast((items, finished, rank == 0 and sched.late))
            needed = deletion.Needed(items + sched.held) if a.delete and rank == 0 else None

            halted = False
            for i, it in enumerate(items):
                if rank == 0:
                    sched.consumed(it)
                    if needed is not None:
                        needed.drop(it)          # now: what items[i + 1:] and held read
                if signalled():
                    # a signal before this step: it and the rest are not run
                    if rank == 0:
                        sched.halted(items[i:])
                    halted = True                # the next pass records why and stops
                    break
                state = bcast(_generation(it) if rank == 0 else None)
                if state == "changed":
                    # not the generation that passed the readiness check
                    if rewritten(items, i, "before it was read"):
                        break
                    continue
                if state == "gone":
                    if rank == 0:
                        sched.failed_step(it, f"{it.path} (or a piece) is gone: not processed")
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
                    if rewritten(items, i, "while it was read"):
                        break
                    continue
                if state == "gone" and ok:
                    ok = False                   # nothing proves which generation was read
                    if rank == 0:
                        print(f"inshimtu2: {it.path} (or a piece) went away while it was read: "
                              "not used", file=sys.stderr, flush=True)
                if not ok:
                    if rank == 0:
                        sched.failed_step(it)
                    continue
                t1 = time.time()
                t = it.time
                if t is None and a.dt is not None:
                    t = _times(it.step, a.dt)
                if t is None:
                    t = data_time(data) if data is not None else None
                    if comm:                         # the first rank holding a time wins
                        t = next((x for x in comm.allgather(t) if x is not None), None)
                if t is None:
                    t = _times(it.step, 1.0)
                if not math.isfinite(t):
                    # e.g. a huge --dt: JSON and Catalyst need a number
                    if rank == 0:
                        sched.failed_step(it, f"step {it.step} ({it.path}): time {t} is not "
                                          "finite: not processed")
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
                    if rank == 0:
                        sched.failed_step(it, f"step {it.step} ({it.path}): {e}")
                    continue
                t2 = time.time()
                del data, blocks
                if rank == 0:
                    sched.done(it)               # visualized: what --delete may now remove
                    ran.add(it.path)
                t3 = t2
                if a.delete:
                    if comm:
                        comm.Barrier()
                    if rank == 0:
                        cleanup(it, needed)
                    t3 = time.time()
                rec = dict(step=it.step, time=t, file=os.path.basename(it.path), read=t1 - t0,
                           wrap=wrap, execute=execute, delete=t3 - t2)
                if rank == 0:   # first_seen is rank 0's clock: lag means nothing on other nodes
                    rec.update(wait_ready=it.ready_at - it.first_seen, lag=t3 - it.first_seen)
                perf.step(**rec)
                say(f"step {it.step} <- {os.path.basename(it.path)} "
                    f"(read {t1 - t0:.2f} s, catalyst {execute:.2f} s, lag {t3 - it.first_seen:.2f} s)")

            if rank == 0 and a.delete and policy_skipped:
                # the skipped files go only once the steps picked over them
                # ran: "latest" skipped step 1 for step 2, which may have
                # failed (and a signal stops all deleting)
                unrun = [it for it in items if it.path not in ran]
                keep = deletion.Needed(sched.held)     # (every step of this pass ran)
                for it in policy_skipped:
                    if "signal" in stop:
                        why = "stopped by a signal"
                    elif unrun:
                        why = (f"step {unrun[0].step} ({os.path.basename(unrun[0].path)}), "
                               "picked over it, was not processed")
                    else:
                        cleanup(it, keep)
                        continue
                    print(f"inshimtu2: not deleting {it.path}: {why}", file=sys.stderr, flush=True)
            if finished and not halted and not again:
                break
            if not items:
                if rank == 0:
                    # a signal wakes it; a drain does not wait past its deadline
                    wait = a.poll
                    if sched.reason and sched.drain_until is not None:
                        wait = min(wait, max(0.0, sched.drain_until - time.time()))
                    # poll(), not select(): the pipe's fd may be 1024 or more
                    waiter = select.poll()
                    waiter.register(wake[0], select.POLLIN)
                    waiter.poll(wait * 1000)
                    try:
                        while os.read(wake[0], 64):
                            pass
                    except BlockingIOError:
                        pass
                else:
                    time.sleep(a.poll)           # (then waits in the broadcast for rank 0)
    except KeyboardInterrupt:
        ended = "interrupted"
        if rank == 0:
            sched.failed_other("")
    except Exception as e:
        crashed = True
        ended = f"fatal error: {type(e).__name__}: {e}"
        raise
    finally:
        # the handlers stay until the summary is written: a signal during a
        # long finalize must not end the run without one
        try:
            finalized = False
            processed, skipped, failed = ((sched.processed, sched.skipped, sched.failed)
                                          if sched is not None else (0, 0, 0))
            reason = ended or (sched.reason if sched is not None else None)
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
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            if wake is not None:
                if wake[2] is not None:
                    signal.set_wakeup_fd(wake[2])
                os.close(wake[0])
                os.close(wake[1])
    say(f"processed {processed}, skipped {skipped}, failed {failed} in {wall:.1f} s")
    failed = bcast(failed)          # rank 0's count is the run's
    return 0 if failed == 0 else 1


def _mpi_op(name):
    from mpi4py import MPI
    return getattr(MPI, name)


if __name__ == "__main__":
    sys.exit(main())
