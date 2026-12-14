# Inshimtu

**In situ visualization from the files your simulation already writes.**

Inshimtu (an In-Situ-Coprocessing-Shim) runs beside an unmodified simulation. It
watches the output directory, waits until each new file is completely written,
reads it, and hands it to [ParaView Catalyst](https://catalyst-in-situ.readthedocs.io/),
which runs ordinary Catalyst scripts on it, exactly as if the simulation had been
instrumented. You get images and extracts while the run is still going, without
changing a line of the simulation, and can then decide whether a full in situ
integration is worth it.

This is **inshimtu2**, a rewrite in Python. Inshimtu 1, the C++ version described in
earlier papers, is on the [`legacy`](../../tree/legacy) branch (tag `v1-legacy`).

## What you need

* **ParaView 6** built with Python, MPI and Catalyst (its install has
  `lib/catalyst/libcatalyst-paraview.so`).
* **Catalyst 2 with its Python bindings**: build [Catalyst](https://gitlab.kitware.com/paraview/catalyst)
  with `-DCATALYST_WRAP_PYTHON=ON` (and `-DCATALYST_USE_MPI=ON` for parallel runs)
  against the same Python as ParaView, and put its `site-packages` on `PYTHONPATH`.
* For several ranks, **mpi4py** in ParaView's Python, built against the same MPI as
  ParaView (Kitware's binaries and most site modules include it).
* Nothing to compile for Inshimtu itself.

```
cmake -S catalyst -B catalyst-build -DCATALYST_WRAP_PYTHON=ON -DCATALYST_USE_MPI=ON \
      -DPython3_EXECUTABLE=$(which python3.10) -DCMAKE_INSTALL_PREFIX=$HOME/catalyst-py
cmake --build catalyst-build --target install
export PYTHONPATH=$HOME/catalyst-py/lib/python3.10/site-packages:$PYTHONPATH
export LD_LIBRARY_PATH=$HOME/catalyst-py/lib:$LD_LIBRARY_PATH
```

(Use the Python version your ParaView was built with in place of 3.10.)

## Quick start

A simulation writes `out/grayScott-<step>.pvti` every few steps. Start Inshimtu
first and wait until it is watching (files already there count as old), then run
the simulation; touch `done.flag` when the simulation ends. `catalyst-extract-jpg.py`
stands for your Catalyst script (in ParaView: File > Save Catalyst State); to try
it first, `tests/pipelines/gridwriter.py` is a bundled one that writes each step's
data to `./datasets` (add `--script-arg variable=u,v` for Gray-Scott's two fields;
without it the script keeps only an array named after the channel, `grid`):

```
rm -f ready.flag done.flag             # a previous run's flags would mislead
pvpython run_inshimtu2.py --watch out --pattern 'grayScott-(\d+)\.pvti' \
    --script catalyst-extract-jpg.py --catalyst-lib $PARAVIEW_INSTALL/lib/catalyst \
    --done done.flag --ready-file ready.flag &
pid=$!
until [ -e ready.flag ]; do
  kill -0 $pid 2>/dev/null || { echo "Inshimtu did not start"; exit 1; }
  sleep 1
done
mpirun -np 4 ./gray-scott settings.json
sim=$?
touch done.flag                       # also after a failed run: Inshimtu finishes what it found
wait "$pid"; insitu=$?
# Inshimtu's exit code says only that what it found was processed: a failed
# simulation (or one that wrote nothing) is the simulation's exit code
[ "$sim" -eq 0 ] && [ "$insitu" -eq 0 ]
```

Each step's images appear while the simulation runs. The Catalyst script is the
same one you would give an instrumented simulation; its data arrives on the channel
`grid` (change it with `--channel`).

To process files that are already there, in step order, use `--replay` instead of a
stop condition.

## In a batch script

`python -m inshimtu2.launch` starts Inshimtu, waits until it is watching, runs
the simulation, and when the simulation ends lets Inshimtu finish the pending
files and stop. Its exit code is the simulation's if that failed, else Inshimtu's.

```
python3 -m inshimtu2.launch --ranks 2 --mpiexec "srun --overlap -n" \
    -- srun --overlap -n 62 ./simulation input.json \
    -- --watch out --pattern 'out_(\d+)\.pvti' --script render.py
```

Everything after the first `--` is the simulation; after the second, Inshimtu's
options (or give them as one string in `--inshimtu-args`). The launcher sets
`--done` and `--ready-file` itself. With one rank Inshimtu runs under `pvpython`,
with more under `pvbatch --sym` started by `--mpiexec` (default `mpirun -np`).
A SIGTERM or SIGINT to the launcher goes on to the simulation, and stops Inshimtu
through its done file: it finishes the pending files and exits with its own code,
which a signal through mpirun or ParaView's launchers would hide. A simulation
still running `--kill-after` seconds (default 60) after the signal is killed.

The launcher and Inshimtu's rank 0 exchange two small files (ready and done), in a
new directory in `$TMPDIR` on the launcher's node. When Inshimtu's rank 0 may run
on another node (`--ranks` above 1 across nodes), give `--control-dir` a directory
on the shared file system.

**Node-local staging.** With `--stage /tmp/$SLURM_JOB_ID/out`, the simulation
writes into a node-local directory (given to it as `$INSHIMTU_STAGE`, and as
`{stage}` in its command line) and Inshimtu watches that directory and deletes
each file once Catalyst is done with it, so the simulation's files never reach
the shared file system. This needs the simulation's files to be written on the
node Inshimtu reads them on: a one-node job, or a simulation that writes from
one node. `--keep-stage` keeps the files, for debugging (Inshimtu's `--delete`
cannot be given with it).

`examples/` has a one-node Slurm script with staging and a multi-node one on the
shared file system.

## How it decides a file is complete

A matching file is read only when all of these hold:

* for a parallel VTK header (`.pvti`, `.pvtu`, ...), every piece it names exists,
  and for a `.vtm`, `.vtpd` or `.vtpc`, every block file it names (and the
  pieces of a header it names in turn, such as a `.pvti` block);
* VTK XML files (header and pieces) end with their closing `</VTKFile>` tag;
* a legacy VTK file (`.vtk`) holds every section its data set type needs, each
  with all its values (ASCII or binary, file versions 4 and 5). A file cut
  exactly between two sections, after the last required one, looks complete;
  a construct the check does not know (a string array, say) is left to the
  settle time and the reader. A file whose last line has no newline (written
  by hand, say) is read once it has been unchanged for 2 s (at once with
  `--replay`): until then its last value may still be being written;
* the file and its pieces were unchanged over one scan, and for `--settle S`
  seconds by Inshimtu's own clock (file system clock skew does not matter);
* or, with `--marker '{path}.done'`, instead of the last check, the marker file
  the simulation writes exists and is not older than the file. Fields: `{path}`,
  `{dir}`, `{stem}` (name without extension), `{step}`. A marker releases one write:
  for a file rewritten under the same name, the marker must be written again.

`--replay` is for files that are finished: it does not wait for `--settle`, but
it does require the other checks, and a `--marker` if one is given (to replay
only what a simulation released). Do not replay a
directory a simulation is still writing to; watch it instead.

With `--marker`, write each step under a new name if you can. A file rewritten
under the same name must not be rewritten again before Inshimtu has read it: on
a file system whose times have a coarse resolution, a write that starts in the
same tick as the previous marker can look released by it.

A file the simulation rewrites under the same name (one output file overwritten
every step) is processed again each time a scan finds it changed: two rewrites
between scans are seen as one. When every step must be processed, write a new
name per step.

## Options

| Option | Meaning |
| :--- | :--- |
| `--watch DIR` | directory the simulation writes into (`--recursive` for subdirectories) |
| `--pattern RE` | regular expression for the whole file name. Named group `step`, else group 1 if it has no name, is the step; named group `time`, if present, the time. With no step in the name, files are numbered from 0 in the order they are found (name order, numbers by value, among files found in the same scan) |
| `--existing` | also process matching files already there at start |
| `--settle S`, `--marker T`, `--poll S` | completeness (above); seconds between scans (default 1) |
| `--done F` | stop when file `F` appears or is touched |
| `--pid P` | stop when process `P` exits (same node) |
| `--slurm-job J` | stop when Slurm job or step `J` (`123`, `123.4`) ends. A step not started yet is waited for: it has ended once squeue listed it and no longer does, once `sacct` says it ended, once new files arrived (not ones there at the start, with `--existing`) and squeue does not list it (unless `sacct` says it still runs), or when its job ends. A new matching file is taken as proof that the step ran, so `--pattern` must match only that step's output (a file can not tell which step wrote it). `SQUEUE_*` filters in the environment are ignored (`SQUEUE_CLUSTERS` is kept) |
| `--idle S` | stop after `S` seconds without a new file (counted from the last file found, complete or not). It starts counting at the first new file (files there at the start, with `--existing`, are not new): if none may ever come, add `--done`, `--pid` or `--slurm-job` |
| `--replay` | process the files already there, then stop; for finished files: no `--settle` wait (a `--marker`, if given, is still required) |
| `--drain-timeout S` | after a stop, wait up to `S` s (default 60) for files still being written; a file still incomplete then counts as failed |
| `--policy` | `all` (default); `latest`: when several files are ready at once, only the newest; `every:N`: every Nth file |
| `--dt DT` | time = step × DT, when the name carries no time |
| `--delete` | delete each file and its pieces once Catalyst is done with it, and files the policy skips (once the steps picked over them were processed); only inside `--watch`. See [Deleting](#deleting) |
| `--backend catalyst\|ascent` | `catalyst` (default) runs `--script`s; `ascent` runs `--actions` (below) |
| `--actions F` | Ascent actions, YAML (JSON if `F` ends in `.json`), as in `ascent_actions.yaml` |
| `--script F` | Catalyst script (repeatable); `--script-arg A` passes `A` to every script |
| `--channel`, `--implementation`, `--catalyst-lib` | Catalyst channel name (default `grid`), implementation (default `paraview`) and the directory holding its library |
| `--mpi auto\|on\|off` | use mpi4py; `auto` when the launcher or ParaView reports several ranks |
| `--ready-file F` | create `F` once watching has started (its first line is the pid); a batch script can wait for it before starting the simulation. When a stop condition starts the drain, a line `stopping: <reason>` is added |
| `--perf-dir D` | write timings (below) |
| `--quiet`, `--version` | no line per processed file; print the version |

The time given to Catalyst comes, in order, from the `time` group, `--dt`, a
one-value `TimeValue` (or `TIME`, `time`) field in the data's field data or, in
a multiblock file, in a block's (VTK's writers put it there), the time
ParaView's reader gives the data (other formats), or the step.

SIGTERM (a Slurm time limit or `scancel`) and SIGINT stop the watch, also during
the drain a stop condition started: the step in hand is finished, Catalyst is
finalized and the summary is written. Files found but not processed are reported
and count as failed. The exit code is 0 if every file was processed, 1 if any failed.

Kitware's ParaView binaries start `pvpython-real` (and `pvbatch-real`) from a
`bin/pvpython` launcher that does not pass signals on, so `kill <pid>` of the
launcher never reaches Inshimtu. Ctrl-C reaches it (it signals the whole process
group), and so do a Slurm time limit and plain `scancel` (they signal every process
of the job); `scancel --signal=TERM` needs `--full` when Inshimtu runs straight from
the batch script. From a script, signal the process group (`kill -TERM -<pgid>`).
The launcher is signalled too and, once Inshimtu has finished, exits as killed by
the signal (143 for SIGTERM) whatever Inshimtu's own exit code was; `summary.json`
in `--perf-dir` (`processed`, `failed`, `ended_because`) has the real outcome.

## Reading formats

VTK XML files (`.vti`, `.vtr`, `.vts`, `.vtu`, `.vtp`, `.vtm` and their parallel
headers) are read with VTK's readers, and NetCDF files (`.nc`, `.nc4`, `.ncdf`,
`.cdf`) with VTK's CF-convention reader (ParaView 6.2 would pick its EAM reader
for any `.nc`). That reader reads the variables on one set of dimensions at a
time: a file with several (`u(z, y, x)` beside `v(y, x)`) arrives as one block
per set, named after its dimensions (`z_y_x`, `y_x`). Files that do not follow
the CF conventions may fail (raw WRF output does: its `Time` dimension has no
coordinate variable). Anything else goes through the reader ParaView chooses for that
file name, so formats ParaView opens (legacy VTK, HDF5, Exodus, ...) can be
watched too. A file that holds several times (a `.pvd`, an Exodus file) is
read at its first time, and that time is given to Catalyst.

The data is described to Catalyst as Conduit Mesh Blueprint without copying
single-component field arrays (multi-component arrays, bit arrays and point
coordinates are copied, one array per component): image data, rectilinear, structured and unstructured grids and poly
data (mixed linear cell shapes; pixels and voxels as quads and hexahedra; points
without cells, such as particles, as a point mesh, and a one-point grid as one
vertex; multi-component, 64-bit integer and bit arrays). A polyline of fewer than
2 points or a triangle strip of fewer than 3 is dropped; if the data has cell
arrays, that fails the step instead (its values would be lost unseen).
Multiblock and partitioned data are passed as one mesh per block (Catalyst's
`multimesh` channel type). Every rank passes every block, in the same order, with
an empty mesh where it holds none of a block, since ParaView places the meshes by
position; the partitions of one block that a rank holds are merged into one
(a `.vtm` block written by several ranks, as pieces, is one block too). Mesh
names are the blocks' names in the file; an unnamed block inside a named one is
`<that name>_<index>`, any other `block_<flat index>`.
Partitions that differ in their arrays (one has an array the other lacks, or
with another type or number of components) fail the step: merged, those arrays
would be dropped.

A VTK XML file that a reader reports an error for (a missing or truncated piece)
counts as failed, on whichever rank needed that piece; the reader's message is in the error.

## Parallel

Run under `pvbatch --sym` with MPI:

```
mpirun -np 4 pvbatch --sym run_inshimtu2.py --watch out --pattern ... --script ... --done done.flag
```

Rank 0 watches the directory; every rank then reads its own part of each file
(its share of a parallel VTK file, or the part a parallel-aware ParaView reader
gives it), so each file is read once in total and the Catalyst script sees the
data spread over the ranks, as from a parallel simulation. A reader that cannot
split its data is read by rank 0 alone.

A Catalyst script that cannot be loaded when Catalyst starts (missing, or
removed while it starts) ends the run before any step. A Catalyst script that
fails ends the run (a fatal error), with one rank or several. A script that
raises on one rank while the others are inside a collective of its own (a
parallel render, say) cannot be caught: those ranks wait inside ParaView, so
give a parallel job a time limit. ParaView disables a script that raised for the rest of the run (with
ParaView 6.2.1 the later steps fail without the script running), and with
several ranks nothing shows that their pipelines still match, so the next step
could hang. Data Inshimtu cannot describe (an unsupported cell type, say) fails
that step only: it never reaches Catalyst. So does a step number outside
-2147483648..2147483647, which ParaView would receive wrapped around. Catalyst
runs each step before `catalyst_execute` returns: Inshimtu turns off Catalyst
2.1's background execution (`CATALYST_ASYNC_ENABLED`), so a file is never
deleted or counted before its scripts ran.

## Ascent

`--backend ascent --actions ascent_actions.yaml` runs Ascent instead of Catalyst,
through Ascent's own Python module, on the same data: each rank publishes its part
as one Blueprint domain (one per block for multiblock data). Ascent and Conduit must
be built with `ENABLE_PYTHON=ON` for the Python that runs Inshimtu, and be on
`PYTHONPATH` and `LD_LIBRARY_PATH`:

```
mpirun -np 4 pvbatch --sym run_inshimtu2.py --watch out --pattern 'out_(\d+)\.pvti' \
    --backend ascent --actions ascent_actions.yaml --done done.flag
```

(touch `done.flag` when the simulation ends, or use `--replay` for files already there).

Ascent writes its images and extracts in the working directory; `%06d` in
`image_prefix` takes the step. Set `OMP_NUM_THREADS` when several ranks share a
node: by default each rank's Ascent starts one thread per core (with 4 ranks on
64 cores, a step took 3 s instead of 0.15 s).

With several ranks, an error inside Ascent ends the run (every rank is aborted):
the other ranks may be waiting for the failed one in Ascent's compositing. With
one rank it fails that step only. An `ascent_actions.yaml` in the working
directory is not read: the actions come from `--actions` only. The Catalyst options (`--script`,
`--script-arg`, `--channel`, `--implementation`, `--catalyst-lib`) are refused with
`--backend ascent`.

Ascent's own Catalyst implementation (`--implementation ascent`) is not used: in
0.9.6 it needs a Catalyst built with an external Conduit, which ParaView's
Catalyst implementation cannot share a process with.

## Catalyst Live

A Catalyst script can connect to the ParaView GUI, as from a simulation: in the
GUI, *Catalyst > Connect* (port 22222 by default), then run Inshimtu with a script
that sets

```python
from paraview import catalyst
options = catalyst.Options()
options.EnableCatalystLive = 1
options.CatalystLiveURL = "localhost:22222"   # the machine running the GUI
```

(ParaView's *File > Save Catalyst State* writes such a script.) Each step
then appears in the GUI as it is processed; *Catalyst > Pause Simulation* holds
Inshimtu at the step in hand, so files wait on disk until it resumes. From a
compute node, the GUI's port must be reachable: an SSH tunnel to the node or a
reverse connection. The tests drive a session without the GUI, through
`paraview.live`: connect, pull the data, pause and resume.

## Timings

With `--perf-dir D`, Inshimtu writes `D/inshimtu_timers/`:

* `metadata.json`: version, command line, options, the Catalyst library;
* `summary.json`: files processed, skipped and failed, wall time, why it stopped,
  and `complete`: false after a fatal error, a failed Catalyst finalize, or a
  step log that could not be written (`step_log_error`: rank, and why), when
  the counts or timings are not the whole run. With several ranks, a run that
  ends normally reports every rank's finalize and step log, not only rank 0's.
  `finalized` says that `catalyst_finalize` returned success; ParaView logs an error raised in a script's own
  `catalyst_finalize` and still returns success, so look for those in the log;
* `steps/rank_NNNNN.jsonl`: one line per processed file per rank, in seconds: `read`
  (with the ranks' checks that the file did not change), `wrap` (describing the
  data, and waiting for every rank to agree it can be passed), `execute`
  (Catalyst), `delete`, and on rank 0
  only (other nodes' clocks differ) `wait_ready` (first seen until complete) and
  `lag` (first seen until done). Each line carries the `run_id` too.

One launch per directory: rank 0 holds a lock on `inshimtu_timers/lock` while it
runs, and a second launch given the same `--perf-dir` stops before it clears
or writes anything. Where the file system has no locks, it warns and goes on.

No timing file is written through a link, even in a directory others can write:
`inshimtu_timers` and `steps` must not be links (else every rank stops), and
each log and JSON file is a new file of the run's own, made in their place (a
link or file someone puts at that name meanwhile makes the write fail, it is
not followed). Still, give each launch a directory only you can write.

Both JSON files carry the launch's `run_id` and `started_utc`, and under Slurm
`launch`: the job id, step id and restart count. A launch stopped before it
starts logging leaves the previous launch's files: a summary whose `run_id` is
not the metadata's, or whose `started_utc` is before your job started, is not
this launch's. A requeued job's attempts share the job id and start time, so
compare `launch` with your own attempt's (`SLURM_RESTART_COUNT`), or, simplest,
give each launch a fresh `--perf-dir`.

## Deleting

`--delete` removes a file and its pieces once Catalyst is done with them. It
is for output that is not needed afterwards: keep the source files until a new
workflow has been checked.

* Only files under the watched directory are deleted, reached from it without
  following links to directories: a piece in a linked directory is kept.
  Just before each change Inshimtu checks that the directory is still the one
  at that path, so nothing is changed in a directory moved out of the tree
  meanwhile (a move in the instant between check and change is not caught).
  Whoever can write in the watched directory is trusted as the simulation is:
  Inshimtu does not check who wrote a file, or a claim it finds there.
* Names ending in `.inshimtu-deleting-N`, `.inshimtu-deleting-piece-N` or
  `.inshimtu-unread-N` are Inshimtu's own (below), and never inputs, whatever
  `--pattern` says.
* Each step must own its pieces. A piece that another step's header names is
  kept while that header is in the watched directory, in any subdirectory
  (handed out, waiting, or not processed), and so is a piece that is itself an
  input not processed (yet, or at all: one that failed), or one no scan has
  found yet (it came after the scan listed the directory). A `.pvd` in the
  tree names files too: they are kept while it is there. A header among a
  step's pieces (a `.vtm`'s `.pvti`) is removed before the pieces it names;
  one kept (another step names it too) keeps them. Who names what is looked at again before each file
  is deleted, so a header written during a cleanup protects too; a header
  written later that names an already deleted piece cannot be protected.
  Where a name leads through a link outside the watched tree is looked up when
  each cleanup starts: such a link changed during a cleanup is not seen. A
  directory or header in the tree that cannot be read (or in an encoding
  Python does not know) may name anything:
  while there is one, nothing is deleted (and each file kept says why). A
  header set aside as `.inshimtu-unread-N` (below) keeps its pieces too.
* The pieces go only once the cleanup has removed the header itself: if the
  header is not there (it moved, or something else removed it), its pieces
  are kept. A piece named through a link and `..` (`sub/../p.vti`, `sub` a
  link) is kept: the file read is not the one at the plain path.
* A subdirectory the pieces of a step leave empty is removed: the very
  directory they were deleted from, not one made again under its name since
  (Inshimtu holds it open until then, so a new one cannot take its identity).
  A simulation that writes every step into one directory it made only once
  must keep something else in it, or make it again before each step.
* A file is claimed by renaming it to `NAME.inshimtu-deleting-PID` (a piece:
  `NAME.inshimtu-deleting-piece-PID`), checked, then removed or put back. The header goes first and its pieces only after
  it, so a header replaced meanwhile keeps the pieces it names (one published
  again under the name stops the cleanup of the pieces; only one that appears
  in the instant between that check and a piece's removal is not seen), and an
  interrupted cleanup leaves pieces without a header, never a header without
  its pieces. A header stays if one of its pieces was rewritten since the step
  was read (the watcher counts that as a new step, found through the header);
  a piece rewritten in the instant after the header went is kept, but no
  header names it. A claim never replaces an earlier claim of the same name,
  and a claimed file that turns out to be newer than what was read, when an
  even newer one has its name, is kept as `NAME.inshimtu-unread-INODE` and
  reported. No run puts such a file back: look at it, and delete it or rename
  it yourself. A run that is stopped while a file is claimed leaves that
  name; the next run with `--delete` in the directory puts it back (and
  processes it again) if `--pattern` takes the name and it is free. If a
  newer file has the name, the claim is set aside as `.inshimtu-unread-INODE`;
  either way, and for any other claim, it reports it. A run without
  `--delete` changes nothing there and reports it. It looks in every
  subdirectory, with or without `--recursive`, since pieces are often in one
  (a claimed piece, named so, is reported, not put back: its header was
  deleted first, and a later `--pattern` that takes its name must not make it
  an input).
  A claimed symbolic link is put back as the link. A link replaced by a new
  link, even to the same file, is a new file, and is kept. A claim whose process
  may still be running is left alone and reported; a process with that pid
  whose command line does not mention Inshimtu is not that run. (One Inshimtu
  per watched directory: the check that a claim's run has ended looks at this
  node's processes.) A file put back is processed by that run; if that run
  stops before it gets there, the next run (without `--existing`) takes it
  for one already there: replay it, or run with `--existing`, as the message
  that put it back says.
* If Inshimtu cannot rename or remove one of its own claim names (a read-only
  directory, say), or leaves a claim of an input at startup unresolved (its
  process may be running, or `--pattern` does not take its name), `--delete`
  stops for the rest of the run, with a message: deleting the file under its
  own name would let a later run find the name free and put an older
  generation back. Look at the claim, then delete it or rename it yourself.
* A file the simulation rewrote under the same name meanwhile is kept, if the
  simulation replaces it (a new file, or writing it again after closing it). A
  writer that still has the old file open and writes more into it after
  Inshimtu read it can lose that write.

## Tests

ParaView's Python may have no pytest or hypothesis (Kitware's binaries have
none). Both are pure Python, so install them beside and put it on the path, as CI does, with a Python
of the same version as ParaView's (their dependencies differ between
versions); then run the tests with
ParaView's Python:

```
cp tests/env.sh.example tests/env.sh   # edit the paths
source tests/env.sh
py=$(pvpython -c 'import sys; print("python%d.%d" % sys.version_info[:2])' | tail -1)
$py -m pip install --target ~/pytest-site pytest hypothesis   # once
export PYTHONPATH=~/pytest-site:$PYTHONPATH
pvpython -m pytest tests
```

The end-to-end tests run Catalyst on the bundled Gray-Scott and WRF files
(`tests/data`), live and replayed, on one and several MPI ranks, through the
batch helper, and with a Catalyst Live client. The Ascent tests that need Ascent
itself are optional (CI has no Ascent): put Ascent's Python modules on the path to
run them, and set `INSHIMTU_TESTS_NO_SKIP=all` to make them required too.
The MPI tests start ranks with `mpirun --oversubscribe`; set `INSHIMTU_MPIEXEC`
for another launcher (MPICH: `INSHIMTU_MPIEXEC=mpiexec`). Without ParaView the
tests that need it are skipped; set `INSHIMTU_TESTS_NO_SKIP=1` to make any
skipped test fail the run.

`tests/test_properties.py` runs Inshimtu with `--delete` against random
sequences of what can happen to the watched directory while it works: files
written, rewritten in place, replaced, removed or linked, headers naming
shared pieces, written while they are read or deleted, and signals. It checks
that no file a header there names is deleted, that only a generation that was
processed (or skipped by the policy) is deleted, and that every input found
ends exactly once (processed, skipped, or reported as failed). It runs 60 cases;
`INSHIMTU_PROPERTY_EXAMPLES=5000` searches longer.

GitHub Actions runs `ruff`, the plain-Python tests on Python 3.10 and 3.12, and
the whole suite (no skips allowed) under Kitware's ParaView 6.2.1 binary with
Catalyst 2.1 built with Python bindings.

## Limitations

* Files are found by scanning the directory, so very large directories make each scan slower.
* Cell shapes beyond the linear ones (quadratic, polyhedra, pentagonal and
  hexagonal prisms) and empty cells are not supported: such a file is reported
  as failed and the run goes on, before any of its cells are rebuilt. Polygons mixed with other shapes are
  triangulated; a polygon VTK cannot triangulate (all its points on a line, say) fails
  the file, as does a partition that is not a data set (a hyper-tree grid): sending
  the rest would drop it, and its cell data, unseen.
* A piece that is not a regular file (a FIFO, a device) keeps its step waiting: it
  is never opened.
* A point array and a cell array with the same name: the cell array is passed as `<name>_cell`,
  except `vtkGhostType`: the cell array keeps that name (so ParaView knows the ghost cells)
  and the point array is passed as `vtkGhostType_point`.
  A `/` in an array name becomes `_`; in a block name, every character other
  than letters, digits, `_`, `.` and `-` does. Arrays without a name, string
  arrays and the data set's field data (other than its time) are not passed.
* If one rank hits an unexpected error, all ranks stop (`MPI_Abort`) rather than wait.
* Inshimtu holds one step in memory at a time, to leave room for the simulation:
  the previous step's data is released before the next file is read. Catalyst sees
  each step's data during its `catalyst_execute` (Catalyst Live included). A
  script's `catalyst_finalize` should not use the last step's data: if the last
  file could not be read, that data has already been released.

## License

See [LICENSE.txt](LICENSE.txt).
