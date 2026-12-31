# Inshimtu 2

The Python rewrite of Inshimtu, on Catalyst 2's own Python bindings: no C++ of its
own to build, no Boost. It is added here in small steps. Until the last one the C++
version in `source/` stays the one to use; its README is [the one at the top](../README.md).

## What is here so far

- `blueprint.py`: image data and rectilinear grids described as Conduit Mesh
  Blueprint, which is what Catalyst 2 takes. Fields are not copied where VTK's
  memory layout allows it. A script sees the values, names (accents and `/` too), active
  scalars and vectors, ghosts and field data that the file has; see Limits for the rest.
- `catalyst_driver.py`: starts Catalyst with the scripts and runs them on each step.
  As in the C++ version, the channel is `mainGrid` and each script gets
  `--channel-name=mainGrid` and one `--variable-N=` per set of variables
  (`paraview.catalyst.get_args()`). Start Python with `pvbatch --sym`: ParaView then runs as
  it did under the C++ version. With `pvpython` a script's render window opens on the screen.
- `reader.py`: reads `.vti`, `.pvti`, `.vtr` and `.pvtr` files with VTK's own readers.
  It also tells what a file that is still being written lacks: its last tag, or a piece.
- `watch.py`: finds the new files in a directory, and those written again, each once it is whole: its
  content lacks nothing, and it has stayed the same for a while or its marker is there.
- `marker.py`: finds the marker of a file, with which the simulation says that it is whole.
- `follow.py`: follows a directory with that until the simulation is done.
- `config.py`: reads the C++ version's JSON configuration files.
- `cli.py`: the command line. It processes the files given and those already in a directory, or
  follows the directory.

## Running it

```
source tests/env.sh
pvbatch --sym run_inshimtu2.py --initial a.vti b.vti --scripts pipeline.py \
    --variables u,v --catalyst_lib $PARAVIEW_INSTALL/lib/catalyst
pvbatch --sym run_inshimtu2.py --watch out --files 's_(\d+)\.pvti' --replay --scripts pipeline.py \
    --catalyst_lib $PARAVIEW_INSTALL/lib/catalyst
pvbatch --sym run_inshimtu2.py --watch out --files 's_(\d+)\.pvti' --done finished --scripts pipeline.py \
    --catalyst_lib $PARAVIEW_INSTALL/lib/catalyst
```

The last one follows a simulation: start it first, and `touch finished` when the simulation has ended.

Options that the C++ version had keep their names; those not in `--help` come in later steps.
The files of `--initial` come first, in the order given; those in `--watch` follow in step
order. Each file is processed once, unless it is written again.

With `--replay` the files that are in `--watch` already are processed, and no others. Without it only new
ones are: those there at the start count once they are written again. A warning names them, so start
the run before the simulation writes, or give them with `--initial`.

A file in `--watch` that is written again after it was processed is processed again (not with `--replay`), as
the same step if its name has one, else as the next one: so a simulation may write each step over the one
before. Written again means that it was written, touched, replaced or changed in any other way that the file
system notes, such as new access rights or a hard link added or removed: a `chmod -R` of the directory during a
run has all of it processed again. For a `.pvti` or `.pvtr` file that holds for its pieces, too, in the last
100 files processed; for older ones only the header is looked at. Writings that follow each other faster than
a file is found whole or processed count as one: the last of them is seen, if only at the end of the run.

A file is whole once it lacks nothing that its content tells (a VTK file its last tag, a parallel one a piece)
and has stayed the same for `--settle` seconds (default 1; one more where the file system keeps times in whole
seconds, as Lustre does). Most other formats do not show whether they are complete, nor does a file that is
written in place over an older one without emptying it first. So if the simulation may pause for longer while it
writes a file, on a busy file system say, give more. `--poll` is the time between two looks at `--watch`
(default 1 second; the C++ version's was 2). A file has to be the same at two looks at least, so with a long
`--poll` it is processed later. `--done` and `--pid` are still looked at each second, `--idle` only after a look.

A simulation can also say itself that a file is whole, with a marker: `--marker '{path}.done'` waits for
`s_1.vti.done` before it takes `s_1.vti`, and then takes it at the next look, whatever `--settle` (which is refused
then). In the pattern `{path}` is the path of the file, `{dir}` its directory, `{stem}` its name without what
follows the last dot (`wrfout` for `wrfout.0001`: that would be one marker for all) and `{step}` (or `{step:04d}`)
its step; a relative path counts from where the run is started. With
`{dir}/{stem}` alone, give a `--files` pattern that matches only the files.

- The simulation has to write the marker after the file and all its pieces; one that is more than a second older
  than the file or one of its pieces does not count. Of VTK's files the content is looked at, too.
- A marker is for one writing: for a file that is written again, or changed in any other way (see above), it has
  to be written, or touched, again, too; else the file waits, and is named at the end. Where the file system keeps
  times in whole seconds, one that is written again in the same second may look the same.
- If the marker alone is touched, the file is processed again. So write it at once (an empty file, say, or one
  that is renamed): one that gets its content later may count twice.
- A simulation that writes each step over the one before does not know when that one has been processed: the old
  marker may then be taken for the new content. That is safe only if the steps are far apart.
- Markers in `--watch` are not processed. But one whose file is not there is itself taken for a file and waited
  for, or counted as failed by `--replay`: give a `--files` pattern that matches only the files to avoid that.
- `--replay` needs the markers as well. A file of `--initial` does not, and its first marker, if that comes later,
  says nothing new.
- Why a file is still waited for is shown with `--verbosity debug`.

`--policy` says which files in `--watch` to process, if the scripts cannot keep up with the simulation or need
not see all: `all`; `latest`, of those that are whole at the same look only the last one in step order (if that
one cannot be processed, the one before it); or `every:N`, the first file and then each Nth (of the files as
they become whole, not of the step numbers; if one of these fails, no other takes its place). A file that is
skipped is no failure. Files without a step in the name are numbered before any are skipped, so there are gaps
in the numbers; one that changed when its turn came keeps its number, unless a file with that step in its name
has come since. The files of `--initial` are all processed.

The run stops when the `--done` file appears or is touched, when the process `--pid` (on the same computer) has
ended, or when no new file has come for `--idle` seconds, whichever is first. `--idle` counts from the first new
file, and anew whenever one that is not whole yet changes (of a parallel file: its header). If the simulation may
fail before it writes its first file, give `--pid` or `--done` too, or the run never stops. Time in which the file
system hangs or the directory cannot be listed does not count as time without a new file, but the run also stops
if the directory cannot be listed for `--idle` seconds.

Files that are there at the stop are still processed (if the directory cannot be listed then, those that are there
once it can); what is written again after that does not count. As a file may be missing for a moment, there is a
second look, at most a second after the files of the first are processed (not after a signal to the program); a file
of which the first did not find all may still count then. The run waits for those that are not whole yet, and for
those that were deleted when their turn came, until none has become whole for `--drain-timeout` seconds (60 more
than `--settle`, without the time that a look at a slow file system takes); each one left then is named and the exit
status is 1. If the directory itself cannot be listed any more, the run tries again for as long, then names it and
ends with status 1, or only with a warning if it is gone and nothing else was left. So move or delete it only after
the run has ended. It also waits for a processed file that is not there any more, or not all of its pieces, but has
a further signal (see `input.output_ready_signal` below): that may be a late one, and the file was deleted, or the
file was written again and NFS does not show it yet. If it does not come back, that is only a warning: the exit
status stays 0. A new file is run as soon as it is whole, so a step may come before an earlier one that took longer
to write; only files found whole at the same time are in step order, after those that had changed when their turn
came.

SIGTERM (`kill`, the end of a job) and Ctrl-C end a run after the step that is being processed, with
Catalyst closed as usual: a script can still write its last output. The first file that was not processed
is named, with the number of the others, and the exit status is then 1. A second signal, a second or more
later, ends the run at once; a step that hangs inside VTK or ParaView needs `kill -9`. A script that sets
its own handler for these signals takes them away. The signal has to reach the process that runs the script.
In the ParaView that Kitware offers for download, `pvbatch` only starts that one, `pvbatch-real`: a `kill` of
`pvbatch` does not end the run, and spoils its exit status. Use `kill $(cat ready)` on the same computer, as the
`--ready-file` holds the right number; without that file, signal `pvbatch-real`. Ctrl-C reaches both: the run
ends well, but the exit status there is that of the signal (130).
Open MPI's `mpirun` does not wait for the step: it kills the run about 2 seconds after it gets a signal.
There, touch the `--done` file to end a run well.

In a job script, start the simulation only when new files are noticed (`--ready-file`), or its first
files count as old:

```
mkdir -p out; rm -f ready finished
pvbatch --sym run_inshimtu2.py --watch out --done finished --ready-file ready \
    --scripts pipeline.py --catalyst_lib $PARAVIEW_INSTALL/lib/catalyst &
until [ -e ready ]; do kill -0 $! || exit 1; sleep 1; done    # (it may have stopped with an error)
./simulation; rc=$?; touch finished
wait $! && exit $rc
```

`--config FILE` reads the options from a JSON file of the C++ version (`testing/configs/` has examples).
An option on the command line replaces the one in the file, a list as a whole. Relative paths count from
the directory where the run is started. `pipelines`, `pipeline.commands` and
`control.delete_processed_input_files` come in later steps: a file that uses them is refused.
`input.output_ready_signal` is another way to name markers: `match_regex` is applied to the whole path of each
file in the directory, and if it matches, `replace_formatstr` makes of it the path of the file that is whole (`$1`
is the first group). The regex should cover the whole path: what it does not match is left out of the result.
A file may have more than one signal: the first one for a writing counts, and the others say nothing new. If the
file is then written again, one of them has to be written again, or a further one (`step_1.ok` after `step_0.ok`,
say). If the last writing of a file that is there at the start has no signal yet, the first one that comes counts
(for such a file, one that is only a little older is taken for that of the writing before; but one with the same
time, to the second where the file system keeps whole seconds, for its own). If the regex of `--files` finds the
step only in the signals' names, it is that of the signal for this writing (of more than one, the highest). A
signal given with `--initial` stands for its file, and tells its step, too.
`input.watch.files_regex` has to match the names of the markers: else each file waits for its marker until the end.

`--verbosity LEVEL` says more or less, with the C++ version's levels: `trace`, `debug`, `info`, `warning`
(the default), `error`, `fatal`. `info` adds what each file holds and how long it took to read it and to
run the scripts, `debug` why a file is still waited for. The lines on the progress of the run come at
`warning`, too, unless `--quiet` is given. Warnings and errors go to standard error.

`--pause 30` waits before the first step, for ParaView to connect. Exit status: 0 if every file was
processed that the run was to process, 1 if not, if it followed a directory without a new file (unless a
signal ended it after files of `--initial`) or if the run could not start, 2 for a mistake on the command
line or in the `--config` file.

- **Step:** the number the group `step` of `--files` (or its first group without a name) finds
  in the file's name. A file without one gets the next number that no file has in its name, so without such
  a group the files are numbered 0, 1, 2 and so on, as in the C++ version.
  A run that follows a directory cannot know the names to come: if the simulation writes the step
  that a file of `--initial` without one was given, both run as that step, and the log says so.
- **Time:** the pattern's group `time`, else step times `--dt`, else the time stored in the
  file (field data `TimeValue`, `TIME` or `time`), else the step.

## Different from the C++ version on purpose

- A new file is processed as soon as it is whole. The C++ version did not look whether it was: it could
  read one that was half written, and kept the first one back until there was a second.
- The files written just before the done file are processed. They could be lost.
- The done file need not be there at the start; without it the C++ version ended at once. It counts as soon as
  it is written or touched after the start; before the C++ version's first look that was lost.
- A new file is one that was not there at the start or has changed since, whatever its time stamp says: one
  that is moved or copied in with an old time counts, too. `touch` is enough.
  The C++ version processed each name once: what was written over a processed file was lost.
- In a `--config` file a value of the wrong kind is an error; the C++ version passed over most of them. So
  is a key that is there twice; it took the first one. A key that is not known has no effect, as before,
  but is named.
- The lines about each step are always printed, unless `--quiet` is given. VTK's and ParaView's own
  messages go to standard error; they went only to `everything.log`, which grew with each run, and
  `latest_readable.log`. A `--verbosity` that does not exist is an error; it meant
  everything, and so did leaving the option out.
- A file that is written again while it waits for its turn, or deleted and written anew, is waited for again,
  until it is whole. A file that failed counts as failed also if it is written again and then processed.
- With `input.output_ready_signal` a file is processed only once its signal is there. The C++ version also took
  it without one, as soon as there was a second file. The file that a signal names may have any name and be in
  any directory; the C++ version passed over it unless it was in the watched directory and matched `files_regex`.
  In `replace_formatstr` only `$1` (or `${1}`, `\1`), `$&` and `$$` are special; other forms are refused.
- Without `--files` every file in `--watch` counts; the C++ version then followed nothing.
- Files found at the same time come in the order of their numbers, `s_9` before `s_10`; it was the order of
  the text.
- The done file may be in the directory that is followed, if its name does not match `--files`. The C++ version
  then did not follow that directory.
- A run that follows a directory and processes no new file ends with status 1: the pattern or the directory
  is probably wrong, or the simulation failed. It was 0.
- A directory that cannot be listed ends the run at the start, and so does a file in it that matches but
  cannot be looked at; later both are tried again.
- One piece of a larger image is drawn at its own place, not at the origin.
- A bit array, a string array, an array without a name or a `/` in a name does not cost the
  whole mesh.
- Rotated image data (a direction matrix other than the identity) is refused. It was drawn
  unrotated, in the wrong place.
- A `/` in the name of field data becomes `_`: `wind/u` and `wind/v` arrive as `wind_u` and
  `wind_v`, not as one array `wind` (with a further `_` if there is an array of that name).
- Two scripts with the same file name in different directories both run (only the last one
  did). Several scripts or sets of variables could crash, depending on the data.
- A script that is not there stops the run at the start, and one that fails ends it, for the
  other scripts too: ParaView never runs a failed script again. The C++ version went on
  without it, and said that a script was not there only in its log file.
- A step number ParaView's 32-bit timestep cannot hold is refused, not wrapped.
- A file that cannot be read whole (one piece missing, say) fails: it is not passed to the
  scripts in part, and the exit status is 1. The rest is still processed.
- The time stored in a file is used; the C++ version always gave the step's number.
- The step can come from the file's name. A second file with the same step fails, as its output
  would replace the first one's: check which group of an older `--files` pattern comes first.
- The files of `--initial` are taken in the order given, not sorted by path, and all of them:
  with `--watch` and `--files`, the C++ version skipped those in another directory and those
  that did not match, without a word.
- Without `--variables` the scripts get all the data; they got none.
- `.pvtr` files are read. The C++ version had no reader for them.
- `--replay` with nothing in `--watch` that matches stops the run, also with `--initial`: it is
  most likely a typing error. A link to a file that is gone fails; it was passed over.
- A pipe or a device given as a file to `--initial` or as a script is refused: the run could wait on
  it for ever. In `--watch` it is passed over, as before.
- A file with several time steps in it is refused. Only its first was used, without a word.
- The last step stays in memory until the scripts have run on the next one: allow for two steps.
  It was freed at once, and a script that used it in `catalyst_finalize` got garbage or crashed.

## Limits

- A file that is deleted before it is whole, or before its turn comes, and does not come back, is not processed.
  In the first case a warning names it, in the second the run ends with status 1. A file that comes and goes
  between two looks, or while a script runs, is not noticed.
- A file that was processed, or was there at the start, and is not found at the first look after the stop, but is
  written again at a later one, is not processed, and nothing says so: it may have been deleted before the stop and
  written after it.
- With `input.output_ready_signal`, two signals that lead to the same file outside `--watch` by two paths, one of
  them through a link, stand for two files: it is processed twice.
- A simulation that writes a `.pvti` file and its pieces over those of the step before should take less than
  `--settle` seconds from one of them to the next. Else a step is also processed with some of the pieces still
  old, and again when they are new; if the name has no step, each of these gets a number.
- The scripts must not write files that match `--files` into `--watch`: they would be processed, too, and the
  run might never end. (Without `--files` every file matches.)
- Give each run of a simulation an empty directory. If it writes over the files of an earlier run, and a `.pvti`
  file more than `--settle` seconds before one of its pieces, the step is processed with the old piece, which is
  whole and does not change, and once more when the new one is there. Of a `.pvti` file that was there at the
  start, and is not written again itself, new pieces are not noticed.
- The simulation may run on another node if the directory is on Lustre or NFS. On Lustre, a run on one compute
  node followed a writer on another: each file was processed once, whole, 2 to 5 seconds after it was closed.
  On NFS (version 3, between two nodes) only the look for new files was tested: it saw what was written
  before. That is not so if it is mounted with `nocto` or a long `actimeo`. Of the pieces of a `.pvti` file,
  NFS may show a writing up to a minute late: one just before the stop may be missed, unless the file is the
  last one processed. With `--marker`, so may a file that is deleted and written anew just before the stop, if NFS
  shows its marker first.
- One process only: a run with several MPI ranks stops at the start. They come in a later step.
- A script cannot have the name of a Python module that is loaded, such as `json.py`,
  `signal.py` or `catalyst.py`: ParaView would run that module in its place. The run stops and says so. Which
  others are loaded (`queue`, say) depends on the Python. The C++ version could run some of
  these, as it loaded fewer modules.
- An array whose length does not fit the mesh is refused: ParaView would drop the whole mesh,
  and Catalyst still report success.
- Point and cell arrays that are strings, and arrays without a name, are not passed.
- Field data (the file's time, for example) is passed, but only the first string of an array of
  strings.
- A script does not get the names of a vector's components, nor the start of the index range of
  a piece (it starts at 0; its place is right). An array that is both the active scalars and the
  active vectors is only the scalars.
- A script that keeps a step's data for a later one needs a `DeepCopy`: the memory is used again.
  Its `catalyst_finalize` can still use the last step's data, but not the `time`, `timestep` and
  `cycle` that ParaView adds to it, and only if its `catalyst_execute` updated its filters in
  that step: if not, ParaView can crash as it updates them there. The C++ version had this limit too.
- Several time steps in one piece of a `.pvti` or `.pvtr` are not noticed: the first is used. Nor
  is a piece that is a pipe: VTK's reader waits on it.
- A damaged file ends the whole run, not only its step, if it asks for more memory than there is
  or if VTK's reader crashes on it (as on an empty `.vtr` without coordinates).
- Patterns are Python's. Boost's `[[:digit:]]`, `\<` and the like are translated or refused, and
  a named group is written `(?P<time>...)`.
- A script path or argument with an accent needs a UTF-8 locale (`LC_ALL=C.UTF-8`).

## Tests

They need ParaView's Python and Catalyst 2 built with its Python bindings
(`CATALYST_WRAP_PYTHON=ON`); without them they skip. Their temporary directory has to be
on a file system with file times finer than a second. Copy `tests/env.sh.example` to
`tests/env.sh`, edit it, then:

```
pip install --target ~/pytest-site pytest      # ParaView's Python has no pytest
source tests/env.sh
export PYTHONPATH=~/pytest-site:$PYTHONPATH
pvpython -m pytest tests
```
