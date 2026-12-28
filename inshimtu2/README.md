# Inshimtu 2

The Python rewrite of Inshimtu, on Catalyst 2's own Python bindings: no C++ of its
own to build, no Boost. It is added here in small steps. Until the last one the C++
version in `source/` stays the one to use; its README is [the one at the top](../README.md).

## What is here so far

- `blueprint.py`: image data and rectilinear grids described as Conduit Mesh
  Blueprint, which is what Catalyst 2 takes. Fields are not copied where VTK's
  memory layout allows it. A script sees the data as the file has it: names (accents and `/`
  too), active scalars and vectors, ghosts, field data.
- `catalyst_driver.py`: starts Catalyst with the scripts and runs them on each step.
  As in the C++ version, the channel is `mainGrid` and each script gets
  `--channel-name=mainGrid` and one `--variable-N=` per set of variables
  (`paraview.catalyst.get_args()`). Start Python with `pvbatch --sym`: ParaView then runs as
  it did under the C++ version. With `pvpython` a script's render window opens on the screen.

## Different from the C++ version on purpose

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

## Limits

- A script cannot have the name of a Python module that is loaded, such as `json.py`,
  `signal.py` or `catalyst.py`: ParaView would run that module in its place. The run stops and
  says so. The C++ version could run some of these, as it loaded fewer modules.
- An array whose length does not fit the mesh is refused: ParaView would drop the whole mesh,
  and Catalyst still report success.
- Point and cell arrays that are strings, and arrays without a name, are not passed.
- Field data (the file's time, for example) is passed, but only the first string of an array of
  strings.
- A script path or argument with an accent needs a UTF-8 locale (`LC_ALL=C.UTF-8`).

## Tests

They need ParaView's Python and Catalyst 2 built with its Python bindings
(`CATALYST_WRAP_PYTHON=ON`); without them they skip. Copy `tests/env.sh.example` to
`tests/env.sh`, edit it, then:

```
pip install --target ~/pytest-site pytest      # ParaView's Python has no pytest
source tests/env.sh
export PYTHONPATH=~/pytest-site:$PYTHONPATH
pvpython -m pytest tests
```
