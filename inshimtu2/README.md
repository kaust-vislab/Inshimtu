# Inshimtu 2

The Python rewrite of Inshimtu, on Catalyst 2's own Python bindings: no C++ of its
own to build, no Boost. It is added here in small steps. Until the last one the C++
version in `source/` stays the one to use; its README is [the one at the top](../README.md).

## What is here so far

- `blueprint.py`: image data and rectilinear grids described as Conduit Mesh
  Blueprint, which is what Catalyst 2 takes. Fields are not copied where VTK's
  memory layout allows it. A script sees the data as the file has it: names (accents and `/`
  too), active scalars and vectors, ghosts, field data.

## Different from the C++ version on purpose

- One piece of a larger image is drawn at its own place, not at the origin.
- A bit array, a string array, an array without a name or a `/` in a name does not cost the
  whole mesh.
- Rotated image data (a direction matrix other than the identity) is refused. It was drawn
  unrotated, in the wrong place.
- A `/` in the name of field data becomes `_`: `wind/u` and `wind/v` arrive as `wind_u` and
  `wind_v`, not as one array `wind` (with a further `_` if there is an array of that name).

## Limits

- An array whose length does not fit the mesh is refused: ParaView would drop the whole mesh,
  and Catalyst still report success.
- Point and cell arrays that are strings, and arrays without a name, are not passed.
- Field data (the file's time, for example) is passed, but only the first string of an array of
  strings.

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
