"""Describe VTK data sets as Conduit Mesh Blueprint for ParaView Catalyst 2.

Field arrays are passed without a copy (``set_external``) wherever VTK's memory
layout matches Blueprint's; the caller must keep the returned list of arrays
alive until ``catalyst.execute`` returns.

Supported: image data (uniform) and rectilinear grids. A script sees the data
as the file has it: the arrays' names, the active ones (scalars, vectors and so
on), the ghost arrays and the field data. Point and cell arrays that are not
numeric (strings) are skipped; bit arrays are passed one byte per bit.
"""
import json
import re

import numpy as np


def vtk_to_numpy(array):
    # VTK is imported on first use: this module can be imported without it
    from vtkmodules.util.numpy_support import vtk_to_numpy as convert
    if array.GetDataType() == 1:             # VTK_BIT
        # numpy_support unpacks one bit per tuple, so it fails for several
        # components: every stored bit, one byte each, in VTK's order (tuple
        # by tuple, the most significant bit of each byte first)
        tuples, comps = array.GetNumberOfTuples(), array.GetNumberOfComponents()
        bits = np.unpackbits(np.frombuffer(array, dtype=np.uint8))[:tuples * comps]
        return bits.reshape(tuples, comps) if comps > 1 else bits
    if not array.HasStandardMemoryLayout():  # one array per component, say
        from vtkmodules.vtkCommonCore import vtkDataArray
        plain = vtkDataArray.CreateDataArray(array.GetDataType())
        plain.DeepCopy(array)
        array = plain
    values = convert(array)
    # 64-bit integers come as numpy's "long long" (VTK's IdType, Int64 and
    # UInt64 arrays), which Conduit refuses; the "long" of the same size is
    # the same memory (a view, not a copy)
    for kind, same in (("q", np.dtype("l")), ("Q", np.dtype("L"))):
        if values.dtype.char == kind and same.itemsize == values.dtype.itemsize:
            values = values.view(same)
    return values

COMPONENT_NAMES = {2: "xy", 3: "xyz"}


class UnsupportedData(Exception):
    """The data object has no Blueprint description here."""


def describe(ds, mesh):
    """Fill ``mesh`` (a single-domain Blueprint mesh) from a VTK data set.

    Returns the arrays the node refers to without copying.
    """
    mesh.reset()          # nothing of an earlier data set stays
    keep = []
    if ds.IsA("vtkImageData"):
        _image(ds, mesh)
    elif ds.IsA("vtkRectilinearGrid"):
        keep += _rectilinear(ds, mesh)
    else:
        raise UnsupportedData(f"no Blueprint description for {ds.GetClassName()}")
    keep += _fields(ds, mesh)
    keep += _field_data(ds, mesh)
    return keep


def _text(name):
    """A name VTK gives: bytes when it is not UTF-8 (an old file's Latin-1)."""
    return name.decode("latin-1") if isinstance(name, bytes) else name


def _text_node(key, text):
    """A node with ``text`` as its child ``key``. The Python bindings end the
    process on text outside ASCII, but Conduit itself takes it, from JSON."""
    import catalyst_conduit as conduit
    n = conduit.Node()
    conduit.Generator(json.dumps({key: text}), "json").walk(n)
    return n


def _one_level(name):
    """A name that is one level of a Conduit path: "/" separates levels, "."
    and ".." would mean this node and its parent there."""
    name = name.replace("/", "_")
    return name if name.strip(".") else name.replace(".", "_")


def _path_safe(name):
    """A name the Python bindings take in a path: one level, and ASCII."""
    return re.sub(r"[^\x20-\x7e]", "_", _one_level(name))


def _image(ds, mesh):
    ext = ds.GetExtent()
    dims = [ext[1] - ext[0] + 1, ext[3] - ext[2] + 1, ext[5] - ext[4] + 1]
    spacing = ds.GetSpacing()
    origin = [ds.GetOrigin()[i] + ext[2 * i] * spacing[i] for i in range(3)]
    if ds.GetDirectionMatrix() is not None and not ds.GetDirectionMatrix().IsIdentity():
        raise UnsupportedData("image data with a non-identity direction matrix")
    cs = mesh["coordsets/coords"]
    cs["type"] = "uniform"
    for k, d, o, s, n in zip("ijk", dims, origin, spacing, ("dx", "dy", "dz")):
        cs[f"dims/{k}"] = d
        cs[f"origin/{'xyz'['ijk'.index(k)]}"] = o
        cs[f"spacing/{n}"] = s
    topo = mesh["topologies/mesh"]
    topo["type"] = "uniform"
    topo["coordset"] = "coords"


def _rectilinear(ds, mesh):
    keep = []
    cs = mesh["coordsets/coords"]
    cs["type"] = "rectilinear"
    for axis, arr, n in zip("xyz", (ds.GetXCoordinates(), ds.GetYCoordinates(), ds.GetZCoordinates()),
                            ds.GetDimensions()):
        if n and arr.GetNumberOfTuples() != n:
            raise UnsupportedData(f"{arr.GetNumberOfTuples()} {axis} coordinates for {n} points along {axis}")
        values = vtk_to_numpy(arr)[:n]              # (a new, empty grid has one: ParaView would make a point of it)
        keep.append(values)
        cs[f"values/{axis}"].set_external(values)
    topo = mesh["topologies/mesh"]
    topo["type"] = "rectilinear"
    topo["coordset"] = "coords"
    return keep

GHOSTS = "vtkGhostType"


def _fields(ds, mesh):
    keep = []
    for assoc, fd, count in (("element", ds.GetCellData(), ds.GetNumberOfCells()),
                             ("vertex", ds.GetPointData(), ds.GetNumberOfPoints())):
        for i in range(fd.GetNumberOfArrays()):
            arr = fd.GetArray(i)  # None for non-numeric arrays
            if arr is None or not arr.GetName():
                continue
            name = _text(arr.GetName())
            if arr.GetNumberOfTuples() == 0:
                continue             # nothing in it: ParaView skips it too
            if arr.GetNumberOfTuples() != count:
                # ParaView would drop the whole mesh, and Catalyst still return success
                raise UnsupportedData(f"array {name!r} has {arr.GetNumberOfTuples()} values "
                                      f"for {count} {'points' if assoc == 'vertex' else 'cells'}")
            path = _path_safe(name)
            if mesh.has_path(f"fields/{path}"):
                path += f"_{assoc}"      # a cell array has this name already
            while mesh.has_path(f"fields/{path}"):
                path += "_"
            f = mesh[f"fields/{path}"]
            f["association"] = assoc
            f["topology"] = "mesh"
            f["volume_dependent"] = "false"
            if path != name:
                f.update(_text_node("display_name", name))       # what ParaView calls it
            keep += _values(f["values"], arr)
            active = fd.IsArrayAnAttribute(i)
            if active >= 0:
                role = fd.GetAttributeTypeAsString(active)
            elif name == GHOSTS:
                role = "Ghosts"
            else:
                continue
            mesh[f"state/metadata/vtk_fields/{path}/attribute_type"] = role
    return keep


def _values(node, arr):
    """Point ``node`` at the values of ``arr``."""
    values = vtk_to_numpy(arr)
    ncomp = arr.GetNumberOfComponents()
    if ncomp == 1:
        node.set_external(values)
        return [values]
    names = COMPONENT_NAMES.get(ncomp) or [f"c{c}" for c in range(ncomp)]
    for c, cname in enumerate(names):
        # a stride through VTK's array: ParaView then builds its usual array
        # type; from one array per component it builds another, which some
        # filters cannot read (Python Calculator)
        node[cname].set_external(values[:, c])
    return [values]


def _field_data(ds, mesh):
    """Field data (the file's TimeValue, say). There is no display name for
    it, so its name is the path: one that is not one level of a path is
    changed, to a name no other array has. ParaView takes one string per
    name."""
    keep = []
    fd = ds.GetFieldData()
    arrays = [fd.GetAbstractArray(i) for i in range(fd.GetNumberOfArrays())]
    arrays = [a for a in arrays if a.GetName() and a.GetNumberOfTuples() > 0]
    used = {_text(a.GetName()) for a in arrays}
    for arr in arrays:
        real = _text(arr.GetName())
        name = _one_level(real)
        while name != real and name in used:
            name += "_"
        used.add(name)
        if arr.IsA("vtkStringArray"):
            mesh["state/fields"].update(_text_node(name, _text(arr.GetValue(0))))
        elif arr.IsA("vtkDataArray"):
            n = _text_node(name, "")
            keep += _values(n.child(0), arr) + [n]
            mesh["state/fields"].update_external(n)
    return keep
