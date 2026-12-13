"""Describe VTK data objects as Conduit Mesh Blueprint for ParaView Catalyst 2.

Field arrays are passed without a copy (``set_external``) wherever VTK's memory
layout matches Blueprint's; the caller must keep the returned list of arrays
alive until ``catalyst.execute`` returns.

Supported: image data (uniform), rectilinear grids, structured grids, unstructured
grids and poly data (one cell shape, or mixed shapes). A composite data set
(multiblock, partitioned) becomes one mesh per non-empty leaf, for Catalyst's
``multimesh`` channel type. Arrays that are not numeric (strings, bits) are skipped.

ParaView's ``mesh`` channel takes one domain per rank, so each rank describes the
single data set it read; a rank with no data describes an empty mesh.
"""
import re

import numpy as np


def vtk_to_numpy(array):
    # VTK is imported on first use, so the command line works without it.
    from vtkmodules.util.numpy_support import vtk_to_numpy as convert
    return convert(array)

# VTK cell type -> Blueprint shape name. The ids double as the shape_map values,
# which is what ParaView's Conduit source expects for mixed topologies.
VTK_SHAPES = {
    1: "point",       # VTK_VERTEX
    3: "line",        # VTK_LINE
    5: "tri",         # VTK_TRIANGLE
    7: "polygonal",   # VTK_POLYGON
    9: "quad",        # VTK_QUAD
    10: "tet",        # VTK_TETRA
    12: "hex",        # VTK_HEXAHEDRON
    13: "wedge",      # VTK_WEDGE
    14: "pyramid",    # VTK_PYRAMID
}

COMPONENT_NAMES = {2: "xy", 3: "xyz"}


class UnsupportedData(Exception):
    """The data object, or part of it, has no Blueprint description here."""


def describe(ds, mesh):
    """Fill ``mesh`` (a single-domain Blueprint mesh) from a plain VTK data set.

    Returns the arrays the node refers to without copying.
    """
    if ds.IsA("vtkCompositeDataSet"):
        raise UnsupportedData("composite data: use describe_meshes")
    return _describe_dataset(ds, mesh)


def describe_empty(mesh):
    """A valid mesh with no points, for a rank that has no data this step."""
    keep = []
    cs = mesh["coordsets/coords"]
    cs["type"] = "explicit"
    for axis in "xyz":
        a = np.zeros(0, dtype=np.float64)
        keep.append(a)
        cs[f"values/{axis}"].set_external(a)
    topo = mesh["topologies/mesh"]
    topo["type"] = "unstructured"
    topo["coordset"] = "coords"
    topo["elements/shape"] = "point"
    conn = np.zeros(0, dtype=np.int64)
    keep.append(conn)
    topo["elements/connectivity"].set_external(conn)
    return keep


def describe_meshes(data, node):
    """Fill ``node`` with one mesh per non-empty leaf of a composite data set,
    named after the block (``block_N`` if it has no name)."""
    keep = []
    used = set()
    for index, name, leaf in leaves(data):
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", name) if name else f"block_{index}"
        while name in used:
            name += "_"
        used.add(name)
        keep += _describe_dataset(leaf, node[name])
    if not used:
        raise UnsupportedData("composite data set has no non-empty leaves")
    return keep


def leaves(data):
    """Yield ``(flat index, name, data set)`` for each non-empty leaf."""
    from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet
    it = data.NewIterator()
    it.SkipEmptyNodesOn()
    it.InitTraversal()
    while not it.IsDoneWithTraversal():
        leaf = it.GetCurrentDataObject()
        if leaf is not None and leaf.IsA("vtkDataSet") and leaf.GetNumberOfPoints() > 0:
            name = None
            if it.HasCurrentMetaData():
                md = it.GetCurrentMetaData()
                if md.Has(vtkCompositeDataSet.NAME()):
                    name = md.Get(vtkCompositeDataSet.NAME())
            yield it.GetCurrentFlatIndex(), name, leaf
        it.GoToNextItem()


def _describe_dataset(ds, mesh):
    keep = []
    if ds.IsA("vtkImageData"):
        _image(ds, mesh)
    elif ds.IsA("vtkRectilinearGrid"):
        keep += _rectilinear(ds, mesh)
    elif ds.IsA("vtkStructuredGrid"):
        keep += _explicit_coords(ds, mesh)
        ext = ds.GetExtent()
        dims = [ext[1] - ext[0] + 1, ext[3] - ext[2] + 1, ext[5] - ext[4] + 1]
        topo = mesh["topologies/mesh"]
        topo["type"] = "structured"
        topo["coordset"] = "coords"
        for k, d in zip("ijk", dims):
            if d > 1:
                topo[f"elements/dims/{k}"] = d - 1
    elif ds.IsA("vtkUnstructuredGrid"):
        keep += _explicit_coords(ds, mesh)
        keep += _unstructured(ds, mesh)
    elif ds.IsA("vtkPolyData"):
        ug = _polydata_to_unstructured(ds)
        keep += _explicit_coords(ug, mesh)
        keep += _unstructured(ug, mesh)
        keep.append(ug)  # its arrays are referenced below
        ds = ug
    else:
        raise UnsupportedData(f"no Blueprint description for {ds.GetClassName()}")
    keep += _fields(ds, mesh)
    return keep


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
    for axis, arr in zip("xyz", (ds.GetXCoordinates(), ds.GetYCoordinates(), ds.GetZCoordinates())):
        values = np.ascontiguousarray(vtk_to_numpy(arr), dtype=np.float64)
        keep.append(values)
        cs[f"values/{axis}"].set_external(values)
    topo = mesh["topologies/mesh"]
    topo["type"] = "rectilinear"
    topo["coordset"] = "coords"
    return keep


def _explicit_coords(ds, mesh):
    pts = ds.GetPoints()
    if pts is None:
        raise UnsupportedData(f"{ds.GetClassName()} has no points")
    xyz = vtk_to_numpy(pts.GetData())
    cs = mesh["coordsets/coords"]
    cs["type"] = "explicit"
    keep = []
    for i, axis in enumerate("xyz"):
        col = np.ascontiguousarray(xyz[:, i])  # Blueprint wants one array per axis
        keep.append(col)
        cs[f"values/{axis}"].set_external(col)
    return keep


def _polydata_to_unstructured(pd):
    """Poly data as an unstructured grid. Strips, and polygons mixed with other
    shapes (which Blueprint's mixed topology cannot hold), are triangulated."""
    from vtkmodules.vtkFiltersCore import vtkAppendFilter, vtkTriangleFilter

    def append(src):
        af = vtkAppendFilter()
        af.SetInputData(src)
        af.Update()
        return af.GetOutput()

    ug = append(pd)
    types = set(np.unique(vtk_to_numpy(_cell_types(ug)))) if ug.GetNumberOfCells() else set()
    if 6 in types or (7 in types and len(types) > 1):   # VTK_TRIANGLE_STRIP, VTK_POLYGON
        tf = vtkTriangleFilter()
        tf.SetInputData(pd)
        tf.Update()
        ug = append(tf.GetOutput())
    return ug


def _cell_types(ug):
    try:
        arr = ug.GetCellTypes()          # VTK >= 9.6 returns the array
        if arr is not None and arr.IsA("vtkDataArray"):
            return arr
    except TypeError:
        pass
    return ug.GetCellTypesArray()        # older VTK


def _unstructured(ug, mesh):
    cells = ug.GetCells()
    conn = np.ascontiguousarray(vtk_to_numpy(cells.GetConnectivityArray()), dtype=np.int64)
    offsets = vtk_to_numpy(cells.GetOffsetsArray()).astype(np.int64)
    types = vtk_to_numpy(_cell_types(ug)).astype(np.int64)
    if types.size == 0:
        raise UnsupportedData("unstructured grid with no cells")
    unknown = sorted(set(np.unique(types)) - set(VTK_SHAPES))
    if unknown:
        raise UnsupportedData(f"VTK cell types {unknown} have no Blueprint shape here")
    topo = mesh["topologies/mesh"]
    topo["type"] = "unstructured"
    topo["coordset"] = "coords"
    sizes = np.ascontiguousarray(np.diff(offsets))
    starts = np.ascontiguousarray(offsets[:-1])
    keep = [conn, sizes, starts]
    present = np.unique(types)
    if present.size == 1:
        shape = VTK_SHAPES[int(present[0])]
        topo["elements/shape"] = shape
        topo["elements/connectivity"].set_external(conn)
        if shape == "polygonal":
            topo["elements/sizes"].set_external(sizes)
            topo["elements/offsets"].set_external(starts)
        return keep
    if 7 in present:
        raise UnsupportedData("polygons mixed with other cell shapes")
    topo["elements/shape"] = "mixed"
    for t in present:
        topo[f"elements/shape_map/{VTK_SHAPES[int(t)]}"] = int(t)
    shapes = np.ascontiguousarray(types)
    keep.append(shapes)
    topo["elements/shapes"].set_external(shapes)
    topo["elements/sizes"].set_external(sizes)
    topo["elements/offsets"].set_external(starts)
    topo["elements/connectivity"].set_external(conn)
    return keep


def _fields(ds, mesh):
    keep = []
    for assoc, fd in (("vertex", ds.GetPointData()), ("element", ds.GetCellData())):
        for i in range(fd.GetNumberOfArrays()):
            arr = fd.GetArray(i)  # None for non-numeric arrays
            if arr is None or not arr.GetName():
                continue
            values = vtk_to_numpy(arr)
            name = arr.GetName()
            if mesh.has_path(f"fields/{name}"):
                name += "_cell"          # a point array has this name already
            f = mesh[f"fields/{name}"]
            f["association"] = assoc
            f["topology"] = "mesh"
            f["volume_dependent"] = "false"
            ncomp = arr.GetNumberOfComponents()
            if ncomp == 1:
                values = np.ascontiguousarray(values)
                keep.append(values)
                f["values"].set_external(values)
                continue
            names = COMPONENT_NAMES.get(ncomp) or [f"c{c}" for c in range(ncomp)]
            for c, cname in enumerate(names):
                col = np.ascontiguousarray(values[:, c])
                keep.append(col)
                f[f"values/{cname}"].set_external(col)
    return keep
