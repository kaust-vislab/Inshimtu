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


def blocks(data):
    """This rank's blocks of a composite data set: ``[(key, name, data set or None)]``.

    The key identifies a block the same way on every rank that read the same
    file: the flat index in a multiblock tree, the partitioned data set's index
    in a collection. The partitions of one partitioned data set that a rank
    holds are merged into one data set, as ParaView wants one per mesh.
    """
    from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet
    out = []
    if data.IsA("vtkPartitionedDataSetCollection"):
        for i in range(data.GetNumberOfPartitionedDataSets()):
            md = data.GetMetaData(i) if data.HasMetaData(i) else None
            name = md.Get(vtkCompositeDataSet.NAME()) if md and md.Has(vtkCompositeDataSet.NAME()) else None
            out.append(((i,), name, _merge(data.GetPartitionedDataSet(i))))
        return out
    if data.IsA("vtkPartitionedDataSet"):
        return [((0,), None, _merge(data))]
    it = data.NewIterator()
    it.SkipEmptyNodesOff()
    it.InitTraversal()
    while not it.IsDoneWithTraversal():
        name = None
        if it.HasCurrentMetaData():
            md = it.GetCurrentMetaData()
            if md.Has(vtkCompositeDataSet.NAME()):
                name = md.Get(vtkCompositeDataSet.NAME())
        out.append(((it.GetCurrentFlatIndex(),), name, _non_empty(it.GetCurrentDataObject())))
        it.GoToNextItem()
    return out


def _non_empty(ds):
    if ds is None or not ds.IsA("vtkDataSet") or ds.GetNumberOfPoints() == 0:
        return ds if ds is not None and not ds.IsA("vtkDataSet") else None
    return ds


def _merge(pds):
    """One data set from the non-empty partitions of a partitioned data set."""
    if pds is None:
        return None
    parts = [p for p in (pds.GetPartition(i) for i in range(pds.GetNumberOfPartitions()))
             if _non_empty(p) is not None]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    from vtkmodules.vtkFiltersCore import vtkAppendFilter
    af = vtkAppendFilter()
    for p in parts:
        af.AddInputData(p)
    af.Update()
    return af.GetOutput()


def _path_safe(name):
    """A name that is one plain level of a Conduit path: "." and ".." would
    mean this node and its parent there."""
    return name if name.strip(".") else name.replace(".", "_")


def layout(per_rank):
    """The blocks every rank will send, in order: ``[(key, mesh name)]``, from
    each rank's ``[(key, name)]``. Names come from the file, else ``block_N``,
    made unique in key order, so every rank names every block the same."""
    names = {}
    for blist in per_rank:
        for key, name in blist:
            if names.get(key) is None:
                names[key] = name
    out, used = [], set()
    for key in sorted(names):
        name = names[key]
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", name) if name else "block_" + "_".join(map(str, key))
        name = _path_safe(name)
        while name in used:
            name += "_"
        used.add(name)
        out.append((key, name))
    return out


def describe_meshes(my_blocks, node, agreed):
    """Fill ``node`` with one mesh per block of the agreed layout: this rank's
    data for that block, or an empty mesh where it has none."""
    keep = []
    mine = {key: ds for key, _name, ds in my_blocks}
    for key, name in agreed:
        ds = mine.get(key)
        if ds is None:
            keep += describe_empty(node[name])
        else:
            keep += _describe_dataset(ds, node[name])
    return keep


def leaves(data):
    """Yield ``(flat index, name, data set)`` for each non-empty leaf."""
    for key, name, ds in blocks(data):
        if ds is not None:
            yield key[0], name, ds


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
        topo["coordset"] = "coords"
        if all(d <= 1 for d in dims):
            topo["type"] = "points"          # a single point has no structured cells
        else:
            topo["type"] = "structured"
            # elements over the axes with more than one point, in order: a grid
            # flat in j is numbered over i and k, which Blueprint calls i and j
            for k, d in zip("ijk", [d for d in dims if d > 1]):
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
    # VTK_POLY_VERTEX (2), VTK_POLY_LINE (4), VTK_TRIANGLE_STRIP (6), and VTK_POLYGON
    # (7) mixed with other shapes: split into vertices, lines and triangles
    if types & {2, 4, 6} or (7 in types and len(types) > 1):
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


# VTK cells that are another shape with their nodes in another order
REORDER = {
    8: (9, [0, 1, 3, 2]),                       # VTK_PIXEL -> quad
    11: (12, [0, 1, 3, 2, 4, 5, 7, 6]),         # VTK_VOXEL -> hex
}


def _reorder(conn, offsets, types):
    """Pixels and voxels as quads and hexes: same nodes, Blueprint's order."""
    old = conn
    conn = conn.copy()
    types = types.copy()
    for vtk_type, (shape, order) in REORDER.items():
        cells = np.nonzero(types == vtk_type)[0]
        if cells.size:
            start = offsets[cells][:, None]
            conn[(start + np.arange(len(order))).ravel()] = old[(start + np.asarray(order)).ravel()]
            types[cells] = shape
    return conn, types


def _point_cloud(ds, mesh):
    """Points with no cells (particles): one point element per point."""
    topo = mesh["topologies/mesh"]
    topo["type"] = "unstructured"
    topo["coordset"] = "coords"
    topo["elements/shape"] = "point"
    conn = np.arange(ds.GetNumberOfPoints(), dtype=np.int64)
    topo["elements/connectivity"].set_external(conn)
    return [conn]


def _unstructured(ug, mesh):
    cells = ug.GetCells()
    conn = np.ascontiguousarray(vtk_to_numpy(cells.GetConnectivityArray()), dtype=np.int64)
    offsets = vtk_to_numpy(cells.GetOffsetsArray()).astype(np.int64)
    types = vtk_to_numpy(_cell_types(ug)).astype(np.int64)
    if types.size == 0:
        if ug.GetNumberOfPoints() == 0:
            raise UnsupportedData("unstructured grid with no cells")
        return _point_cloud(ug, mesh)
    if np.isin(types, list(REORDER)).any():
        conn, types = _reorder(conn, offsets, types)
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
            # "/" separates levels in a Conduit path
            name = _path_safe(arr.GetName().replace("/", "_"))
            if mesh.has_path(f"fields/{name}"):
                name += "_cell"          # a point array has this name already
            while mesh.has_path(f"fields/{name}"):
                name += "_"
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
