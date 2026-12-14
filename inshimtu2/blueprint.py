"""Describe VTK data objects as Conduit Mesh Blueprint for ParaView Catalyst 2.

Field arrays are passed without a copy (``set_external``) wherever VTK's memory
layout matches Blueprint's; the caller must keep the returned list of arrays
alive until ``catalyst.execute`` returns.

Supported: image data (uniform), rectilinear grids, structured grids, unstructured
grids and poly data (one cell shape, or mixed shapes). A composite data set
(multiblock, partitioned) becomes one mesh per non-empty leaf, for Catalyst's
``multimesh`` channel type. Arrays that are not numeric (strings) are skipped;
bit arrays are passed one byte per bit.

ParaView's ``mesh`` channel takes one domain per rank, so each rank describes the
single data set it read; a rank with no data describes an empty mesh.
"""
import re

import numpy as np


def vtk_to_numpy(array):
    # VTK is imported on first use, so the command line works without it.
    from vtkmodules.util.numpy_support import vtk_to_numpy as convert
    if array.GetDataType() == 1:             # VTK_BIT
        # numpy_support unpacks one bit per tuple, so it fails for several
        # components: every stored bit, one byte each, in VTK's order (tuple
        # by tuple, the most significant bit of each byte first)
        tuples, comps = array.GetNumberOfTuples(), array.GetNumberOfComponents()
        bits = np.unpackbits(np.frombuffer(array, dtype=np.uint8))[:tuples * comps]
        return bits.reshape(tuples, comps) if comps > 1 else bits
    values = convert(array)
    # 64-bit integers come as numpy's "long long" (VTK's IdType, Int64 and
    # UInt64 arrays), which Conduit refuses; the "long" of the same size is
    # the same memory (a view, not a copy)
    for kind, same in (("q", np.dtype("l")), ("Q", np.dtype("L"))):
        if values.dtype.char == kind and same.itemsize == values.dtype.itemsize:
            values = values.view(same)
    return values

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
    if data.IsA("vtkMultiBlockDataSet"):
        _walk(data, 0, None, out)
        return out
    it = data.NewIterator()                  # another composite (AMR, say): its leaves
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


def _walk(mb, index, parent_name, out):
    """Add the blocks of multiblock ``mb`` (flat index ``index``) to ``out``;
    the flat index after its subtree. Flat indices count every node, as VTK's
    iterators do. A multi-piece block (one block held by several ranks, as
    VTK's multiblock writers write it) is one block, its pieces merged, with
    the block's name; an unnamed block in a named one is named after it."""
    from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet
    for i in range(mb.GetNumberOfBlocks()):
        index += 1
        child = mb.GetBlock(i)
        name = None
        if mb.HasMetaData(i) and mb.GetMetaData(i).Has(vtkCompositeDataSet.NAME()):
            name = mb.GetMetaData(i).Get(vtkCompositeDataSet.NAME())
        if not name and parent_name:
            name = f"{parent_name}_{i}"
        if child is not None and child.IsA("vtkMultiBlockDataSet"):
            index = _walk(child, index, name, out)
        elif child is not None and child.IsA("vtkPartitionedDataSet"):
            # (vtkMultiPieceDataSet is one): its pieces count as nodes too
            out.append(((index,), name, _merge(child)))
            index += child.GetNumberOfPartitions()
        else:
            out.append(((index,), name, _non_empty(child)))
    return index


def _non_empty(ds):
    if ds is None or not ds.IsA("vtkDataSet") or ds.GetNumberOfPoints() == 0:
        return ds if ds is not None and not ds.IsA("vtkDataSet") else None
    return ds


def _merge(pds):
    """One data set from the non-empty partitions of a partitioned data set."""
    if pds is None:
        return None
    parts = []
    for i in range(pds.GetNumberOfPartitions()):
        # GetPartition() casts to vtkDataSet: a hyper-tree grid (or any other
        # data object) would come back as None and be sent as an empty block
        p = pds.GetPartitionAsDataObject(i)
        if p is not None and not p.IsA("vtkDataSet"):
            raise UnsupportedData(f"a {p.GetClassName()} partition: only data sets can be sent")
        if _non_empty(p) is not None:
            parts.append(p)
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    # the append filters keep only the arrays every partition has (with the
    # same components and type): an array on some partitions only would be
    # dropped unseen, and a script that does not ask for it would succeed
    first = _arrays(parts[0])
    passed = set(_arrays(parts[0], passed=True))     # (before any conversion)
    for p in parts[1:]:
        if _arrays(p) != first:
            raise UnsupportedData(
                "partitions with different point or cell arrays (merged, the arrays not on every "
                f"partition would be dropped): {_array_difference(first, _arrays(p))}")
    from vtkmodules.vtkFiltersCore import vtkAppendFilter, vtkAppendPolyData
    if any(p.GetNumberOfCells() for p in parts):
        # particles (points without cells) beside partitions with cells: each
        # point a vertex first, or after the append no element would hold
        # them (alone, they are sent as a point cloud)
        parts = [_as_vertices(p) if not p.GetNumberOfCells() else p for p in parts]
    if all(p.IsA("vtkPolyData") for p in parts):
        # stays poly data, so describe() splits its strips and lines and
        # triangulates its polygons over all the partitions together
        af = vtkAppendPolyData()
    else:
        af = vtkAppendFilter()
        # double coordinates: from images or rectilinear grids the filter
        # would make float ones (1e9 and 1e9 + 1 would be one x)
        af.SetOutputPointsPrecision(af.DOUBLE_PRECISION)
        # poly data among other grids: its shapes made Blueprint shapes first
        parts = [_polydata_to_unstructured(p, polygons=True) if p.IsA("vtkPolyData") else p
                 for p in parts]
        # which turns a split cell's bit arrays to bytes: every partition's
        # bits as bytes, or the append would drop arrays whose types differ
        parts = [_bits_as_bytes(p) for p in parts]
        first = {k: (c, 3 if t == 1 else t) for k, (c, t) in first.items()}
    for p in parts:
        af.AddInputData(p)
    af.Update()
    out = af.GetOutput()
    # what reaches Catalyst must have come through whole; arrays describe()
    # never passes (strings) are not checked again here
    kept = {k: v for k, v in first.items() if k in passed}
    if _arrays(out, passed=True) != kept:
        raise UnsupportedData("merging the partitions changed their arrays: "
                              f"{_array_difference(kept, _arrays(out, passed=True))}")
    return out


def _bits_as_bytes(ds):
    """``ds``, or a shallow copy with each bit array as unsigned chars (a
    byte per bit, as describe() passes them)."""
    from vtkmodules.util.numpy_support import numpy_to_vtk
    datas = (ds.GetPointData(), ds.GetCellData())
    if not any(d.GetArray(i) is not None and d.GetArray(i).GetDataType() == 1
               for d in datas for i in range(d.GetNumberOfArrays())):
        return ds
    out = ds.NewInstance()
    out.ShallowCopy(ds)
    for d in (out.GetPointData(), out.GetCellData()):
        for i in range(d.GetNumberOfArrays()):
            arr = d.GetArray(i)
            if arr is None or arr.GetDataType() != 1:
                continue
            new = numpy_to_vtk(np.ascontiguousarray(vtk_to_numpy(arr)), deep=1, array_type=3)
            new.SetName(arr.GetName())
            d.AddArray(new)                  # (replaces the one of that name, in place)
    return out


def _arrays(ds, passed=False):
    """{(point or cell, name): (components, type)} of a data set's arrays;
    with ``passed``, only those describe() passes on (named numeric arrays:
    string arrays, say, are not, and converting cells may drop them)."""
    out = {}
    for where, data in (("point", ds.GetPointData()), ("cell", ds.GetCellData())):
        for i in range(data.GetNumberOfArrays()):
            a = data.GetAbstractArray(i)
            if passed and (not a.GetName() or not a.IsA("vtkDataArray")):
                continue
            out[(where, a.GetName())] = (a.GetNumberOfComponents(), a.GetDataType())
    return out


def _array_difference(a, b):
    diff = sorted({k for k in a.keys() | b.keys() if a.get(k) != b.get(k)},
                  key=lambda k: (k[0], str(k[1])))
    return ", ".join(f"{where} array {name!r}" for where, name in diff)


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
    tried = {}                               # a name -> the last suffix it was given
    for key in sorted(names):
        name = names[key]
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", name) if name else "block_" + "_".join(map(str, key))
        name = _path_safe(name)
        base = name
        if name in used:
            # resume where this name's last duplicate stopped: 4000 blocks
            # named "wall" would otherwise retry every earlier suffix
            name = tried.get(base, base) + "_"
            while name in used:
                name += "_"
            tried[base] = name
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
        if all(d <= 1 for d in dims):
            # a single point: VTK gives it one (vertex) cell, which its cell
            # data needs; a structured topology has no cells there
            keep += _point_cloud(ds, mesh)
        else:
            topo = mesh["topologies/mesh"]
            topo["coordset"] = "coords"
            topo["type"] = "structured"
            # elements over the axes with more than one point, in order: a grid
            # flat in j is numbered over i and k, which Blueprint calls i and j
            for k, d in zip("ijk", [d for d in dims if d > 1]):
                topo[f"elements/dims/{k}"] = d - 1
    elif ds.IsA("vtkUnstructuredGrid"):
        ug = _normalize_unstructured(ds)
        keep += _explicit_coords(ug, mesh)
        keep += _unstructured(ug, mesh)
        if ug is not ds:
            keep.append(ug)  # its arrays are referenced below
            ds = ug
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


def _as_vertices(ds):
    """A cell-free point set as poly data with one vertex per point (its
    point arrays kept)."""
    from vtkmodules.vtkFiltersGeneral import vtkVertexGlyphFilter
    f = vtkVertexGlyphFilter()
    f.SetInputData(ds)
    f.Update()
    return f.GetOutput()


def _polydata_to_unstructured(pd, polygons=False):
    """Poly data as an unstructured grid. Strips, and polygons mixed with other
    shapes (which Blueprint's mixed topology cannot hold) or all polygons with
    ``polygons``, are triangulated; poly-vertices and polylines are split."""
    from vtkmodules.vtkFiltersCore import vtkAppendFilter

    def append(src):
        af = vtkAppendFilter()
        af.SetInputData(src)
        af.Update()
        return af.GetOutput()

    ug = append(pd)
    types = set(np.unique(vtk_to_numpy(_cell_types(ug)))) if ug.GetNumberOfCells() else set()
    # VTK_POLY_VERTEX (2), VTK_POLY_LINE (4) and VTK_TRIANGLE_STRIP (6) are
    # split into vertices, lines and triangles, and VTK_POLYGON (7) mixed with
    # other shapes triangulated, each piece carrying its cell's data. Not
    # vtkTriangleFilter: beside polygons it gives vertices and lines wrong or
    # uninitialised cell data (ParaView 6.2.1), and when every polygon is a
    # triangle it hands a polyline back whole with its cell data split (VTK 9.7)
    if types & {2, 4, 6}:
        ug = _split_cells(ug)
    if 7 in types and (len(set(np.unique(vtk_to_numpy(_cell_types(ug))))) > 1 or polygons):
        ug = _triangulate_polygons(ug)
    return ug


# what each multi-cell becomes: VTK_POLY_VERTEX -> vertices, VTK_POLY_LINE ->
# segments, VTK_TRIANGLE_STRIP -> triangles: (new type, points each, fewer cells)
_SPLIT = {2: (1, 1, 0), 4: (3, 2, 1), 6: (5, 3, 2)}


def _split_cells(ug):
    """``ug`` with each poly-vertex, polyline and triangle strip as its single
    cells, which carry its cell data; other cells unchanged, all in order."""
    cells = ug.GetCells()
    conn = vtk_to_numpy(cells.GetConnectivityArray()).astype(np.int64)
    offsets = vtk_to_numpy(cells.GetOffsetsArray()).astype(np.int64)
    types = vtk_to_numpy(_cell_types(ug)).astype(np.int64)
    sizes = np.diff(offsets)
    new_type, each, fewer = types.copy(), sizes.copy(), np.zeros_like(types)
    count = np.ones_like(types)
    for t, (nt, n, f) in _SPLIT.items():
        m = types == t
        new_type[m], each[m], fewer[m] = nt, n, f
        count[m] = np.maximum(sizes[m] - f, 0)
    if (count == 0).any() and ug.GetCellData().GetNumberOfArrays():
        # it would vanish, and its cell values with it (as a polygon that
        # cannot be triangulated, this fails the step)
        raise UnsupportedData("a polyline of fewer than 2 points or a triangle strip of fewer "
                              "than 3 carries cell data, which cannot be passed without it")
    split = np.isin(types, list(_SPLIT))
    src = np.repeat(np.arange(types.size), count)              # the cell each comes from
    k = np.arange(src.size) - np.repeat(np.cumsum(count) - count, count)   # its index there
    new_sizes = each[src]
    new_offsets = np.concatenate([[0], np.cumsum(new_sizes)])
    local = np.arange(new_offsets[-1]) - np.repeat(new_offsets[:-1], new_sizes)
    cell = np.repeat(np.arange(src.size), new_sizes)
    # every other triangle of a strip turns its first two points round, so
    # all keep the strip's orientation (as vtkTriangleStrip decomposes it)
    flip = (types[src][cell] == 6) & (k[cell] % 2 == 1) & (local < 2)
    local[flip] = 1 - local[flip]
    base = offsets[:-1][src] + np.where(split[src], k, 0)
    idx = base[cell] + local
    return _rebuild(ug, src, new_type[src], new_offsets, conn[idx])


def _triangulate_polygons(ug):
    """``ug`` with each polygon (VTK_POLYGON) as triangles (VTK's own
    triangulation of it), which carry its cell data; other cells unchanged."""
    from vtkmodules.vtkCommonCore import vtkIdList
    cells = ug.GetCells()
    conn = vtk_to_numpy(cells.GetConnectivityArray()).astype(np.int64)
    offsets = vtk_to_numpy(cells.GetOffsetsArray()).astype(np.int64)
    types = vtk_to_numpy(_cell_types(ug)).astype(np.int64)
    sizes = np.diff(offsets)
    polys = np.nonzero(types == 7)[0]
    tris, local = [], vtkIdList()
    for i in polys:
        cell = ug.GetCell(int(i))
        # TriangulateLocalIds: indices into the cell's own points (TriangulateIds
        # gives the grid's point ids)
        if not cell.TriangulateLocalIds(0, local) or local.GetNumberOfIds() == 0:
            # (a degenerate polygon: dropping it would drop its cell data too)
            raise UnsupportedData(f"polygon {int(i)} cannot be triangulated")
        own = conn[offsets[i]:offsets[i + 1]]
        tris.append(own[[local.GetId(j) for j in range(local.GetNumberOfIds())]])
    count = np.ones_like(types)
    count[polys] = [t.size // 3 for t in tris]
    src = np.repeat(np.arange(types.size), count)
    is_poly = types[src] == 7
    new_sizes = np.where(is_poly, 3, sizes[src])
    new_offsets = np.concatenate([[0], np.cumsum(new_sizes)])
    cell = np.repeat(np.arange(src.size), new_sizes)
    local_i = np.arange(new_offsets[-1]) - np.repeat(new_offsets[:-1], new_sizes)
    new_conn = conn[np.minimum(offsets[:-1][src][cell] + local_i, max(conn.size - 1, 0))]
    point_of_poly = is_poly[cell]
    if tris:
        new_conn[point_of_poly] = np.concatenate(tris)
    return _rebuild(ug, src, np.where(is_poly, 5, types[src]), new_offsets, new_conn)


def _rebuild(ug, src, types, offsets, conn):
    """An unstructured grid on ``ug``'s points with the given cells, cell ``i``
    carrying the cell data of ``ug``'s cell ``src[i]``."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid
    ca = vtkCellArray()
    ca.SetData(numpy_to_vtkIdTypeArray(np.ascontiguousarray(offsets, dtype=np.int64), deep=1),
               numpy_to_vtkIdTypeArray(np.ascontiguousarray(conn, dtype=np.int64), deep=1))
    out = vtkUnstructuredGrid()
    out.SetPoints(ug.GetPoints())
    out.GetPointData().ShallowCopy(ug.GetPointData())
    out.SetCells(numpy_to_vtk(np.asarray(types).astype(np.uint8), deep=1), ca)
    cd = ug.GetCellData()
    for j in range(cd.GetNumberOfArrays()):
        arr = cd.GetAbstractArray(j)
        if arr is None or not arr.IsA("vtkDataArray"):
            continue
        # a bit array comes out of numpy one value per byte: kept as bytes
        # (as VTK_BIT, those bytes would be read as packed bits)
        kind = 3 if arr.GetDataType() == 1 else arr.GetDataType()   # VTK_BIT -> UNSIGNED_CHAR
        new = numpy_to_vtk(np.ascontiguousarray(vtk_to_numpy(arr)[src]), deep=1, array_type=kind)
        new.SetName(arr.GetName())
        out.GetCellData().AddArray(new)
    return out


def _normalize_unstructured(ug):
    """``ug`` with only shapes Blueprint holds: poly-vertices, polylines and
    strips split, and polygons triangulated when other shapes are beside them.
    The same grid when nothing needs changing."""
    if not ug.GetNumberOfCells():
        return ug
    types = set(np.unique(vtk_to_numpy(_cell_types(ug))).tolist())
    # every shape is checked before any is rebuilt: VTK's own code must not
    # be handed one this does not support (a polyhedron beside a polyline)
    unknown = sorted(types - set(VTK_SHAPES) - set(_SPLIT) - set(REORDER))
    if unknown:
        raise UnsupportedData(f"VTK cell types {unknown} have no Blueprint shape here")
    if types & set(_SPLIT):
        ug = _split_cells(ug)
        types = set(np.unique(vtk_to_numpy(_cell_types(ug))).tolist())
    if 7 in types and len(types) > 1:
        ug = _triangulate_polygons(ug)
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


GHOSTS = "vtkGhostType"


def _fields(ds, mesh):
    keep = []
    # ghost cells must keep VTK's name, or ParaView takes them for real cells
    # (counted twice); ghost points, beside them, are passed as <name>_point
    cell_ghosts = ds.GetCellData().GetArray(GHOSTS) is not None
    for assoc, fd in (("vertex", ds.GetPointData()), ("element", ds.GetCellData())):
        for i in range(fd.GetNumberOfArrays()):
            arr = fd.GetArray(i)  # None for non-numeric arrays
            if arr is None or not arr.GetName():
                continue
            values = vtk_to_numpy(arr)
            # "/" separates levels in a Conduit path
            name = _path_safe(arr.GetName().replace("/", "_"))
            if assoc == "vertex" and cell_ghosts and arr.GetName() == GHOSTS:
                name += "_point"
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
