# SPDX-License-Identifier: Apache-2.0
"""The simulated garment in 3D, a child of the garment's root.

Every vertex remembers its piece and pattern position. Use `read` for them;
the attribute names are private to this module.
"""

import hashlib

import bpy
import numpy as np

from ..core import drape, meshing, placement
from . import drape_record
from .delaunay import cdt

_MARK = "designblender_pieces"  # on the mesh: IDs in the order _PIECE uses
_PIECE = "designblender_piece"
_REST = "designblender_rest"
_TOPOLOGY = "designblender_meshed_pattern"


def topology_stamp(mesh):
    """The generated pattern mesh, independent of subsequent hand edits."""
    digest = hashlib.sha256(str(mesh.pieces).encode())
    for array, dtype in ((mesh.rest, np.float32), (mesh.vertex_piece, np.int32),
                         (mesh.triangles, np.int32)):
        digest.update(array.astype(dtype).tobytes())
    return digest.hexdigest()


def find(root):
    """The garment's mesh object, or None if it has no 3D shape."""
    return next((o for o in root.children if o.type == "MESH" and _MARK in o.data), None)


def read(obj):
    """The object's current Shape in world space, including hand edits."""
    if obj.mode != "EDIT":
        return _read(obj, obj.data)
    # Custom attributes of a mesh in Edit Mode read as empty, so read a copy.
    obj.update_from_editmode()
    try:
        return _read(obj, obj.to_mesh())
    finally:
        obj.to_mesh_clear()


def _read(obj, mesh):
    mesh.calc_loop_triangles()
    n, m = len(mesh.vertices), len(mesh.loop_triangles)
    local, rest = np.empty(3 * n, np.float32), np.empty(2 * n, np.float32)
    pieces, triangles = np.empty(n, np.int32), np.empty(3 * m, np.int32)
    mesh.vertices.foreach_get("co", local)
    mesh.attributes[_REST].data.foreach_get("vector", rest)
    mesh.attributes[_PIECE].data.foreach_get("value", pieces)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    world = np.array(obj.matrix_world)
    return drape.Shape(
        list(obj.data[_MARK]), pieces.astype(int), rest.reshape(n, 2).astype(float),
        triangles.reshape(m, 3).astype(int),
        local.reshape(n, 3) @ world[:3, :3].T + world[:3, 3])


def piece_at_face(obj, face):
    """Piece ID on a polygon, independent of its number of corners."""
    mesh = obj.data
    vertex = mesh.polygons[face].vertices[0]
    return mesh[_MARK][mesh.attributes[_PIECE].data[vertex].value]


def pattern_point(obj, triangle, weights):
    """The piece ID and local pattern position of a point on a triangle.

    `triangle` is a face index, as ray casts return it, and `weights` are the
    point's barycentric weights on that face's vertices, in order.
    """
    mesh = obj.data
    vertices = mesh.polygons[triangle].vertices
    rest = [mesh.attributes[_REST].data[v].vector for v in vertices]
    return piece_at_face(obj, triangle), tuple(sum(w * r[k] for w, r in zip(weights, rest)) for k in (0, 1))


def show(root, mesh, positions):
    """Create or replace the garment's mesh object. Keeps its materials."""
    obj = find(root)
    data = bpy.data.meshes.new(root.name + " 3D")
    n, m = len(mesh.rest), len(mesh.triangles)
    data.vertices.add(n)
    data.loops.add(3 * m)
    data.polygons.add(m)
    data.loops.foreach_set("vertex_index", mesh.triangles.ravel().astype(np.int32))
    data.polygons.foreach_set("loop_start", np.arange(0, 3 * m, 3, dtype=np.int32))
    data.polygons.foreach_set("use_smooth", np.ones(m, bool))
    data.attributes.new(_REST, "FLOAT2", "POINT").data.foreach_set(
        "vector", mesh.rest.ravel().astype(np.float32))
    data.attributes.new(_PIECE, "INT", "POINT").data.foreach_set(
        "value", mesh.vertex_piece.astype(np.int32))
    data[_MARK] = mesh.pieces
    data[_TOPOLOGY] = topology_stamp(mesh)
    if obj is None:
        obj = bpy.data.objects.new(data.name, data)
        for collection in root.users_collection:
            collection.objects.link(obj)
        obj.parent = root
        bpy.context.view_layer.update()
    else:
        from . import fabric_look
        if fabric_look.SLOTS in obj.data:
            data[fabric_look.SLOTS] = list(obj.data[fabric_look.SLOTS])
        for material in obj.data.materials:
            data.materials.append(material)
        _replace_mesh(obj, data)
    move(obj, positions)
    data.validate()
    from . import fabric_look, store
    fabric_look.make_local(root)
    fabric_look.refresh(root, store.load(root))
    return obj


def _replace_mesh(obj, data):
    old = obj.data
    obj.data = data
    if old.users == 0:
        bpy.data.meshes.remove(old)


def move(obj, positions):
    """Set the world position of every vertex."""
    from . import finished_mesh
    finished_mesh.simulated(obj.parent)
    world = np.array(obj.matrix_world.inverted())
    local = positions @ world[:3, :3].T + world[:3, 3]
    obj.data.vertices.foreach_set("co", local.ravel().astype(np.float32))
    obj.data.update()


def piece_ids(root):
    """Piece IDs currently in the 3D mesh, or an empty set."""
    obj = find(root)
    return set(obj.data[_MARK]) if obj is not None else set()


def clear(root):
    """Remove the garment's 3D mesh object if it exists."""
    from . import finished_mesh
    finished_mesh.simulated(root)
    obj = find(root)
    if obj is None:
        return
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data.users == 0:
        bpy.data.meshes.remove(data)


def sync(root, garment, reset=()):
    """Refresh pattern geometry, preserving existing cloth and hand-edited faces."""
    reset, obj = set(reset), find(root)
    if obj is not None and obj.mode == "EDIT":
        raise placement.PlacementError("Leave Edit Mode before changing the garment in 3D")
    mesh, positions, _ = starting_shape(root, garment, reset)
    if not mesh.pieces:
        clear(root)
        return None
    if obj is not None:
        shape = read(obj)
        if (shape.pieces == mesh.pieces
                and np.array_equal(shape.vertex_piece, mesh.vertex_piece)
                and np.array_equal(shape.rest, mesh.rest.astype(np.float32))):
            if reset.intersection(shape.pieces):
                _replace_mesh(obj, obj.data.copy())
                drape_record.clear(obj.data)
            move(obj, positions)
            stamp = topology_stamp(mesh)
            if obj.data.get(_TOPOLOGY) != stamp:
                obj.data[_TOPOLOGY] = stamp
            return obj
    return show(root, mesh, positions)


def starting_shape(root, garment, reset=()):
    """Mesh the garment and find where it starts in 3D.

    Pieces that already have a 3D shape keep it, adapted to pattern edits,
    except those in `reset`, which start from their placement again (or are
    left out if they have none). Returns (GarmentMesh, positions, pieces left
    out because they are not placed).
    """
    reset = set(reset)
    obj = find(root)
    shape = read(obj) if obj is not None else None
    known = (set(shape.pieces) if shape else set()) - reset
    ready = [p.id for p in garment.pieces if p.placement is not None or p.id in known]
    left_out = [p for p in garment.pieces if p.state != "off" and p.id not in ready]
    mesh = meshing.build(garment, cdt, ready)
    positions, missing = np.full((len(mesh.rest), 3), np.nan), list(mesh.pieces)
    if shape is not None and known:
        kept = drape.Shape(
            [p if p not in reset else None for p in shape.pieces],
            shape.vertex_piece, shape.rest, shape.triangles, shape.positions)
        positions, missing = drape.transfer(kept, mesh)
        for i, piece in enumerate(mesh.pieces):
            if piece in known:
                old, new = shape.vertex_piece == shape.pieces.index(piece), mesh.vertex_piece == i
                if np.array_equal(shape.rest[old], mesh.rest[new].astype(np.float32)):
                    positions[new] = shape.positions[old]
    for piece in missing:
        own = mesh.vertex_piece == mesh.pieces.index(piece)
        positions[own] = placement.positions(garment, garment.piece(piece), mesh.rest[own])
    return mesh, positions, left_out
