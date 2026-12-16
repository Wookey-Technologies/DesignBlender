# SPDX-License-Identifier: Apache-2.0
"""The simulated garment in 3D, a child of the garment's root.

Every vertex remembers its piece and pattern position. Use `read` for them;
the attribute names are private to this module.
"""

from contextlib import contextmanager
import hashlib
import json
import math

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from ..core import cloth_scale, document, drape, editing, meshing, placement, seam_clearance, starter_jacket
from . import drape_record
from .delaunay import cdt

_MARK = "designblender_pieces"  # on the mesh: IDs in the order _PIECE uses
_PIECE = "designblender_piece"
_REST = "designblender_rest"
_TOPOLOGY = "designblender_meshed_pattern"
_SPACING = "designblender_spacing_scale"
_PATTERN = "designblender_shape_pattern"
_CONNECTIVITY = "designblender_shape_edges"
_MANUAL = "designblender_manual_guides"


def world_matrix(obj):
    """Where an object is now. Blender leaves matrix_world of a hidden object out of date."""
    if obj.parent is None or obj.parent_type != "OBJECT" or obj.constraints:
        return obj.matrix_world.copy()
    return obj.parent.matrix_world @ obj.matrix_parent_inverse @ obj.matrix_basis


def check_transform(obj):
    """Refuse singular transforms before trying to write world coordinates."""
    matrix = np.array(world_matrix(obj))
    if (not np.isfinite(matrix).all()
            or np.linalg.slogdet(matrix[:3, :3])[0] == 0):
        raise placement.PlacementError(
            "The garment has a zero or invalid scale. Set positive Scale values "
            "on the garment, its 3D mesh and its parents first")


def bind_manual_guides(root, guides):
    """Remember the garment frame in which these stand-in guides were placed."""
    frames = dict(root.get(_MANUAL, {}))
    frame = np.array(root.matrix_world).ravel().tolist()
    frames.update(dict.fromkeys(guides, frame))
    root[_MANUAL] = frames


@contextmanager
def refitting_guides(root, guides):
    """Re-fitted guides are in the body's frame, even on a manual garment."""
    frames = root.get(_MANUAL)
    if not frames:
        yield
        return
    removed = {key: list(frames[key]) for key in guides if key in frames}
    for key in removed:
        del frames[key]
    try:
        yield
    except Exception:
        frames.update(removed)
        raise


def manual_frames(root):
    # Re-fitting can release the Blender property arrays during an edit.
    return {key: np.array(values).reshape(4, 4) for key, values in root.get(_MANUAL, {}).items()}


def manual_transform(root, guide_id):
    """Map a stand-in guide to its current position for drawing and picking."""
    frame = root.get(_MANUAL, {}).get(guide_id)
    if frame is not None:
        return root.matrix_world @ Matrix(np.asarray(frame).reshape(4, 4)).inverted()


def placed_positions(root, garment, piece, rest):
    """Free placements and manual guides follow the garment. Body guides stay put."""
    return _placed_positions(np.array(root.matrix_world), garment, piece, rest,
                             manual_frames(root) if hasattr(root, 'get') else {})


def _placed_positions(world, garment, piece, rest, frames):
    positions = placement.positions(garment, piece, rest)
    guide = piece.placement.guide
    if guide in frames:
        world = world @ np.linalg.inv(frames[guide])
    if guide is None or guide in frames:
        positions = positions @ world[:3, :3].T + world[:3, 3]
    return positions


def size_factor(root):
    """One positive object size, under parents that only move and turn."""
    check_transform(root)
    parent = root.parent
    while parent is not None:
        linear = np.array(parent.matrix_world)[:3, :3]
        if (not np.allclose(parent.scale, 1, rtol=0, atol=1e-5)
                or not np.allclose(linear.T @ linear, np.eye(3), rtol=0, atol=2e-5)
                or np.linalg.det(linear) <= 0):
            raise placement.PlacementError(
                "The garment has a scaled or sheared parent. Move it to an unscaled "
                "parent while keeping its world transform before applying size")
        parent = parent.parent
    values = np.array(root.scale)
    factor = float(values.mean())
    if factor <= 0 or (values <= 0).any() or not np.allclose(values / factor, 1, rtol=0, atol=1e-5):
        raise placement.PlacementError(
            "Make the three Scale values equal and positive, or edit the pattern "
            "to change its proportions")
    linear = np.array(root.matrix_world)[:3, :3] / factor
    if (not np.allclose(linear.T @ linear, np.eye(3), rtol=0, atol=2e-5)
            or np.linalg.det(linear) <= 0):
        raise placement.PlacementError(
            "Clear shear, Delta Scale and scaled parent inverse transforms "
            "before applying the garment size")
    return factor


def saved_layout(garment, mesh, stamp):
    """Recover the generated vertex order behind hand edits and recordings."""
    if (stamp and any(len(s.a) > 1 and len(s.b) > 1 for s in garment.seams)
            and topology_stamp(mesh) != stamp):
        try:
            previous = meshing.build(garment, cdt, mesh.pieces, match_breaks=False,
                                     spacing_scale=mesh.spacing_scale)
        except meshing.MeshError:
            return mesh  # A new pattern may only mesh with matched breaks.
        if topology_stamp(previous) == stamp:
            return previous
    return mesh


def mesh_spacing(obj):
    """Rebuild the visible mesh at the spacing it had when simulated."""
    return obj.data.get(_SPACING, 1.) if obj else 1.


def scale_pattern(garment, factor, frames):
    """Resize the pattern and its stand-in guides together."""
    from ..core import starters
    if type(factor) in (int, float) and factor == 1:
        return
    editing.scale_garment(garment, factor)
    if frames:
        starters.scale_manual_guides(garment, factor, frames)


def _size_pattern(garment, shape, factor, frames, obj):
    """Resize local copies, preserving the mapping from edited vertices."""
    if shape is not None:
        generated = meshing.build(garment, cdt, shape.pieces, spacing_scale=mesh_spacing(obj))
        old_mesh = saved_layout(garment, generated, obj.data.get(_TOPOLOGY))
    scale_pattern(garment, factor, frames)
    if shape is None:
        return None, None
    mesh = meshing.build(garment, cdt, shape.pieces, match_breaks=old_mesh is generated,
                         spacing_scale=old_mesh.spacing_scale)
    if (old_mesh.pieces != mesh.pieces
            or not np.array_equal(old_mesh.vertex_piece, mesh.vertex_piece)
            or not np.array_equal(old_mesh.triangles, mesh.triangles)
            or not np.allclose(old_mesh.rest * factor, mesh.rest, rtol=1e-7,
                               atol=garment.particle_distance * 1e-7)):
        raise placement.PlacementError("The mesh changed during resizing. Keep the current size "
                                       "and check the pattern before applying size again")
    rest = shape.rest * factor
    # Generated vertices use the new mesh's exact float32 rest coordinates.
    lookup = {(old_mesh.pieces[int(p)], *r): i for i, (p, r) in
              enumerate(zip(old_mesh.vertex_piece, old_mesh.rest.astype(np.float32)))}
    for i, (p, r) in enumerate(zip(shape.vertex_piece, shape.rest)):
        j = lookup.get((shape.pieces[int(p)], *r))
        if j is not None:
            rest[i] = mesh.rest[j]
    shape.rest = rest.astype(np.float32).astype(float)
    shape.pattern = mesh.pattern
    # Edited or out-of-date cloth may no longer use the generated indices.
    shape.topology = (drape.topology(mesh) if shape.pieces == mesh.pieces
                      and np.array_equal(shape.vertex_piece, mesh.vertex_piece)
                      and np.array_equal(shape.rest, mesh.rest.astype(np.float32)) else None)
    return old_mesh, mesh


def write_size(data, shape, old_mesh, mesh):
    """Resize edited rest points, keeping the stamp of the generated faces."""
    data.attributes[_REST].data.foreach_set("vector", shape.rest.ravel().astype(np.float32))
    if data.get(_TOPOLOGY) == topology_stamp(old_mesh):
        data[_TOPOLOGY] = topology_stamp(mesh)
    if mesh.pattern is not None:
        data[_PATTERN] = json.dumps(mesh.pattern)
        if shape.topology is not None:
            data[_CONNECTIVITY] = json.dumps(shape.topology)
        elif _CONNECTIVITY in data:
            del data[_CONNECTIVITY]


def apply_size(root):
    """Bake the Empty's size into the pattern without changing visible geometry."""
    from . import store, finished_mesh
    bpy.context.view_layer.update()
    factor = size_factor(root)
    children = list(root.children)
    if root.mode != "OBJECT" or any(child.mode != "OBJECT" for child in children):
        raise placement.PlacementError("Leave Edit Mode before applying the garment size")
    garment = store.load(root)
    obj = find(root)
    if obj is not None:
        check_transform(obj)
    if factor == 1:
        return
    targets = {pin.id: pin.target for piece in garment.pieces for pin in piece.pins if pin.target is not None}
    shape = read(obj) if obj is not None else None
    old_mesh, mesh = _size_pattern(garment, shape, factor, manual_frames(root), obj)
    if obj is not None:
        data = obj.data.copy()
        write_size(data, shape, old_mesh, mesh)
        _replace_mesh(obj, data)
    old_world = root.matrix_world.copy()
    inverses = [child.matrix_parent_inverse.copy() for child in children]
    root.scale = (1, 1, 1)
    bpy.context.view_layer.update()
    compensation = root.matrix_world.inverted() @ old_world
    frame = np.array(compensation)
    for piece in garment.pieces:
        for pin in piece.pins:
            if pin.id in targets:
                pin.target = tuple(float(v) for v in frame[:3, :3] @ targets[pin.id] + frame[:3, 3])
    for tack in garment.tacks:
        if tack.body is not None:
            tack.body.position = tuple(float(v) for v in frame[:3, :3] @ tack.body.position + frame[:3, 3])
    for child, inverse in zip(children, inverses):
        child.matrix_parent_inverse = compensation @ inverse
    result = finished_mesh.find(root)
    if result is not None:
        data = result.data.copy()
        data[finished_mesh._UNIT] = (cloth_scale.mesh_unit(mesh) if mesh is not None
                                     else cloth_scale.pattern_unit(garment.pieces))
        if _REST in data.attributes:
            attribute = data.attributes[_REST].data
            rest = np.empty(len(attribute) * 2, np.float32)
            attribute.foreach_get("vector", rest)
            attribute.foreach_set("vector", rest * factor)
        _replace_mesh(result, data)
    store.save(root, garment)
    bpy.context.view_layer.update()


def topology_stamp(mesh):
    """The generated pattern mesh, independent of subsequent hand edits."""
    digest = hashlib.sha256(str(mesh.pieces).encode())
    for array, dtype in ((mesh.rest, np.float32), (mesh.vertex_piece, np.int32),
                         (mesh.triangles, np.int32)):
        digest.update(array.astype(dtype).tobytes())
    return digest.hexdigest()


def remember_size(obj, mesh):
    """Keep the fitted pattern coordinates without rewriting the drape."""
    obj.data.attributes[_REST].data.foreach_set("vector", mesh.rest.ravel().astype(np.float32))
    obj.data[_TOPOLOGY] = topology_stamp(mesh)
    if getattr(mesh, 'pattern', None) is not None and hasattr(mesh, 'chains'):
        obj.data[_PATTERN] = json.dumps(mesh.pattern)
        obj.data[_CONNECTIVITY] = json.dumps(drape.topology(mesh))
    else:
        for key in (_PATTERN, _CONNECTIVITY):
            if key in obj.data:
                del obj.data[key]
    obj.data.update()


def size_state(obj):
    """The pattern coordinates `remember_size` replaces."""
    rest = np.empty(2 * len(obj.data.vertices), np.float32)
    obj.data.attributes[_REST].data.foreach_get("vector", rest)
    return rest, {key: obj.data[key] for key in (_TOPOLOGY, _PATTERN, _CONNECTIVITY) if key in obj.data}


def restore_size(obj, state):
    rest, properties = state
    obj.data.attributes[_REST].data.foreach_set("vector", rest)
    for key in (_TOPOLOGY, _PATTERN, _CONNECTIVITY):
        if key in properties:
            obj.data[key] = properties[key]
        elif key in obj.data:
            del obj.data[key]
    obj.data.update()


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


def to_local(positions, world):
    """Invert in double precision and round only the stored vertices."""
    inverse = np.linalg.inv(np.asarray(world, dtype=float))
    local = positions @ inverse[:3, :3].T + inverse[:3, 3]
    return local.astype(np.float32)


def to_world(local, world):
    world = np.asarray(world, dtype=float)
    return local @ world[:3, :3].T + world[:3, 3]


def _read(obj, mesh):
    mesh.calc_loop_triangles()
    n, m = len(mesh.vertices), len(mesh.loop_triangles)
    local, rest = np.empty(3 * n, np.float32), np.empty(2 * n, np.float32)
    pieces, triangles = np.empty(n, np.int32), np.empty(3 * m, np.int32)
    mesh.vertices.foreach_get("co", local)
    mesh.attributes[_REST].data.foreach_get("vector", rest)
    mesh.attributes[_PIECE].data.foreach_get("value", pieces)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    return drape.Shape(
        list(obj.data[_MARK]), pieces.astype(int), rest.reshape(n, 2).astype(float),
        triangles.reshape(m, 3).astype(int),
        to_world(local.reshape(n, 3), world_matrix(obj)),
        json.loads(mesh[_PATTERN]) if _PATTERN in mesh else None,
        json.loads(mesh[_CONNECTIVITY]) if _CONNECTIVITY in mesh else None)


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
    check_transform(root)
    obj = find(root)
    if obj is not None:
        check_transform(obj)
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
    if getattr(mesh, 'spacing_scale', 1.) != 1.:
        data[_SPACING] = mesh.spacing_scale
    if getattr(mesh, 'pattern', None) is not None:
        data[_PATTERN] = json.dumps(mesh.pattern)
        if hasattr(mesh, 'edge_vertices'):
            data[_CONNECTIVITY] = json.dumps(drape.topology(mesh))
        elif mesh.topology is not None:
            data[_CONNECTIVITY] = json.dumps(mesh.topology)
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
    garment = store.load(root)
    fabric_look.refresh(root, garment)
    from . import hidden_pieces, surface_parts
    hidden_pieces.refresh(root)
    surface_parts.refresh(root, garment)
    return obj


def _replace_mesh(obj, data):
    old = obj.data
    obj.data = data
    if old.users == 0:
        bpy.data.meshes.remove(old)


def local_positions(obj):
    """Read the exact coordinates without a round trip through world space."""
    local = np.empty(3 * len(obj.data.vertices), np.float32)
    obj.data.vertices.foreach_get("co", local)
    return local.reshape(-1, 3)


def move(obj, positions, *, only=None):
    """Set world positions, keeping untouched vertices exact in local space."""
    from . import animation_cache, finished_mesh, simulate, placement_tools
    animation_cache.invalidate(obj.parent)
    try:
        check_transform(obj)
    except placement.PlacementError as error:
        if not simulate.running():
            raise
        simulate._runner.stop(wait=False)
        placement_tools._report_error(str(error))
        return
    finished_mesh.simulated(obj.parent)
    positions = to_local(positions, world_matrix(obj))
    if only is not None:
        positions[~only] = local_positions(obj)[~only]
    obj.data.vertices.foreach_set("co", positions.ravel())
    obj.data.update()
    from . import surface_parts
    surface_parts.moved(obj.parent)


def piece_ids(root):
    """Piece IDs currently in the 3D mesh, or an empty set."""
    obj = find(root)
    return set(obj.data[_MARK]) if obj is not None else set()


def remove_deleted(root, removed):
    """Drop only the deleted panels in the same undo step as the pattern edit."""
    import bmesh
    obj = find(root)
    if obj is None or obj.mode != 'OBJECT':
        return
    pieces = list(obj.data[_MARK])
    kept = [pid for pid in pieces if pid not in removed]
    if kept == pieces:
        return
    if not kept:
        clear(root)
        return
    # Rebuilding from the pattern would also discard paint on surviving panels.
    mesh = obj.data.copy()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        owner = bm.verts.layers.int[_PIECE]
        gone = [v for v in bm.verts if pieces[v[owner]] in removed]
        bmesh.ops.delete(bm, geom=gone, context='VERTS')
        indices = {i: kept.index(pid) for i, pid in enumerate(pieces) if pid in kept}
        for vertex in bm.verts:
            vertex[owner] = indices[vertex[owner]]
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh[_MARK] = kept
    for key in (_TOPOLOGY, _CONNECTIVITY):
        if key in mesh:
            del mesh[key]
    drape_record.clear(mesh)
    _replace_mesh(obj, mesh)
    from . import hidden_pieces
    hidden_pieces.refresh(root)


def clear(root):
    """Remove the garment's 3D mesh object if it exists."""
    from . import finished_mesh
    finished_mesh.simulated(root)
    obj = find(root)
    if obj is None:
        return
    from . import surface_parts
    surface_parts.clear(root)
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data.users == 0:
        bpy.data.meshes.remove(data)


def sync(root, garment, reset=(), *, starting=None):
    """Refresh pattern geometry, preserving existing cloth and hand-edited faces."""
    reset, obj = set(reset), find(root)
    if obj is not None and obj.mode == "EDIT":
        raise placement.PlacementError("Leave Edit Mode before changing the garment in 3D")
    mesh, positions, _ = starting if starting is not None else starting_shape(root, garment, reset)
    if not mesh.pieces:
        clear(root)
        return None
    if obj is not None:
        shape = read(obj)
        if (shape.pieces == mesh.pieces
                and np.array_equal(shape.vertex_piece, mesh.vertex_piece)
                and np.array_equal(shape.rest, mesh.rest.astype(np.float32))):
            if reset.intersection(shape.pieces):
                from . import field_edit
                edit = field_edit.pending.get(root)
                if not edit or obj not in edit.meshes:
                    _replace_mesh(obj, obj.data.copy())
                drape_record.clear(obj.data)
            move(obj, positions)
            stamp = topology_stamp(mesh)
            if obj.data.get(_TOPOLOGY) != stamp:
                obj.data[_TOPOLOGY] = stamp
            return obj
    return show(root, mesh, positions)


def _coincident_seams(mesh, positions):
    """Keep a sewn corner identical on both sides through float32 storage."""
    from ..core.checks import _vertex_groups
    groups = _vertex_groups(len(positions), mesh.chains)
    ids, counts = np.unique(groups, return_counts=True)
    result = positions.copy()
    for group in ids[counts > 1]:
        own = np.flatnonzero(groups == group)
        points = positions[own]
        # A third sewn layer may still be open. Keep the touching pair exact
        # without pulling that other layer into it.
        distance = np.linalg.norm(points[:, None] - points[None], axis=2)
        touching = np.nonzero(np.triu(distance <= seam_clearance.TOUCH, 1))
        result[own] = seam_clearance.shared_corners(points, touching)
    return result


def starting_shape(root, garment, reset=(), *, size=1., spacing_scale=None, saved_scale=1.):
    """Mesh the garment and find where it starts in 3D.

    Pieces that already have a 3D shape keep it, adapted to pattern edits,
    except those in `reset`, which start from their placement again (or are
    left out if they have none). Returns (GarmentMesh, positions, pieces left
    out because they are not placed). A pending size resizes only the supplied
    garment copy and its local shape until the whole outfit is accepted.
    When the pattern was already resized, saved_scale brings the old cloth
    to the same size before transferring the rest of the edits.
    """
    bpy.context.view_layer.update()
    check_transform(root)
    reset = set(reset)
    obj = find(root)
    if obj is not None:
        check_transform(obj)
    shape = read(obj) if obj is not None else None
    world = np.array(root.matrix_world)
    frames = manual_frames(root)
    if saved_scale != 1 and shape is not None:
        from . import store
        _size_pattern(store.load(root), shape, saved_scale, frames, obj)
        origin = world[:3, 3]
        shape.positions = origin + (shape.positions - origin) * saved_scale
    if size != 1:
        try:
            _size_pattern(garment, shape, size, frames, obj)
        except editing.EditError as error:
            raise placement.PlacementError(str(error)) from error
        world[:3, :3] /= size
    known = (set(shape.pieces) if shape else set()) - reset
    ready = [p.id for p in garment.pieces if p.placement is not None or p.id in known]
    left_out = [p for p in garment.pieces if p.state != "off" and p.id not in ready]
    saved_spacing = mesh_spacing(obj)
    # Sewn neighbors share edge samples. Changing even the moving side can
    # open a seam between two locked pieces elsewhere in the garment.
    if spacing_scale is None or any(p.id in known and p.state == 'frozen' for p in garment.pieces):
        spacing_scale = saved_spacing
    mesh = meshing.build(garment, cdt, ready, spacing_scale=spacing_scale)
    positions, missing = np.full((len(mesh.rest), 3), np.nan), list(mesh.pieces)
    bends = {}

    def place(pid, rest):
        points = _placed_positions(world, garment, garment.piece(pid), rest, frames)
        if pid in bends:
            guide, fraction = bends[pid]
            points -= fraction * starter_jacket.shoulder_bend(guide, points)
        return points

    if shape is not None and known:
        # An untouched placement should grow with the new pattern.
        jackets = starter_jacket.jacket_guides(garment) if shape.pattern and shape.pattern != mesh.pattern else {}
        for piece in garment.pieces:
            if piece.id in known and piece.placement is not None:
                own = shape.vertex_piece == shape.pieces.index(piece.id)
                placed = place(piece.id, shape.rest[own])
                if np.allclose(shape.positions[own], placed, rtol=0, atol=2e-7):
                    known.remove(piece.id)
                elif piece.placement.guide in jackets:
                    guide = jackets[piece.placement.guide]
                    fraction = starter_jacket.starting_bend(guide, placed, shape.positions[own])
                    if fraction is not None:
                        bends[piece.id] = guide, fraction
                        known.remove(piece.id)
        kept = drape.Shape(
            [p if p in known else None for p in shape.pieces],
            shape.vertex_piece, shape.rest, shape.triangles, shape.positions, shape.pattern, shape.topology)
        positions, missing = drape.transfer(kept, mesh)
        for i, piece in enumerate(mesh.pieces):
            if piece in known:
                old, new = shape.vertex_piece == shape.pieces.index(piece), mesh.vertex_piece == i
                if np.array_equal(shape.rest[old], mesh.rest[new].astype(np.float32)):
                    positions[new] = shape.positions[old]
    for piece in missing:
        own = mesh.vertex_piece == mesh.pieces.index(piece)
        positions[own] = place(piece, mesh.rest[own])
    if (shape is not None and shape.pattern and not reset
            and (shape.pattern != mesh.pattern or saved_spacing != spacing_scale)):
        from ..core import checks
        kept_mesh = drape.reuse(shape, mesh)
        if kept_mesh is not None:
            crossed = checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count
            target, body_mesh = bpy.context.scene.designblender.body, None
            if target is not None and shape.pattern != mesh.pattern:
                from . import body
                body_mesh = body.read(bpy.context, target)
                crossed |= checks.check_surface_crossings(positions, mesh.triangles,
                    body_mesh.positions, body_mesh.triangles).count
            if crossed:
                kept_positions = shape.positions.copy()
                for i, piece in enumerate(kept_mesh.pieces):
                    if piece not in known:
                        own = kept_mesh.vertex_piece == i
                        kept_positions[own] = place(piece, kept_mesh.rest[own])
                clear = not checks.check_cloth_crossings(kept_positions, kept_mesh.triangles, kept_mesh.chains).count
                if clear and body_mesh is not None:
                    clear = not checks.check_surface_crossings(kept_positions, kept_mesh.triangles,
                        body_mesh.positions, body_mesh.triangles).count
                if clear:
                    mesh, positions = kept_mesh, kept_positions
                    mesh.spacing_scale = saved_spacing
    return mesh, _coincident_seams(mesh, positions), left_out


def _as_saved(garment):
    """The garment as the next load reads it, whose point order decides the mesh's vertex order."""
    return document.loads(document.dumps(garment))


def cut_shape(root, garment, sources):
    """Carry the old drape onto both halves, using their unchanged local frame."""
    obj = find(root)
    if obj is None:
        return None
    if obj.mode != "OBJECT":
        raise placement.PlacementError("Leave Edit Mode before cutting the cloth")
    check_transform(obj)
    shape = read(obj)
    known = set(shape.pieces)
    ready = known | {p.id for p in garment.pieces if p.placement is not None}
    ready |= {target for target, source in sources if source in known}
    mesh = meshing.build(_as_saved(garment), cdt, ready, spacing_scale=mesh_spacing(obj))
    positions = np.full((len(mesh.rest), 3), np.nan)
    source_ids = dict(sources)
    for i, piece_id in enumerate(mesh.pieces):
        own = mesh.vertex_piece == i
        source = source_ids.get(piece_id, piece_id)
        if source in known:
            index = shape.pieces.index(source)
            triangles = shape.triangles[shape.vertex_piece[shape.triangles[:, 0]] == index]
            source_piece = garment.piece(source)
            old = shape.vertex_piece == index
            if source == piece_id and np.array_equal(shape.rest[old], mesh.rest[own].astype(np.float32)):
                positions[own] = shape.positions[old]
            elif source_piece.placement is not None and np.allclose(
                    shape.positions[old], placed_positions(root, garment, source_piece, shape.rest[old]),
                    rtol=0, atol=2e-7):
                positions[own] = placed_positions(root, garment, garment.piece(piece_id), mesh.rest[own])
            else:
                positions[own] = drape._carry(shape, triangles, mesh.rest[own])
        else:
            positions[own] = placed_positions(root, garment, garment.piece(piece_id), mesh.rest[own])
    return mesh, _coincident_seams(mesh, positions)


def join_shape(root, garment, moves):
    """Prepare a join without changing Blender data.

    Keeps the old cloth's vertices where both edges have the same ones, and
    otherwise carries the drape over to a new mesh.
    """
    obj = find(root)
    if obj is None:
        # Check meshing before the document is saved, including unplaced cloth.
        meshing.build(garment, cdt)
        return None
    if obj.mode != "OBJECT":
        raise placement.PlacementError("Leave Edit Mode before joining the cloth")
    check_transform(root)
    check_transform(obj)
    result, welded = drape.join(read(obj), moves)
    ready = set(result.pieces) | {p.id for p in garment.pieces if p.placement is not None}
    mesh = meshing.build(_as_saved(garment), cdt, ready, spacing_scale=mesh_spacing(obj))
    if not welded:
        positions, missing = drape.transfer(result, mesh)
        for piece in missing:
            own = mesh.vertex_piece == mesh.pieces.index(piece)
            positions[own] = placed_positions(root, garment, garment.piece(piece), mesh.rest[own])
        return mesh, positions
    # Off pieces leave the 3D view, just as they do on a normal rebuild.
    off = {p.id for p in garment.pieces if p.state == "off"}
    if off.intersection(result.pieces):
        own = np.array([result.pieces[int(i)] not in off for i in result.vertex_piece])
        mapping = np.cumsum(own) - 1
        faces = result.triangles[own[result.triangles].all(axis=1)]
        result = drape.Shape(result.pieces, result.vertex_piece[own], result.rest[own],
                             mapping[faces], result.positions[own])
    result.spacing_scale = mesh.spacing_scale
    return result, result.positions


def _pleat_coordinates(rest, moves):
    """Map new pattern positions onto the folded cloth, leaving air between layers."""
    query, height = rest.copy(), np.zeros(len(rest))
    for move in reversed(moves):
        depth, width = move['depth'], move['width']
        normal, origin = move['normal'], move['origin']
        x = (query - origin) @ normal
        # CDT returns float32 coordinates; keep each crease on one branch.
        for knot in np.arange(round(width / depth) + 1) * depth:
            x[np.abs(x - knot) < 1e-7] = knot
        angle = math.pi - math.asin(min(.003 / depth, .2))
        turn, across, back = 0.0, [0.0], [0.0]
        folds = dict(zip(move['positions'], move['directions']))
        for i in range(round(width / depth)):
            if i in folds:
                turn += -angle if folds[i] == 'mountain' else angle
            across.append(across[-1] + depth * math.cos(turn))
            back.append(back[-1] + depth * math.sin(turn))
        knots = np.arange(len(across)) * depth
        folded = np.interp(x, knots, across)
        z = np.interp(x, knots, back)
        # Seams pull the separated layers together. Keep the gap at both ends.
        folded[x < 0] = x[x < 0]
        # Only the joining crease moves with the pleat; keep the old front cloth.
        outside = x > width
        folded[outside] = x[outside] - width
        z[outside] = 0
        query += (folded - x)[:, None] * normal
        height += z
    return query, height


def pleat_shape(root, before, garment, moves):
    """Prepare the mesh and folded starting shape before saving either change."""
    obj = find(root)
    if obj is not None and obj.mode != "OBJECT":
        raise placement.PlacementError("Leave Edit Mode before pleating the cloth")
    saved = _as_saved(garment)
    # Check every piece, even when it has not been placed yet.
    mesh = meshing.build(saved, cdt, spacing_scale=mesh_spacing(obj))
    old, positions, _ = starting_shape(root, before)
    if not old.pieces:
        return None
    source = drape.Shape(old.pieces, old.vertex_piece, old.rest, old.triangles, positions)
    if set(mesh.pieces) != set(old.pieces):
        mesh = meshing.build(saved, cdt, old.pieces, spacing_scale=old.spacing_scale)
    result, folded = np.empty((len(mesh.rest), 3)), np.zeros(len(mesh.rest), bool)
    for i, piece in enumerate(mesh.pieces):
        own = mesh.vertex_piece == i
        operations = [move for move in moves if move['piece'] == piece]
        previous = source.vertex_piece == source.pieces.index(piece)
        placed = garment.piece(piece)
        if not operations and placed.placement is not None and np.allclose(
                source.positions[previous], placed_positions(root, before, before.piece(piece), source.rest[previous]),
                rtol=0, atol=2e-7):
            result[own] = placed_positions(root, garment, placed, mesh.rest[own])
            continue
        query, height = _pleat_coordinates(mesh.rest[own], operations)
        triangles = source.triangles[source.vertex_piece[source.triangles[:, 0]] == source.pieces.index(piece)]
        carried = drape._carry(source, triangles, query)
        lifted = np.abs(height) > 1e-12
        if lifted.any():
            corners = source.positions[triangles]
            face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            vertex_normals = np.zeros_like(source.positions)
            for k in range(3):
                np.add.at(vertex_normals, triangles[:, k], face_normals)
            normal_shape = drape.Shape(source.pieces, source.vertex_piece, source.rest,
                                       source.triangles, vertex_normals)
            normals = drape._carry(normal_shape, triangles, query[lifted])
            normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-30)
            carried[lifted] += height[lifted, None] * normals
        result[own], folded[own] = carried, lifted
    # Refuse contacts of the folded cloth before changing the pattern or the old drape.
    identity = np.arange(len(result))
    for chain in mesh.chains:
        for a, b in zip(chain.a, chain.b):
            identity[identity == identity[b]] = identity[a]
    tree = BVHTree.FromPolygons(result.tolist(), mesh.triangles.tolist())
    faces = [set(face) for face in identity[mesh.triangles]]
    new = folded[mesh.triangles].any(axis=1)
    for a, b in tree.overlap(tree):
        if a < b and (new[a] or new[b]) and faces[a].isdisjoint(faces[b]):
            raise placement.PlacementError(
                "The folded pleat touches other cloth. Move the cloth apart or use a smaller depth")
    return mesh, _coincident_seams(mesh, result)
