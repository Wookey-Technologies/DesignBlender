# SPDX-License-Identifier: Apache-2.0
"""Bounded clearance baked into the finished surface, with no live body target."""

from collections import OrderedDict
from contextlib import contextmanager
import hashlib

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core import checks, drape, finish, measure
from ..export import body_record
from . import body, drape_record, shape_object

_BODY = 'designblender_finish_collision'
_DELTA = 'designblender_finish_clearance'
_ELIGIBLE = 'designblender_finish_contact'
_cache = OrderedDict()


def clear():
    _cache.clear()


def _key(obj, local, faces, world, collision):
    if (len(obj.modifiers) != 2 or [m.type for m in obj.modifiers] != ['SUBSURF', 'SOLIDIFY']
            or obj.data.shape_keys or obj.data.has_custom_normals):
        return None
    # Ignore roundoff from subtracting the last move, far below the contact gap.
    rounded = np.round(local, 10)
    rounded[rounded == 0] = 0
    digest = hashlib.sha256(rounded.tobytes())
    for values in (faces, world):
        digest.update(values.tobytes())
    for name in ('crease_edge', 'crease_vert', 'sharp_edge', 'sharp_face'):
        attribute = obj.data.attributes.get(name)
        if attribute:
            values = np.empty(len(attribute.data), np.float32 if attribute.data_type == 'FLOAT' else bool)
            attribute.data.foreach_get('value', values)
            digest.update(name.encode())
            digest.update(values.tobytes())
    for modifier in obj.modifiers:
        values = [(p.identifier, getattr(modifier, p.identifier)) for p in modifier.bl_rna.properties
                  if not p.is_readonly and p.type in {'BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM'}]
        digest.update(repr(values).encode())
    group = obj.vertex_groups.get(obj.modifiers[1].vertex_group)
    if group:
        weights = np.array([(v.index, g.weight) for v in obj.data.vertices
                            for g in v.groups if g.group == group.index])
        digest.update(weights.tobytes())
    return obj.data.session_uid, collision.session_uid, digest.digest()


def _positions(mesh):
    return _positions_of(mesh.vertices)


def _positions_of(points):
    values = np.empty(len(points) * 3, np.float32)
    points.foreach_get('co', values)
    return values.reshape(-1, 3).astype(float)


def shape(mesh):
    """The mesh's own surface. With shape keys Blender takes it from the first key."""
    return _positions_of(mesh.shape_keys.reference_key.data) if mesh.shape_keys else _positions(mesh)


def move(mesh, positions):
    """Move the surface, keeping what each shape key changes."""
    if mesh.shape_keys:
        step = positions - shape(mesh)
        for key in mesh.shape_keys.key_blocks:
            key.data.foreach_set('co', (_positions_of(key.data) + step).ravel().astype(np.float32))
    mesh.vertices.foreach_set('co', np.asarray(positions).ravel().astype(np.float32))
    mesh.update()


@contextmanager
def _own_shape(obj):
    """Measure the surface itself, not the current or animated values of its shape keys."""
    if not obj.data.shape_keys:
        yield
        return
    before = obj.show_only_shape_key, obj.active_shape_key_index
    obj.show_only_shape_key, obj.active_shape_key_index = True, 0
    try:
        yield
    finally:
        obj.show_only_shape_key, obj.active_shape_key_index = before


def _triangles(mesh):
    mesh.calc_loop_triangles()
    values = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get('vertices', values)
    return values.reshape(-1, 3)


def read(cloth=None):
    """Use the simulation cache, before changing the finished mesh."""
    target = bpy.context.scene.designblender.body
    if target is None:
        return
    try:
        collision = body.read(bpy.context, target)
    except (body.BodyError, RuntimeError, ValueError, ReferenceError, AttributeError, TypeError):
        return
    record = drape_record.read(cloth.data) if cloth else None
    if record and record.get('meshSha256'):
        if record['meshSha256'] != body_record.mesh_sha256(collision.positions, collision.triangles):
            return
    return collision


def capture(obj, collision, shape=None, mapping=None, original=None):
    """Keep a collision copy through saves and body removal."""
    previous = obj.data.get(_BODY)
    if previous:
        del obj.data[_BODY]
        if previous.users == 0:
            bpy.data.meshes.remove(previous)
    if collision is None:
        return
    data = bpy.data.meshes.new('Finished collision surface')
    inverse = np.array(shape_object.world_matrix(obj).inverted())
    local = collision.positions @ inverse[:3, :3].T + inverse[:3, 3]
    data.from_pydata(local.tolist(), [], collision.triangles.tolist())
    obj.data[_BODY] = data
    if shape is not None:
        source = original if original is not None else shape
        bp, bt = collision.positions, collision.triangles
        tree = BVHTree.FromPolygons(bp.tolist(), bt.tolist(), all_triangles=True)
        surface = bp, bt, checks._body_normals(bp, bt)[:4]
        good = _signed(tree, source.positions, surface)[0] >= -1e-6
        faces = (source.triangles if original is not None else
                 shape.triangles[(mapping[shape.triangles] >= 0).all(axis=1)])
        cloth = BVHTree.FromPolygons(source.positions.tolist(), faces.tolist(), all_triangles=True)
        hits = cloth.overlap(tree)
        if hits:
            good[np.unique(faces[np.unique(np.array(hits)[:, 0])])] = False
        if original is not None:
            contact = np.zeros(len(shape.positions), bool)
            for i, pid in enumerate(shape.pieces):
                own = original.vertex_piece == original.pieces.index(pid)
                triangles = original.triangles[own[original.triangles].all(axis=1)]
                points = shape.rest[shape.vertex_piece == i]
                found, _ = drape._locate(original.rest, triangles, points)
                if (found < 0).any():
                    flat = np.column_stack((original.rest, np.zeros(len(original.rest))))
                    lookup = BVHTree.FromPolygons(flat.tolist(), triangles.tolist(), all_triangles=True)
                    for j in np.flatnonzero(found < 0):
                        found[j] = lookup.find_nearest((*points[j], 0))[2]
                contact[shape.vertex_piece == i] = good[triangles[found]].all(axis=1)
            good = contact
        eligible = np.ones(len(obj.data.vertices), bool)
        used = np.flatnonzero(mapping >= 0)
        np.logical_and.at(eligible, mapping[used], good[used])
        obj.data.attributes.new(_ELIGIBLE, 'BOOLEAN', 'POINT').data.foreach_set('value', eligible)


def _signed(tree, points, surface):
    positions, faces, (face_n, edge_n, vertex_n, edges) = surface
    nearest = np.array([tree.find_nearest(p)[2] for p in points])
    corners = faces[nearest]
    hit, features = measure.tri_closest_features(points, *[positions[corners[:, i]] for i in range(3)])
    normals = face_n[nearest].copy()
    vertex, edge = features < 3, (features >= 3) & (features < 6)
    normals[vertex] = vertex_n[corners[vertex, features[vertex]]]
    normals[edge] = edge_n[edges[nearest[edge], features[edge] - 3]]
    delta = points - hit
    length = np.linalg.norm(delta, axis=1)
    inside = np.einsum('ij,ij->i', delta, normals) < 0
    direction = np.divide(delta, length[:, None], out=normals.copy(), where=length[:, None] > 1e-20)
    direction[inside] = normals[inside]
    length[inside] *= -1
    return length, direction


def correct(obj):
    """Recheck actual modifier triangles. Keep edits by subtracting only our last move."""
    with _own_shape(obj):
        _correct(obj)


def _correct(obj):
    from . import finished_mesh
    collision = obj.data.get(_BODY)
    if collision is None or obj.mode != 'OBJECT':
        return
    mesh = obj.data
    world = np.array(shape_object.world_matrix(obj))
    if abs(np.linalg.det(world[:3, :3])) < 1e-20:
        return
    local = shape(mesh)
    previous = mesh.attributes.get(_DELTA)
    if previous:
        delta = np.empty(len(local) * 3, np.float32)
        previous.data.foreach_get('vector', delta)
        local -= delta.reshape(-1, 3)
    source = local @ world[:3, :3].T + world[:3, 3]
    faces = _triangles(mesh)
    key = _key(obj, local, faces, world, collision)
    if key in _cache:
        delta = _cache[key]
        mesh.vertices.foreach_set('co', (local + delta).ravel().astype(np.float32))
        if previous is None:
            previous = mesh.attributes.new(_DELTA, 'FLOAT_VECTOR', 'POINT')
        previous.data.foreach_set('vector', delta.ravel())
        mesh.update()
        _cache.move_to_end(key)
        return
    bp = _positions(collision) @ world[:3, :3].T + world[:3, 3]
    bt = _triangles(collision)
    tree = BVHTree.FromPolygons(bp.tolist(), bt.tolist(), all_triangles=True)
    surface = bp, bt, checks._body_normals(bp, bt)[:4]
    base = BVHTree.FromPolygons(source.tolist(), faces.tolist(), all_triangles=True)
    solid = next((m for m in obj.modifiers if m.type == 'SOLIDIFY'), None)
    size = float(np.linalg.norm(world[:3, :3], axis=0).max())
    thickness = abs(solid.thickness) * size if solid else 0
    fabric_thickness = abs(obj.get(finished_mesh._THICKNESS, thickness / size)) * size
    limits, edges = finish.clearance_limits(source, faces, fabric_thickness)
    distance, normal = _signed(tree, source, surface)
    # Existing penetrations and stale drapes must not be pulled out of the body.
    contact = mesh.attributes.get(_ELIGIBLE)
    if contact:
        eligible = np.empty(len(source), bool)
        contact.data.foreach_get('value', eligible)
        eligible &= distance >= -limits
    else:
        eligible = distance >= -1e-6
        baseline_hits = base.overlap(tree)
        if baseline_hits:
            eligible[np.unique(faces[np.unique(np.array(baseline_hits)[:, 0])])] = False
    limits[~eligible] = 0
    # Do not let a correction pass through another fold, pocket or cloth layer.
    shell = thickness * (1 + abs(solid.offset)) if solid and solid.show_viewport else 0
    for i in np.flatnonzero(eligible):
        start = Vector(source[i]) + Vector(normal[i]) * 1e-7
        hit, _, _, length = base.ray_cast(start, Vector(normal[i]), float(limits[i] * 2))
        if hit is not None:
            limits[i] = min(limits[i], max(0, min(length * .45, (length - shell) * .8)))
    required = np.zeros(len(source))
    amount = required.copy()
    inverse = np.linalg.inv(world)
    margin = max(1e-7, min(thickness, fabric_thickness) * .01)

    def write(value):
        position = source + normal * value[:, None]
        coords = position @ inverse[:3, :3].T + inverse[:3, 3]
        move(mesh, coords)
        bpy.context.view_layer.update()
        return coords.astype(np.float32).astype(float)

    coords = write(amount) if previous and np.any(delta) else local.copy()
    for _ in range(12):
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        data = evaluated.to_mesh()
        try:
            p = _positions(data) @ world[:3, :3].T + world[:3, 3]
            t = _triangles(data)
        finally:
            evaluated.to_mesh_clear()
        if not len(p) or not len(t):
            break
        garment = BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)
        hits = garment.overlap(tree)
        # Original subdivision vertices cover each cloth component. Test all
        # crossing faces too; a whole component inside has no crossing faces.
        indexes = [np.arange(min(len(source), len(p)))]
        if solid and solid.show_viewport and len(p) >= 2 * len(source):
            indexes.append(np.arange(len(p)//2, len(p)//2 + len(source)))
        if hits:
            indexes.append(t[np.unique(np.array(hits)[:, 0])].ravel())
        points = p[np.unique(np.concatenate(indexes))]
        signed, _ = _signed(tree, points, surface)
        inside = signed < 0
        samples = points[inside]
        deficits = margin - signed[inside]
        # Vertices alone miss triangles spanning a convex part of the body.
        if hits and not len(samples):
            pairs = np.array(hits)
            tri = p[t[pairs[:, 0]]]
            witnesses = finish.crossing_witnesses(tri, bp[bt[pairs[:, 1]]])
            signed, _ = _signed(tree, witnesses, surface)
            inside = signed <= 0
            samples, deficits = witnesses[inside], margin - signed[inside]
        if not len(samples):
            break
        before = required.copy()
        owners = np.array([base.find_nearest(point)[2] for point in samples])
        step = np.zeros(len(faces))
        np.maximum.at(step, owners, deficits * 1.05)
        vertices = faces[step > 0]
        np.maximum.at(required, vertices.ravel(),
                      (amount[vertices] + step[step > 0, None]).ravel())
        required = np.minimum(required, limits)
        if np.max(required - before) < margin * .01:
            break
        amount = finish.smooth_clearance(required, limits, edges)
        coords = write(amount)
    if previous is None:
        previous = mesh.attributes.new(_DELTA, 'FLOAT_VECTOR', 'POINT')
    delta = (coords - local).astype(np.float32)
    previous.data.foreach_set('vector', delta.ravel())
    mesh.update()
    if key is not None:
        _cache[key] = delta
        while len(_cache) > 32:
            _cache.popitem(last=False)
