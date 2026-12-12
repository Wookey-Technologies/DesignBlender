# SPDX-License-Identifier: Apache-2.0
"""Bounded clearance baked into the finished surface, with no live body target."""

from collections import OrderedDict
from contextlib import contextmanager
import hashlib

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .. import solver
from ..core import checks, cloth_scale, drape, finish, measure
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
    return obj.data.session_uid, collision.session_uid if collision else None, digest.digest()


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
        allowed = eligible(collision, shape, mapping, len(obj.data.vertices), original)
        obj.data.attributes.new(_ELIGIBLE, 'BOOLEAN', 'POINT').data.foreach_set('value', allowed)


def prepare_surface(bp, bt):
    tree = BVHTree.FromPolygons(bp.tolist(), bt.tolist(), all_triangles=True)
    return tree, (bp, bt, checks._body_normals(bp, bt)[:4])


def eligible(collision, shape, mapping, count, original=None):
    """Which finished points came from cloth clear of the body in this pose."""
    source = original if original is not None else shape
    tree, surface = prepare_surface(collision.positions, collision.triangles)
    good = _signed(tree, source.positions, surface)[0] >= -1e-6 * cloth_scale.mesh_unit(source)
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
    eligible = np.ones(count, bool)
    used = np.flatnonzero(mapping >= 0)
    np.logical_and.at(eligible, mapping[used], good[used])
    return eligible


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


def enclosed(points, triangles, bp, bt, inside, crossings=()):
    """Without a crossing, a whole connected patch must be inside or outside.

    A folded sliver or a cap over a hole can give a wrong nearest normal.
    Confirm suspicious patches by winding, once per patch.
    """
    if not inside.any():
        return inside
    parent = solver.components(len(points), triangles)
    if len(crossings):
        inside = inside & ~np.isin(parent, parent[triangles[crossings, 0]])
        if not inside.any():
            return inside
    patches, first = np.unique(parent[inside], return_index=True)
    a, b, c = np.asarray(bp, float)[bt].transpose(1, 0, 2)
    confirmed = [checks._inside_closed(a, b, c, p) for p in points[inside][first]]
    return inside & np.isin(parent, patches[confirmed])


@contextmanager
def enabled(context, objects):
    """Blender returns the unmodified mesh for objects disabled in the viewport."""
    from . import finished_mesh
    hidden = [obj for obj in objects if obj.hide_viewport]
    try:
        for obj in hidden:
            finished_mesh.enable_in_viewport(obj)
        yield
    finally:
        for obj in hidden:
            obj.hide_viewport = True
        if hidden:
            context.view_layer.update()


def evaluated(obj, world, *, layers=False):
    """Read modifier triangles in world space, with piece IDs for layer checks."""
    from . import finish_layers
    data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    surface = _positions(data) @ world[:3, :3].T + world[:3, 3], _triangles(data)
    return (*surface, finish_layers.pieces(data, obj.data)[0]) if layers else surface


def correct(obj):
    """Recheck actual modifier triangles. Keep edits by subtracting only our last move."""
    if obj.mode != 'OBJECT':
        return
    with enabled(bpy.context, [obj]), _own_shape(obj):
        _correct(obj)


def _correct(obj):
    from . import finish_layers, finished_mesh
    mesh = obj.data
    collision = mesh.get(_BODY)
    faces = _triangles(mesh)
    layout = finish_layers.sheets(obj, faces)
    if not collision and layout is None:
        return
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
    solid = next((m for m in obj.modifiers if m.type == 'SOLIDIFY'), None)
    size = float(np.linalg.norm(world[:3, :3], axis=0).max())
    thickness = abs(solid.thickness) * size if solid else 0
    fabric_thickness = abs(obj.get(finished_mesh._THICKNESS, thickness / size)) * size
    shell = thickness * (1 + abs(solid.offset)) if solid and solid.show_viewport else 0
    contact = mesh.attributes.get(_ELIGIBLE)
    eligible = None
    if contact:
        eligible = np.empty(len(source), bool)
        contact.data.foreach_get('value', eligible)
    inverse = np.linalg.inv(world[:3, :3])
    coords = shape(mesh) if previous else local

    def write(position):
        nonlocal coords
        wanted = local + (position - source) @ inverse.T
        if not np.array_equal(coords, wanted):
            move(mesh, wanted)
            coords = wanted

    # The first layer check usually needs exactly the triangles just
    # measured against the body. Reuse that pass without another update.
    last, surface = None, None

    def evaluate(position, layers=False):
        nonlocal last, surface
        if position is not last:
            write(position)
            surface = evaluated(obj, world, layers=layout is not None)
            last = position
        return surface if layers else surface[:2]

    position = source
    tree = None
    if collision:
        bp = _positions(collision) @ world[:3, :3].T + world[:3, 3]
        bt = _triangles(collision)
        prepared = prepare_surface(bp, bt)
        tree = prepared[0]
        position = clear_frame(source, faces, bp, bt, evaluate, fabric_thickness, shell, eligible,
                               unit=mesh.get(finished_mesh._UNIT, 1.), prepared=prepared, layout=layout)
    write(finish_layers.clear(position, faces, lambda p: evaluate(p, True), fabric_thickness, layout, tree))
    if previous is None:
        previous = mesh.attributes.new(_DELTA, 'FLOAT_VECTOR', 'POINT')
    delta = (coords.astype(np.float32) - local).astype(np.float32)
    previous.data.foreach_set('vector', delta.ravel())
    mesh.update()
    if key is not None:
        _cache[key] = delta
        while len(_cache) > 32:
            _cache.popitem(last=False)


def clear_frame(source, faces, bp, bt, evaluate, fabric_thickness, shell, eligible=None, *,
                unit=1., contact=None, prepared=None, layout=None):
    """Return corrected control points for one pose, all in world space.

    evaluate(points) supplies the finished positions and triangles, including
    the shell. Only points that cleared the body before welding may move.
    """
    tree, surface = prepared or prepare_surface(bp, bt)
    base = BVHTree.FromPolygons(source.tolist(), faces.tolist(), all_triangles=True)
    limits, edges = finish.clearance_limits(source, faces, fabric_thickness)
    distance, normal = _signed(tree, source, surface)
    if eligible is not None:
        eligible = eligible & (distance >= -limits)
    else:
        eligible = distance >= -1e-6 * unit
        baseline_hits = base.overlap(tree)
        if baseline_hits:
            eligible[np.unique(faces[np.unique(np.array(baseline_hits)[:, 0])])] = False
    limits[~eligible] = 0
    # Do not let a correction pass through another fold, pocket or cloth layer.
    lining = np.zeros(len(source), bool)
    if layout:
        lining[faces[layout.turned[layout.sheet]]] = True
    for i in np.flatnonzero(eligible):
        start = Vector(source[i]) + Vector(normal[i]) * (1e-7 * unit)
        hit, _, index, length = base.ray_cast(start, Vector(normal[i]), float(limits[i] * 2))
        if hit is not None:
            # A lining can carry its shell out with it in the layer pass.
            if lining[i] and not layout.turned[layout.sheet[index]]:
                continue
            limits[i] = min(limits[i], max(0, min(length * .45, (length - shell) * .8)))
    required = np.zeros(len(source))
    amount = required.copy()
    margin = max(1e-7 * unit, fabric_thickness * .01)
    last = np.zeros(len(faces))
    best, score = source, None
    for _ in range(12):
        position = source + normal * amount[:, None]
        p, t = evaluate(position)
        if not len(p) or not len(t):
            break
        garment = BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)
        hits = np.asarray(garment.overlap(tree), int).reshape(-1, 2)
        # Original subdivision vertices cover each cloth component. Test all
        # crossing faces too; a whole component inside has no crossing faces.
        test = np.zeros(len(p), bool)
        test[:len(source)] = True
        if shell and len(p) >= 2 * len(source):
            test[len(p)//2:len(p)//2 + len(source)] = True
        test[t[hits[:, 0]]] = True
        depth = np.zeros(len(p))
        depth[test] = _signed(tree, p[test], surface)[0]
        inside = depth < 0
        if not len(hits):
            inside = enclosed(p, t, bp, bt, inside)
        samples, deficits = p[inside], margin - depth[inside]
        # A clear corner on every side can still hide a crossing in the middle.
        # Don't wait for unrelated vertices to clear before testing those faces.
        pairs = hits[~inside[t[hits[:, 0]]].any(axis=1)]
        if len(pairs):
            tri = p[t[pairs[:, 0]]]
            witnesses = finish.crossing_witnesses(tri, bp[bt[pairs[:, 1]]])
            signed, _ = _signed(tree, witnesses, surface)
            buried = signed <= 0
            samples = np.concatenate((samples, witnesses[buried]))
            deficits = np.concatenate((deficits, margin - signed[buried]))
        # Opposing surfaces can leave no room. Keep the best measured pass.
        remaining = (len(np.unique(hits[:, 0])) + inside.sum(), deficits.max(initial=0))
        if score is None or remaining < score:
            best, score = position, remaining
        if not len(samples):
            break
        before = required.copy()
        owners = np.array([base.find_nearest(point)[2] for point in samples])
        step = np.zeros(len(faces))
        np.maximum.at(step, owners, deficits * 1.05)
        # On a tight bend the control points move in different directions.
        # Continue a previous step where subdivision absorbed most of it.
        step = np.maximum(step, np.minimum(last, 3 * step))
        last = step
        vertices = faces[step > 0]
        np.maximum.at(required, vertices.ravel(),
                      (amount[vertices] + step[step > 0, None]).ravel())
        required = np.minimum(required, limits)
        if np.max(required - before) < margin * .01:
            break
        amount = finish.smooth_clearance(required, limits, edges)
    if contact is not None:
        contact(normal, limits, np.linalg.norm(best - source, axis=1))
    return best
