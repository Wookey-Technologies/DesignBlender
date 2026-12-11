# SPDX-License-Identifier: Apache-2.0
"""Attach a finished garment at the draped pose, without moving the avatar."""

from contextlib import contextmanager

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from ..core import skinning
from . import shape_object

_RIG = 'designblender_finish_rig'
_VOLUME = 'designblender_finish_volume'


def _positions(mesh):
    value = np.empty(len(mesh.vertices)*3, np.float32)
    mesh.vertices.foreach_get('co', value)
    return value.reshape(-1, 3).astype(float)


def _modifier(obj, rig, volume):
    modifier = obj.modifiers.new('Follow Avatar', 'ARMATURE')
    modifier.object = rig
    modifier.use_vertex_groups = True
    modifier.use_bone_envelopes = False
    modifier.use_deform_preserve_volume = volume
    return modifier


def _body(target):
    if target is None:
        raise ValueError('Choose the garment’s body before attaching.')
    modifiers = [m for m in target.modifiers if m.type == 'ARMATURE' and m.object and m.show_viewport]
    if len(modifiers) != 1:
        raise ValueError('Choose a body with one active Armature modifier before attaching.')
    modifier = modifiers[0]
    return modifier.object, modifier.use_deform_preserve_volume


def _surface(target, rig, names):
    graph = bpy.context.evaluated_depsgraph_get()
    points, triangles, weights = [], [], []
    count = 0
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH' or obj.get(_RIG) or obj.hide_viewport:
            continue
        if not any(m.type == 'ARMATURE' and m.object == rig and m.show_viewport for m in obj.modifiers):
            continue
        evaluated = obj.evaluated_get(graph)
        if not evaluated.is_evaluated:
            continue
        data = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            data.calc_loop_triangles()
            if not data.loop_triangles:
                continue
            groups = {g.index: names.index(g.name) for g in obj.vertex_groups if g.name in names}
            value = np.zeros((len(data.vertices), len(names)))
            for vertex in data.vertices:
                for group in vertex.groups:
                    if group.group in groups:
                        value[vertex.index, groups[group.group]] = group.weight
            faces = np.array([t.vertices[:] for t in data.loop_triangles])
            faces = faces[(value[faces].sum(axis=2) > 1e-8).all(axis=1)]
            if not len(faces):
                continue
            value /= np.maximum(value.sum(axis=1)[:, None], 1e-30)
            world = np.array(evaluated.matrix_world)
            local = _positions(data)
            points.append(local @ world[:3, :3].T + world[:3, 3])
            triangles.append(faces + count)
            weights.append(value)
            count += len(local)
        finally:
            evaluated.to_mesh_clear()
    if not points:
        raise ValueError('The body has no weighted surface. Add bone weights to the body before attaching.')
    return np.concatenate(points), np.concatenate(triangles), np.concatenate(weights)


def _weights(obj, target, rig, names):
    points, triangles, weights = _surface(target, rig, names)
    corners = points[triangles]
    normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-30)
    tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
    world = np.array(shape_object.world_matrix(obj))
    from . import finish_clearance
    cloth = finish_clearance.shape(obj.data) @ world[:3, :3].T + world[:3, 3]
    obj.data.calc_loop_triangles()
    faces = np.array([t.vertices[:] for t in obj.data.loop_triangles])
    p = cloth[faces]
    normal = np.zeros_like(cloth)
    np.add.at(normal, faces.ravel(), np.repeat(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), 3, axis=0))
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-30)
    result = np.empty((len(cloth), len(names)))
    radius = np.linalg.norm(np.ptp(points, axis=0))*.005
    for i, point in enumerate(cloth):
        nearest = tree.find_nearest(point)
        reach = max(nearest[3]*1.5, radius)
        limit = 16 * reach
        candidates = tree.find_nearest_range(point, reach) or [nearest]
        while True:
            faces = np.fromiter((h[2] for h in candidates), int, len(candidates))
            facing = normals[faces] @ normal[i]
            if (facing > .2).any() or reach >= limit:
                break
            reach *= 2
            candidates = tree.find_nearest_range(point, reach) or candidates
        # Prefer the outward surface facing this cloth, even beside another shell.
        distance = np.fromiter((h[3] for h in candidates), float, len(candidates))
        hit, _, face, _ = candidates[int(np.argmin(distance / (.15 + np.maximum(0, facing))**2))]
        a, b, c = corners[face]
        u, v, d = b-a, c-a, np.array(hit)-a
        uu, uv, vv = u@u, u@v, v@v
        den = max(uu*vv-uv*uv, 1e-30)
        second, third = (vv*(u@d)-uv*(v@d))/den, (uu*(v@d)-uv*(u@d))/den
        bary = np.maximum([1-second-third, second, third], 0)
        bary /= max(bary.sum(), 1e-30)
        result[i] = bary @ weights[triangles[face]]
    edges = np.array([e.vertices[:] for e in obj.data.edges], int).reshape(-1, 2)
    return skinning.smooth(result, edges)


def _write_weights(obj, names, weights):
    for i, name in enumerate(names):
        group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        group.remove(list(range(len(weights))))
        for vertex in np.flatnonzero(weights[:, i] > 0):
            group.add([int(vertex)], float(weights[vertex, i]), 'REPLACE')


@contextmanager
def _probe(obj, rig, volume, names, weights):
    data = bpy.data.meshes.new('Attachment pose check')
    local = _positions(obj.data)
    data.from_pydata(local.tolist(), [], [])
    probe = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(probe)
    probe.matrix_world = shape_object.world_matrix(obj)
    _write_weights(probe, names, weights)
    _modifier(probe, rig, volume)
    def evaluate(value):
        data.vertices.foreach_set('co', value.ravel().astype(np.float32))
        data.update()
        bpy.context.view_layer.update()
        evaluated = probe.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            return _positions(mesh)
        finally:
            evaluated.to_mesh_clear()

    try:
        yield evaluate
    finally:
        bpy.data.objects.remove(probe, do_unlink=True)
        bpy.data.meshes.remove(data)


def _unpose(obj, rig, volume, names, weights, local=None):
    """Probe Blender itself, including dual quaternions, scales and bendy bones."""
    from . import finish_clearance
    local = finish_clearance.shape(obj.data) if local is None else local
    world = np.array(shape_object.world_matrix(obj))
    with _probe(obj, rig, volume, names, weights) as evaluate:
        rest = local.copy()
        for iteration, step in enumerate((1., .001, .001, .001)):
            posed = evaluate(rest)
            error = local-posed
            error_world = error @ world[:3, :3].T
            active = np.linalg.norm(error_world, axis=1) > (1e-8 if iteration == 0 else .00005)
            if not active.any():
                return rest
            columns = []
            for axis in np.eye(3):
                distance = np.maximum(step, np.max(abs(rest), axis=1)*.01)
                columns.append((evaluate(rest+axis*distance[:, None])-posed)/distance[:, None])
            linear = np.stack(columns, axis=2)
            rest[active] += skinning.inverse(linear[active], error[active])
        error = (evaluate(rest)-local) @ world[:3, :3].T
        if np.linalg.norm(error, axis=1).max() > .0001:
            raise ValueError('This pose cannot keep the drape within 0.1 mm. Restore bone scales or choose a less folded pose before attaching.')
        return rest


def prepare(obj, target, painted=None):
    """Read the body's weights, except where `painted` gives a mask, bone names and weights."""
    rig, volume = _body(target)
    names = [b.name for b in rig.data.bones if b.use_deform]
    if not names:
        raise ValueError('The body’s armature has no deforming bones.')
    if any(g.name in names for g in obj.vertex_groups if g.name in {'Fabric Thickness', 'Graphic Shell'}):
        raise ValueError('A bone uses a garment thickness group’s name. Rename that bone before attaching.')
    weights = _weights(obj, target, rig, names)
    if painted is not None:
        mask, order, values = painted
        weights[mask] = 0
        for i, name in enumerate(names):
            if name in order:
                weights[mask, i] = values[mask, order.index(name)]
    rest = _unpose(obj, rig, volume, names, weights)
    return rig, volume, names, weights, rest


def apply(obj, prepared):
    rig, volume, names, weights, rest = prepared
    from . import finish_clearance, finish_edits
    mesh = obj.data

    def unpose(local):
        return _unpose(obj, rig, volume, names, weights, local)

    # Anything here can fail, so calculate it all before changing the mesh.
    shape = finish_clearance.shape(mesh)
    base, base_rest = shape, rest
    delta = mesh.attributes.get(finish_clearance._DELTA)
    if delta:
        values = np.empty(len(delta.data)*3, np.float32)
        delta.data.foreach_get('vector', values)
        base = shape-values.reshape(-1, 3)
        base_rest = unpose(base)
    automatic = finish_edits.base(mesh)
    if automatic is not None:
        if np.abs(automatic-base).max(initial=0) <= finish_edits.tolerance(base):
            automatic = base_rest
        else:
            automatic = unpose(automatic)
    keys = [unpose(finish_clearance._positions_of(key.data))
            for key in (mesh.shape_keys.key_blocks if mesh.shape_keys else ())]

    if delta:
        delta.data.foreach_set('vector', (rest-base_rest).ravel().astype(np.float32))
    if automatic is not None:
        mesh.attributes[finish_edits._BASE].data.foreach_set('vector', automatic.ravel().astype(np.float32))
    if obj.get(_RIG) != rig:
        for modifier in [m for m in obj.modifiers if m.type == 'ARMATURE']:
            obj.modifiers.remove(modifier)
    # An update keeps the modifier where the user put it, and any others they added.
    modifier = next((m for m in obj.modifiers if m.type == 'ARMATURE' and m.object == rig), None)
    if modifier is None:
        modifier = _modifier(obj, rig, volume)
        obj.modifiers.move(len(obj.modifiers)-1, 0)
    modifier.use_deform_preserve_volume = volume
    _write_weights(obj, names, weights)
    mesh.vertices.foreach_set('co', rest.ravel().astype(np.float32))
    for key, value in zip(mesh.shape_keys.key_blocks if keys else (), keys):
        key.data.foreach_set('co', value.ravel().astype(np.float32))
    mesh.update()
    obj[_RIG], obj[_VOLUME] = rig, volume
    return modifier


def attach(obj, target):
    if obj.get(_RIG):
        raise ValueError('This finished mesh already follows the avatar. Update it after a new drape to attach again.')
    from . import finish_edits, finished_mesh
    with finish_edits.automatic(obj):
        apply(obj, prepare(obj, target))
        finish_edits.remember_bones(obj)
    obj[finished_mesh._BODY] = target


def follow_surface(obj, source):
    """Give a surface part the cloth's weights, including evaluated thickness.

    The part was built in the current pose. Inverting that same pose keeps it
    in place and lets Blender deform it during animation, export and rendering.
    """
    if not len(obj.data.vertices):
        return
    rig = source.get(_RIG)
    if not rig:
        for modifier in list(obj.modifiers):
            if modifier.type == 'ARMATURE':
                obj.modifiers.remove(modifier)
        if _RIG in obj:
            del obj[_RIG]
        return
    names = [b.name for b in rig.data.bones if b.use_deform]
    graph = bpy.context.evaluated_depsgraph_get()
    evaluated = source.evaluated_get(graph)
    data = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    try:
        data.calc_loop_triangles()
        triangles = np.array([t.vertices[:] for t in data.loop_triangles])
        world = np.array(shape_object.world_matrix(source))
        points = _positions(data) @ world[:3, :3].T + world[:3, 3]
        groups = {g.index: names.index(g.name) for g in source.vertex_groups if g.name in names}
        weights = np.zeros((len(points), len(names)))
        for vertex in data.vertices:
            for group in vertex.groups:
                if group.group in groups:
                    weights[vertex.index, groups[group.group]] = group.weight
    finally:
        evaluated.to_mesh_clear()
    tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
    world = np.array(shape_object.world_matrix(obj))
    positions = _positions(obj.data) @ world[:3, :3].T + world[:3, 3]
    result = np.zeros((len(positions), len(names)))
    for i, point in enumerate(positions):
        hit, _, face, _ = tree.find_nearest(point)
        a, b, c = points[triangles[face]]
        arms = np.column_stack((b-a, c-a))
        u, v = np.linalg.lstsq(arms, np.array(hit)-a, rcond=None)[0]
        bary = np.maximum([1-u-v, u, v], 0)
        result[i] = bary @ weights[triangles[face]] / bary.sum()
    # Keep the same four-influence limit as the cloth without blurring its weights.
    keep = np.argsort(-result, axis=1, kind='stable')[:, :4]
    limited = np.zeros_like(result)
    np.put_along_axis(limited, keep, np.take_along_axis(result, keep, axis=1), axis=1)
    limited /= np.maximum(limited.sum(axis=1)[:, None], 1e-30)
    volume = source.get(_VOLUME, False)
    rest = _unpose(obj, rig, volume, names, limited)
    apply(obj, (rig, volume, names, limited, rest))


def clearance(obj):
    """Change thickness or density in the posed cloth, then store it un-posed again."""
    from . import finish_clearance
    rig = obj[_RIG]
    modifier = next(m for m in obj.modifiers if m.type == 'ARMATURE' and m.object == rig)
    names = [b.name for b in rig.data.bones if b.use_deform]
    groups = {g.index: names.index(g.name) for g in obj.vertex_groups if g.name in names}
    weights = np.zeros((len(obj.data.vertices), len(names)))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in groups:
                weights[v.index, groups[g.group]] = g.weight
    original = finish_clearance.shape(obj.data)
    delta = obj.data.attributes.get(finish_clearance._DELTA)
    values = np.zeros_like(original)
    if delta:
        delta.data.foreach_get('vector', values.ravel())
    baseline = original-values
    with _probe(obj, rig, modifier.use_deform_preserve_volume, names, weights) as evaluate:
        posed = evaluate(original)
        posed_delta = posed-evaluate(baseline)
    shown = modifier.show_viewport, modifier.show_render
    modifier.show_viewport = modifier.show_render = False
    try:
        finish_clearance.move(obj.data, posed)
        if delta:
            delta.data.foreach_set('vector', posed_delta.ravel().astype(np.float32))
        obj.data.update()
        target = bpy.context.scene.designblender.body
        if target and any(m.type == 'ARMATURE' and m.object == rig for m in target.modifiers):
            collision = finish_clearance.read()
            if collision is not None:
                finish_clearance.capture(obj, collision)
        finish_clearance.correct(obj)
        rest = _unpose(obj, rig, modifier.use_deform_preserve_volume, names, weights)
        finish_clearance.move(obj.data, rest)
        delta = obj.data.attributes.get(finish_clearance._DELTA)
        if delta:
            delta.data.foreach_set('vector', (rest-baseline).ravel().astype(np.float32))
        obj.data.update()
    except Exception:
        finish_clearance.move(obj.data, original)
        if delta:
            delta.data.foreach_set('vector', values.ravel().astype(np.float32))
        obj.data.update()
        raise
    finally:
        modifier.show_viewport, modifier.show_render = shown
