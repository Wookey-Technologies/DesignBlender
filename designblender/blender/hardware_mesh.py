# SPDX-License-Identifier: Apache-2.0
"""Shared mesh instances, with one rigid frame per hardware anchor."""
import json

import bpy
import numpy as np
from mathutils import Matrix

from ..core import hardware, skinning
from . import field_edit, finish_armature, shape_object

NAME = 'Hardware'
MARK = 'designblender_hardware'
_HAS = 'designblender_has_hardware'
MESHES = 'designblender_hardware_meshes'
_PROBE = 'designblender_hardware_frames'
LIVE = True
BOTH = True


def items(garment):
    return [(p, x) for p in garment.pieces for x in p.hardware]


def link_mesh(root, garment, mesh):
    if MESHES not in root:
        root[MESHES] = {}
    for key, current in root[MESHES].items():
        if current == mesh:
            return key
    key = garment.new_id('mesh')
    root[MESHES][key] = mesh
    return key


def _same(a, b):
    """Equal meshes, allowing for rounding: Blender repeats a subdivision only to about 1e-7."""
    def read(collection, field, count, dtype):
        values = np.empty(len(collection)*count, dtype)
        collection.foreach_get(field, values)
        return values
    if (len(a.vertices) != len(b.vertices) or len(a.loops) != len(b.loops)
            or len(a.polygons) != len(b.polygons) or len(a.edges) != len(b.edges)
            or a.uv_layers.active_index != b.uv_layers.active_index
            or [(u.name, u.active_render, u.active_clone) for u in a.uv_layers]
                != [(u.name, u.active_render, u.active_clone) for u in b.uv_layers]):
        return False
    for name, field, count in (('edges', 'vertices', 2), ('loops', 'vertex_index', 1), ('polygons', 'loop_total', 1),
                               ('polygons', 'material_index', 1), ('polygons', 'use_smooth', 1)):
        if not np.array_equal(*(read(getattr(m, name), field, count, np.int32) for m in (a, b))):
            return False
    points = read(a.vertices, 'co', 3, np.float32)
    size = np.abs(points).max(initial=0)
    if not np.allclose(points, read(b.vertices, 'co', 3, np.float32), rtol=0, atol=size*1e-6):
        return False
    if not np.allclose(*(read(m.corner_normals, 'vector', 3, np.float32) for m in (a, b)), rtol=0, atol=1e-3):
        return False
    return all(np.allclose(read(u.uv, 'vector', 2, np.float32), read(v.uv, 'vector', 2, np.float32), rtol=0, atol=1e-5)
               for u, v in zip(a.uv_layers, b.uv_layers))


def export_settings(mesh):
    return mesh.designblender_light_mesh, mesh.designblender_part_target


def link_source(root, garment, source, *, previous=None):
    """Keep live meshes, or reuse a snapshot of the rendered modifier result."""
    if source.mode == 'EDIT':
        source.update_from_editmode()
    if not any(m.show_render for m in source.modifiers):
        return link_mesh(root, garment, source.data)
    # Refresh the selected snapshot without changing other copies of it.
    refresh = previous and (previous == source.data or previous.get('hardware_source') == source)
    probe = source.copy()
    bpy.context.scene.collection.objects.link(probe)
    try:
        probe.hide_viewport = False
        for modifier in probe.modifiers:
            modifier.show_viewport = modifier.show_render
            if modifier.type == 'SUBSURF':
                modifier.levels = modifier.render_levels
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = probe.evaluated_get(depsgraph)
        data = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        try:
            materials = [slot.material.original if slot.material else None for slot in evaluated.material_slots]
            for key, mesh in root.get(MESHES, {}).items():
                if not isinstance(mesh, bpy.types.Mesh) or mesh.get('hardware_source') != source:
                    continue
                if refresh and export_settings(mesh) != export_settings(previous):
                    continue
                if list(mesh.materials) == materials and _same(mesh, data):
                    return key
        finally:
            evaluated.to_mesh_clear()
        mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
        for i, material in enumerate(materials):
            mesh.materials[i] = material
        mesh['hardware_source'] = source
        if refresh:
            mesh.designblender_light_mesh, mesh.designblender_part_target = export_settings(previous)
        return link_mesh(root, garment, mesh)
    finally:
        bpy.data.objects.remove(probe, do_unlink=True)


def part_width(root, item):
    mesh = mesh_for(root, item)
    if mesh is None or not len(mesh.vertices):
        return .01
    points = np.empty(len(mesh.vertices)*3, np.float32)
    mesh.vertices.foreach_get('co', points)
    return max(float(np.ptp(points.reshape(-1, 3)[:, 0]))*abs(item.scale[0]), .0001)


def mesh_for(root, item):
    mesh = root.get(MESHES, {}).get(item.mesh)
    return mesh if isinstance(mesh, bpy.types.Mesh) else None


def pattern_matrix(item):
    """Map local XY into the flat pattern, including the back face's reversed Y."""
    c, s = np.cos(item.rotation), np.sin(item.rotation)
    scale = np.array(item.scale[:2]) * (1, -1 if item.side == 'back' else 1)
    return scale[:, None] * ((c, s), (-s, c))


def footprints(root, garment):
    """Project the modeled mounting face into each weighted part's pattern."""
    result, meshes = {}, {}
    for piece, item in items(garment):
        if not item.weight or piece.state == 'off':
            continue
        mesh = mesh_for(root, item)
        if mesh is None or not len(mesh.vertices):
            continue
        if item.mesh not in meshes:
            points = np.empty(len(mesh.vertices)*3, np.float64)
            mesh.vertices.foreach_get('co', points)
            meshes[item.mesh] = points.reshape(-1, 3)[:, :2]
        result[item.id] = meshes[item.mesh] @ pattern_matrix(item) + item.position
    return result


def instances(root):
    return [obj for obj in root.children if obj.get(MARK)]


def _probe(root):
    return next((obj for obj in root.children if obj.get(_PROBE)), None)


def anchor_weights(root, item, names):
    """The shared weights of an attached item's rigid frame."""
    probe = _probe(root)
    entries = json.loads(probe[_PROBE])
    index = next(i for i, entry in enumerate(entries) if entry[0] == item)
    weights = np.zeros((1, len(names)))
    for group in probe.data.vertices[4*index].groups:
        name = probe.vertex_groups[group.group].name
        if name in names:
            weights[0, names.index(name)] = group.weight
    return skinning.limit(weights)[0]


def remove(root):
    for obj in [*instances(root), *([_probe(root)] if _probe(root) else [])]:
        data = obj.data
        owned = bool(obj.get(_PROBE))
        bpy.data.objects.remove(obj, do_unlink=True)
        if owned and data.users == 0:
            bpy.data.meshes.remove(data)


def _new(root, mesh, name):
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = root
    for collection in root.users_collection:
        collection.objects.link(obj)
    return obj


def _anchor_weights(source, surface, found, bary, names):
    vertices = surface.vertices
    if surface.back_vertices is not None:
        vertices = np.concatenate((vertices, surface.back_vertices))
    corners = vertices[np.maximum(found, 0)]
    groups = {g.index: names.index(g.name) for g in source.vertex_groups if g.name in names}
    values = {}
    evaluated = source.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=bpy.context.evaluated_depsgraph_get())
    try:
        for index in np.unique(corners):
            value = np.zeros(len(names))
            for group in data.vertices[int(index)].groups:
                if group.group in groups:
                    value[groups[group.group]] = group.weight
            values[index] = value
    finally:
        evaluated.to_mesh_clear()
    weights = np.array([[values[index] for index in face] for face in corners])
    weights = np.einsum('ni,nij->nj', bary, weights)
    return skinning.limit(weights)


def _rig_frames(root, source, surface, entries, frames, found, bary):
    """Four probe points share the center's blended weights; the mesh stays rigid."""
    rig = source.get(finish_armature._RIG)
    probe = _probe(root)
    if not rig:
        if probe:
            data = probe.data
            bpy.data.objects.remove(probe, do_unlink=True)
            if not data.users:
                bpy.data.meshes.remove(data)
        return frames
    stamp = json.dumps([(x.id, x.position, x.rotation, x.side, x.lift, p.grain) for p, x in entries])
    if (probe is None or probe.get(_PROBE) != stamp or probe.get('source') != source
            or probe.get('source_mesh') != source.data or probe.get('rig') != rig):
        if probe is None:
            probe = _new(root, bpy.data.meshes.new('Hardware frames'), 'Hardware frames')
            probe[_PROBE] = stamp
            probe.hide_render = True
            probe.hide_set(True)
        probe.matrix_world = Matrix.Identity(4)
        probe.modifiers.clear()
        probe.vertex_groups.clear()
        names = [b.name for b in rig.data.bones if b.use_deform]
        weights = _anchor_weights(source, surface, found, bary, names)
        points = np.concatenate((frames[:, :1], frames[:, :1]+frames[:, 1:]), axis=1).reshape(-1, 3)
        probe.modifiers.clear()
        probe.data.clear_geometry()
        probe.data.from_pydata(points.tolist(), [], [])
        weights = np.repeat(weights, 4, axis=0)
        volume = source.get(finish_armature._VOLUME, False)
        rest = finish_armature._unpose(probe, rig, volume, names, weights)
        finish_armature.apply(probe, (rig, volume, names, weights, rest))
        probe[_PROBE], probe['source'], probe['source_mesh'], probe['rig'] = stamp, source, source.data, rig
    evaluated = probe.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = evaluated.to_mesh()
    try:
        local = finish_armature._positions(data)
        world = np.array(shape_object.world_matrix(probe))
        points = (local @ world[:3, :3].T+world[:3, 3]).reshape(-1, 4, 3)
    finally:
        evaluated.to_mesh_clear()
    axes = points[:, 1:]-points[:, :1]
    # A blended bone transform can shear. Keep only its proper rotation.
    u, _, vt = np.linalg.svd(axes.transpose(0, 2, 1))
    rotation = u @ vt
    u[:, :, -1] *= np.linalg.det(rotation)[:, None]
    rotation = u @ vt
    return np.concatenate((points[:, :1], rotation.transpose(0, 2, 1)), axis=1)


def refresh(root, garment, surface, source, cache, live=False):
    from . import finish_animation, surface_parts
    entries, frames, found, bary = hardware.frames(garment, surface, cache)
    present = {x.id for _, x in entries}
    objects = {obj[MARK]: obj for obj in instances(root)}
    invalid = {item.id for (_, item), triangle in zip(entries, found) if triangle < 0}
    present -= invalid
    # Simulated view borrows the baked objects, but not the finish's bone weights.
    borrowed = finish_animation.active(root) and surface.mid_surface
    for key in objects.keys()-present:
        if borrowed and objects[key].get(finish_animation._PART):
            surface_parts._visibility(objects[key], None)
            continue
        if field_edit.defer_remove(root, objects[key]):
            continue
        bpy.data.objects.remove(objects[key], do_unlink=True)
        del objects[key]
    baking = finish_animation.baking(root)
    matrices = []
    if entries:
        if not borrowed:
            frames = _rig_frames(root, source, surface, entries, frames, found, bary)
        # Build the whole row at once, including nonuniform scales.
        scales = np.array([item.scale for _, item in entries])
        matrices = np.tile(np.eye(4), (len(entries), 1, 1))
        matrices[:, :3, :3] = frames[:, 1:].transpose(0, 2, 1)*scales[:, None, :]
        matrices[:, :3, 3] = frames[:, 0]
        matrices = matrices.tolist()
    missing = []
    for (piece, item), matrix, triangle in zip(entries, matrices, found):
        if triangle < 0:
            continue
        mesh, obj = mesh_for(root, item), objects.get(item.id)
        if mesh is None:
            missing.append(item.name)
            if obj:
                bpy.data.objects.remove(obj, do_unlink=True)
            continue
        if obj is None:
            obj = _new(root, mesh, item.name)
            obj[MARK] = item.id
            obj.hide_select = True
        elif obj.data != mesh:
            obj.data = mesh
        if baking:
            obj[surface_parts._PIECE] = piece.id
        obj.matrix_world = Matrix(matrix)
        surface_parts._visibility(obj, source)
    warnings = tuple(sorted(set(missing)))
    if warnings and cache.get('missing') != warnings:
        bpy.ops.designblender._fabric_report('EXEC_DEFAULT', message='Missing hardware mesh; skipped: '+', '.join(warnings))
    cache['missing'] = warnings


def register():
    pass


def unregister():
    pass
