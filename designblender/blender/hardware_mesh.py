# SPDX-License-Identifier: Apache-2.0
"""Shared mesh instances, with one rigid frame per hardware anchor."""
import json

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix

from ..core import hardware
from . import finish_armature, shape_object, store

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


def mesh_for(root, item):
    mesh = root.get(MESHES, {}).get(item.mesh)
    return mesh if isinstance(mesh, bpy.types.Mesh) else None


def instances(root):
    return [obj for obj in root.children if obj.get(MARK)]


def _probe(root):
    return next((obj for obj in root.children if obj.get(_PROBE)), None)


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
    keep = np.argsort(-weights, axis=1, kind='stable')[:, :4]
    limited = np.zeros_like(weights)
    np.put_along_axis(limited, keep, np.take_along_axis(weights, keep, axis=1), axis=1)
    return limited/np.maximum(limited.sum(axis=1)[:, None], 1e-30)


def _rig_frames(root, source, surface, entries, frames, found, bary):
    """Four probe points share the center's blended weights; the mesh stays rigid."""
    rig = source.get(finish_armature._RIG)
    probe = _probe(root)
    stamp = json.dumps([(x.id, x.position, x.rotation, x.side, x.lift, p.grain) for p, x in entries])
    if not rig:
        if probe:
            data = probe.data
            bpy.data.objects.remove(probe, do_unlink=True)
            if not data.users:
                bpy.data.meshes.remove(data)
        return frames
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
    from . import surface_parts
    entries, frames, found, bary = hardware.frames(garment, surface, cache)
    present = {x.id for _, x in entries}
    objects = {obj[MARK]: obj for obj in instances(root)}
    invalid = {item.id for (_, item), triangle in zip(entries, found) if triangle < 0}
    present -= invalid
    for key in objects.keys()-present:
        bpy.data.objects.remove(objects[key], do_unlink=True)
        del objects[key]
    if len(entries):
        frames = _rig_frames(root, source, surface, entries, frames, found, bary)
    missing = []
    for (piece, item), frame, triangle in zip(entries, frames, found):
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
        center, right, up, normal = frame
        matrix = np.eye(4)
        matrix[:3, :3] = np.column_stack((right, up, normal))*item.scale
        matrix[:3, 3] = center
        obj.matrix_world = Matrix(matrix)
        surface_parts._visibility(obj, source)
    warnings = tuple(sorted(set(missing)))
    if warnings and cache.get('missing') != warnings:
        bpy.ops.designblender._fabric_report('EXEC_DEFAULT', message='Missing hardware mesh; skipped: '+', '.join(warnings))
    cache['missing'] = warnings


@persistent
def _frame_changed(scene, *_):
    from . import surface_parts
    for root in store.roots(scene):
        source = surface_parts._source(root)
        if root.get(_HAS) and source and source.get(finish_armature._RIG):
            surface_parts.refresh(root, live=True)


def register():
    bpy.app.handlers.frame_change_post.append(_frame_changed)


def unregister():
    bpy.app.handlers.frame_change_post.remove(_frame_changed)
