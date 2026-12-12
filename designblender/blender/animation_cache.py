# SPDX-License-Identifier: Apache-2.0
"""Blender's own Mesh Cache playback, with the drape kept underneath."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import uuid

import bpy
import numpy as np
from bpy.app.handlers import persistent

from ..export import point_cache
from . import shape_object, store

PROPERTY = 'designblender_animation'
MODIFIER = 'Garment Animation'
_saving = False


def record(obj):
    return json.loads(obj[PROPERTY]) if obj is not None and PROPERTY in obj else None


def enabled(obj):
    saved = record(obj)
    modifier = obj.modifiers.get(MODIFIER) if obj is not None else None
    return saved is not None and not saved['stale'] and modifier is not None


def stamp(obj):
    coordinates = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get('co', coordinates)
    digest = hashlib.sha256(coordinates.tobytes())
    for collection, attribute in ((obj.data.loops, 'vertex_index'), (obj.data.polygons, 'loop_total')):
        values = np.empty(len(collection), np.int32)
        collection.foreach_get(attribute, values)
        digest.update(values.tobytes())
    digest.update(str(obj.data.get(shape_object._TOPOLOGY)).encode())
    return digest.hexdigest()


def folder():
    if bpy.data.filepath:
        blend = Path(bpy.data.filepath)
        return blend.parent / (blend.stem + '_cache')
    return Path(tempfile.gettempdir()) / 'designblender-animation'


def writer(points):
    directory = folder()
    directory.mkdir(parents=True, exist_ok=True)
    return point_cache.Writer(directory / (uuid.uuid4().hex + '.pc2'), points)


def clear(obj):
    modifier = obj.modifiers.get(MODIFIER)
    if modifier is not None:
        obj.modifiers.remove(modifier)
    if PROPERTY in obj:
        del obj[PROPERTY]


def attach(root, obj, cache, start, diagnostics):
    clear(obj)
    modifier = obj.modifiers.new(MODIFIER, 'MESH_CACHE')
    modifier.cache_format = 'PC2'
    modifier.filepath = bpy.path.relpath(cache.path) if bpy.data.filepath else cache.path
    modifier.frame_start = start
    modifier.frame_scale = 1
    modifier.interpolation = 'LINEAR'
    obj.modifiers.move(len(obj.modifiers)-1, 0)  # it replaces every position, so others follow it
    obj[PROPERTY] = json.dumps(dict(start=start, end=start + cache.count-1,
                                   path=cache.path,
                                   document=root[store.PROPERTY], shape=stamp(obj), stale=False,
                                   diagnostics=diagnostics))


def require_range(root, start, end):
    obj = shape_object.find(root)
    saved = record(obj)
    if (not enabled(obj) or not store.same_cloth(saved['document'], root[store.PROPERTY])
            or stamp(obj) != saved['shape'] or saved['start'] > start or saved['end'] < end):
        raise ValueError(f'{root.name}: Choose Simulate Too or animate it first for frames {start}–{end}.')
    try:
        for frame in (start, end):
            points = positions(obj, frame)
            if points.shape != (len(obj.data.vertices), 3) or not np.isfinite(points).all():
                raise ValueError('Invalid cached cloth')
    except (OSError, ValueError) as error:
        raise ValueError(f'{root.name}: Choose Simulate Too or animate it first for frames {start}–{end}.') from error


def publish(members, start):
    """Publish the whole range together; an error restores every old playback."""
    previous = []
    for member in members:
        obj = member.obj
        modifier = obj.modifiers.get(MODIFIER)
        playback = None if modifier is None else {key: getattr(modifier, key) for key in (
            'cache_format', 'filepath', 'frame_start', 'frame_scale', 'interpolation', 'show_viewport', 'show_render')}
        previous.append((obj, obj.data.copy(), obj.get(PROPERTY), playback, obj.modifiers.find(MODIFIER)))
    try:
        for member in members:
            matrix = np.asarray(shape_object.world_matrix(member.obj))
            positions = member.local_positions @ matrix[:3, :3].T + matrix[:3, 3]
            shape_object.show(member.root, member.mesh_data, positions)
            attach(member.root, member.obj, member.cache, start, member.reports)
    except Exception:
        for obj, mesh, saved, playback, index in previous:
            replaced = obj.data
            obj.data = mesh
            if replaced.users == 0:
                bpy.data.meshes.remove(replaced)
            clear(obj)
            if saved is not None:
                obj[PROPERTY] = saved
            if playback is not None:
                modifier = obj.modifiers.new(MODIFIER, 'MESH_CACHE')
                for key, value in playback.items():
                    setattr(modifier, key, value)
                obj.modifiers.move(len(obj.modifiers)-1, index)
        raise
    else:
        for _, mesh, _, _, _ in previous:
            bpy.data.meshes.remove(mesh)


def invalidate(root):
    if root is None:
        return
    obj = shape_object.find(root)
    saved = record(obj)
    if saved is None or saved['stale']:
        return
    saved['stale'] = True
    obj[PROPERTY] = json.dumps(saved)
    modifier = obj.modifiers.get(MODIFIER)
    if modifier is not None:
        modifier.show_viewport = modifier.show_render = False


def accept(root, before, after):
    """Keep a recording valid after a save that changed only colors."""
    obj = shape_object.find(root)
    saved = record(obj)
    if saved is not None and not saved['stale'] and saved['document'] == before:
        saved['document'] = after
        obj[PROPERTY] = json.dumps(saved)


def _cache_path(modifier):
    # Blender can leave ".." after a blend folder that no longer exists.
    return Path(bpy.path.abspath(modifier.filepath)).resolve()


def positions(obj, frame):
    saved = record(obj)
    modifier = obj.modifiers.get(MODIFIER)
    if saved is None or saved['stale'] or modifier is None:
        raise ValueError('Simulate the animation again before choosing a drape frame.')
    if not saved['start'] <= frame <= saved['end']:
        raise ValueError('Choose a completed frame of the garment animation.')
    local = point_cache.sample(_cache_path(modifier), frame - saved['start'])
    matrix = np.asarray(shape_object.world_matrix(obj))
    return local @ matrix[:3, :3].T + matrix[:3, 3]


@persistent
def changed(scene, depsgraph):
    for root in store.roots(scene):
        obj = shape_object.find(root)
        saved = record(obj)
        if saved is None or saved['stale']:
            continue
        if (not store.same_cloth(saved['document'], root[store.PROPERTY]) or obj.mode != 'OBJECT'
                or stamp(obj) != saved['shape']):
            invalidate(root)


@persistent
def saved(*_):
    if not bpy.data.filepath:
        return
    from . import animation
    for obj in bpy.data.objects:
        if PROPERTY not in obj:
            continue
        modifier = obj.modifiers.get(MODIFIER)
        if modifier is None:
            continue
        entry = record(obj)
        source = Path(entry['path'])
        if not source.exists():
            source = _cache_path(modifier)
        destination = folder() / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve() and source.exists():
            shutil.copyfile(source, destination)
        modifier.filepath = bpy.path.relpath(str(destination))
        entry['path'] = str(destination)
        before = obj[PROPERTY]
        obj[PROPERTY] = json.dumps(entry)
        animation.relocated(obj, before)


@persistent
def after_save(*_):
    global _saving
    if _saving or not bpy.data.filepath:
        return
    moved = any(PROPERTY in obj and obj.modifiers.get(MODIFIER) is not None
                and Path(record(obj)['path']).parent != folder()
                for obj in bpy.data.objects)
    if moved:
        # Blender assigns the destination filename after save_pre. Save once
        # more on first Save / Save As so native playback has the portable path.
        saved()
        _saving = True
        try:
            bpy.ops.wm.save_mainfile()
        finally:
            _saving = False


def register():
    bpy.app.handlers.depsgraph_update_post.append(changed)
    bpy.app.handlers.save_pre.append(saved)
    bpy.app.handlers.save_post.append(after_save)


def unregister():
    bpy.app.handlers.depsgraph_update_post.remove(changed)
    bpy.app.handlers.save_pre.remove(saved)
    bpy.app.handlers.save_post.remove(after_save)
