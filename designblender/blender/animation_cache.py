# SPDX-License-Identifier: Apache-2.0
"""Blender's own Mesh Cache playback, with the drape kept underneath."""

from contextlib import contextmanager
from dataclasses import dataclass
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
_SETTINGS = dict(cache_format='PC2', frame_scale=1, interpolation='LINEAR', time_mode='FRAME',
                 play_mode='SCENE', deform_mode='OVERWRITE', factor=1, vertex_group='',
                 forward_axis='POS_Y', up_axis='POS_Z')
_saving = False
_staging = set()  # temporary cloth changes that can still be rolled back
_verified = {}  # last successful check per file in this project


def record(obj):
    return json.loads(obj[PROPERTY]) if obj is not None and PROPERTY in obj else None


def modifier_for(obj, saved=None):
    """Only touch the modifier we made, even if the user renamed it."""
    if saved is None:
        saved = record(obj)
    if saved is None:
        return None
    uid = saved.get('modifier')
    if uid is None:  # older recordings
        modifier = obj.modifiers.get(MODIFIER)
        return modifier if modifier and modifier.type == 'MESH_CACHE' else None
    return next((m for m in obj.modifiers if m.type == 'MESH_CACHE' and m.persistent_uid == uid), None)


def enabled(obj):
    saved = record(obj)
    return bool(saved and not saved['stale'] and not saved.get('unavailable') and modifier_for(obj, saved))


def stamp(obj):
    digest = hashlib.sha256(shape_object.local_positions(obj).tobytes())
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
    modifier = modifier_for(obj)
    if modifier is not None:
        obj.modifiers.remove(modifier)
    if PROPERTY in obj:
        del obj[PROPERTY]


def attach(root, obj, cache, start, diagnostics, *, finish=False):
    modifier = modifier_for(obj) or obj.modifiers.new(MODIFIER, 'MESH_CACHE')
    modifier.show_viewport = modifier.show_render = True
    for key, value in _SETTINGS.items():
        setattr(modifier, key, value)
    modifier.flip_axis = (False, False, False)
    modifier.filepath = bpy.path.relpath(cache.path) if bpy.data.filepath else cache.path
    modifier.frame_start = start
    obj.modifiers.move(obj.modifiers.find(modifier.name), 0)  # it replaces every position, so others follow it
    obj[PROPERTY] = json.dumps(dict(start=start, end=start + cache.count-1,
                                   path=cache.path, digest=cache.digest.hexdigest(),
                                   modifier=modifier.persistent_uid, points=cache.points,
                                   document=None if finish else root[store.PROPERTY], shape=stamp(obj), stale=False,
                                   diagnostics=diagnostics))


def require_range(root, start, end):
    obj = shape_object.find(root)
    try:
        for frame in (start, end):
            positions(obj, frame)
    except (OSError, ValueError) as error:
        raise ValueError(f'{root.name}: Choose Simulate Too or animate it first for frames {start}–{end}.') from error


def publish(members, start):
    """Publish the whole range together; an error restores every old playback."""
    from . import finish_animation, finished_mesh
    showing = [m.root for m in members if finish_animation.showing(m.root)]
    _staging.update(m.root for m in members)
    try:
        _publish(members, start)
    except Exception:
        for root in showing:
            finished_mesh.show(root, True)
        raise
    finally:
        _staging.difference_update(m.root for m in members)
    for member in members:
        finish_animation.stop(member.root)


def _publish(members, start):
    previous = []
    for member in members:
        obj = member.obj
        modifier = modifier_for(obj)
        playback = None
        if modifier:
            fields = (*_SETTINGS, 'filepath', 'frame_start', 'show_viewport', 'show_render')
            playback = {key: getattr(modifier, key) for key in fields}
            playback['flip_axis'] = tuple(modifier.flip_axis)
        index = obj.modifiers.find(modifier.name) if modifier else None
        previous.append((obj, obj.data.copy(), obj.get(PROPERTY), playback, index))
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
            modifier = modifier_for(obj)
            if playback is None:
                clear(obj)
            else:
                for key, value in playback.items():
                    setattr(modifier, key, value)
                obj.modifiers.move(obj.modifiers.find(modifier.name), index)
            if saved is not None:
                obj[PROPERTY] = saved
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
    modifier = modifier_for(obj, saved)
    if modifier is not None:
        modifier.show_viewport = modifier.show_render = False
    if root in _staging:
        from . import finished_mesh
        finished_mesh.simulated(root)
    else:
        from . import finish_animation
        if finish_animation.active(root):
            finish_animation.stop(root, 'Animation is out of date. Simulate again.')


@dataclass
class _Playback:
    root: bpy.types.Object
    uid: int
    text: str
    viewport: bool
    render: bool
    showing: bool
    staged: bool = False


def playback(root):
    """Keep the playback settings that a temporary edit may disable."""
    from . import finish_animation
    obj = shape_object.find(root)
    if enabled(obj):
        modifier = modifier_for(obj)
        return _Playback(root, obj.session_uid, obj[PROPERTY], modifier.show_viewport, modifier.show_render,
                         finish_animation.showing(root))


@contextmanager
def preview(snapshot):
    """Keep the baked finish and its detail meshes until the edit is committed."""
    from . import finish_animation
    if not snapshot or snapshot.staged or not finish_animation.active(snapshot.root):
        yield
        return
    root = snapshot.root
    _staging.add(root)
    try:
        yield
        snapshot.staged = not enabled(shape_object.find(root))
    finally:
        if not snapshot.staged:  # Look-only changes leave the recording enabled.
            _staging.discard(root)


def commit_playback(snapshot):
    if snapshot and snapshot.staged:
        from . import finish_animation
        snapshot.staged = False
        root = snapshot.root
        if root in _staging:
            _staging.remove(root)
            if not enabled(shape_object.find(root)):
                finish_animation.stop(root, 'Animation is out of date. Simulate again.')


def restore_playback(root, snapshot):
    if snapshot is None:
        return
    obj = shape_object.find(root)
    saved = json.loads(snapshot.text)
    modifier = modifier_for(obj)
    if (modifier and obj.session_uid == snapshot.uid and record(obj) == dict(saved, stale=True)
            and stamp(obj) == saved['shape'] and store.same_cloth(root[store.PROPERTY], saved['document'])):
        obj[PROPERTY] = snapshot.text
        modifier.show_viewport, modifier.show_render = snapshot.viewport, snapshot.render
        if snapshot.showing:
            from . import finished_mesh
            finished_mesh.show(root, True)
    commit_playback(snapshot)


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


@persistent
def _forget(*_):
    _verified.clear()
    _staging.clear()


def _verify_file(path, saved, points):
    info = path.stat()
    frames = saved['end'] - saved['start'] + 1
    digest = saved.get('digest')
    signature = (points, frames, digest, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    if _verified.get(path) != signature:
        point_cache.verify(path, points, frames, digest)
        _verified[path] = signature
    if path.name != Path(saved['path']).name:
        raise ValueError('The animation cache belongs to another recording.')


def verify(obj, saved, points, *, playing=True):
    """Hash only new or changed files. Paths in moved projects come from Blender."""
    modifier = modifier_for(obj, saved)
    if not modifier:
        raise ValueError('The Mesh Cache modifier is missing.')
    if playing and not saved.get('unavailable') and not (modifier.show_viewport and modifier.show_render):
        raise ValueError('The Mesh Cache modifier is disabled.')
    if (modifier.frame_start != saved['start'] or any(modifier.flip_axis)
            or any(getattr(modifier, key) != value for key, value in _SETTINGS.items())):
        raise ValueError('The Mesh Cache settings changed.')
    path = _cache_path(modifier)
    try:
        _verify_file(path, saved, points)
    except OSError as error:
        raise ValueError(f'Animation cache missing or unreadable: {path.name}') from error
    return path


def recording(obj, *, follow=False):
    """Check the editable cloth and its file before reading any recorded pose."""
    saved = record(obj)
    if not saved:
        raise ValueError('No cloth recording. Use Simulate Animation first.')
    if saved['stale'] or not store.same_cloth(saved['document'], obj.parent[store.PROPERTY]):
        raise ValueError('Animation is out of date. Simulate again.')
    if obj.mode != 'OBJECT' or stamp(obj) != saved['shape']:
        raise ValueError('The recording was made from another mesh. Simulate again.')
    try:
        path = verify(obj, saved, len(obj.data.vertices))
    except ValueError:
        modifier = modifier_for(obj, saved)
        if follow and modifier and modifier.show_viewport and modifier.show_render:
            # Stop Blender reading bad bytes. A restored file can be tried again.
            saved['unavailable'] = True
            obj[PROPERTY] = json.dumps(saved)
            modifier.show_viewport = modifier.show_render = False
        raise
    if saved.pop('unavailable', False):
        modifier = modifier_for(obj, saved)
        obj[PROPERTY] = json.dumps(saved)
        modifier.show_viewport = modifier.show_render = True
    return saved, path


def positions(obj, frame, *, clamp=False):
    saved, path = recording(obj)
    if clamp:
        frame = np.clip(frame, saved['start'], saved['end'])
    if not saved['start'] <= frame <= saved['end']:
        raise ValueError('Choose a completed frame of the garment animation.')
    return sample(obj, path, saved['start'], frame)


def sample(obj, path, start, frame):
    local = point_cache.sample(path, frame - start)
    if not np.isfinite(local).all():
        raise ValueError(f'Invalid cloth points at frame {frame}. Simulate again.')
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
    moved = False
    for obj in bpy.data.objects:
        if PROPERTY not in obj:
            continue
        entry = record(obj)
        modifier = modifier_for(obj, entry)
        if modifier is None:
            continue
        original = Path(entry['path'])
        destination = folder() / original.name
        points = entry.get('points', len(obj.data.vertices))
        # A backup blend may still point here. Never replace an existing PC2.
        if destination.exists():
            try:
                _verify_file(destination, entry, points)
            except (OSError, ValueError):
                continue
        else:
            for source in (_cache_path(modifier), original):
                try:
                    _verify_file(source, entry, points)
                except (OSError, ValueError):
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source.open('rb') as src, destination.open('xb') as dst:
                    try:
                        shutil.copyfileobj(src, dst)
                        dst.flush()
                    except OSError:
                        destination.unlink(missing_ok=True)
                        raise
                break
            else:
                continue
        relative = bpy.path.relpath(str(destination))
        if original == destination and modifier.filepath == relative:
            continue
        modifier.filepath = relative
        entry['path'] = str(destination)
        before = obj[PROPERTY]
        obj[PROPERTY] = json.dumps(entry)
        animation.relocated(obj, before)
        moved = True
    return moved


@persistent
def after_save(*_):
    global _saving
    if _saving or not bpy.data.filepath:
        return
    moved = any(PROPERTY in obj and modifier_for(obj) is not None
                and Path(record(obj)['path']).parent != folder()
                for obj in bpy.data.objects)
    if moved and saved():
        # Blender assigns the destination filename after save_pre. Save once
        # more on first Save / Save As so native playback has the portable path.
        _saving = True
        try:
            bpy.ops.wm.save_mainfile()
        finally:
            _saving = False


def register():
    bpy.app.handlers.load_pre.append(_forget)
    bpy.app.handlers.depsgraph_update_post.append(changed)
    bpy.app.handlers.save_pre.append(saved)
    bpy.app.handlers.save_post.append(after_save)


def unregister():
    _forget()
    bpy.app.handlers.load_pre.remove(_forget)
    bpy.app.handlers.depsgraph_update_post.remove(changed)
    bpy.app.handlers.save_pre.remove(saved)
    bpy.app.handlers.save_post.remove(after_save)
