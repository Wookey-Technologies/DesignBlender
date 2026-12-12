# SPDX-License-Identifier: Apache-2.0
"""Bake a fixed finished layout and its details into native Mesh Cache modifiers."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix

from ..core import finish, hand_edits, hardware, quads
from . import (animation, animation_cache, body, finish_armature, finish_clearance, finish_edits, finish_layers,
               finished_mesh, game_asset, hardware_mesh, seam_view, shape_object, simulate, state,
               store, surface_parts)

_FOLLOW = 'designblender_follow_animation'
_PART = 'designblender_animated_detail'
_MESH = 'designblender_animated_mesh'
_BASIS = 'designblender_hardware_basis'
_WARNING = 'designblender_follow_warning'
_baking = None


def baking(root):
    return _baking == root


def active(root):
    return _FOLLOW in root and not baking(root)


def showing(root):
    return active(root) and root.get(finished_mesh._SHOW)


def _parts(root):
    return [obj for obj in root.children if obj.get(_PART)]


def visibility(root):
    source = finished_mesh.find(root)
    for obj in _parts(root):
        surface_parts._visibility(obj, source)


def switch(root, finished):
    """Simulation has its own live detail geometry. Keep the baked layout for the return trip."""
    if not active(root):
        return
    for part in _parts(root):
        modifier = animation_cache.modifier_for(part)
        if modifier:
            modifier.show_viewport = modifier.show_render = finished
        if finished and _MESH in part:
            live = part.data
            part.data = part[_MESH]
            del part[_MESH]
            if live.users == 0:
                bpy.data.meshes.remove(live)
        elif not finished and _MESH not in part and _BASIS not in part:
            part[_MESH] = part.data
            part.data = part.data.copy()
        if finished and _BASIS in part:
            part.matrix_basis = Matrix(np.array(part[_BASIS]).reshape(4, 4))
        surface_parts._visibility(part, finished_mesh.find(root) if finished else shape_object.find(root))


def stop(root, reason=''):
    """Detach as a unit. Cache files stay on disk for Undo."""
    if _WARNING in root:
        del root[_WARNING]
    if not active(root):
        return
    del root[_FOLLOW]
    obj = finished_mesh.find(root)
    if obj:
        animation_cache.clear(obj)
    for part in _parts(root):
        animation_cache.clear(part)
        baked = part.get(_MESH)
        for key in (_PART, _MESH, _BASIS, surface_parts._PIECE):
            if key in part:
                del part[key]
        if baked and baked.users == 0:
            bpy.data.meshes.remove(baked)
    if reason:
        root[_WARNING] = reason
    if root.get(finished_mesh._SHOW) and (not obj or obj.mode == 'OBJECT'):
        finished_mesh.simulated(root)
    surface_parts.moved(root)


def _settings(obj):
    solid = finished_mesh._modifier(obj, 'SOLIDIFY')
    density = finished_mesh._modifier(obj, 'SUBSURF')
    keys = obj.data.shape_keys
    # A static slider change needs a new bake. Animated sliders change on every frame.
    mix = keys and [(k.mute, k.value if not keys.animation_data else None) for k in keys.key_blocks]
    return repr(([m.type for m in obj.modifiers], mix,
                 solid and (solid.show_viewport, solid.show_render, solid.thickness, solid.offset, solid.use_even_offset),
                 density and (density.show_viewport, density.show_render, density.levels, density.render_levels)))


@persistent
def _check(scene, *_):
    for root in store.roots(scene):
        if not active(root) or root in animation_cache._staging:
            continue
        try:
            saved, path = animation_cache.recording(shape_object.find(root), follow=True)
            info = root[_FOLLOW]
            if info['source'] != path.name or info['start'] != saved['start'] or info['end'] != saved['end']:
                raise ValueError('Cloth recording changed. Use Follow Animation again.')
            obj, parts = finished_mesh.find(root), _parts(root)
            if not obj or len(parts) != info['parts'] or _settings(obj) != info['settings']:
                raise ValueError('Finish changed. Use Follow Animation again.')
            for item in [obj, *parts]:
                entry = animation_cache.record(item)
                mesh = item.get(_MESH, item.data)
                if not entry or item.mode != 'OBJECT' or (mesh == item.data and animation_cache.stamp(item) != entry['shape']):
                    raise ValueError('Finished mesh changed. Use Follow Animation again.')
                animation_cache.verify(item, entry, len(mesh.vertices), playing=item == obj or showing(root))
        except ValueError as error:
            stop(root, str(error))


@persistent
def _restore(*_):
    _check(bpy.context.scene)


def _transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


@contextmanager
def _probe(obj):
    """Measure a private modifier stack. The real mesh supplies the animated shape key mix."""
    probe = obj.copy()
    probe.data = obj.data.copy()
    del probe[finished_mesh.MARK]
    if probe.data.shape_keys:
        probe.shape_key_clear()
    cache = animation_cache.modifier_for(probe)
    for modifier in list(probe.modifiers):
        if modifier.type == 'ARMATURE' or modifier == cache:
            probe.modifiers.remove(modifier)
    bpy.context.scene.collection.objects.link(probe)
    active = [m for m in obj.modifiers if m.show_viewport] if obj.data.shape_keys else []
    try:
        for modifier in active:
            modifier.show_viewport = False
        yield probe
    finally:
        for modifier in active:
            modifier.show_viewport = True
        mesh = probe.data
        bpy.data.objects.remove(probe, do_unlink=True)
        bpy.data.meshes.remove(mesh)


class _Pose:
    """Only the contact distances cross frame boundaries. Never smooth the drape itself."""

    def __init__(self, probe, world, points, triangles, edits, collision, eligible, layout):
        self.world, self.collision = world, collision
        self.points, self.edits = points, edits
        self.amount = 0.
        self.layout, self.triangles = layout, triangles
        self.tree = None
        size = np.linalg.norm(world[:3, :3], axis=0).max()
        self.thickness = probe[finished_mesh._THICKNESS] * size
        if collision is None:
            return
        inverse = np.linalg.inv(world)

        def evaluate(values):
            finish_clearance.move(probe.data, _transform(values, inverse))
            return finish_clearance.evaluated(probe, world)

        solid = finished_mesh._modifier(probe, 'SOLIDIFY')
        prepared = finish_clearance.prepare_surface(collision.positions, collision.triangles)
        self.tree = prepared[0]
        shell = abs(solid.thickness) * size * (1 + abs(solid.offset)) if solid and solid.show_viewport else 0.
        finish_clearance.clear_frame(_transform(points, world), triangles,
                                     collision.positions, collision.triangles, evaluate,
                                     self.thickness, shell, eligible, prepared=prepared, layout=layout,
                                     unit=probe.data[finished_mesh._UNIT], contact=self._contact)

    def _contact(self, normal, limits, amount):
        self.normal, self.limits, self.amount = normal, limits, amount

    def local(self, probe, before, after):
        result = self.points.copy()
        if self.collision is not None:
            # Ease a contact in and out without reducing clearance or crossing another fold.
            travel = np.maximum(self.amount, .25 * (before + 2 * self.amount + after))
            move = self.normal * np.minimum(travel, self.limits)[:, None]
            result += move @ np.linalg.inv(self.world[:3, :3]).T
        if self.layout:
            inverse = np.linalg.inv(self.world)

            def evaluate(values):
                finish_clearance.move(probe.data, _transform(values, inverse))
                return finish_clearance.evaluated(probe, self.world, layers=True)

            position = finish_layers.clear(_transform(result, self.world), self.triangles, evaluate,
                                           self.thickness, self.layout, self.tree)
            result = _transform(position, inverse)
        return result + self.edits


class Recording:
    def __init__(self, root):
        self.root = root
        self.cloth = shape_object.find(root)
        saved, self.path = animation_cache.recording(self.cloth, follow=True)
        self.start, self.end = saved['start'], saved['end']
        self.writers = {}
        self.surface = {}
        self.quads = {}
        self.caches = {}
        self.parts = []

    def positions(self, frame):
        return animation_cache.sample(self.cloth, self.path, self.start, frame)

    def prepare(self, obj):
        marks = [kind.MARK for kind in surface_parts.kinds()]
        for item in self.root.children:
            if item != obj and not any(item.get(mark) for mark in marks):
                continue
            previous = animation_cache.modifier_for(item)
            named = item.modifiers.get(animation_cache.MODIFIER)
            if named and named != previous:
                raise ValueError(f'Rename the "{named.name}" modifier on {item.name} before following.')
            if previous:
                previous.show_viewport = previous.show_render = False
            for key in (_MESH, _PART, _BASIS):
                if key in item:
                    del item[key]

    def bind(self, obj, original, chains, target, mapping, triangles):
        """Keep one weld map, one quad layout and one safe shell for the whole range."""
        self.original, self.chains, self.target = original, chains, target
        self.mapping = mapping
        self.used = np.flatnonzero(mapping >= 0)
        self.indices = mapping[self.used]
        self.counts = np.bincount(self.indices)[:, None]
        solid = finished_mesh._modifier(obj, 'SOLIDIFY')
        if solid and solid.use_even_offset and obj.get(finished_mesh._EVEN_OFFSET):
            for frame in range(self.start + 1, self.end + 1):
                if not finish.even_offset_safe(self._weld(frame)[2], triangles):
                    solid.use_even_offset = obj[finished_mesh._EVEN_OFFSET] = False
                    break

    def _weld(self, frame):
        source = replace(self.original, positions=self.positions(frame))
        shape = quads.carry(source, self.target, self.chains, cache=self.quads) if self.target else source
        points = np.zeros((len(self.counts), 3))
        np.add.at(points, self.indices, shape.positions[self.used])
        return source, shape, points / self.counts

    def _poses(self, obj, probe):
        base = finish_edits.base(obj.data)
        auto = base + finish_edits._offsets(obj.data)
        edges = finish_edits._edges(obj.data)
        triangles = finish_clearance._triangles(obj.data)
        layout = finish_layers.sheets(obj, triangles)
        context = bpy.context
        for frame in range(self.start, self.end + 1):
            context.window_manager.progress_update(frame - self.start)
            context.scene.frame_set(frame)
            source, shape, welded = self._weld(frame)
            world = np.array(shape_object.world_matrix(obj))
            points = _transform(welded, np.linalg.inv(world))
            mesh = obj.evaluated_get(context.evaluated_depsgraph_get()).data if obj.data.shape_keys else obj.data
            moved = finish_edits._sculpt(finish_clearance._positions(mesh), auto)
            if moved.any():
                turn = hand_edits.turns(edges, triangles, base, points)
                moved = np.einsum('nij,nj->ni', turn, moved)
            collision = self.reader.read(context, self.body) if self.reader else None
            eligible = finish_clearance.eligible(collision, shape, self.mapping, len(base),
                                                 source if self.target else None) if collision else None
            yield _Pose(probe, world, points, triangles, moved, collision, eligible, layout)

    def _write(self, obj, probe, garment, pose, before, after):
        # Contact easing looks one frame ahead. Evaluate keyed modifiers at this pose.
        frame = self.start + self.writers[obj].count
        if (self.parts or pose.layout) and bpy.context.scene.frame_current != frame:
            bpy.context.scene.frame_set(frame)
        local = pose.local(probe, before, after)
        self.writers[obj].append(local)
        if not self.parts:
            return
        finish_clearance.move(probe.data, local)
        graph = bpy.context.evaluated_depsgraph_get()
        surface = surface_parts._surface(probe, graph, both=True, cache=self.surface, world=pose.world)
        local_from_world = np.linalg.inv(pose.world)
        for kind, parts in self.parts:
            cache = self.caches.setdefault(kind, {'fastened': {}})
            if kind == hardware_mesh:
                entries, frames, found, _ = hardware.frames(garment, surface, cache)
                by_id = {item.id: (item, axes) for (_, item), axes, hit in zip(entries, frames, found) if hit >= 0}
                for part, inverse in parts:
                    item, axes = by_id[part[kind.MARK]]
                    points = finish_clearance._positions(part.data) * item.scale @ axes[1:] + axes[0]
                    self.writers[part].append(_transform(points, inverse @ local_from_world))
            else:
                points, faces, _ = kind.geometry(garment, surface, cache)
                if hasattr(kind, 'clearance') and pose.collision is not None:
                    points = kind.clearance(self.root, probe, points, cache, collision=pose.collision)
                (part, inverse), = parts
                if len(faces) != len(part.data.polygons):
                    raise ValueError(f'{kind.NAME} changed shape during the recording.')
                self.writers[part].append(_transform(points, inverse @ local_from_world))

    def bake(self, obj, garment):
        world = np.array(shape_object.world_matrix(obj))
        self.writers[obj] = animation_cache.writer(len(obj.data.vertices))
        for kind in surface_parts.kinds():
            items = kind.instances(self.root) if kind == hardware_mesh else [kind.find(self.root)]
            parts = []
            for part in items:
                if part and len(part.data.vertices):
                    self.writers[part] = animation_cache.writer(len(part.data.vertices))
                    parts.append((part, np.linalg.inv(np.array(shape_object.world_matrix(part))) @ world))
            if parts:
                self.parts.append((kind, parts))
        with _probe(obj) as probe:
            before, previous = 0., None
            for pose in self._poses(obj, probe):
                if previous:
                    self._write(obj, probe, garment, previous, before, pose.amount)
                    before = previous.amount
                previous = pose
            self._write(obj, probe, garment, previous, before, 0.)

    def publish(self, obj, saved):
        for item, writer in self.writers.items():
            writer.close()
            animation_cache.attach(self.root, item, writer, self.start, [], finish=True)
            if item != obj:
                item[_PART] = True
                if item.get(hardware_mesh.MARK):
                    item[_BASIS] = np.array(item.matrix_basis).ravel().tolist()
            # Replace the armature pose too, before subdivision and thickness.
            if item.get(finish_armature._RIG):
                rig = next(m for m in item.modifiers if m.type == 'ARMATURE')
                item.modifiers.move(0, item.modifiers.find(rig.name))
        if saved and animation_cache.PROPERTY in saved:
            animation_cache.clear(saved)
        self.root[_FOLLOW] = dict(source=self.path.name, start=self.start, end=self.end,
                                  parts=len(self.writers) - 1, settings=_settings(obj))
        if _WARNING in self.root:
            del self.root[_WARNING]


def follow(root):
    global _baking
    context = bpy.context
    scene = context.scene
    recording = Recording(root)
    frame, subframe = scene.frame_current, scene.frame_subframe
    _baking = root
    context.window_manager.progress_begin(0, recording.end - recording.start + 1)
    try:
        scene.frame_set(recording.start)
        recording.body = scene.designblender.body
        recording.reader = body.AnimationBody(context, recording.body) if recording.body else None
        recording.initial = recording.reader.initial if recording.reader else None
        return finished_mesh.create(root, store.load(root), recording=recording)
    except Exception:
        for writer in recording.writers.values():
            writer.close()
            Path(writer.path).unlink(missing_ok=True)
        raise
    finally:
        context.window_manager.progress_end()
        _baking = None
        scene.frame_set(frame, subframe=subframe)


class DESIGNBLENDER_OT_follow_animation(bpy.types.Operator):
    """Finish every recorded cloth frame and keep the drape for editing"""

    bl_idname = 'designblender.follow_animation'
    bl_label = 'Follow Animation'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return (state.root(context) is not None and context.mode == 'OBJECT' and not animation.running()
                and not simulate.running() and not game_asset.running())

    def execute(self, context):
        root = state.root(context)
        try:
            obj, opened = follow(root)
        except (ValueError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        info = root[_FOLLOW]
        self.report({'INFO'}, f"Finished animation for frames {info['start']}–{info['end']}")
        if opened:
            self.report({'WARNING'}, f'{opened} open seam{"s" if opened != 1 else ""} left unwelded')
        if obj.get(finish_edits.NOTES):
            self.report({'WARNING'}, 'Some hand edits stay in the Before Update copy. See Finished Mesh.')
        state.redraw(context)
        return {'FINISHED'}


def panel(layout, context, root):
    cloth = shape_object.find(root)
    if cloth and animation_cache.PROPERTY in cloth:
        layout.operator(DESIGNBLENDER_OT_follow_animation.bl_idname, icon='RENDER_ANIMATION')
    if active(root):
        info = root[_FOLLOW]
        layout.label(text=f"Finished motion: frames {info['start']}–{info['end']}")
    elif root.get(_WARNING):
        seam_view.labels(layout, context, root[_WARNING])


_RESTORE = (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)


def register():
    bpy.utils.register_class(DESIGNBLENDER_OT_follow_animation)
    bpy.app.handlers.frame_change_pre.append(_check)
    bpy.app.handlers.depsgraph_update_post.append(_check)
    for handlers in _RESTORE:
        handlers.append(_restore)


def unregister():
    for handlers in _RESTORE:
        handlers.remove(_restore)
    bpy.app.handlers.depsgraph_update_post.remove(_check)
    bpy.app.handlers.frame_change_pre.remove(_check)
    bpy.utils.unregister_class(DESIGNBLENDER_OT_follow_animation)
