# SPDX-License-Identifier: Apache-2.0
"""Simulate evaluated poses without blocking Blender's event loop."""

from types import SimpleNamespace

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import IntProperty
from bpy.types import Operator

from .. import solver
from ..core.meshing import MeshError
from ..core.placement import PlacementError
from ..solver.runner import Runner
from ..solver import outfit as cloth_scene
from . import animation_cache, body, drape_record, drape_run, finished_mesh, outfit, outfit_contact, seam_view, shape_object, start_clearance, state, store, tack_body, wind

_job = None
_message = ''


def running():
    return _job is not None


def stop():
    if _job is not None:
        _job.runner.stop(wait=False)


def accept(root, before, after):
    """Let a running job carry on after a look change."""
    if _job is not None:
        for member in _job.participants:
            if member.root == root and store.same_cloth(member.document, before):
                member.document = after
                if member.still:
                    member.saved_cache = member.obj[animation_cache.PROPERTY]
                return member
    return None


def relocated(obj, before):
    """Keep a running outfit current when Save As moves its recording."""
    if _job is not None:
        for member in _job.participants:
            if member.still and member.obj == obj and member.saved_cache == before:
                member.saved_cache = obj[animation_cache.PROPERTY]


def frame_range(scene):
    """Older files can have just one end saved, with the other at its default."""
    settings = scene.designblender_simulation
    if settings.is_property_set('start_frame') or settings.is_property_set('end_frame'):
        return settings.start_frame, settings.end_frame
    return scene.frame_start, scene.frame_end


def _range_field(name, index):
    def set_frame(scene, value):
        from . import fabric_panels
        from .field_edit import FieldEdit
        # The first edit keeps the other end as shown, without editing the timeline.
        frames = list(frame_range(scene))
        if frames[index] == value:
            return
        settings = scene.designblender_simulation
        key = (scene.session_uid, 'animation_range', index, scene.frame_start, scene.frame_end)
        edit = fabric_panels._field_edit
        if edit:
            edit = edit.continuing(key, tuple(frames))
        unset = [field for field in ('start_frame', 'end_frame') if not settings.is_property_set(field)]
        field_edit = edit or FieldEdit(key, frames[index], unset, None)
        frames[index] = value
        settings.start_frame, settings.end_frame = frames
        if value == field_edit.original:
            # Esc sends the old value. Restore scene following and legacy defaults too.
            for field in field_edit.snapshot:
                settings.property_unset(field)
            fabric_panels._forget_field_edit()
        else:
            fabric_panels._field_edit = field_edit.advanced(tuple(frames))
            if not edit and bpy.context.region and bpy.context.region.type == 'UI':
                bpy.ops.designblender._watch_fabric_field('INVOKE_DEFAULT')

    return IntProperty(name=name, get=lambda scene: frame_range(scene)[index], set=set_frame)


class Job:
    def __init__(self, context):
        self.timer = None
        backend = solver.backend()
        scene = context.scene
        settings = scene.designblender_simulation
        self.start, self.end = frame_range(scene)
        if self.end < self.start:
            raise solver.SolverError('End Frame must be at or after Start Frame.')
        if abs(scene.unit_settings.scale_length - 1) > 1e-6:
            raise solver.SolverError('Set Scene Properties > Units > Unit Scale to 1.0')
        self.seconds = scene.render.fps_base / scene.render.fps
        if not np.isfinite(self.seconds) or self.seconds <= 0:
            raise solver.SolverError('Choose a positive scene frame rate.')
        self.root = state.root(context)
        self.scene = scene
        self.target = scene.designblender.body
        self.scene_name = scene.name
        choices = outfit.choices(scene, self.root)
        rows = [(root, mode) for root, mode in choices if mode != 'IGNORE']
        for root, mode in rows:
            if mode == 'STILL':
                animation_cache.require_range(root, self.start, self.end)
        scene.frame_set(self.start)
        self.reader = body.AnimationBody(context, self.target) if self.target else None
        bodies = [self.reader.initial] if self.reader else []
        self.members, self.participants, entries, self.warnings = [], [], [], []
        self.failed = False
        for root, mode in rows:
            member = self if root == self.root else SimpleNamespace(root=root)
            member.still = mode == 'STILL'
            self.participants.append(member)
            if member.still:
                obstacle = drape_run.obstacle(root)
                member.obj = shape_object.find(root)
                member.saved_cache = member.obj[animation_cache.PROPERTY]
                obstacle.data.positions = animation_cache.positions(member.obj, self.start)
                member.data = obstacle.data
                entries.append((root.name, member.data, True))
                continue
            warnings, lost = drape_run.inputs(member, root, context)
            if member.left_out:
                raise solver.SolverError(f'{root.name}: Place every active piece before simulating an animation.')
            self.warnings.extend(lost)
            self.warnings.extend(w for w in warnings if w.startswith('Hardware '))
            warnings = [w for w in warnings if not w.startswith('Hardware ')]
            if warnings:
                raise solver.SolverError(f'{root.name}: ' + ' '.join(warnings))
            if not bodies and settings.gravity and not settings.floor and not member.data.pins:
                raise solver.SolverError('Choose a body, turn on the floor, or turn off gravity')
            self.members.append(member)
            entries.append((root.name, member.data, False))
        data, ranges = cloth_scene.combine(entries)
        outfit_contact.resume(entries, data, {m.root.name: m for m in self.members})
        start_clearance.prepare(entries, bodies, data)
        for member in self.members:
            drape_run.apply_inputs(member, member.root)
        outfit.remember(self.root, choices)
        for index, (member, region) in enumerate(zip(self.participants, ranges)):
            member.index, member.region = index, region
            if not member.still:
                member.obj = shape_object.find(member.root)
                if member.obj is None:
                    member.obj = shape_object.show(member.root, member.mesh_data, member.positions)
            member.document = member.root[store.PROPERTY]
            member.shape = animation_cache.stamp(member.obj)
            member.mesh = member.obj.data.session_uid
            member.matrix = np.asarray(shape_object.world_matrix(member.root))
            member.inverse = np.linalg.inv(member.matrix)
            member.pending_inverse = np.linalg.inv(np.asarray(shape_object.world_matrix(member.obj)))
            member.reports = []
        for member in self.members:
            inverse = member.pending_inverse
            member.local_positions = member.positions @ inverse[:3, :3].T + inverse[:3, 3]
            member.cache = animation_cache.writer(len(member.positions))
        self.combined = data
        data.cached_regions = [m.region for m in self.participants if m.still]
        if data.cached_regions:
            data.cached_before = data.cached_after = data.positions.copy()
        if len(self.participants) > 1:
            data.frame_groups = ranges
            data.frame_fraction = 0.
            data.frame_before = data.frame_after = np.array([np.eye(4) for _ in ranges])
            backend = cloth_scene.Backend(backend, [root.name for root, _ in rows])
        self.reports = []
        self.completed = self.start - 1
        self.pending = self.start
        seam_view.clear()
        self.runner = Runner(backend, data, bodies,
                             -9.81 if settings.gravity else 0, 0 if settings.floor else None,
                             animation=True, winds=wind.read(context))
        try:
            self.runner.submit_frame(self.start, bodies, np.eye(4), 0,
                                     None if len(self.participants) == 1 else data.frame_after,
                                     data.cached_after if data.cached_regions else None, winds=wind.read(context))
        except solver.SolverError:
            # The worker can refuse the start before the first pose is queued.
            # Let tick report its reason and close the recording as usual.
            if self.runner.state != 'failed':
                self.close('Stopped')
                raise

    def changed(self, context):
        try:
            return self._changed(context)
        except ReferenceError:
            return True

    def _changed(self, context):
        return (context.scene != self.scene or state.root(context) != self.root
                or self.scene.designblender.body != self.target
                or (self.target is not None and self.target.name not in self.scene.objects)
                or any(member.root.name not in self.scene.objects
                    or not store.same_cloth(member.document, member.root[store.PROPERTY])
                    or shape_object.find(member.root) != member.obj
                    or member.obj.data.session_uid != member.mesh or member.obj.mode != 'OBJECT'
                    or animation_cache.stamp(member.obj) != member.shape
                    or (member.still and member.obj.get(animation_cache.PROPERTY) != member.saved_cache)
                    for member in self.participants))

    def keep(self):
        result = self.runner.take_frame()
        if result is None:
            return
        frame, positions, report = result
        # Use the submitted pose even if the designer scrubbed while waiting.
        for member in self.participants:
            own_report = {key: value for key, value in report.items() if key != 'garment_inside'}
            if 'garment_inside' in report:
                own_report['inside'] = report['garment_inside'][member.index]
            member.reports.append(dict(frame=frame, **own_report))
            if not member.still:
                inverse = member.pending_inverse
                own = positions[member.region]
                member.cache.append(own @ inverse[:3, :3].T + inverse[:3, 3])
        self.completed = frame

    def tick(self, context):
        try:
            return self._tick(context)
        except (solver.SolverError, body.BodyError, OSError, ValueError):
            self.failed = True
            raise

    def _tick(self, context):
        if self.changed(context):
            self.failed = True
            return 'Stopped because the garment or body changed'
        self.keep()
        if self.runner.state == 'failed':
            names = ' and '.join(m.root.name for m in self.participants)
            error = self.runner.error
            return 'Stopped: ' + (error if error.startswith(names+':') else f'{names}: {error}')
        if self.runner.state == 'stopped':
            return 'Stopped'
        if self.runner._stopping.is_set():
            return None
        if self.completed == self.end:
            return 'Animation complete'
        if self.completed == self.pending:
            self.pending += 1
            try:
                self._submit_pose(context)
            finally:
                # The new cache isn't attached until close. Keep the visible
                # body with the starting drape while the worker runs.
                self.scene.frame_set(self.start)
        return None

    def _submit_pose(self, context):
        # Resume from the preceding physics state after displaying the start
        # pose. Jumping straight to the next frame can freeze an unbaked body.
        if self.scene.frame_current_final != self.completed:
            self.scene.frame_set(self.completed)
        self.scene.frame_set(self.pending)
        bodies = [self.reader.read(context, self.target)] if self.reader else []
        matrices = []
        cached = self.combined.positions.copy() if self.combined.cached_regions else None
        for member in self.participants:
            if member.still:
                cached[member.region] = animation_cache.positions(member.obj, self.pending)
            matrices.append(np.asarray(shape_object.world_matrix(member.root)) @ member.inverse)
            member.pending_inverse = np.linalg.inv(np.asarray(shape_object.world_matrix(member.obj)))
        matrix = np.asarray(shape_object.world_matrix(self.root)) @ self.inverse
        self.runner.submit_frame(self.pending, bodies, matrix, self.seconds,
                                 matrices if len(self.participants) > 1 else None, cached, winds=wind.read(context))

    def close(self, message, keep=True):
        if self.timer is not None:
            self.manager.event_timer_remove(self.timer)
            self.timer = None
        self.runner.stop()
        keep = keep and not self.failed and self.runner.state != 'failed'
        try:
            if keep:
                self.keep()
        finally:
            for member in self.members:
                member.cache.close()
        if keep and self.completed >= self.start:
            animation_cache.publish(self.members, self.start)
            for member in self.members:
                finished_mesh.simulated(member.root)
        scene = bpy.data.scenes.get(self.scene_name)
        if keep and self.completed >= self.start and scene is not None:
            scene.frame_set(self.completed)
            for member in self.members:
                places, moved, _ = tack_body.resolve(bpy.context, member.root, store.load(member.root), self.target)
                tack_body.keep(member.root, places, moved)
                if moved:
                    member.document = member.root[store.PROPERTY]
                    animation_cache.attach(member.root, member.obj, member.cache, self.start, member.reports)
                member.mesh = member.obj.data.session_uid
                member.shape = animation_cache.stamp(member.obj)
            message += f'. Kept frames {self.start}–{self.completed}'
            from . import surface_parts
            for member in self.members:
                surface_parts.refresh(member.root)
        for member in self.participants if keep else []:
            inside = [r for r in member.reports if r['inside']]
            if inside:
                count, points = len(inside), max(r['inside'] for r in inside)
                message += (f'. {member.root.name}: Cloth inside the body on {count} '
                    + ('frame' if count == 1 else 'frames') + f' (up to {points} '
                    + ('point' if points == 1 else 'points')
                    + ' per frame). Use a smaller particle distance')
        crossings = [str(r['frame']) for r in self.reports if keep and r['crossings']]
        if crossings:
            message += '. Cloth crossings on frames ' + ', '.join(crossings)
        limited = [str(r['frame']) for r in self.reports if keep and r.get('limited')]
        if limited:
            message += '. Cloth movement was limited on frames ' + ', '.join(limited)
        return message


class DESIGNBLENDER_OT_simulate_animation(Operator):
    """Drape over the chosen frames. Stop or Escape keeps completed frames"""

    bl_idname = 'designblender.simulate_animation'
    bl_label = 'Simulate Animation'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        from . import simulate
        return not simulate.running() and not running() and state.root(context) is not None and context.mode == 'OBJECT'

    def invoke(self, context, event):
        global _job, _message
        try:
            _job = Job(context)
        except (solver.SolverError, MeshError, PlacementError, body.BodyError, OSError, ValueError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        _message = ''
        for warning in _job.warnings:
            self.report({'WARNING'}, warning)
        self.job = _job
        self.timer = context.window_manager.event_timer_add(1/30, window=context.window)
        self.job.timer, self.job.manager = self.timer, context.window_manager
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if self.job is not _job:
            return {'CANCELLED'}
        if event.type == 'ESC' and event.value == 'PRESS':
            stop()
        elif event.type != 'TIMER':
            return {'PASS_THROUGH'}
        try:
            message = self.job.tick(context)
        except (solver.SolverError, body.BodyError, OSError, ValueError) as error:
            message = str(error)
        if message:
            self.finish(context, message)
            return {'FINISHED'}
        state.redraw(context)
        return {'PASS_THROUGH'}

    def finish(self, context, message):
        global _job, _message
        try:
            _message = self.job.close(message, keep=not self.job.changed(context))
        except (solver.SolverError, OSError, ValueError) as error:
            _message = 'Stopped: ' + str(error)
        finally:
            _job = None
        warning = _message.startswith('Stopped:') or any(r['inside'] or r['crossings'] for m in self.job.participants for r in m.reports)
        self.report({'WARNING'} if warning else {'INFO'}, _message)
        state.redraw(context)

    def cancel(self, context):
        if self.job is _job:
            self.finish(context, 'Stopped')


class DESIGNBLENDER_OT_animation_drape(Operator):
    """Keep this animation frame as the drape, ready to finish or export"""

    bl_idname = 'designblender.animation_drape'
    bl_label = 'Use Frame as Drape'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        obj = shape_object.find(root) if root else None
        return not running() and obj is not None and animation_cache.record(obj) is not None and context.mode == 'OBJECT'

    def execute(self, context):
        root = state.root(context)
        obj = shape_object.find(root)
        try:
            positions = animation_cache.positions(obj, context.scene.frame_current_final)
            target = context.scene.designblender.body
            collider = body.read(context, target) if target else None
        except (ValueError, OSError, body.BodyError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        # Retain the modifier and its file for undo; mark playback out of date.
        obj.data = obj.data.copy()
        shape_object.move(obj, positions)
        drape_record.write(obj.data, collider, positions, False)
        from . import surface_parts
        context.view_layer.update()
        surface_parts.refresh(root)
        self.report({'INFO'}, f'Frame {context.scene.frame_current} is now the drape')
        return {'FINISHED'}


class DESIGNBLENDER_OT_clear_animation(Operator):
    """Remove animation playback and show the saved drape"""

    bl_idname = 'designblender.clear_animation'
    bl_label = 'Clear Animation'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        obj = shape_object.find(root) if root else None
        return not running() and obj is not None and animation_cache.record(obj) is not None

    def execute(self, context):
        root = state.root(context)
        from . import finish_animation
        finish_animation.stop(root)
        animation_cache.clear(shape_object.find(root))
        from . import surface_parts
        context.view_layer.update()
        surface_parts.refresh(root)
        return {'FINISHED'}


def panel(layout, context):
    if running():
        layout.operator('designblender.stop_simulation', text='Stop', icon='PAUSE')
        layout.label(text=f'Simulating frame {_job.pending} of {_job.end}')
        count = _job.completed - _job.start + 1
        layout.label(text=f'Kept {count} frame{"s" if count != 1 else ""}')
        seam_view.labels(layout, context, f'Showing frame {context.scene.frame_current} until done')
        return
    row = layout.row(align=True)
    row.prop(context.scene, 'designblender_animation_start')
    row.prop(context.scene, 'designblender_animation_end')
    layout.operator(DESIGNBLENDER_OT_simulate_animation.bl_idname, icon='RENDER_ANIMATION')
    root = state.root(context)
    saved = animation_cache.record(shape_object.find(root)) if root else None
    if saved is not None:
        if saved['stale']:
            layout.label(text='Animation is out of date')
        elif saved.get('unavailable'):
            layout.label(text='Check the cloth cache', icon='ERROR')
        else:
            layout.label(text=f"Animation: frames {saved['start']}–{saved['end']}")
        layout.operator(DESIGNBLENDER_OT_animation_drape.bl_idname)
        layout.operator(DESIGNBLENDER_OT_clear_animation.bl_idname)
        from . import finish_animation
        finish_animation.panel(layout, context, root)
    if _message:
        seam_view.labels(layout, context, _message)


@persistent
def before_replacing(*_):
    global _job, _message
    if _job is not None:
        _message = _job.close('Stopped', keep=False)
        _job = None


_CLASSES = (DESIGNBLENDER_OT_simulate_animation, DESIGNBLENDER_OT_animation_drape, DESIGNBLENDER_OT_clear_animation)
_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_animation_start = _range_field('Start Frame', 0)
    bpy.types.Scene.designblender_animation_end = _range_field('End Frame', 1)
    for handlers in _HANDLERS:
        handlers.append(before_replacing)


def unregister():
    before_replacing()
    del bpy.types.Scene.designblender_animation_start
    del bpy.types.Scene.designblender_animation_end
    for handlers in _HANDLERS:
        handlers.remove(before_replacing)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
