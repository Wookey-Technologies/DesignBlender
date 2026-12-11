# SPDX-License-Identifier: Apache-2.0
"""Simulate evaluated poses without blocking Blender's event loop."""

from types import SimpleNamespace

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.types import Operator

from .. import solver
from ..core.meshing import MeshError
from ..core.placement import PlacementError
from ..solver.runner import Runner
from ..solver import outfit as cloth_scene
from . import animation_cache, body, drape_record, finished_mesh, hardware_mesh, outfit, seam_view, shape_object, start_clearance, state, store, tack_body, wind

_job = None
_message = ''


def running():
    return _job is not None


def stop():
    if _job is not None:
        _job.runner.stop(wait=False)


def accept(root, before, after):
    """Let a running job carry on after a save that changed only colors."""
    if _job is not None:
        for member in _job.members:
            if member.root == root and store.same_cloth(member.document, before):
                member.document = after
                return member
    return None


class Job:
    def __init__(self, context):
        self.timer = None
        backend = solver.backend()
        scene = context.scene
        settings = scene.designblender_simulation
        self.start, self.end = settings.start_frame, settings.end_frame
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
        kept = [root.name for root, mode in rows if mode == 'STILL']
        if kept:
            raise solver.SolverError('Keep Still is not available for animation: ' + ', '.join(kept)
                + '. Moving garment obstacles are not supported. Choose Simulate Too or Ignore.')
        scene.frame_set(self.start)
        self.reader = body.AnimationBody(context, self.target) if self.target else None
        bodies = [self.reader.initial] if self.reader else []
        self.members, entries, self.warnings = [], [], []
        for root, mode in rows:
            member = self if root == self.root else SimpleNamespace(root=root)
            shape_object.apply_size(root)
            garment = store.load(root)
            mesh, positions, left_out = shape_object.starting_shape(root, garment)
            if not mesh.pieces:
                raise solver.SolverError(f'{root.name}: Place at least one piece in 3D first')
            if left_out:
                raise solver.SolverError(f'{root.name}: Place every active piece before simulating an animation.')
            places, moved, lost = tack_body.resolve(context, root, garment, self.target)
            tack_body.keep(root, places, moved)
            self.warnings.extend(lost)
            data, warnings = solver.cloth_input(garment, mesh, positions, shape_object.world_matrix(root),
                hardware_footprints=hardware_mesh.footprints(root, garment), body_points=places)
            start_clearance.prepare(scene, root, data, bodies)
            self.warnings.extend(w for w in warnings if w.startswith('Hardware '))
            warnings = [w for w in warnings if not w.startswith('Hardware ')]
            if warnings:
                raise solver.SolverError(f'{root.name}: ' + ' '.join(warnings))
            if not bodies and settings.gravity and not settings.floor and not data.pins:
                raise solver.SolverError('Choose a body, turn on the floor, or turn off gravity')
            member.data, member.mesh_data, member.positions = data, mesh, positions
            self.members.append(member)
            entries.append((root.name, data, False))
        data, ranges = cloth_scene.combine(entries)
        outfit.remember(self.root, choices)
        for member, region in zip(self.members, ranges):
            member.region = region
            member.cache = animation_cache.writer(len(member.positions))
            member.obj = shape_object.show(member.root, member.mesh_data, member.positions)
            animation_cache.clear(member.obj)
            member.document = member.root[store.PROPERTY]
            member.shape = animation_cache.stamp(member.obj)
            member.mesh = member.obj.data.session_uid
            member.matrix = np.asarray(shape_object.world_matrix(member.root))
            member.inverse = np.linalg.inv(member.matrix)
            member.pending_inverse = np.linalg.inv(np.asarray(shape_object.world_matrix(member.obj)))
            member.reports = []
            finished_mesh.simulated(member.root)
        if len(self.members) > 1:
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
        self.runner.submit_frame(self.start, bodies, np.eye(4), 0,
                                 None if len(self.members) == 1 else data.frame_after, wind.read(context))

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
                    or animation_cache.stamp(member.obj) != member.shape for member in self.members))

    def keep(self):
        result = self.runner.take_frame()
        if result is None:
            return
        frame, positions, report = result
        # Use the submitted pose even if the designer scrubbed while waiting.
        for member in self.members:
            inverse = member.pending_inverse
            own = positions[member.region]
            member.cache.append(own @ inverse[:3, :3].T + inverse[:3, 3])
            member.reports.append(dict(frame=frame, **report))
            animation_cache.attach(member.root, member.obj, member.cache, self.start, member.reports)
        self.completed = frame

    def tick(self, context):
        if self.changed(context):
            return 'Stopped because the garment or body changed'
        self.keep()
        if self.runner.state == 'failed':
            return 'Stopped: ' + self.runner.error
        if self.runner.state == 'stopped':
            return 'Stopped'
        if self.runner._stopping.is_set():
            return None
        if self.completed == self.end:
            return 'Animation complete'
        if self.completed == self.pending:
            self.pending += 1
            self.scene.frame_set(self.pending)
            bodies = [self.reader.read(context, self.target)] if self.reader else []
            matrices = []
            for member in self.members:
                matrices.append(np.asarray(shape_object.world_matrix(member.root)) @ member.inverse)
                member.pending_inverse = np.linalg.inv(np.asarray(shape_object.world_matrix(member.obj)))
            matrix = np.asarray(shape_object.world_matrix(self.root)) @ self.inverse
            self.runner.submit_frame(self.pending, bodies, matrix, self.seconds,
                                     matrices if len(self.members) > 1 else None, wind.read(context))
        return None

    def close(self, message, keep=True):
        if self.timer is not None:
            self.manager.event_timer_remove(self.timer)
            self.timer = None
        self.runner.stop()
        if keep:
            self.keep()
        for member in self.members:
            member.cache.close()
        scene = bpy.data.scenes.get(self.scene_name)
        if self.completed >= self.start and scene is not None:
            scene.frame_set(self.completed)
            if keep:
                for member in self.members:
                    places, moved, _ = tack_body.resolve(bpy.context, member.root, store.load(member.root), self.target)
                    tack_body.keep(member.root, places, moved)
                    if moved:
                        member.document = member.root[store.PROPERTY]
                        animation_cache.attach(member.root, member.obj, member.cache, self.start, member.reports)
            message += f'. Kept frames {self.start}–{self.completed}'
        inside = [str(r['frame']) for r in self.reports if r['inside']]
        crossings = [str(r['frame']) for r in self.reports if r['crossings']]
        if inside:
            message += '. Cloth inside the body on frames ' + ', '.join(inside)
        if crossings:
            message += '. Cloth crossings on frames ' + ', '.join(crossings)
        limited = [str(r['frame']) for r in self.reports if r.get('limited')]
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
        _message = self.job.close(message, keep=not self.job.changed(context))
        _job = None
        self.report({'WARNING'} if any(r['inside'] or r['crossings'] for r in self.job.reports) else {'INFO'}, _message)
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
        animation_cache.clear(shape_object.find(root))
        from . import surface_parts
        context.view_layer.update()
        surface_parts.refresh(root)
        return {'FINISHED'}


def panel(layout, context):
    settings = context.scene.designblender_simulation
    if running():
        layout.operator('designblender.stop_simulation', text='Stop', icon='PAUSE')
        layout.label(text=f'Simulating frame {_job.pending} of {_job.end}')
        layout.label(text=f'Kept {max(0, _job.completed - _job.start + 1)} frames')
        return
    row = layout.row(align=True)
    row.prop(settings, 'start_frame')
    row.prop(settings, 'end_frame')
    layout.operator(DESIGNBLENDER_OT_simulate_animation.bl_idname, icon='RENDER_ANIMATION')
    root = state.root(context)
    saved = animation_cache.record(shape_object.find(root)) if root else None
    if saved is not None:
        layout.label(text='Animation is out of date' if saved['stale'] else f"Animation: frames {saved['start']}–{saved['end']}")
        layout.operator(DESIGNBLENDER_OT_animation_drape.bl_idname)
        layout.operator(DESIGNBLENDER_OT_clear_animation.bl_idname)
        layout.label(text='Finished Mesh shows the drape.')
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
    for handlers in _HANDLERS:
        handlers.append(before_replacing)


def unregister():
    before_replacing()
    for handlers in _HANDLERS:
        handlers.remove(before_replacing)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
