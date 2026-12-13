# SPDX-License-Identifier: Apache-2.0
"""Temporary fit colors on live cloth or a saved drape."""

from concurrent.futures import ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace

import blf
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, FloatProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup
from gpu_extras.batch import batch_for_shader
from mathutils.bvhtree import BVHTree

from ..core import fit_map as measure
from ..core.fabric_metric import rest_metric
from . import animation_cache, body, cloth_drag, field_edit, hidden_pieces, shape_object, state, store

_display = None
_others = {}
_pointer = None
_spot = None  # where the pointer last met moving cloth, and until when that holds
_LOOK_AGAIN = .1  # seconds
_shader = None
_draw_handlers = []
_MODES = (('OFF', 'Off', 'Show the cloth normally'),
          ('STRETCH', 'Stretch', 'Largest extension in any direction'),
          ('ALONG', 'Along Grain', 'Extension along the grain'),
          ('ACROSS', 'Across Grain', 'Extension across the grain'),
          ('DISTANCE', 'Distance to Body', 'Gap to the collision surface; negative where inside is known'),
          ('STEAM', 'Steam', 'Local shrinkage; negative values stretch the cloth'))
_RANGES = {'STEAM': 'steam', 'STRETCH': 'stretch', 'ALONG': 'along', 'ACROSS': 'across', 'DISTANCE': 'distance'}


class Distance:
    """The worker only touches array snapshots and a private spatial index."""
    def __init__(self, bodies):
        self.bodies = bodies
        self.surface = self.tree = None
        self.cancelled = threading.Event()

    def run(self, positions):
        started = time.perf_counter()
        if self.surface is None:
            points, triangles, offset = [], [], 0
            for body in self.bodies:
                points.append(body.positions)
                triangles.append(body.triangles + offset)
                offset += len(body.positions)
            self.surface = measure.Surface(np.concatenate(points), np.concatenate(triangles))
            self.tree = BVHTree.FromPolygons(self.surface.positions, self.surface.triangles,
                                             all_triangles=True)
        faces = np.empty(len(positions), int)
        for start in range(0, len(positions), 256):
            if self.cancelled.is_set():
                return None
            chunk = positions[start:start + 256]
            faces[start:start + len(chunk)] = [self.tree.find_nearest(p)[2] for p in chunk]
        values, known = self.surface.measure(positions, faces)
        return values * 1000, known, time.perf_counter() - started


class Display:
    def __init__(self, root, obj, data, mesh, positions, bodies):
        self.root, self.object = root.name, obj.name
        self.root_uid, self.object_uid = root.session_uid, obj.session_uid
        self.mesh_uid = obj.data.session_uid
        self.document = root[store.PROPERTY]
        self.matrix = shape_object.world_matrix(obj)
        self.data, self.mesh, self.bodies = data, mesh, bodies
        self.error = None
        target = bpy.context.scene.designblender.body
        self.body = None if target is None else (target.name, target.session_uid, target.matrix_world.copy())
        self.stopped = False
        self.awaiting_pose = False
        self.animation_frame = None
        self.revision = 0
        self.key = None
        self.measure = None
        self.values = self.known = self.batch = None
        self.future = self.worker = self.distance = None
        self.seconds = 0
        self.hover = None
        self.positions = None
        self.local, self.loops, self.faces = self.geometry(obj)
        self.update(obj, positions, 1)

    def update(self, obj, positions, scale):
        if self.awaiting_pose and obj.data.session_uid != self.mesh_uid:
            self.mesh_uid = obj.data.session_uid
            self.local, self.loops, self.faces = self.geometry(obj)
            self.positions = None
            self.awaiting_pose = False
        if self.positions is not None and self.scale == scale and np.array_equal(self.positions, positions):
            return
        self.positions, self.scale = np.array(positions, copy=True), scale
        self.matrix = shape_object.world_matrix(obj)
        self.local = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.vertices.foreach_get('co', self.local)
        self.revision += 1
        self.batch = self.hover = None

    def freeze(self, root, obj):
        shape = shape_object.read(obj)
        if getattr(self, 'steaming', False):
            shape.triangle_piece = shape.vertex_piece[shape.triangles[:, 0]]
            self.mesh = shape
            self.data = SimpleNamespace(metric=rest_metric(store.load(root), shape), triangles=shape.triangles)
            self.measure = self.key = None
            self.scale = 1
        self.update(obj, shape.positions, self.scale)
        self.stopped = True
        self.document = root[store.PROPERTY]
        self.mesh_uid = obj.data.session_uid
        self.matrix = shape_object.world_matrix(obj)
        self.local, self.loops, self.faces = self.geometry(obj)

    @staticmethod
    def geometry(obj):
        arrays = []
        for collection, name, count, dtype in ((obj.data.vertices, 'co', 3, np.float32),
                (obj.data.loops, 'vertex_index', 1, np.int32),
                (obj.data.polygons, 'loop_total', 1, np.int32)):
            values = np.empty(len(collection) * count, dtype)
            collection.foreach_get(name, values)
            arrays.append(values)
        return arrays

    def valid(self):
        root, obj = bpy.data.objects.get(self.root), bpy.data.objects.get(self.object)
        preview = field_edit.pending.get(root) if not self.stopped else None
        if self.stopped:
            target = bpy.context.scene.designblender.body
            chosen = None if target is None else (target.name, target.session_uid, target.matrix_world)
            if chosen != self.body:
                return False
        return (root is not None and root.session_uid == self.root_uid
                and (root.get(store.PROPERTY) == self.document or preview is not None and preview.text == self.document)
                and obj is not None and obj.session_uid == self.object_uid
                and obj.type == 'MESH' and obj.data.session_uid == self.mesh_uid
                and obj.mode == 'OBJECT' and shape_object.world_matrix(obj) == self.matrix)

    def prepare(self, settings):
        if self.awaiting_pose or settings.mode == 'OFF':
            self.values = self.batch = self.hover = None
            return False
        key = self.revision, settings.mode
        if key == self.key:
            return self.values is not None
        started = time.perf_counter()
        self.setup()
        if settings.mode == 'DISTANCE':
            if self.bodies is None:
                target = bpy.context.scene.designblender.body
                try:
                    self.bodies = [] if target is None else [body.read(bpy.context, target)]
                except body.BodyError as error:
                    self.bodies, self.error = [], str(error)
            if not self.bodies:
                self.values = self.batch = self.hover = None
                return False
            if self.future is not None and self.future.done():
                revision, future = self.pending, self.future
                self.future = None
                result = future.result()
                if result is not None:
                    values, known, self.seconds = result
                    self.values = values[self.measure.vertices]
                    self.known = known[self.measure.vertices]
                    self.key = revision, 'DISTANCE'
                    self.batch = None
            if self.future is None and self.key != key:
                if self.worker is None:
                    self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='Fit distance')
                    self.distance = Distance(self.bodies)
                self.pending = self.revision
                self.future = self.worker.submit(self.distance.run, self.positions)
            return self.values is not None
        if settings.mode == 'STEAM':
            from ..core.steam import vertex_values
            garment = store.load(bpy.data.objects[self.root])
            from . import simulate
            member = simulate.member(bpy.data.objects[self.root])
            if member is not None:
                garment = member.garment
            self.values = vertex_values(garment, self.mesh)[self.measure.vertices]
        else:
            self.values = self.measure.measure(self.positions, settings.mode, self.scale)
        self.known = np.ones(len(self.values), bool)
        self.batch = None
        self.key = key
        self.seconds = time.perf_counter() - started
        return True

    def setup(self):
        if self.measure is None:
            self.measure = measure.Stretch(self.data.metric, self.data.triangles, self.mesh.triangle_piece)

    def read(self, face, point):
        corners = self.measure.corners[face]
        return measure.interpolate(self.positions[self.data.triangles[face]], np.asarray(point),
                                   self.values[corners])

    def close(self):
        if self.distance is not None:
            self.distance.cancelled.set()
        if self.worker is not None:
            self.worker.shutdown(wait=False, cancel_futures=True)
        self.future = self.worker = self.distance = None


def begin(root, obj, data, mesh, positions, bodies):
    global _display
    clear()
    _display = Display(root, obj, data, mesh, positions, bodies)
    if bpy.context.scene.designblender_fit_map.mode != 'OFF':
        _display.setup()
    watch(bpy.context)


def update(obj, positions, scale):
    if _display is not None:
        _display.update(obj, positions, scale)


def freeze(root, obj):
    if _display is not None:
        _display.freeze(root, obj)


@persistent
def clear(*_):
    global _display, _spot
    _spot = None
    if _display is not None:
        _display.close()
    for display in _others.values():
        display.close()
    _others.clear()
    _display = None
    if _pointer is not None:
        _pointer.cancel(bpy.context)


def current(context):
    global _display
    root = state.root(context)
    if root is not None and root.name in _others:
        display = _others[root.name]
        if display.valid():
            return display
    previous = _display
    obj = shape_object.find(root) if root is not None else None
    frame = context.scene.frame_current_final if animation_cache.enabled(obj) else None
    if _display is not None and _display.animation_frame != frame:
        clear()
    if _display is not None and (not _display.valid() or root is None or root.name != _display.root):
        clear()
    if _display is None and context.scene.designblender_fit_map.mode != 'OFF' and root is not None:
        if obj is not None and obj.mode == 'OBJECT':
            if frame is None:
                shape = shape_object.read(obj)
            else:
                evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                mesh = evaluated.to_mesh()
                try:
                    shape = shape_object._read(obj, mesh)
                finally:
                    evaluated.to_mesh_clear()
            if len(shape.triangles):
                shape.triangle_piece = shape.vertex_piece[shape.triangles[:, 0]]
                reuse = (frame is not None and previous is not None and previous.animation_frame is not None
                         and previous.root_uid == root.session_uid and previous.object_uid == obj.session_uid
                         and previous.mesh_uid == obj.data.session_uid and previous.document == root[store.PROPERTY]
                         and shape.pieces == previous.mesh.pieces
                         and np.array_equal(shape.rest, previous.mesh.rest)
                         and np.array_equal(shape.triangles, previous.mesh.triangles)
                         and np.array_equal(shape.vertex_piece, previous.mesh.vertex_piece))
                data = previous.data if reuse else SimpleNamespace(
                    metric=rest_metric(store.load(root), shape), triangles=shape.triangles)
                _display = Display(root, obj, data, shape, shape.positions, None)
                if reuse:
                    _display.measure = previous.measure
                if frame is None:
                    _display.freeze(root, obj)
                else:
                    _display.animation_frame = frame
                    _display.stopped = True
                if not bpy.app.background and not bpy.app.timers.is_registered(start_pointer):
                    bpy.app.timers.register(start_pointer)
    return _display


def start_pointer():
    watch(bpy.context)


@persistent
def changed(scene, depsgraph):
    if _display is None or _display.awaiting_pose:
        return
    if _display.animation_frame is not None and _display.animation_frame != scene.frame_current_final:
        return  # current() replaces the pose and keeps the unchanged rest mapping
    if not _display.valid():
        clear()
        return
    obj = bpy.data.objects.get(_display.object)
    for change in depsgraph.updates:
        if (_display.body is not None and change.is_updated_geometry
                and change.id.original in (bpy.data.objects.get(_display.body[0]),
                    getattr(bpy.data.objects.get(_display.body[0]), 'data', None))):
            clear()
            return
        if change.is_updated_geometry and change.id.original in (obj, obj.data):
            if any(not np.array_equal(a, b) for a, b in
                   zip(_display.geometry(obj), (_display.local, _display.loops, _display.faces))):
                clear()
                return


def watch(context):
    if (not bpy.app.background and _pointer is None and _display is not None and context.window is not None
            and context.scene.designblender_fit_map.mode != 'OFF'):
        bpy.ops.designblender.fit_map_pointer('INVOKE_DEFAULT')


def refresh(self, context):
    current(context)
    if _display is not None:
        if self.mode != 'DISTANCE':
            _display.close()
        if self.mode != 'OFF':
            _display.setup()
        _display.key = None
        _display.values = _display.batch = _display.hover = None
    watch(context)
    state.redraw(context)


def recolor(self, context):
    if _display is not None:
        _display.batch = None
    state.redraw(context)


class FitMapSettings(PropertyGroup):
    mode: EnumProperty(name='Fit Map', items=_MODES, default='OFF', update=refresh)
    steam: FloatProperty(name='Range (%)', default=40, min=.1, max=40, update=recolor)
    stretch: FloatProperty(name='Range (%)', default=10, min=.1, soft_max=100, update=recolor)
    along: FloatProperty(name='Range (%)', default=10, min=.1, soft_max=100, update=recolor)
    across: FloatProperty(name='Range (%)', default=10, min=.1, soft_max=100, update=recolor)
    distance: FloatProperty(name='Range (mm)', default=20, min=.1, soft_max=100, update=recolor)


class DESIGNBLENDER_PT_fit_map(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DesignBlender'
    bl_label = 'Fit Map'
    bl_order = 40
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        settings = context.scene.designblender_fit_map
        self.layout.prop(settings, 'mode', text='')
        if settings.mode != 'OFF':
            self.layout.prop(settings, _RANGES[settings.mode])
            display = current(context)
            if display is None:
                root = state.root(context)
                obj = shape_object.find(root) if root is not None else None
                self.layout.label(text='Leave Edit Mode to see the fit.' if obj is not None and obj.mode != 'OBJECT'
                                  else 'Simulate to see the fit.')
            elif settings.mode == 'DISTANCE' and display.bodies is not None and not display.bodies:
                self.layout.label(text=display.error or 'Choose a body for Distance.')


class DESIGNBLENDER_OT_fit_map_pointer(Operator):
    """Read the fit of visible cloth under the pointer"""
    bl_idname = 'designblender.fit_map_pointer'
    bl_label = 'Read Fit Map'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        global _pointer
        if _pointer is not None:
            return {'CANCELLED'}
        self.mouse = event.mouse_x, event.mouse_y
        self.window = context.window
        self.timer = context.window_manager.event_timer_add(.02, window=self.window)
        _pointer = self
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        # The last event isn't ours either: it may be a click or Ctrl Z.
        if _pointer is not self:
            return {'FINISHED', 'PASS_THROUGH'}
        if _display is None or context.scene.designblender_fit_map.mode == 'OFF':
            self.cancel(context)
            return {'FINISHED', 'PASS_THROUGH'}
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            self.mouse = event.mouse_x, event.mouse_y
            state.redraw(context)
        elif event.type == 'TIMER':
            if _display.future is not None and _display.future.done():
                state.redraw(context)
        return {'PASS_THROUGH'}

    def cancel(self, context):
        global _pointer
        context.window_manager.event_timer_remove(self.timer)
        if _pointer is self:
            _pointer = None


def shader():
    global _shader
    if _shader is None:
        interface = gpu.types.GPUStageInterfaceInfo('fit_color')
        interface.smooth('VEC4', 'tint')
        interface.smooth('VEC3', 'viewPosition')
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', 'matrix')
        info.push_constant('MAT4', 'viewMatrix')
        info.vertex_in(0, 'VEC3', 'pos')
        info.vertex_in(1, 'VEC4', 'color')
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.vertex_source('''
            void main() {
                gl_Position = matrix * vec4(pos, 1.0);
                gl_Position.z -= 0.000001 * gl_Position.w;
                tint = color;
                viewPosition = (viewMatrix * vec4(pos, 1.0)).xyz;
            }
        ''')
        info.fragment_source('''
            void main() {
                vec3 normal = normalize(cross(dFdx(viewPosition), dFdy(viewPosition)));
                float shade = 0.75 + 0.25 * abs(normal.z);
                // The POST_VIEW framebuffer encodes linear output as sRGB.
                vec3 rgb = tint.rgb * shade;
                vec3 linear = mix(rgb / 12.92, pow((rgb + 0.055) / 1.055, vec3(2.4)),
                                  greaterThan(rgb, vec3(0.04045)));
                fragColor = vec4(linear, tint.a);
            }
        ''')
        _shader = gpu.shader.create_from_info(info)
    return _shader


def visible(context):
    if context.region_data is None or not context.space_data.overlay.show_overlays:
        return None
    display = current(context)
    if display is None:
        return None
    obj = bpy.data.objects.get(display.object)
    return display if obj.visible_get() and obj.visible_in_viewport_get(context.space_data) else None


def displays(current):
    result = [current]
    for display in ([_display] if _display else []) + list(_others.values()):
        if display not in result and display.valid():
            result.append(display)
    return result


def spot(context, x, y, current):
    """The display, face and corner weights under the pointer."""
    for display in displays(current):
        found = cloth_drag.hit(context, SimpleNamespace(mouse_x=x, mouse_y=y), bpy.data.objects[display.object])
        if found is not None and display.prepare(context.scene.designblender_fit_map):
            _, point, face = found
            if face < len(display.data.triangles):
                weights = measure.weights(display.positions[display.data.triangles[face]], np.asarray(point))
                if weights is not None:
                    return display, face, weights


def at_pointer(context, x, y, current):
    """Follow one spot of moving cloth, and look for the spot again ten times a second.

    Looking sorts all triangles again after each move, which costs more than the drawing.
    """
    global _spot
    view = context.region_data
    key = current, context.region and context.region.as_pointer(), x, y, view and view.perspective_matrix.copy()
    now = time.perf_counter()
    if (_spot is not None and _spot[0] == key and now < _spot[1] and not current.stopped
            and (_spot[2] is None or (_spot[2][0] in displays(current)
                 and _spot[2][0].prepare(context.scene.designblender_fit_map)))):
        found = _spot[2]
    else:
        found = spot(context, x, y, current)
        _spot = key, now + _LOOK_AGAIN, found
    if found is not None:
        display, face, weights = found
        corners = display.measure.corners[face]
        return display, float(weights @ display.values[corners]), display.known[corners].all()


def draw():
    context = bpy.context
    display = visible(context)
    if display is None:
        return
    for item in displays(display):
        obj = bpy.data.objects.get(item.object)
        if obj.visible_get() and obj.visible_in_viewport_get(context.space_data):
            _draw(context, item)


def _draw(context, display):
    settings = context.scene.designblender_fit_map
    if not display.prepare(settings):
        return
    program = shader()
    if display.batch is None:
        colors = measure.colors(display.values, getattr(settings, _RANGES[settings.mode]),
                                settings.mode in {'DISTANCE', 'STEAM'})
        display.batch = batch_for_shader(program, 'TRIS', {
            'pos': np.asarray(display.positions[display.measure.vertices], np.float32),
            'color': colors}, indices=display.measure.corners[hidden_pieces.shown_vertices(
                bpy.data.objects[display.root], display.mesh)[display.data.triangles[:, 0]]])
    depth, mask, blend = gpu.state.depth_test_get(), gpu.state.depth_mask_get(), gpu.state.blend_get()
    try:
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set('NONE')
        program.bind()
        program.uniform_float('matrix', context.region_data.perspective_matrix)
        program.uniform_float('viewMatrix', context.region_data.view_matrix)
        display.batch.draw(program)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.depth_mask_set(mask)
        gpu.state.blend_set(blend)


def rectangle(x, y, width, height, colors):
    program = gpu.shader.from_builtin('SMOOTH_COLOR')
    points = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
    batch = batch_for_shader(program, 'TRIS', {'pos': points, 'color': colors},
                             indices=((0, 1, 2), (0, 2, 3)))
    batch.draw(program)


def ramp(x, y, width, height, colors):
    """Colors side by side, each blending into the next."""
    program = gpu.shader.from_builtin('SMOOTH_COLOR')
    points = [(px, py) for px in np.linspace(x, x + width, len(colors)) for py in (y, y + height)]
    batch_for_shader(program, 'TRI_STRIP', {'pos': points, 'color': np.repeat(colors, 2, axis=0)}).draw(program)


def text(x, y, label):
    blf.position(0, x, y, 0)
    blf.color(0, .97, .97, .97, 1)
    blf.draw(0, label)


def draw_legend():
    context = bpy.context
    display = visible(context)
    settings = context.scene.designblender_fit_map
    if display is None or settings.mode == 'OFF':
        return
    ready = display.prepare(settings)
    distance = settings.mode == 'DISTANCE'
    steamed = settings.mode == 'STEAM'
    limit = getattr(settings, _RANGES[settings.mode])
    label = dict((m[0], m[1]) for m in _MODES)[settings.mode]
    depth, blend = gpu.state.depth_test_get(), gpu.state.blend_get()
    try:
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('ALPHA')
        blf.size(0, 13)
        rectangle(28, 42, 320, 108, [(.025, .025, .035, .94)] * 4)
        text(40, 130, label)
        if not ready:
            text(40, 102, (display.error or 'Choose a body for Distance.')
                 if distance and not display.bodies else 'Updating fit map…')
            return
        stops = np.linspace(-limit if distance or steamed else 0, limit, 33)
        colors = measure.colors(stops, limit, distance or steamed)
        ramp(40, 99, 32 * 9, 12, colors)
        text(40, 79, f'{-limit:g} mm' if distance else (f'{-limit:g}%' if steamed else '0% / compression'))
        text(276, 79, f'{limit:g}{" mm" if distance else "%"}')
        if distance or steamed:
            text(174, 79, '0')
        caption = ('− stretch · + shrink' if steamed else 'Point at cloth to read its stretch')
        if distance:
            caption = ('− inside · + gap' if display.known.all() else 'Unsigned gap where side is unknown')
        display.hover = None
        if _pointer is not None and _pointer.window == context.window:
            x, y = _pointer.mouse
            if (context.region.x <= x < context.region.x + context.region.width
                    and context.region.y <= y < context.region.y + context.region.height):
                found = at_pointer(context, x, y, display)
                if found is not None:
                    source, value, known = found
                    suffix = (' inside' if value < 0 else ' gap') if distance and known else ''
                    if distance and not known:
                        suffix = ' gap (side unknown)'
                    caption = f'{value:.1f}{" mm" if distance else "%"}{suffix}'
                    if _others:
                        caption = source.root + ': ' + caption
                    display.hover = value, caption
        text(40, 56, caption)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)
_CLASSES = (FitMapSettings, DESIGNBLENDER_PT_fit_map, DESIGNBLENDER_OT_fit_map_pointer)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_fit_map = PointerProperty(type=FitMapSettings)
    for handlers in _HANDLERS:
        handlers.append(clear)
    bpy.app.handlers.depsgraph_update_post.append(changed)
    for callback, stage in ((draw, 'POST_VIEW'), (draw_legend, 'POST_PIXEL')):
        _draw_handlers.append(bpy.types.SpaceView3D.draw_handler_add(callback, (), 'WINDOW', stage))


def unregister():
    global _shader
    clear()
    if bpy.app.timers.is_registered(start_pointer):
        bpy.app.timers.unregister(start_pointer)
    if _pointer is not None:
        _pointer.cancel(bpy.context)
    for handler in _draw_handlers:
        bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
    _draw_handlers.clear()
    for handlers in _HANDLERS:
        handlers.remove(clear)
    bpy.app.handlers.depsgraph_update_post.remove(changed)
    del bpy.types.Scene.designblender_fit_map
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    _shader = None
