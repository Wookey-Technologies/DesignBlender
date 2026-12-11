# SPDX-License-Identifier: Apache-2.0
"""Draw a style line on visible cloth and keep it in the flat pattern."""

import copy
import json

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.types import Operator, WorkSpaceTool
from gpu_extras.batch import batch_for_shader

from ..core import cloth_strokes, drape, editing
from . import cloth_view, select_tools, shape_object, simulate, state, store

_active = None
_STATUS = "Click: add point    Enter: finish    Backspace: last point    Esc: cancel"


class _PatternProjection:
    def __init__(self, projection, garment, made):
        self.projection, self.maps = projection, {}
        for pid, current in drape.pattern(garment).items():
            if pid not in made or pid == '_seams':
                continue
            old = made[pid]
            def ends(pattern):
                outline, lines = pattern['structure']
                return {e[0]: e[1:] for path in [outline, *(line[3] for line in lines)] for e in path}
            before, after = ends(old), ends(current)
            # Split edges no longer share fractions with the old cloth.
            keys = {'points': old['points'].keys() & current['points'].keys(),
                    'edges': {e for e in before.keys() & after.keys() if before[e] == after[e]}}
            self.maps[pid] = [{kind: {k: pattern[kind][k] for k in ids} for kind, ids in keys.items()}
                              for pattern in (current, old)]

    def trace(self, start, end):
        paths = self.projection.trace(start, end)
        for path in paths:
            if path.piece in self.maps:
                current, old = self.maps[path.piece]
                path.flat = drape._material_points(current, old, path.flat)
        return paths


def _projection(context, root, shown):
    """Include solid objects covering the cloth, so a stroke cannot pass through them."""
    flat, corners, owners = [shown.flat], [shown.corners], [shown.owners]
    graph = context.evaluated_depsgraph_get()
    own = set(root.children_recursive)
    for obj in context.scene.objects:
        if (obj.type != 'MESH' or obj in own or obj.display_type in {'WIRE', 'BOUNDS'}
                or not obj.visible_get() or not obj.visible_in_viewport_get(context.space_data)):
            continue
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            vertices, triangles = np.empty(len(mesh.vertices)*3, np.float32), np.empty(len(mesh.loop_triangles)*3, np.int32)
            mesh.vertices.foreach_get('co', vertices)
            mesh.loop_triangles.foreach_get('vertices', triangles)
            world = np.array(shape_object.world_matrix(obj))
            points = vertices.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
            corners.append(points[triangles.reshape(-1, 3)])
            flat.append(np.zeros((len(triangles)//3, 3, 2)))
            owners.append(np.full(len(triangles)//3, len(shown.pieces), int))
        finally:
            evaluated.to_mesh_clear()
    projection = cloth_strokes.Projection([*shown.pieces, None], np.concatenate(owners), np.concatenate(flat),
                                         np.concatenate(corners), np.array(context.region_data.perspective_matrix))
    cloth = shape_object.find(root)
    made = cloth.data.get(shape_object._PATTERN) if cloth is not None else None
    return _PatternProjection(projection, shown.garment, json.loads(made) if made else {})


class DESIGNBLENDER_OT_draw_cloth(Operator):
    """Click points on the cloth, then Enter to make internal lines in the flat pattern"""

    bl_idname = 'designblender.draw_cloth'
    bl_label = 'Draw on Cloth'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return (context.space_data is not None and context.space_data.type == 'VIEW_3D'
                and context.mode == 'OBJECT' and not simulate.running())

    def invoke(self, context, event):
        global _active
        targets = cloth_view.pick(context, context.region, context.region_data, event.mouse_x, event.mouse_y)
        root = context.scene.objects[targets[0].root] if targets and targets[0].visible else state.root(context)
        shown = cloth_view.view(context, root) if root is not None else None
        if shown is None:
            self.report({'INFO'}, 'Place a garment or choose its cloth first')
            return {'CANCELLED'}
        if _active is not None:
            _active.finish(context)
        self.root, self.saved, self.version = root.name, root[store.PROPERTY], shown.version
        self.area, self.region = context.area, context.region
        self.matrix = context.region_data.perspective_matrix.copy()
        self.world_to_local = np.array(root.matrix_world.inverted())
        self.base = store.load(root)
        self.projection = _projection(context, root, shown)
        self.points = [self.pointer(event)]
        self.paths, self.preview, self.batches, self.message = [], [], [], ''
        self.handler = bpy.types.SpaceView3D.draw_handler_add(self.draw_preview, (), 'WINDOW', 'POST_VIEW')
        self.finished = False
        _active = self
        context.workspace.status_text_set(_STATUS)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def pointer(self, event):
        return (np.array((event.mouse_x - self.region.x, event.mouse_y - self.region.y))
                / (self.region.width, self.region.height) * 2 - 1)

    def update(self, context, point):
        self.preview = cloth_strokes.join([], self.paths)
        cloth_strokes.join(self.preview, self.projection.trace(self.points[-1], point))
        try:
            cloth_strokes.pattern_paths(self.base, self.preview, self.world_to_local)
            self.message = ''
        except editing.EditError as error:
            self.message = str(error)
        shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        self.batches = [batch_for_shader(shader, 'LINE_STRIP', {'pos': path.world.astype(np.float32)}) for path in self.preview]
        context.workspace.status_text_set((self.message + '    ' if self.message else '') + _STATUS)
        state.redraw(context)

    def modal(self, context, event):
        if self.finished:
            return {'CANCELLED'}
        root = context.scene.objects.get(self.root)
        changed_view = context.area != self.area or context.region_data is None or context.region_data.perspective_matrix != self.matrix
        shown = cloth_view.view(context, root) if root is not None and not changed_view else None
        if (changed_view or shown is None or shown.version != self.version or root[store.PROPERTY] != self.saved
                or simulate.running()):
            self.report({'INFO'}, 'The cloth or view changed. Draw the line again')
            return self.finish(context)
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            return self.finish(context)
        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'NDOF_MOTION'}:
            self.finish(context)
            return {'CANCELLED', 'PASS_THROUGH'}
        if event.type == 'MOUSEMOVE':
            self.update(context, self.pointer(event))
        elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            point = self.pointer(event)
            cloth_strokes.join(self.paths, self.projection.trace(self.points[-1], point))
            self.points.append(point)
            self.update(context, point)
        elif event.type == 'BACK_SPACE' and event.value == 'PRESS':
            if len(self.points) > 1:
                self.points.pop()
                self.paths = []
                for a, b in zip(self.points, self.points[1:]):
                    cloth_strokes.join(self.paths, self.projection.trace(a, b))
            self.update(context, self.pointer(event))
        elif event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            garment = copy.deepcopy(self.base)
            try:
                plans = cloth_strokes.pattern_paths(garment, self.paths, self.world_to_local)
                chosen = []
                for pid, places in plans:
                    line = cloth_strokes.add_line(garment, pid, places)
                    chosen.append(line)
                    piece = garment.piece(pid)
                    link = editing.linked_partner(garment, piece)
                    if link:
                        chosen.append(editing._partner_ids(link[0], piece)[line])
                    if piece.symmetry is not None:
                        chosen.append(piece.symmetry[line])
                store.save(root, garment)
            except (ValueError, KeyError) as error:
                self.message = str(error)
                self.report({'WARNING'}, self.message)
                context.workspace.status_text_set(self.message + '    Backspace: last point    Esc: cancel')
                state.redraw(context)
                return {'RUNNING_MODAL'}
            context.scene.designblender.garment = root
            state.garment(context)
            state.selection.clear()
            state.selection.update(chosen)
            select_tools._forget()
            self.finish(context)
            return {'FINISHED'}
        return {'RUNNING_MODAL'}

    def draw_preview(self):
        context = bpy.context
        if context.area != self.area or context.region != self.region or not self.batches:
            return
        shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        depth, mask, blend = gpu.state.depth_test_get(), gpu.state.depth_mask_get(), gpu.state.blend_get()
        try:
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(False)
            gpu.state.blend_set('ALPHA')
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(select_tools._nearer(context, .0015))
                shader.bind()
                shader.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
                shader.uniform_float('lineWidth', 3 * context.preferences.system.ui_scale)
                shader.uniform_float('color', (1, .25, .15, 1) if self.message else (.2, .85, 1, 1))
                for batch in self.batches:
                    batch.draw(shader)
        finally:
            gpu.state.depth_test_set(depth)
            gpu.state.depth_mask_set(mask)
            gpu.state.blend_set(blend)

    def finish(self, context):
        global _active
        if not self.finished:
            bpy.types.SpaceView3D.draw_handler_remove(self.handler, 'WINDOW')
            self.finished = True
        _active = None
        context.workspace.status_text_set(None)
        state.redraw(context)
        return {'CANCELLED'}

    def cancel(self, context):
        self.finish(context)


class DrawClothTool(WorkSpaceTool):
    bl_idname = 'designblender.draw_cloth_tool'
    bl_label = 'Draw on Cloth'
    bl_description = 'Click points on the cloth, then Enter to make internal lines. Esc cancels'
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.curve.draw'
    bl_keymap = (('designblender.draw_cloth', {'type': 'LEFTMOUSE', 'value': 'PRESS'}, None),)

    def draw_settings(context, layout, tool):
        layout.label(text=_STATUS)


@persistent
def _cancel(*_):
    if _active is not None:
        _active.finish(bpy.context)


_HANDLERS = (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre)


def register():
    bpy.utils.register_class(DESIGNBLENDER_OT_draw_cloth)
    bpy.utils.register_tool(DrawClothTool, after={select_tools.SelectTool.bl_idname})
    for handlers in _HANDLERS:
        handlers.append(_cancel)


def unregister():
    _cancel()
    for handlers in _HANDLERS:
        handlers.remove(_cancel)
    bpy.utils.unregister_tool(DrawClothTool)
    bpy.utils.unregister_class(DESIGNBLENDER_OT_draw_cloth)
