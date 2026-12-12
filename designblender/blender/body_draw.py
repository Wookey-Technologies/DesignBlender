# SPDX-License-Identifier: Apache-2.0
"""Draw and edit garment lines on the visible body, then make sewn pieces."""

from copy import deepcopy

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty
from bpy.types import Operator, Panel, WorkSpaceTool

from ..core import body_lines, body_pattern, document, editing, meshing, surface_pattern
from . import body_line_view as view, body_lines as store, shape_object, simulate, state
from . import store as garments
from .surface_pattern import fitted_mesh, pattern_summary

_draw = None


def editable(context):
    return context.mode == 'OBJECT' and not simulate.running()


class DESIGNBLENDER_OT_draw_on_body(Operator):
    bl_idname = 'designblender.draw_on_body'
    bl_label = 'Draw on Body'
    bl_description = 'Click smooth garment lines on the visible body; choose the regions to make into cloth'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return editable(context) and context.object is not None and context.object.type == 'MESH'

    def execute(self, context):
        try:
            obj = store.find(context.object) or store.create(context, context.object)
            context.scene.designblender_lines = obj
            bpy.ops.wm.tool_set_by_id(name=DrawBodyTool.bl_idname)
            state.redraw(context)
            return {'FINISHED'}
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class _LinesTool:
    @classmethod
    def poll(cls, context):
        return editable(context) and store.current(context) is not None

    def begin(self, context):
        self.obj = store.current(context)
        self.drawing = store.load(self.obj)
        self.surface = store.surface(context, self.obj[store.BODY])
        self.plane = store.plane(self.obj)
        self.mirror = bool(self.obj[store.MIRROR])

    def show(self, context):
        view.preview = self.obj, self.drawing
        state.redraw(context)

    def end(self, context, save):
        if save:
            body_lines.clean(self.drawing)
            store.save(self.obj, self.drawing)
        view.preview = None
        context.workspace.status_text_set(None)
        state.redraw(context)
        return {'FINISHED'} if save else {'CANCELLED'}


class DESIGNBLENDER_OT_body_line(_LinesTool, Operator):
    bl_idname = 'designblender.body_line'
    bl_label = 'Draw Body Line'
    bl_options = {'UNDO'}

    def point(self, context, event):
        before = deepcopy(self.drawing)
        at, name = view.target(context, self.obj, self.drawing, event)
        if at is None:
            return
        if self.line.points:
            last = body_lines.spots(self.drawing, self.surface, self.plane)[self.line.points[-1]]
            if np.linalg.norm(at[1] - last[1]) < self.surface.size * 1e-7:
                self.drawing = before
                self.line = self.drawing.lines[self.line_id]
                return
        if name is None:
            middle = self.mirror and not event.ctrl and abs(self.plane.height(at[1])) < self.surface.size * .005
            name = body_lines.add_point(self.drawing, self.surface, at, self.plane, middle, event.shift)
        if self.line.points and name == self.line.points[0] and len(self.line.points) >= 3:
            self.line.closed = True
            return self.end(context, True)
        if name not in self.line.points:
            self.steps.append(before)
            self.line.points.append(name)
        else:
            self.drawing = before
            self.line = self.drawing.lines[self.line_id]
        self.show(context)

    def invoke(self, context, event):
        self.begin(context)
        self.line = body_lines.Line([], mirror=self.mirror)
        self.line_id = self.drawing.new_id()
        self.drawing.lines[self.line_id] = self.line
        self.steps = []
        self.point(context, event)
        if not self.line.points:
            return self.end(context, False)
        context.workspace.status_text_set('Click: add point    First point: close    Enter: finish line    Shift: corner    Ctrl: no snapping    Backspace: undo point    Esc: cancel')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        try:
            if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
                return self.end(context, False)
            if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
                if len(self.line.points) >= 2:
                    body_lines.clean(self.drawing)
                    return self.end(context, True)
                return self.end(context, False)
            if (event.type == 'BACK_SPACE' or event.type == 'Z' and (event.ctrl or event.oskey)) and event.value == 'PRESS':
                self.drawing = self.steps.pop()
                self.line = self.drawing.lines[self.line_id]
                if not self.line.points:
                    return self.end(context, False)
                self.show(context)
                return {'RUNNING_MODAL'}
            if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                return self.point(context, event) or {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        except ValueError as error:
            self.report({'WARNING'}, str(error))
            return self.end(context, False)


class DESIGNBLENDER_OT_edit_body_line(_LinesTool, Operator):
    bl_idname = 'designblender.edit_body_line'
    bl_label = 'Edit Body Lines'
    bl_options = {'UNDO'}

    def invoke(self, context, event):
        self.begin(context)
        try:
            _, self.point_id = view.target(context, self.obj, self.drawing, event)
        except ValueError as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        if self.point_id is None:
            return {'CANCELLED'}
        if event.alt:
            body_lines.remove_point(self.drawing, self.point_id)
            return self.end(context, True)
        if event.shift:
            point = self.drawing.points[self.point_id.lstrip(body_lines.IMAGE)]
            point.corner = not point.corner
            return self.end(context, True)
        self.show(context)
        context.workspace.status_text_set('Drag: move point on body    Esc: cancel')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if (event.type in {'ESC', 'RIGHTMOUSE'} or event.type == 'Z' and (event.ctrl or event.oskey)) and event.value == 'PRESS':
            return self.end(context, False)
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            return self.end(context, True)
        if event.type == 'MOUSEMOVE':
            at = view.hit(context, self.obj, event)
            if at is not None:
                point = self.drawing.points[self.point_id.lstrip(body_lines.IMAGE)]
                if self.point_id.startswith(body_lines.IMAGE):
                    at = body_lines.image(self.surface, at, self.plane)
                if point.middle:
                    at = body_lines.on_plane(self.surface, at, self.plane)
                point.place = body_lines.place(self.surface, at)
                self.show(context)
        return {'RUNNING_MODAL'}


class DESIGNBLENDER_OT_choose_body_cloth(_LinesTool, Operator):
    bl_idname = 'designblender.choose_body_cloth'
    bl_label = 'Choose Cloth'
    bl_options = {'UNDO'}

    def invoke(self, context, event):
        self.begin(context)
        try:
            at = view.hit(context, self.obj, event)
            if at is None:
                return {'CANCELLED'}
            found = store.found(context, self.obj)
            if found.error:
                raise ValueError(found.error)
            if found.regions is None:
                raise ValueError('Draw lines around a region first')
            body_pattern.toggle(self.surface, self.drawing, self.plane, found.regions, at, self.mirror)
            return self.end(context, True)
        except ValueError as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}


class DESIGNBLENDER_OT_body_mirror_plane(_LinesTool, Operator):
    bl_idname = 'designblender.body_mirror_plane'
    bl_label = 'Adjust Mirror Plane'
    bl_description = 'Select the lines object; use G to move or R to turn its visible mirror plane'
    bl_options = {'UNDO'}

    def execute(self, context):
        obj = store.current(context)
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        bpy.ops.wm.tool_set_by_id(name='builtin.transform')
        return {'FINISHED'}


class DESIGNBLENDER_OT_body_make_pattern(_LinesTool, Operator):
    bl_idname = 'designblender.body_make_pattern'
    bl_label = 'Make Pattern'
    bl_description = 'Cut a private copy of the body and sew lines with chosen cloth on both sides'
    bl_options = {'REGISTER', 'UNDO'}

    ease: FloatProperty(name='Ease (mm)', default=15, min=0, soft_max=100,
                        description='Room around the body, in millimeters')
    max_stretch: FloatProperty(name='Max Stretch (%)', default=10, min=.01, max=50,
                               description='Divide curved cloth again when flattening needs more stretch')
    new_garment: BoolProperty(name='Start New Garment', default=True)

    def execute(self, context):
        self.begin(context)
        root = None if self.new_garment else state.root(context)
        try:
            if not self.new_garment and root is None:
                raise ValueError('Choose a current garment first, or enable Start New Garment')
            if root is not None:
                shape_object.check_transform(root)
                cloth = shape_object.find(root)
                if cloth is not None and cloth.mode != 'OBJECT':
                    raise ValueError("Leave the garment's Edit Mode before adding pieces")
                linear = np.asarray(root.matrix_world)[:3, :3]
                if not np.allclose(linear.T @ linear, np.eye(3), atol=1e-5) or np.linalg.det(linear) < 0:
                    raise ValueError("Apply the garment's scale before adding pieces")
            garment = document.new_garment(self.obj[store.BODY].name + ' garment') if root is None else garments.load(root)
            margin = max(f.thickness for f in garment.fabrics) / 2 + .001
            result = body_pattern.make(self.surface, self.drawing, self.plane, store.cdt,
                                       self.ease / 1000 + margin, self.max_stretch / 100)
            if root is None:
                garment.particle_distance = max(.006, self.surface.size / 250)
            frame = None if root is None else np.asarray(root.matrix_world.inverted())
            previous_seams = len(garment.seams)
            shape = body_pattern.add_to_garment(garment, result, self.obj[store.BODY].name, frame)
            garment = document.loads(document.dumps(garment))
            mesh, positions = fitted_mesh(root, garment, shape, self.surface.vertices, self.surface.triangles, margin)
            created = root is None
            before = None if created else root[garments.PROPERTY]
            if created:
                root = garments.create(context, garment)
            else:
                garments.save(root, garment)
            try:
                shape_object.show(root, mesh, positions)
            except Exception:
                if created:
                    shape_object.clear(root)
                    bpy.data.objects.remove(root, do_unlink=True)
                else:
                    root[garments.PROPERTY] = before
                raise
            context.scene.designblender.garment = root
            context.scene.designblender.body = self.obj[store.BODY]
            state.selection.clear()
            state.selection.update(shape.pieces)
            state.redraw(context)
            summary = pattern_summary(len(shape.pieces), len(garment.seams) - previous_seams)
            self.report({'INFO'}, f'{summary}. Stretch {result.worst_stretch * 100:.2f}%')
            return {'FINISHED'}
        except (ValueError, document.DocumentError, editing.EditError, meshing.MeshError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class DrawBodyTool(WorkSpaceTool):
    bl_idname = 'designblender.draw_body_tool'
    bl_label = 'Draw Body Lines'
    bl_description = 'Click points on the body. Enter finishes a line; click its first point to close it; Esc cancels'
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.curve.draw'
    bl_keymap = (('designblender.body_line', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True}, {}),)


class EditBodyTool(WorkSpaceTool):
    bl_idname = 'designblender.edit_body_tool'
    bl_label = 'Edit Body Lines'
    bl_description = 'Drag points; click a curve to add a point; Alt-click removes a point; Shift-click makes a corner'
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.transform.translate'
    bl_keymap = (('designblender.edit_body_line', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True}, {}),)


class ChooseClothTool(WorkSpaceTool):
    bl_idname = 'designblender.choose_body_tool'
    bl_label = 'Choose Cloth'
    bl_description = 'Click regions between the lines to include or leave out of the garment'
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.generic.select'
    bl_keymap = (('designblender.choose_body_cloth', {'type': 'LEFTMOUSE', 'value': 'PRESS'}, {}),)


class DESIGNBLENDER_PT_body_lines(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DesignBlender'
    bl_label = 'Draw on Body'
    bl_order = 100
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def draw(self, context):
        layout = self.layout
        layout.enabled = not simulate.running()
        layout.operator('designblender.draw_on_body', icon='GREASEPENCIL')
        obj = store.current(context)
        if obj is None:
            layout.label(text='Select a body mesh to start')
            return
        layout.label(text=obj[store.BODY].name)
        for tool in (DrawBodyTool, EditBodyTool, ChooseClothTool):
            layout.operator('wm.tool_set_by_id', text=tool.bl_label).name = tool.bl_idname
        layout.prop(obj, '["designblender_mirror"]', text='Mirror New Lines')
        if obj[store.MIRROR]:
            layout.operator('designblender.body_mirror_plane')
        layout.operator('designblender.body_make_pattern', icon='UV')
        layout.label(text='Enter: finish line   Esc: cancel')


_CLASSES = (DESIGNBLENDER_OT_draw_on_body, DESIGNBLENDER_OT_body_line, DESIGNBLENDER_OT_edit_body_line,
            DESIGNBLENDER_OT_choose_body_cloth, DESIGNBLENDER_OT_body_mirror_plane,
            DESIGNBLENDER_OT_body_make_pattern, DESIGNBLENDER_PT_body_lines)
_TOOLS = (DrawBodyTool, EditBodyTool, ChooseClothTool)


def register():
    global _draw
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    for tool in _TOOLS:
        bpy.utils.register_tool(tool, separator=True)
    _draw = bpy.types.SpaceView3D.draw_handler_add(view.draw, (), 'WINDOW', 'POST_VIEW')


def unregister():
    view.preview = None
    bpy.types.SpaceView3D.draw_handler_remove(_draw, 'WINDOW')
    for tool in reversed(_TOOLS):
        bpy.utils.unregister_tool(tool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
