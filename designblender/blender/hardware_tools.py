# SPDX-License-Identifier: Apache-2.0
"""Place and edit hardware on the cloth or on the pattern."""
import copy
import math

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool
from mathutils.bvhtree import BVHTree

from ..core import buttons, editing, hardware, sizes
from . import cloth_drag, edit_tools, fabric_panels, hardware_mesh, pattern_editor, sansar_choices, state, store, surface_parts
from .pattern_tool import MouseTool

_draw_handle = None


def selected(garment):
    return next(((p, x) for p in garment.pieces for x in p.hardware if x.id in state.selection), None) if garment else None


def _link_source(operator, context, garment, source, item=None):
    root = state.root(context)
    previous = hardware_mesh.mesh_for(root, item) if item else None
    key = hardware_mesh.link_source(root, garment, source, previous=previous)
    if any(m.show_render for m in source.modifiers):
        operator.report({'INFO'}, 'Hardware includes rendered modifiers. After editing the source, choose Use Mesh for Selected')
    elif (previous and previous.get('hardware_source') == source
          and hardware_mesh.export_settings(previous) != hardware_mesh.export_settings(source.data)):
        operator.report({'WARNING'}, 'This part now uses the live mesh. Check Light Mesh and Triangle Target.')
    return key


def _property(field, scale=1, **options):
    def display(item):
        return (item.position['xy'.index(field)] if field in ('x', 'y') else getattr(item, field))*scale

    def get(self):
        chosen = selected(state.garment(bpy.context))
        return display(chosen[1]) if chosen else options.get('default', 0)

    def set(self, value):
        context = bpy.context
        chosen = selected(state.garment(context))
        if chosen is None:
            return
        item_id = chosen[1].id
        def mutate(g):
            if field in ('x', 'y'):
                pos = list(hardware.find(g, item_id)[1].position)
                pos['xy'.index(field)] = value/scale
                values = {'position': pos}
            else:
                values = {field: value/scale}
            hardware.set_part(g, item_id, **values)
        fabric_panels._edit_field(context, ('hardware', item_id, field), display(chosen[1]), value,
                                 lambda g: [display(hardware.find(g, item_id)[1])], mutate)
    return FloatProperty(get=get, set=set, **options)


class HardwareSettings(PropertyGroup):
    source: PointerProperty(name='Mesh', type=bpy.types.Object, poll=lambda self, obj: obj.type == 'MESH' and not obj.get(hardware_mesh.MARK))
    copies: IntProperty(name='Copies', default=5, min=1, max=10000)
    offset: FloatProperty(name='Offset (mm)', default=0, precision=2)
    x: _property('x', 1000, name='X (mm)', precision=2)
    y: _property('y', 1000, name='Y (mm)', precision=2)
    rotation: _property('rotation', 180/math.pi, name='Rotation (°)', precision=2)
    lift: _property('lift', 1000, name='Lift (mm)', min=0, precision=3)
    weight: _property('weight', name='Weight (g)', min=0, precision=3,
                      description='Weight carried by the cloth; zero adds none')


def cloth_point(context, event):
    """A piece and its flat coordinate under the displayed cloth or pattern."""
    garment = state.garment(context)
    if garment is None:
        return None
    region = next(r for r in context.area.regions if r.type == 'WINDOW')
    if any(r.type != 'WINDOW' and r.x <= event.mouse_x < r.x+r.width
           and r.y <= event.mouse_y < r.y+r.height for r in context.area.regions):
        return None
    if pattern_editor.is_pattern_editor(context):
        table = pattern_editor.to_table(region, event.mouse_x-region.x, event.mouse_y-region.y)
        for piece in reversed(garment.pieces):
            local = editing.to_local(piece, table)
            if buttons.on_cloth(piece, local):
                return piece.id, np.array(local), 'front'
        return None
    source = surface_parts._source(state.root(context))
    if source is None or not source.visible_get():
        return None
    surface = surface_parts._surface(source, context.evaluated_depsgraph_get(), both=True)
    if surface is None or not len(surface[1]):
        return None
    pieces, own, rest, solid = surface
    front_count = len(own)
    if surface.back is not None:
        own = np.concatenate((own, surface.back[0]))
        rest = np.concatenate((rest, surface.back[1]))
        solid = np.concatenate((solid, surface.back[2]))
    vertices = solid.reshape(-1, 3)
    triangles = np.arange(len(vertices)).reshape(-1, 3)
    tree = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    origin, direction = cloth_drag.ray(region, context.region_data, event.mouse_x, event.mouse_y)
    point, _, index, _ = tree.ray_cast(origin, direction)
    if point is None:
        return None
    a, b, c = solid[index]
    uv = np.linalg.lstsq(np.column_stack((b-a, c-a)), np.array(point)-a, rcond=None)[0]
    flat = np.array([1-uv.sum(), *uv]) @ rest[index]
    back = index >= front_count or np.dot(np.cross(b-a, c-a), direction) > 0
    return pieces[own[index]], flat, 'back' if back else 'front'


def _pick(context, hit):
    if hit is None:
        return None
    piece = state.garment(context).piece(hit[0])
    reach = pattern_editor.snap_distance(context) if pattern_editor.is_pattern_editor(context) else .02*max(np.ptp(list(piece.points.values()), axis=0))
    candidates = [(np.linalg.norm(np.array(x.position)-hit[1]), x.id) for x in piece.hardware]
    return min(candidates)[1] if candidates and min(candidates)[0] <= reach*2 else None


class DESIGNBLENDER_OT_hardware_mouse(MouseTool, Operator):
    bl_idname = 'designblender.hardware_mouse'
    bl_label = 'Place Hardware'
    bl_options = {'UNDO'}
    action: EnumProperty(items=[(s, s.title(), '') for s in ('PLACE', 'MOVE', 'ROTATE', 'SCALE', 'ROW', 'DELETE')])

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None and (context.area.type == 'VIEW_3D' or pattern_editor.is_pattern_editor(context))

    def invoke(self, context, event):
        self.base = store.load(state.root(context))
        self.work, self.start, self.first, self.item_id = None, None, None, None
        self.values = None
        self.original_selection = set(state.selection)
        settings = context.scene.designblender_hardware
        self.source = settings.source or context.active_object
        if self.action == 'PLACE' and (self.source is None or self.source.type != 'MESH' or self.source.parent == state.root(context)):
            self.report({'WARNING'}, 'Choose the mesh object to use as hardware')
            return {'CANCELLED'}
        if self.action in ('ROW', 'ROTATE', 'SCALE'):
            chosen = selected(self.base)
            if chosen is None:
                self.report({'WARNING'}, 'Select hardware first')
                return {'CANCELLED'}
            self.item_id = chosen[1].id
        context.workspace.status_text_set('Click cloth: place    Drag: move    Shift drag: turn    Ctrl drag: scale    Esc: cancel' if self.action != 'ROW'
                                          else 'Pick the start and end of the hardware row    Esc: cancel')
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            self._press(context, event)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _press(self, context, event):
        hit = cloth_point(context, event)
        if hit is None:
            return
        if self.action == 'ROW':
            piece, _ = hardware.find(self.base, self.item_id)
            if piece.id != hit[0]:
                self.report({'WARNING'}, 'Pick both positions on the hardware’s piece')
                return
            if self.first is None:
                self.first = hit[1]
            else:
                self.work = copy.deepcopy(self.base)
                settings = context.scene.designblender_hardware
                hardware.copy_along(self.work, self.item_id, settings.copies, self.first, hit[1], offset=settings.offset/1000)
            return
        if self.action == 'PLACE':
            self.start = hit
            return
        if self.action in ('MOVE', 'DELETE'):
            self.item_id = _pick(context, hit)
        if self.item_id is None:
            return
        self.start = hit
        self.mode = 'ROTATE' if event.shift else 'SCALE' if event.ctrl else self.action
        state.selection.clear(); state.selection.add(self.item_id)

    def modal(self, context, event):
        if self.navigating(event):
            return {'PASS_THROUGH'}
        try:
            if event.type in ('ESC', 'RIGHTMOUSE') and event.value == 'PRESS':
                state.selection.clear(); state.selection.update(self.original_selection)
                surface_parts.refresh(state.root(context), self.base)
                return self.cancelled(context)
            if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                self._press(context, event)
            if event.type == 'MOUSEMOVE' and self.start and self.item_id and self.action not in ('PLACE', 'DELETE'):
                hit = cloth_point(context, event)
                piece, original = hardware.find(self.base, self.item_id)
                if hit and hit[0] == piece.id:
                    start, pointer = self.start[1], hit[1]
                    if self.mode == 'MOVE':
                        values = {'position': editing._vec(np.array(original.position)+pointer-start)}
                    elif self.mode == 'ROTATE':
                        a, b = start-original.position, pointer-original.position
                        values = {'rotation': original.rotation+math.atan2(b[1], b[0])-math.atan2(a[1], a[0])}
                    else:
                        distance = np.linalg.norm(start-original.position)
                        if distance < 1e-12:
                            return {'RUNNING_MODAL'}
                        factor = float(max(np.linalg.norm(pointer-original.position)/distance, 1e-6))
                        values = {'scale': tuple(v*factor for v in original.scale)}
                    self.work = copy.deepcopy(self.base)
                    with sizes.preview():
                        hardware.set_part(self.work, self.item_id, **values)
                    self.values = values
                    state.set_preview(self.work)
                    surface_parts.refresh(state.root(context), self.work)
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                if self.action == 'DELETE' and self.item_id:
                    self.work = copy.deepcopy(self.base)
                    hardware.delete(self.work, [self.item_id])
                    state.selection.discard(self.item_id)
                if self.action == 'PLACE' and self.start:
                    self.work = copy.deepcopy(self.base)
                    key = _link_source(self, context, self.work, self.source)
                    item = hardware.add(self.work, self.start[0], key, editing._vec(self.start[1]), self.source.name,
                                        scale=tuple(self.source.scale), side=self.start[2])
                    state.selection.clear(); state.selection.add(item.id)
                if self.work:
                    if self.values is not None:
                        self.work = copy.deepcopy(self.base)
                        hardware.set_part(self.work, self.item_id, **self.values)
                    store.save(state.root(context), self.work)
                    return self.finish(context)
                if self.action != 'ROW' and self.start:
                    return self.cancelled(context)
            state.redraw(context)
            return {'RUNNING_MODAL'}
        except editing.EditError as error:
            self.report({'WARNING'}, str(error))
            self.work = None
            return {'RUNNING_MODAL'}

    def cancel(self, context):
        root = state.root(context)
        if root:
            surface_parts.refresh(root, store.load(root))
        super().cancel(context)


class DESIGNBLENDER_OT_hardware_command(Operator):
    bl_idname = 'designblender.hardware_command'
    bl_label = 'Edit Hardware'
    bl_options = {'REGISTER', 'UNDO'}
    action: EnumProperty(items=[(s, s.title(), '') for s in ('SELECT', 'DELETE', 'DUPLICATE', 'FLIP', 'GROW', 'SHRINK', 'ROW', 'REPLACE')])
    item_id: StringProperty()

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def execute(self, context):
        g = store.load(state.root(context))
        chosen = hardware.find(g, self.item_id) if self.item_id else selected(g)
        if chosen is None:
            self.report({'WARNING'}, 'Select hardware first')
            return {'CANCELLED'}
        piece, item = chosen
        if self.action == 'SELECT':
            state.selection.difference_update(x.id for p in g.pieces for x in p.hardware)
            state.selection.add(item.id)
            state.redraw(context)
            return {'CANCELLED'}
        try:
            if self.action == 'REPLACE':
                source = context.scene.designblender_hardware.source
                if source is None:
                    self.report({'WARNING'}, 'Choose the mesh object to use as hardware')
                    return {'CANCELLED'}
                key = _link_source(self, context, g, source, item)
                hardware.set_part(g, item.id, mesh=key)
            elif self.action == 'DELETE':
                hardware.delete(g, [item.id])
                state.selection.discard(item.id)
            elif self.action == 'DUPLICATE':
                other = hardware.duplicate(g, item.id, hardware_mesh.part_width(state.root(context), item))
                state.selection.clear(); state.selection.add(other.id)
            elif self.action == 'FLIP':
                hardware.set_part(g, item.id, side='back' if item.side == 'front' else 'front')
            elif self.action in ('GROW', 'SHRINK'):
                factor = 1.1 if self.action == 'GROW' else 1/1.1
                hardware.set_part(g, item.id, scale=tuple(v*factor for v in item.scale))
            elif self.action == 'ROW':
                paths = {e.id for e in piece.outline} | {line.id for line in piece.lines}
                paths &= state.selection
                if len(paths) != 1:
                    self.report({'WARNING'}, 'Select one outline edge or internal line with the hardware')
                    return {'CANCELLED'}
                settings = context.scene.designblender_hardware
                hardware.copy_along(g, item.id, settings.copies, path_id=paths.pop(), offset=settings.offset/1000)
            store.save(state.root(context), g)
        except editing.EditError as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        state.redraw(context)
        return {'FINISHED'}


class HardwareTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = 'designblender.hardware_tool'
    bl_label = 'Hardware'
    bl_description = 'Drag hardware to move it; Shift drag turns it; Ctrl drag scales it'
    bl_icon = 'ops.mesh.primitive_torus_add_gizmo'
    bl_keymap = (
        ('designblender.hardware_mouse', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True}, {'properties': [('action', 'MOVE')]}),
        ('designblender.hardware_command', {'type': 'DEL', 'value': 'PRESS'}, {'properties': [('action', 'DELETE')]}),
        ('designblender.hardware_command', {'type': 'D', 'value': 'PRESS', 'shift': True}, {'properties': [('action', 'DUPLICATE')]}),
    )


class _HardwarePanel:
    bl_region_type = 'UI'
    bl_label = 'Hardware'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        if state.root(context) is None:
            return False
        if context.area.type == 'VIEW_3D':
            return True
        if not pattern_editor.is_pattern_editor(context):
            return False
        tool = context.workspace.tools.from_space_node()
        return any(p.hardware for p in state.garment(context).pieces) or (tool is not None and tool.idname == HardwareTool.bl_idname)

    def draw(self, context):
        layout, settings = self.layout, context.scene.designblender_hardware
        layout.prop(settings, 'source')
        layout.operator('designblender.hardware_mouse', text='Place on Cloth').action = 'PLACE'
        if pattern_editor.is_pattern_editor(context):
            layout.operator('wm.tool_set_by_id', text='Select Hardware').name = HardwareTool.bl_idname
        else:
            layout.operator('designblender.hardware_mouse', text='Select / Move').action = 'MOVE'
        g = state.garment(context)
        for piece in g.pieces:
            for item in piece.hardware:
                op = layout.operator('designblender.hardware_command', text=f'{piece.name}: {item.name}', depress=item.id in state.selection)
                op.action, op.item_id = 'SELECT', item.id
                if hardware_mesh.mesh_for(state.root(context), item) is None:
                    layout.label(text='Missing mesh; hardware is skipped', icon='INFO')
        chosen = selected(g)
        if chosen is None:
            return
        layout.operator('designblender.hardware_command', text='Use Mesh for Selected').action = 'REPLACE'
        for field in ('x', 'y', 'rotation', 'lift', 'weight'):
            layout.prop(settings, field)
        sansar_choices.draw(layout, context, 'HARDWARE')
        item = chosen[1]
        root = state.root(context)
        mesh = hardware_mesh.mesh_for(root, item)
        if mesh and not sansar_choices.baked(root, item):
            layout.label(text='Light Mesh · all copies of ' + mesh.name)
            layout.prop(mesh, 'designblender_light_mesh', text='')
            light = mesh.designblender_light_mesh
            if not light or not light.polygons:
                if light:
                    layout.label(text='Light Mesh has no faces', icon='ERROR')
                layout.prop(mesh, 'designblender_part_target')
                if not mesh.designblender_part_target:
                    layout.label(text='0 sets detail by size')
        layout.label(text='Shift drag: turn   Ctrl drag: scale')
        row = layout.row(align=True)
        for action, label in (('GROW', 'Larger'), ('SHRINK', 'Smaller'), ('FLIP', 'Flip Side')):
            row.operator('designblender.hardware_command', text=label).action = action
        row = layout.row(align=True)
        for action in ('ROTATE', 'SCALE'):
            row.operator('designblender.hardware_mouse', text=action.title()).action = action
        row = layout.row(align=True)
        for action in ('DUPLICATE', 'DELETE'):
            row.operator('designblender.hardware_command', text=action.title()).action = action
        layout.prop(settings, 'copies'); layout.prop(settings, 'offset')
        layout.operator('designblender.hardware_mouse', text='Row Between Two Picks').action = 'ROW'
        layout.operator('designblender.hardware_command', text='Row Along Selected Edge / Line').action = 'ROW'


class DESIGNBLENDER_PT_hardware(_HardwarePanel, Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_category = 'Pattern'
    bl_order = 1350


class DESIGNBLENDER_PT_hardware_3d(_HardwarePanel, Panel):
    bl_space_type = 'VIEW_3D'
    bl_category = 'DesignBlender'
    bl_order = 110


def drawing(garment, region):
    result = pattern_editor.Drawing()
    radius = abs(pattern_editor.pixel_size(region))*9
    for piece in garment.pieces:
        for item in piece.hardware:
            chosen = item.id in state.selection
            color = (1, .65, .15, 1) if chosen else (.65, .85, 1, 1)
            shape = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])*radius
            path = shape @ editing._rotation(item.rotation).T + item.position
            result.lines.append((editing.to_table(piece, path), 2, color))
            result.points.append((editing.to_table(piece, item.position)[None], 5, color))
    return result


def _draw():
    context = bpy.context
    if pattern_editor.is_pattern_editor(context):
        garment = state.garment(context)
        if garment and any(p.hardware for p in garment.pieces):
            pattern_editor._draw_batches(context, pattern_editor._batches(drawing(garment, context.region)))


_CLASSES = (HardwareSettings, DESIGNBLENDER_OT_hardware_mouse, DESIGNBLENDER_OT_hardware_command,
            DESIGNBLENDER_PT_hardware, DESIGNBLENDER_PT_hardware_3d)


def register():
    global _draw_handle
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_hardware = PointerProperty(type=HardwareSettings)
    bpy.utils.register_tool(HardwareTool, separator=True)
    _draw_handle = bpy.types.SpaceNodeEditor.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')


def unregister():
    bpy.types.SpaceNodeEditor.draw_handler_remove(_draw_handle, 'WINDOW')
    bpy.utils.unregister_tool(HardwareTool)
    del bpy.types.Scene.designblender_hardware
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
