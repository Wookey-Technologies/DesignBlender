# SPDX-License-Identifier: Apache-2.0
"""Add, move and remove cloth pins without interrupting a drape."""

import copy

import bpy
import numpy as np
from bpy.props import EnumProperty
from bpy.types import Operator, Panel, WorkSpaceTool
from mathutils import Vector, geometry

from ..core import pins
from ..solver.point_holds import pin_holds
from . import cloth_drag, pin_view, shape_object, simulate, state, store

selected = None
_keymaps = []
_draw = None


def selection(context):
    root = state.root(context)
    return selected[1] if root is not None and selected is not None and selected[0] == root.name else None


def select(context, pin_id):
    global selected
    selected = state.root(context).name, pin_id


def live(context):
    operator = simulate._operator
    root = state.root(context)
    return operator if operator is not None and root is not None and root.name == operator.root else None


def display(context):
    operator = live(context)
    if operator:
        return operator.garment, operator.drag.mesh, operator.drag.positions
    return store.load(state.root(context)), None, None


def save(context, garment, changed=None, undo=None):
    root = state.root(context)
    operator = live(context)
    if operator:
        holds, _ = pin_holds(garment, operator.drag.mesh, operator.drag.positions,
                             shape_object.world_matrix(root))
        previous = {p.id: p for p in operator.data.pins}
        operator.data.pins = [previous[p.id] if p.id in previous and p.id != changed else p for p in holds]
        operator.garment = garment
        operator.pins_changed = True
        operator.runner.set_pins(operator.data.pins)
    else:
        store.save(root, garment, undo)
    state.redraw(context)


def add_drag(context, drag):
    garment = copy.deepcopy(display(context)[0])
    root = state.root(context)
    target = shape_object.world_matrix(root).inverted() @ Vector(drag.target)
    pin = pins.add(garment, drag.piece, tuple(drag.pattern), radius=.02, target=tuple(target))
    select(context, pin.id)
    save(context, garment, pin.id)


class DESIGNBLENDER_OT_add_pin(Operator):
    """Pin the cloth under the pointer. Drag the mark to move it; Alt-click removes it"""
    bl_idname = 'designblender.add_pin'
    bl_label = 'Add Pin'

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None and context.mode == 'OBJECT' and not simulate.running()

    def invoke(self, context, event):
        root = state.root(context)
        found = pin_view.pick(context, event)
        if found is None:
            return {'CANCELLED', 'PASS_THROUGH'}
        piece, position = found
        garment = store.load(root)
        pin = pins.add(garment, piece, position)
        select(context, pin.id)
        save(context, garment, pin.id, 'Add pin')
        return {'FINISHED'}


class DESIGNBLENDER_OT_move_pin(Operator):
    """Drag a pin to move its held place. Alt-click to remove it"""
    bl_idname = 'designblender.move_pin'
    bl_label = 'Move Pin'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return (state.root(context) is not None and context.mode == 'OBJECT'
                and not (simulate._operator and simulate._operator.drag.held))

    def invoke(self, context, event):
        view = cloth_drag.view_at(context, event.mouse_x, event.mouse_y)
        if view is None:
            return {'CANCELLED', 'PASS_THROUGH'}
        self.area, self.region, self.view = view
        garment, mesh, positions = display(context)
        with context.temp_override(area=self.area, region=self.region):
            marks = pin_view.markers(context, garment, mesh, positions)
        pointer = np.array((event.mouse_x-self.region.x, event.mouse_y-self.region.y))
        found = [(np.linalg.norm(screen-pointer), pin, point) for pin, point, screen in marks]
        if not found or min(row[0] for row in found) > 14:
            return {'CANCELLED', 'PASS_THROUGH'}
        _, pin, point = min(found, key=lambda row: row[0])
        self.pin_id = pin.id
        select(context, pin.id)
        if event.alt:
            pins.delete(garment, [pin.id])
            save(context, garment, undo=None if live(context) else 'Remove pin')
            return {'FINISHED'}
        self.before = copy.deepcopy(garment)
        self.garment = garment
        self.root = state.root(context).name
        self.saved = state.root(context)[store.PROPERTY]
        self.runner = simulate._runner
        self.point = Vector(point)
        self.normal = self.view.view_rotation @ Vector((0, 0, 1))
        context.window_manager.modal_handler_add(self)
        state.redraw(context)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        root = state.root(context)
        if root is None or root.name != self.root or self.runner is not simulate._runner:
            return {'CANCELLED'}
        if not live(context) and root[store.PROPERTY] != self.saved:
            return {'CANCELLED'}
        if event.type == 'ESC' and event.value == 'PRESS':
            save(context, self.before, self.pin_id)
            return {'CANCELLED'}
        if ((event.type == 'LEFTMOUSE' and event.value == 'RELEASE')
                or event.type == 'WINDOW_DEACTIVATE' or event.type == 'MIDDLEMOUSE'):
            if not live(context):
                bpy.ops.ed.undo_push(message='Move pin')
            return {'FINISHED', 'PASS_THROUGH'} if event.type != 'LEFTMOUSE' else {'FINISHED'}
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            origin, direction = cloth_drag.ray(self.region, self.view, event.mouse_x, event.mouse_y)
            point = geometry.intersect_line_plane(origin, origin+direction, self.point, self.normal)
            if point is not None:
                target = shape_object.world_matrix(root).inverted() @ point
                pins.set(self.garment, [self.pin_id], target=tuple(target))
                save(context, self.garment, self.pin_id)
                self.saved = root[store.PROPERTY]
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}


class DESIGNBLENDER_OT_pin_hold(Operator):
    """Choose where this pin stays when the simulation starts"""
    bl_idname = 'designblender.pin_hold'
    bl_label = 'Pin Hold'
    hold: EnumProperty(items=(('space', 'Stay in place', ''), ('body', 'Stay on the body', '')))

    @classmethod
    def poll(cls, context):
        if state.root(context) is None:
            return False
        chosen = selection(context)
        return any(pin.id == chosen for piece in display(context)[0].pieces for pin in piece.pins)

    def execute(self, context):
        garment = display(context)[0]
        pin_id = selection(context)
        pins.set(garment, [pin_id], hold=self.hold)
        save(context, garment, pin_id, None if live(context) else 'Change pin')
        return {'FINISHED'}


class AddPinTool(WorkSpaceTool):
    bl_idname = 'designblender.add_pin_tool'
    bl_label = 'Add Pin'
    bl_description = 'Click the 3D cloth to add a pin. Drag pins to move them; Alt-click removes them'
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.transform.translate'
    bl_keymap = (('designblender.add_pin', {'type': 'LEFTMOUSE', 'value': 'PRESS'}, {}),)


class DESIGNBLENDER_PT_pins(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DesignBlender'
    bl_label = 'Pins'

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def draw(self, context):
        layout = self.layout
        if simulate.running():
            layout.label(text='Drag cloth and press P to pin it')
        else:
            layout.operator('wm.tool_set_by_id', text='Add Pin').name = AddPinTool.bl_idname
            layout.label(text='Or point at cloth and press P')
        layout.label(text='Drag a pin to move it')
        layout.label(text='Alt-click a pin to remove it')
        layout.label(text='S: Stay in place   B: Stay on the body')
        garment = display(context)[0]
        pin = next((p for piece in garment.pieces for p in piece.pins if p.id == selection(context)), None)
        if pin:
            for hold, label in (('space', 'Stay in place'), ('body', 'Stay on the body')):
                layout.operator('designblender.pin_hold', text=label, depress=pin.hold == hold).hold = hold


_CLASSES = (DESIGNBLENDER_OT_add_pin, DESIGNBLENDER_OT_move_pin, DESIGNBLENDER_OT_pin_hold, DESIGNBLENDER_PT_pins)


def register():
    global _draw
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.utils.register_tool(AddPinTool, separator=True)
    _draw = bpy.types.SpaceView3D.draw_handler_add(pin_view.draw, (), 'WINDOW', 'POST_PIXEL')
    config = bpy.context.window_manager.keyconfigs.addon
    if config:
        keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
        for operator, event, alt in (('designblender.add_pin', 'P', False),
                                     ('designblender.move_pin', 'LEFTMOUSE', False),
                                     ('designblender.move_pin', 'LEFTMOUSE', True)):
            item = keymap.keymap_items.new(operator, event, 'PRESS', alt=alt, head=True)
            _keymaps.append((keymap, item))


def unregister():
    global selected
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    bpy.types.SpaceView3D.draw_handler_remove(_draw, 'WINDOW')
    bpy.utils.unregister_tool(AddPinTool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    selected = None
