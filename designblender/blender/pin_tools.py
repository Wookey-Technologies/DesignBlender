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


def selected_member():
    operator = simulate._operator
    return next((m for m in operator.members if selected and m.root == selected[0]), None) if operator else None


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


def save(context, garment, changed=None, undo=None, member=None):
    operator = member or live(context)
    root = bpy.data.objects[operator.root] if operator else state.root(context)
    if operator:
        holds, _ = pin_holds(garment, operator.drag.mesh, operator.drag.positions,
                             shape_object.world_matrix(root))
        previous = {p.id: p for p in operator.data.pins}
        operator.data.pins = [previous[p.id] if p.id in previous and p.id != changed else p for p in holds]
        operator.garment = garment
        operator.pins_changed = True
        main = simulate._operator
        if len(main.members) == 1 and not main.obstacles:
            main.runner.set_pins(operator.data.pins)
        else:
            from ..solver.outfit import pin
            main.runner.set_pins([pin(p, m.region.start, m.root) for m in main.members for p in m.data.pins])
    else:
        store.save(root, garment, undo)
    state.redraw(context)


def add_drag(context, drag):
    member = next(m for m in simulate._operator.members if m.drag is drag)
    garment = copy.deepcopy(member.garment)
    root = bpy.data.objects[member.root]
    target = shape_object.world_matrix(root).inverted() @ Vector(drag.target)
    pin = pins.add(garment, drag.piece, tuple(drag.pattern), radius=.02, target=tuple(target))
    global selected
    selected = root.name, pin.id
    save(context, garment, pin.id, member=member)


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
                and not (simulate._operator and any(m.drag.held for m in simulate._operator.members)))

    def invoke(self, context, event):
        view = cloth_drag.view_at(context, event.mouse_x, event.mouse_y)
        if view is None:
            return {'CANCELLED', 'PASS_THROUGH'}
        self.area, self.region, self.view = view
        members = simulate._operator.members if simulate._operator else [None]
        pointer = np.array((event.mouse_x-self.region.x, event.mouse_y-self.region.y))
        found = []
        with context.temp_override(area=self.area, region=self.region):
            for member in members:
                root = bpy.data.objects[member.root] if member else state.root(context)
                garment, mesh, positions = ((member.garment, member.drag.mesh, member.drag.positions)
                                            if member else display(context))
                for pin, point, screen in pin_view.markers(context, garment, mesh, positions, root):
                    found.append((np.linalg.norm(screen-pointer), pin, point, member, root, garment))
        if not found or min(row[0] for row in found) > 14:
            return {'CANCELLED', 'PASS_THROUGH'}
        _, pin, point, self.member, root, garment = min(found, key=lambda row: row[0])
        self.pin_id = pin.id
        global selected
        selected = root.name, pin.id
        if event.alt:
            pins.delete(garment, [pin.id])
            save(context, garment, undo=None if self.member else 'Remove pin', member=self.member)
            return {'FINISHED'}
        self.before = copy.deepcopy(garment)
        self.garment = garment
        self.root = root.name
        self.active = state.root(context).name
        self.saved = root[store.PROPERTY]
        self.runner = simulate._runner
        self.point = Vector(point)
        self.normal = self.view.view_rotation @ Vector((0, 0, 1))
        context.window_manager.modal_handler_add(self)
        state.redraw(context)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        active = state.root(context)
        root = bpy.data.objects.get(self.root)
        if (root is None or active is None or active.name != self.active
                or self.runner is not simulate._runner):
            return {'CANCELLED'}
        if self.member is None and root[store.PROPERTY] != self.saved:
            return {'CANCELLED'}
        if event.type == 'ESC' and event.value == 'PRESS':
            save(context, self.before, self.pin_id, member=self.member)
            return {'CANCELLED'}
        if ((event.type == 'LEFTMOUSE' and event.value == 'RELEASE')
                or event.type == 'WINDOW_DEACTIVATE' or event.type == 'MIDDLEMOUSE'):
            if self.member is None:
                bpy.ops.ed.undo_push(message='Move pin')
            return {'FINISHED', 'PASS_THROUGH'} if event.type != 'LEFTMOUSE' else {'FINISHED'}
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            origin, direction = cloth_drag.ray(self.region, self.view, event.mouse_x, event.mouse_y)
            point = geometry.intersect_line_plane(origin, origin+direction, self.point, self.normal)
            if point is not None:
                target = shape_object.world_matrix(root).inverted() @ point
                pins.set(self.garment, [self.pin_id], target=tuple(target))
                save(context, self.garment, self.pin_id, member=self.member)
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
        member = selected_member()
        chosen = selected[1] if member else selection(context)
        garment = member.garment if member else display(context)[0]
        return any(pin.id == chosen for piece in garment.pieces for pin in piece.pins)

    def execute(self, context):
        member = selected_member()
        garment = member.garment if member else display(context)[0]
        pin_id = selected[1] if member else selection(context)
        pins.set(garment, [pin_id], hold=self.hold)
        save(context, garment, pin_id, None if member else 'Change pin', member=member)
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
    bl_order = 30
    bl_options = {'DEFAULT_CLOSED'}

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
        member = selected_member()
        garment = member.garment if member else display(context)[0]
        chosen = selected[1] if member else selection(context)
        if member and member.root != state.root(context).name:
            layout.label(text=member.root)
        pin = next((p for piece in garment.pieces for p in piece.pins if p.id == chosen), None)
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
