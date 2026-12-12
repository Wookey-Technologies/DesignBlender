# SPDX-License-Identifier: Apache-2.0
"""Add, move and remove cloth pins without interrupting a drape."""

import copy

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Menu, Operator, Panel, PropertyGroup, WorkSpaceTool
from mathutils import Vector, geometry

from ..core import cloth_scale, document, pins
from ..solver.point_holds import pin_holds
from .field_edit import Edit, FieldEdit, normalized
from . import cloth_drag, fabric_panels, line_tools, pattern_editor, pin_view, shape_object, simulate, state, store

selected = None
_keymaps = []
_draw = None
_choices = None
_HOLDS = (('space', 'In Place', 'Keep the cloth where it starts'),
          ('body', 'On Body', 'Follow the nearest body surface'))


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


def _current(context):
    member = selected_member() or live(context)
    garment = member.garment if member else state.garment(context)
    chosen = selected[1] if member and selected and selected[0] == member.root else selection(context)
    pin = next((p for piece in garment.pieces for p in piece.pins if p.id == chosen), None) if garment else None
    return member, garment, pin


def _radius(self):
    pin = _current(bpy.context)[2]
    return pin.radius * 1000 if pin else 10


def _set_radius(self, value):
    context = bpy.context
    member, garment, pin = _current(context)
    if not pin or pin.position is None:
        return
    if member:
        key = (context.window.as_pointer(), member.root_uid, 'live_radius', pin.id)
        edit = fabric_panels._field_edit
        if edit:
            edit = edit.continuing(key, id(member.data.pins))
        if edit and edit.restores(value):
            radius, holds, changed = edit.snapshot
            pins.set(garment, [pin.id], radius=radius)
            member.data.pins, member.pins_changed = holds, changed
            _send_pins(member)
            fabric_panels._forget_field_edit()
            state.redraw(context)
            return
        if normalized(pin.radius * 1000) == normalized(value):
            return
        original = edit or FieldEdit(key, normalized(pin.radius * 1000),
                                     (pin.radius, member.data.pins, member.pins_changed), None)
        pins.set(garment, [pin.id], radius=value / 1000)
        save(context, garment, pin.id, member=member)
        fabric_panels._field_edit = original.advanced(id(member.data.pins))
        if not edit and context.region and context.region.type == 'UI':
            bpy.ops.designblender._watch_fabric_field('INVOKE_DEFAULT')
    else:
        fabric_panels._edit_field(context, ('pin', pin.id, 'radius'), pin.radius * 1000, value,
            lambda g: [p.radius * 1000 for piece in g.pieces for p in piece.pins if p.id == pin.id],
            lambda g: pins.set(g, [pin.id], radius=value / 1000))


class PinSettings(PropertyGroup):
    hold: EnumProperty(name='New Pins', items=_HOLDS, default='space')
    radius: FloatProperty(name='Radius (mm)', min=.001, soft_min=1, soft_max=100, precision=2,
                          get=_radius, set=_set_radius)


def save(context, garment, changed=None, undo=None, member=None):
    operator = member or live(context)
    root = bpy.data.objects[operator.root] if operator else state.root(context)
    if operator:
        previous = {p.id: p for p in operator.data.pins if p.id != changed}
        operator.data.pins, _ = pin_holds(garment, operator.drag.mesh, operator.drag.positions,
                                          shape_object.world_matrix(root), previous=previous)
        operator.garment = garment
        operator.pins_changed = True
        _send_pins(operator)
    else:
        store.save(root, garment, undo)
    state.redraw(context)


def _send_pins(operator):
    main = simulate._operator
    if len(main.members) == 1 and not main.obstacles:
        main.runner.set_pins(operator.data.pins)
    else:
        from ..solver.outfit import pin
        main.runner.set_pins([pin(p, m.region.start, m.root) for m in main.members for p in m.data.pins])


def add_drag(context, drag):
    member = next(m for m in simulate._operator.members if m.drag is drag)
    garment = copy.deepcopy(member.garment)
    root = bpy.data.objects[member.root]
    target = shape_object.world_matrix(root).inverted() @ Vector(drag.target)
    radius = .02 * cloth_scale.mesh_unit(drag.mesh)
    pin = pins.add(garment, drag.piece, tuple(drag.pattern), radius=radius, target=tuple(target),
                   hold=context.scene.designblender_pin.hold)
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
        try:
            found = pin_view.pick(context, event)
            if found is None:
                return {'CANCELLED', 'PASS_THROUGH'}
            piece, position = found
            garment = store.load(root)
            pin = pins.add(garment, piece, position, hold=context.scene.designblender_pin.hold)
        except ValueError as error:
            self.report({'INFO'}, str(error))
            return {'CANCELLED'}
        select(context, pin.id)
        save(context, garment, pin.id, 'Add pin')
        return {'FINISHED'}


def _drag_root(drag):
    root = bpy.data.objects.get(drag.root)
    if root and drag.runner is simulate._runner and (drag.member is not None or root[store.PROPERTY] == drag.saved):
        return root


def _cancel_move(drag, context):
    if _drag_root(drag) is None:
        if drag.edit:
            drag.edit.commit()
        return
    if drag.member:
        # An In Place hold has no document target. Keep its actual grip,
        # including the offsets measured before the cloth followed the mouse.
        drag.member.garment = drag.before
        drag.member.data.pins, drag.member.pins_changed = drag.holds
        _send_pins(drag.member)
    else:
        drag.edit.restore()
    state.redraw(context)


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
        tool = context.workspace.tools.from_space_view3d_mode('OBJECT', create=False)
        if not simulate.running() and tool and tool.idname in {BoxPinTool.bl_idname, LassoPinTool.bl_idname,
                'designblender.select_tool', 'designblender.draw_cloth_tool', 'designblender.steam_tool'} and not event.alt:
            return {'CANCELLED', 'PASS_THROUGH'}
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
        if pin.position is None:
            state.redraw(context)
            return {'FINISHED'}
        self.before = copy.deepcopy(garment)
        self.garment = garment
        self.root = root.name
        self.active = state.root(context).name
        self.saved = root[store.PROPERTY]
        self.edit = None if self.member else Edit(root)
        if self.member:
            self.holds = self.member.data.pins, self.member.pins_changed
        self.runner = simulate._runner
        self.start_pixel = event.mouse_x, event.mouse_y
        self.point = Vector(point)
        self.normal = self.view.view_rotation @ Vector((0, 0, 1))
        context.window_manager.modal_handler_add(self)
        state.redraw(context)
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        _cancel_move(self, context)

    def modal(self, context, event):
        active = state.root(context)
        root = _drag_root(self)
        if (root is None or active is None or active.name != self.active
                or (event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS')):
            _cancel_move(self, context)
            return {'CANCELLED'}
        if ((event.type == 'LEFTMOUSE' and event.value == 'RELEASE')
                or event.type == 'WINDOW_DEACTIVATE' or event.type == 'MIDDLEMOUSE'):
            # Projecting back through a perspective view can round the target.
            if self.garment == self.before or (event.mouse_x, event.mouse_y) == self.start_pixel:
                _cancel_move(self, context)
            elif self.edit:
                self.edit.commit()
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
    hold: EnumProperty(items=_HOLDS)

    @classmethod
    def poll(cls, context):
        if state.root(context) is None:
            return False
        return _current(context)[2] is not None

    def execute(self, context):
        member = selected_member()
        garment = member.garment if member else display(context)[0]
        pin_id = selected[1] if member else selection(context)
        pins.set(garment, [pin_id], hold=self.hold)
        save(context, garment, pin_id, None if member else 'Change pin', member=member)
        return {'FINISHED'}


class DESIGNBLENDER_OT_pin_paths(Operator):
    """Pin every point along each selected edge or internal line"""
    bl_idname = 'designblender.pin_paths'
    bl_label = 'Pin Selected Paths'
    kind: EnumProperty(items=(('edge', 'Edges', ''), ('line', 'Lines', '')))

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None and not simulate.running()

    def execute(self, context):
        garment = store.load(state.root(context))
        paths = _paths(garment, self.kind)
        if not paths:
            self.report({'INFO'}, 'Select edges or internal lines first')
            return {'CANCELLED'}
        ids = pins.add_paths(garment, paths, context.scene.designblender_pin.hold)
        select(context, ids[-1])
        save(context, garment, undo='Pin selected edges' if self.kind == 'edge' else 'Pin selected lines')
        return {'FINISHED'}


def _paths(garment, kind):
    if kind == 'edge':
        return [e.id for p in garment.pieces for e in document.piece_edges(p) if e.id in state.selection]
    return [line.id for line in line_tools._selected_lines(garment)]


def _path_choices(garment):
    """The panel poll and draw share the same read-only selection."""
    global _choices
    key = state.revision(), frozenset(state.selection)
    if _choices is None or _choices[0] != key:
        available = {kind: bool(garment and state.selection and _paths(garment, kind)) for kind in ('edge', 'line')}
        _choices = key, available
    return _choices[1]


def has_paths(garment):
    return any(_path_choices(garment).values())


class DESIGNBLENDER_OT_pin_area(Operator):
    """Drag around cloth points to pin them. X-Ray includes cloth behind them"""
    bl_idname = 'designblender.pin_area'
    bl_label = 'Pin Area'
    mode: EnumProperty(items=(('BOX', 'Box', ''), ('LASSO', 'Lasso', '')))

    @classmethod
    def poll(cls, context):
        return (state.root(context) is not None and context.mode == 'OBJECT'
                and context.region_data is not None and not simulate.running())

    def invoke(self, context, event):
        root = state.root(context)
        self.uid, self.saved = root.session_uid, root[store.PROPERTY]
        self.region = context.region
        self.points = [(event.mouse_region_x, event.mouse_region_y)]
        self.handler = bpy.types.SpaceView3D.draw_handler_add(self.draw_preview, (), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def polygon(self):
        if self.mode == 'BOX':
            (x, y), (u, v) = self.points[0], self.points[-1]
            return [(x, y), (u, y), (u, v), (x, v), (x, y)]
        return self.points + self.points[:1]

    def draw_preview(self):
        if bpy.context.region == self.region and len(self.points) > 1:
            polygon = self.polygon()
            pin_view.stroke(polygon, (.05, .05, .05, 1), 4)
            pin_view.stroke(polygon, (1, .8, .16, 1), 2)

    def cancel(self, context):
        bpy.types.SpaceView3D.draw_handler_remove(self.handler, 'WINDOW')
        state.redraw(context)

    def modal(self, context, event):
        root = state.root(context)
        if (root is None or root.session_uid != self.uid or root[store.PROPERTY] != self.saved
                or context.region != self.region or simulate.running()
                or event.type in {'ESC', 'RIGHTMOUSE', 'WINDOW_DEACTIVATE', 'MIDDLEMOUSE'}):
            self.cancel(context)
            return {'CANCELLED'}
        if event.type == 'MOUSEMOVE':
            point = event.mouse_region_x, event.mouse_region_y
            if self.mode == 'BOX':
                self.points[1:] = [point]
            elif np.linalg.norm(np.subtract(point, self.points[-1])) >= 2:
                self.points.append(point)
            context.area.tag_redraw()
        if event.type != 'LEFTMOUSE' or event.value != 'RELEASE':
            return {'RUNNING_MODAL'}
        self.cancel(context)
        self.points.append((event.mouse_region_x, event.mouse_region_y))
        garment = store.load(root)
        try:
            areas = pin_view.areas(context, root, self.polygon())
            if not areas:
                self.report({'INFO'}, 'Drag around points on active cloth')
                return {'CANCELLED'}
            for piece, area in areas.items():
                pin = pins.add_area(garment, piece, area, context.scene.designblender_pin.hold)
        except ValueError as error:
            self.report({'INFO'}, str(error))
            return {'CANCELLED'}
        select(context, pin.id)
        save(context, garment, undo='Box pin' if self.mode == 'BOX' else 'Lasso pin')
        return {'FINISHED'}


class DESIGNBLENDER_OT_select_pin(Operator):
    """Select a pin, including one that is turned off"""
    bl_idname = 'designblender.select_pin'
    bl_label = 'Select Pin'
    pin_id: StringProperty()

    def execute(self, context):
        global selected
        member = _current(context)[0]
        selected = member.root if member else state.root(context).name, self.pin_id
        state.redraw(context)
        return {'FINISHED'}


class DESIGNBLENDER_OT_edit_pin(Operator):
    """Turn a pin on or off, remove it, or clear all pins on this garment"""
    bl_idname = 'designblender.edit_pin'
    bl_label = 'Edit Pins'
    action: EnumProperty(items=(('TOGGLE', 'Toggle Pin', ''), ('REMOVE', 'Remove Pin', ''),
                                ('CLEAR', 'Clear All Pins', '')))

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def execute(self, context):
        member, shown, pin = _current(context)
        garment = copy.deepcopy(shown) if member else store.load(state.root(context))
        if self.action == 'CLEAR':
            pins.delete(garment, [p.id for piece in garment.pieces for p in piece.pins])
        elif pin is None:
            return {'CANCELLED'}
        elif self.action == 'REMOVE':
            pins.delete(garment, [pin.id])
        else:
            pins.set(garment, [pin.id], enabled=not pin.enabled)
        save(context, garment, undo='Clear all pins' if self.action == 'CLEAR' else 'Edit pin', member=member)
        return {'FINISHED'}


def _name(piece, pin):
    if pin.path:
        kind = 'Line' if any(line.id == pin.path for line in piece.lines) else 'Edge'
    else:
        kind = 'Area' if pin.area else 'Spot'
    return f"{piece.name} · {kind} {pin.id.split('-')[-1]}"


class DESIGNBLENDER_MT_pins(Menu):
    bl_label = 'Select Pin'

    def draw(self, context):
        _, garment, _ = _current(context)
        for piece in garment.pieces:
            for pin in piece.pins:
                self.layout.operator('designblender.select_pin', text=_name(piece, pin),
                    icon='CHECKBOX_HLT' if pin.enabled else 'CHECKBOX_DEHLT').pin_id = pin.id


class BoxPinTool(WorkSpaceTool):
    bl_idname = 'designblender.box_pin_tool'
    bl_label = 'Box Pin'
    bl_description = 'Drag a box to pin visible cloth points. Use X-Ray to pin through folds'
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.generic.select_box'
    bl_cursor = 'CROSSHAIR'
    bl_keymap = (('designblender.pin_area', {'type': 'LEFTMOUSE', 'value': 'PRESS'},
                  {'properties': [('mode', 'BOX')]}),)


class LassoPinTool(WorkSpaceTool):
    bl_idname = 'designblender.lasso_pin_tool'
    bl_label = 'Lasso Pin'
    bl_description = 'Draw around visible cloth points to pin them. Use X-Ray to pin through folds'
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.generic.select_lasso'
    bl_cursor = 'CROSSHAIR'
    bl_keymap = (('designblender.pin_area', {'type': 'LEFTMOUSE', 'value': 'PRESS'},
                  {'properties': [('mode', 'LASSO')]}),)


class DESIGNBLENDER_PT_pattern_pins(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'HEADER'
    bl_label = 'Pins'
    bl_ui_units_x = 13

    def draw(self, context):
        garment = state.garment(context)
        layout = self.layout
        choices = _path_choices(garment)
        if not any(choices.values()):
            layout.label(text='Select edges or internal lines')
        layout.prop(context.scene.designblender_pin, 'hold', expand=True)
        for kind, label in (('edge', 'Pin Selected Edges'), ('line', 'Pin Selected Lines')):
            row = layout.row()
            row.enabled = choices[kind]
            row.operator('designblender.pin_paths', text=label, icon='PINNED').kind = kind


def _header(self, context):
    if pattern_editor.is_pattern_editor(context) and state.garment(context):
        self.layout.popover('DESIGNBLENDER_PT_pattern_pins', icon='PINNED')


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
        settings = context.scene.designblender_pin
        layout.label(text='New Pins')
        layout.prop(settings, 'hold', expand=True)
        if simulate.running():
            layout.label(text='Drag cloth and press P to pin it')
        else:
            tool = context.workspace.tools.from_space_view3d_mode('OBJECT', create=False)
            row = layout.row(align=True)
            for cls, label in ((AddPinTool, 'Spot'), (BoxPinTool, 'Box'), (LassoPinTool, 'Lasso')):
                row.operator('wm.tool_set_by_id', text=label,
                             depress=bool(tool and tool.idname == cls.bl_idname)).name = cls.bl_idname
            if tool and tool.idname in {BoxPinTool.bl_idname, LassoPinTool.bl_idname}:
                layout.label(text='Drag to pin • X-Ray pins through')
            else:
                layout.label(text='Or point at cloth and press P')
        member, garment, pin = _current(context)
        if member and member.root != state.root(context).name:
            layout.label(text=member.root)
        count = sum(len(piece.pins) for piece in garment.pieces)
        if not count:
            return
        layout.separator()
        label = next((_name(piece, pin) for piece in garment.pieces if pin in piece.pins), 'Select Pin')
        layout.menu('DESIGNBLENDER_MT_pins', text=label)
        if pin:
            row = layout.row(align=True)
            row.operator('designblender.edit_pin', text='Enabled', depress=pin.enabled,
                         icon='CHECKBOX_HLT' if pin.enabled else 'CHECKBOX_DEHLT').action = 'TOGGLE'
            row.operator('designblender.edit_pin', text='', icon='TRASH').action = 'REMOVE'
            row = layout.row(align=True)
            for hold, name, _ in _HOLDS:
                row.operator('designblender.pin_hold', text=name, depress=pin.hold == hold).hold = hold
            if pin.position is not None:
                layout.prop(settings, 'radius')
                layout.label(text='Drag the mark to move it')
        layout.operator('designblender.edit_pin', text=f'Clear All ({count})').action = 'CLEAR'


_CLASSES = (PinSettings, DESIGNBLENDER_OT_add_pin, DESIGNBLENDER_OT_move_pin, DESIGNBLENDER_OT_pin_hold,
            DESIGNBLENDER_OT_pin_paths, DESIGNBLENDER_OT_pin_area, DESIGNBLENDER_OT_select_pin,
            DESIGNBLENDER_OT_edit_pin, DESIGNBLENDER_MT_pins, DESIGNBLENDER_PT_pattern_pins, DESIGNBLENDER_PT_pins)


def register():
    global _draw
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_pin = PointerProperty(type=PinSettings)
    bpy.types.NODE_HT_header.append(_header)
    bpy.utils.register_tool(AddPinTool, separator=True)
    bpy.utils.register_tool(BoxPinTool, after={AddPinTool.bl_idname})
    bpy.utils.register_tool(LassoPinTool, after={BoxPinTool.bl_idname})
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
    bpy.types.NODE_HT_header.remove(_header)
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    bpy.types.SpaceView3D.draw_handler_remove(_draw, 'WINDOW')
    pin_view._boundaries.clear()
    bpy.utils.unregister_tool(LassoPinTool)
    bpy.utils.unregister_tool(BoxPinTool)
    bpy.utils.unregister_tool(AddPinTool)
    del bpy.types.Scene.designblender_pin
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    selected = None
