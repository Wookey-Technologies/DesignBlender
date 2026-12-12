# SPDX-License-Identifier: Apache-2.0
"""Tack cloth to cloth, or to the body, with two clicks in the 3D view."""

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool
from bpy_extras import view3d_utils

from ..core import tacks
from ..core.editing import EditError
from . import cloth_drag, fabric_panels, simulate, state, store, tack_body, tack_view
from .pattern_tool import MouseTool

selected = None  # (root name, tack ID)
_draw = None
_keymaps = []


def _busy():
    from . import animation
    return simulate.running() or animation.running()


def chosen(context):
    """The selected tack of the current garment, or None."""
    root = state.root(context)
    if root is None or selected is None or selected[0] != root.name:
        return None
    return next((t for t in state.garment(context).tacks if t.id == selected[1]), None)


def _select(root, tack_id):
    global selected
    selected = root.name, tack_id


def names(garment, tack):
    ends = [piece.name for piece, _ in tacks.ends(garment, tack)]
    return ' – '.join(ends if tack.body is None else (*ends, 'Body'))


def _pick(context, event):
    """Select the tack under the pointer, if there is one."""
    view = cloth_drag.view_at(context, event.mouse_x, event.mouse_y)
    if view is None:
        return False
    area, region, _ = view
    pointer = np.array((event.mouse_x - region.x, event.mouse_y - region.y))
    with context.temp_override(area=area, region=region):
        found = [(tack_view.near(screen, pointer), tack.id)
                 for tack, _, screen in tack_view.markers(context, state.garment(context))]
    if not found or min(found)[0] > tack_view.REACH:
        return False
    _select(state.root(context), min(found)[1])
    state.redraw(context)
    return True


class DESIGNBLENDER_OT_add_tack(MouseTool, Operator):
    """Click a point on the cloth, then the cloth or body to hold it to"""
    bl_idname = 'designblender.add_tack'
    bl_label = 'Add Tack'

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None and context.mode == 'OBJECT' and not _busy()

    def invoke(self, context, event):
        if _pick(context, event):
            return {'FINISHED'}
        found = tack_view.hits(context, event)
        if found is None:
            return {'CANCELLED', 'PASS_THROUGH'}
        if not found or found[0].piece is None:
            self.report({'INFO'}, 'Click the cloth first, then what it should hold to')
            return {'CANCELLED'}
        self.first, self.pressed = found[0], np.array((event.mouse_x, event.mouse_y))
        self.root, self.saved = state.root(context).name, state.root(context)[store.PROPERTY]
        context.workspace.status_text_set('Click the cloth or body to hold it to    '
                                          'Click the same place: tack to what lies beneath    Esc: cancel')
        self._point(context, event)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _point(self, context, event):
        view = cloth_drag.view_at(context, event.mouse_x, event.mouse_y)
        tack_view.pending = None if view is None else (
            self.first.point, (event.mouse_x - view[1].x, event.mouse_y - view[1].y))
        state.redraw(context)

    def modal(self, context, event):
        root = state.root(context)
        if root is None or root.name != self.root or root[store.PROPERTY] != self.saved or _busy():
            return self.cancelled(context)
        if self.navigating(event):
            return {'PASS_THROUGH'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            return self.cancelled(context)
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            self._point(context, event)
        if event.type != 'LEFTMOUSE' or event.value not in {'PRESS', 'DOUBLE_CLICK'}:
            return {'RUNNING_MODAL'}
        found = tack_view.hits(context, event)
        if found is None:  # a button or another editor
            return {'PASS_THROUGH'}
        second = self._second(context, event, found)
        if second is None:
            self.report({'INFO'}, 'Nothing to hold to there. Click the cloth or the body')
            return {'RUNNING_MODAL'}
        garment = store.load(root)
        try:
            if second.piece is None:
                tack = tacks.add(garment, self.first.piece, self.first.flat,
                                 body=tack_body.make(root, *second.body, second.point))
            else:
                tack = tacks.add(garment, self.first.piece, self.first.flat, second.piece, second.flat,
                                 side=self.first.side)
        except EditError as error:
            self.report({'WARNING'}, str(error))
            return {'RUNNING_MODAL'}
        _select(root, tack.id)
        store.save(root, garment, 'Add tack')
        return self.finish(context)

    def _second(self, context, event, found):
        """The nearest thing here, but never the first point over again."""
        reach = tacks.minimum_distance(state.garment(context).pieces)
        if np.linalg.norm((event.mouse_x, event.mouse_y) - self.pressed) <= tack_view.REACH:
            _, region, space = cloth_drag.view_at(context, event.mouse_x, event.mouse_y)
            near, far = (view3d_utils.region_2d_to_location_3d(
                region, space, (x, 0), self.first.point) for x in (0, 1.5 * tack_view.REACH))
            reach = max(reach, (far - near).length)
        return next((hit for hit in found if hit.piece != self.first.piece
                     or np.linalg.norm(np.subtract(hit.flat, self.first.flat)) > reach), None)

    def _clean_up(self, context):
        tack_view.pending = None
        super()._clean_up(context)


class DESIGNBLENDER_OT_pick_tack(Operator):
    """Select the tack under the pointer. Alt-click removes it"""
    bl_idname = 'designblender.pick_tack'
    bl_label = 'Select Tack'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        return (root is not None and context.mode == 'OBJECT' and not _busy()
                and bool(state.garment(context).tacks))

    def invoke(self, context, event):
        if not _pick(context, event):
            return {'CANCELLED', 'PASS_THROUGH'}
        if event.alt:
            return bpy.ops.designblender.tack_command(action='DELETE', tack_id=selected[1])
        return {'FINISHED'}


class DESIGNBLENDER_OT_tack_command(Operator):
    """Change this tack"""
    bl_idname = 'designblender.tack_command'
    bl_label = 'Change Tack'
    bl_options = {'INTERNAL'}
    action: EnumProperty(items=[(s, s.title(), '') for s in ('SELECT', 'DELETE', 'FRONT', 'BACK')])
    tack_id: StringProperty()

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None and not _busy()

    def execute(self, context):
        root = state.root(context)
        if self.action == 'SELECT':
            _select(root, self.tack_id)
        else:
            garment = store.load(root)
            if self.action == 'DELETE':
                tacks.delete(garment, [self.tack_id])
                store.save(root, garment, 'Delete tack')
            else:
                tacks.set_side(garment, self.tack_id, self.action.lower())
                store.save(root, garment, 'Change tack')
        state.redraw(context)
        return {'FINISHED'}


def _get_length(self):
    tack = chosen(bpy.context)
    return tack.length * 1000 if tack else 0


def _set_length(self, value):
    context = bpy.context
    tack = chosen(context)
    if tack is None or _busy():
        return
    tack_id = tack.id
    fabric_panels._edit_field(context, ('tack', tack_id, 'length'), tack.length * 1000, value,
                              lambda g: [tacks.find(g, tack_id).length * 1000],
                              lambda g: tacks.set_length(g, tack_id, value / 1000))


class TackSettings(PropertyGroup):
    length: FloatProperty(name='Length (mm)', min=0, soft_max=200, precision=1, get=_get_length, set=_set_length,
                          description='Thread left between the two ends. Zero holds them touching')


class TackTool(WorkSpaceTool):
    bl_idname = 'designblender.tack_tool'
    bl_label = 'Tack'
    bl_description = ('Click the 3D cloth, then the cloth or body to hold it to. Click the same place twice to tack '
                      'it to what lies beneath. Click a tack to select it; Alt-click removes it')
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.gpencil.primitive_line'
    bl_keymap = (('designblender.add_tack', {'type': 'LEFTMOUSE', 'value': 'PRESS'}, {}),)


class DESIGNBLENDER_PT_tacks(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DesignBlender'
    bl_label = 'Tacks'
    bl_order = 35
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def draw(self, context):
        garment = state.garment(context)
        layout = self.layout.column()
        layout.enabled = not _busy()
        layout.operator('wm.tool_set_by_id', text='Add Tack').name = TackTool.bl_idname
        layout.label(text='Click cloth, then cloth or body')
        layout.label(text='Same place twice: what lies beneath')
        tack = chosen(context)
        for item in garment.tacks:
            row = layout.operator('designblender.tack_command', text=names(garment, item), depress=item is tack)
            row.action, row.tack_id = 'SELECT', item.id
        if tack is None:
            return
        layout.prop(context.scene.designblender_tacks, 'length')
        if tack.body is None:
            layout.label(text='Level cloth folds onto the')
            row = layout.row(align=True)
            for side in ('front', 'back'):
                button = row.operator('designblender.tack_command', text=side.title(), depress=tack.side == side)
                button.action, button.tack_id = side.upper(), tack.id
        button = layout.operator('designblender.tack_command', text='Delete Tack', icon='X')
        button.action, button.tack_id = 'DELETE', tack.id


_CLASSES = (TackSettings, DESIGNBLENDER_OT_add_tack, DESIGNBLENDER_OT_pick_tack, DESIGNBLENDER_OT_tack_command,
            DESIGNBLENDER_PT_tacks)


def register():
    global _draw
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_tacks = PointerProperty(type=TackSettings)
    bpy.utils.register_tool(TackTool)
    _draw = bpy.types.SpaceView3D.draw_handler_add(tack_view.draw, (), 'WINDOW', 'POST_PIXEL')
    config = bpy.context.window_manager.keyconfigs.addon
    if config:
        keymap = config.keymaps.new(name='3D View', space_type='VIEW_3D')
        for alt in (False, True):
            item = keymap.keymap_items.new('designblender.pick_tack', 'LEFTMOUSE', 'PRESS', alt=alt, head=True)
            _keymaps.append((keymap, item))


def unregister():
    global selected
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    bpy.types.SpaceView3D.draw_handler_remove(_draw, 'WINDOW')
    bpy.utils.unregister_tool(TackTool)
    del bpy.types.Scene.designblender_tacks
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    tack_view._prints.clear()
    tack_view.pending = selected = None
