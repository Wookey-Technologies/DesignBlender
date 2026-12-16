# SPDX-License-Identifier: Apache-2.0
"""Button placement and fields in the Pattern Editor."""
import math

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool

from ..core import buttons, editing, graphics
from . import edit_tools, fabric_panels, pattern_editor, sansar_choices, seam_view, state, store
from .field_edit import normalized
from .pattern_tool import PatternTool

_color_values = {}
_LINKED = ('Linked halves share buttons and buttonholes even with Mirror Sewing off. '
           'For one row, select a piece and turn off Pattern > Mirror > Mirror Shape first.')
_SYMMETRIC = ('A symmetric piece mirrors buttons and buttonholes across its center even with Mirror Sewing off. '
              'For one off-center row, select the piece and turn off Pattern > Mirror > Edit Symmetrically first.')
_ONE_ROW = ('For one row, select the piece first. In Pattern > Mirror, turn off Mirror Shape for a linked '
            'pair or Edit Symmetrically for one symmetric piece. Mirror Sewing does not control this.')


def selected(garment):
    return [(p, x) for p in garment.pieces for x in buttons.items(p) if x.id in state.selection] if garment else []


@persistent
def _forget_colors(*_):
    _color_values.clear()


def _property(field, kind, scale=1, **options):
    def chosen(g):
        return [(p, x) for p, x in selected(g) if field in ('x', 'y') or hasattr(x, field)]

    def display(item):
        value = item.position['xy'.index(field)] if field in ('x', 'y') else getattr(item, field)
        return value*scale if kind == FloatProperty else value

    def getter(self):
        values = chosen(state.garment(bpy.context))
        return display(values[0][1]) if values else options['default']

    def setter(self, value):
        context = bpy.context
        values = chosen(state.garment(context))
        if not values:
            return
        ids = tuple(x.id for _, x in values)
        if kind == FloatVectorProperty:
            value = tuple(value)
            key = (state.root(context).session_uid, ids, field)
            original = tuple(values[0][1].color)
            if normalized(original) != original:
                _color_values[(*key, normalized(original))] = original
            value = _color_values.get((*key, normalized(value)), value)
        stored = value/scale if kind == FloatProperty else value

        def mutate(g):
            if field in ('x', 'y'):
                images, done = buttons.image_ids(g), set()
                for item_id in ids:
                    if item_id in done:
                        continue
                    position = list(buttons.find(g, item_id)[1].position)
                    position['xy'.index(field)] = stored
                    buttons.set_parts(g, [item_id], position=position)
                    done.update((item_id, images.get(item_id)))
            else:
                buttons.set_parts(g, ids, **{field: stored})
        fabric_panels._edit_field(context, ('buttons', ids, field), display(values[0][1]), value,
                                 lambda g: [display(buttons.find(g, i)[1]) for i in ids], mutate)
    return kind(get=getter, set=setter, **options)


class ButtonSettings(PropertyGroup):
    x: _property('x', FloatProperty, 1000, name='X (mm)', default=0, precision=2)
    y: _property('y', FloatProperty, 1000, name='Y (mm)', default=0, precision=2)
    diameter: _property('diameter', FloatProperty, 1000, name='Diameter (mm)', default=15, min=.001, precision=2)
    length: _property('length', FloatProperty, 1000, name='Length (mm)', default=17, min=.001, precision=2)
    rotation: _property('rotation', FloatProperty, 180/math.pi, name='Rotation (°)', default=0, precision=2)
    color: _property('color', FloatVectorProperty, name='Color', size=3, subtype='COLOR',
                     default=(.8, .8, .8), min=0, max=1)


class DESIGNBLENDER_OT_add_button(PatternTool, Operator):
    bl_idname = 'designblender.add_button'
    bl_label = 'Add Button'
    bl_options = {'UNDO'}
    buttonhole: BoolProperty(default=False)
    status = 'Click inside a piece to place one part    Esc: cancel'

    def release(self, context):
        root = state.root(context)
        if root is None:
            return self.cancelled(context)
        g = store.load(root)
        for piece in reversed(g.pieces):
            local = editing.to_local(piece, self.pointer)
            if buttons.on_cloth(piece, local):
                try:
                    item = buttons.add(g, piece.id, editing._vec(local), buttonhole=self.buttonhole)
                except editing.EditError as error:
                    self.report({'WARNING'}, str(error))
                    return self.cancelled(context)
                store.save(root, g)
                state.selection.clear()
                state.selection.add(item.id)
                if editing.linked_partner(g, piece):
                    self.report({'INFO'}, 'Added to both pieces. Turn off Mirror Shape first for one row.')
                elif piece.symmetry is not None and item.position[0] != 0:
                    self.report({'INFO'}, 'Added on both sides of center. Turn off Edit Symmetrically first for one row.')
                return self.finish(context)
        self.report({'WARNING'}, 'Place buttons and buttonholes inside the piece and outside its holes')
        return self.cancelled(context)

    confirm = release


class DESIGNBLENDER_OT_fasten_buttons(edit_tools.Command, Operator):
    bl_idname = 'designblender.fasten_buttons'
    bl_label = 'Fasten'
    bl_description = 'Pair selected buttons and buttonholes in piece order, then from low Y to high Y'

    def change(self, garment):
        chosen = selected(garment)
        button_ids = [x.id for _, x in chosen if isinstance(x, buttons.Button)]
        hole_ids = [x.id for _, x in chosen if isinstance(x, buttons.Buttonhole)]
        pairs, omitted = buttons.fasten(garment, button_ids, hole_ids)
        message = f'Fastened {len(pairs)} selected pairs'
        if omitted:
            message += '; left out: ' + ', '.join(omitted) + ' (off, occupied, unmatched or conflicting mirrors)'
        self.report({'INFO'}, message)


class DESIGNBLENDER_OT_unfasten_buttons(edit_tools.Command, Operator):
    bl_idname = 'designblender.unfasten_buttons'
    bl_label = 'Unfasten'

    def change(self, garment):
        buttons.unfasten(garment, state.selection)


class DESIGNBLENDER_OT_space_buttons(edit_tools.Command, Operator):
    bl_idname = 'designblender.space_buttons'
    bl_label = 'Space Evenly'

    def change(self, garment):
        buttons.space_evenly(garment, [x.id for _, x in selected(garment)])


class AddButtonTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = 'designblender.add_button_tool'
    bl_label = 'Add Button'
    bl_description = 'Click inside a piece to place a button. ' + _ONE_ROW
    bl_icon = 'ops.mesh.primitive_cylinder_add_gizmo'
    bl_keymap = (('designblender.add_button', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True}, None),)


class AddButtonholeTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = 'designblender.add_buttonhole_tool'
    bl_label = 'Add Buttonhole'
    bl_description = 'Click inside a piece to place a stitched buttonhole. ' + _ONE_ROW
    bl_icon = 'ops.mesh.primitive_torus_add_gizmo'
    bl_keymap = (('designblender.add_button', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True},
                 {'properties': [('buttonhole', True)]}),)


class ButtonsTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = 'designblender.buttons_tool'
    bl_label = 'Select Buttons'
    bl_description = 'Select or drag buttons and buttonholes. G: move, R: rotate, Shift D: duplicate, Delete: remove'
    bl_icon = 'ops.generic.select'
    bl_keymap = (('designblender.edit', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True},
                 {'properties': [('level', 'BUTTON')]}), edit_tools.hover_keymap('BUTTON'))


class DESIGNBLENDER_PT_buttons(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Pattern'
    bl_label = 'Buttons and Buttonholes'
    bl_order = 1300
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        if not pattern_editor.is_pattern_editor(context):
            return False
        garment = state.garment(context)
        tool = context.workspace.tools.from_space_node()
        return garment is not None and (any(buttons.items(p) for p in garment.pieces)
            or (tool is not None and tool.idname in {t.bl_idname for t in _TOOLS}))

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.operator('wm.tool_set_by_id', text='Add Button').name = AddButtonTool.bl_idname
        row.operator('wm.tool_set_by_id', text='Add Buttonhole').name = AddButtonholeTool.bl_idname
        layout.operator('wm.tool_set_by_id', text='Select Buttons').name = ButtonsTool.bl_idname
        garment = state.garment(context)
        chosen = selected(garment)
        focus = {p.id for p, _ in chosen} or {p.id for p in garment.pieces if p.id in state.selection}
        if any(pair.shape and (not focus or pair.a in focus or pair.b in focus) for pair in garment.pairs):
            seam_view.labels(layout.column(align=True), context, _LINKED)
        if any(p.symmetry is not None and (not focus or p.id in focus) for p in garment.pieces):
            seam_view.labels(layout.column(align=True), context, _SYMMETRIC)
        if not chosen:
            layout.label(text='Select buttons or buttonholes')
            return
        settings = context.scene.designblender_buttons
        for field in ('x', 'y', 'diameter', 'length', 'rotation', 'color'):
            if field in ('x', 'y') or any(hasattr(x, field) for _, x in chosen):
                layout.prop(settings, field)
        sansar_choices.draw(layout, context, 'BUTTONS')
        row = layout.row(align=True)
        row.operator('designblender.fasten_buttons')
        row.operator('designblender.unfasten_buttons')
        for _, item in chosen:
            if isinstance(item, buttons.Button):
                layout.label(text=f'{item.id}: {"Fastened" if item.fastened else "Unfastened"}')
                if item.hole:
                    layout.label(text=f'Buttonhole: {item.hole}')
        if len(chosen) >= 3 and len({p.id for p, _ in chosen}) == 1:
            layout.operator('designblender.space_buttons')
        layout.operator('designblender.delete', text='Delete Selected', icon='TRASH')


_CLASSES = (ButtonSettings, DESIGNBLENDER_OT_add_button, DESIGNBLENDER_OT_fasten_buttons,
            DESIGNBLENDER_OT_unfasten_buttons, DESIGNBLENDER_OT_space_buttons, DESIGNBLENDER_PT_buttons)
_TOOLS = (AddButtonTool, AddButtonholeTool, ButtonsTool)
_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_buttons = PointerProperty(type=ButtonSettings)
    for tool in _TOOLS:
        bpy.utils.register_tool(tool, separator=tool == AddButtonTool)
    for handlers in _HANDLERS:
        handlers.append(_forget_colors)


def unregister():
    for handlers in _HANDLERS:
        handlers.remove(_forget_colors)
    _forget_colors()
    for tool in reversed(_TOOLS):
        bpy.utils.unregister_tool(tool)
    del bpy.types.Scene.designblender_buttons
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
