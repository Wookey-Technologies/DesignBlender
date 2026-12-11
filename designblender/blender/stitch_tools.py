# SPDX-License-Identifier: Apache-2.0
"""Topstitching controls in the Pattern Editor."""
import bpy
from bpy.app.handlers import persistent
from bpy.props import FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool

from ..core import stitches
from ..core.document import MAX_STITCH_ROWS
from . import edit_tools, fabric_panels, mirror_sewing, pattern_editor, state
from .field_edit import normalized

_color_values = {}


@persistent
def _forget_colors(*_):
    _color_values.clear()


def selected_stitch(garment):
    chosen = [s for s in garment.stitches if s.id in state.selection] if garment else []
    return chosen[0] if len(chosen) == 1 else None


def _property(field, kind, scale=1.0, **options):
    def display(stitch):
        value = getattr(stitch, field)
        return value * scale if kind == FloatProperty else value

    def getter(self):
        stitch = selected_stitch(state.garment(bpy.context))
        return display(stitch) if stitch else options.get('default', '' if kind == StringProperty else 0)

    def setter(self, value):
        context = bpy.context
        stitch = selected_stitch(state.garment(context))
        if stitch is None:
            return
        if kind == FloatVectorProperty:
            value = tuple(value)
            key = (state.root(context).session_uid, stitch.id, field)
            original = tuple(getattr(stitch, field))
            # A color popup can release several drags before Esc restores its original RGB.
            if normalized(original) != original:
                _color_values[(*key, normalized(original))] = original
            value = _color_values.get((*key, normalized(value)), value)
        stitch_id = stitch.id
        stored = float(value) / scale if kind == FloatProperty else value
        fabric_panels._edit_field(context, ('stitch', stitch_id, field), display(stitch), value,
            lambda g: [display(stitches.find(g, stitch_id))],
            lambda g: mirror_sewing.set_stitch(g, stitch_id, **{field: stored}),
            reversible=kind != StringProperty)
    return kind(get=getter, set=setter, **options)


class StitchSettings(PropertyGroup):
    name: _property('name', StringProperty, name='Name')
    offset: _property('offset', FloatProperty, 1000, name='Offset (mm)', default=6, precision=2, step=10)
    rows: _property('rows', IntProperty, name='Rows', default=1, min=1, max=MAX_STITCH_ROWS)
    spacing: _property('spacing', FloatProperty, 1000, name='Spacing (mm)', default=3, min=.001, precision=2)
    length: _property('length', FloatProperty, 1000, name='Stitch Length (mm)', default=3, min=.001, precision=2)
    gap: _property('gap', FloatProperty, 1000, name='Gap (mm)', default=1, min=.001, precision=2)
    thickness: _property('thickness', FloatProperty, 1000, name='Thickness (mm)', default=.5, min=.001, precision=3)
    color: _property('color', FloatVectorProperty, name='Color', size=3, subtype='COLOR',
                     default=(.65, .5, .3), min=0, max=1)


def selected_edges(garment):
    wanted = set(state.selection & garment.edge_owners().keys())
    for piece in garment.pieces:
        for line in piece.lines:
            if line.id in state.selection:
                wanted.update(e.id for e in line.edges)
    return wanted


class DESIGNBLENDER_OT_add_stitch(edit_tools.Command, Operator):
    bl_idname = 'designblender.add_stitch'
    bl_label = 'Add Topstitching'
    bl_description = 'Add thread on selected edges, internal lines or both sides of a seam'

    def change(self, garment):
        created, before = [], {s.id for s in garment.stitches}
        edges = selected_edges(garment)
        if edges:
            created.append(mirror_sewing.add_stitch(garment, edges).id)
        for seam in garment.seams:
            if seam.id in state.selection:
                for side in (seam.a, seam.b):
                    if mirror_sewing.stitched(garment, before, side):
                        continue  # the image of a side that was stitched just now
                    stitch = mirror_sewing.add_stitch(garment, [s.edge for s in side], side)
                    created.append(stitch.id)
        if not created:
            raise stitches.EditError('Select edges, an internal line or a seam')
        state.selection.clear()
        state.selection.update(created)


class StitchTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = 'designblender.stitch_tool'
    bl_label = 'Select Topstitching'
    bl_description = 'Click a row to edit topstitching. Delete: remove'
    bl_icon = 'ops.generic.select'
    bl_keymap = (
        ('designblender.edit', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True},
         {'properties': [('level', 'STITCH')]}),
        edit_tools.hover_keymap('STITCH'),
    )


class DESIGNBLENDER_PT_stitches(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Pattern'
    bl_label = 'Topstitching'
    bl_order = 1200
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        g = state.garment(context)
        chosen = selected_stitch(g)
        if chosen:
            settings = context.scene.designblender_stitch
            for field in ('name', 'offset', 'rows', 'spacing', 'length', 'gap', 'thickness', 'color'):
                layout.prop(settings, field)
            from . import stitch_mesh
            thread = stitch_mesh.find(state.root(context))
            slots = list(thread.data.get(stitch_mesh._SLOTS, ())) if thread else []
            if chosen.id in slots:
                layout.template_ID(thread.material_slots[slots.index(chosen.id)], 'material', new='material.new')
            layout.operator('designblender.delete', text='Delete Topstitching', icon='TRASH')
        else:
            row = layout.row()
            row.enabled = bool(selected_edges(g) or any(s.id in state.selection for s in g.seams))
            row.operator('designblender.add_stitch')
            layout.label(text='Click a row with Select Topstitching')


_CLASSES = (StitchSettings, DESIGNBLENDER_OT_add_stitch, DESIGNBLENDER_PT_stitches)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_stitch = PointerProperty(type=StitchSettings)
    bpy.utils.register_tool(StitchTool, separator=True)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.append(_forget_colors)


def unregister():
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.remove(_forget_colors)
    _forget_colors()
    bpy.utils.unregister_tool(StitchTool)
    del bpy.types.Scene.designblender_stitch
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
