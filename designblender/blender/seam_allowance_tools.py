# SPDX-License-Identifier: Apache-2.0
"""Seam allowance fields in the Pattern Editor's chosen unit."""

import textwrap

import bpy
from bpy.props import FloatProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup

from ..core import seam_allowance
from . import fabric_panels, pattern_editor, state, store


def selected_edges(garment):
    return [(p, e) for p in garment.pieces for e in p.outline if e.id in state.selection]


def _unit(context):
    return state._UNITS[context.scene.designblender.unit]


def _property(edges=False):
    def targets(g):
        return selected_edges(g) if edges else [(p, p) for p in fabric_panels._selected_pieces(g)]

    def display(p, item):
        value = seam_allowance.amount(p, item) if edges else item.seam_allowance
        return value / _unit(bpy.context)[1]

    def getter(self):
        g = state.garment(bpy.context)
        chosen = targets(g) if g else []
        return display(*chosen[0]) if chosen else 0.

    def setter(self, value):
        context = bpy.context
        g = state.garment(context)
        chosen = targets(g) if g else []
        if not chosen:
            return
        ids = tuple(item.id for _, item in chosen)
        stored = float(value) * _unit(context)[1]
        fabric_panels._edit_field(context, ('seam_allowance', edges, ids, _unit(context)[0]),
            display(*chosen[0]), value,
            lambda doc: [display(p, item) if not edges or item.seam_allowance is not None else -1
                         for p, item in targets(doc)],
            lambda doc: (seam_allowance.set_edges if edges else seam_allowance.set_pieces)(doc, ids, stored))

    return FloatProperty(name='Allowance', get=getter, set=setter, min=0, soft_max=100,
                         precision=3, step=10, description='Distance outside the sew line in the garment unit')


class AllowanceSettings(PropertyGroup):
    piece: _property()
    edge: _property(True)


class DESIGNBLENDER_OT_reset_edge_allowance(Operator):
    bl_idname = 'designblender.reset_edge_allowance'
    bl_label = 'Use Piece Allowance'
    bl_description = 'Remove the selected outline edges’ overrides, including explicit zeroes'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        g = state.garment(context)
        return g is not None and any(e.seam_allowance is not None for _, e in selected_edges(g))

    def execute(self, context):
        root = state.root(context)
        g = store.load(root)
        seam_allowance.set_edges(g, [e.id for _, e in selected_edges(g)], None)
        store.save(root, g)
        fabric_panels._forget_field_edit()
        state.redraw(context)
        return {'FINISHED'}


class DESIGNBLENDER_PT_seam_allowance(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Pattern'
    bl_label = 'Seam Allowance'
    bl_order = 900
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        g = state.garment(context)
        pieces = fabric_panels._selected_pieces(g)
        edges = selected_edges(g)
        settings = context.scene.designblender_allowance
        unit = _unit(context)[0]
        if pieces:
            layout.prop(settings, 'piece', text=f'Pieces ({unit})')
            mixed = len({p.seam_allowance for p in pieces}) > 1
            layout.label(text='Mixed piece allowances' if mixed else 'Default for outline edges')
        if edges:
            row = layout.row(align=True)
            row.prop(settings, 'edge', text=f'Edges ({unit})')
            row.operator('designblender.reset_edge_allowance', text='', icon='LOOP_BACK')
            values = {e.seam_allowance for _, e in edges}
            amounts = {seam_allowance.amount(p, e) for p, e in edges}
            if len(values) > 1 or len(amounts) > 1:
                layout.label(text='Mixed edge allowances')
            elif values == {None}:
                layout.label(text='Using piece allowance')
            else:
                layout.label(text='Edge override (zero means none)')
        if not pieces and not edges:
            layout.label(text='Select pieces or outline edges')
        layout.label(text='Dashed line: cutting line')
        # Show invalid allowances even when the affected piece is not selected.
        for p in g.pieces:
            if not seam_allowance.has_allowance(p):
                continue
            try:
                seam_allowance.cutting_line(p)
            except seam_allowance.EditError as error:
                box = layout.box()
                box.label(text=p.name, icon='INFO')
                for line in textwrap.wrap(str(error), width=max(22, int(context.region.width / 7))):
                    box.label(text=line)


_CLASSES = (AllowanceSettings, DESIGNBLENDER_OT_reset_edge_allowance, DESIGNBLENDER_PT_seam_allowance)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_allowance = PointerProperty(type=AllowanceSettings)


def unregister():
    del bpy.types.Scene.designblender_allowance
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
