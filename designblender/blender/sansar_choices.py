# SPDX-License-Identifier: Apache-2.0
"""Sansar export preferences kept with the garment's Blender meshes."""

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from . import state

_KEY = 'designblender_sansar_parts'
_MODES = [('PART', '3D part', 'Attach a rigid mesh to the simulated cloth'),
          ('BAKED', 'Baked', 'Paint this detail into the cloth textures')]


def baked(root, item):
    choices = root.get(_KEY, {})
    return choices.get(item.id, choices.get('default', 'PART')) == 'BAKED'


def _selected(garment, group):
    for piece in garment.pieces:
        for item in piece.hardware if group == 'HARDWARE' else piece.buttons:
            if item.id in state.selection:
                yield item.id
                if group == 'HARDWARE':
                    return


class DESIGNBLENDER_OT_sansar_parts(Operator):
    bl_idname = 'designblender.sansar_parts'
    bl_label = 'Set Sansar Export'
    bl_options = {'UNDO', 'INTERNAL'}

    group: EnumProperty(items=[('GARMENT', 'Garment', ''), ('HARDWARE', 'Hardware', ''), ('BUTTONS', 'Buttons', '')])
    mode: EnumProperty(items=[*_MODES, ('DEFAULT', 'Default', 'Follow the garment default')])

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def execute(self, context):
        root = state.root(context)
        choices = dict(root.get(_KEY, {}))
        ids = ['default'] if self.group == 'GARMENT' else _selected(state.garment(context), self.group)
        for key in ids:
            if self.mode == 'DEFAULT':
                choices.pop(key, None)
            else:
                choices[key] = self.mode
        root[_KEY] = choices
        state.redraw(context)
        return {'FINISHED'}


def draw(layout, context, group='GARMENT'):
    root = state.root(context)
    if root is None:
        return
    choices = root.get(_KEY, {})
    default = choices.get('default', 'PART')
    if group == 'GARMENT':
        layout.label(text='Buttons and hardware default')
        modes = {default}
    else:
        modes = {choices.get(key, 'DEFAULT') for key in _selected(state.garment(context), group)}
        if not modes:
            return
        label = 'Sansar · Export as'
        if len(modes) > 1:
            label += ' (mixed)'
        elif modes == {'DEFAULT'}:
            label += ' · ' + ('3D part' if default == 'PART' else 'Baked')
        layout.label(text=label)
    row = layout.row(align=True)
    if group != 'GARMENT':
        op = row.operator('designblender.sansar_parts', text='Default', depress=modes == {'DEFAULT'})
        op.group, op.mode = group, 'DEFAULT'
    for mode, text, _ in _MODES:
        active = modes == {mode}
        op = row.operator('designblender.sansar_parts', text=text, depress=active)
        op.group, op.mode = group, mode
