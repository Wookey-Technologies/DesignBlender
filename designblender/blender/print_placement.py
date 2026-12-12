# SPDX-License-Identifier: Apache-2.0
"""Place a repeating fabric print in the Pattern Editor."""

import math

import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty
from bpy.types import Operator, WorkSpaceTool

from ..core import editing, fabrics, graphics, picking, zippers
from . import edit_tools, fabric_look, graphic_tools, pattern_editor, state, store


class DESIGNBLENDER_OT_reset_print(edit_tools.Command, Operator):
    """Set Print X, Print Y and Print Angle to zero"""
    bl_idname = 'designblender.reset_print'
    bl_label = 'Reset Print'

    def change(self, garment):
        ids = [p.id for p in garment.pieces if p.id in state.selection]
        if len(ids) != 1:
            raise editing.EditError('Select one piece')
        fabrics.set_piece(garment, ids, print_x=0., print_y=0., print_angle=0.)


_ANCHORS = {'START': 0., 'MIDDLE': .5, 'END': 1.}


class DESIGNBLENDER_OT_match_print(edit_tools.Command, Operator):
    """Move and turn one print to continue the other across the selected seam"""
    bl_idname = 'designblender.match_print'
    bl_label = 'Match at Seam'
    bl_options = {'UNDO'}

    seam_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    anchor: EnumProperty(name='Match at', items=[(key, key.title(), '') for key in _ANCHORS],
                         default='MIDDLE', options={'SKIP_SAVE'})
    move: EnumProperty(name='Move print on', items=(('a', 'First side', ''), ('b', 'Second side', '')),
                       default='b', options={'SKIP_SAVE'})

    def invoke(self, context, event):
        garment = state.garment(context)
        if not self.seam_id:
            selected = [s.id for s in garment.seams if s.id in state.selection]
            if len(selected) != 1:
                self.report({'WARNING'}, 'Select one seam')
                return {'CANCELLED'}
            self.seam_id = selected[0]
        seam = next((s for s in garment.seams if s.id == self.seam_id), None)
        if seam is None:
            return {'CANCELLED'}
        # A long side may cross pieces. Resolve the owners once, outside draw().
        try:
            self.owners = {}
            for key, spans in (('a', seam.a), ('b', seam.b)):
                samples = zippers.side_points(garment, spans, list(_ANCHORS.values()), strict=True)
                for anchor, sample in zip(_ANCHORS, samples):
                    self.owners[key, anchor] = garment.piece(sample[0])
        except editing.EditError as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, 'anchor', expand=True)
        layout.prop(self, 'move', expand=True)
        moving = self.owners[self.move, self.anchor]
        fixed = self.owners['b' if self.move == 'a' else 'a', self.anchor]
        if moving.id == fixed.id:
            layout.label(text='Both sides are on the same piece', icon='ERROR')
            return
        for verb, piece in (('Move print on', moving), ('Keep', fixed)):
            name = piece.name if moving.name != fixed.name else f'{piece.name} ({piece.id})'
            layout.label(text=f'{verb} {name}')
        default = state.garment(context).default_fabric
        if (moving.fabric or default) != (fixed.fabric or default):
            layout.label(text='Check both fabrics use the same repeat', icon='INFO')
        layout.label(text='Start is the end nearer the seam tick.')
        layout.label(text='Curves and ease can shift stripes elsewhere.')

    def change(self, garment):
        moved = fabrics.match_print(garment, self.seam_id, self.move, _ANCHORS[self.anchor])
        self.report({'INFO'}, f'Matched the print on {garment.piece(moved).name}')


class PrintDrag:
    touched = ()

    def __init__(self, garment, piece_id, start, turn):
        self.base, self.print_piece, self.start, self.turn = garment, piece_id, start, turn
        self.center = np.mean(picking.piece_bounds(garment.piece(piece_id)), axis=0)

    def key(self, event):
        pass

    def apply(self, context, tool):
        garment = editing.copy_pieces(self.base, [self.print_piece])
        piece = garment.piece(self.print_piece)
        start, pointer, center = editing.to_local(piece, [self.start, tool.pointer, self.center])
        origin = np.array([piece.print_x, piece.print_y], float)
        angle = piece.print_angle
        if self.turn:
            angle = graphic_tools.drag_angle(angle, start, pointer, center, tool.ctrl)
            origin = center + editing._rotation(angle - piece.print_angle) @ (origin - center)
        else:
            origin += pointer - start
        fabrics.set_piece(garment, [piece.id], print_x=origin[0], print_y=origin[1], print_angle=angle)
        return garment

    def draw(self, context, tool):
        drawing = pattern_editor.Drawing()
        piece = state.garment(context).piece(self.print_piece)
        if self.turn:
            drawing.lines.append(([self.center, tool.pointer], 1.5, (1., .7, .3, 1.)))
            label = f'{math.degrees(piece.print_angle):.1f}°'
        else:
            label = f'X {state.format_length(context, piece.print_x)}   Y {state.format_length(context, piece.print_y)}'
        drawing.labels.append((tool.pointer + (0, 2 * tool.reach), label))
        return drawing


class DESIGNBLENDER_OT_place_print(edit_tools._EditTool, Operator):
    bl_idname = 'designblender.place_print'
    bl_label = 'Place Print'
    bl_options = {'UNDO'}
    status = 'Drag to move the print    Shift-drag to turn    Ctrl for 15° steps    Esc to cancel'

    def press(self, context):
        root = state.root(context)
        if root is None:
            return self.cancelled(context)
        garment = store.load(root)
        piece = graphics.top_piece(garment, self.pointer)
        if piece is None:
            return self.cancelled(context)
        state.selection.clear()
        state.selection.add(piece.id)
        mat = fabric_look.material(root, piece.fabric or garment.default_fabric)
        tex = fabric_look.node(mat, fabric_look.TEXTURE)
        if (piece.state == 'off' or not tex or not tex.image or not all(tex.image.size)
                or not fabric_look.node(mat, fabric_look.MAPPING)):
            self.report({'WARNING'}, 'Turn on the piece and choose a Fabric Print in the Fabric tab')
            return self.cancelled(context)
        self.action = PrintDrag(garment, piece.id, self.pointer, self.shift)

    def release(self, context):
        return self.save(context) if self.action and self.dragged else self.cancelled(context)

    confirm = release


class PlacePrintTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = 'designblender.place_print_tool'
    bl_label = 'Place Print'
    bl_description = 'Drag a print to move it. Shift-drag to turn it around the piece center'
    bl_icon = 'ops.transform.rotate'
    bl_keymap = (('designblender.place_print', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True}, None),)


_CLASSES = (DESIGNBLENDER_OT_reset_print, DESIGNBLENDER_OT_match_print, DESIGNBLENDER_OT_place_print)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.utils.register_tool(PlacePrintTool)


def unregister():
    bpy.utils.unregister_tool(PlacePrintTool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
