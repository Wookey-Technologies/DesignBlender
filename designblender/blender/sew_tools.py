# SPDX-License-Identifier: Apache-2.0
"""Tools, commands and a panel for seams in the Pattern Editor."""

from functools import partial

import bpy
from bpy.types import Operator, Panel, WorkSpaceTool

from ..core import editing, picking, sewing
from . import pattern_editor, state, store
from .edit_tools import Command, DESIGNBLENDER_OT_delete, DESIGNBLENDER_OT_edit, PatternWorkSpaceTool, hover_keymap
from .pattern_tool import PatternTool

_PREVIEW = (1.0, 0.7, 0.3, 1.0)


def _selected_seams(garment):
    return [seam for seam in garment.seams if seam.id in state.selection]


class DESIGNBLENDER_OT_sew(PatternTool, Operator):
    """Click an edge, then the edge to sew it to"""

    bl_idname = "designblender.sew"
    bl_label = "Sew Edges"
    bl_options = {"UNDO"}

    status = ("Click: edge, near the end to start from    Shift click: more edges on this side    "
              "Enter: next side    Backspace: undo edge    Esc: cancel")

    def begin(self, context):
        self.sides = [[]]
        if state.garment(context) is None or self.edge_under(context) is None:
            return self.cancelled(context)
        return None

    def edge_under(self, context):
        """The span that a click would add to the current side, or None."""
        garment = state.garment(context)
        hit = picking.pick(garment, self.pointer, self.reach, kinds=("edge",))
        if hit is None or any(span.edge == hit.id for side in self.sides for span in side):
            return None
        return sewing.continue_side(garment, self.sides[-1], hit.id, hit.fraction)

    def press(self, context):
        span = self.edge_under(context)
        if span is None:
            return None
        self.sides[-1].append(span)
        return None if self.shift else self.confirm(context)

    def confirm(self, context):
        if not self.sides[-1]:
            return None
        if len(self.sides) == 1:
            self.sides.append([])
            return None
        root = state.root(context)
        garment = store.load(root)
        try:
            seam = sewing.add_seam(garment, *self.sides)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return self.cancelled(context)
        store.save(root, garment)
        state.garment(context)
        state.selection.clear()
        state.selection.add(seam.id)
        return self.finish(context)

    def back(self, context):
        if not self.sides[-1]:
            self.sides.pop()
        self.sides[-1].pop()
        return None if self.sides[0] else self.cancelled(context)

    def preview(self, context):
        owners = state.garment(context).edge_owners()
        drawing = pattern_editor.Drawing()
        span = self.edge_under(context)
        shown = [list(side) for side in self.sides]
        if span is not None:
            shown[-1].append(span)
        if len(shown) == 2 and shown[1]:
            pattern_editor.add_seam(
                drawing, *shown, owners, 5.0, _PREVIEW, partial(state.format_length, context))
        elif shown[0]:
            (_, middle, _), length = pattern_editor.add_side(drawing, shown[0], owners, 5.0, _PREVIEW)
            drawing.labels.append((middle, state.format_length(context, length)))
        return drawing


class _SeamCommand(Command):
    def change(self, garment):
        seams = _selected_seams(garment)
        if not seams:
            raise editing.EditError("Select a seam first")
        self.change_seams(garment, seams)


class DESIGNBLENDER_OT_reverse_seam(_SeamCommand, Operator):
    """Sew the selected seams the other way around, so the opposite ends meet"""

    bl_idname = "designblender.reverse_seam"
    bl_label = "Reverse Seam"

    def change_seams(self, garment, seams):
        for seam in seams:
            sewing.reverse_seam(garment, seam.id)


class DESIGNBLENDER_OT_toggle_seam(_SeamCommand, Operator):
    """Turn the selected seams on or off. Seams that are off are not sewn"""

    bl_idname = "designblender.toggle_seam"
    bl_label = "Seam On or Off"

    def change_seams(self, garment, seams):
        enabled = not all(seam.enabled for seam in seams)
        for seam in seams:
            seam.enabled = enabled


class DESIGNBLENDER_PT_seam(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Seam"

    @classmethod
    def poll(cls, context):
        garment = state.garment(context) if pattern_editor.is_pattern_editor(context) else None
        return garment is not None and bool(_selected_seams(garment))

    def draw(self, context):
        layout = self.layout
        garment = state.garment(context)
        seams = _selected_seams(garment)
        if len(seams) == 1:
            a, b = (sewing.side_length(garment, side) for side in (seams[0].a, seams[0].b))
            column = layout.column(align=True)
            column.label(text=f"First side: {state.format_length(context, a)}")
            column.label(text=f"Second side: {state.format_length(context, b)}")
            column.label(text=f"Difference: {state.format_length(context, abs(b - a))}")
        else:
            layout.label(text=f"{len(seams)} seams selected")
        layout.operator(DESIGNBLENDER_OT_reverse_seam.bl_idname, icon="ARROW_LEFTRIGHT")
        on = all(seam.enabled for seam in seams)
        layout.operator(DESIGNBLENDER_OT_toggle_seam.bl_idname, text="Turn Off" if on else "Turn On")
        layout.operator(DESIGNBLENDER_OT_delete.bl_idname, icon="TRASH")


class SewTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.sew_tool"
    bl_label = "Sew Edges"
    bl_description = ("Click an edge, then the edge to sew it to. "
                      "The ends nearest to your clicks are sewn together")
    bl_icon = "ops.mesh.rip_edge"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (
        (DESIGNBLENDER_OT_sew.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        hover_keymap("SHAPE"),
    )


class EditSeamTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.edit_seam_tool"
    bl_label = "Select Seam"
    bl_description = "Click to select seams.\nF: reverse, X: delete"
    bl_icon = "ops.generic.select_lasso"
    bl_keymap = (
        (DESIGNBLENDER_OT_edit.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True},
         {"properties": [("level", "SEAM")]}),
        (DESIGNBLENDER_OT_reverse_seam.bl_idname, {"type": "F", "value": "PRESS"}, None),
        hover_keymap("SEAM"),
    )


_CLASSES = (
    DESIGNBLENDER_OT_sew, DESIGNBLENDER_OT_reverse_seam, DESIGNBLENDER_OT_toggle_seam, DESIGNBLENDER_PT_seam)
_TOOLS = (SewTool, EditSeamTool)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    for i, tool in enumerate(_TOOLS):
        bpy.utils.register_tool(tool, separator=i == 0)


def unregister():
    for tool in reversed(_TOOLS):
        bpy.utils.unregister_tool(tool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
