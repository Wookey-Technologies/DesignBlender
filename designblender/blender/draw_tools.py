# SPDX-License-Identifier: Apache-2.0
"""Tools that draw new pieces in the Pattern Editor."""

import math

import bpy
import numpy as np
from bpy.props import EnumProperty
from bpy.types import Operator, WorkSpaceTool

from ..core import document, drafting, editing
from . import pattern_editor, state, store
from .pattern_tool import PatternTool

PREVIEW = _PREVIEW = (1.0, 0.7, 0.3, 1.0)
BAD = _BAD = (1.0, 0.25, 0.2, 1.0)


def _unused_name(garment):
    names = {piece.name for piece in garment.pieces}
    number = 1
    while f"Piece {number}" in names:
        number += 1
    return f"Piece {number}"


class _DrawTool(PatternTool):
    """Shared by the drawing tools: what to snap to, and saving the result."""

    def begin(self, context):
        garment = state.garment(context)
        self.targets = [] if garment is None else [
            p for piece in garment.pieces for p in editing.to_table(piece, list(piece.points.values()))]

    def add_piece(self, context, add, *arguments):
        """Save a new piece made by a function of core.editing."""
        root = state.root(context)
        garment = document.new_garment("Garment") if root is None else store.load(root)
        piece = add(garment, _unused_name(garment), *arguments)
        if root is None:
            context.scene.designblender.garment = store.create(context, garment)
        else:
            store.save(root, garment)
        state.garment(context)  # drops IDs that are gone before selecting
        state.selection.clear()
        state.selection.add(piece.id)
        return self.finish(context)


class DESIGNBLENDER_OT_draw_piece(_DrawTool, Operator):
    """Draw a piece by clicking its corners"""

    bl_idname = "designblender.draw_piece"
    bl_label = "Draw Piece"
    bl_options = {"UNDO"}

    status = ("Click: add corner    First corner or Enter: close    Type: length    "
              "Shift: 15° steps    Ctrl: no snapping    Backspace: undo corner    Esc: cancel")

    def begin(self, context):
        super().begin(context)
        self.corners = []

    def place(self, context):
        """The next corner, from the pointer, modifier keys and typed length."""
        position = self.pointer
        if len(self.corners) >= 3 and np.hypot(*(position - self.corners[0])) <= self.reach:
            return self.corners[0]
        if self.corners and self.shift:
            position = drafting.snap_direction(self.corners[-1], position)
        elif not self.ctrl:
            position, _ = drafting.snap_to_points(position, self.targets + self.corners, self.reach)
        length = self.typed_length(context)
        if self.corners and length:
            position = drafting.at_distance(self.corners[-1], position, length)
        return position

    def press(self, context):
        corner = self.place(context)
        self.typed = ""
        if len(self.corners) >= 3 and corner is self.corners[0]:
            return self.close(context)
        if not self.corners or np.hypot(*(corner - self.corners[-1])) > editing.MIN_LENGTH:
            self.corners.append(corner)
        return None

    def confirm(self, context):
        return self.press(context) if self.typed else self.close(context)

    def close(self, context):
        if len(self.corners) < 3:
            self.report({"WARNING"}, "A piece needs at least 3 corners")
        elif drafting.crosses_itself(self.corners):
            self.report({"WARNING"}, "The outline crosses itself")
        else:
            return self.add_piece(context, editing.add_polygon, self.corners)
        return None

    def back(self, context):
        self.corners.pop()
        return None if self.corners else self.cancelled(context)

    def preview(self, context):
        drawing = pattern_editor.Drawing()
        corner = self.place(context)
        closing = len(self.corners) >= 3 and corner is self.corners[0]
        points = np.array(self.corners + [corner])
        bad = closing and drafting.crosses_itself(self.corners)
        drawing.lines.append((points, 2.0, _BAD if bad else _PREVIEW))
        drawing.points.append((points, 7.0, _PREVIEW))
        length = float(np.hypot(*(corner - self.corners[-1]))) if self.corners else 0.0
        if length > editing.MIN_LENGTH:
            text = self.typed or state.format_length(context, length)
            drawing.labels.append(((corner + self.corners[-1]) / 2.0, text))
        return drawing


class _ShapeTool(_DrawTool):
    """Shared by rectangle and ellipse tools for pieces and internal lines."""

    shape: EnumProperty(items=(
        ("RECTANGLE", "Rectangle", "Rectangular shape"),
        ("ELLIPSE", "Ellipse", "Elliptical shape"),
    ))

    status = ("Drag or click: opposite corner    Type: width x height    Shift: equal sides    "
              "Alt: from center    Ctrl: no snapping    Esc: cancel")
    typed_extra = "x"

    def begin(self, context):
        super().begin(context)
        self.start = None

    def snapped(self):
        if self.ctrl:
            return self.pointer
        return drafting.snap_to_points(self.pointer, self.targets, self.reach)[0]

    def corners(self, context):
        start = self.snapped() if self.start is None else self.start
        size = self.snapped() - start
        signs = np.where(size < 0, -1.0, 1.0)
        if self.shift:
            size = signs * np.abs(size).max()
        width, _, height = self.typed.partition("x")
        typed = [state.parse_length(context, text) for text in (width, height or width)]
        if typed[0] and typed[1]:
            size = signs * typed
        if self.alt:
            return start - size, start + size
        return start, start + size

    def press(self, context):
        if self.start is None:
            self.start = self.snapped()
            return None
        return self.confirm(context)

    def release(self, context):
        return self.confirm(context) if self.dragged else None

    def preview_color(self, context):
        return _PREVIEW

    def preview(self, context):
        drawing = pattern_editor.Drawing()
        if self.start is None:
            return drawing
        a, b = self.corners(context)
        low, high = np.minimum(a, b), np.maximum(a, b)
        if self.shape == "RECTANGLE":
            outline = np.array([low, (high[0], low[1]), high, (low[0], high[1]), low])
        else:
            angles = np.linspace(0.0, math.tau, 65)
            outline = (low + high) / 2 + np.column_stack([np.cos(angles), np.sin(angles)]) * (high - low) / 2
        drawing.lines.append((outline, 2.0, self.preview_color(context)))
        width, height = (state.format_length(context, v) for v in high - low)
        drawing.labels.append(((low + high) / 2.0, self.typed or f"{width} x {height}"))
        return drawing


class DESIGNBLENDER_OT_draw_shape(_ShapeTool, Operator):
    """Draw a rectangular or elliptical piece by dragging or clicking two corners"""

    bl_idname = "designblender.draw_shape"
    bl_label = "Draw Shape"
    bl_options = {"UNDO"}

    def confirm(self, context):
        add = editing.add_rectangle if self.shape == "RECTANGLE" else editing.add_ellipse
        try:
            return self.add_piece(context, add, *self.corners(context))
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return None


class _PieceTool:
    bl_space_type = "NODE_EDITOR"
    bl_context_mode = pattern_editor.TREE_TYPE
    bl_cursor = "CROSSHAIR"


class DrawPieceTool(_PieceTool, WorkSpaceTool):
    bl_idname = "designblender.draw_piece_tool"
    bl_label = "Draw Piece"
    bl_description = "Draw a piece by clicking its corners"
    bl_icon = "ops.gpencil.primitive_polyline"
    bl_keymap = ((DESIGNBLENDER_OT_draw_piece.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),)


class RectanglePieceTool(_PieceTool, WorkSpaceTool):
    bl_idname = "designblender.rectangle_piece_tool"
    bl_label = "Rectangle Piece"
    bl_description = "Draw a rectangular piece"
    bl_icon = "ops.gpencil.primitive_box"
    bl_keymap = ((DESIGNBLENDER_OT_draw_shape.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True},
                  {"properties": [("shape", "RECTANGLE")]}),)


class EllipsePieceTool(_PieceTool, WorkSpaceTool):
    bl_idname = "designblender.ellipse_piece_tool"
    bl_label = "Ellipse Piece"
    bl_description = "Draw an elliptical piece"
    bl_icon = "ops.gpencil.primitive_circle"
    bl_keymap = ((DESIGNBLENDER_OT_draw_shape.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True},
                  {"properties": [("shape", "ELLIPSE")]}),)


_CLASSES = (DESIGNBLENDER_OT_draw_piece, DESIGNBLENDER_OT_draw_shape)
_TOOLS = (DrawPieceTool, RectanglePieceTool, EllipsePieceTool)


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
