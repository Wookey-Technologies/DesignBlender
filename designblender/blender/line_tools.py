# SPDX-License-Identifier: Apache-2.0
"""Tools, panel and commands for internal lines and notches in the Pattern Editor."""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool

from ..core import curves, drafting, editing, lines, picking, symmetry
from . import draw_tools, pattern_editor, state, store
from .edit_tools import Command, PatternWorkSpaceTool, hover_keymap
from .pattern_tool import PatternTool

_FOLD_DIRECTIONS = (
    ("mountain", "Mountain", "Crease outward toward the front of the cloth", 0),
    ("valley", "Valley", "Crease inward away from the front of the cloth", 1),
)


def _selected_lines(garment):
    return [line for piece in garment.pieces for line in piece.lines if line.id in state.selection]


def _is_attachment(place):
    return isinstance(place, str) or isinstance(place[0], str)


def _pick_outline_snap(piece, pointer, reach):
    """Snap `pointer` to an outline point or edge of `piece` within `reach`, or None."""
    pointer = np.asarray(pointer, dtype=float)
    best_point = None
    for edge in piece.outline:
        pos = editing.to_table(piece, piece.points[edge.start])
        dist = float(np.hypot(*(pos - pointer)))
        if dist <= reach and (best_point is None or dist < best_point[0]):
            best_point = dist, edge.start, pos
    if best_point is not None:
        return best_point[1], best_point[2]

    best_edge = None
    for edge in piece.outline:
        curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        if (pointer < curve.min(axis=0) - reach).any() or (pointer > curve.max(axis=0) + reach).any():
            continue
        t, where, dist = curves.nearest(curve, pointer)
        if dist <= reach and (best_edge is None or dist < best_edge[0]):
            best_edge = dist, edge, curve, t, where
    if best_edge is not None:
        _, edge, curve, t, where = best_edge
        fraction = float(curves.t_to_fraction(curve, t))
        return (edge.id, fraction), where
    return None


def _pick_piece_at(garment, pointer, reach, snap):
    """Return the piece ID under `pointer` (including its outline if `snap`), or None."""
    if snap:
        best = None
        for piece in reversed(garment.pieces):
            snapped = _pick_outline_snap(piece, pointer, reach)
            if snapped is not None:
                rank = 0 if isinstance(snapped[0], str) else 1
                dist = float(np.hypot(*(snapped[1] - pointer)))
                if best is None or (rank, dist) < best[:2]:
                    best = rank, dist, piece.id
        if best is not None:
            return best[2]
    hit = picking.pick(garment, pointer, reach, kinds=("piece",))
    return None if hit is None else hit.id


# --- Drawing tools ------------------------------------------------------------


class DESIGNBLENDER_OT_draw_line(draw_tools._DrawTool, Operator):
    """Draw an open or closed internal line inside a piece"""

    bl_idname = "designblender.draw_line"
    bl_label = "Internal Line"
    bl_options = {"UNDO"}

    status = ("Click: add point    Enter or double-click: finish    First point: close    "
              "Type: length    Shift: 15° steps    Ctrl: no snapping    Backspace: undo point    Esc: cancel")

    def begin(self, context):
        garment = state.garment(context)
        if garment is None:
            return self.cancelled(context)
        self.piece_id = _pick_piece_at(garment, self.pointer, self.reach, not self.ctrl)
        if self.piece_id is None:
            return self.cancelled(context)
        super().begin(context)
        self.places = []
        self.points = []
        return None

    def place(self, context):
        """Return `(place_spec, table_position, closing)` for the next point."""
        piece = state.garment(context).piece(self.piece_id)
        if len(self.places) >= 3 and not _is_attachment(self.places[0]):
            if np.hypot(*(self.pointer - self.points[0])) <= self.reach:
                return None, self.points[0], True
        position = self.pointer
        if self.points and self.shift:
            position = drafting.snap_direction(self.points[-1], position)
        elif not self.ctrl:
            if not self.typed:
                snapped = _pick_outline_snap(piece, position, self.reach)
                if snapped is not None:
                    return snapped[0], snapped[1], False
            position, _ = drafting.snap_to_points(position, self.targets + self.points, self.reach)
            position = symmetry.snap_axis(piece, position, self.reach)
        length = self.typed_length(context)
        if self.points and length:
            position = drafting.at_distance(self.points[-1], position, length)
            return (float(position[0]), float(position[1])), position, False
        if self.shift and not self.ctrl:
            snapped = _pick_outline_snap(piece, position, self.reach)
            if snapped is not None:
                return snapped[0], snapped[1], False
        return (float(position[0]), float(position[1])), position, False

    def press(self, context):
        spec, pos, closing = self.place(context)
        had_typed = bool(self.typed)
        self.typed = ""
        if closing:
            return self.commit(context, closed=True)
        if not had_typed and len(self.places) >= 2 and np.hypot(*(self.pointer - self.points[-1])) <= self.reach:
            return self.commit(context, closed=False)
        if not self.points or np.hypot(*(pos - self.points[-1])) > editing.MIN_LENGTH:
            self.places.append(spec)
            self.points.append(np.asarray(pos, dtype=float))
        return None

    def confirm(self, context):
        return self.press(context) if self.typed else self.commit(context, closed=False)

    def commit(self, context, closed):
        root = state.root(context)
        garment = store.load(root)
        try:
            line_id = lines.add_line(garment, self.piece_id, self.places, closed=closed)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return None
        store.save(root, garment)
        state.garment(context)
        state.selection.clear()
        state.selection.add(line_id)
        return self.finish(context)

    def back(self, context):
        self.places.pop()
        self.points.pop()
        return None if self.places else self.cancelled(context)

    def _preview_bad(self, garment, spec, pos, closing):
        try:
            if closing:
                lines.check_line(garment, self.piece_id, self.places, closed=True)
            elif self.places:
                if np.hypot(*(pos - self.points[-1])) <= editing.MIN_LENGTH:
                    if len(self.places) >= 2:
                        lines.check_line(garment, self.piece_id, self.places, closed=False)
                else:
                    lines.check_line(garment, self.piece_id, self.places + [spec], closed=False)
        except editing.EditError:
            return True
        return False

    def preview(self, context):
        drawing = pattern_editor.Drawing()
        garment = state.garment(context)
        spec, pos, closing = self.place(context)
        points = np.array(self.points + [pos])
        color = draw_tools.BAD if self._preview_bad(garment, spec, pos, closing) else draw_tools.PREVIEW
        drawing.lines.append((points, 2.0, color))
        drawing.points.append((points, 7.0, color))
        length = float(np.hypot(*(pos - self.points[-1]))) if self.points else 0.0
        if length > editing.MIN_LENGTH:
            text = self.typed or state.format_length(context, length)
            drawing.labels.append(((pos + self.points[-1]) / 2.0, text))
        return drawing


class DESIGNBLENDER_OT_draw_line_shape(draw_tools._ShapeTool, Operator):
    """Draw a rectangular or elliptical internal line inside a piece"""

    bl_idname = "designblender.draw_line_shape"
    bl_label = "Draw Internal Shape"
    bl_options = {"UNDO"}

    def begin(self, context):
        garment = state.garment(context)
        hit = garment and picking.pick(garment, self.pointer, self.reach, kinds=("piece",))
        if hit is None:
            return self.cancelled(context)
        self.piece_id = hit.id
        super().begin(context)
        return None

    def _curves(self, context):
        a, b = self.corners(context)
        return editing.rectangle_curves(a, b) if self.shape == "RECTANGLE" else editing.ellipse_curves(a, b)

    def preview_color(self, context):
        try:
            lines.check_curved_line(state.garment(context), self.piece_id, self._curves(context))
        except editing.EditError:
            return draw_tools.BAD
        return draw_tools.PREVIEW

    def confirm(self, context):
        root = state.root(context)
        garment = store.load(root)
        add = lines.add_rectangle if self.shape == "RECTANGLE" else lines.add_ellipse
        try:
            line_id = add(garment, self.piece_id, *self.corners(context))
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return None
        store.save(root, garment)
        state.garment(context)
        state.selection.clear()
        state.selection.add(line_id)
        return self.finish(context)


# --- Notch tool ---------------------------------------------------------------


class DESIGNBLENDER_OT_notch(PatternTool, Operator):
    """Click an edge to add a notch, or drag an existing notch along its edge"""

    bl_idname = "designblender.notch"
    bl_label = "Notch"
    bl_options = {"UNDO"}

    status = ("Click edge: add notch    Drag notch: slide along edge    "
              "Type: distance from nearer end    Esc: cancel")

    def begin(self, context):
        garment = state.garment(context)
        hit = garment and picking.pick(garment, self.pointer, self.reach, kinds=("notch", "edge"))
        if hit is None:
            return self.cancelled(context)
        self.base = None
        self.piece_id = hit.piece
        if hit.kind == "notch":
            piece = garment.piece(hit.piece)
            notch = next(n for n in piece.notches if n.id == hit.id)
            self.notch_id = notch.id
            self.edge_id = notch.edge
            state.selection.clear()
            state.selection.add(notch.id)
        else:
            self.notch_id = None
            self.edge_id = hit.id
        piece, edge = garment.edge_owners()[self.edge_id]
        self.curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        self.length = curves.length(self.curve)
        return None

    def fraction(self, context):
        t, _, _ = curves.nearest(self.curve, self.pointer)
        fraction = float(curves.t_to_fraction(self.curve, t))
        typed = self.typed_length(context)
        if typed is not None and self.length > 0.0:
            part = min(max(typed / self.length, 0.0), 1.0)
            return part if fraction <= 0.5 else 1.0 - part
        piece = state.garment(context).edge_owners()[self.edge_id][0]
        if (not self.ctrl and piece.symmetry is not None
                and piece.symmetry[self.edge_id] == self.edge_id and abs(fraction - .5) * self.length <= self.reach):
            return .5
        return fraction

    def move(self, context):
        if self.notch_id and self.dragged and self.base is None:
            self.base = store.load(state.root(context))

    def release(self, context):
        if self.notch_id and not self.dragged and not self.typed:
            return self.cancelled(context)
        root = state.root(context)
        garment = store.load(root)
        position = self.fraction(context)
        try:
            if self.notch_id:
                lines.move_notch(garment, self.notch_id, position)
                target = self.notch_id
            else:
                target = lines.add_notch(garment, self.edge_id, position)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return self.cancelled(context)
        state.set_preview(None)
        store.save(root, garment)
        state.garment(context)
        state.selection.clear()
        state.selection.add(target)
        return self.finish(context)

    confirm = release

    def preview(self, context):
        position = self.fraction(context)
        if self.notch_id and self.base is not None:
            preview = editing.copy_pieces(self.base, [self.piece_id])
            lines.move_notch(preview, self.notch_id, position)
            state.set_preview(preview)
        drawing = pattern_editor.Drawing()
        tick, where, offset = pattern_editor.notch_tick(self.curve, position)
        if self.notch_id is None:
            drawing.lines.append((tick, 3.0, draw_tools.PREVIEW))
        distance = min(position, 1.0 - position) * self.length
        drawing.labels.append((where + offset, self.typed or state.format_length(context, distance)))
        return drawing

    def _clean_up(self, context):
        state.set_preview(None)
        super()._clean_up(context)


# --- Line panel and command ---------------------------------------------------


def _get_hole(_self):
    garment = state.garment(bpy.context)
    selected = _selected_lines(garment) if garment is not None else []
    return bool(selected) and all(line.hole for line in selected)


def _set_hole(_self, value):
    root = state.root(bpy.context)
    if root is None:
        return
    garment = store.load(root)
    ids = [line.id for line in _selected_lines(garment)]
    if not ids:
        return
    try:
        lines.set_hole(garment, ids, bool(value))
    except editing.EditError:
        return
    store.save(root, garment)
    state.garment(bpy.context)
    state.redraw(bpy.context)


def _get_fold_angle(_self):
    garment = state.garment(bpy.context)
    selected = _selected_lines(garment) if garment is not None else []
    return selected[0].fold.angle if selected else 0.0


def _set_fold_angle(_self, value):
    root = state.root(bpy.context)
    if root is None:
        return
    garment = store.load(root)
    selected = _selected_lines(garment)
    if not selected:
        return
    try:
        lines.set_fold(garment, [line.id for line in selected], float(value), selected[0].fold.direction)
    except editing.EditError:
        return
    store.save(root, garment)
    state.garment(bpy.context)
    state.redraw(bpy.context)


def _get_fold_direction(_self):
    garment = state.garment(bpy.context)
    selected = _selected_lines(garment) if garment is not None else []
    if not selected:
        return 0
    return 1 if selected[0].fold.direction == "valley" else 0


def _set_fold_direction(_self, value):
    root = state.root(bpy.context)
    if root is None:
        return
    garment = store.load(root)
    selected = _selected_lines(garment)
    if not selected:
        return
    direction = "valley" if value == 1 else "mountain"
    try:
        lines.set_fold(garment, [line.id for line in selected], selected[0].fold.angle, direction)
    except editing.EditError:
        return
    store.save(root, garment)
    state.garment(bpy.context)
    state.redraw(bpy.context)


class LineSettings(PropertyGroup):
    hole: BoolProperty(
        name="Hole",
        description="Cut the cloth inside the selected closed internal lines",
        get=_get_hole,
        set=_set_hole,
    )
    fold_angle: FloatProperty(
        name="Fold Angle",
        description="Crease angle along the selected internal lines",
        subtype="ANGLE",
        unit="ROTATION",
        min=0.0,
        max=math.pi,
        step=100,
        precision=5,
        get=_get_fold_angle,
        set=_set_fold_angle,
    )
    fold_direction: EnumProperty(
        name="Fold Direction",
        description="Which way the fold creases, seen from the front of the cloth",
        items=_FOLD_DIRECTIONS,
        get=_get_fold_direction,
        set=_set_fold_direction,
    )


class DESIGNBLENDER_OT_line_to_piece(Command, Operator):
    """Make a new piece with the shape of the selected closed internal line"""

    bl_idname = "designblender.line_to_piece"
    bl_label = "Make Piece"

    @classmethod
    def poll(cls, context):
        if not super().poll(context):
            return False
        return any(line.closed for line in _selected_lines(state.garment(context)))

    def change(self, garment):
        closed = [line.id for line in _selected_lines(garment) if line.closed]
        if not closed:
            raise editing.EditError("Select a closed internal line first")
        self._created = [lines.line_to_piece(garment, line_id) for line_id in closed]

    def execute(self, context):
        result = super().execute(context)
        if result == {"FINISHED"}:
            state.selection.clear()
            state.selection.update(self._created)
            state.redraw(context)
        return result


class DESIGNBLENDER_PT_line(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Line"

    @classmethod
    def poll(cls, context):
        garment = state.garment(context) if pattern_editor.is_pattern_editor(context) else None
        return garment is not None and bool(_selected_lines(garment))

    def draw(self, context):
        layout = self.layout
        garment = state.garment(context)
        selected = _selected_lines(garment)
        settings = context.scene.designblender_line
        if len(selected) > 1:
            layout.label(text=f"{len(selected)} lines selected")
        hole_row = layout.row()
        hole_row.enabled = all(line.closed for line in selected)
        hole_row.prop(settings, "hole")
        fold = layout.column()
        fold.enabled = not any(line.hole for line in selected)
        fold.prop(settings, "fold_angle")
        fold.row().prop(settings, "fold_direction", expand=True)
        from . import fold_tools
        fold_tools.draw_button(fold)
        layout.operator(DESIGNBLENDER_OT_line_to_piece.bl_idname)


# --- Registration -------------------------------------------------------------


class _LineTool(PatternWorkSpaceTool):
    bl_cursor = "CROSSHAIR"


class DrawLineTool(_LineTool, WorkSpaceTool):
    bl_idname = "designblender.draw_line_tool"
    bl_label = "Internal Line"
    bl_description = "Draw an open or closed internal line inside a piece"
    bl_icon = "ops.gpencil.primitive_line"
    bl_keymap = ((DESIGNBLENDER_OT_draw_line.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),)


class RectangleLineTool(_LineTool, WorkSpaceTool):
    bl_idname = "designblender.rectangle_line_tool"
    bl_label = "Internal Rectangle"
    bl_description = "Draw a rectangular internal line inside a piece"
    bl_icon = "ops.mesh.inset"
    bl_keymap = ((DESIGNBLENDER_OT_draw_line_shape.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True},
                  {"properties": [("shape", "RECTANGLE")]}),)


class EllipseLineTool(_LineTool, WorkSpaceTool):
    bl_idname = "designblender.ellipse_line_tool"
    bl_label = "Internal Ellipse"
    bl_description = "Draw an elliptical internal line inside a piece"
    bl_icon = "ops.gpencil.primitive_arc"
    bl_keymap = ((DESIGNBLENDER_OT_draw_line_shape.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True},
                  {"properties": [("shape", "ELLIPSE")]}),)


class NotchTool(_LineTool, WorkSpaceTool):
    bl_idname = "designblender.notch_tool"
    bl_label = "Notch"
    bl_description = "Click an edge to add a notch, or drag an existing notch along its edge"
    bl_icon = "ops.mesh.bisect"
    bl_keymap = (
        (DESIGNBLENDER_OT_notch.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        hover_keymap("NOTCH"),
    )


_CLASSES = (
    LineSettings,
    DESIGNBLENDER_OT_draw_line,
    DESIGNBLENDER_OT_draw_line_shape,
    DESIGNBLENDER_OT_notch,
    DESIGNBLENDER_OT_line_to_piece,
    DESIGNBLENDER_PT_line,
)
_TOOLS = (DrawLineTool, RectangleLineTool, EllipseLineTool, NotchTool)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_line = PointerProperty(type=LineSettings)
    for i, tool in enumerate(_TOOLS):
        bpy.utils.register_tool(tool, separator=i == 0)


def unregister():
    for tool in reversed(_TOOLS):
        bpy.utils.unregister_tool(tool)
    del bpy.types.Scene.designblender_line
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
