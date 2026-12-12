# SPDX-License-Identifier: Apache-2.0
"""Tools and commands that select and change pieces in the Pattern Editor."""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty
from bpy.types import Operator, WorkSpaceTool

from ..core import attachments, buttons, curves, drafting, editing, graphics, lines, picking, sewing, sizes, stitches, trims
from ..core.document import piece_edges
from . import mirror_sewing, pattern_editor, state, store
from .pattern_tool import PatternTool

_GUIDE = (1.0, 0.7, 0.3, 0.7)
_HANDLES = ("start_handle", "end_handle")
_SHAPE_KINDS = (*_HANDLES, "point", "notch", "edge")

_LEVEL = EnumProperty(items=(
    ("PIECE", "Pieces", "Whole pieces"),
    ("SHAPE", "Shape", "Points, edges and curve handles"),
    ("SEAM", "Seams", "Seams"),
    ("NOTCH", "Notches", "Edges and notches"),
    ("ATTACHMENT", "Attachments", "Held bands inside the cloth"),
    ("STITCH", "Topstitching", "Thread rows"),
    ("TRIM", "Piping and Binding", "Cords and folded fabric strips"),
    ("BUTTON", "Buttons", "Buttons and buttonholes"),
))


def _pick(garment, pointer, reach, level):
    if level == "BUTTON":
        return buttons.pick(garment, pointer, reach)
    if level == "SHAPE":
        part = buttons.pick(garment, pointer, reach)
        if part:
            return part
    if level == "TRIM":
        return trims.pick(garment, pointer, reach)
    if level == "STITCH":
        return stitches.pick(garment, pointer, reach)
    if level == "ATTACHMENT":
        return picking.pick_attachment(garment, pointer)
    if level == "SEAM":
        return sewing.pick_seam(garment, pointer, reach, state.selection)
    if level == "NOTCH":
        hit = picking.pick(garment, pointer, reach, state.selection, ("notch", "edge"))
        if hit is not None and hit.kind == "edge":
            return picking.Hit("notch_place", hit.id, hit.piece, hit.position, hit.fraction)
        return hit
    kinds = ("line", "piece") if level == "PIECE" else _SHAPE_KINDS
    hit = picking.pick(garment, pointer, reach, state.selection, kinds)
    return hit or ((trims.pick(garment, pointer, reach) or stitches.pick(garment, pointer, reach) or picking.pick_attachment(garment, pointer))
                   if level == "SHAPE" else None)


def _selected_points(garment):
    """IDs of selected points and of the ends of selected edges and lines."""
    result = set()
    for piece in garment.pieces:
        result |= state.selection & set(piece.points)
        edges = [e for e in piece_edges(piece) if e.id in state.selection]
        edges += [e for line in piece.lines if line.id in state.selection for e in line.edges]
        result |= {point for edge in edges for point in (edge.start, edge.end)}
    return result


# --- Changes that follow the mouse --------------------------------------------
#
# Each has apply(context, tool), which returns the changed garment to show or
# save, and draw(context, tool), which returns a Drawing to show on top. They
# read the pointer, modifier keys and typed text from the running PatternTool.


class Transform:
    """Moves, turns or scales the selected pieces and points."""

    def __init__(self, garment, mode, start):
        self.base, self.mode, self.start = garment, mode, start
        self.axis = None  # 0 or 1 when locked to X or Y
        self.label = ""
        self.pieces = [p.id for p in garment.pieces if p.id in state.selection]
        self.parts = [x.id for p in garment.pieces if p.id not in self.pieces
                      for x in buttons.items(p) if x.id in state.selection]
        self.points = _selected_points(garment)
        for piece_id in self.pieces:
            self.points -= set(garment.piece(piece_id).points)
        # In a symmetric piece the half nearest the pointer leads, so name its points first.
        places = {i: editing.to_table(p, p.points[i]) for p in garment.pieces for i in p.points if i in self.points}
        self.ordered = sorted(places, key=lambda i: (np.hypot(*(places[i] - start)), i))

        # A shape-linked partner moves too, so it is nothing to snap to.
        moving, targets, guides, self.touched = [], [], [], []
        for piece in garment.pieces:
            places = dict(zip(piece.points, editing.to_table(piece, list(piece.points.values()))))
            own = set(piece.points) if piece.id in self.pieces else self.points & set(piece.points)
            part_positions = [editing.to_table(piece, x.position) for x in buttons.items(piece) if x.id in self.parts]
            moving += [places[i] for i in places if i in own] + part_positions
            if own or part_positions:
                self.touched.append(piece.id)
            link = editing.linked_partner(garment, piece)
            if link and not self.points.isdisjoint(link[1].points):
                continue
            if piece.symmetry is not None:
                own |= {piece.symmetry[i] for i in own}
            beside = {i for e in piece_edges(piece) if own & {e.start, e.end} for i in (e.start, e.end)}
            guides += [places[i] for i in places if i not in own]
            targets += [places[i] for i in places if i not in own and i not in beside]
        self.moving, self.targets, self.guides = moving, targets, guides
        if moving:
            self.pivot = (np.min(moving, axis=0) + np.max(moving, axis=0)) / 2.0

    def key(self, event):
        if event.type in {"X", "Y"} and self.mode != "ROTATE":
            axis = "XY".index(event.type)
            self.axis = None if self.axis == axis else axis

    def apply(self, context, tool):
        offset, matrix, angle, scale = np.zeros(2), np.eye(2), 0.0, None
        if self.mode == "MOVE":
            offset = self._offset(context, tool)
            x, y = (state.format_length(context, v) for v in offset)
            self.label = f"{x}, {y}"
        elif self.mode == "ROTATE":
            angle = self._angle(tool)
            c, s = math.cos(angle), math.sin(angle)
            matrix = np.array([[c, -s], [s, c]])
            self.label = f"{math.degrees(angle):.1f}°"
        else:
            scale = self._scale(tool)
            matrix = np.diag(scale)
            self.label = f"{scale[0]:.3f} x {scale[1]:.3f}"
        garment = editing.copy_pieces(self.base, self.touched)
        if self.mode == "MOVE":
            editing.move_pieces(garment, self.pieces, offset)
        elif self.mode == "ROTATE":
            editing.rotate_pieces(garment, self.pieces, angle, self.pivot)
        else:
            editing.scale_pieces(garment, self.pieces, scale, self.pivot)
        if self.points:
            editing.transform_points(garment, self.ordered, offset, matrix, self.pivot)
        if self.parts:
            self.omitted = buttons.transform_selected(garment, self.parts, matrix, self.pivot, offset, angle)
        return garment

    def finish_changes(self, garment, tool):
        if getattr(self, 'omitted', None):
            bpy.ops.designblender._fabric_report('EXEC_DEFAULT',
                message='Parts that would leave the cloth stayed in place: ' + ', '.join(self.omitted))

    def _offset(self, context, tool):
        offset = tool.pointer - self.start
        if self.axis is not None:
            offset[1 - self.axis] = 0.0
        elif tool.shift:
            offset = drafting.snap_direction(np.zeros(2), offset)
        length = tool.typed_length(context)
        if length is not None:
            if self.axis is not None:
                offset[self.axis] = length
                return offset
            return drafting.at_distance(np.zeros(2), offset, length)
        if tool.ctrl or (tool.shift and self.axis is None):
            return offset
        snapped = drafting.snap_move(self.moving, offset, self.targets, self.guides, tool.reach)
        if self.axis is not None:
            snapped[1 - self.axis] = 0.0
        return snapped

    def _angle(self, tool):
        before, after = self.start - self.pivot, tool.pointer - self.pivot
        angle = math.atan2(after[1], after[0]) - math.atan2(before[1], before[0])
        angle = math.remainder(angle, math.tau)
        typed = _number(tool.typed)
        if typed is not None:
            return math.copysign(math.radians(typed), angle)
        if tool.shift:
            return round(angle / drafting.ANGLE_STEP) * drafting.ANGLE_STEP
        return angle

    def _scale(self, tool):
        before, after = np.hypot(*(self.start - self.pivot)), np.hypot(*(tool.pointer - self.pivot))
        ratio = _number(tool.typed) or after / max(before, tool.reach)
        if tool.shift and not tool.typed:
            ratio = round(ratio * 20) / 20
        ratio = max(ratio, 0.01)
        return [1.0 if self.axis == 1 else ratio, 1.0 if self.axis == 0 else ratio]

    def draw(self, context, tool):
        drawing = pattern_editor.Drawing()
        if self.mode != "MOVE":
            drawing.lines.append((np.array([self.pivot, tool.pointer]), 1.0, _GUIDE))
        drawing.labels.append((tool.pointer + (0.0, tool.reach * 2), tool.typed or self.label))
        return drawing


class HandleDrag:
    """Moves one handle of a curved edge."""

    def __init__(self, garment, hit, start):
        self.base, self.hit, self.start = garment, hit, start
        self.touched = [hit.piece]
        piece, edge = garment.edge_owners()[hit.id]
        at_start = hit.kind == "start_handle"
        curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        self.corner = curve[0 if at_start else 3]
        corner_id = edge.start if at_start else edge.end
        # Directions worth snapping to: level, plumb, and smoothly on from the
        # edges that meet here.
        self.directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        for other in piece_edges(piece):
            if other.id == edge.id or (piece.symmetry is not None and other.id == piece.symmetry[edge.id]):
                continue
            curve = editing.to_table(piece, editing.edge_curve(piece, other))
            if other.start == corner_id:
                self.directions.append(-curves.tangent(curve, 0.0))
            if other.end == corner_id:
                self.directions.append(curves.tangent(curve, 1.0))

    def key(self, event):
        pass

    def apply(self, context, tool):
        position = np.array(self.hit.position) + tool.pointer - self.start
        self.snapped = False
        if tool.shift:
            position = drafting.snap_direction(self.corner, position)
        elif not tool.ctrl:
            position, self.snapped = drafting.snap_to_rays(
                self.corner, position, self.directions, tool.reach)
        length = tool.typed_length(context)
        if length:
            position = drafting.at_distance(self.corner, position, length)
        self.position = position
        garment = editing.copy_pieces(self.base, self.touched)
        piece = garment.piece(self.hit.piece)
        corner, end = editing.to_local(piece, [self.corner, position])
        editing.set_handles(garment, self.hit.id, **{self.hit.kind: end - corner})
        return garment

    def draw(self, context, tool):
        drawing = pattern_editor.Drawing()
        if self.snapped:
            beyond = self.corner + (self.position - self.corner) * 1.5
            drawing.lines.append((np.array([self.corner, beyond]), 1.0, _GUIDE))
        if tool.typed:
            drawing.labels.append((self.position + (0.0, tool.reach * 2), tool.typed))
        return drawing


class Bend:
    """Bends an edge so that the grabbed place follows the pointer."""

    def __init__(self, garment, hit, start):
        self.base, self.hit, self.start = garment, hit, start
        self.touched = [hit.piece]

    def key(self, event):
        pass

    def apply(self, context, tool):
        garment = editing.copy_pieces(self.base, self.touched)
        editing.bend_edge(garment, self.hit.id, self.hit.fraction, tool.pointer - self.start)
        return garment

    def draw(self, context, tool):
        return None


def _number(text):
    try:
        return float(text)
    except ValueError:
        return None


# --- Tools --------------------------------------------------------------------


class _EditTool(PatternTool):
    """Runs one of the changes above and saves it. `action` is the change."""

    action = None

    def key(self, context, event):
        if not self.typed and event.unicode in {'-', '+'}:
            self.typed = event.unicode
            return None
        if self.action:
            self.action.key(event)

    def preview(self, context):
        if not self.action:
            return None
        with sizes.preview():
            state.set_preview(self.action.apply(context, self), print_piece=getattr(self.action, 'print_piece', None))
        return self.action.draw(context, self)

    def save(self, context):
        try:
            garment = self.action.apply(context, self)
            if hasattr(self.action, "finish_changes"):
                self.action.finish_changes(garment, self)
            editing.check_edges(garment, self.action.touched)
            store.save(state.root(context), garment)
        except ValueError as error:
            self.report({"WARNING"}, str(error))
            return self.cancelled(context)
        state.set_preview(None)
        return self.finish(context)

    def _clean_up(self, context):
        state.set_preview(None)
        super()._clean_up(context)


class DESIGNBLENDER_OT_transform(_EditTool, Operator):
    """Move, turn or scale the selection"""

    bl_idname = "designblender.transform"
    bl_label = "Transform"
    bl_options = {"UNDO"}

    mode: EnumProperty(items=(("MOVE", "Move", ""), ("ROTATE", "Rotate", ""), ("SCALE", "Scale", "")))
    duplicate: BoolProperty(
        name="Duplicate", description="Move copies of the selected pieces", options={"SKIP_SAVE"})

    status = ("Click or Enter: confirm    X/Y: signed axis distance; free move: pointer direction    Type: distance, degrees or factor    "
              "Shift: steps    Ctrl: no snapping    Esc: cancel")

    @classmethod
    def poll(cls, context):
        return super().poll(context) and state.garment(context) is not None and bool(state.selection)

    def begin(self, context):
        garment = store.load(state.root(context))
        self.selected = set(state.selection)
        from .graphic_tools import selected_graphic, GraphicDrag
        graphic = selected_graphic(garment)
        if graphic:
            graphic_id = graphics.duplicate_graphic(garment, graphic[1].id).id if self.duplicate else graphic[1].id
            state.selection.clear()
            state.selection.add(graphic_id)
            self.action = GraphicDrag(garment, graphic_id, self.pointer, self.mode)
            return None
        if self.duplicate and any(x.id in state.selection for p in garment.pieces for x in buttons.items(p)):
            copied = buttons.duplicate(garment, state.selection)
            state.selection.clear()
            state.selection.update(copied)
        elif self.duplicate:
            chosen = [p.id for p in garment.pieces if p.id in state.selection]
            if not chosen:
                self.report({"WARNING"}, "Select the pieces to duplicate")
                return self.cancelled(context)
            copies = editing.duplicate_pieces(garment, chosen, (0.0, 0.0))
            state.selection.clear()
            state.selection.update(piece.id for piece in copies)
        action = Transform(garment, self.mode, self.pointer)
        if not action.moving:
            return self.cancelled(context)
        self.action = action
        return None

    def press(self, context):
        return self.save(context)

    confirm = press

    def cancelled(self, context):
        result = super().cancelled(context)
        state.selection.clear()
        state.selection.update(self.selected)
        return result


class DESIGNBLENDER_OT_edit(_EditTool, Operator):
    """Click to select, drag to move"""

    bl_idname = "designblender.edit"
    bl_label = "Select and Move"
    bl_options = {"UNDO"}

    level: _LEVEL

    status = ("Drag: move, or select with a box    X/Y: signed axis distance; free move: pointer direction    Type: distance    "
              "Shift: 15° steps    Ctrl: no snapping    Esc: cancel")

    def begin(self, context):
        self.boxed = False
        if state.garment(context) is None:
            return self.cancelled(context)
        return None

    def press(self, context):
        self.start = self.pointer
        self.extend = self.shift
        self.hit = _pick(state.garment(context), self.pointer, self.reach, self.level)
        self.line_under_piece = None
        if self.hit is not None and self.hit.kind == "line" and self.hit.piece in state.selection and not self.extend:
            self.line_under_piece = self.hit.id
            self.hit = picking.Hit("piece", self.hit.piece, self.hit.piece, self.hit.position)
        self.was_selected = self.hit is not None and self.hit.id in state.selection
        if self.hit is not None and not self.was_selected:
            if not self.extend:
                state.selection.clear()
            state.selection.add(self.hit.id)

    def move(self, context):
        if not self.dragged or self.action or self.boxed:
            return
        if self.hit is None:
            self.boxed = True
            return
        garment = store.load(state.root(context))
        if self.hit.kind in _HANDLES:
            self.action = HandleDrag(garment, self.hit, self.start)
        elif self.hit.kind not in {"notch", "attachment", "stitch"}:
            self.action = Transform(garment, "MOVE", self.start)

    def release(self, context):
        if self.action:
            return self.save(context)
        if self.boxed:
            found = picking.pick_box(
                state.garment(context), self.start, self.pointer,
                ("piece",) if self.level == "PIECE" else ("point", "edge"))
            if self.level == 'BUTTON':
                low, high = np.minimum(self.start, self.pointer), np.maximum(self.start, self.pointer)
                found = [x.id for p in state.garment(context).pieces for x in buttons.items(p)
                         if np.all(editing.to_table(p, x.position) >= low)
                         and np.all(editing.to_table(p, x.position) <= high)]
            if not self.extend:
                state.selection.clear()
            state.selection.update(found)
        elif self.hit is None:
            if not self.extend:
                state.selection.clear()
        elif self.was_selected and self.hit.kind not in _HANDLES:
            if self.extend:
                state.selection.discard(self.hit.id)
            else:
                state.selection.clear()
                target = self.line_under_piece or (self.hit.piece if self.hit.kind == "line" else self.hit.id)
                state.selection.add(target)
        # Selection is not part of undo, so this must not add an undo step.
        return self.cancelled(context)

    confirm = release

    def preview(self, context):
        if not self.boxed:
            return super().preview(context)
        (x0, y0), (x1, y1) = self.start, self.pointer
        outline = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
        return pattern_editor.Drawing(lines=[(outline, 1.0, _GUIDE)])


class DESIGNBLENDER_OT_edit_curve(_EditTool, Operator):
    """Drag an edge to bend it, or drag a handle of the selected edge"""

    bl_idname = "designblender.edit_curve"
    bl_label = "Edit Curve"
    bl_options = {"UNDO"}

    status = "Drag: bend the edge    Handles: Shift 15° steps, Ctrl no snapping    Esc: cancel"

    def begin(self, context):
        if state.garment(context) is None:
            return self.cancelled(context)
        return None

    def press(self, context):
        self.start = self.pointer
        self.hit = picking.pick(
            state.garment(context), self.pointer, self.reach, state.selection, (*_HANDLES, "edge"))
        state.selection.clear()
        if self.hit is None:
            return self.cancelled(context)
        state.selection.add(self.hit.id)
        return None

    def move(self, context):
        if self.dragged and not self.action:
            change = HandleDrag if self.hit.kind in _HANDLES else Bend
            self.action = change(store.load(state.root(context)), self.hit, self.start)

    def release(self, context):
        return self.save(context) if self.action else self.cancelled(context)

    confirm = release


class DESIGNBLENDER_OT_add_point(PatternTool, Operator):
    """Add a point on an edge without changing its shape"""

    bl_idname = "designblender.add_point"
    bl_label = "Add Point"
    bl_options = {"UNDO"}

    status = ("Release: add the point    Type: distance from the nearer end    "
              "Ctrl: do not snap to the middle    Esc: cancel")

    def begin(self, context):
        garment = state.garment(context)
        hit = garment and picking.pick(garment, self.pointer, self.reach, kinds=("edge",))
        if not hit:
            return self.cancelled(context)
        self.edge = hit.id
        piece, edge = garment.edge_owners()[hit.id]
        self.curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        self.length = curves.length(self.curve)
        return None

    def fraction(self, context):
        t, _, _ = curves.nearest(self.curve, self.pointer)
        fraction = float(curves.t_to_fraction(self.curve, t))
        typed = self.typed_length(context)
        if typed is not None:
            part = min(typed / self.length, 1.0)
            return part if fraction <= 0.5 else 1.0 - part
        if not self.ctrl and abs(fraction - 0.5) * self.length <= self.reach:
            return 0.5
        return fraction

    def release(self, context):
        garment = store.load(state.root(context))
        try:
            point, _ = editing.split_edge(garment, self.edge, self.fraction(context))
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return self.cancelled(context)
        store.save(state.root(context), garment)
        state.garment(context)
        state.selection.clear()
        state.selection.add(point)
        return self.finish(context)

    confirm = release

    def preview(self, context):
        fraction = self.fraction(context)
        t = float(curves.fraction_to_t(self.curve, fraction))
        drawing = pattern_editor.Drawing()
        drawing.points.append((np.array([curves.evaluate(self.curve, t)]), 9.0, _GUIDE))
        for low, high in ((0.0, fraction), (fraction, 1.0)):
            middle = float(curves.fraction_to_t(self.curve, (low + high) / 2.0))
            length = state.format_length(context, (high - low) * self.length)
            drawing.labels.append((curves.evaluate(self.curve, middle), length))
        return drawing


class DESIGNBLENDER_OT_hover(Operator):
    """Highlight what is under the pointer"""

    bl_idname = "designblender.hover"
    bl_label = "Highlight"
    bl_options = {"INTERNAL"}

    level: _LEVEL

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context)

    def invoke(self, context, event):
        garment = state.garment(context)
        hit = None
        if garment is not None:
            pointer = pattern_editor.to_table(context.region, event.mouse_region_x, event.mouse_region_y)
            hit = _pick(garment, pointer, pattern_editor.snap_distance(context), self.level)
        if self.level == "NOTCH":
            if hit != state.hover:
                state.hover = hit
                context.area.tag_redraw()
        else:
            # The place along an edge changes with every move but is not shown.
            shown = hit and (hit.kind, hit.id)
            if shown != (state.hover and (state.hover.kind, state.hover.id)):
                state.hover = hit
                context.area.tag_redraw()
        return {"PASS_THROUGH"}


# --- Commands -----------------------------------------------------------------


class Command:
    """Mix into an Operator that changes the garment at once, in change(garment)."""

    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        in_view = context.space_data is not None and context.space_data.type == "VIEW_3D" and context.mode == "OBJECT"
        return (pattern_editor.is_pattern_editor(context) or in_view) and state.garment(context) is not None

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        try:
            self.change(garment)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        store.save(root, garment)
        state.hover = None
        state.garment(context)  # drops IDs that are gone from the selection
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_OT_delete(Command, Operator):
    """Delete the selected pieces, points, internal lines, notches and seams"""

    bl_idname = "designblender.delete"
    bl_label = "Delete"

    def change(self, garment):
        parts = [x.id for p in garment.pieces for x in buttons.items(p) if x.id in state.selection]
        buttons.delete(garment, parts)
        artwork = [g.id for p in garment.pieces for g in p.graphics if g.id in state.selection]
        for graphic_id in artwork:
            graphics.delete_graphic(garment, graphic_id)
        mirrored = set(mirror_sewing.images(garment, state.selection))
        seams = {s.id for s in garment.seams} & mirrored
        sewing.delete_seams(garment, seams)
        held = {a.id for a in garment.attachments} & mirrored
        attachments.delete_attachments(garment, held)
        thread = {s.id for s in garment.stitches} & mirrored
        stitches.delete_stitches(garment, thread)
        trim = {s.id for s in garment.trims} & state.selection
        trims.delete_trims(garment, trim)
        pieces = [p.id for p in garment.pieces if p.id in state.selection]
        editing.delete_pieces(garment, pieces)
        # Shape-linked partners lose the same parts, so look again each time.
        removed_lines = points = 0
        for item in sorted(state.selection):
            if any(line.id == item for p in garment.pieces for line in p.lines):
                editing.delete_line(garment, item)
                removed_lines += 1
        notches = {n.id for p in garment.pieces for n in p.notches} & state.selection
        lines.delete_notches(garment, notches)
        for item in sorted(state.selection):
            if any(item in p.points for p in garment.pieces):
                editing.delete_point(garment, item)
                points += 1
        if not (parts or artwork or seams or held or thread or trim or pieces or removed_lines or notches or points):
            raise editing.EditError("Select pieces, points, internal lines, notches, seams, attachments or topstitching to delete")


class DESIGNBLENDER_OT_toggle_curve(Command, Operator):
    """Switch the selected edges between straight and curved"""

    bl_idname = "designblender.toggle_curve"
    bl_label = "Straight or Curved"

    def change(self, garment):
        edges = [edge for _, edge in garment.edge_owners().values() if edge.id in state.selection]
        if not edges:
            raise editing.EditError("Select edges to make straight or curved")
        curved = any(edge.start_handle is None for edge in edges)
        for edge in edges:
            editing.set_curved(garment, edge.id, curved)


class DESIGNBLENDER_OT_select_all(Operator):
    """Select everything, or nothing"""

    bl_idname = "designblender.select_all"
    bl_label = "Select All"

    action: EnumProperty(items=(("SELECT", "Select", ""), ("DESELECT", "Deselect", "")))

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def execute(self, context):
        state.selection.clear()
        if self.action == "SELECT":
            tool = context.workspace.tools.from_space_node()
            shape = tool is not None and tool.idname == EditShapeTool.bl_idname
            for piece in state.garment(context).pieces:
                if tool is not None and tool.idname == 'designblender.buttons_tool':
                    state.selection.update(x.id for x in buttons.items(piece))
                else:
                    state.selection.update(piece.points if shape else [piece.id])
        state.redraw(context)
        return {"CANCELLED"}  # selection is not part of undo


# --- Registration -------------------------------------------------------------


class PatternWorkSpaceTool:
    bl_space_type = "NODE_EDITOR"
    bl_context_mode = pattern_editor.TREE_TYPE


def hover_keymap(level):
    """Keymap entry that highlights what a tool would pick."""
    return (DESIGNBLENDER_OT_hover.bl_idname, {"type": "MOUSEMOVE", "value": "ANY", "any": True},
            {"properties": [("level", level)]})


class EditPieceTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.edit_piece_tool"
    bl_label = "Select Piece"
    bl_description = ("Click to select pieces, drag to move them.\n"
                      "G: move, R: rotate, S: scale, Shift D: duplicate, Alt D: mirror copy, X: delete")
    bl_icon = "ops.generic.select_box"
    bl_keymap = (
        (DESIGNBLENDER_OT_edit.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True},
         {"properties": [("level", "PIECE")]}),
        hover_keymap("PIECE"),
    )


class EditShapeTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.edit_shape_tool"
    bl_label = "Edit Shape"
    bl_description = ("Click to select points and edges, drag to move them.\n"
                      "Ctrl click: add a point, V: straight or curved, X: delete")
    bl_icon = "ops.mesh.polybuild_hover"
    bl_keymap = (
        # Blender may try these in any order, so no two may match the same click.
        (DESIGNBLENDER_OT_add_point.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "ctrl": True}, None),
        (DESIGNBLENDER_OT_edit.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS"},
         {"properties": [("level", "SHAPE")]}),
        (DESIGNBLENDER_OT_edit.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "shift": True},
         {"properties": [("level", "SHAPE")]}),
        hover_keymap("SHAPE"),
    )


class EditCurveTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.edit_curve_tool"
    bl_label = "Edit Curve"
    bl_description = "Drag an edge to bend it, or drag a handle of the selected edge"
    bl_icon = "ops.curve.draw"
    bl_keymap = (
        (DESIGNBLENDER_OT_edit_curve.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        hover_keymap("SHAPE"),
    )


class AddPointTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.add_point_tool"
    bl_label = "Add Point"
    bl_description = "Press on an edge and slide to where the new point should be"
    bl_icon = "ops.curve.extrude_cursor"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (
        (DESIGNBLENDER_OT_add_point.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        hover_keymap("SHAPE"),
    )


_CLASSES = (
    DESIGNBLENDER_OT_transform, DESIGNBLENDER_OT_edit, DESIGNBLENDER_OT_edit_curve,
    DESIGNBLENDER_OT_add_point, DESIGNBLENDER_OT_hover, DESIGNBLENDER_OT_delete,
    DESIGNBLENDER_OT_toggle_curve, DESIGNBLENDER_OT_select_all,
)
_TOOLS = (EditPieceTool, EditShapeTool, EditCurveTool, AddPointTool)

# Keys that work with every tool in the Pattern Editor. The operators refuse to
# run in other node editors, where these keys keep their usual meaning.
_KEYS = (
    ("designblender.transform", "G", {}, {"mode": "MOVE"}),
    ("designblender.transform", "R", {}, {"mode": "ROTATE"}),
    ("designblender.transform", "S", {}, {"mode": "SCALE"}),
    ("designblender.transform", "D", {"shift": True}, {"mode": "MOVE", "duplicate": True}),
    ("designblender.delete", "X", {}, {}),
    ("designblender.delete", "DEL", {}, {}),
    ("designblender.toggle_curve", "V", {}, {}),
    ("designblender.select_all", "A", {}, {"action": "SELECT"}),
    ("designblender.select_all", "A", {"alt": True}, {"action": "DESELECT"}),
    ("designblender.frame_pattern", "HOME", {}, {"everything": True}),
    ("designblender.frame_pattern", "NUMPAD_PERIOD", {}, {}),
)
_keymap_items = []


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    for i, tool in enumerate(_TOOLS):
        bpy.utils.register_tool(tool, separator=i == 0)
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is None:  # Blender is running without a window
        return
    keymap = keyconfig.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
    for operator, key, modifiers, properties in _KEYS:
        item = keymap.keymap_items.new(operator, key, "PRESS", **modifiers)
        for name, value in properties.items():
            setattr(item.properties, name, value)
        _keymap_items.append((keymap, item))


def unregister():
    while _keymap_items:
        keymap, item = _keymap_items.pop()
        keymap.keymap_items.remove(item)
    for tool in reversed(_TOOLS):
        bpy.utils.unregister_tool(tool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
