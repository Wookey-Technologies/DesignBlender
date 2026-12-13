# SPDX-License-Identifier: Apache-2.0
"""Sewing on the pattern and on the 3D cloth."""

import copy
from functools import partial

import bpy
import numpy as np
from bpy.types import Operator, Panel, WorkSpaceTool

from ..core import editing, picking, sewing
from . import animation, mirror_sewing, pattern_editor, state, store
from .edit_tools import (
    Command, DESIGNBLENDER_OT_delete, PatternWorkSpaceTool, _EditTool, hover_keymap,
)
from .pattern_tool import PatternTool

_PREVIEW = (1.0, 0.7, 0.3, 1.0)


def _selected_seams(garment):
    return [seam for seam in garment.seams if seam.id in state.selection]


def _pick_place(garment, pointer, reach, snap_points):
    """Return a place `(edge_id, fraction)` under the pointer, or None."""
    kinds = ("point", "edge") if snap_points else ("edge",)
    hit = picking.pick(garment, pointer, reach, kinds=kinds)
    if hit is None:
        return None
    if hit.kind == "edge":
        return hit.id, hit.fraction
    piece = garment.piece(hit.piece)
    for edges in [piece.outline, *(line.edges for line in piece.lines)]:
        for edge in edges:
            if edge.start == hit.id:
                return edge.id, 0.0
        if edges[-1].end == hit.id:
            return edges[-1].id, 1.0
    return None


def _snap_on_path(garment, path_edge_id, pointer, reach, snap, match_place=None):
    """Place on the path nearest the pointer, snapping to points and `match_place`."""
    place, pos, _ = sewing.nearest_on_path(garment, path_edge_id, pointer)
    if not snap:
        return place, pos, False
    best = None
    if match_place is not None:
        match_pos = sewing.place_position(garment, match_place)
        dist = float(np.hypot(*(np.subtract(match_pos, pointer))))
        if dist <= reach:
            best = dist, match_place, match_pos
    for pt_place, pt_pos in sewing.path_points(garment, path_edge_id):
        dist = float(np.hypot(*(np.subtract(pt_pos, pointer))))
        if dist <= reach and (best is None or dist < best[0] - 1e-9):
            best = dist, pt_place, pt_pos
    if best is not None:
        return best[1], best[2], True
    return place, pos, False


class Preview(pattern_editor.Drawing):
    """Keep the same ordered spans for the pattern overlay and the 3D preview."""

    def __init__(self, context, sides, point=None, snapped=False, typed="", lengths=None):
        super().__init__()
        self.root = state.root(context).session_uid
        self.sides = [side for side in sides if side]
        self.point, self.snapped, self.typed = point, snapped, typed
        garment = state.garment(context)
        self.lengths = lengths
        pattern = any(area.ui_type == pattern_editor.TREE_TYPE
                      for window in context.window_manager.windows for area in window.screen.areas)
        self.mirror = mirror_sewing.preview(self if pattern else None, garment, *self.sides) if self.sides else ()
        if not pattern:
            return
        owners = garment.edge_owners()
        if len(self.sides) == 2:
            pattern_editor.add_seam(self, *self.sides, owners, 5.0, _PREVIEW, partial(state.format_length, context))
        elif self.sides:
            (_, middle, _), length = pattern_editor.add_side(self, self.sides[0], owners, 5.0, _PREVIEW)
            label = typed if typed and len(sides) == 1 else state.format_length(context, length)
            self.labels.append((middle, label))
        if point is not None:
            self.points.append((np.array([sewing.place_position(garment, point)]), 7.0, _PREVIEW))


class _Sew(mirror_sewing.SwitchKey, PatternTool):
    start = None

    @classmethod
    def poll(cls, context):
        from . import sew_cloth
        return (pattern_editor.is_pattern_editor(context) and not animation.running()) or sew_cloth.can_sew(context)

    def _read(self, context, event):
        if pattern_editor.is_pattern_editor(context):
            self.cloth = None
            return super()._read(context, event)
        from . import sew_cloth
        self.shift, self.ctrl, self.alt = event.shift, event.ctrl, event.alt
        self.cloth = sew_cloth.pick(context, event, self.start)
        if self.cloth.error and event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.report({"WARNING"}, self.cloth.error)

    def modal(self, context, event):
        if animation.running():
            return self.cancelled(context)
        if self.cloth is not None:
            root = state.root(context)
            if root is None or root != self.cloth.root:
                return self.cancelled(context)
        return super().modal(context, event)

    def _place(self, garment, snap=False):
        if self.cloth is not None:
            return self.cloth.snap()[0] if snap else self.cloth.place
        return _pick_place(garment, self.pointer, self.reach, snap)

    def _sew(self, context, a, b):
        if animation.running():
            return self.cancelled(context)
        root = state.root(context)
        garment = store.load(root)
        try:
            seam = mirror_sewing.sew(garment, a, b)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return self.cancelled(context)
        store.save(root, garment)
        state.garment(context)
        state.selection.clear()
        state.selection.add(seam.id)
        return self.finish(context)


class DESIGNBLENDER_OT_sew(_Sew, Operator):
    """Click an edge, then the edge to sew it to"""

    bl_idname = "designblender.sew"
    bl_label = "Sew Edges"
    bl_options = {"UNDO"}

    steps = ("Click: edge, near the end to start from    Shift click: more edges on this side    "
             "Enter: next side    Backspace: undo edge    Esc: cancel")

    def begin(self, context):
        self.sides = [[]]
        if state.garment(context) is None or self.edge_under(context) is None:
            return self.cancelled(context)
        return None

    def edge_under(self, context):
        """The span that a click would add to the current side, or None."""
        garment = state.garment(context)
        place = self._place(garment)
        if place is None or any(span.edge == place[0] for side in self.sides for span in side):
            return None
        return sewing.continue_side(garment, self.sides[-1], *place)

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
        return self._sew(context, *self.sides)

    def back(self, context):
        if not self.sides[0]:
            return self.cancelled(context)
        if not self.sides[-1]:
            self.sides.pop()
        self.sides[-1].pop()
        return None if self.sides[0] else self.cancelled(context)

    def preview(self, context):
        span = self.edge_under(context)
        shown = [list(side) for side in self.sides]
        if span is not None:
            shown[-1].append(span)
        return Preview(context, shown)


class DESIGNBLENDER_OT_sew_part(_Sew, Operator):
    """Click the start and end of each side along an outline or internal line"""

    bl_idname = "designblender.sew_part"
    bl_label = "Sew Part"
    bl_options = {"UNDO"}

    steps = ("Click: start and end of each side    Type: exact length    "
             "Ctrl: no snapping    Backspace: step back    Esc: cancel")

    def begin(self, context):
        self.sides = []
        self.start = None
        self.forward = None
        self.last_dist = 0.0
        self._first_state = None
        garment = state.garment(context)
        if garment is None or self._place(garment, not self.ctrl) is None:
            return self.cancelled(context)
        return None

    def _update_direction(self, garment):
        if self.start is None:
            return
        if self.cloth is not None:
            if self.cloth.place is None:
                return
            proj = self.cloth.place
            dist_to_start, reach = self.cloth.distance(self.start), self.cloth.reach
        else:
            start_pos = sewing.place_position(garment, self.start)
            dist_to_start, reach = float(np.hypot(*(self.pointer - start_pos))), self.reach
            proj, _, _ = sewing.nearest_on_path(garment, self.start[0], self.pointer)
        d_fwd = self.path.distance(self.start, proj, True)
        d_bwd = self.path.distance(self.start, proj, False)
        total = self.path.total

        if not self.path.closed:
            if d_fwd is not None and d_fwd > 1e-6:
                self.forward = True
                self.last_dist = d_fwd
            elif d_bwd is not None and d_bwd > 1e-6:
                self.forward = False
                self.last_dist = d_bwd
            return

        if self.forward is not None and self.last_dist < 0.5 * total and dist_to_start <= reach * 0.5:
            self.forward = None
            self.last_dist = 0.0
            return

        if self.forward is None:
            if dist_to_start <= 1e-4 or (d_fwd <= 1e-6 and d_bwd <= 1e-6):
                return
            self.forward = d_fwd <= d_bwd
            self.last_dist = d_fwd if self.forward else d_bwd
        else:
            dist = d_fwd if self.forward else d_bwd
            if dist > 1e-6:
                self.last_dist = dist

    def _current_spans(self, context):
        """Return `(spans, end_pos, snapped)` for the side being drawn, or `(None, None, False)`."""
        if self.start is None:
            return None, None, False
        garment = state.garment(context)
        typed = self.typed_length(context)
        forward = self.forward
        if forward is None:
            if typed is not None and typed > 0:
                forward = self.path.limit(self.start, True) > 1e-9
            else:
                return None, None, False

        if typed is not None and typed > 0:
            end = self.path.walk(self.start, typed, forward)
            try:
                spans = sewing.path_spans(garment, self.start, end, forward)
            except editing.EditError:
                return None, None, False
            return spans, sewing.place_position(garment, end), False

        match_place = None
        total, closed = self.path.total, self.path.closed
        if self.sides and not self.ctrl:
            target_len = self.first_length
            limit = self.path.limit(self.start, forward)
            if target_len <= limit + 1e-9:
                is_full = closed and abs(target_len - total) <= 1e-9
                if not is_full or self.last_dist >= 0.5 * total:
                    match_place = self.path.walk(self.start, target_len, forward)

        if self.cloth is not None:
            # Backspace can restore the first path while the mouse is still on the second.
            if self.cloth.place is None or self.cloth.place[0] not in self.path.index:
                return None, None, False
            end, snapped = (self.cloth.place, False) if self.ctrl else self.cloth.snap(match_place)
            end_pos = sewing.place_position(garment, end)
        else:
            end, end_pos, snapped = _snap_on_path(
                garment, self.start[0], self.pointer, self.reach, not self.ctrl, match_place)
        dist = self.path.distance(self.start, end, forward)
        if dist is None:
            return None, None, False
        if dist <= 1e-9 and not (closed and self.last_dist >= 0.5 * total):
            return None, None, False
        try:
            spans = sewing.path_spans(garment, self.start, end, forward)
        except editing.EditError:
            return None, None, False
        return spans, end_pos, snapped

    def move(self, context):
        self._update_direction(state.garment(context))

    def press(self, context):
        garment = state.garment(context)
        if self.start is None:
            place = self._place(garment, not self.ctrl)
            if place is None:
                return None
            self.start = place
            self.path = sewing.Path(garment, place[0])
            self.forward = None
            self.last_dist = 0.0
            self.typed = ""
            return None
        self._update_direction(garment)
        return self._finish_side(context)

    def confirm(self, context):
        if self.start is None:
            return None
        return self._finish_side(context)

    def _finish_side(self, context):
        spans, _, _ = self._current_spans(context)
        if not spans:
            return None
        if not self.sides:
            self.first_length = self.path.length(spans)
            self._first_state = (self.start, self.forward, self.last_dist, self.path)
            self.sides.append(spans)
            self.start = None
            self.forward = None
            self.last_dist = 0.0
            self.typed = ""
            return None
        return self._sew(context, self.sides[0], spans)

    def back(self, context):
        if self.start is not None:
            if self.sides:
                self.start = None
                self.forward = None
                self.last_dist = 0.0
                return None
            return self.cancelled(context)
        if self.sides:
            self.sides.pop()
            self.start, self.forward, self.last_dist, self.path = self._first_state
            return None
        return self.cancelled(context)

    def preview(self, context):
        spans, end_pos, snapped = self._current_spans(context)
        if self.start is None and self.cloth is not None and not self.ctrl:
            point, snapped = self.cloth.snap()
        else:
            point = self.start or self._place(state.garment(context), not self.ctrl)
        lengths = [self.first_length] if self.sides else []
        if spans:
            lengths.append(self.path.length(spans))
        drawing = Preview(context, [*self.sides, spans], point, snapped, self.typed, lengths)
        if end_pos is not None:
            drawing.points.append((np.array([end_pos]), 9.0 if snapped else 7.0, _PREVIEW))
            if self.sides and self.typed and self.cloth is None:
                drawing.labels.append((end_pos + np.array([0.0, self.reach * 2]), self.typed))
        return drawing


class SeamEndDrag:
    """Slides one end of a seam along its outline or internal line."""

    def __init__(self, garment, hit):
        self.base = garment
        self.seam_id = hit.id
        self.touched = []
        self.side, self.which, _ = hit.kind.split("_")
        seam = next(s for s in garment.seams if s.id == self.seam_id)
        spans = list(getattr(seam, self.side))
        self.original_spans = list(spans)
        self.last_spans = list(spans)
        other = getattr(seam, "b" if self.side == "a" else "a")
        self.other_length = sewing.side_length(garment, other)
        self.end_pos = np.array(hit.position, dtype=float)
        self.both_ends = mirror_sewing.moves_both_ends(garment, self.seam_id, self.side)
        self.length = sewing.side_length(garment, spans)

        info = sewing.side_path(garment, spans)
        if info is not None:
            start, end, forward = info
            self.forward = forward
            self.prefix, self.suffix = [], []
            if self.which == "end":
                self.anchor, self.dir_from_anchor = start, forward
            else:
                self.anchor, self.dir_from_anchor = end, not forward
            self.last_dist = sewing.side_length(garment, spans)
        elif self.which == "end":
            last = spans[-1]
            self.forward = last.end > last.start
            self.anchor, self.dir_from_anchor = (last.edge, last.start), self.forward
            self.prefix, self.suffix = spans[:-1], []
            self.last_dist = sewing.side_length(garment, [last])
        else:
            first = spans[0]
            self.forward = first.end > first.start
            self.anchor, self.dir_from_anchor = (first.edge, first.end), not self.forward
            self.prefix, self.suffix = [], spans[1:]
            self.last_dist = sewing.side_length(garment, [first])

    def key(self, event):
        pass

    def _build_spans(self, place):
        start, end = (self.anchor, place) if self.which == "end" else (place, self.anchor)
        try:
            middle = sewing.path_spans(self.base, start, end, self.forward)
        except editing.EditError:
            return None
        return self.prefix + middle + self.suffix

    def _part_length(self, length, fixed):
        """Length from the anchor that makes the whole side this long."""
        if self.both_ends:  # the other end follows
            length = (length + self.length) / 2.0
        return length - fixed

    def _compute_spans(self, context, tool):
        fixed_len = sewing.side_length(self.base, self.prefix + self.suffix)
        typed = tool.typed_length(context)
        if typed is not None and typed > 0:
            part_len = self._part_length(typed, fixed_len)
            if part_len > 1e-6:
                place = sewing.walk_path(self.base, self.anchor, part_len, self.dir_from_anchor)
                self.end_pos = np.array(sewing.place_position(self.base, place))
                return self._build_spans(place)
            return None

        match_place = None
        if not tool.ctrl:
            part_target = self._part_length(self.other_length, fixed_len)
            limit = sewing.max_walk_distance(self.base, self.anchor, self.dir_from_anchor)
            if 1e-6 < part_target <= limit + 1e-9:
                match_place = sewing.walk_path(self.base, self.anchor, part_target, self.dir_from_anchor)

        place, pos, _ = _snap_on_path(
            self.base, self.anchor[0], tool.pointer, tool.reach, not tool.ctrl, match_place)
        dist, total, closed = sewing.path_distance(self.base, self.anchor, place, self.dir_from_anchor)
        if dist is None:
            return None
        if closed:
            if dist <= 1e-9:
                if self.last_dist >= 0.5 * total:
                    dist = total
                else:
                    return None
            elif self.last_dist < 0.25 * total and dist > 0.75 * total:
                return None
            elif self.last_dist > 0.75 * total and dist < 0.25 * total:
                place = self.anchor
                pos = sewing.place_position(self.base, place)
                dist = total
        elif dist <= 1e-9:
            return None

        self.last_dist = dist
        self.end_pos = np.array(pos)
        return self._build_spans(place)

    def apply(self, context, tool):
        garment = copy.deepcopy(self.base)
        spans = self._compute_spans(context, tool)
        if spans is not None:
            try:
                mirror_sewing.slide(garment, self.seam_id, self.side, spans)
                self.last_spans = spans
                return garment
            except editing.EditError:
                pass
        mirror_sewing.slide(garment, self.seam_id, self.side, self.last_spans)
        return garment

    def draw(self, context, tool):
        drawing = pattern_editor.Drawing()
        drawing.points.append((np.array([self.end_pos]), 9.0, _PREVIEW))
        if tool.typed:
            drawing.labels.append((self.end_pos + (0.0, tool.reach * 2), tool.typed))
        return drawing


class DESIGNBLENDER_OT_edit_seam(_EditTool, Operator):
    """Click to select seams, drag an end of a selected seam to slide it"""

    bl_idname = "designblender.edit_seam"
    bl_label = "Select Seam"
    bl_options = {"UNDO"}

    status = "Drag end: slide along outline    Type: length    Ctrl: no snapping    Esc: cancel"

    def begin(self, context):
        if state.garment(context) is None:
            return self.cancelled(context)
        return None

    def press(self, context):
        self.extend = self.shift
        self.hit = sewing.pick_seam(state.garment(context), self.pointer, self.reach, state.selection)
        self.was_selected = self.hit is not None and self.hit.id in state.selection
        if self.hit is not None and not self.was_selected:
            if not self.extend:
                state.selection.clear()
            state.selection.add(self.hit.id)

    def move(self, context):
        if self.dragged and not self.action and self.hit is not None and self.hit.kind.endswith("_handle"):
            self.action = SeamEndDrag(store.load(state.root(context)), self.hit)

    def release(self, context):
        if self.action:
            garment = self.action.apply(context, self)
            if self.action.last_spans == self.action.original_spans:
                return self.cancelled(context)
            state.set_preview(None)
            store.save(state.root(context), garment)
            return self.finish(context)
        if self.hit is None:
            if not self.extend:
                state.selection.clear()
        elif self.was_selected and not self.hit.kind.endswith("_handle"):
            if self.extend:
                state.selection.discard(self.hit.id)
            else:
                state.selection.clear()
                state.selection.add(self.hit.id)
        return self.cancelled(context)

    confirm = release


class _SeamCommand(Command):
    def change(self, garment):
        seams = _selected_seams(garment)
        if not seams:
            raise editing.EditError("Select a seam first")
        ids = mirror_sewing.images(garment, [seam.id for seam in seams])
        self.change_seams(garment, [seam for seam in garment.seams if seam.id in ids])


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
        enabled = not all(seam.enabled for seam in _selected_seams(garment))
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
            layout.operator("designblender.match_print", icon="UV").seam_id = seams[0].id
        else:
            layout.label(text=f"{len(seams)} seams selected")
        layout.operator(DESIGNBLENDER_OT_reverse_seam.bl_idname, icon="ARROW_LEFTRIGHT")
        on = all(seam.enabled for seam in seams)
        layout.operator(DESIGNBLENDER_OT_toggle_seam.bl_idname, text="Turn Off" if on else "Turn On")
        layout.operator(DESIGNBLENDER_OT_delete.bl_idname, icon="TRASH")
        from . import fold_tools, seam_options, zipper_tools
        zipper_tools.draw(layout, context, seams)
        seam_options.draw(layout, context)
        fold_tools.draw_button(layout)


class SewTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.sew_tool"
    bl_label = "Sew Edges"
    bl_description = ("Click an edge, then the edge to sew it to. "
                      "The ends nearest to your clicks are sewn together")
    bl_icon = "ops.mesh.vertices_smooth"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (
        (DESIGNBLENDER_OT_sew.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        hover_keymap("SHAPE"),
    )


class SewPartTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.sew_part_tool"
    bl_label = "Sew Part"
    bl_description = ("Click where each side starts and ends along an outline or internal line. "
                      "Type a length or snap to the first side's length")
    bl_icon = "ops.mesh.knife_tool"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (
        (DESIGNBLENDER_OT_sew_part.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        hover_keymap("SHAPE"),
    )


class EditSeamTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.edit_seam_tool"
    bl_label = "Select Seam"
    bl_description = "Click to select seams, drag an end of a selected seam to slide it.\nF: reverse, X: delete"
    bl_icon = "ops.generic.select_lasso"
    bl_keymap = (
        (DESIGNBLENDER_OT_edit_seam.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        (DESIGNBLENDER_OT_reverse_seam.bl_idname, {"type": "F", "value": "PRESS"}, None),
        hover_keymap("SEAM"),
    )


_CLASSES = (
    DESIGNBLENDER_OT_sew, DESIGNBLENDER_OT_sew_part, DESIGNBLENDER_OT_edit_seam,
    DESIGNBLENDER_OT_reverse_seam, DESIGNBLENDER_OT_toggle_seam,
)
_TOOLS = (SewTool, SewPartTool, EditSeamTool)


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
