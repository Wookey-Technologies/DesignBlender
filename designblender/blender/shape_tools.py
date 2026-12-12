# SPDX-License-Identifier: Apache-2.0
"""Darts, cuts, spreading and offsets in the Pattern Editor."""

import copy

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from bpy.types import Menu, Operator, Panel, PropertyGroup, WorkSpaceTool

from ..core import curves, drafting, editing, meshing, picking, placement, shaping, sizes, symmetry
from . import draw_tools, line_tools, pattern_editor, shape_object, state, store
from .edit_tools import Command, PatternWorkSpaceTool
from .pattern_tool import PatternTool


def _outline_hit(garment, pointer, reach):
    hit = picking.pick(garment, pointer, reach, kinds=("edge",))
    if hit and any(e.id == hit.id for e in garment.piece(hit.piece).outline):
        return hit
    return None


def _length(context, text):
    # Blender's unit parser prints a traceback for an unfinished signed value.
    return None if text.strip() in {"", "-", "+", "."} else state.parse_length(context, text)


class _ShapeEdit(PatternTool):
    """Shared preview, snapping, refusal messages and undo for shape drags."""

    def begin(self, context):
        if state.root(context) is None:
            return self.cancelled(context)
        self.base = store.load(state.root(context))
        self.start = None
        self.message = ""
        self.targets = [pos for p in self.base.pieces for pos in editing.to_table(p, list(p.points.values()))]
        return None

    def typed_length(self, context):
        return _length(context, self.typed)

    def snapped(self):
        if self.ctrl:
            return self.pointer
        position = drafting.snap_to_points(self.pointer, self.targets, self.reach)[0]
        return drafting.snap_direction(self.start, position) if self.shift and self.start is not None else position

    def press(self, context):
        if self.start is not None:
            return self.confirm(context)
        self.start = self.pointer.copy()
        return self.choose(context)

    def release(self, context):
        return self.confirm(context) if self.dragged or self.typed else None

    def key(self, context, event):
        if event.unicode == "-" and not self.typed:
            self.typed = "-"

    def preview(self, context):
        drawing = pattern_editor.Drawing()
        if self.start is None:
            return drawing
        state.set_preview(None)
        try:
            garment = copy.deepcopy(self.base)
            with sizes.preview():
                label = self.change(garment, context)
            state.set_preview(garment)
            self.message = ""
            color = draw_tools.PREVIEW
        except Exception as error:
            # A preview must remain cancellable, even with incomplete typed input.
            self.message = str(error).split(";")[0][:120] or "Cannot preview this shape"
            label, color = self.message, draw_tools.BAD
        drawing.lines.append((np.array([self.start, self.pointer]), 2.0, color))
        drawing.points.append((np.array([self.start]), 8.0, color))
        drawing.labels.append((self.pointer, label))
        context.workspace.status_text_set(f"{self.message}    {self.status}" if self.message else self.status)
        return drawing

    def confirm(self, context):
        if self.start is None:
            return None
        garment = copy.deepcopy(self.base)
        try:
            self.change(garment, context)
        except editing.EditError as error:
            self.message = str(error)
            context.workspace.status_text_set(self.message + "    Esc: cancel")
            return None
        state.set_preview(None)
        store.save(state.root(context), garment)
        state.garment(context)
        state.selection.clear()
        return self.finish(context)


class DESIGNBLENDER_OT_dart(_ShapeEdit, Operator):
    """Drag inward for depth and sideways for width, or drag a diamond from its center"""

    bl_idname = "designblender.dart"
    bl_label = "Dart"
    bl_options = {"UNDO"}
    typed_extra = "x"
    status = "Drag: width and depth    Type: width x depth (one value: depth)    Shift: 15°    Ctrl: no snapping    Esc: cancel"

    def choose(self, context):
        self.hit = _outline_hit(self.base, self.start, self.reach)
        if self.hit:
            piece, edge = self.base.edge_owners()[self.hit.id]
            self.piece_id = piece.id
            self.start = np.array(self.hit.position)
            if piece.symmetry is not None and piece.symmetry[edge.id] == edge.id and not self.ctrl:
                if abs(self.hit.fraction - .5) * curves.length(editing.edge_curve(piece, edge)) <= self.reach:
                    middle = curves.evaluate(editing.edge_curve(piece, edge), .5)
                    self.start = editing.to_table(piece, middle)
                    self.hit = picking.Hit(self.hit.kind, self.hit.id, self.hit.piece, tuple(self.start), .5)
            self.curve = editing.to_table(piece, editing.edge_curve(piece, edge))
            t = float(curves.fraction_to_t(self.curve, self.hit.fraction))
            self.tangent = curves.tangent(self.curve, t)
            winding = np.sign(shaping._path_signed_area(piece, piece.outline))
            self.normal = winding * np.array([-self.tangent[1], self.tangent[0]])
        else:
            hit = picking.pick(self.base, self.start, self.reach, kinds=("piece",))
            if not hit:
                return self.cancelled(context)
            self.piece_id = hit.id
            if not self.ctrl:
                self.start = symmetry.snap_axis(self.base.piece(hit.id), self.start, self.reach)
        return None

    def change(self, garment, context):
        delta = self.snapped() - self.start
        if self.hit:
            width = 2 * abs(delta @ self.tangent)
            width = .02 if width <= editing.MIN_LENGTH else width
            depth = float(delta @ self.normal)
        else:
            width, depth = 2 * abs(delta[0]), 2 * abs(delta[1])
        first, sep, second = self.typed.partition("x")
        a, b = _length(context, first), _length(context, second)
        if sep:
            width, depth = width if a is None else a, depth if b is None else b
        elif a is not None:
            depth = a
        if self.typed and (a is None or (sep and b is None)):
            raise editing.EditError("Type width x depth")
        if self.hit:
            shaping.add_dart(garment, self.hit.id, self.hit.fraction, float(width), float(depth))
        else:
            shaping.add_diamond_dart(garment, self.piece_id, self.start, float(width), float(depth))
        return f"{state.format_length(context, width)} x {state.format_length(context, depth)}"


class DESIGNBLENDER_OT_shape_hover(Operator):
    """Show the dart position and the distances to both ends of an outline edge"""

    bl_idname = "designblender.shape_hover"
    bl_label = "Dart Position"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context)

    def invoke(self, context, event):
        garment = state.garment(context)
        pointer = pattern_editor.to_table(context.region, event.mouse_region_x, event.mouse_region_y)
        hit = garment and _outline_hit(garment, pointer, pattern_editor.snap_distance(context))
        state.hover = None if not hit else picking.Hit("dart_place", hit.id, hit.piece, hit.position, hit.fraction)
        context.area.tag_redraw()
        return {"PASS_THROUGH"}


class DESIGNBLENDER_OT_spread(_ShapeEdit, Operator):
    """Open one end of a slash, or both ends by dragging near its middle"""

    bl_idname = "designblender.spread"
    bl_label = "Slash and Spread"
    bl_options = {"UNDO"}
    status = "Drag near end: open that end    Middle: open both    Type: opening    Ctrl: no snapping    Esc: cancel"

    def choose(self, context):
        hit = picking.pick(self.base, self.start, self.reach, kinds=("line",))
        if not hit:
            return self.cancelled(context)
        piece, line = shaping._find_line(self.base, hit.id)
        try:
            shaping._split_outline_by_line(piece, line)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return self.cancelled(context)
        self.line_id = line.id
        path = picking.path_polyline(piece, line.edges)
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        vectors = np.diff(path, axis=0)
        along = np.clip(((self.start - path[:-1]) * vectors).sum(axis=1) / lengths ** 2, 0, 1)
        nearest = np.argmin(np.linalg.norm(path[:-1] + along[:, None] * vectors - self.start, axis=1))
        fraction = (lengths[:nearest].sum() + along[nearest] * lengths[nearest]) / lengths.sum()
        self.ends = (fraction < 2 / 3, fraction > 1 / 3)
        return None

    def change(self, garment, context):
        amount = self.typed_length(context)
        if self.typed and amount is None:
            raise editing.EditError("Type an opening distance")
        amount = float(np.linalg.norm(self.snapped() - self.start)) if amount is None else amount
        shaping.spread(garment, self.line_id, amount if self.ends[0] else 0, amount if self.ends[1] else 0)
        return state.format_length(context, amount)


class DESIGNBLENDER_OT_offset(_ShapeEdit, Operator):
    """Drag an outline or internal line to offset it"""

    bl_idname = "designblender.offset"
    bl_label = "Offset"
    bl_options = {"UNDO"}
    status = "Drag: distance    Type: signed distance    O: move outline / add line    Ctrl: no snapping    Esc: cancel"

    def choose(self, context):
        hit = picking.pick(self.base, self.start, self.reach, kinds=("edge",))
        if not hit:
            return self.cancelled(context)
        piece, edge = self.base.edge_owners()[hit.id]
        self.piece_id = piece.id
        line = next((l for l in piece.lines if edge in l.edges), None)
        self.source = line.id if line else piece.id
        self.outline = line is None
        curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        t = float(curves.fraction_to_t(curve, hit.fraction))
        tangent = curves.tangent(curve, t)
        self.normal = np.array([-tangent[1], tangent[0]])
        if self.outline or line.closed:
            winding = np.sign(shaping._path_signed_area(piece, piece.outline if self.outline else line.edges))
            self.normal *= -winding
        self.move_outline = context.scene.designblender_shape.move_outline
        return None

    def key(self, context, event):
        if event.type == "O":
            self.move_outline = not self.move_outline
        else:
            super().key(context, event)

    def change(self, garment, context):
        amount = self.typed_length(context)
        if self.typed and amount is None:
            raise editing.EditError("Type an offset distance")
        amount = float((self.snapped() - self.start) @ self.normal) if amount is None else amount
        if self.outline and self.move_outline:
            shaping.offset_outline(garment, self.piece_id, amount)
            label = "Move outline"
        else:
            shaping.offset_line(garment, self.source, amount)
            label = "Inward line" if self.outline else "Offset line"
        return f"{label}: {state.format_length(context, amount)}"


class ShapeSettings(PropertyGroup):
    sew_cut: BoolProperty(name="Sew the cut", default=True)
    keep_join_line: BoolProperty(name="Keep join line", description="Keep the old edge as an internal line with its fold")
    move_outline: BoolProperty(name="Move outline", description="Move the outline instead of adding an internal line")
    pleat_depth: FloatProperty(name="Depth", subtype="DISTANCE", unit="LENGTH", default=.02, min=.0001, step=0.5, precision=5)
    pleat_kind: EnumProperty(name="Kind", items=(("knife", "Knife", "One facing fold"),
                                              ("box", "Box", "Two folds facing away from each other")))
    pleat_flip: BoolProperty(name="Flip", description="Face left instead of right; invert a box pleat")
    pleat_count: IntProperty(name="Count", default=1, min=1, max=100)
    pleat_spacing: FloatProperty(name="Spacing", description="Finished distance; at least depth + 3 mm for knives, twice depth + 3 mm for boxes",
                                subtype="DISTANCE", unit="LENGTH", default=0, min=0, step=0.5, precision=5)
    pleat_sew: BoolProperty(name="Sew pleat ends", default=True)
    pleat_close: EnumProperty(name="Close", items=(("start", "Start", "Close where the line starts"),
                                                ("end", "End", "Close where the line ends"),
                                                ("both", "Both", "Close both ends")))


def _pleat_settings(layout, context):
    settings = context.scene.designblender_shape
    selected = line_tools._selected_lines(state.garment(context))
    if len(selected) == 1:
        piece, line = shaping._find_line(state.garment(context), selected[0].id)
        start = editing.to_table(piece, piece.points[line.edges[0].start])
        x, y = (state.format_length(context, v) for v in start)
        layout.label(text=f"Start: X {x}, Y {y}")
    for prop in ("pleat_kind", "pleat_depth", "pleat_flip", "pleat_count", "pleat_spacing", "pleat_sew"):
        layout.prop(settings, prop)
    row = layout.row()
    row.enabled = settings.pleat_sew
    row.prop(settings, "pleat_close")
    layout.label(text="Start to end: right; Flip: left")


class DESIGNBLENDER_OT_pleat(Command, Operator):
    """Add cloth and flat folds at one straight internal line"""

    bl_idname = "designblender.pleat"
    bl_label = "Pleat"

    def execute(self, context):
        from . import simulate
        if simulate.running():
            self.report({"WARNING"}, "Stop simulation before pleating")
            return {"CANCELLED"}
        root = state.root(context)
        before = store.load(root)
        garment = copy.deepcopy(before)
        settings = context.scene.designblender_shape
        try:
            selected = line_tools._selected_lines(garment)
            if len(selected) != 1:
                raise editing.EditError("Select one straight open internal line to pleat")
            result = shaping.pleat(garment, selected[0].id, settings.pleat_depth, settings.pleat_kind,
                                   settings.pleat_flip, settings.pleat_count, settings.pleat_spacing,
                                   settings.pleat_sew, settings.pleat_close)
            prepared = shape_object.pleat_shape(root, before, garment, result['moves'])
        except (editing.EditError, meshing.MeshError, placement.PlacementError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        store.save(root, garment)
        if prepared is not None:
            shape_object.show(root, *prepared)
        state.hover = None
        state.garment(context)
        state.selection.clear()
        state.selection.update(result['lines'])
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_OT_cut(Command, Operator):
    """Cut selected internal lines into separate pieces"""

    bl_idname = "designblender.cut"
    bl_label = "Cut"

    def execute(self, context):
        self.sew = context.scene.designblender_shape.sew_cut
        self.sources = []
        root = state.root(context)
        garment = store.load(root)
        try:
            self.change(garment)
            prepared = shape_object.cut_shape(root, garment, self.sources)
        except (editing.EditError, meshing.MeshError, placement.PlacementError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        store.save(root, garment)
        if prepared is not None:
            shape_object.show(root, *prepared)
        state.hover = None
        state.garment(context)
        state.redraw(context)
        return {"FINISHED"}

    def change(self, garment):
        ids = [line.id for line in line_tools._selected_lines(garment)]
        if not ids:
            raise editing.EditError("Select internal lines to cut")
        pending = set(ids)
        for line_id in ids:
            if line_id not in pending:
                continue
            piece, line = shaping._find_line(garment, line_id)
            link = editing.linked_partner(garment, piece)
            if link:
                pending.discard(editing._partner_ids(link[0], piece)[line_id])
            pending.discard(line_id)
            before = {p.id for p in garment.pieces}
            shaping.cut(garment, line_id, self.sew, gap=True)
            added = [p.id for p in garment.pieces if p.id not in before]
            self.sources += list(zip(added, [piece.id] + ([link[1].id] if link else [])))


def _join_seam(garment):
    selected = state.selection
    seams = [s for s in garment.seams if s.id in selected]
    if len(selected) == 1 and len(seams) == 1:
        return seams[0]
    if len(selected) == 2:
        outlines = {e.id for p in garment.pieces for e in p.outline}
        if selected <= outlines:
            matches = [s for s in garment.seams if any(x.edge in selected for x in s.a)
                       and any(x.edge in selected for x in s.b)]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise editing.EditError("These edges share more than one seam; select one seam")
    raise editing.EditError("Select one seam, or two outline edges joined by a seam")


class DESIGNBLENDER_OT_join_pieces(Command, Operator):
    """Join sewn outline edges, keeping the piece on the seam's first side"""

    bl_idname = "designblender.join_pieces"
    bl_label = "Join Pieces"

    def execute(self, context):
        from . import simulate
        if simulate.running():
            self.report({"WARNING"}, "Stop simulation before joining pieces")
            return {"CANCELLED"}
        root = state.root(context)
        garment = store.load(root)
        try:
            seam = _join_seam(garment)
            result = shaping.join(garment, seam.id, context.scene.designblender_shape.keep_join_line)
            prepared = shape_object.join_shape(root, garment, result['moves'])
        except (editing.EditError, meshing.MeshError, placement.PlacementError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        store.save(root, garment)
        if prepared is not None:
            shape_object.show(root, *prepared)
        state.hover = None
        state.garment(context)
        state.selection.clear()
        state.selection.update(result['pieces'])
        state.redraw(context)
        if result['messages']:
            self.report({"INFO"}, "; ".join(result['messages']))
        return {"FINISHED"}


class DESIGNBLENDER_MT_shape(Menu):
    bl_label = "Shape"

    def draw(self, context):
        self.layout.operator("designblender.cut")
        self.layout.prop(context.scene.designblender_shape, "sew_cut")
        self.layout.separator()
        self.layout.operator("designblender.join_pieces")
        self.layout.prop(context.scene.designblender_shape, "keep_join_line")
        self.layout.separator()
        self.layout.operator("designblender.pleat")
        _pleat_settings(self.layout, context)


class DESIGNBLENDER_OT_shape_menu(Operator):
    """Open the Pattern Editor's shape commands"""

    bl_idname = "designblender.shape_menu"
    bl_label = "Shape Menu"

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def invoke(self, context, event):
        bpy.ops.wm.call_menu(name="DESIGNBLENDER_MT_shape")
        return {"FINISHED"}


class DESIGNBLENDER_PT_shape(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Shape"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        for tool, label in (("dart", "Dart"), ("spread", "Slash and Spread"), ("offset", "Offset")):
            layout.operator("wm.tool_set_by_id", text=label).name = f"designblender.{tool}_tool"
        layout.prop(context.scene.designblender_shape, "move_outline")
        layout.prop(context.scene.designblender_shape, "sew_cut")
        row = layout.row()
        row.enabled = bool(line_tools._selected_lines(state.garment(context)))
        row.operator("designblender.cut")
        row = layout.row(align=True)
        row.operator("designblender.join_pieces")
        row.prop(context.scene.designblender_shape, "keep_join_line")
        layout.separator()
        row = layout.row()
        row.enabled = len(line_tools._selected_lines(state.garment(context))) == 1
        row.operator("designblender.pleat")
        _pleat_settings(layout, context)


class DartTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.dart_tool"
    bl_label = "Dart"
    bl_description = "Drag a dart inward from an edge, or a diamond dart from its center"
    bl_icon = "ops.mesh.bisect"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (
        ("designblender.dart", {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        ("designblender.shape_hover", {"type": "MOUSEMOVE", "value": "ANY", "any": True}, None),
    )


class SpreadTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.spread_tool"
    bl_label = "Slash and Spread"
    bl_description = "Click near a slash end to open it, or near the middle to open both"
    bl_icon = "ops.transform.shrink_fatten"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (("designblender.spread", {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),)


class OffsetTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.offset_tool"
    bl_label = "Offset"
    bl_description = "Drag an outline or internal line to offset it"
    bl_icon = "ops.mesh.inset"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (("designblender.offset", {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),)


_CLASSES = (ShapeSettings, DESIGNBLENDER_OT_dart, DESIGNBLENDER_OT_shape_hover, DESIGNBLENDER_OT_spread,
            DESIGNBLENDER_OT_offset, DESIGNBLENDER_OT_cut, DESIGNBLENDER_OT_pleat, DESIGNBLENDER_OT_join_pieces, DESIGNBLENDER_MT_shape,
            DESIGNBLENDER_OT_shape_menu, DESIGNBLENDER_PT_shape)
_TOOLS = (DartTool, SpreadTool, OffsetTool)
_menu_key = None


def register():
    global _menu_key
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_shape = PointerProperty(type=ShapeSettings)
    for i, tool in enumerate(_TOOLS):
        bpy.utils.register_tool(tool, separator=i == 0)
    config = bpy.context.window_manager.keyconfigs.addon
    if config:
        keymap = config.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
        item = keymap.keymap_items.new("designblender.shape_menu", "RIGHTMOUSE", "PRESS")
        _menu_key = keymap, item


def unregister():
    global _menu_key
    if _menu_key:
        keymap, item = _menu_key
        keymap.keymap_items.remove(item)
        _menu_key = None
    for tool in reversed(_TOOLS):
        bpy.utils.unregister_tool(tool)
    del bpy.types.Scene.designblender_shape
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
