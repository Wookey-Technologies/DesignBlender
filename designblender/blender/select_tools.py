# SPDX-License-Identifier: Apache-2.0
"""Select pieces, edges, internal lines and seams on the 3D cloth.

The selection is the Pattern Editor's own, so every panel acts on it.
"""

from collections import namedtuple

import blf
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import EnumProperty
from bpy.types import Operator, WorkSpaceTool
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from ..core import picking
from ..core.document import piece_edges
from . import cloth_drag, cloth_view, fit_map, hidden_pieces, pattern_editor, seam_view, simulate, state, store

_SAME_PLACE = 5  # pixels within which Ctrl clicks keep going deeper

Hover = namedtuple("Hover", "target label region x y")
_hover = None
_step = None  # (x, y, index into what is there) of the last click
_batches = {}  # (garment, version, item, style) -> batch
_handlers, _keymap_items = [], []


def describe(garment, item):
    """Describe a selected pattern item without building cloth geometry."""
    for piece in garment.pieces:
        if piece.id == item:
            return f"Piece: {piece.name}"
        for number, point in enumerate(piece.points, 1):
            if point == item:
                return f"Point {number}: {piece.name}"
        for number, edge in enumerate(piece.outline, 1):
            if edge.id == item:
                return f"Edge {number}: {piece.name}"
        for number, line in enumerate(piece.lines, 1):
            if line.id == item or any(e.id == item for e in line.edges):
                return f"Internal line {number}: {piece.name}"
        for field, label in (("notches", "Notch"), ("buttons", "Button"), ("buttonholes", "Buttonhole")):
            for number, detail in enumerate(getattr(piece, field), 1):
                if detail.id == item:
                    return f"{label} {number}: {piece.name}"
        for field, label in (("graphics", "Graphic"), ("hardware", "Hardware")):
            for detail in getattr(piece, field):
                if detail.id == item:
                    return f"{label}: {detail.name}"
    owners = garment.edge_owners()
    for seam in garment.seams:
        if seam.id == item:
            names = list(dict.fromkeys(owners[s.edge][0].name for s in seam.a + seam.b))
            return "Seam: " + " / ".join(names)
    for details, label in ((garment.stitches, "Topstitching"), (garment.trims, "Trim"),
                           (garment.attachments, "Held band")):
        for detail in details:
            if detail.id == item:
                name = detail.region.title() if label == "Held band" else detail.name
                return f"{label}: {name}"
    return ""


def selection_names(garment):
    return [describe(garment, item) or "Selected item" for item in sorted(state.selection)]


def _choose(targets, x, y, under, scale):
    """Index of what a click takes, or None. `under` goes one further each time."""
    if not targets:
        return None
    if not under:
        return 0 if targets[0].visible else None
    here = _step is not None and max(abs(x - _step[0]), abs(y - _step[1])) <= _SAME_PLACE * scale
    last = _step[2] if here else 0 if targets[0].visible else -1
    return (last + 1) % len(targets)


def _find(context, event):
    """(targets, chosen index) under the pointer."""
    found = cloth_drag.view_at(context, event.mouse_x, event.mouse_y)
    if found is None:
        return [], None
    _, region, view3d = found
    targets = cloth_view.pick(context, region, view3d, event.mouse_x, event.mouse_y)
    return targets, _choose(targets, event.mouse_x, event.mouse_y, event.ctrl, context.preferences.system.ui_scale)


def _set_hover(context, event, targets, index):
    global _hover
    before = _hover
    if index is None:
        _hover = state.hover = None
        if before is not None:
            state.redraw(context)
        return
    target, active = targets[index], state.root(context)
    root = context.scene.objects[target.root]
    own = active is not None and active.name == target.root
    shown = cloth_view.view(context, root)
    label = describe(shown.garment, target.id)
    if not own:
        label = f"{target.root} · {label}"
    if event.ctrl and len(targets) > 1:
        label += f"   {index + 1} of {len(targets)}"
    _hover = Hover(target, label, context.region.as_pointer(), event.mouse_x - context.region.x, event.mouse_y - context.region.y)
    if before is None or before[:2] != _hover[:2]:
        state.hover = picking.Hit(target.kind, target.id, target.piece, (0.0, 0.0)) if own else None
        state.redraw(context)


class _SelectOperator:
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        # While Simulate runs, the mouse holds the cloth instead.
        return (context.space_data is not None and context.space_data.type == "VIEW_3D" and context.mode == "OBJECT"
                and not simulate.running())


class DESIGNBLENDER_OT_hover_cloth(_SelectOperator, Operator):
    """Highlight what a click would select"""

    bl_idname = "designblender.hover_cloth"
    bl_label = "Highlight on Cloth"

    def invoke(self, context, event):
        _set_hover(context, event, *_find(context, event))
        return {"PASS_THROUGH"}


class DESIGNBLENDER_OT_select_cloth(_SelectOperator, Operator):
    """Select what is highlighted. Shift: add or remove. Ctrl: take what is underneath"""

    bl_idname = "designblender.select_cloth"
    bl_label = "Select on Cloth"

    def invoke(self, context, event):
        global _step
        targets, index = _find(context, event)
        if index is None:
            _step = None
            if not event.shift:
                state.selection.clear()
        else:
            _step = event.mouse_x, event.mouse_y, index
            target = targets[index]
            root, active = context.scene.objects[target.root], state.root(context)
            switched = root != active
            if switched:
                context.scene.designblender.garment = root  # clears the selection
            if not event.shift:
                state.selection.clear()
                state.selection.add(target.id)
            elif target.id in state.selection:
                state.selection.discard(target.id)
            else:
                state.selection.add(target.id)
            if switched:  # the garment being edited is saved, unlike the selection
                bpy.ops.ed.undo_push(message="Choose garment")
        _set_hover(context, event, *_find(context, event))
        state.redraw(context)
        return {"FINISHED"}


# --- Hide and isolate ---------------------------------------------------------


def _redraw_maps():
    """Colors and gap lines drawn over the cloth leave hidden pieces out as well."""
    if fit_map._display is not None and fit_map._display.animation_frame is not None:
        fit_map.clear()
    for display in [fit_map._display, *fit_map._others.values()]:
        if display is not None:
            display.batch = None
    for display in [seam_view._display, *seam_view._others.values()]:
        if display is not None:
            display._batches = None


class DESIGNBLENDER_OT_hide_pieces(Operator):
    """Choose which pieces the 3D view shows. Hidden pieces still simulate, finish and export"""

    bl_idname = "designblender.hide_pieces"
    bl_label = "Hide Pieces"

    action: EnumProperty(items=(
        ("HIDE", "Hide", "Hide the selected pieces in the 3D view. They still simulate, finish and export"),
        ("ISOLATE", "Isolate", "Show only the selected pieces of this garment"),
        ("SHOW", "Show All", "Show every piece again")))

    @classmethod
    def description(cls, context, properties):
        return cls.bl_rna.properties["action"].enum_items[properties.action].description

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and state.garment(context) is not None

    def execute(self, context):
        global _hover
        if self.action == "SHOW":
            for root in store.roots(context.scene):
                hidden_pieces.choose(root, ())
        else:
            root, garment = state.root(context), state.garment(context)
            chosen = {p.id for p in garment.pieces if p.id in state.selection}
            if not chosen:
                self.report({"INFO"}, "Select the pieces to hide" if self.action == "HIDE" else "Select the pieces to keep in view")
                return {"CANCELLED"}
            if root.get("designblender_show_finished"):
                self.report({"INFO"}, "The finished mesh always shows every piece. Choose Simulated in Finished Mesh first")
                return {"CANCELLED"}
            if self.action == "HIDE":
                hidden_pieces.choose(root, hidden_pieces.hidden(root) | chosen)
                state.selection.difference_update(chosen)
            else:
                hidden_pieces.choose(root, {p.id for p in garment.pieces} - chosen)
        _hover = state.hover = None
        _redraw_maps()
        from . import surface_parts
        for root in store.roots(context.scene):
            surface_parts.moved(root)
        state.redraw(context)
        return {"FINISHED"}


# --- Drawing ------------------------------------------------------------------


def _tool_active(context):
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
    return tool is not None and tool.idname == SelectTool.bl_idname


def _nearer(context, amount):
    """Moves drawing a little toward the viewer, so the cloth does not cover it."""
    view = context.region_data
    eye = view.view_matrix.inverted()
    if view.is_perspective:
        place = Matrix.Translation(eye.translation)
        return place @ Matrix.Scale(1 - amount, 4) @ place.inverted()
    return Matrix.Translation(eye.to_3x3() @ Vector((0, 0, view.view_distance * amount)))


def _batch(shown, item, style):
    key = shown.root, shown.version, item, style
    if key not in _batches:
        if style == "fill":
            points = shown.triangles(item)
            _batches[key] = batch_for_shader(gpu.shader.from_builtin("UNIFORM_COLOR"), "TRIS",
                                             {"pos": points.astype(np.float32)}) if len(points) else None
        else:
            paths = ([path for edge in piece_edges(shown.garment.piece(item)) if edge.id in shown.lines.by_edge
                      and not shown.lines.by_edge[edge.id].line for path in shown.lines.paths(shown.samples, edge.id)]
                     if style == "outline" else shown.lines.paths(shown.samples, item))
            points = np.concatenate([np.stack((p[:-1], p[1:]), axis=1).reshape(-1, 3) for p in paths]) if paths else []
            _batches[key] = batch_for_shader(gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR"), "LINES",
                                             {"pos": points.astype(np.float32)}) if len(points) else None
    return _batches[key]


def _draw_item(context, shown, item, color, width):
    piece = any(p.id == item for p in shown.garment.pieces)
    if piece and item not in shown.pieces:
        return
    if piece:
        batch = _batch(shown, item, "fill")
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.depth_test_set("LESS_EQUAL")
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(_nearer(context, .0004))
            shader.bind()
            shader.uniform_float("color", (*color[:3], .16))
            batch.draw(shader)
    batch = _batch(shown, item, "outline" if piece else "path")
    if batch is None:
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    scale = context.preferences.system.ui_scale
    with gpu.matrix.push_pop():
        gpu.matrix.multiply_matrix(_nearer(context, .0015))
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        # What is behind other cloth or the body stays faintly visible.
        for test, part, alpha in (("GREATER", width * .6, .3), ("LESS_EQUAL", width, 1)):
            gpu.state.depth_test_set(test)
            shader.uniform_float("lineWidth", part * scale)
            shader.uniform_float("color", (*color[:3], alpha))
            batch.draw(shader)


def _draw():
    context = bpy.context
    if context.region_data is None or not context.space_data.overlay.show_overlays or context.mode != "OBJECT":
        return
    rows, hover = [], _hover.target if _hover is not None and _tool_active(context) and not simulate.running() else None
    root = state.root(context)
    if root is not None and state.selection:
        shown = cloth_view.view(context, root)
        if shown is not None:
            known = {p.id for p in shown.garment.pieces} | shown.lines.by_edge.keys() | shown.lines.sides.keys()
            known |= {run.line for run in shown.lines.runs if run.line}
            rows = [(shown, item, pattern_editor._SELECTED, 3.5) for item in sorted(state.selection & known)]
    if hover is not None and hover.root in context.scene.objects:
        shown = cloth_view.view(context, context.scene.objects[hover.root])
        if shown is not None and not (root is not None and hover.root == root.name and hover.id in state.selection):
            rows.append((shown, hover.id, pattern_editor._HOVER, 3.5))
    used = {(shown.root, shown.version) for shown, *_ in rows}
    for key in [key for key in _batches if key[:2] not in used]:
        del _batches[key]
    if not rows:
        return
    depth, mask, blend = gpu.state.depth_test_get(), gpu.state.depth_mask_get(), gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_mask_set(False)
        for row in rows:
            _draw_item(context, *row)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.depth_mask_set(mask)
        gpu.state.blend_set(blend)


def _text(context, x, y, label, color, centered=False):
    """A label on a dark plate, kept inside the region."""
    scale = context.preferences.system.ui_scale
    blf.size(0, 12 * scale)
    width, height = blf.dimensions(0, label)
    pad = 6 * scale
    if centered:
        x -= width / 2
    x = max(pad, min(x, context.region.width - width - pad))
    corners = [(x - pad, y - pad), (x + width + pad, y - pad), (x + width + pad, y + height + pad), (x - pad, y + height + pad)]
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    shader.bind()
    shader.uniform_float("color", (.04, .04, .05, .82))
    batch_for_shader(shader, "TRI_FAN", {"pos": corners}).draw(shader)
    blf.color(0, *color)
    blf.position(0, x, y, 0)
    blf.draw(0, label)
    gpu.state.blend_set("NONE")


def hidden_text(context):
    """Which pieces are hidden, or an empty text."""
    names = []
    for root in store.roots(context.scene):
        if hidden_pieces.hidden(root) and not root.get("designblender_show_finished") and root.visible_get():
            names += hidden_pieces.names(root, store.load(root))
    if not names:
        return ""
    more = f" and {len(names) - 3} more" if len(names) > 3 else ""
    return "Hidden: " + ", ".join(names[:3]) + more


def _draw_labels():
    context = bpy.context
    if context.region_data is None:
        return
    scale = context.preferences.system.ui_scale
    hidden = hidden_text(context)
    if hidden:
        left, _, right, top = pattern_editor._clear_rect(context.area, context.region, 0)
        hint = "Alt H: show all" if _tool_active(context) else "Show All is in the Selection tab"
        _text(context, (left + right) / 2, top - 28 * scale, f"{hidden}   ·   {hint}", (1, .72, .25, 1), centered=True)
    if (_hover is not None and _hover.region == context.region.as_pointer() and _tool_active(context)
            and context.space_data.overlay.show_overlays and not simulate.running()):
        _text(context, _hover.x + 18 * scale, _hover.y - 26 * scale, _hover.label, (1, 1, 1, 1))


# --- Registration -------------------------------------------------------------


class SelectTool(WorkSpaceTool):
    bl_idname = "designblender.select_tool"
    bl_label = "Select on Cloth"
    bl_description = ("Click a piece, edge, internal line or seam of the garment. The Pattern Editor selects it too.\n"
                      "Shift: add or remove, Ctrl: what is underneath, H: hide, Shift H: isolate, Alt H: show all")
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_icon = "ops.generic.select"
    bl_keymap = (
        ("designblender.select_cloth", {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        ("designblender.hover_cloth", {"type": "MOUSEMOVE", "value": "ANY", "any": True}, None),
        ("designblender.hover_cloth", {"type": "LEFT_CTRL", "value": "ANY", "any": True}, None),
        ("designblender.hover_cloth", {"type": "RIGHT_CTRL", "value": "ANY", "any": True}, None),
        ("designblender.hide_pieces", {"type": "H", "value": "PRESS"}, {"properties": [("action", "HIDE")]}),
        ("designblender.hide_pieces", {"type": "H", "value": "PRESS", "shift": True}, {"properties": [("action", "ISOLATE")]}),
        ("designblender.hide_pieces", {"type": "H", "value": "PRESS", "alt": True}, {"properties": [("action", "SHOW")]}),
    )

    def draw_settings(context, layout, tool):
        layout.label(text="Shift: add or remove   Ctrl: what is underneath")


@persistent
def _replaced(*_):
    """Undo and loading a file can bring back another garment."""
    _forget()
    state.garment_changed()


@persistent
def _forget(*_):
    global _hover, _step
    _hover = _step = state.hover = None
    _batches.clear()


_CLASSES = (DESIGNBLENDER_OT_hover_cloth, DESIGNBLENDER_OT_select_cloth, DESIGNBLENDER_OT_hide_pieces)
_FILE_HANDLERS = (
    (bpy.app.handlers.load_pre, _forget), (bpy.app.handlers.load_post, _replaced),
    (bpy.app.handlers.undo_post, _replaced), (bpy.app.handlers.redo_post, _replaced),
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.utils.register_tool(SelectTool, separator=True)
    for handlers, function in _FILE_HANDLERS:
        handlers.append(function)
    for callback, stage in ((_draw, "POST_VIEW"), (_draw_labels, "POST_PIXEL")):
        _handlers.append(bpy.types.SpaceView3D.draw_handler_add(callback, (), "WINDOW", stage))


def unregister():
    while _handlers:
        bpy.types.SpaceView3D.draw_handler_remove(_handlers.pop(), "WINDOW")
    for handlers, function in _FILE_HANDLERS:
        handlers.remove(function)
    _forget()
    bpy.utils.unregister_tool(SelectTool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
