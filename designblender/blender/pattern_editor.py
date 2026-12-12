# SPDX-License-Identifier: Apache-2.0
"""The Pattern Editor: a 2D view of the garment's pieces.

It is an editor type of its own in Blender's editor menu. Blender only lets
add-ons create one by defining a node tree type, so this is a node editor
whose tree stays empty, with the pattern drawn on its canvas.
"""

import colorsys
import math
from dataclasses import dataclass, field
from functools import partial

import blf
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, StringProperty
from bpy.types import Menu, NodeTree, Operator, Panel, SpaceNodeEditor
from bl_ui.space_toolsystem_toolbar import NODE_PT_tools_active
from bl_ui.space_toolsystem_common import ToolSelectPanelHelper
from gpu_extras.batch import batch_for_shader
from mathutils.geometry import tessellate_polygon

from ..core import (
    bands, buttons, cloth_scale, curves, document, editing, fabrics, graphics, picking, pins, seam_allowance,
    sewing, sizes, stitches, trims, zippers,
)
from ..core.document import piece_edges
from . import fabric_look, graphic_look, pictures, state, store, stitch_draw

TREE_TYPE = "DesignBlenderPattern"
_tool_subscription = object()
_editor_subscriptions = {}

# The same groups feed the toolbar flyouts and the named Tools menu.
TOOL_GROUPS = (
    ("Select / Edit", ("edit_piece", "edit_shape", "edit_curve", "add_point", "pictures")),
    ("Draw", ("draw_piece", "rectangle_piece", "ellipse_piece", "draw_line", "rectangle_line", "ellipse_line")),
    ("Sew", ("sew", "sew_part", "edit_seam")),
    ("Shape", ("dart", "spread", "offset", "round_corner", "extend_line", "trim_line")),
    ("Details", ("graphics", "place_print", "stitch", "trim", "buttons", "add_button", "add_buttonhole", "hardware", "attachment", "notch")),
)
TOOL_KEYS = (("ONE", "edit_piece"), ("TWO", "edit_shape"), ("THREE", "draw_piece"),
             ("FOUR", "sew"), ("FIVE", "dart"), ("SIX", "graphics"))
_ui_originals = []
_tool_keys = []
_original_tools = None
_original_lookup = None
_lookup_override = None


def active_tool(context):
    return context.workspace.tools.from_space_node(create=False)


def activate_tool(context, name):
    """Choose a garment tool from a canvas, menu or sidebar action."""
    if is_pattern_editor(context):
        region = next(r for r in context.area.regions if r.type == "WINDOW")
        with context.temp_override(region=region):
            bpy.ops.wm.tool_set_by_id(name=f"designblender.{name}_tool")


def _tool_groups():
    tools = {tool.idname: tool for tool in NODE_PT_tools_active._tools.get(TREE_TYPE, ()) if tool is not None}
    return [(label, tuple(tools[f"designblender.{name}_tool"] for name in names
                          if f"designblender.{name}_tool" in tools)) for label, names in TOOL_GROUPS]


def _pattern_tools(cls, context, mode=None):
    mode = mode or (context.space_data.tree_type if context.space_data else None)
    if mode != TREE_TYPE:
        yield from _original_tools.__func__(cls, context, mode)
        return
    for _, tools in _tool_groups():
        if tools:
            yield tools


def _pattern_tool_lookup(cls, context, idname):
    # Blender requests its default node selector when opening a custom tree.
    if is_pattern_editor(context) and idname in {"builtin.select", "builtin.select_box"}:
        idname = "designblender.edit_piece_tool"
    return _original_lookup(cls, context, idname)


class DESIGNBLENDER_OT_choose_pattern_tool(Operator):
    """Choose a garment tool (1: pieces, 2: shape, 3: draw, 4: sew, 5: dart, 6: graphics)"""
    bl_idname = "designblender.choose_pattern_tool"
    bl_label = "Choose Pattern Tool"
    tool: StringProperty()

    @classmethod
    def poll(cls, context):
        return is_pattern_editor(context)

    def execute(self, context):
        activate_tool(context, self.tool)
        return {'FINISHED'}


class DESIGNBLENDER_MT_pattern_tools(Menu):
    bl_label = "Tools"

    def draw(self, context):
        for label, tools in _tool_groups():
            self.layout.label(text=label)
            for tool in tools:
                op = self.layout.operator("designblender.choose_pattern_tool", text=tool.label)
                op.tool = tool.idname.removeprefix("designblender.").removesuffix("_tool")
            self.layout.separator()


def _pattern_header(self, context):
    layout = self.layout
    layout.template_header()
    layout.prop(context.scene.designblender, "garment", text="")
    layout.operator("designblender.new_garment", text="New Garment", icon="ADD")
    layout.menu("DESIGNBLENDER_MT_starters", text="Starter")
    layout.operator("designblender.frame_pattern", text="Frame", icon="VIEWZOOM")
    tool = active_tool(context)
    label = "Tools"
    if tool:
        definition = next((t for _, tools in _tool_groups() for t in tools if t.idname == tool.idname), None)
        if definition:
            label = definition.label
    layout.menu("DESIGNBLENDER_MT_pattern_tools", text=label)
    layout.menu("DESIGNBLENDER_MT_pattern_files")


def _pattern_add(self, context):
    self.layout.menu("DESIGNBLENDER_MT_pattern_tools", text="Garment Tools")
    self.layout.menu("DESIGNBLENDER_MT_starters", text="Starter")


def _filter_draw(cls, draw):
    functions = cls._dyn_ui_initialize()
    original = functions[0]
    def filtered(self, context):
        return (draw if is_pattern_editor(context) else original)(self, context)
    functions[0] = filtered
    _ui_originals.append((cls, original, filtered))

# Canvas units per meter. Blender limits the zoom to about 0.05 to 2.3 pixels
# per canvas unit, so this shows from a hem stitch to a whole garment.
UNITS = 2000.0

_SNAP_PIXELS = 10

_FILL_OFF = (0.4, 0.4, 0.4, 0.25)
_OUTLINE = (0.85, 0.88, 0.92, 1.0)
_CUTTING = (0.75, 0.45, 0.9, 1.0)
_PARTNER = (0.6, 0.75, 0.95, 1.0)
_LINE = (0.55, 0.75, 0.85, 1.0)
_POINT = (1.0, 1.0, 1.0, 1.0)
_NOTCH = (1.0, 0.85, 0.3, 1.0)
_GRAIN = (0.75, 0.8, 0.85, 0.5)
_SELECTED = (1.0, 0.55, 0.1, 1.0)
_HOVER = (1.0, 0.85, 0.6, 1.0)
_IMAGE = (1.0, 0.85, 0.6, 0.4)
_AXIS = (0.7, 0.8, 1.0, 0.55)
_HANDLE = (0.6, 0.6, 0.6, 1.0)
_SEAM_OFF = (0.5, 0.5, 0.5, 0.6)
_BAND = (0.10, 0.48, 0.39, 1.0)
_BAND_OFF = (0.27, 0.33, 0.31, 1.0)
_RAIL = (0.25, 0.9, 0.75, 0.8)
_RAIL_OFF = (0.4, 0.5, 0.45, 0.5)
_RAIL_SELECTED = (1.0, 0.65, 0.2, 1.0)
_CASING = (0.03, 0.03, 0.03, 0.9)

# With more edges than this selected, their lengths would only be clutter.
_MAX_LENGTHS = 12


def is_pattern_editor(context):
    space = context.space_data
    return space is not None and space.type == "NODE_EDITOR" and space.tree_type == TREE_TYPE


def to_table(region, x, y):
    """Convert region pixels to table meters."""
    return np.array(region.view2d.region_to_view(x, y)) / UNITS


def to_region(region, point):
    """Convert table meters to region pixels."""
    x, y = region.view2d.view_to_region(point[0] * UNITS, point[1] * UNITS, clip=False)
    return float(x), float(y)


def pixel_size(region):
    """Size of one pixel in table meters."""
    return float(to_table(region, 1, 0)[0] - to_table(region, 0, 0)[0])


def snap_distance(context, region=None):
    """How near the pointer must be to pick or snap to something, in table meters."""
    return _SNAP_PIXELS * context.preferences.system.ui_scale * pixel_size(region or context.region)


# --- Building what to draw ----------------------------------------------------


@dataclass
class Drawing:
    """Plain geometry in table meters, ready to be sent to the GPU."""

    stitches: list = field(default_factory=list)  # table segments, thickness, linear RGB, selection
    layers: list = field(default_factory=list)  # piece fills, fabric textures, graphics, in table order
    textures: list = field(default_factory=list)  # (piece, triangle corners, image, width, tint)
    graphics: list = field(default_factory=list)  # (piece, cloth corners, graphic, image)
    fills: list = field(default_factory=list)  # (triangle corners, color)
    lines: list = field(default_factory=list)  # (polyline or (n, 2, 2) segments, width in pixels, color)
    points: list = field(default_factory=list)  # (positions, size in pixels, color)
    labels: list = field(default_factory=list)  # (position, text)
    allowance_messages: dict = field(default_factory=dict)


def seam_color(seam):
    """A color that stays with the seam and differs from its neighbors'."""
    number = int(seam.id.split("-")[1])
    return (*colorsys.hsv_to_rgb(number * 0.618034 % 1.0, 0.65, 1.0), 1.0)


def notch_tick(curve, fraction):
    """Tick polyline, point on curve, and label offset for a notch on a table-space curve."""
    t = float(curves.fraction_to_t(curve, fraction))
    where, (x, y) = curves.evaluate(curve, t), curves.tangent(curve, t)
    normal = np.array([-y, x])
    return np.array([where - normal * 0.005, where + normal * 0.005]), where, normal * 0.012


# Translucency keeps white cloth below the pale annotations and black cloth above the grid.
_CLOTH_ALPHA = 0.35


def _fabric_fill(color):
    # Node editor POST_VIEW shaders take display RGB.
    rgb = tuple(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in color)
    return (*rgb, _CLOTH_ALPHA)


def build(garment, selection, hover, format_length=None, looks=None, images=None, mirrored=frozenset(), graphic_handles=True):
    """Work out everything to draw for a garment. Does not use the GPU.

    With `format_length`, selected edges and those at selected points are
    labelled with their length. `mirrored` are seams and marks that change
    together with the selected ones.
    """
    drawing = Drawing()
    colors = {fabric.id: _fabric_fill(fabric.color) for fabric in garment.fabrics}
    pin_unit = None
    partners = set()
    for pair in garment.pairs:
        if (pair.a in selection) != (pair.b in selection):
            partners.add(pair.b if pair.a in selection else pair.a)
    for piece in garment.pieces:
        fill_start, texture_start, graphic_start = len(drawing.fills), len(drawing.textures), len(drawing.graphics)
        color = _FILL_OFF if piece.state == "off" else colors[piece.fabric or garment.default_fabric]
        cloth = _build_piece(drawing, piece, selection, hover, color, piece.id in partners)
        look = (looks or {}).get(piece.fabric or garment.default_fabric)
        if look and piece.state != "off":
            drawing.fills.pop()
            image, mapping = look
            tint = next(f.color for f in garment.fabrics if f.id == (piece.fabric or garment.default_fabric))
            drawing.textures.append((piece, cloth.reshape(-1, 2), image, mapping, tint))
        for graphic in piece.graphics:
            image = (images or {}).get(graphic.id)
            if graphic.visible and image and all(image.size):
                drawing.graphics.append((piece, cloth.reshape(-1, 2), graphic, image))
            corners = editing.to_table(piece, graphics.corners(graphic))
            loop = np.concatenate((corners, corners[:1]))
            if graphic.visible and image is None:
                segments = bands.clip_segments(np.stack((loop[:-1], loop[1:]), axis=1), cloth)
                if len(segments):
                    drawing.lines.append((segments, 1.5, _OUTLINE))
            if graphic.id in selection and graphic_handles:
                drawing.lines.append((loop, 1.5, _SELECTED))
                drawing.points.append((corners, 9.0, _SELECTED))
                top = (corners[2] + corners[3]) / 2
                center = editing.to_table(piece, graphic.position)
                arm = top - center
                handle = top + arm / np.linalg.norm(arm) * 0.025
                drawing.lines.append((np.array([top, handle]), 1.5, _SELECTED))
                drawing.points.append((np.array([handle]), 10.0, _SELECTED))
        for trim in garment.trims:
            for run in trims.paths(garment, trim, piece.id):
                normals = np.column_stack((np.zeros((len(run.points), 2)), np.ones(len(run.points))))
                path3 = np.column_stack((run.points, np.zeros(len(run.points))))
                inward3 = np.column_stack((run.inward, np.zeros(len(run.points))))
                closed = np.linalg.norm(run.points[0]-run.points[-1]) < 1e-9
                mesh = trims.sweep(path3, normals, inward3, trim.width, trim.kind, closed=closed)
                # Project the visible surface at its physical width.
                ring = 16 if trim.kind == 'piping' else 22
                verts = mesh.positions.reshape(-1, ring, 3)
                if len(verts) < 2:
                    continue
                a, b = (0, 8) if trim.kind == 'piping' else (0, 5)
                left, right = verts[:, a, :2], verts[:, b, :2]
                stops = range(len(verts) if closed else len(verts)-1)
                triangles = np.array([[left[i], right[i], right[(i+1)%len(verts)]] for i in stops]
                                     + [[left[i], right[(i+1)%len(verts)], left[(i+1)%len(verts)]] for i in stops])
                color = (*_fabric_fill(trim.color)[:3], 1)
                drawing.fills.append((editing.to_table(piece, triangles.reshape(-1, 2)), color))
                if trim.id in selection:
                    drawing.lines.append((editing.to_table(piece, left), 1.5, _SELECTED))
        if garment.stitches:
            data = stitches.segments(garment, piece.id)
            if len(data.positions):
                chosen = np.isin(data.ids, list(selection | mirrored | ({hover.id} if hover else set())))
                drawing.stitches.append((editing.to_table(piece, data.positions), data.thickness, data.color, chosen))
        if garment.elastics:
            from ..core import elastic
            for path in elastic.drawing(garment, piece):
                drawing.lines.append((stitches._dashes(editing.to_table(piece, path), .004, .003),
                                      4.0, (.7, .22, .95, 1)))
        landmarks = pins.frame(piece) if any(p.area and p.enabled for p in piece.pins) else None
        for pin in piece.pins:
            if not pin.enabled:
                continue
            color = (.3, .85, 1, 1) if pin.hold == 'body' else (1, .4, .3, 1)
            if pin.path:
                edges = pins.path_edges(piece, pin.path)
                paths = [picking.path_polyline(piece, edges)] if edges else []
            elif pin.area:
                paths = [editing.to_table(piece, path) for path in pins.contours(landmarks, pin.area)]
            else:
                angle = np.linspace(0, math.tau, 25)
                circle = np.column_stack((np.cos(angle), np.sin(angle)))
                paths = [editing.to_table(piece, pin.position + circle * pin.radius)]
            for path in paths:
                if pin.path:
                    if pin_unit is None:
                        pin_unit = cloth_scale.pattern_unit(garment.pieces)
                    drawing.lines.append((stitches._dashes(path, .006 * pin_unit, .003 * pin_unit), 3, color))
                else:
                    drawing.lines.append((path, 1.5, color))
        _build_buttons(drawing, piece, selection, hover)
        _build_bands(drawing, garment, piece, cloth, selection | mirrored, hover)
        if piece.symmetry is not None:
            _build_symmetry(drawing, piece, cloth, selection, hover)
        drawing.layers.append((drawing.fills[fill_start:], drawing.textures[texture_start:], drawing.graphics[graphic_start:]))
    for bp, position, hp, target, bid in buttons.fastened_pairs(garment):
        button = buttons.find(garment, bid)[1]
        if bid in selection or button.hole in selection:
            drawing.lines.append((np.array([editing.to_table(garment.piece(bp), position),
                                            editing.to_table(garment.piece(hp), target)]), 1, _SELECTED))
    owners = garment.edge_owners()
    for seam in garment.seams:
        chosen = seam.id in selection
        hovered = hover is not None and hover.id == seam.id
        color = seam_color(seam) if seam.enabled else _SEAM_OFF
        width = 5.0 if chosen or hovered or seam.id in mirrored else 3.0
        add_seam(drawing, seam.a, seam.b, owners, width, color,
                 format_length if chosen and len(selection) <= _MAX_LENGTHS else None, handles=chosen)
        if seam.zipper is not None:
            _build_zipper(drawing, garment, seam, width, color)
    if hover is not None and hover.kind == "edge" and hover.id in owners:
        piece, edge = owners[hover.id]
        drawing.lines.append((picking.path_polyline(piece, [edge]), 3.0, _HOVER))
    elif hover is not None and hover.kind == "dart_place" and hover.id in owners:
        piece, edge = owners[hover.id]
        curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        drawing.points.append((np.array([hover.position]), 9.0, _HOVER))
        if format_length is not None:
            total = curves.length(curve)
            for low, high in ((0, hover.fraction), (hover.fraction, 1)):
                t = float(curves.fraction_to_t(curve, (low + high) / 2))
                drawing.labels.append((curves.evaluate(curve, t), format_length((high - low) * total)))
    elif hover is not None and hover.kind == "notch_place" and hover.id in owners:
        piece, edge = owners[hover.id]
        curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        tick, where, offset = notch_tick(curve, hover.fraction)
        drawing.lines.append((tick, 3.0, _HOVER))
        if format_length is not None:
            distance = min(hover.fraction, 1.0 - hover.fraction) * curves.length(curve)
            drawing.labels.append((where + offset, format_length(distance)))
    elif hover is not None and hover.kind == "notch" and format_length is not None:
        notch = next((n for p in garment.pieces for n in p.notches if n.id == hover.id), None)
        if notch is not None and notch.edge in owners:
            piece, edge = owners[notch.edge]
            curve = editing.to_table(piece, editing.edge_curve(piece, edge))
            _, where, offset = notch_tick(curve, notch.position)
            distance = min(notch.position, 1.0 - notch.position) * curves.length(curve)
            drawing.labels.append((where + offset, format_length(distance)))
    elif hover is not None and hover.kind.endswith("_handle"):
        drawing.points.append((np.array([hover.position]), 9.0, _HOVER))
    if format_length is not None:
        measured = [(piece, edge) for piece, edge in owners.values()
                    if not selection.isdisjoint((edge.id, edge.start, edge.end))]
        for piece, edge in measured if len(measured) <= _MAX_LENGTHS else ():
            curve = editing.edge_curve(piece, edge)
            middle = curves.evaluate(curve, float(curves.fraction_to_t(curve, 0.5)))
            drawing.labels.append((editing.to_table(piece, middle), format_length(curves.length(curve))))
    return drawing


def _build_buttons(drawing, piece, selection, hover):
    for item in buttons.items(piece):
        chosen = item.id in selection
        color = _SELECTED if chosen else _HOVER if hover and hover.id == item.id else (*_fabric_fill(item.color)[:3], 1)
        if isinstance(item, buttons.Button):
            angle = np.linspace(0, math.tau, 49)
            path = np.column_stack((np.cos(angle), np.sin(angle)))*item.diameter/2 + item.position
            drawing.lines.append((editing.to_table(piece, path), 2 if chosen else 1.5, color))
            for x, y in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                pos = np.array(item.position) + np.array([x, y])*item.diameter*.135
                drawing.points.append((editing.to_table(piece, pos)[None], 3, color))
        else:
            ends = buttons.slit(item)
            side = np.array([-math.sin(item.rotation), math.cos(item.rotation)])*.0015
            outline = np.array([ends[0]-side, ends[1]-side, ends[1]+side, ends[0]+side, ends[0]-side])
            drawing.lines.append((editing.to_table(piece, outline), 2 if chosen else 1.5, color))
            drawing.lines.append((editing.to_table(piece, ends), 1, color))
        if chosen:
            drawing.points.append((editing.to_table(piece, item.position)[None], 5, _SELECTED))


def _build_symmetry(drawing, piece, cloth, selection, hover):
    low, high = np.min(list(piece.points.values()), axis=0), np.max(list(piece.points.values()), axis=0)
    ys = np.arange(low[1], high[1], 0.012)
    dashes = np.zeros((len(ys), 2, 2))
    dashes[:, 0, 1], dashes[:, 1, 1] = ys, np.minimum(ys + 0.007, high[1])
    dashes = bands.clip_segments(editing.to_table(piece, dashes), cloth)
    drawing.lines.append((dashes, 1.0, _AXIS))
    wanted = set(selection)
    if hover is not None:
        wanted.add(hover.id)
    images = {piece.symmetry[i] for i in wanted if i in piece.symmetry} - wanted
    edges = {e.id: e for e in piece_edges(piece)}
    for item in images:
        if item in piece.points:
            drawing.points.append((np.array([editing.to_table(piece, piece.points[item])]), 8.0, _IMAGE))
        elif item in edges:
            drawing.lines.append((picking.path_polyline(piece, [edges[item]]), 3.0, _IMAGE))
        else:
            line = next((line for line in piece.lines if line.id == item), None)
            notch = next((n for n in piece.notches if n.id == item), None)
            if line is not None:
                drawing.lines.append((picking.path_polyline(piece, line.edges), 3.0, _IMAGE))
            elif notch is not None:
                curve = editing.to_table(piece, editing.edge_curve(piece, edges[notch.edge]))
                drawing.lines.append((notch_tick(curve, notch.position)[0], 3.0, _IMAGE))
    if hover is not None and hover.kind.endswith("_handle") and hover.id in piece.symmetry:
        edge = edges[piece.symmetry[hover.id]]
        curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        index = 2 if hover.kind == "start_handle" else 1
        drawing.points.append((curve[index:index + 1], 8.0, _IMAGE))


def _build_piece(drawing, piece, selection, hover, color, partner=False):
    outline = picking.path_polyline(piece, piece.outline)
    holes = [picking.path_polyline(piece, line.edges) for line in piece.lines if line.hole]
    loops = [[(x, y, 0.0) for x, y in loop[:-1]] for loop in [outline, *holes]]
    corners = np.array([p for loop in loops for p in loop])
    triangles = corners[np.array(tessellate_polygon(loops), dtype=int).reshape(-1)]
    drawing.fills.append((triangles, color))

    if seam_allowance.has_allowance(piece):
        try:
            cut = editing.to_table(piece, seam_allowance.cutting_line(piece))
            drawing.lines.append((stitches._dashes(cut, .006, .004), 1.0, _CUTTING))
        except editing.EditError as error:
            drawing.allowance_messages[piece.id] = str(error)
    chosen = piece.id in selection
    hovered = hover is not None and hover.kind == "piece" and hover.id == piece.id
    color = _SELECTED if chosen else _HOVER if hovered else _PARTNER if partner else _OUTLINE
    drawing.lines.append((outline, 2.5 if chosen else 1.5, color))
    for line in piece.lines:
        line_chosen = line.id in selection
        line_hovered = hover is not None and hover.kind == "line" and hover.id == line.id
        line_color = _SELECTED if line_chosen else _HOVER if line_hovered else _LINE
        drawing.lines.append((picking.path_polyline(piece, line.edges), 2.5 if line_chosen or line_hovered else 1.5, line_color))

    low, high = picking.piece_bounds(piece)
    middle = (low + high) / 2.0
    _build_grain(drawing, piece, middle, (high - low).min() * 0.15)
    drawing.labels.append((middle, piece.name))

    edges = {edge.id: edge for edge in piece_edges(piece)}
    for edge in edges.values():
        if edge.id not in selection:
            continue
        drawing.lines.append((picking.path_polyline(piece, [edge]), 3.0, _SELECTED))
        curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        if not curves.is_line(curve):
            drawing.lines += [(curve[:2], 1.0, _HANDLE), (curve[2:], 1.0, _HANDLE)]
            drawing.points.append((curve[1:3], 6.0, _SELECTED))
    for notch in piece.notches:
        curve = editing.to_table(piece, editing.edge_curve(piece, edges[notch.edge]))
        tick, _, _ = notch_tick(curve, notch.position)
        notch_chosen = notch.id in selection
        notch_hovered = hover is not None and hover.kind == "notch" and hover.id == notch.id
        notch_color = _SELECTED if notch_chosen else _HOVER if notch_hovered else _NOTCH
        drawing.lines.append((tick, 3.0 if notch_chosen or notch_hovered else 2.0, notch_color))

    ids = list(piece.points)
    places = editing.to_table(piece, [piece.points[i] for i in ids])
    hover_id = hover.id if hover is not None and hover.kind == "point" else None
    for size, color, wanted in (
        (5.0, _POINT, [i not in selection and i != hover_id for i in ids]),
        (8.0, _HOVER, [i == hover_id and i not in selection for i in ids]),
        (8.0, _SELECTED, [i in selection for i in ids]),
    ):
        if any(wanted):
            drawing.points.append((places[wanted], size, color))
    return triangles[:, :2].reshape(-1, 3, 2)


def _build_bands(drawing, garment, piece, cloth, selection, hover):
    """Show where this piece's cloth is held on the body."""
    edges = {edge.id: edge for edge in piece_edges(piece)}
    for attachment in garment.attachments:
        paths = []
        for span in attachment.spans:
            if span.edge in edges:
                curve = editing.to_table(piece, editing.edge_curve(piece, edges[span.edge]))
                ends = sorted(float(t) for t in curves.fraction_to_t(curve, [span.start, span.end]))
                part = curves.subcurve(curve, *ends)
                paths.append((curves.length(part), curves.flatten(part, picking.TOLERANCE)))
        if not paths:
            continue
        chosen = attachment.id in selection or (hover is not None and hover.id == attachment.id)
        rail_color = _RAIL_SELECTED if chosen else _RAIL if attachment.enabled else _RAIL_OFF
        label = None
        for _, path in sorted(paths, key=lambda item: -item[0]):
            fill = bands.band(path, attachment.width, cloth).reshape(-1, 2)
            if len(fill):
                drawing.fills.append((fill, _BAND if attachment.enabled else _BAND_OFF))
            # Halfway into the band, the dashes stay clear of edges and seams.
            dashes, middles = bands.rails(path, attachment.width / 2.0, cloth)
            if len(dashes):
                drawing.lines.append((dashes, 2.0 if chosen else 1.0, rail_color))
            if label is None:
                label = next((m for m in middles if bands.is_on(m, cloth)), None)
        if label is not None:
            drawing.labels.append((label, attachment.region.title()))


def _build_grain(drawing, piece, middle, reach):
    angle = piece.layout.rotation + piece.grain + math.pi / 2.0
    along = np.array([math.cos(angle), math.sin(angle)])
    across = np.array([-along[1], along[0]])
    # Below the middle, so the arrow does not cover the name.
    center = middle - (0.0, reach * 1.6)
    tip = center + along * reach
    drawing.lines.append((np.array([center - along * reach, tip]), 1.0, _GRAIN))
    barbs = [tip - (along * 2 + across) * reach * 0.12, tip, tip - (along * 2 - across) * reach * 0.12]
    drawing.lines.append((np.array(barbs), 1.0, _GRAIN))


def _build_zipper(drawing, garment, seam, width, color):
    closed = seam.zipper.closed if seam.enabled else 0
    for spans in (seam.a, seam.b):
        length = sewing.side_length(garment, spans)
        if not length:
            continue
        count = min(4096, max(2, int(np.ceil(length / .004))))
        fractions = np.unique(np.r_[np.linspace(0, 1, count+1), closed])
        samples = zippers.side_points(garment, spans, fractions)
        points = np.array([editing.to_table(garment.piece(pid), p) for pid, p, _, _ in samples])
        # Bright crossbars mark teeth; the open portion has a thin, dashed center.
        for i, (pid, point, tangent, _) in enumerate(samples):
            piece = garment.piece(pid)
            across = np.array([-tangent[1], tangent[0]]) * .003
            tick = editing.to_table(piece, np.array([point-across, point+across]))
            if fractions[i] <= closed and closed > 0:
                drawing.lines.append((tick, 2, color))
            elif i % 2 == 0:
                drawing.lines.append((tick, 1, (*color[:3], .45)))
        for i in range(len(fractions)-1):
            if fractions[i] >= closed:
                # Cover the plain-seam center before drawing open dashes.
                drawing.lines.append((points[i:i+2], width+1, (.12, .12, .12, 1)))
                if i % 2 == 0:
                    drawing.lines.append((points[i:i+2], 1, color))
        slider = points[int(np.argmin(abs(fractions-closed)))]
        drawing.points.append((slider[None], 12, color))
        drawing.labels.append((slider + (0, .012), 'Zipper'))


def add_side(drawing, spans, owners, width, color):
    """Draw one side of a seam. Returns its start, middle and end, and its length.

    A tick a quarter of the way along shows which ends meet.
    """
    parts = []
    for span in spans:
        piece, edge = owners[span.edge]
        curve = editing.to_table(piece, editing.edge_curve(piece, edge))
        t0, t1 = curves.fraction_to_t(curve, [span.start, span.end])
        part = curves.subcurve(curve, float(t0), float(t1))
        parts.append((curves.length(part), part))
        drawing.lines.append((curves.flatten(part, picking.TOLERANCE), width, color))
    total = sum(size for size, _ in parts)

    def along(fraction):
        left = total * fraction
        for size, part in parts:
            if left <= size:
                break
            left -= size
        t = float(curves.fraction_to_t(part, min(left / size, 1.0))) if size > 0 else 0.0
        return curves.evaluate(part, t), curves.tangent(part, t)

    where, (x, y) = along(0.25)
    across = np.array([-y, x]) * 0.006
    drawing.lines.append((np.array([where - across, where + across]), 2.0, color))
    return (parts[0][1][0], along(0.5)[0], parts[-1][1][-1]), total


def add_seam(drawing, a, b, owners, width, color, format_length=None, handles=False):
    """Draw a seam. With `format_length`, also show how its two sides compare."""
    (start_a, middle_a, end_a), length_a = add_side(drawing, a, owners, width, color)
    (start_b, middle_b, end_b), length_b = add_side(drawing, b, owners, width, color)
    if handles:
        drawing.points.append((np.array([start_a, end_a, start_b, end_b]), 8.0, color))
    if format_length is not None:
        faint = (*color[:3], 0.5)
        drawing.lines += [(np.array([start_a, start_b]), 1.0, faint), (np.array([end_a, end_b]), 1.0, faint)]
        sign = "+" if length_b >= length_a else "-"
        difference = format_length(abs(length_b - length_a))
        drawing.labels.append((middle_a, format_length(length_a)))
        drawing.labels.append((middle_b, f"{format_length(length_b)} ({sign}{difference})"))


# --- Drawing ------------------------------------------------------------------

_cache = None  # (key, batches, labels, moving print)
_texture_batches = {}
_texture_shader = None
_graphic_shader = None
_graphic_batches = {}
_artwork_buffer = None
_display_shader = None


def _textured_batch(piece, corners, image, mapping):
    global _texture_shader
    if _texture_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("fabric_uv")
        interface.smooth("VEC2", "uv")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("BOOL", "linearOutput")
        info.sampler(0, "FLOAT_2D", "image")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "texCoord")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source("void main() { uv = texCoord; gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0); }")
        info.fragment_source("""
            void main() {
                // Gradients of the unwrapped position, so repeats show no seams.
                vec3 pixel = textureGrad(image, fract(uv), dFdx(uv), dFdy(uv)).rgb;
                vec3 linearRGB = max(pixel * color.rgb, vec3(0.0));
                vec3 displayRGB = mix(12.92 * linearRGB,
                    1.055 * pow(linearRGB, vec3(1.0 / 2.4)) - 0.055,
                    step(vec3(0.0031308), linearRGB));
                fragColor = vec4(linearOutput ? linearRGB * color.a : displayRGB, color.a);
            }
        """)
        _texture_shader = gpu.shader.create_from_info(info)
    frame = fabrics.print_frame(piece)
    key = (image.session_uid, tuple(image.size), mapping, frame,
           piece.layout.position, piece.layout.rotation, corners.tobytes())
    saved = _texture_batches.get(piece.id)
    if saved is None or saved[0] != key:
        uv = fabrics.print_uv(editing.to_local(piece, corners), frame)
        if np.isscalar(mapping):  # a repeat width without a Blender material
            matrix = np.diag([1 / mapping, image.size[0] / (mapping * image.size[1]), 1])[:2]
        else:
            matrix = np.asarray(mapping).reshape(2, 3)
        uv = uv @ matrix[:, :2].T + matrix[:, 2]
        positions = np.column_stack((corners * UNITS, np.zeros(len(corners)))).astype(np.float32)
        batch = batch_for_shader(_texture_shader, "TRIS", {"pos": positions, "texCoord": uv.astype(np.float32)})
        _texture_batches[piece.id] = key, batch
    return _texture_shader, _texture_batches[piece.id][1]


def _graphic_batch(piece, corners, graphic, image):
    global _graphic_shader
    if _graphic_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("graphic_uv")
        interface.smooth("VEC2", "uv")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "color")
        info.push_constant("BOOL", "premultiplied")
        info.sampler(0, "FLOAT_2D", "image")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "texCoord")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source("void main() { uv = texCoord; gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0); }")
        info.fragment_source("""
            vec4 associated(ivec2 point, ivec2 size) {
                vec4 pixel = texelFetch(image, clamp(point, ivec2(0), size - 1), 0);
                if (!premultiplied) pixel.rgb *= pixel.a;
                return pixel;
            }
            void main() {
                if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) discard;
                // Associate each texel before filtering so transparent RGB cannot make a fringe.
                ivec2 size = textureSize(image, 0);
                vec2 point = uv * vec2(size) - 0.5;
                ivec2 cell = ivec2(floor(point));
                vec2 weight = fract(point);
                vec4 low = mix(associated(cell, size), associated(cell + ivec2(1, 0), size), weight.x);
                vec4 high = mix(associated(cell + ivec2(0, 1), size), associated(cell + ivec2(1, 1), size), weight.x);
                fragColor = mix(low, high, weight.y) * color.a;
            }
        """)
        _graphic_shader = gpu.shader.create_from_info(info)
    key = (piece.layout.position, piece.layout.rotation, graphic.position, graphic.rotation,
           graphic.width, graphic.height, corners.tobytes())
    saved = _graphic_batches.get(graphic.id)
    if saved is None or saved[0] != key:
        uv = graphics.uv(graphic, editing.to_local(piece, corners))
        positions = np.column_stack((corners * UNITS, np.zeros(len(corners)))).astype(np.float32)
        batch = batch_for_shader(_graphic_shader, "TRIS", {"pos": positions, "texCoord": uv.astype(np.float32)})
        _graphic_batches[graphic.id] = key, batch
    return _graphic_shader, _graphic_batches[graphic.id][1]


def _batches(drawing, print_preview=False, moving=None):
    line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    fill = gpu.shader.from_builtin("UNIFORM_COLOR")
    point = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")

    def batch(shader, kind, positions):
        positions = np.asarray(positions, dtype=float)
        flat = np.zeros((len(positions), 3), dtype=np.float32)
        flat[:, :2] = positions[:, :2] * UNITS
        return batch_for_shader(shader, kind, {"pos": flat})

    result = []
    for fills, textures, artwork in drawing.layers or [(drawing.fills, drawing.textures, drawing.graphics)]:
        result += [(fill, batch(fill, "TRIS", p), color, None, None, None) for p, color in fills]
        for piece, corners, image, mapping, tint in textures:
            shader, textured = _textured_batch(piece, corners, image, mapping)
            alpha = .85 if print_preview else _CLOTH_ALPHA
            entry = [shader, textured, (*tint, alpha), None, None, image]
            result.append(entry)
            if moving is not None and piece.id == state.preview_print:
                moving[piece.id] = entry, corners, mapping
        for piece, corners, graphic, image in artwork:
            shader, textured = _graphic_batch(piece, corners, graphic, image)
            result.append((shader, textured, (1, 1, 1, 1), None, None, image))
    result += [(line, batch(line, "LINES", np.reshape(p, (-1, 2))) if np.ndim(p) == 3 else batch(line, "LINE_STRIP", p),
                color, width, None, None) for p, width, color in drawing.lines]
    result += [(point, batch(point, "POINTS", p), color, None, size, None) for p, size, color in drawing.points]
    if drawing.stitches:
        result.append(stitch_draw.batch(drawing.stitches, UNITS))
    return result


def _draw():
    context = bpy.context
    if not is_pattern_editor(context):
        return
    root = state.root(context)
    over_picture = root is not None and pictures.draw(root, UNITS)
    _draw_garment(context, over_picture)
    overlays = [state.overlay] if state.overlay is not None else []
    if over_picture:
        from . import picture_tools
        overlays.insert(0, picture_tools.handles(context))
    for overlay in overlays:
        _draw_batches(context, _batches(overlay), over_picture)


def _draw_garment(context, over_picture=False):
    from . import mirror_sewing
    global _cache
    garment = state.garment(context)
    if garment is None:
        _cache = None
        return
    root = state.root(context)
    looks = {}
    for fabric in garment.fabrics:
        mat = fabric_look.material(root, fabric.id)
        tex = fabric_look.node(mat, fabric_look.TEXTURE)
        if tex and tex.image and all(tex.image.size) and fabric_look.node(mat, fabric_look.MAPPING):
            try:
                looks[fabric.id] = tex.image, tuple(fabric_look.mapping(mat)[:2].ravel())
            except ValueError:
                continue
    look_key = tuple((fid, image.session_uid, tuple(image.size), mapping) for fid, (image, mapping) in looks.items())
    images = {g.id: graphic_look.image_for_graphic(root, g) for p in garment.pieces for g in p.graphics}
    image_key = tuple((gid, im.session_uid if im else None, tuple(im.size) if im else ()) for gid, im in images.items())
    tool = active_tool(context)
    graphic_handles = tool is not None and tool.idname == "designblender.graphics_tool"
    print_preview = bool(looks and tool and tool.idname in {"designblender.place_print_tool", "designblender.edit_seam_tool"})
    # During a print drag the outlines, marks, seams and other textures stay put.
    moving = state.preview_print
    revision = (root[store.PROPERTY], moving) if moving else state.revision()
    key = (root.session_uid, revision, frozenset(state.selection), state.hover,
           context.scene.designblender.unit, context.scene.designblender_sizes.nested, look_key, image_key,
           mirror_sewing.on(), graphic_handles, print_preview)
    if _cache is None or _cache[0] != key:
        drawing = build(garment, state.selection, state.hover, partial(state.format_length, context), looks, images,
                        mirror_sewing.highlighted(garment), graphic_handles=graphic_handles)
        nested = []
        if context.scene.designblender_sizes.nested:
            nested = _nested_batches(root, garment.current_size)
        slots = {}
        _cache = key, nested + _batches(drawing, print_preview, slots), drawing.labels, slots
    elif moving in _cache[3]:
        entry, corners, mapping = _cache[3][moving]
        entry[0], entry[1] = _textured_batch(garment.piece(moving), corners, entry[5], mapping)

    _draw_batches(context, _cache[1], over_picture or print_preview)


_nested_cache = None


def _nested_batches(root, current):
    global _nested_cache
    # Other sizes stay unchanged during a drag, including structural previews.
    key = root.session_uid, root[store.PROPERTY], current
    if _nested_cache is None or _nested_cache[0] != key:
        saved = store.load(root)
        drawing = Drawing()
        for index, size in enumerate(saved.sizes):
            if size.name == current:
                continue
            color = (*colorsys.hsv_to_rgb((index * .618) % 1, .65, 1), .8)
            view = sizes.at_size(saved, size.name)
            for piece in view.pieces:
                if piece.state == 'off':
                    continue
                for edge in piece_edges(piece):
                    c = editing.edge_curve(piece, edge)
                    drawing.lines.append((editing.to_table(piece, curves.flatten(c, .0001)), 1., color))
        _nested_cache = key, _batches(drawing)
    return _nested_cache[1]


def _with_casing(batches):
    """Add dark edges below pale lines and points, so they show on white paper."""
    lines = [b for b in batches if (b[3] is not None or b[4] is not None) and b[0] != stitch_draw._shader]
    return ([b for b in batches if b[3] is None and b[4] is None]
            + [(shader, batch, (*_CASING[:3], _CASING[3] * color[3]), None if width is None else width + 3.0,
                None if size is None else size + 3.0, None) for shader, batch, color, width, size, _ in lines]
            + [b for b in batches if b[3] is not None or b[4] is not None])


def _draw_batches(context, batches, over_picture=False):
    global _artwork_buffer, _display_shader
    if over_picture:
        batches = _with_casing(batches)
    if not any(shader == _graphic_shader for shader, *_ in batches):
        return _draw_raw(context, batches)
    # Blend artwork in linear light before converting the complete cloth to display RGB.
    viewport = gpu.state.viewport_get()
    width, height = viewport[2:]
    if _artwork_buffer is None or (_artwork_buffer[1].width, _artwork_buffer[1].height) != (width, height):
        texture = gpu.types.GPUTexture((width, height), format='RGBA16F')
        _artwork_buffer = gpu.types.GPUFrameBuffer(color_slots=texture), texture
    surfaces = [b for b in batches if b[3] is None and b[4] is None]
    annotations = [b for b in batches if b[3] is not None or b[4] is not None]
    with _artwork_buffer[0].bind():
        gpu.state.viewport_set(0, 0, width, height)
        gpu.state.active_framebuffer_get().clear(color=(0, 0, 0, 0))
        _draw_raw(context, surfaces, linear=True)
    gpu.state.viewport_set(*viewport)
    if _display_shader is None:
        info = gpu.types.GPUShaderCreateInfo()
        info.sampler(0, 'FLOAT_2D', 'image')
        info.vertex_in(0, 'VEC2', 'pos')
        interface = gpu.types.GPUStageInterfaceInfo('cloth_display')
        interface.smooth('VEC2', 'uv')
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.vertex_source('void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }')
        info.fragment_source('''
            void main() {
                vec4 pixel = texture(image, uv);
                vec3 rgb = max(pixel.rgb / max(pixel.a, 1e-8), vec3(0.0));
                vec3 displayRGB = mix(12.92 * rgb,
                    1.055 * pow(rgb, vec3(1.0 / 2.4)) - 0.055,
                    step(vec3(0.0031308), rgb));
                fragColor = vec4(displayRGB * pixel.a, pixel.a);
            }
        ''')
        _display_shader = gpu.shader.create_from_info(info)
    _display_shader.bind()
    _display_shader.uniform_sampler('image', _artwork_buffer[1])
    batch = batch_for_shader(_display_shader, 'TRI_FAN', {'pos': [(-1, -1), (1, -1), (1, 1), (-1, 1)]})
    gpu.state.blend_set('ALPHA_PREMULT')
    batch.draw(_display_shader)
    _draw_raw(context, annotations)


def _draw_raw(context, batches, linear=False):
    scale = context.preferences.system.ui_scale
    viewport = gpu.state.viewport_get()[2:]
    gpu.state.blend_set('ALPHA_PREMULT' if linear else 'ALPHA')
    for shader, batch, color, width, size, image in batches:
        if shader == stitch_draw._shader:
            stitch_draw.draw(shader, batch, viewport, pixel_size(context.region), scale)
            continue
        shader.bind()
        if linear and image is None:
            rgb = np.array(color[:3])
            rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            color = (*rgb * color[3], color[3])
        shader.uniform_float("color", color)
        if image is not None:
            if shader == _texture_shader:
                shader.uniform_bool('linearOutput', linear)
            if shader == _graphic_shader:
                shader.uniform_bool('premultiplied', image.alpha_mode == 'PREMUL')
            # Blender keeps this texture and updates it when the image changes.
            shader.uniform_sampler("image", gpu.texture.from_image(image))
            shader.uniform_float("ModelViewProjectionMatrix",
                                 gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
        if width is not None:
            shader.uniform_float("viewportSize", viewport)
            shader.uniform_float("lineWidth", width * scale)
        if size is not None:
            gpu.state.point_size_set(size * scale)
        batch.draw(shader)
    gpu.state.blend_set("NONE")


def _draw_labels():
    context = bpy.context
    if not is_pattern_editor(context):
        return
    labels = list(_cache[2]) if _cache is not None else []
    if state.overlay is not None:
        labels += state.overlay.labels
    blf.size(0, 12 * context.preferences.system.ui_scale)
    blf.color(0, 1.0, 1.0, 1.0, 0.9)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0.0, 0.0, 0.0, 0.8)
    for where, text in labels:
        x, y = to_region(context.region, where)
        blf.position(0, x - blf.dimensions(0, text)[0] / 2.0, y, 0)
        blf.draw(0, text)
    blf.disable(0, blf.SHADOW)


# --- Blender types ------------------------------------------------------------


class PatternTree(NodeTree):
    """Draft and sew garment pieces in 2D"""

    bl_idname = TREE_TYPE
    bl_label = "Pattern Editor"
    bl_icon = "MOD_CLOTH"


class DESIGNBLENDER_OT_new_garment(Operator):
    """Add an empty garment and start editing it"""

    bl_idname = "designblender.new_garment"
    bl_label = "New Garment"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        context.scene.designblender.garment = store.create(context, document.new_garment("Garment"))
        state.selection.clear()
        state.redraw(context)
        return {"FINISHED"}


def _clear_rect(area, region, margin):
    """Unoccluded pixel rect (left, bottom, right, top) inside `region`."""
    inset_left = inset_right = inset_bottom = inset_top = 0.0
    rx0, ry0 = region.x, region.y
    rx1, ry1 = rx0 + region.width, ry0 + region.height
    for other in area.regions:
        if other == region or other.type == "WINDOW" or other.width <= 1 or other.height <= 1:
            continue
        ox0, ox1 = max(rx0, other.x), min(rx1, other.x + other.width)
        oy0, oy1 = max(ry0, other.y), min(ry1, other.y + other.height)
        if ox1 <= ox0 or oy1 <= oy0:
            continue
        if other.type in {"HEADER", "TOOL_HEADER", "FOOTER", "ASSET_SHELF", "ASSET_SHELF_HEADER"} or other.alignment in {"TOP", "BOTTOM"}:
            if other.y + other.height / 2.0 >= ry0 + region.height / 2.0:
                inset_top = max(inset_top, float(ry1 - other.y))
            else:
                inset_bottom = max(inset_bottom, float(other.y + other.height - ry0))
        else:
            if other.x + other.width / 2.0 <= rx0 + region.width / 2.0:
                inset_left = max(inset_left, float(other.x + other.width - rx0))
            else:
                inset_right = max(inset_right, float(rx1 - other.x))
    left, right = inset_left + margin, region.width - inset_right - margin
    if right <= left:
        left, right = inset_left, region.width - inset_right
    if right <= left:
        left, right = 0.0, float(region.width)
    bottom, top = inset_bottom + margin, region.height - inset_top - margin
    if top <= bottom:
        bottom, top = inset_bottom, region.height - inset_top
    if top <= bottom:
        bottom, top = 0.0, float(region.height)
    return left, bottom, right, top


def _zoom_border_rect(region_width, region_height, box_pixels, clear_rect):
    """Integer zoom_border bounds placing `box_pixels` centered inside `clear_rect`."""
    x0, y0, x1, y1 = box_pixels
    left, bottom, right, top = clear_rect
    bw, bh = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    avail_w, avail_h = max(right - left, 1.0), max(top - bottom, 1.0)
    scale = min(avail_w / bw, avail_h / bh)
    zw = max(region_width / scale, 8.0)
    zh = max(region_height / scale, 8.0)
    bx, by = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    cx_target, cy_target = (left + right) / 2.0, (bottom + top) / 2.0
    zcx = bx - (cx_target - region_width / 2.0) / scale
    zcy = by - (cy_target - region_height / 2.0) / scale
    return (
        math.floor(zcx - zw / 2.0),
        math.ceil(zcx + zw / 2.0),
        math.floor(zcy - zh / 2.0),
        math.ceil(zcy + zh / 2.0),
    )


def frame(context, boxes):
    """Fit boxes, each given by its lowest and highest corner, in the view."""
    box = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
    region = (context.region if context.region and context.region.type == "WINDOW"
              else next(r for r in context.area.regions if r.type == "WINDOW"))
    margin = 36.0 * context.preferences.system.ui_scale
    clear = _clear_rect(context.area, region, margin)
    # Zooming to a rectangle given in the current view's pixels. A second pass
    # cleans up integer rounding when starting zoomed far out.
    for _ in range(2):
        (x0, y0), (x1, y1) = to_region(region, box[0]), to_region(region, box[1])
        xmin, xmax, ymin, ymax = _zoom_border_rect(region.width, region.height, (x0, y0, x1, y1), clear)
        if context.region == region:
            bpy.ops.view2d.zoom_border(
                xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, wait_for_input=False, zoom_out=False)
        else:
            with context.temp_override(region=region):
                bpy.ops.view2d.zoom_border(
                    xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, wait_for_input=False, zoom_out=False)
        (nx0, ny0), (nx1, ny1) = to_region(region, box[0]), to_region(region, box[1])
        left, bottom, right, top = clear
        if nx0 >= left - 1 and nx1 <= right + 1 and ny0 >= bottom - 1 and ny1 <= top + 1 and xmax - xmin >= 100:
            break
    context.area.tag_redraw()
    return {"FINISHED"}


class DESIGNBLENDER_OT_frame_pattern(Operator):
    """Fit the selected pieces, or all of them, in the view"""

    bl_idname = "designblender.frame_pattern"
    bl_label = "Frame Pattern"

    everything: BoolProperty(name="Everything", description="Ignore the selection", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return (is_pattern_editor(context)
                and context.area is not None
                and any(r.type == "WINDOW" for r in context.area.regions)
                and bool(state.garment(context)))

    def execute(self, context):
        garment = state.garment(context)
        chosen = None if self.everything else state.selection & {p.id for p in garment.pieces}
        box = picking.garment_bounds(garment, chosen or None)
        boxes = [] if chosen else pictures.bounds(state.root(context))
        if box is None:
            return frame(context, boxes) if boxes else {"CANCELLED"}
        boxes.append(box)
        if context.scene.designblender_sizes.nested:
            for size in garment.sizes:
                if size.name != garment.current_size:
                    other = picking.garment_bounds(sizes.at_size(garment, size.name), chosen or None)
                    if other is not None:
                        boxes.append(other)
        for piece in garment.pieces:
            if chosen and piece.id not in chosen:
                continue
            if seam_allowance.has_allowance(piece):
                try:
                    cut = editing.to_table(piece, seam_allowance.cutting_line(piece))
                    boxes.append((cut.min(axis=0), cut.max(axis=0)))
                except editing.EditError:
                    pass
        if not chosen:
            from . import print_tools
            pbox = print_tools.preview_bounds(context)
            if pbox is not None:
                boxes.append(pbox)
        return frame(context, boxes)


class DESIGNBLENDER_PT_garment(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Garment"
    bl_order = 0

    @classmethod
    def poll(cls, context):
        return is_pattern_editor(context)

    def draw(self, context):
        layout = self.layout
        ToolSelectPanelHelper.draw_active_tool_header(context, layout, show_tool_icon_always=True)
        layout.prop(context.scene.designblender, "garment", text="")
        row = layout.row(align=True)
        row.operator(DESIGNBLENDER_OT_new_garment.bl_idname, icon="ADD")
        row.menu("DESIGNBLENDER_MT_starters", text="Starter", icon="MOD_CLOTH")
        garment = state.garment(context)
        if garment is not None:
            from .placement_tools import draw_size
            draw_size(layout, state.root(context))
            layout.label(text=f"{len(garment.pieces)} pieces, {len(garment.seams)} seams")
            layout.operator(DESIGNBLENDER_OT_frame_pattern.bl_idname, icon="VIEWZOOM")
            layout.prop(context.scene.designblender_fabric, "garment_particle_distance")
        layout.prop(context.scene.designblender, "unit")


_CLASSES = (
    PatternTree,
    DESIGNBLENDER_OT_choose_pattern_tool,
    DESIGNBLENDER_MT_pattern_tools,
    DESIGNBLENDER_OT_new_garment,
    DESIGNBLENDER_OT_frame_pattern,
    DESIGNBLENDER_PT_garment,
)
_handlers = []


@persistent
def _forget_textures(*_):
    global _cache, _nested_cache
    _cache = _nested_cache = None
    _texture_batches.clear()
    _graphic_batches.clear()


_TEXTURE_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def _initialize_editor(window_id, area_id):
    """Replace Blender's node selector when entering a pattern view."""
    for window in bpy.context.window_manager.windows:
        if window.as_pointer() != window_id:
            continue
        for area in window.screen.areas:
            if area.as_pointer() != area_id or area.ui_type != TREE_TYPE:
                continue
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if region is None:
                continue
            with bpy.context.temp_override(window=window, area=area, region=region):
                tool = window.workspace.tools.from_space_node()
                if tool is None or not tool.idname.startswith("designblender."):
                    bpy.ops.wm.tool_set_by_id(name="designblender.edit_piece_tool")


def _initialize_editors():
    """Watch each area so unrelated editor changes leave its shared tool alone."""
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            key = (window.as_pointer(), area.as_pointer())
            space = area.spaces.active
            previous = _editor_subscriptions.get(key)
            if previous is not None:
                if previous[0] == space.as_pointer():
                    continue
                bpy.msgbus.clear_by_owner(previous[1])
            owner = object()
            _editor_subscriptions[key] = (space.as_pointer(), owner)
            # Watch the area itself, including a switch away and back in one tick.
            bpy.msgbus.subscribe_rna(key=area.path_resolve("ui_type", False), owner=owner,
                                    args=key, notify=_initialize_editor)
            if area.type == "NODE_EDITOR":
                bpy.msgbus.subscribe_rna(key=space.path_resolve("tree_type", False), owner=owner,
                                        args=key, notify=_initialize_editor)
            _initialize_editor(*key)
    windows = {w.as_pointer() for w in bpy.context.window_manager.windows}
    areas = {a.as_pointer() for screen in bpy.data.screens for a in screen.areas}
    for key in list(_editor_subscriptions):
        if key[0] not in windows or key[1] not in areas:
            bpy.msgbus.clear_by_owner(_editor_subscriptions.pop(key)[1])


def _forget_editors():
    for _, owner in _editor_subscriptions.values():
        bpy.msgbus.clear_by_owner(owner)
    _editor_subscriptions.clear()


@persistent
def _watch_editors(*_):
    _forget_editors()
    bpy.msgbus.subscribe_rna(key=(bpy.types.SpaceNodeEditor, "tree_type"), owner=_tool_subscription,
                            args=(), notify=_initialize_editors)
    bpy.msgbus.subscribe_rna(key=(bpy.types.Area, "ui_type"), owner=_tool_subscription,
                            args=(), notify=_initialize_editors)
    if not bpy.app.timers.is_registered(_initialize_editors):
        bpy.app.timers.register(_initialize_editors)


def register():
    global _original_tools, _original_lookup, _lookup_override
    for handlers in _TEXTURE_HANDLERS:
        handlers.append(_forget_textures)
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    # Blender looks for tools by tree type, so ours stay out of other node editors.
    NODE_PT_tools_active._tools.setdefault(TREE_TYPE, [])
    _original_tools = NODE_PT_tools_active.__dict__["tools_from_context"]
    NODE_PT_tools_active.tools_from_context = classmethod(_pattern_tools)
    _lookup_override = NODE_PT_tools_active.__dict__.get("_tool_get_by_id")
    _original_lookup = NODE_PT_tools_active._tool_get_by_id.__func__
    NODE_PT_tools_active._tool_get_by_id = classmethod(_pattern_tool_lookup)
    _filter_draw(bpy.types.NODE_HT_header, _pattern_header)
    _filter_draw(bpy.types.NODE_MT_add, _pattern_add)
    config = bpy.context.window_manager.keyconfigs.addon
    if config:
        keymap = config.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
        for key, tool in TOOL_KEYS:
            item = keymap.keymap_items.new("designblender.choose_pattern_tool", key, "PRESS")
            item.properties.tool = tool
            _tool_keys.append((keymap, item))
    _watch_editors()
    bpy.app.handlers.load_post.append(_watch_editors)
    _handlers.append(SpaceNodeEditor.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW"))
    _handlers.append(SpaceNodeEditor.draw_handler_add(_draw_labels, (), "WINDOW", "POST_PIXEL"))


def unregister():
    global _cache, _nested_cache, _texture_shader, _graphic_shader, _artwork_buffer, _display_shader
    _artwork_buffer = None
    bpy.msgbus.clear_by_owner(_tool_subscription)
    _forget_editors()
    bpy.app.handlers.load_post.remove(_watch_editors)
    if bpy.app.timers.is_registered(_initialize_editors):
        bpy.app.timers.unregister(_initialize_editors)
    _display_shader = None
    while _tool_keys:
        keymap, item = _tool_keys.pop()
        keymap.keymap_items.remove(item)
    while _ui_originals:
        cls, original, filtered = _ui_originals.pop()
        functions = cls._dyn_ui_initialize()
        if filtered in functions:
            functions[functions.index(filtered)] = original
    NODE_PT_tools_active.tools_from_context = _original_tools
    if _lookup_override is None:
        del NODE_PT_tools_active._tool_get_by_id
    else:
        NODE_PT_tools_active._tool_get_by_id = _lookup_override
    for handlers in _TEXTURE_HANDLERS:
        handlers.remove(_forget_textures)
    _forget_textures()
    _texture_shader = None
    _graphic_shader = None
    stitch_draw._shader = None
    while _handlers:
        SpaceNodeEditor.draw_handler_remove(_handlers.pop(), "WINDOW")
    _cache = None
    NODE_PT_tools_active._tools.pop(TREE_TYPE, None)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
