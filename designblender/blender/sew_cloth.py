# SPDX-License-Identifier: Apache-2.0
"""Use the Pattern Editor's sewing tools on the visible edges of the cloth."""

import bpy
import gpu
import numpy as np
from bpy.types import Operator, WorkSpaceTool

from ..core import sewing
from . import animation, cloth_view, pattern_editor, pin_view, select_tools, sew_tools, simulate, state

_START = (.15, 1, .82, 1)
_END = (1, .64, .16, 1)
_INK = (.025, .025, .03, .9)
_ANGLES = np.linspace(0, 2 * np.pi, 17)
_RING = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_hover = None
_handler = None


def can_sew(context):
    return (context.space_data is not None and context.space_data.type == "VIEW_3D"
            and context.mode == "OBJECT" and not simulate.running() and not animation.running()
            and state.root(context) is not None)


def pick(context, event, start=None):
    global _hover
    _hover = None
    return cloth_view.EdgePick(context, state.root(context), event, start)


class DESIGNBLENDER_OT_hover_sew_cloth(Operator):
    """Show where sewing would begin"""

    bl_idname = "designblender.hover_sew_cloth"
    bl_label = "Highlight Sewing Edge"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return can_sew(context)

    def invoke(self, context, event):
        global _hover
        before = _hover
        hit = pick(context, event)
        if hit.place is not None:
            tool = context.workspace.tools.from_space_view3d_mode("OBJECT")
            part = tool.idname == SewPartTool.bl_idname
            point, snapped = hit.snap() if part and not event.ctrl else (hit.place, False)
            shown = hit.shown
            _hover = (context.region.as_pointer(), tool.idname, shown.root, shown.version, point, snapped)
        if before != _hover:
            context.area.tag_redraw()
        return {"PASS_THROUGH"}


def _stroke(points, color, width, scale):
    pin_view.stroke(points, _INK, (width + 2) * scale)
    pin_view.stroke(points, color, width * scale)


def _dot(point, color, scale):
    _stroke(point + _RING * (3.5 * scale), color, 3, scale)


def _arrow(path, scale):
    """A chevron one quarter of the way along the projected span."""
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if along[-1] < 20 * scale:
        return
    at = along[-1] * .25
    tail, tip = np.array([np.interp([at - 4 * scale, at + 4 * scale], along, axis) for axis in path.T]).T
    delta = tip - tail
    normal = np.array([-delta[1], delta[0]]) * .75
    _stroke([tail + normal, tip, tail - normal], (1, 1, 1, 1), 3, scale)


def _sides(context, shown, sides, scale, mirror=False):
    """Keep separate spans separate even if a side crosses between pieces."""
    ends, paths = [[], []], []
    for side in sides:
        for span in side:
            if span.edge not in shown.lines.by_edge:
                continue
            points = shown.lines.part(shown.samples, span)
            for path, start, end in cloth_view.screen_paths(context.region, context.region_data, points):
                if mirror:
                    pin_view.stroke(path, (1, .8, .4, .55), 3 * scale)
                else:
                    _stroke(path, _END, 4, scale)
                    paths.append(path)
                if start and span is side[0]:
                    ends[0].append(path[0])
                if end and span is side[-1]:
                    ends[1].append(path[-1])
    for pair, color in zip(ends, (_START, _END)):
        if mirror:
            if len(pair) == 2:
                pin_view.stroke(pair, (*color[:3], .6), 1.5 * scale)
        else:
            if len(pair) == 2 and np.linalg.norm(pair[0] - pair[1]) > scale:
                _stroke(pair, color, 1.5, scale)
            for point in pair:
                _dot(point, color, scale)
    # On a drape the two sides can lie on top of one another.
    for path in paths:
        _arrow(path, scale)


def _label(context, garment, sides, point, typed, snapped, lengths=None):
    parts = []
    owners = garment.edge_owners()
    if lengths is None:
        lengths = [sum(sewing.span_length(owners, span) for span in side) for side in sides]
    for side, length in zip(sides, lengths):
        names = dict.fromkeys(owners[s.edge][0].name for s in side)
        parts.append(f"{' / '.join(names)}  {state.format_length(context, length)}")
    if len(lengths) == 2:
        diff = lengths[1] - lengths[0]
        difference = state.format_length(context, abs(diff))
        if difference == state.format_length(context, 0):
            parts.append("Equal length" if abs(diff) < 1e-9 else difference)
        else:
            parts.append(("+" if diff > 0 else "−") + difference)
    if point and len(sides) < 2 and (not sides or point != (sides[0][0].edge, sides[0][0].start)):
        parts.append(select_tools.describe(garment, point[0]))
    if typed:
        parts.append(typed)
    elif snapped:
        parts.append("Snapped")
    return "    ·    ".join(parts)


def _draw():
    context = bpy.context
    preview = state.overlay
    active = isinstance(preview, sew_tools.Preview)
    if not active and _hover is None:
        return
    if not can_sew(context) or context.region_data is None:
        return
    root = state.root(context)
    if active:
        if preview.root != root.session_uid:
            return
    else:
        tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
        if not tool or _hover[:3] != (context.region.as_pointer(), tool.idname, root.session_uid):
            return
    shown = cloth_view.view(context, root)
    if shown is None:
        return
    if active:
        sides, point, snapped, typed = preview.sides, preview.point, preview.snapped, preview.typed
    else:
        if _hover[3] != shown.version:
            return
        point, snapped = _hover[4:]
        sides, typed = [], ""
        if tool.idname == SewTool.bl_idname:
            sides = [[sewing.edge_span(*point)]]
            point = None
    scale = context.preferences.system.ui_scale
    blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        if active and preview.mirror:
            _sides(context, shown, preview.mirror, scale, mirror=True)
        _sides(context, shown, sides, scale)
        if point and point[0] in shown.lines.by_edge:
            pos = shown.lines.position(shown.samples, point)
            screen, front = cloth_view._pixels(context.region, context.region_data, pos[None])
            if front[0]:
                _dot(screen[0], _START, scale)
        label = _label(context, shown.garment, sides, point, typed, snapped, preview.lengths if active else None)
        left, bottom, right, _ = pattern_editor._clear_rect(context.area, context.region, 0)
        select_tools._text(context, (left + right) / 2, bottom + 24 * scale, label, (1, 1, 1, 1), centered=True)
    finally:
        gpu.state.blend_set(blend)


def _keymap(operator):
    return (
        (operator, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        ("designblender.hover_sew_cloth", {"type": "MOUSEMOVE", "value": "ANY", "any": True}, None),
    )


class SewTool(WorkSpaceTool):
    bl_idname = "designblender.sew_cloth_tool"
    bl_label = "Sew Edges"
    bl_description = sew_tools.SewTool.bl_description
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_icon = sew_tools.SewTool.bl_icon
    bl_cursor = "CROSSHAIR"
    bl_keymap = _keymap("designblender.sew")

    def draw_settings(context, layout, tool):
        layout.prop(context.scene, "designblender_mirror_sewing", icon="MOD_MIRROR", toggle=True)
        layout.label(text="Click near matching ends   Shift: collect edges   Enter: next side")


class SewPartTool(WorkSpaceTool):
    bl_idname = "designblender.sew_part_cloth_tool"
    bl_label = "Sew Part"
    bl_description = sew_tools.SewPartTool.bl_description
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_icon = sew_tools.SewPartTool.bl_icon
    bl_cursor = "CROSSHAIR"
    bl_keymap = _keymap("designblender.sew_part")

    def draw_settings(context, layout, tool):
        layout.prop(context.scene, "designblender_mirror_sewing", icon="MOD_MIRROR", toggle=True)
        layout.label(text="Click each start and end   Type a length   Ctrl: no snapping")


def register():
    global _handler
    bpy.utils.register_class(DESIGNBLENDER_OT_hover_sew_cloth)
    bpy.utils.register_tool(SewTool, after={"designblender.draw_cloth_tool"})
    bpy.utils.register_tool(SewPartTool, after={SewTool.bl_idname})
    _handler = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _hover
    _hover = None
    bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
    bpy.utils.unregister_tool(SewPartTool)
    bpy.utils.unregister_tool(SewTool)
    bpy.utils.unregister_class(DESIGNBLENDER_OT_hover_sew_cloth)
