# SPDX-License-Identifier: Apache-2.0
"""3D View Measure tool, garment Checks panel and live Show Stretch overlay."""

import blf
import bmesh
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, SpaceView3D, WorkSpaceTool
from bpy_extras.view3d_utils import (
    location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d,
)
from gpu_extras.batch import batch_for_shader
from mathutils import Vector, geometry

from ..core import checks, measure, meshing, placement
from . import body, shape_object, simulate, state, store
from .pattern_tool import MouseTool

_TAPE_COLOR = (1.0, 0.85, 0.15, 1.0)
_BODY_COLOR = (0.35, 0.85, 1.0, 0.75)
_GARMENT_COLOR = (1.0, 0.45, 0.15, 1.0)
_CHORD_COLOR = (1.0, 1.0, 1.0, 0.55)

_measurement = None   # active Measure tool display data; leaves no scene objects
_findings = None      # list[checks.Finding] from last Check Garment
_findings_stamp = None  # what the garment and body were when checked
_draw_handlers = []
_keymaps = []


def _redraw(self=None, context=None):
    if (ctx := context or bpy.context) is not None:
        state.redraw(ctx)


def clear_state(*_):
    """Drop in-memory measurements and check results."""
    global _measurement, _findings, _findings_stamp
    _measurement = _findings = _findings_stamp = None


def _stamp(context, root):
    """Changes when the pattern, the cloth's shape or the choice and place of the body does."""
    obj, target = shape_object.find(root), context.scene.designblender.body
    return (root.session_uid, root[store.PROPERTY],
            shape_object.read(obj).positions.tobytes() if obj is not None else None,
            (target.session_uid, tuple(map(tuple, target.matrix_world))) if target is not None else None)


class CheckSettings(PropertyGroup):
    measure_mode: EnumProperty(
        name="Measure", default="GIRTH",
        description="Measure a girth around the body, or the length between two points",
        items=(("GIRTH", "Girth", "Click the body for a horizontal girth; drag to tilt"),
               ("LENGTH", "Length", "Click two points on the body for straight and surface length")),
    )
    show_stretch: BoolProperty(
        name="Show Stretch", default=False, update=_redraw,
        description="Color the cloth from blue (no stretch) through green to red at the limit",
    )
    stretch_limit: FloatProperty(
        name="Stretch Limit", default=10.0, min=1.0, max=100.0, soft_min=1.0, soft_max=50.0,
        subtype="PERCENTAGE", precision=0, update=_redraw, description="Stretch shown as red",
    )


def _hit_body(context, event, target):
    """World hit point on the evaluated body mesh under the pointer, or None."""
    region, rv3d = context.region, context.region_data
    coord = (event.mouse_x - region.x, event.mouse_y - region.y)
    ro, rd = region_2d_to_origin_3d(region, rv3d, coord), region_2d_to_vector_3d(region, rv3d, coord)
    evaluated = target.evaluated_get(context.evaluated_depsgraph_get())
    inv = evaluated.matrix_world.inverted()
    hit, loc, _, _ = evaluated.ray_cast(inv @ ro, (inv.to_3x3() @ rd).normalized())
    return np.array(evaluated.matrix_world @ loc, dtype=float) if hit else None


def _compute_girth(context, body_mesh, shape, seed, normal, view_out):
    fmt = lambda v: state.format_length(context, v)
    sections = []
    if shape is not None and len(shape.triangles):
        result = measure.garment_girth(
            body_mesh.positions, body_mesh.triangles, shape.positions, shape.triangles, seed, normal, seed)
        girth, sections = result.body, result.sections
        if result.ease is not None:
            sign, inc = ("+" if result.ease >= 0 else "-"), ("" if result.complete else " (incomplete)")
            label = f"Body: {fmt(girth.tape_length)}  |  Garment: {fmt(result.length)}{inc}  |  Ease: {sign}{fmt(abs(result.ease))}"
        else:
            label = f"Body: {fmt(girth.tape_length)}"
    else:
        girth = result = measure.body_girth(body_mesh.positions, body_mesh.triangles, seed, normal, seed)
        extra = f"  (Surface: {fmt(girth.length)})" if abs(girth.length - girth.tape_length) > 0.001 else ""
        label = f"Girth: {fmt(girth.tape_length)}{extra}"
    anchor = girth.tape_loop[int(np.argmax(girth.tape_loop @ view_out))]
    return {"kind": "girth", "tape": girth.tape_loop, "body_loop": girth.loop, "sections": sections,
            "complete": getattr(result, "complete", True), "anchor": anchor, "label": label, "result": result}


def _finding_summary(context, f):
    if f.skipped:
        return f"{f.label}: not checked ({f.message.lower()})"
    if f.count == 0:
        return f"{f.label}: OK"
    fmt = lambda v: state.format_length(context, v)
    if f.kind == "body_penetration":
        return f"{f.label}: {f.count} (max {fmt(f.detail['deepest'])})"
    if f.kind == "open_seam":
        return f"{f.label}: {f.count} (max {fmt(f.detail['max_gap'])})"
    if f.kind == "seam_length" and f.detail.get("seams"):
        _, la, lb, _ = max(f.detail["seams"], key=lambda x: x[3])
        return f"{f.label}: {f.count} ({fmt(la)} vs {fmt(lb)})"
    return f"{f.label}: {f.count}"


# --- Measure tool and operators -----------------------------------------------


class DESIGNBLENDER_OT_measure(MouseTool, Operator):
    """Click the body for a girth (drag to tilt), or click two points for a length"""

    bl_idname = "designblender.measure"
    bl_label = "Measure"

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == "VIEW_3D"
                and context.region is not None and context.region.type == "WINDOW"
                and context.region_data is not None)

    def invoke(self, context, event):
        global _measurement
        target = context.scene.designblender.body
        if target is None:
            self.report({"ERROR"}, "Choose a body first")
            return {"CANCELLED"}
        try:
            body_mesh = body.read(context, target, require_closed=False)
        except body.BodyError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if (hit := _hit_body(context, event, target)) is None:
            return {"CANCELLED"}

        if context.scene.designblender_checks.measure_mode == "LENGTH" or event.shift:
            if _measurement and _measurement["kind"] == "length" and _measurement["p1"] is None:
                p0 = _measurement["p0"]
                try:
                    res = measure.body_length(body_mesh.positions, body_mesh.triangles, p0, hit)
                except measure.MeasureError as error:
                    self.report({"ERROR"}, str(error))
                    return {"CANCELLED"}
                fmt = lambda v: state.format_length(context, v)
                _measurement = {"kind": "length", "p0": p0, "p1": hit, "path": res.path,
                                "anchor": res.path[len(res.path) // 2], "result": res,
                                "label": f"Surface: {fmt(res.surface)}  (Straight: {fmt(res.straight)})"}
            else:
                _measurement = {"kind": "length", "p0": hit, "p1": None, "path": None,
                                "anchor": hit, "label": "Click second point...", "result": None}
            state.redraw(context)
            return {"FINISHED"}

        root = state.root(context)
        shape_obj = shape_object.find(root) if root is not None else None
        shape = shape_object.read(shape_obj) if shape_obj is not None else None
        view_out = np.array(context.region_data.view_rotation @ Vector((0.0, 0.0, 1.0)), float)
        try:
            _measurement = _compute_girth(context, body_mesh, shape, hit, np.array([0.0, 0.0, 1.0]), view_out)
        except measure.MeasureError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.body_mesh, self.shape, self.seed, self.view_out = body_mesh, shape, hit, view_out
        self._pressed_at, self.dragged = (event.mouse_x, event.mouse_y), False
        context.workspace.status_text_set("Drag: tilt girth plane    Esc: clear measurement")
        context.window_manager.modal_handler_add(self)
        state.redraw(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        global _measurement
        if self.navigating(event):
            return {"PASS_THROUGH"}
        if event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE"}:
            _measurement = None
            return self.cancelled(context)
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            return self.finish(context)
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            self.read_drag(context, event)
            if self.dragged:
                region, rv3d = context.region, context.region_data
                coord = (event.mouse_x - region.x, event.mouse_y - region.y)
                ro, rd = region_2d_to_origin_3d(region, rv3d, coord), region_2d_to_vector_3d(region, rv3d, coord)
                pt = geometry.intersect_line_plane(ro, ro + rd, Vector(self.seed), Vector(self.view_out))
                if pt is not None and float(np.linalg.norm(n := np.cross(np.array(pt, float) - self.seed, -self.view_out))) > 1e-6:
                    try:
                        _measurement = _compute_girth(context, self.body_mesh, self.shape, self.seed, n, self.view_out)
                        state.redraw(context)
                    except measure.MeasureError:
                        pass
        return {"RUNNING_MODAL"}


class DESIGNBLENDER_OT_clear_measure(Operator):
    """Clear the active 3D measurement overlay"""

    bl_idname = "designblender.clear_measure"
    bl_label = "Clear Measurement"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return _measurement is not None and not simulate.running()

    def execute(self, context):
        global _measurement
        _measurement = None
        state.redraw(context)
        return {"FINISHED"}


class MeasureTool(WorkSpaceTool):
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_idname = "designblender.measure_tool"
    bl_label = "Measure"
    bl_description = "Click the body for a girth (drag to tilt), or click two points for a length"
    bl_icon = "ops.view3d.ruler"
    bl_keymap = (
        (DESIGNBLENDER_OT_measure.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        (DESIGNBLENDER_OT_clear_measure.bl_idname, {"type": "ESC", "value": "PRESS"}, None),
    )

    def draw_settings(context, layout, tool):
        layout.prop(context.scene.designblender_checks, "measure_mode", expand=True)


# --- Check operators and panel ------------------------------------------------


class DESIGNBLENDER_OT_check_garment(Operator):
    """Run all geometry and sewing checks on the current garment"""

    bl_idname = "designblender.check_garment"
    bl_label = "Check Garment"

    @classmethod
    def poll(cls, context):
        if state.root(context) is None:
            cls.poll_message_set("Create or choose a garment first")
            return False
        return True

    def execute(self, context):
        global _findings, _findings_stamp
        root = state.root(context)
        garment = store.load(root)
        try:
            mesh, positions, _ = shape_object.starting_shape(root, garment)
            if not mesh.pieces:
                raise placement.PlacementError("Place at least one piece in 3D first")
            target = context.scene.designblender.body
            b_mesh = body.read(context, target) if target is not None else None
        except (meshing.MeshError, placement.PlacementError, body.BodyError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _findings = checks.run_all(garment, mesh, positions,
                                   b_mesh.positions if b_mesh else None, b_mesh.triangles if b_mesh else None)
        _findings_stamp = _stamp(context, root)
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_OT_select_check_finding(Operator):
    """Select the vertices affected by a check finding on the 3D garment"""

    bl_idname = "designblender.select_check_finding"
    bl_label = "Select Affected Vertices"
    bl_options = {"REGISTER", "UNDO"}

    kind: StringProperty(name="Check Kind")

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        return (root is not None and _findings is not None and shape_object.find(root) is not None
                and _findings_stamp == _stamp(context, root))

    def execute(self, context):
        finding = next((f for f in (_findings or ()) if f.kind == self.kind), None)
        obj = shape_object.find(state.root(context))
        if finding is None or not len(finding.vertices) or obj is None:
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for other in context.view_layer.objects:
            other.select_set(other == obj)
        context.view_layer.objects.active = obj
        wanted = {int(i) for i in finding.vertices if 0 <= int(i) < len(obj.data.vertices)}
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        for item in (*bm.edges, *bm.faces):
            item.select = False
        for v in bm.verts:
            v.select = v.index in wanted
        bm.select_flush_mode()
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        context.tool_settings.mesh_select_mode = (True, False, False)
        bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class DESIGNBLENDER_PT_checks(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Checks"

    def draw(self, context):
        layout, settings = self.layout, context.scene.designblender_checks
        layout.operator(DESIGNBLENDER_OT_check_garment.bl_idname, icon="CHECKMARK")
        root = state.root(context)
        if root is not None and _findings is not None and _findings_stamp[0] == root.session_uid:
            box = layout.box()
            if _findings_stamp != _stamp(context, root):
                box.label(text="Changed since the last check", icon="FILE_REFRESH")
            for finding in _findings:
                head, sep, tail = _finding_summary(context, finding).partition(" (")
                item = box.column(align=True)
                row = item.row(align=True)
                row.label(text=head,
                          icon="QUESTION" if finding.skipped else "ERROR" if finding.count else "CHECKMARK")
                if finding.count > 0 and len(finding.vertices):
                    row.operator(DESIGNBLENDER_OT_select_check_finding.bl_idname,
                                 text="", icon="RESTRICT_SELECT_OFF").kind = finding.kind
                if sep:
                    item.label(text=tail.rstrip(")"), icon="BLANK1")
        layout.separator()
        layout.prop(settings, "show_stretch", toggle=True, icon="COLOR")
        sub = layout.row()
        sub.enabled = settings.show_stretch
        sub.prop(settings, "stretch_limit")


# --- Viewport GPU and BLF drawing ---------------------------------------------


def _stretch_rgba(stretch, limit, positions, triangles, view_out):
    n = np.zeros_like(positions)
    fn = np.cross(positions[triangles[:, 1]] - positions[triangles[:, 0]],
                  positions[triangles[:, 2]] - positions[triangles[:, 0]])
    for k in range(3):
        np.add.at(n, triangles[:, k], fn)
    ln = np.linalg.norm(n, axis=1)
    n = np.divide(n, ln[:, None], out=np.tile([0.0, 0.0, 1.0], (len(n), 1)), where=ln[:, None] > 1e-18)
    t = np.clip((stretch - 1.0) / max(limit, 1e-6), 0.0, 1.0)
    rgb = np.empty((len(t), 3), dtype=np.float32)
    low = t <= 0.5
    u = (2.0 * t[low])[:, None]
    rgb[low] = (1.0 - u) * (0.10, 0.30, 0.95) + u * (0.15, 0.85, 0.25)
    u = (2.0 * (t[~low] - 0.5))[:, None]
    rgb[~low] = (1.0 - u) * (0.15, 0.85, 0.25) + u * (0.95, 0.15, 0.10)
    shade = (0.45 + 0.55 * np.abs(n @ view_out)).astype(np.float32)
    return np.column_stack([rgb * shade[:, None], np.ones(len(t), dtype=np.float32)])


def _draw_poly(shader, pts, closed, color, width, viewport):
    if len(pts) < 2:
        return
    arr = np.vstack([pts, pts[:1]]) if closed else pts
    shader.uniform_float("viewportSize", viewport)
    shader.uniform_float("color", color)
    shader.uniform_float("lineWidth", width)
    batch_for_shader(shader, "LINE_STRIP", {"pos": arr.astype(np.float32)}).draw(shader)


def _draw_3d():
    context = bpy.context
    if context.region_data is None:
        return
    settings, scale = context.scene.designblender_checks, context.preferences.system.ui_scale
    viewport = gpu.state.viewport_get()[2:]
    view_out = np.array(context.region_data.view_rotation @ Vector((0.0, 0.0, 1.0)), float)
    prev = (gpu.state.depth_test_get(), gpu.state.depth_mask_get(), gpu.state.blend_get())
    try:
        if settings.show_stretch:
            root = state.root(context)
            obj = shape_object.find(root) if root is not None else None
            if obj is not None and obj.visible_get():
                shape = shape_object.read(obj)
                if len(shape.triangles):
                    st = measure.stretch_map(shape.rest, shape.triangles, shape.positions)
                    rgba = _stretch_rgba(st.vertex_stretch, settings.stretch_limit / 100.0,
                                         shape.positions, shape.triangles, view_out)
                    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
                    gpu.state.depth_test_set("LESS_EQUAL")
                    gpu.state.depth_mask_set(True)
                    gpu.state.blend_set("NONE")
                    shader.bind()
                    batch_for_shader(shader, "TRIS",
                                     {"pos": (shape.positions + 2e-4 * view_out).astype(np.float32), "color": rgba},
                                     indices=shape.triangles.astype(np.int32)).draw(shader)

        if _measurement is not None:
            gpu.state.depth_mask_set(False)
            gpu.state.blend_set("ALPHA")
            line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
            line.bind()
            for depth_mode, alpha, off in (("NONE", 0.50, 0.0), ("LESS_EQUAL", 1.0, 6e-4 * view_out)):
                gpu.state.depth_test_set(depth_mode)
                dim = lambda col: (col[0], col[1], col[2], col[3] * alpha)
                if _measurement["kind"] == "girth":
                    _draw_poly(line, _measurement["body_loop"] + off, True, dim(_BODY_COLOR), 1.5 * scale, viewport)
                    _draw_poly(line, _measurement["tape"] + off, True, dim(_TAPE_COLOR), 3.0 * scale, viewport)
                    for sec in _measurement["sections"]:
                        _draw_poly(line, sec + off, _measurement["complete"], dim(_GARMENT_COLOR), 2.5 * scale, viewport)
                elif _measurement["p1"] is not None:
                    _draw_poly(line, np.array([_measurement["p0"], _measurement["p1"]]) + off, False, dim(_CHORD_COLOR), 1.5 * scale, viewport)
                    _draw_poly(line, _measurement["path"] + off, False, dim(_TAPE_COLOR), 3.0 * scale, viewport)
            if _measurement["kind"] == "length":
                gpu.state.depth_test_set("NONE")
                pts = [_measurement["p0"]] + ([_measurement["p1"]] if _measurement["p1"] is not None else [])
                pt_sh = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
                pt_sh.bind()
                pt_sh.uniform_float("color", _TAPE_COLOR)
                gpu.state.point_size_set(8.0 * scale)
                batch_for_shader(pt_sh, "POINTS", {"pos": np.asarray(pts, np.float32)}).draw(pt_sh)
    finally:
        gpu.state.depth_test_set(prev[0])
        gpu.state.depth_mask_set(prev[1])
        gpu.state.blend_set(prev[2])


def _draw_2d():
    context = bpy.context
    if context.region_data is None:
        return
    scale, prev_blend = context.preferences.system.ui_scale, gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        if _measurement is not None:
            pt2d = location_3d_to_region_2d(context.region, context.region_data, Vector(_measurement["anchor"]))
            if pt2d is not None:
                text = _measurement["label"]
                blf.size(0, 13 * scale)
                w, h = blf.dimensions(0, text)
                pad, x, y = 6 * scale, pt2d.x - w / 2.0, pt2d.y + 12 * scale
                box = gpu.shader.from_builtin("UNIFORM_COLOR")
                box.bind()
                box.uniform_float("color", (0.08, 0.08, 0.10, 0.85))
                v = ((x - pad, y - pad), (x + w + pad, y - pad), (x + w + pad, y + h + pad), (x - pad, y + h + pad))
                batch_for_shader(box, "TRIS", {"pos": v}, indices=((0, 1, 2), (0, 2, 3))).draw(box)
                blf.color(0, 1.0, 1.0, 1.0, 1.0)
                blf.position(0, x, y, 0)
                blf.draw(0, text)
        settings = context.scene.designblender_checks
        if settings.show_stretch and state.root(context) and shape_object.find(state.root(context)):
            x0, y0, bw, bh = 24 * scale, 24 * scale, 140 * scale, 12 * scale
            xm = x0 + bw / 2.0
            v = ((x0, y0), (xm, y0), (xm, y0 + bh), (x0, y0 + bh), (x0 + bw, y0), (x0 + bw, y0 + bh))
            c = ((0.10, 0.30, 0.95, 0.95), (0.15, 0.85, 0.25, 0.95), (0.15, 0.85, 0.25, 0.95),
                 (0.10, 0.30, 0.95, 0.95), (0.95, 0.15, 0.10, 0.95), (0.95, 0.15, 0.10, 0.95))
            bar = gpu.shader.from_builtin("SMOOTH_COLOR")
            bar.bind()
            batch_for_shader(bar, "TRIS", {"pos": v, "color": c},
                             indices=((0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2))).draw(bar)
            blf.size(0, 11 * scale)
            blf.color(0, 1.0, 1.0, 1.0, 0.95)
            blf.enable(0, blf.SHADOW)
            blf.shadow(0, 3, 0.0, 0.0, 0.0, 0.85)
            for px, lbl in ((x0, "0%"), (x0 + bw - 24 * scale, f"{settings.stretch_limit:.0f}%+")):
                blf.position(0, px, y0 + bh + 4 * scale, 0)
                blf.draw(0, lbl)
            blf.disable(0, blf.SHADOW)
    finally:
        gpu.state.blend_set(prev_blend)


@persistent
def _on_load_pre(*_):
    clear_state()


_CLASSES = (
    CheckSettings, DESIGNBLENDER_OT_measure, DESIGNBLENDER_OT_clear_measure,
    DESIGNBLENDER_OT_check_garment, DESIGNBLENDER_OT_select_check_finding, DESIGNBLENDER_PT_checks,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_checks = PointerProperty(type=CheckSettings)
    bpy.utils.register_tool(MeasureTool, after={"designblender.place_piece_tool"})
    _draw_handlers.append(SpaceView3D.draw_handler_add(_draw_3d, (), "WINDOW", "POST_VIEW"))
    _draw_handlers.append(SpaceView3D.draw_handler_add(_draw_2d, (), "WINDOW", "POST_PIXEL"))
    bpy.app.handlers.load_pre.append(_on_load_pre)
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is not None:
        keymap = keyconfig.keymaps.new(name="3D View", space_type="VIEW_3D")
        _keymaps.append((keymap, keymap.keymap_items.new(DESIGNBLENDER_OT_clear_measure.bl_idname, "ESC", "PRESS", head=True)))


def unregister():
    clear_state()
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    while _draw_handlers:
        SpaceView3D.draw_handler_remove(_draw_handlers.pop(), "WINDOW")
    bpy.utils.unregister_tool(MeasureTool)
    del bpy.types.Scene.designblender_checks
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
