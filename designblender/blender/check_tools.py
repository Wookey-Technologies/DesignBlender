# SPDX-License-Identifier: Apache-2.0
"""3D View Measure tool and garment Checks panel."""

from dataclasses import replace
import re

import blf
import bmesh
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, SpaceView3D, WorkSpaceTool
from bpy_extras.view3d_utils import (
    location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d,
)
from gpu_extras.batch import batch_for_shader
from mathutils import Vector, geometry

from .. import solver
from ..core import checks, drape, measure, meshing, placement
from ..solver import outfit as cloth_scene
from . import (body, drape_record, drape_run, finish_checks, finished_mesh, outfit, shape_object,
               simulate, start_clearance, state, store)
from .delaunay import cdt
from .pattern_tool import MouseTool

_TAPE_COLOR = (1.0, 0.85, 0.15, 1.0)
_BODY_COLOR = (0.35, 0.85, 1.0, 0.75)
_GARMENT_COLOR = (1.0, 0.45, 0.15, 1.0)
_CHORD_COLOR = (1.0, 1.0, 1.0, 0.55)

_measurement = None   # active Measure tool display data; leaves no scene objects
_findings = None      # list[checks.Finding] from last Check Garment
_findings_stamp = None  # what the garment and body were when checked
_current_stamp = None  # refreshed outside drawing
_refreshing = False
_failure = None       # garment and message for the stopped run's recovery controls
_failed_outfit = None  # participants before recovery switched the active garment
_marks = None         # world triangles and points for the current findings
_guide_miss = None    # uncovered body points, even before there is a garment
_mark_batches = {}    # built on the first draw of these marks
_draw_handlers = []
_keymaps = []


def clear_state(*_):
    """Drop in-memory measurements and check results."""
    global _measurement, _findings, _findings_stamp, _current_stamp, _marks, _failure
    _measurement = _findings = _findings_stamp = _current_stamp = _marks = _failure = None
    invalidate()


def mark_guide_miss(context, points=None):
    """Show the part beyond the fitted guides until the body changes or Esc."""
    global _guide_miss
    _guide_miss = None if points is None else (context.scene.designblender.body.session_uid, points.astype(np.float32))
    _mark_batches.pop('GUIDES', None)
    state.redraw(context)


def guide_miss(context):
    if _guide_miss is not None:
        target = context.scene.designblender.body
        if target and target.session_uid == _guide_miss[0]:
            return _guide_miss[1]
    return None


def invalidate():
    """RNA choices can change without a dependency graph update."""
    global _current_stamp, _guide_miss, _failed_outfit
    _current_stamp = _guide_miss = _failed_outfit = None
    _mark_batches.clear()


def current(context, root):
    """Read cached check state; drawing must not read cloth geometry."""
    return (root is not None and _findings_stamp is not None
            and _findings_stamp[0] == root.session_uid
            and _findings_stamp[1] == root[store.PROPERTY]
            and _findings_stamp[2] == context.scene.frame_current_final
            and _findings_stamp == _current_stamp)


def outdated_notice(layout, context):
    root = state.root(context)
    if (_findings_stamp is None or root is None or _findings_stamp[0] != root.session_uid
            or current(context, root)):
        return False
    box = layout.box()
    row = box.row()
    row.alert = True
    row.label(text='Checks out of date', icon='ERROR')
    box.operator('designblender.check_garment', icon='FILE_REFRESH')
    return True


def _remember_stamp(context):
    global _findings_stamp, _current_stamp
    _findings_stamp = _current_stamp = _stamp(context, state.root(context))


@persistent
def _changed(scene, depsgraph):
    global _current_stamp, _refreshing
    if _guide_miss is not None:
        target = scene.designblender.body
        if target and any(update.id.original in (target, target.data) and
                          (update.is_updated_geometry or update.is_updated_transform) for update in depsgraph.updates):
            mark_guide_miss(bpy.context)
    if _findings_stamp is None or _current_stamp is None or _refreshing:
        return
    root = next((r for r in store.roots(scene) if r.session_uid == _findings_stamp[0]), None)
    # Modifiers, sculpting, shape keys and a new pose can all change the
    # evaluated triangles. Invalidate without evaluating them on every redraw.
    target = scene.designblender.body
    if root:
        watched = {item.session_uid for obj in [target, *finish_checks.objects(root)]
                   if obj for item in (obj, obj.data) if item}
        if any(update.id.original.session_uid in watched and
               (update.is_updated_geometry or update.is_updated_transform) for update in depsgraph.updates):
            invalidate()
            return
    _refreshing = True
    try:
        _current_stamp = _stamp(bpy.context, root) if root is not None else None
    finally:
        _refreshing = False


def _mark_findings(mesh, positions):
    global _marks
    _mark_batches.clear()
    faces = [f.triangles for f in _findings if f.count and len(f.triangles) and 'marks' not in f.detail]
    points = [f.vertices for f in _findings if f.count and len(f.vertices) and not len(f.triangles)]
    marks = [f.detail['marks'] for f in _findings if 'marks' in f.detail]
    if faces:
        marks.append(positions[mesh.triangles[np.unique(np.concatenate(faces))]])
    if not marks and not points:
        _marks = None
        return
    _marks = (np.concatenate(marks) if marks else np.empty((0, 3, 3)),
              positions[np.unique(np.concatenate(points))] if points else np.empty((0, 3)))


def jump_button(layout, context):
    root = state.root(context)
    if _marks is not None and current(context, root):
        finding = next((f for f in _findings if f.count and len(f.vertices)
                        and f.kind in {'cloth_crossing', 'body_crossing', 'garment_crossing', 'body_penetration'}), None)
        if finding is not None:
            layout.operator('designblender.select_check_finding', text='Show Crossing',
                            icon='VIEWZOOM').kind = finding.kind


def _crossing_text(first, second, joining=False):
    description = f'{first} crosses {"itself" if first == second else second}'
    return f'When the seam closes, {description}' if joining else description


def simulation_refusal(context, run, error):
    """Locate a refused start from the exact submitted surfaces, without face numbers."""
    global _findings, _findings_stamp, _marks
    surfaces = ('cross', 'coplanar', 'overlap', 'inside body', 'surface checkpoint', 'seed clearance',
                'move these garments apart')
    if not any(word in error.lower() for word in surfaces):
        return error
    _mark_batches.clear()
    data = run.combined
    moving = ~np.all(data.locked[data.triangles], axis=1)
    cloth = checks.check_cloth_crossings(data.positions, data.triangles, moving=moving)
    body_findings = [checks.check_surface_crossings(data.positions, data.triangles, b.positions, b.triangles,
                                                  moving=moving) for b in run.bodies]
    found = next((f for f in body_findings if f.count), cloth)
    inside = next((f for body_mesh in run.bodies
                   if (f := checks.check_body_penetration(body_mesh.positions, body_mesh.triangles,
                                                         data.positions)).count), None) if not found.count else None
    blocked = None
    if not found.count and inside is None:
        if hasattr(run, 'blocked_join'):
            blocked = run.blocked_join
        else:
            _, blocked = start_clearance.join(run.entries, data, run.bodies)
    if blocked is not None:
        found = blocked
    elif not found.count and inside is None:
        _findings = _findings_stamp = _marks = None
        names = ' and '.join(name for name, _, _ in run.entries)
        return (f'{names}: the solver refused the starting surfaces. The crossing could not be located on the submitted cloth. '
                'Check the placement and run Check Garment.')
    meshes = {m.root: m.mesh_data for m in run.members}
    local = _locate(context, run.entries, meshes, data, inside or found, blocked is not None)
    _findings = [local]
    owner = local.detail["root"]
    source = meshes.get(owner) or shape_object.read(shape_object.find(bpy.data.objects[owner]))
    run.refusal = _plain_finding(local, source)
    _remember_stamp(context)
    _marks = (local.detail['marks'], np.empty((0, 3)))
    advice = ('Move the marked cloth apart in 3D, or place the pieces again'
              if found.kind == 'cloth_crossing' and inside is None else 'Place the marked piece outside the body')
    return f'{local.message}. {advice}, then simulate again. Click Show Crossing to inspect the mark'


def _locate(context, entries, meshes, data, found, joining):
    """Translate solver faces to names, marks and a selection on one garment."""
    def owner(face):
        for name, item, still in entries:
            if face < len(item.triangles):
                return name, item, face
            face -= len(item.triangles)

    def label(face):
        name, item, local = owner(face)
        root = bpy.data.objects[name]
        mesh = meshes.get(name) or shape_object.read(shape_object.find(root))
        piece = store.load(root).piece(mesh.pieces[mesh.vertex_piece[item.triangles[local, 0]]])
        return f'{name}: {piece.name}' if len(entries) > 1 else piece.name

    kind, title = found.kind, found.label
    if kind == 'body_penetration':
        faces = np.flatnonzero((data.triangles == found.vertices[0]).any(axis=1))
        a = faces[0]
        message = f'{label(a)} is inside the body {context.scene.designblender.body.name}'
    else:
        a, b = found.detail['face_pairs'][0]
        if kind == 'cloth_crossing':
            if owner(a)[0] != owner(b)[0]:
                kind, title = 'garment_crossing', 'Other garments'
                if owner(b)[0] == state.root(context).name:
                    a, b = b, a
            other = label(b)
            faces = np.unique([a, b])
        else:
            other = f'the body {context.scene.designblender.body.name}'
            faces = np.array([a])
        message = _crossing_text(label(a), other, joining)
    name, item, index = owner(a)
    local = faces - (a - index)
    local = local[(local >= 0) & (local < len(item.triangles))]
    marks = data.positions[data.triangles[faces]]
    return checks.Finding(kind, title, message, len(local), np.unique(item.triangles[local]), local,
                          dict(found.detail, root=name, marks=marks))


def simulation_failure(context, run=None):
    """Check the saved cloth, whose vertex numbers may differ from the solver's."""
    global _failure, _failed_outfit
    root = state.root(context)
    # Keep native face indices in the log and API, off the recovery panel.
    simulate._message = re.sub(r'seed (coplanar overlap|clearance) faces \d+ / \d+',
                               r'\1', simulate._message)
    _failure = (root.session_uid, simulate._message)
    _failed_outfit = None
    if getattr(run, 'crossing', None) and len(run.entries) > 1:
        _failed_outfit = {m.root_uid: 'SIMULATE' for m in run.members}
        _failed_outfit.update({m.root_uid: 'STILL' for m in run.obstacles})
    # The run has finished, including any Fit resize. Check Garment reads that result.
    try:
        bpy.ops.designblender.check_garment()
    except RuntimeError as error:
        # Recovery stays available even if the saved cloth could not be checked.
        print(f'DesignBlender could not check the stopped cloth: {error}', flush=True)


def recovery_panel(layout, context):
    root = state.root(context)
    message = simulate.summary(context)
    if not message or _failure != (root.session_uid, message):
        return
    from .seam_view import labels
    layout.operator('designblender.check_garment', text='Check Current Cloth', icon='VIEWZOOM')
    labels(layout, context, 'Undo to restore before this run. Or use Placement > Reset, then place again.')


def _shape_stamp(obj):
    if obj is None:
        return None
    shape = shape_object.read(obj)
    return shape.positions.tobytes(), shape.triangles.tobytes()


def _participants(context, root):
    if _failed_outfit and _failure == (root.session_uid, simulate.summary(context)):
        return [(other, _failed_outfit[other.session_uid]) for other in store.roots(context.scene)
                if other.session_uid in _failed_outfit and shape_object.find(other) is not None]


def _stamp(context, root):
    """Changes when the pattern, the cloth's shape or the choice and place of the body does."""
    obj, target = shape_object.find(root), context.scene.designblender.body
    return (root.session_uid, root[store.PROPERTY], context.scene.frame_current_final,
            _shape_stamp(obj),
            (target.session_uid, target.name, tuple(map(tuple, target.matrix_world))) if target is not None else None,
            tuple((o.session_uid, o.name) for o in finish_checks.objects(root)),
            tuple((other.session_uid, other[store.PROPERTY], mode,
                   _shape_stamp(shape_object.find(other)))
                  for other, mode in (_participants(context, root) or outfit.choices(context.scene, root))
                  if other != root and mode != 'IGNORE'))


class CheckSettings(PropertyGroup):
    show_previous: BoolProperty(name='Previous Check', default=False, options={'SKIP_SAVE'})
    measure_mode: EnumProperty(
        name="Measure", default="GIRTH",
        description="Measure a girth around the body, or the length between two points",
        items=(("GIRTH", "Girth", "Click the body for a horizontal girth; drag to tilt"),
               ("LENGTH", "Length", "Click two points on the body for straight and surface length")),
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
        return f"{f.label}: {f.count} (max {state.format_gap(f.detail['max_gap'])})"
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
        return (_measurement is not None or _guide_miss is not None) and not simulate.running()

    def execute(self, context):
        global _measurement
        _measurement = None
        mark_guide_miss(context)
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


def _check_shape(root, garment):
    """Use the visible cloth and its seam numbers, without preparing a new run."""
    obj = shape_object.find(root)
    if obj is None:
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        data, _ = solver.cloth_input(garment, mesh, positions, shape_object.world_matrix(root))
        return mesh, data.positions
    shape_object.check_transform(root)
    shape_object.check_transform(obj)
    shape = shape_object.read(obj)
    mesh = meshing.build(garment, cdt, shape.pieces, spacing_scale=shape_object.mesh_spacing(obj))
    kept = drape.reuse(shape, mesh)
    if kept is not None:
        return kept, shape.positions
    # Hand edits may change the triangles or vertex order. Match seam points by
    # their piece and flat coordinates, never by freshly generated vertex IDs.
    lookup = {}
    for i, (piece, point) in enumerate(zip(shape.vertex_piece, shape.rest)):
        key = (shape.pieces[piece], *point)
        lookup[key] = -1 if key in lookup else i
    mapping = np.array([lookup.get((mesh.pieces[piece], *point), -1)
                        for piece, point in zip(mesh.vertex_piece, mesh.rest.astype(np.float32))], int)
    if mesh.pieces != shape.pieces or (mapping < 0).any():
        raise placement.PlacementError('Update the cloth after pattern edits, then check again')
    return replace(mesh, rest=shape.rest, vertex_piece=shape.vertex_piece,
                   triangles=shape.triangles, triangle_piece=shape.vertex_piece[shape.triangles[:, 0]],
                   chains=[replace(c, a=mapping[c.a], b=mapping[c.b]) for c in mesh.chains],
                   edge_vertices={key: mapping[vertices] for key, vertices in mesh.edge_vertices.items()}), shape.positions


def _animation_body(context, target, start):
    """Use the same caps, winding and sheet thickness as the bake."""
    scene = context.scene
    frame, subframe = scene.frame_current, scene.frame_subframe
    if scene.frame_current_final == start:
        return body.AnimationBody(context, target).initial
    try:
        scene.frame_set(start)
        reader = body.AnimationBody(context, target)
    finally:
        scene.frame_set(frame, subframe=subframe)
    return reader.read(context, target)


def _check_join(context, root, garment, mesh, positions, surface, findings):
    """Check the same joining groups, layers and scale as Simulate."""
    if any(f.count and f.kind in {'cloth_crossing', 'garment_crossing', 'body_crossing', 'body_penetration'}
           for f in findings):
        return
    choices = outfit.choices(context.scene, root)
    if not mesh.chains and not any(other != root and mode == 'SIMULATE' for other, mode in choices):
        return
    entries, meshes = [], {}
    for other, mode in choices:
        if mode == 'IGNORE':
            continue
        if mode == 'STILL':
            data = drape_run.obstacle(other).data
        else:
            size = shape_object.size_factor(other)
            if other == root and size == 1:
                g, cloth, points = garment, mesh, positions
            else:
                g = store.load(other)
                cloth, points, _ = shape_object.starting_shape(other, g, size=size)
            meshes[other.name] = cloth
            data, _ = solver.cloth_input(g, cloth, points, shape_object.world_matrix(other),
                                         draped=drape_record.placement(shape_object.find(other)))
        entries.append((other.name, data, mode == 'STILL'))
    combined, _ = cloth_scene.combine(entries)
    _, blocked = start_clearance.join(entries, combined, [surface] if surface else [])
    if blocked is not None:
        local = _locate(context, entries, meshes, combined, blocked, True)
        findings[:] = [f for f in findings if f.kind != local.kind]
        findings.append(local)


def check_surfaces(context, root, positions, frame):
    """Use the recorded pose and collision shells together during playback."""
    from . import animation_cache
    target = context.scene.designblender.body
    obj = shape_object.find(root)
    cached = frame is not None and animation_cache.enabled(obj)
    if cached:
        positions = animation_cache.positions(obj, frame, clamp=True)
        # Static repairs can enlarge overlapping parts such as walking legs.
        surface = _animation_body(context, target, animation_cache.record(obj)['start']) if target else None
    else:
        surface = body.read(context, target) if target is not None else None
    return positions, surface, cached


def collect(context, root, *, display=False):
    """Run Check Garment. Only the operator publishes results for drawing."""
    global _findings
    garment = store.load(root)
    member = simulate.member(root)
    if member is not None:
        garment, mesh, positions = member.garment, member.drag.mesh, member.drag.positions
    else:
        mesh, positions = _check_shape(root, garment)
    if not mesh.pieces:
        raise placement.PlacementError("Place at least one piece in 3D first")
    frame = context.scene.frame_current_final if member is None else None
    positions, b_mesh, cached = check_surfaces(context, root, positions, frame)
    findings = checks.run_all(garment, mesh, positions,
                              b_mesh.positions if b_mesh else None, b_mesh.triangles if b_mesh else None)
    recovery = _participants(context, root)
    if len(recovery or outfit.choices(context.scene, root)) > 1:
        findings.append(outfit.crossings(context.scene, root, mesh, positions, frame=frame, recovery=recovery))
    if member is None and not cached:
        _check_join(context, root, garment, mesh, positions, b_mesh, findings)
    if member is None:
        findings.extend(finish_checks.findings(context, root, b_mesh))
    if display:
        _findings = findings
        _mark_findings(mesh, positions)
        _remember_stamp(context)
        context.scene.designblender_checks.show_previous = False
        state.redraw(context)
    result = []
    for finding in findings:
        owner = finding.detail.get("root", root.name)
        source = mesh if owner == root.name else shape_object.read(shape_object.find(bpy.data.objects[owner]))
        result.append(_plain_finding(finding, source))
    return result


def _plain_finding(finding, mesh):
    # Marks are for the viewport. Vertex numbers refer to this exact pose.
    def plain(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        if isinstance(value, (tuple, list)):
            return [plain(item) for item in value]
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        return value

    detail = {key: plain(value) for key, value in finding.detail.items() if key != 'marks'}
    indices = finding.vertices
    pieces = [mesh.pieces[i] for i in np.unique(mesh.vertex_piece[indices])] if len(indices) else []
    return dict(kind=finding.kind, label=finding.label, message=finding.message,
                count=int(finding.count), skipped=bool(finding.skipped), pieces=pieces,
                vertices=indices.tolist(), triangles=finding.triangles.tolist(), detail=detail)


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
        try:
            collect(context, state.root(context), display=True)
        except (solver.SolverError, meshing.MeshError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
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
                and current(context, root))

    def execute(self, context):
        finding = next((f for f in (_findings or ()) if f.kind == self.kind), None)
        root = bpy.data.objects.get(finding.detail.get('root', '')) if finding else None
        root = root or state.root(context)
        obj = shape_object.find(root)
        if finding is None or not len(finding.vertices) or obj is None:
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if not obj.visible_get():
            finished_mesh.simulated(root)
            context.view_layer.update()
            if not obj.visible_get():
                self.report({'WARNING'}, 'Show the simulated cloth and its collection in the Outliner first')
                return {'CANCELLED'}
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
        context.scene.designblender.garment = root
        _remember_stamp(context)
        if context.area is not None and context.area.type == 'VIEW_3D' and context.region.type == 'WINDOW':
            bpy.ops.view3d.view_selected(use_all_regions=False)
        return {"FINISHED"}


class DESIGNBLENDER_PT_checks(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Checks"
    bl_order = 50
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        stale = outdated_notice(layout, context)
        if not stale:
            layout.operator(DESIGNBLENDER_OT_check_garment.bl_idname, icon="CHECKMARK")
        root = state.root(context)
        if root is not None and _findings is not None and _findings_stamp[0] == root.session_uid:
            if stale:
                settings = context.scene.designblender_checks
                layout.prop(settings, 'show_previous', icon='TRIA_DOWN' if settings.show_previous else 'TRIA_RIGHT',
                            emboss=False)
                if not settings.show_previous:
                    return
            box = layout.box()
            box.enabled = not stale
            for finding in _findings:
                head, sep, tail = _finding_summary(context, finding).partition(" (")
                item = box.column(align=True)
                row = item.row(align=True)
                row.label(text=head,
                          icon="QUESTION" if finding.skipped else "ERROR" if finding.count else "CHECKMARK")
                if not stale and finding.count > 0 and len(finding.vertices):
                    row.operator(DESIGNBLENDER_OT_select_check_finding.bl_idname,
                                 text="", icon="RESTRICT_SELECT_OFF").kind = finding.kind
                if sep:
                    item.label(text=tail.rstrip(")"), icon="BLANK1")
                if finding.count and finding.kind in {'cloth_crossing', 'body_crossing', 'garment_crossing',
                                                      'finished_crossing', 'finished_layers'}:
                    from .seam_view import labels
                    labels(item, context, finding.message)


# --- Viewport GPU and BLF drawing ---------------------------------------------


def _draw_poly(shader, pts, closed, color, width, viewport):
    if len(pts) < 2:
        return
    arr = np.vstack([pts, pts[:1]]) if closed else pts
    shader.uniform_float("viewportSize", viewport)
    shader.uniform_float("color", color)
    shader.uniform_float("lineWidth", width)
    batch_for_shader(shader, "LINE_STRIP", {"pos": arr.astype(np.float32)}).draw(shader)


def _draw_points(key, points, size):
    shader = gpu.shader.from_builtin('POINT_UNIFORM_COLOR')
    if key not in _mark_batches:
        _mark_batches[key] = batch_for_shader(shader, 'POINTS', {'pos': np.asarray(points, np.float32)})
    shader.bind()
    shader.uniform_float('color', (1., .25, .04, 1.))
    gpu.state.point_size_set(size)
    _mark_batches[key].draw(shader)


def _draw_3d():
    context = bpy.context
    if context.region_data is None:
        return
    scale = context.preferences.system.ui_scale
    viewport = gpu.state.viewport_get()[2:]
    view_out = np.array(context.region_data.view_rotation @ Vector((0.0, 0.0, 1.0)), float)
    prev = (gpu.state.depth_test_get(), gpu.state.depth_mask_get(), gpu.state.blend_get())
    try:
        root = state.root(context)
        missed = guide_miss(context)
        if missed is not None:
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
            _draw_points('GUIDES', missed, 3 * scale)
        if _marks is not None and current(context, root):
            triangles, points = _marks
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
            gpu.state.blend_set('ALPHA')
            if len(triangles):
                fill = gpu.shader.from_builtin('UNIFORM_COLOR')
                line = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
                if 'TRIS' not in _mark_batches:
                    vertices = triangles.astype(np.float32)
                    edges = vertices[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 3)
                    _mark_batches['TRIS'] = batch_for_shader(fill, 'TRIS', {'pos': vertices.reshape(-1, 3)})
                    _mark_batches['LINES'] = batch_for_shader(line, 'LINES', {'pos': edges})
                fill.bind()
                fill.uniform_float('color', (1., .15, .03, .3))
                _mark_batches['TRIS'].draw(fill)
                line.bind()
                line.uniform_float('viewportSize', viewport)
                line.uniform_float('color', (1., .25, .04, 1.))
                line.uniform_float('lineWidth', 2 * scale)
                _mark_batches['LINES'].draw(line)
            if len(points):
                _draw_points('POINTS', points, 7 * scale)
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
    bpy.app.handlers.depsgraph_update_post.append(_changed)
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
    bpy.app.handlers.depsgraph_update_post.remove(_changed)
    while _draw_handlers:
        SpaceView3D.draw_handler_remove(_draw_handlers.pop(), "WINDOW")
    bpy.utils.unregister_tool(MeasureTool)
    del bpy.types.Scene.designblender_checks
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
