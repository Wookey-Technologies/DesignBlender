# SPDX-License-Identifier: Apache-2.0
"""Folding placed cloth in 3D, and the fold angle of seams.

A folded piece simply keeps its folded 3D shape, as a draped piece does. The
garment's root remembers which lines were folded, so that cloth put back on
its placement can be folded again.
"""

import json
import math

import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy.types import Operator, Panel, SpaceView3D, WorkSpaceTool
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from gpu_extras.batch import batch_for_shader

from ..core import document, editing, folding, meshing, placement
from . import animation_cache, body, drape_record, finished_mesh, game_asset, mirror_sewing, seam_options, shape_object, state, store
from .line_tools import _FOLD_DIRECTIONS
from .pattern_tool import MouseTool

_PROPERTY = "designblender_folds"  # on the root: IDs of the lines folded in 3D
_PICK_PIXELS = 14
_SNAP = math.radians(15)
_LINE_COLOR = (0.2, 0.75, 1.0, 0.45)
_HOVER_COLOR = (1.0, 1.0, 1.0, 0.95)
_ACTIVE_COLOR = (1.0, 0.65, 0.15, 0.95)
_ERRORS = (editing.EditError, placement.PlacementError, meshing.MeshError, document.DocumentError)

_hover = None  # fold line under the pointer in 3D
_label = None  # (text, region x, region y) shown beside the pointer while folding
_creases = None  # (document text, mesh ID, {fold line ID: list of vertex index arrays})
_handlers = []
_confirmed = None  # checked modal result, consumed by the undoable operator


# --- Folding ------------------------------------------------------------------


def folded(root):
    """IDs of the lines that were folded in 3D, in order."""
    return list(fold_sides(root))


def fold_sides(root):
    """Fold line IDs and whether their larger side was folded."""
    saved = root.get(_PROPERTY, '{}')
    return json.loads(saved) if isinstance(saved, str) else dict.fromkeys(saved, False)


def _remember(root, items, on, other_side=False):
    ids = {item: side for item, side in fold_sides(root).items() if item not in items}
    if on:
        ids.update(dict.fromkeys(items, other_side))
    if ids:
        root[_PROPERTY] = json.dumps(ids)
    elif _PROPERTY in root:
        del root[_PROPERTY]


def _body_surface(context):
    target = context.scene.designblender.body
    if target is None:
        return None
    try:
        surface = body.read(context, target, require_closed=False)
    except body.BodyError:
        return None
    return surface.positions, surface.triangles


def _turn(context, root, garment, items, other_side=False):
    """A core Turn on the cloth as it is now in 3D."""
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    turn = folding.Turn(garment, mesh, positions, items, other_side=other_side, body=_body_surface(context))
    if turn.blocker:
        raise folding.FoldError(f'Clear the crossing with {turn.blocker} before folding. Move the cloth or reset its placement')
    return turn, mesh


def _with_images(root, garment, items):
    """Add mirrored lines whose piece is also in 3D."""
    known = shape_object.piece_ids(root)
    owners = garment.edge_owners()
    pieces = {line.id: {piece.id} for piece in garment.pieces for line in piece.lines}
    pieces.update({seam.id: {owners[s.edge][0].id for s in seam.a + seam.b} for seam in garment.seams})
    return [item for item in folding.with_images(garment, mirror_sewing.images(garment, items))
            if item in items or pieces.get(item, set()) <= known]


def _check_preview(obj, mesh):
    shape = shape_object.read(obj)
    if (shape.pieces != mesh.pieces or not np.array_equal(shape.triangles, mesh.triangles)
            or not np.array_equal(shape.rest, mesh.rest.astype(np.float32))
            or not np.array_equal(shape.vertex_piece, mesh.vertex_piece)):
        raise folding.FoldError('The cloth topology was edited. Reset its placement before folding in 3D')


class _Preview:
    """The cloth and display state to put back when a preview ends."""

    def __init__(self, obj):
        self.obj = obj
        self.before = shape_object.read(obj).positions
        self.animation = obj.get(animation_cache.PROPERTY)
        modifier = obj.modifiers.get(animation_cache.MODIFIER)
        self.playback = (modifier.show_viewport, modifier.show_render) if modifier is not None else None
        self.finished = bool(obj.parent.get(finished_mesh._SHOW))
        self.level = game_asset.shown(obj.parent)
        self.moved = False

    def move(self, positions):
        self.moved = True
        shape_object.move(self.obj, positions)

    def restore(self):
        if not self.moved:
            return
        shape_object.move(self.obj, self.before)
        if self.animation is not None:
            self.obj[animation_cache.PROPERTY] = self.animation
            modifier = self.obj.modifiers.get(animation_cache.MODIFIER)
            if modifier is not None and self.playback is not None:
                modifier.show_viewport, modifier.show_render = self.playback
        if self.level:
            game_asset.show(self.obj.parent, self.level)
        else:
            finished_mesh.show(self.obj.parent, self.finished)
        self.moved = False


def fold(context, items, angle, other_side=False):
    """Fold the cloth to a signed angle. Returns (angle reached, what stopped it)."""
    root = state.root(context)
    garment = store.load(root)
    items = _with_images(root, garment, items)
    if _confirmed is not None:
        turn, mesh, met = _confirmed
    else:
        turn, mesh = _turn(context, root, garment, items, other_side)
        met = turn.to(angle)
    reached = turn.angle
    creases = [c for h in turn.hinges for c in h.creases]
    for item in items:
        own = [a for c, a in zip(creases, turn.angles) if c.item == item]
        value = float(np.mean(own))
        shown = 0.0 if abs(value) < 1e-6 else abs(value)
        folding.set_fold(garment, [item], shown, None if not shown else "valley" if value < 0 else "mountain")
        _remember(root, [item], bool(shown), other_side)
    obj = shape_object.sync(root, garment, starting=(mesh, turn.positions, []))
    drape_record.clear(obj.data)
    store.save(root, garment)
    state.garment(context)
    state.redraw(context)
    return reached, met


def refold(context, root, garment, pieces, items=None):
    """Fold `pieces`, which are back on their placement, as they were before."""
    items = folded(root) if items is None else items
    obj = shape_object.find(root)
    if not items or obj is None:
        return []
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    pieces, ready = set(pieces), []
    saved_sides = fold_sides(root)
    owners = garment.edge_owners()
    for item in items:
        found = folding.find(garment, item)
        if found is None:
            continue
        if isinstance(found, document.Seam):
            sides = {owners[span.edge][0].id for span in found.a + found.b}
        else:
            sides = {owners[found.edges[0].id][0].id}
        if sides <= pieces:
            other = saved_sides.get(item, False)
            ready.append((item, other))
    changed, warnings = False, []
    while ready:
        item, other = ready.pop(0)
        ids = [item]
        try:
            hinges = folding.hinges(garment, mesh, ids, other_side=other)
        except folding.FoldError:
            ids += [i for i, side in ready if side == other
                    and folding.signed(garment, i) == folding.signed(garment, item)]
            try:
                hinges = folding.hinges(garment, mesh, ids, other_side=other)
            except folding.FoldError as error:
                warnings.append(f'Could not restore {_name(garment, ids)}: {error}')
                for failed in ids:
                    folding.set_fold(garment, [failed], 0.0)
                    _remember(root, [failed], False)
                ready = [(i, side) for i, side in ready if i not in ids]
                changed = True
                continue
        ids = list(dict.fromkeys(c.item for h in hinges if {mesh.pieces[i] for i in h.pieces} <= pieces
                                 for c in h.creases))
        positions, _, stopped = folding.refold(garment, mesh, positions, ids, _body_surface(context), other_side=other)
        for failed, reason in stopped.items():
            creases = [c for h in hinges for c in h.creases if c.item == failed]
            reached = float(np.mean([folding.measured(c, mesh, positions) for c in creases]))
            shown = 0.0 if abs(reached) < 1e-6 else abs(reached)
            folding.set_fold(garment, [failed], shown, 'valley' if reached < 0 else 'mountain')
            if not shown:
                _remember(root, [failed], False)
            warnings.append(f'Could not restore {_name(garment, [failed])}; stopped at '
                            f'{math.degrees(shown):.1f}° ({reason}). The simulation angle now matches')
        ready = [(i, side) for i, side in ready if i not in ids]
        changed = True
    if changed:
        shape_object.sync(root, garment, starting=(mesh, positions, []))
        store.save(root, garment)
    return warnings


def install(context, root, items):
    """Fold a garment that was just added, along `items`."""
    garment = store.load(root)
    sides = items if isinstance(items, dict) else dict.fromkeys(items, False)
    sides = {item: other for item, other in sides.items() if folding.find(garment, item) is not None}
    for item, other in sides.items():
        _remember(root, [item], True, other)
    if sides:
        return refold(context, root, garment, [piece.id for piece in garment.pieces], sides)
    return []


def selected_items(garment):
    """Selected seams and internal lines that can fold."""
    if garment is None:
        return []
    return ([seam.id for seam in garment.seams if seam.id in state.selection]
            + [line.id for piece in garment.pieces for line in piece.lines
               if line.id in state.selection and not line.closed])


def _name(garment, items):
    if len(items) != 1:
        return f"{len(items)} fold lines"
    found = folding.find(garment, items[0])
    owners = garment.edge_owners()
    if isinstance(found, document.Seam):
        names = dict.fromkeys(owners[side[0].edge][0].name for side in (found.a, found.b))
        return "Seam: " + " to ".join(names)
    return f"Line on {owners[found.edges[0].id][0].name}"


class DESIGNBLENDER_OT_fold(Operator):
    """Fold the placed cloth along the selected internal lines or seams"""

    bl_idname = "designblender.fold"
    bl_label = "Fold in 3D"
    bl_options = {"UNDO"}

    items: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    angle: FloatProperty(name="Angle", description="0° is flat, 180° lies flat on itself", subtype="ANGLE",
                         unit="ROTATION", min=0.0, max=math.pi, default=math.pi, step=100, precision=4,
                         options={"SKIP_SAVE"})
    direction: EnumProperty(name="Direction", description="Which way the fold creases, seen from the front of the cloth",
                            items=_FOLD_DIRECTIONS, options={"SKIP_SAVE"})
    other_side: BoolProperty(name="Fold Other Side", options={"SKIP_SAVE"},
                             description="Move the cloth on the larger side of the line instead")

    @classmethod
    def poll(cls, context):
        from . import simulate
        return (context.mode == "OBJECT" and state.root(context) is not None and not simulate.running()
                and shape_object.find(state.root(context)) is not None)

    def _prepare(self, context):
        garment = state.garment(context)
        if not self.items:
            self.items = ",".join(selected_items(garment))
            if not self.items:
                self.report({"ERROR"}, "Select an internal line or a seam to fold along")
                return False
            # Start from the angle the cloth already asks for.
            fold_now = folding.find(garment, self.items.split(",")[0]).fold
            if fold_now.angle and not self.properties.is_property_set("angle"):
                self.angle = fold_now.angle
            if fold_now.angle and not self.properties.is_property_set("direction"):
                self.direction = fold_now.direction
        return True

    def invoke(self, context, event):
        if not self._prepare(context):
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        if not self._prepare(context):
            return {'CANCELLED'}
        garment = state.garment(context)
        wanted = -self.angle if self.direction == "valley" else self.angle
        try:
            if _confirmed is None and not bpy.app.background:
                root = state.root(context)
                items = _with_images(root, garment, self.items.split(','))
                self.turn, self.mesh = _turn(context, root, store.load(root), items, self.other_side)
                obj = shape_object.find(root)
                _check_preview(obj, self.mesh)
                self.preview = _Preview(obj)
                self.wanted = wanted
                self.timer = context.window_manager.event_timer_add(.01, window=context.window)
                context.window_manager.modal_handler_add(self)
                context.workspace.status_text_set('Folding… Esc: cancel')
                return {'RUNNING_MODAL'}
            reached, met = fold(context, self.items.split(","), wanted, self.other_side)
        except _ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self._report_stop(reached, wanted, met)
        return {"FINISHED"}

    def _report_stop(self, reached, wanted, met):
        if met and abs(reached - wanted) > 1e-6:
            self.report({"WARNING"}, f"Stopped at {math.degrees(abs(reached)):.0f}°. The cloth meets {met}")
        elif met:
            self.report({"WARNING"}, f"The folded cloth passes through {met}")

    def _clean_up(self, context):
        if getattr(self, 'timer', None) is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        context.workspace.status_text_set(None)
        state.redraw(context)

    def cancel(self, context):
        if getattr(self, 'preview', None) is not None:
            self.preview.restore()
        self._clean_up(context)

    def modal(self, context, event):
        global _confirmed
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.cancel(context)
            return {'CANCELLED'}
        if event.type != 'TIMER':
            return {'RUNNING_MODAL'}
        try:
            met = self.turn.to(self.wanted, max_steps=1)
            self.preview.move(self.turn.positions)
            state.redraw(context)
            if met is None and not self.turn.finished(self.wanted):
                return {'RUNNING_MODAL'}
            self.preview.restore()
            _confirmed = self.turn, self.mesh, met
            reached, met = fold(context, self.items.split(','), self.wanted, self.other_side)
            self._report_stop(reached, self.wanted, met)
        except _ERRORS as error:
            self.report({'ERROR'}, str(error))
            self.cancel(context)
            return {'CANCELLED'}
        finally:
            _confirmed = None
        self._clean_up(context)
        return {'FINISHED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "angle")
        layout.row().prop(self, "direction", expand=True)
        layout.prop(self, "other_side")


# --- The 3D tool --------------------------------------------------------------


def _crease_vertices(context):
    """{fold line ID: lists of 3D mesh vertices along it} for the current garment."""
    global _creases
    root = state.root(context)
    obj = shape_object.find(root) if root is not None else None
    if obj is None or obj.mode == "EDIT":
        return None, {}
    key = root[store.PROPERTY], obj.data.session_uid, len(obj.data.vertices)
    if _creases is None or _creases[0] != key:
        found = {}
        garment = state.garment(context)
        try:
            mesh, _, _ = shape_object.starting_shape(root, garment)
        except _ERRORS:
            mesh = None
        if mesh is not None and len(mesh.rest) == len(obj.data.vertices):
            for piece in garment.pieces:
                if piece.id not in mesh.pieces:
                    continue
                for line in piece.lines:
                    if not line.closed:
                        path = []
                        for edge in line.edges:
                            path += mesh.edge_vertices[edge.id][bool(path):].tolist()
                        found[line.id] = [np.array(path)]
            for chain in mesh.chains:
                found.setdefault(chain.seam, []).extend((np.asarray(chain.a), np.asarray(chain.b)))
        _creases = key, found
    return obj, _creases[1]


def _world_positions(obj):
    local = np.empty(3 * len(obj.data.vertices), np.float32)
    obj.data.vertices.foreach_get("co", local)
    world = np.array(shape_object.world_matrix(obj))
    return local.reshape(-1, 3).astype(float) @ world[:3, :3].T + world[:3, 3]


def _project(context, points):
    """Region pixels of world points. Points behind the view are far away."""
    matrix = np.array(context.region_data.perspective_matrix)
    flat = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    w = np.where(flat[:, 3] > 1e-9, flat[:, 3], np.nan)
    half = np.array([context.region.width, context.region.height]) / 2
    return np.nan_to_num((flat[:, :2] / w[:, None] + 1) * half, nan=1e9)


def _ray_hit(context, obj, coord):
    """(mesh face, world point) under the pointer, or (None, None)."""
    inverse = shape_object.world_matrix(obj).inverted()
    origin = inverse @ region_2d_to_origin_3d(context.region, context.region_data, coord)
    direction = (inverse.to_3x3() @ region_2d_to_vector_3d(context.region, context.region_data, coord)).normalized()
    hit, point, _, face = obj.ray_cast(origin, direction)
    return (face, np.array(shape_object.world_matrix(obj) @ point)) if hit else (None, None)


def _pick(context, coord):
    """The fold line nearest the pointer, or None. Lines in front win."""
    obj, creases = _crease_vertices(context)
    if not creases:
        return None
    points = _world_positions(obj)
    pixels, pointer = _project(context, points), np.array(coord, float)
    reach = _PICK_PIXELS * context.preferences.system.ui_scale
    eye = np.array(region_2d_to_origin_3d(context.region, context.region_data, coord))
    view = np.array(region_2d_to_vector_3d(context.region, context.region_data, coord))
    best, chosen = np.inf, None
    size = max(float(np.ptp(points, axis=0).max()), 1e-9)
    for item, paths in creases.items():
        for path in paths:
            a, step = pixels[path[:-1]], np.diff(pixels[path], axis=0)
            t = np.clip(np.einsum('ij,ij->i', pointer - a, step) / np.maximum((step * step).sum(axis=1), 1e-9), 0, 1)
            away = np.linalg.norm(a + t[:, None] * step - pointer, axis=1)
            k = int(away.argmin())
            if away[k] > reach:
                continue
            depth = float((points[path[k]] - eye) @ view) / size
            score = away[k] / reach + 4 * depth
            if score < best:
                best, chosen = score, item
    return chosen


def _tool_active(context):
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False) if context.workspace else None
    return tool is not None and tool.idname == FoldTool.bl_idname


class DESIGNBLENDER_OT_fold_hover(Operator):
    """Highlight the fold line under the pointer"""

    bl_idname = "designblender.fold_hover"
    bl_label = "Highlight Fold Line"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return context.region_data is not None and state.root(context) is not None

    def invoke(self, context, event):
        global _hover
        item = _pick(context, (event.mouse_region_x, event.mouse_region_y))
        if item != _hover:
            _hover = item
            context.area.tag_redraw()
        return {"PASS_THROUGH"}


class DESIGNBLENDER_OT_fold_drag(MouseTool, Operator):
    """Drag a fold line or the cloth beyond a selected one to fold it"""

    # The finished fold runs as designblender.fold, which is the undo step.
    # This operator must not add another.
    bl_idname = "designblender.fold_drag"
    bl_label = "Fold"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == "VIEW_3D" and context.region_data is not None
                and DESIGNBLENDER_OT_fold.poll(context))

    def invoke(self, context, event):
        root = self.root = state.root(context)
        garment = store.load(root)
        coord = (event.mouse_region_x, event.mouse_region_y)
        obj = shape_object.find(root)
        item = _pick(context, coord)
        face, _ = _ray_hit(context, obj, coord)
        self.grabbed = None
        if item is not None:
            if event.shift:
                state.selection.symmetric_difference_update({item})
            elif item not in state.selection:
                state.selection.clear()
                state.selection.add(item)
            state.redraw(context)
            if event.shift:
                return {"FINISHED"}
        items = selected_items(garment)
        if not items or (item is None and face is None):
            if state.selection:
                state.selection.clear()
                state.redraw(context)
            return {"FINISHED"}
        try:
            self.items = _with_images(root, garment, items)
            self.obj = obj
            self.preview = _Preview(obj)
            self.before = self.preview.before
            self.other_side = False
            self.turn, self.mesh = _turn(context, root, garment, self.items)
            _check_preview(obj, self.mesh)
            if item is None:
                # The pointer holds cloth. Turn the side it is on.
                corners = np.array(obj.data.polygons[face].vertices)
                near = _project(context, self.before[corners]) - np.array(coord)
                self.grabbed = int(corners[np.linalg.norm(near, axis=1).argmin()])
                if not any(self.grabbed in h.vertices for h in self.turn.hinges):
                    self.other_side = True
                    self.turn, self.mesh = _turn(context, root, garment, self.items, True)
        except _ERRORS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.garment = garment
        self._pressed_at = (event.mouse_x, event.mouse_y)
        self.dragged = False
        self.typed = ""
        self.met = None
        self.wanted = None
        self.confirming = False
        self.timer = context.window_manager.event_timer_add(.01, window=context.window)
        self.press = np.array(coord, float)
        self._follow(context)
        self._status(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _follow(self, context):
        """Where the held point of the cloth goes on screen at every angle."""
        if self.grabbed is not None and any(self.grabbed in h.vertices for h in self.turn.hinges):
            handle = self.grabbed
        else:
            # The far edge of the flap, across from the pointer.
            best = -1.0, None
            pixels = _project(context, self.turn.start)
            for part in self.turn.folds:
                out = np.linalg.norm(self.turn.start[part.hinge.vertices] - part.foot, axis=1)
                feet = np.linalg.norm(_project(context, part.foot) - self.press, axis=1)
                score = out / max(out.max(), 1e-9) - feet / max(np.ptp(pixels[part.hinge.vertices], axis=0).max(), 1.0)
                k = int(score.argmax())
                if best[1] is None or score[k] > best[0]:
                    best = float(score[k]), int(part.hinge.vertices[k])
            handle = best[1]
        self.angles = np.radians(np.arange(-180, 181, 4))
        path = np.array([self.turn.shape(a)[handle] for a in self.angles])
        self.path = _project(context, path)
        start = _project(context, self.turn.start[handle][None])[0]
        self.offset = start - self.press
        self.span = max(float(np.ptp(self.path, axis=0).max()), 1.0)

    def _angle_at(self, coord):
        """The angle that brings the held point nearest to the pointer."""
        target = np.array(coord, float) + self.offset
        fine = np.linspace(-math.pi, math.pi, 721)
        path = np.stack([np.interp(fine, self.angles, self.path[:, k]) for k in (0, 1)], axis=1)
        away = np.linalg.norm(path - target, axis=1) / self.span
        # Two angles can look alike from the side. Stay near the current one.
        return float(fine[(away + 0.06 * np.abs(fine - self.turn.angle)).argmin()])

    def _status(self, context):
        context.workspace.status_text_set(
            "Drag: fold    Type: angle in degrees    Ctrl: 15° steps    F: other side    Enter: confirm    Esc: cancel")

    def _show(self, context, angle, coord):
        global _label
        self.wanted = angle
        self.met = self.turn.to(angle, max_steps=1)
        self.preview.move(self.turn.positions)
        reached = self.turn.angle
        text = f"{math.degrees(abs(reached)):.0f}°"
        if abs(reached) > 1e-6:
            text += " Valley" if reached < 0 else " Mountain"
        if self.met:
            text += f", meets {self.met}"
        if self.typed:
            text += f"   [{self.typed}]"
        if self.met is None and not self.turn.finished(angle):
            text += "   Folding…"
        _label = text, coord[0], coord[1]
        state.redraw(context)

    def _typed_angle(self):
        try:
            degrees = float(self.typed)
        except ValueError:
            return None
        # Plain digits keep the way the cloth already folds. A minus turns it over.
        way = -1.0 if folding.signed(self.garment, self.items[0]) < 0 else 1.0
        return math.radians(min(max(degrees, -180.0), 180.0)) * way

    def _clean_up(self, context):
        global _label
        _label = None
        if getattr(self, 'timer', None) is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        super()._clean_up(context)

    def _restore(self, context):
        try:
            self.preview.restore()
        except (ReferenceError, placement.PlacementError):
            pass

    def cancel(self, context):
        self._restore(context)
        self._clean_up(context)

    def _confirm(self, context):
        global _confirmed
        if self.wanted is not None and self.met is None and not self.turn.finished(self.wanted):
            self.confirming = True
            return {"RUNNING_MODAL"}
        angle = self.turn.angle
        self._restore(context)
        self._clean_up(context)
        if self.dragged or self.typed:
            values = dict(items=",".join(self.items), angle=abs(angle), other_side=self.other_side,
                          direction="valley" if angle < 0 else "mountain")
            try:
                _confirmed = self.turn, self.mesh, self.met
                bpy.ops.designblender.fold("EXEC_DEFAULT", True, **values)
            except RuntimeError as error:
                self.report({"ERROR"}, str(error).removeprefix("Error: ").strip())
            finally:
                _confirmed = None
        return {"FINISHED"}

    def modal(self, context, event):
        coord = (event.mouse_region_x, event.mouse_region_y)
        if event.type == 'TIMER':
            if self.wanted is not None and self.met is None and not self.turn.finished(self.wanted):
                self._show(context, self.wanted, tuple(self.press))
            if self.confirming:
                return self._confirm(context)
            return {"RUNNING_MODAL"}
        if self.navigating(event):
            return {"PASS_THROUGH"}
        if event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE"}:
            self.cancel(context)
            return {"CANCELLED"}
        if self.confirming:
            return {"RUNNING_MODAL"}
        if event.value == "PRESS" and event.type in {"RET", "NUMPAD_ENTER"}:
            return self._confirm(context)
        if event.type == "LEFTMOUSE" and event.value == "RELEASE" and not self.typed:
            return self._confirm(context)
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and self.typed:
            return self._confirm(context)
        if event.value == "PRESS" and event.type == "F":
            wanted = self._typed_angle() if self.typed else self.turn.angle
            self._restore(context)
            try:
                turn, self.mesh = _turn(context, self.root, self.garment, self.items, not self.other_side)
            except _ERRORS as error:
                self.report({"WARNING"}, str(error))
                return {"RUNNING_MODAL"}
            self.turn, self.other_side = turn, not self.other_side
            self.press = np.array(coord, float)
            self._follow(context)
            self._show(context, self.turn.angle if wanted is None else wanted, coord)
        elif event.value == "PRESS" and (event.type == "BACK_SPACE" or event.ascii in tuple("0123456789.-")):
            if event.type == "BACK_SPACE":
                self.typed = self.typed[:-1]
            elif event.ascii == "-":
                self.typed = self.typed[1:] if self.typed.startswith("-") else "-" + self.typed
            elif event.ascii:
                self.typed += event.ascii
            angle = self._typed_angle()
            if angle is not None:
                self._show(context, angle, coord)
        elif event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} and not self.typed:
            self.read_drag(context, event)
            if self.dragged:
                angle = self._angle_at(coord)
                if event.ctrl:
                    angle = round(angle / _SNAP) * _SNAP
                self._show(context, angle, coord)
        return {"RUNNING_MODAL"}


class FoldTool(WorkSpaceTool):
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_idname = "designblender.fold_tool"
    bl_label = "Fold"
    bl_description = ("Drag a fold line or seam to fold the cloth beyond it. Click selects a line, Shift adds.\n"
                      "Type an angle while dragging, F: fold the other side")
    bl_icon = "ops.gpencil.edit_bend"
    bl_keymap = (
        (DESIGNBLENDER_OT_fold_drag.bl_idname, {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
        (DESIGNBLENDER_OT_fold_hover.bl_idname, {"type": "MOUSEMOVE", "value": "ANY", "any": True}, None),
    )


def _draw_lines():
    context = bpy.context
    if not _tool_active(context):
        return
    obj, creases = _crease_vertices(context)
    if not creases:
        return
    points = _world_positions(obj).astype(np.float32)
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    scale = context.preferences.system.ui_scale
    blend = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        for look, color, width in (("plain", _LINE_COLOR, 1.5), ("selected", _ACTIVE_COLOR, 3.5), ("hover", _HOVER_COLOR, 3.5)):
            lines = [points[np.repeat(path, 2)[1:-1]] for item, paths in creases.items() for path in paths
                     if look == ("hover" if item == _hover else "selected" if item in state.selection else "plain")]
            if lines:
                shader.uniform_float("color", color)
                shader.uniform_float("lineWidth", width * scale)
                batch_for_shader(shader, "LINES", {"pos": np.concatenate(lines)}).draw(shader)
    finally:
        gpu.state.blend_set(blend)


def _draw_label():
    if _label is None:
        return
    import blf
    text, x, y = _label
    scale = bpy.context.preferences.system.ui_scale
    blf.size(0, 14 * scale)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0, 0, 0, 0.9)
    blf.color(0, 1, 1, 1, 1)
    blf.position(0, x + 18 * scale, y + 18 * scale, 0)
    blf.draw(0, text)
    blf.disable(0, blf.SHADOW)


# --- Fold angle of seams ------------------------------------------------------


def _seams(garment):
    return [seam for seam in garment.seams if seam.id in state.selection] if garment else []


def draw_seam(layout, context):
    """Fold controls for the selected seams."""
    seam_options.draw(layout, context)
    draw_button(layout)


def draw_button(layout):
    layout.operator(DESIGNBLENDER_OT_fold.bl_idname, icon="MOD_SIMPLEDEFORM")


class DESIGNBLENDER_PT_fold(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Fold"

    @classmethod
    def poll(cls, context):
        return bool(selected_items(state.garment(context)))

    def draw(self, context):
        layout = self.layout
        garment = state.garment(context)
        items = selected_items(garment)
        layout.label(text=_name(garment, items))
        if _seams(garment):
            draw_seam(layout, context)
        else:
            settings = context.scene.designblender_line
            layout.prop(settings, "fold_angle")
            layout.row().prop(settings, "fold_direction", expand=True)
            draw_button(layout)


# --- Registration -------------------------------------------------------------


_CLASSES = (DESIGNBLENDER_OT_fold, DESIGNBLENDER_OT_fold_hover, DESIGNBLENDER_OT_fold_drag,
            DESIGNBLENDER_PT_fold)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.utils.register_tool(FoldTool)
    _handlers.append(SpaceView3D.draw_handler_add(_draw_lines, (), "WINDOW", "POST_VIEW"))
    _handlers.append(SpaceView3D.draw_handler_add(_draw_label, (), "WINDOW", "POST_PIXEL"))


def unregister():
    global _hover, _label, _creases
    while _handlers:
        SpaceView3D.draw_handler_remove(_handlers.pop(), "WINDOW")
    _hover = _label = _creases = None
    bpy.utils.unregister_tool(FoldTool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
