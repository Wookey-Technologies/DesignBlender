# SPDX-License-Identifier: Apache-2.0
"""Controls, 3D tool, panel and guide drawing for placing pieces on a body."""

import copy
import math
from dataclasses import replace

import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, SpaceView3D, WorkSpaceTool
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Quaternion, Vector, geometry

from ..core import body_guides, layers, meshing, placement, starter_jacket, surface_seams
from ..core.body_guides import matrix_to_quat
from ..core.document import Guide, Placement
from ..core.placement import guide_frame
from . import animation_cache, body, drape_record, shape_object, state, store
from .field_edit import Edit
from .fabric_panels import _edit_field, _forget_field_edit
from .pattern_tool import MouseTool

_GUIDE_SEGMENTS = 32
_GUIDE_COLOR = (0.4, 0.75, 0.9, 0.5)
_GUIDE_ACTIVE_COLOR = (1.0, 0.65, 0.15, 0.95)

_guide_items_cache = []
_piece_items_cache = []
_wire_cache = None  # (revision, {guide_id: batch})
_draw_handler = None
_field_edit = None


# --- Geometry and document helpers --------------------------------------------


def distance_out(guide, place):
    """Signed distance of `place` outward along `guide`'s surface normal."""
    _, _, _, normal = guide_frame(guide, place.around, place.height)
    return float(np.dot(place.location, normal))


def location_at_distance(guide, around, height, distance):
    """World-space `Placement.location` placing a piece `distance` outside `guide`."""
    _, _, _, normal = guide_frame(guide, around, height)
    return tuple(float(v) for v in (float(distance) * normal))


def fit_guides(garment, fitted):
    """Update `garment.guides` from `body_guides.fit` output, keeping IDs by name.

    Guides no longer returned are removed only if no piece uses them.
    Returns the IDs of pieces placed on guides whose geometry changed.
    """
    existing = {g.name: g for g in garment.guides}
    fitted_names = {entry[0] for entry in fitted}
    used = {
        p.placement.guide for p in garment.pieces
        if p.placement is not None and p.placement.guide is not None
    }
    updated_ids = set()
    kept = []
    for name, location, rotation, length, start_radius, end_radius in fitted:
        guide = existing.get(name)
        candidate = Guide(
            guide.id if guide else garment.new_id("guide"), name,
            tuple(float(v) for v in location), tuple(float(v) for v in rotation),
            float(length), float(start_radius), float(end_radius))
        if guide is not None and all(
                np.allclose(getattr(guide, field), getattr(candidate, field), rtol=1e-7, atol=1e-8)
                for field in ("location", "rotation", "length", "start_radius", "end_radius")):
            candidate = guide
        elif guide is not None:
            updated_ids.add(guide.id)
        kept.append(candidate)
    for old in garment.guides:
        if old.name not in fitted_names and old.id in used:
            kept.append(old)
    garment.guides[:] = kept
    return [
        p.id for p in garment.pieces
        if p.placement is not None and p.placement.guide in updated_ids
    ]


def guide_placement(guide, side, facing_y):
    """Build a Placement on `guide` at its front or back, outward, upright and centered."""
    target_y = float(facing_y if side == "FRONT" else -facing_y)
    return _placement_toward(guide, np.array([0.0, target_y, 0.0]))


def _placement_toward(guide, target_dir):
    rot = placement.rotation_matrix(guide.rotation)
    local_dir = rot.T @ target_dir
    if math.hypot(float(local_dir[0]), float(local_dir[1])) > 1e-9:
        around = math.atan2(float(local_dir[1]), float(local_dir[0]))
    else:
        around = 0.0
    height = 0.5 * guide.length
    if rot[2, 2] < -0.25:
        tilt = math.pi
    elif rot[2, 2] > 0.25:
        tilt = 0.0
    else:
        _, tx_w, ty_w, _ = guide_frame(guide, around, height)
        tilt = math.atan2(float(-tx_w[2]), float(ty_w[2])) if math.hypot(tx_w[2], ty_w[2]) > 1e-6 else 0.0
    return Placement(
        guide=guide.id,
        around=around,
        height=height,
        tilt=tilt,
        wrap=1.0,
    )


def mirror_plane(body_obj):
    """Return the evaluated body's middle across local X, in world space."""
    if body_obj is None:
        return np.zeros(3), np.array([1.0, 0.0, 0.0])
    mat = np.array(body_obj.matrix_world, dtype=float)
    origin = mat[:3, 3]
    evaluated = body_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        if mesh is not None and len(mesh.vertices):
            points = np.empty(len(mesh.vertices)*3, np.float32)
            mesh.vertices.foreach_get('co', points)
            x = points.reshape(-1, 3)[:, 0]
            origin = origin + mat[:3, 0] * ((float(x.min()) + float(x.max())) / 2)
    finally:
        evaluated.to_mesh_clear()
    normal = np.array(body_obj.matrix_world.inverted_safe().transposed(), dtype=float)[:3, 0]
    norm = float(np.linalg.norm(normal))
    normal = normal / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    return origin, normal


def _mirror_guide(garment, guide, plane_origin, mirror_dir):
    """Find the guide matching `guide` reflected across the body's middle plane."""
    swapped = None
    if guide.name.startswith("Left "):
        swapped = "Right " + guide.name[5:]
    elif guide.name.startswith("Right "):
        swapped = "Left " + guide.name[6:]
    if swapped is not None:
        match = next((g for g in garment.guides if g.name == swapped), None)
        if match is not None:
            return match

    reflected_loc = mirror_dir @ (np.asarray(guide.location, dtype=float) - plane_origin) + plane_origin
    reflected_z = mirror_dir @ placement.rotation_matrix(guide.rotation)[:, 2]
    best = guide
    best_dist = float("inf")
    for candidate in garment.guides:
        cand_z = placement.rotation_matrix(candidate.rotation)[:, 2]
        if float(np.dot(cand_z, reflected_z)) < 0.8:
            continue
        dist = float(np.linalg.norm(np.asarray(candidate.location, dtype=float) - reflected_loc))
        if dist < best_dist:
            best_dist = dist
            best = candidate
    return best


def mirror_placement(garment, piece, plane_origin, plane_normal, root=None):
    """Mirror `piece`'s placement onto its Pair.placement partner, if it has one.

    Returns the partner's piece ID if updated, else None.
    """
    if piece.placement is None:
        return None
    partner = None
    for pair in garment.pairs:
        if pair.placement and piece.id in (pair.a, pair.b):
            partner = garment.piece(pair.b if piece.id == pair.a else pair.a)
            break
    if partner is None:
        return None

    normal = np.asarray(plane_normal, dtype=float)
    origin = np.asarray(plane_origin, dtype=float)
    mirror_dir = np.eye(3) - 2.0 * np.outer(normal, normal)
    place = piece.placement
    rot_p = placement.rotation_matrix(place.rotation)

    if place.guide is None:
        world = np.eye(4) if root is None else np.array(root.matrix_world)
        linear, offset = world[:3, :3], world[:3, 3]
        if root is not None:
            shape_object.check_transform(root)
        loc_w = linear @ place.location + offset
        loc_b = np.linalg.solve(linear, mirror_dir @ (loc_w - origin) + origin - offset)
        rot_b = np.linalg.solve(linear, mirror_dir @ linear @ rot_p) @ np.diag([-1.0, 1.0, 1.0])
        if not np.allclose(rot_b.T @ rot_b, np.eye(3), rtol=0, atol=2e-5):
            raise placement.PlacementError("Clear shear and use even scales on the garment and its parents before mirroring")
        partner.placement = Placement(
            guide=None,
            location=tuple(float(v) for v in loc_b),
            rotation=matrix_to_quat(rot_b),
        )
        return partner.id

    guide_a = next((g for g in garment.guides if g.id == place.guide), None)
    if guide_a is None:
        return None
    rot_a = placement.rotation_matrix(guide_a.rotation)
    if partner.placement and partner.placement.guide == guide_a.id and guide_a.id in starter_jacket.jacket_guides(garment):
        # The fitted jacket's X axis follows the shoulders even after Apply Rotation.
        guide_b = guide_a
        mirror_dir = np.eye(3) - 2.0 * np.outer(rot_a[:, 0], rot_a[:, 0])
    else:
        guide_b = _mirror_guide(garment, guide_a, origin, mirror_dir)
    rot_b = placement.rotation_matrix(guide_b.rotation)
    radial_a = rot_a @ np.array([math.cos(place.around), math.sin(place.around), 0.0])
    local_r_b = rot_b.T @ (mirror_dir @ radial_a)
    around_b = math.atan2(float(local_r_b[1]), float(local_r_b[0]))
    loc_b = mirror_dir @ np.asarray(place.location, dtype=float)
    partner.placement = Placement(
        guide=guide_b.id,
        around=around_b,
        height=place.height,
        tilt=-place.tilt,
        wrap=place.wrap,
        location=tuple(float(v) for v in loc_b),
        rotation=matrix_to_quat(mirror_dir @ rot_p @ mirror_dir),
    )
    return partner.id


def ray_to_guide_point(ray_origin, ray_dir, guide, distance=0.0, fallback_height=None):
    """World point where a ray meets `guide`'s surface (offset by `distance`).

    If the ray misses the silhouette, returns the point on the ray closest to
    the guide's axis.
    """
    rot = placement.rotation_matrix(guide.rotation)
    o = rot.T @ (np.asarray(ray_origin, dtype=float) - guide.location)
    d = rot.T @ np.asarray(ray_dir, dtype=float)
    d_norm = float(np.linalg.norm(d))
    if d_norm > 0.0:
        d = d / d_norm

    slope = (guide.end_radius - guide.start_radius) / guide.length
    r0 = guide.start_radius + float(distance) * math.hypot(1.0, slope)
    az = r0 + slope * o[2]
    bz = slope * d[2]

    a = d[0] * d[0] + d[1] * d[1] - bz * bz
    b = 2.0 * (o[0] * d[0] + o[1] * d[1] - az * bz)
    c = o[0] * o[0] + o[1] * o[1] - az * az

    roots = []
    if abs(a) > 1e-12:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            roots = [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)]
    elif abs(b) > 1e-12:
        roots = [-c / b]

    valid = [t for t in roots if t > 0.0 and (r0 + slope * (o[2] + t * d[2])) > 0.0]
    if valid:
        t = min(valid)
    else:
        denom = d[0] * d[0] + d[1] * d[1]
        if denom > 1e-12:
            t = -(o[0] * d[0] + o[1] * d[1]) / denom
            if t <= 0.0 and abs(d[2]) > 1e-12:
                z_ref = 0.5 * guide.length if fallback_height is None else fallback_height
                t = max((z_ref - o[2]) / d[2], 0.0)
        elif abs(d[2]) > 1e-12:
            z_ref = 0.5 * guide.length if fallback_height is None else fallback_height
            t = max((z_ref - o[2]) / d[2], 0.0)
        else:
            t = 0.0
    return rot @ (o + t * d) + guide.location


def guide_wireframe(guide, segments=_GUIDE_SEGMENTS):
    """World-space line-segment endpoints (2*k, 3) drawing `guide` as a thin outline."""
    angles = np.linspace(0.0, math.tau, segments, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    rings = []
    for z, radius in ((0.0, guide.start_radius), (guide.length, guide.end_radius)):
        pts = np.column_stack([radius * cos_a, radius * sin_a, np.full(segments, z)])
        nxt = np.roll(pts, -1, axis=0)
        segs = np.empty((2 * segments, 3), dtype=float)
        segs[0::2] = pts
        segs[1::2] = nxt
        rings.append(segs)

    strut_angles = np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi])
    sc, ss = np.cos(strut_angles), np.sin(strut_angles)
    struts = np.empty((2 * len(strut_angles), 3), dtype=float)
    struts[0::2] = np.column_stack([guide.start_radius * sc, guide.start_radius * ss, np.zeros(4)])
    struts[1::2] = np.column_stack([guide.end_radius * sc, guide.end_radius * ss, np.full(4, guide.length)])

    local = np.vstack([*rings, struts])
    rot = placement.rotation_matrix(guide.rotation)
    return (local @ rot.T + guide.location).astype(np.float32)


# --- Context and selection helpers --------------------------------------------


def _target_pieces(context, garment):
    """Pieces acted on by placement controls: pattern selection, or the panel's piece."""
    if garment is None or not garment.pieces:
        return []
    selected = [p for p in garment.pieces if p.id in state.selection]
    if selected:
        return selected
    settings = context.scene.designblender_placement
    chosen = settings.piece
    match = next((p for p in garment.pieces if p.id == chosen), None)
    return [match] if match is not None else [garment.pieces[0]]


def _single_piece(context):
    """The one targeted piece (read-only garment), or None."""
    garment = state.garment(context)
    targets = _target_pieces(context, garment)
    return (garment, targets[0]) if len(targets) == 1 else (garment, None)


def _resolve_facing(context):
    """Return +1 (+Y) or -1 (-Y) from the user setting or the body's feet."""
    settings = context.scene.designblender_placement
    if settings.facing == "POS_Y":
        return 1
    if settings.facing == "NEG_Y":
        return -1
    target = context.scene.designblender.body
    if target is not None:
        body_mesh = body.read(context, target, require_closed=False)
        sign = body.facing(body_mesh.positions, body_mesh.triangles)
        settings.detected_facing = "POS_Y" if sign > 0 else "NEG_Y"
        return sign
    return 1 if settings.detected_facing == "POS_Y" else -1


def _report_error(message):
    """Report an error to the user from a property setter without raising a traceback."""
    try:
        bpy.ops.designblender._placement_report("EXEC_DEFAULT", message=message)
    except RuntimeError:
        pass


def _sync_and_save(context, root, garment, reset=(), *, starting=None):
    """Rebuild affected pieces in 3D, then save the document."""
    shape_object.sync(root, garment, reset, starting=starting)
    store.save(root, garment)
    _keep_folds(context, root, garment, reset)
    state.garment(context)
    state.redraw(context)


def _keep_folds(context, root, garment, pieces, report=None):
    """Pieces put back on their placement fold again where they were folded."""
    from . import fold_tools
    for warning in fold_tools.refold(context, root, garment, pieces):
        if report is not None:
            report({'WARNING'}, warning)
        else:
            bpy.ops.designblender._placement_report('EXEC_DEFAULT', message=warning, warning=True)


def _placed(root, garment, shape, pieces):
    positions = np.zeros_like(shape.positions)
    changed = np.zeros(len(positions), bool)
    for pid in pieces:
        if pid in shape.pieces:
            own = shape.vertex_piece == shape.pieces.index(pid)
            changed |= own
            positions[own] = shape_object.placed_positions(root, garment, garment.piece(pid), shape.rest[own])
        elif pid is not None:
            shape_object.placed_positions(root, garment, garment.piece(pid), np.zeros((1, 2)))
    return positions, changed


def _field_stamp(root):
    # A frame change moves the garment in the world. Only local edits count.
    obj = shape_object.find(root)
    if not obj:
        return root[store.PROPERTY], None
    shape = shape_object.read(obj)
    return (root[store.PROPERTY], obj.session_uid, obj.data.session_uid, len(obj.data.edges),
            animation_cache.stamp(obj), shape.pieces, shape.rest.tobytes(), shape.vertex_piece.tobytes())


def _apply_placement(context, edit, garment, affected):
    from . import fold_tools
    # Placement never changes the pattern. Check the generated mesh once
    # per edit, and reuse it if the displayed cloth needs a rebuild.
    starting = None
    if edit.placement_stamp is None:
        starting = shape_object.starting_shape(edit.root, garment, reset=affected)
        if not starting[0].pieces:
            # Keep the painted object alive until release.
            edit.clear_cloth = True
            store.save(edit.root, garment)
            return
        edit.placement_stamp = shape_object.topology_stamp(starting[0])
    shape = shape_object.read(edit.obj) if edit.obj else None
    if (shape and edit.obj.mode != 'EDIT' and set(affected) <= set(shape.pieces)
            and not fold_tools.folded(edit.root) and edit.obj.data.get(shape_object._TOPOLOGY) == edit.placement_stamp):
        positions, changed = _placed(edit.root, garment, shape, affected)
        edit.move(positions, only=changed)
        drape_record.clear(edit.obj.data)
        store.save(edit.root, garment)
    else:
        edit.protect(edit.obj)
        _sync_and_save(context, edit.root, garment, reset=affected, starting=starting)


def _edit_single_placement(context, mutate, field, value):
    _, chosen = _single_piece(context)
    if not chosen or not chosen.placement:
        return

    def change(garment):
        piece = garment.piece(chosen.id)
        mutate(garment, piece)
        plane = mirror_plane(context.scene.designblender.body)
        partner = mirror_placement(garment, piece, *plane, state.root(context))
        return [piece.id, partner] if partner else [piece.id]

    current = getattr(context.scene.designblender_placement, field)
    _edit_field(context, ('placement', chosen.id, field), current, value, lambda g: [current], change, place=True)


# --- Property callbacks -------------------------------------------------------


def _get_location(self):
    _, piece = _single_piece(bpy.context)
    return piece.placement.location if piece and piece.placement else (0, 0, 0)


def _set_location(self, value):
    value = tuple(value)
    _edit_single_placement(bpy.context, lambda g, p: setattr(p.placement, "location", value), "location", value)


def _get_rotation(self):
    _, piece = _single_piece(bpy.context)
    # Blender restores just one axis on Esc. Return the other two exactly as
    # entered instead of rounding them through the placement quaternion.
    if (_field_edit and piece and _field_edit.key[-2:] == (piece.id, 'rotation')
            and _field_edit.snapshot.root == state.root(bpy.context)
            and _field_edit.snapshot.last == _field_edit.snapshot.root[store.PROPERTY]):
        return _field_edit.displayed
    return Quaternion(piece.placement.rotation).to_euler() if piece and piece.placement else (0, 0, 0)


def _set_rotation(self, value):
    rotation = tuple(Euler(value).to_quaternion())
    _edit_single_placement(bpy.context, lambda g, p: setattr(p.placement, "rotation", rotation), "rotation", value)


def _redraw_update(self, context):
    if context is not None:
        state.redraw(context)


def _piece_items(self, context):
    garment = state.garment(context) if context else None
    if garment is None or not garment.pieces:
        _piece_items_cache[:] = [("NONE", "(No pieces)", "", 0)]
    else:
        _piece_items_cache[:] = [(p.id, p.name, "", i) for i, p in enumerate(garment.pieces)]
    return _piece_items_cache


def _get_piece(self):
    return next((item[3] for item in _piece_items(self, bpy.context)
                 if item[0] == self.get("piece_id")), 0)


def _set_piece(self, value):
    self["piece_id"] = next(item[0] for item in _piece_items(self, bpy.context) if item[3] == value)


def _guide_items(self, context):
    garment = state.garment(context) if context else None
    items = [("NONE", "None", "Not attached to a guide", 0)]
    if garment is not None:
        items += [(g.id, g.name, "", i) for i, g in enumerate(garment.guides, 1)]
    _guide_items_cache[:] = items
    return _guide_items_cache


def _get_guide(self):
    context = bpy.context
    _guide_items(self, context)
    _, piece = _single_piece(context)
    if piece is None or piece.placement is None or piece.placement.guide is None:
        return 0
    for item in _guide_items_cache:
        if item[0] == piece.placement.guide:
            return item[3]
    return 0


def _set_guide(self, value):
    context = bpy.context
    _guide_items(self, context)
    chosen = next((item[0] for item in _guide_items_cache if item[3] == value), "NONE")

    def mutate(garment, piece):
        place = piece.placement
        if chosen == "NONE":
            if place.guide is None:
                return
            old_guide = next((g for g in garment.guides if g.id == place.guide), None)
            if old_guide is not None:
                world_origin, tx_w, ty_w, normal_w = guide_frame(old_guide, place.around, place.height)
                ct, st = math.cos(place.tilt), math.sin(place.tilt)
                ex = ct * tx_w + st * ty_w
                ey = -st * tx_w + ct * ty_w
                rot_p = placement.rotation_matrix(place.rotation)
                rot_flat = rot_p @ np.column_stack([ex, ey, normal_w])
                loc_flat = world_origin + np.asarray(place.location, dtype=float)
                root = state.root(context)
                shape_object.size_factor(root)
                world = shape_object.manual_frames(root).get(place.guide, np.array(root.matrix_world))
                rot_flat = np.linalg.solve(world[:3, :3], rot_flat)
                rot_flat /= np.linalg.norm(rot_flat, axis=0)
                loc_flat = np.linalg.solve(world[:3, :3], loc_flat - world[:3, 3])
                piece.placement = Placement(
                    guide=None,
                    location=tuple(float(v) for v in loc_flat),
                    rotation=matrix_to_quat(rot_flat),
                )
            else:
                piece.placement = Placement(guide=None)
            return

        if place.guide == chosen:
            return
        new_guide = next((g for g in garment.guides if g.id == chosen), None)
        if new_guide is None:
            raise placement.PlacementError(f"Guide {chosen} does not exist")
        old_guide = next((g for g in garment.guides if g.id == place.guide), None)
        if old_guide is not None:
            _, _, _, target_dir = guide_frame(old_guide, place.around, place.height)
            dist = distance_out(old_guide, place)
            wrap = place.wrap
        else:
            target_dir = np.array([0.0, float(_resolve_facing(context)), 0.0])
            dist = 0.0
            wrap = 1.0
        piece.placement = _placement_toward(new_guide, target_dir)
        piece.placement.wrap = wrap
        piece.placement.location = location_at_distance(
            new_guide, piece.placement.around, piece.placement.height, dist)

    _edit_single_placement(context, mutate, "guide", chosen)


def _guide_field(field, **options):
    """Edit a displayed guide coordinate while preserving the others."""
    def getter(self):
        garment, piece = _single_piece(bpy.context)
        if not piece or not piece.placement:
            return 1.0 if field == "wrap" else 0.0
        place = piece.placement
        if field != "distance":
            return getattr(place, field)
        guide = next((g for g in garment.guides if g.id == place.guide), None)
        return distance_out(guide, place) if guide else 0.0

    def setter(self, value):
        def mutate(garment, piece):
            place = piece.placement
            if field in {"tilt", "wrap"}:
                setattr(place, field, float(value))
                return
            guide = next((g for g in garment.guides if g.id == place.guide), None)
            if guide is None:
                raise placement.PlacementError(f"{piece.name} is not placed on a guide")
            distance = float(value)
            if field != "distance":
                distance = distance_out(guide, place)
                setattr(place, field, float(value))
            place.location = location_at_distance(guide, place.around, place.height, distance)

        _edit_single_placement(bpy.context, mutate, field, value)

    return FloatProperty(get=getter, set=setter, **options)


class PlacementSettings(PropertyGroup):
    location: FloatVectorProperty(name="Position in Garment", subtype="TRANSLATION", unit="LENGTH",
                                  step=1, precision=5, get=_get_location, set=_set_location)
    rotation: FloatVectorProperty(name="Rotation in Garment", subtype="EULER", unit="ROTATION",
                                  step=100, precision=5, get=_get_rotation, set=_set_rotation)
    facing: EnumProperty(
        name="Facing",
        description="Which way the body faces",
        items=(
            ("AUTO", "Automatic", "Work out from the feet (toes reach further than heels)"),
            ("POS_Y", "+Y", "Body faces +Y"),
            ("NEG_Y", "-Y", "Body faces -Y"),
        ),
        default="AUTO",
    )
    detected_facing: EnumProperty(
        items=(("POS_Y", "+Y", ""), ("NEG_Y", "-Y", "")),
        default="POS_Y",
        options={"HIDDEN"},
    )
    show_guides: BoolProperty(
        name="Show Guides",
        description="Show placement guides as thin outlines in the 3D view",
        default=True,
        update=_redraw_update,
    )
    piece: EnumProperty(
        name="Piece",
        description="Piece to place when nothing is selected in the Pattern Editor",
        items=_piece_items,
        get=_get_piece,
        set=_set_piece,
        update=_redraw_update,
    )
    guide: EnumProperty(
        name="Guide",
        description="Guide the piece is placed on",
        items=_guide_items,
        get=_get_guide,
        set=_set_guide,
    )
    around: _guide_field("around",
        name="Around",
        description="Angle around the guide",
        subtype="ANGLE",
        unit="ROTATION",
        step=100,
        precision=5,
    )
    height: _guide_field("height",
        name="Height",
        description="Position along the guide",
        subtype="DISTANCE",
        unit="LENGTH",
        step=1,
        precision=5,
    )
    tilt: _guide_field("tilt",
        name="Tilt",
        description="Turn of the piece on the guide",
        subtype="ANGLE",
        unit="ROTATION",
        step=100,
        precision=5,
    )
    wrap: _guide_field("wrap",
        name="Wrap",
        description="How closely the piece bends around the guide (0 flat, 1 full)",
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        subtype="FACTOR",
        precision=2,
    )
    distance: _guide_field("distance",
        name="Distance",
        description="Distance outward from the guide surface",
        subtype="DISTANCE",
        unit="LENGTH",
        step=0.5,
        precision=5,
    )


# --- Operators ----------------------------------------------------------------


class DESIGNBLENDER_OT_placement_report(Operator):
    """Report a placement error from a property change"""

    bl_idname = "designblender._placement_report"
    bl_label = "Placement Report"
    bl_options = {"INTERNAL"}

    message: StringProperty()
    warning: BoolProperty(default=False)

    def execute(self, context):
        self.report({"WARNING"} if self.warning else {"ERROR"}, self.message)
        return {"FINISHED"} if self.warning else {"CANCELLED"}


class DESIGNBLENDER_OT_fit_guides(Operator):
    """Fit placement guides to the chosen body mesh"""

    bl_idname = "designblender.fit_guides"
    bl_label = "Fit Guides to Body"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if state.root(context) is None:
            cls.poll_message_set("Create or choose a garment first")
            return False
        return True

    def execute(self, context):
        target = context.scene.designblender.body
        if target is None:
            self.report({"ERROR"}, "Choose a body first")
            return {"CANCELLED"}
        root = state.root(context)
        garment = store.load(root)
        try:
            body_mesh = body.read(context, target, require_closed=False)
            fitted = body_guides.fit(body_mesh.positions, body_mesh.triangles)
            facing_sign = body.facing(body_mesh.positions, body_mesh.triangles)
            affected = fit_guides(garment, fitted)
            names = {row[0] for row in fitted}
            ids = [g.id for g in garment.guides if g.name in names]
            with shape_object.refitting_guides(root, ids):
                if affected:
                    _sync_and_save(context, root, garment, reset=affected)
                else:
                    store.save(root, garment)
                    state.garment(context)
                    state.redraw(context)
            context.scene.designblender_placement.detected_facing = "POS_Y" if facing_sign > 0 else "NEG_Y"
        except (body.BodyError, body_guides.GuideError, placement.PlacementError, meshing.MeshError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class DESIGNBLENDER_OT_place_on_guide(Operator):
    """Place the selected pieces on a guide at its front or back"""

    bl_idname = "designblender.place_on_guide"
    bl_label = "Place"
    bl_options = {"REGISTER", "UNDO"}

    guide_id: StringProperty(name="Guide")
    side: EnumProperty(
        name="Side",
        items=(("FRONT", "Front", ""), ("BACK", "Back", "")),
        default="FRONT",
    )

    @classmethod
    def poll(cls, context):
        garment = state.garment(context)
        if garment is None:
            cls.poll_message_set("Create or choose a garment first")
            return False
        if not garment.pieces:
            cls.poll_message_set("Add pieces in the Pattern Editor first")
            return False
        if not garment.guides:
            cls.poll_message_set("Fit guides to a body first")
            return False
        return True

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        targets = _target_pieces(context, garment)
        if not targets:
            self.report({"ERROR"}, "Select at least one piece first")
            return {"CANCELLED"}
        guide = next((g for g in garment.guides if g.id == self.guide_id), None)
        if guide is None:
            self.report({"ERROR"}, f"Guide {self.guide_id} does not exist")
            return {"CANCELLED"}
        try:
            facing_sign = _resolve_facing(context)
            plane_origin, plane_normal = mirror_plane(context.scene.designblender.body)
            affected, done = [], set()
            for piece in targets:
                if piece.id in done:
                    continue
                piece.placement = guide_placement(guide, self.side, facing_sign)
                affected.append(piece.id)
                done.add(piece.id)
                partner_id = mirror_placement(garment, piece, plane_origin, plane_normal, root)
                if partner_id is not None:
                    affected.append(partner_id)
                    done.add(partner_id)
            _sync_and_save(context, root, garment, reset=affected)
        except (body.BodyError, placement.PlacementError, meshing.MeshError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class DESIGNBLENDER_OT_place_on_sewn_lines(Operator):
    """Bring selected pockets, loops or linings to their sewn lines"""

    bl_idname = "designblender.place_on_sewn_lines"
    bl_label = "Place on Sewn Lines"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        selected = [p.id for p in _target_pieces(context, garment)]
        unplaced = [pid for pid in selected if garment.piece(pid).placement is None]
        for pid in unplaced:
            garment.piece(pid).placement = Placement()
        try:
            mesh, positions, _ = shape_object.starting_shape(root, garment)
            inverse = np.linalg.inv(np.array(root.matrix_world))
            local = positions @ inverse[:3, :3].T + inverse[:3, 3]
            frames = surface_seams.placements(garment, mesh, local, selected, inverse[:3, :3])
            for pid in unplaced:
                garment.piece(pid).placement = None
            for pid, (rotation, location) in frames.items():
                garment.piece(pid).placement = Placement(location=tuple(location), rotation=matrix_to_quat(rotation))
            _sync_and_save(context, root, garment, reset=frames)
        except (placement.PlacementError, meshing.MeshError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


def _check_rebuild(obj, old):
    """A fresh cloth mesh can carry the drape, but not hand work on the mesh."""
    from . import fabric_solid, graphic_look, hidden_pieces
    data = obj.data
    generated = {shape_object._REST, shape_object._PIECE, graphic_look.READY, fabric_solid._UV,
                 hidden_pieces._ATTRIBUTE, "Pattern", "material_index", "sharp_face"}
    extra = next((a.name for a in data.attributes if not a.is_required and a.name not in generated
                  and (not a.is_internal or a.name in {'.sculpt_mask', '.sculpt_face_set'})), None)
    if obj.vertex_groups or data.shape_keys or extra:
        lost = "vertex groups" if obj.vertex_groups else "shape keys" if data.shape_keys else f"the attribute {extra}"
        raise placement.PlacementError(
            f"Placing this piece would rebuild the cloth and lose {lost}. Place it before adding that data.")
    stamp = data.get(shape_object._TOPOLOGY)
    if stamp and stamp != shape_object.topology_stamp(old):
        raise placement.PlacementError("Placing this piece would replace hand-edited faces. Keep a copy first.")


def _surface_obstacles(context, root):
    """Use recorded poses even when the original drapes are far apart."""
    from . import outfit
    ignored = {row.garment for row in root.designblender_other_garments if row.mode == 'IGNORE'}
    for other in store.roots(context.scene):
        if other == root or other in ignored:
            continue
        obj = shape_object.find(other)
        if obj is None or not outfit.visible(other, obj):
            continue
        shape = shape_object.read(obj)
        if animation_cache.enabled(obj):
            try:
                shape.positions = animation_cache.positions(obj, context.scene.frame_current_final, clamp=True)
            except (OSError, ValueError) as error:
                raise placement.PlacementError(f"{other.name}: {error}") from error
        yield other.name, shape


def _check_contacts(garment, mesh, positions, own, changed, skin, others, *, separated=False):
    from ..core import checks

    moving = changed[mesh.triangles].any(axis=1)
    faces = mesh.triangles[moving]
    hint = ("Make room for the fabric gap used by Simulate." if separated else
            "Change the side or offset, or make room first.")
    cloth = checks.check_cloth_crossings(positions, mesh.triangles, moving=moving)
    if cloth.count:
        raise placement.PlacementError(f"The piece crosses cloth. {hint}")
    if skin:
        crossing = checks.check_surface_crossings(positions, faces, skin.positions, skin.triangles)
        inside = checks.check_body_penetration(skin.positions, skin.triangles, positions[changed])
        hits = np.union1d(crossing.vertices, np.flatnonzero(changed)[inside.vertices])
        if len(hits):
            support = hits[~own[hits]]
            if len(support):
                pid = mesh.pieces[mesh.vertex_piece[support[0]]]
                name = garment.piece(pid).name
                raise placement.PlacementError(
                    f"{name} meets the body. Make room under {name} first. The selected piece's offset won't clear it.")
            raise placement.PlacementError(f"The piece meets the body. {hint}")
    for name, shape in others:
        if checks.check_surface_crossings(positions, faces, shape.positions, shape.triangles).count:
            raise placement.PlacementError(f"The piece crosses {name}. {hint}")


def _restore_surface_folds(root, garment, piece, mesh, positions, own, skin):
    """Try the saved creases in order without changing the garment or its neighbours."""
    from ..core import folding
    from . import fold_tools
    lines = {line.id for line in piece.lines}
    for item, other_side in fold_tools.fold_sides(root).items():
        if item not in lines:
            continue
        folded, _, stopped = folding.refold(garment, mesh, positions, [item], skin, other_side=other_side)
        if stopped or not np.array_equal(folded[~own], positions[~own]):
            reason = stopped.get(item, "another piece would move")
            raise placement.PlacementError(f"Could not restore the fold on {piece.name} ({reason}). Unfold it first.")
        positions = folded
    return positions


def _check_surface(context, root, garment, piece, mesh, positions, own, chains, side, rebuild):
    """Check both the stored Shape and the clearance used by Simulate."""
    from ..core import checks, cloth_scale, seam_clearance, surface_placement
    from . import starter_tools

    target = context.scene.designblender.body
    skin = body.read(context, target) if target is not None else None
    obstacles = [(skin.positions, skin.triangles)] if skin else []
    unit = cloth_scale.mesh_unit(mesh)
    moving = own[mesh.triangles[:, 0]]
    if (skin and side == 'BESIDE'
            and checks.check_surface_crossings(positions, mesh.triangles[moving], *obstacles[0]).count):
        positions[own] = surface_placement.clear_edge(
            positions[own], starter_tools._clearance_surface(context), unit)
    positions = _restore_surface_folds(root, garment, piece, mesh, positions, own, obstacles[0] if skin else None)
    # Only the new piece may move to clear a touching stitch.
    proposed = seam_clearance.separate(
        positions, mesh.rest, mesh.triangles, [(c.a, c.b) for c in chains],
        gaps=[c.gap for c in chains], locked=~own, unit=unit, obstacles=obstacles)
    # Test what Blender will actually store. Two different offsets can
    # become exactly coincident in the object's float coordinates.
    matrix = shape_object.world_matrix(shape_object.find(root) or root)
    inverse, world = np.array(matrix.inverted()), np.array(matrix)
    local = (proposed @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.float32)
    positions = local @ world[:3, :3].T + world[:3, 3]
    if not rebuild:
        positions[~own] = proposed[~own]
    # New stitches can change the supporting panel's triangulation too.
    others = list(_surface_obstacles(context, root))
    _check_contacts(garment, mesh, positions, own, own | rebuild, skin, others)
    start = surface_seams.separate(garment, mesh, positions, chains)
    moved = (start != positions).any(axis=1)
    if moved.any():
        _check_contacts(garment, mesh, start, own, moved, skin, others, separated=True)
    return proposed


def _surface_scale(context, operator):
    from ..core import cloth_scale
    scale = shape_object.size_factor(state.root(context))
    if not operator.properties.is_property_set('offset'):
        operator.offset *= cloth_scale.pattern_unit(state.garment(context).pieces, scale=scale)
    return scale


def _sized_surface(garment, mesh, scale):
    """Use the same spacing and fabric gaps as the next simulation."""
    from ..core import editing
    from .delaunay import cdt
    if scale == 1:
        return mesh
    sized = copy.deepcopy(garment)
    try:
        editing.scale_garment(sized, scale)
    except editing.EditError as error:
        raise placement.PlacementError(str(error)) from error
    result = meshing.build(sized, cdt, mesh.pieces, spacing_scale=mesh.spacing_scale)
    if (not np.array_equal(result.vertex_piece, mesh.vertex_piece)
            or not np.allclose(result.rest, mesh.rest * scale, rtol=1e-7, atol=sized.particle_distance * 1e-7)):
        raise placement.PlacementError("The mesh changes at this size. Apply Size to Pattern first.")
    return result


def _surface_faces(garment, mesh, old, chains, index):
    """Keep edited faces if the chosen piece and its partners still have surfaces."""
    owners = old.vertex_piece[old.triangles[:, 0]]
    involved = {index}
    for chain in chains:
        pair = {mesh.vertex_piece[chain.a[0]], mesh.vertex_piece[chain.b[0]]}
        if index in pair:
            involved.update(pair)
    for missing in involved.difference(owners):
        name = garment.piece(mesh.pieces[missing]).name
        raise placement.PlacementError(f"{name} has no surface. Restore its faces first.")
    return replace(mesh, triangles=old.triangles, triangle_piece=owners)


class DESIGNBLENDER_OT_place_on_surface(Operator):
    """Fit one piece to the current shape of its sewn partner"""

    bl_idname = "designblender.place_on_surface"
    bl_label = "Place on Sewn Surface"
    bl_options = {"REGISTER", "UNDO"}

    piece_id: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    side: EnumProperty(name="Side", items=(
        ('OVER', "Over", "Follow the front of the other piece"),
        ('UNDER', "Under", "Follow the back of the other piece"),
        ('BESIDE', "Beside", "Continue past the sewn edge of the other piece")))
    offset: FloatProperty(name="Offset", description="Starting gap from the surface or edge",
                          subtype='DISTANCE', unit='LENGTH', min=.00001, default=.003, precision=5, step=.1)

    @classmethod
    def poll(cls, context):
        from . import animation, simulate
        return (context.mode == 'OBJECT' and state.root(context) is not None
                and not simulate.running() and not animation.running())

    def draw(self, context):
        self.layout.prop(self, 'side', expand=True)
        self.layout.prop(self, 'offset')

    def invoke(self, context, event):
        try:
            _surface_scale(context, self)
        except placement.PlacementError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from ..core import sewing, surface_placement
        root = state.root(context)
        obj = shape_object.find(root)
        if animation_cache.enabled(obj):
            self.report({'ERROR'}, "Use Frame as Drape before placing a piece on a recorded garment")
            return {'CANCELLED'}
        garment = store.load(root)
        # F9 can run after Blender has cleared the pattern selection.
        if not self.piece_id:
            targets = _target_pieces(context, garment)
            if len(targets) != 1:
                self.report({'ERROR'}, "Choose one piece to move")
                return {'CANCELLED'}
            self.piece_id = targets[0].id
        piece = next((p for p in garment.pieces if p.id == self.piece_id), None)
        if piece is None:
            self.report({'ERROR'}, "Choose the piece to move again")
            return {'CANCELLED'}
        if piece.state == 'off':
            self.report({'ERROR'}, "Turn the selected piece on first")
            return {'CANCELLED'}
        try:
            scale = _surface_scale(context, self)
            piece.placement = Placement()
            pattern, positions, _ = shape_object.starting_shape(root, garment, reset=[piece.id])
            mesh = _sized_surface(garment, pattern, scale)
            index = mesh.pieces.index(piece.id)
            own = mesh.vertex_piece == index
            chains = sewing.sewn_runs(garment, mesh)
            old = shape_object.read(obj) if obj else None
            keep = (old is not None and old.pieces == pattern.pieces
                    and np.array_equal(old.vertex_piece, pattern.vertex_piece)
                    and np.array_equal(old.rest, pattern.rest.astype(np.float32)))
            if keep:
                # Keep hand-edited faces and every other piece's exact coordinates.
                mesh = _surface_faces(garment, mesh, old, chains, index)
                positions = old.positions
            elif old is not None:
                _check_rebuild(obj, old)
            positions[own] = surface_placement.fit(mesh, positions, chains, index, self.side, self.offset)
            # Reset starts with the unfolded placement and restores the creases once.
            inverse = np.linalg.inv(np.array(root.matrix_world))
            local = positions[own] @ inverse[:3, :3].T + inverse[:3, 3]
            rotation, location = surface_seams.rigid_frame(pattern.rest[own], local)
            piece.placement = Placement(location=tuple(location), rotation=matrix_to_quat(rotation))
            positions = _check_surface(context, root, garment, piece, mesh, positions, own, chains, self.side, not keep)
            if keep:
                if obj.data.users > 1:
                    obj.data = obj.data.copy()
                shape_object.move(obj, positions, only=own)
                drape_record.clear(obj.data)
                store.save(root, garment)
            else:
                store.save(root, garment, prepared=(pattern, positions))
        except (body.BodyError, placement.PlacementError, meshing.MeshError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        state.garment(context)
        state.redraw(context)
        return {'FINISHED'}


class DESIGNBLENDER_OT_reset_placement(Operator):
    """Return the selected pieces to their placement, dropping any simulated shape"""

    bl_idname = "designblender.reset_placement"
    bl_label = "Reset"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        garment = state.garment(context)
        if garment is None:
            return False
        return any(p.placement is not None for p in _target_pieces(context, garment))

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        reset_ids = [p.id for p in _target_pieces(context, garment) if p.placement is not None]
        if not reset_ids:
            self.report({"ERROR"}, "Selected pieces are not placed in 3D")
            return {"CANCELLED"}
        from . import fold_tools
        folded = set(fold_tools.folded(root))
        if folded:
            creased = {p.id for p in garment.pieces if any(line.id in folded for line in p.lines)}
            stacks = layers._stacks(garment, creased)
            if any(stacks[pid] - set(reset_ids) for pid in creased.intersection(reset_ids)):
                self.report({'WARNING'}, "Select the folded layers together before resetting their placement")
                return {'CANCELLED'}
        try:
            mesh, positions, left_out = shape_object.starting_shape(root, garment, reset_ids)
            positions = starter_jacket.starting_positions(garment, mesh, positions, reset_ids)
            from . import starter_tools
            positions = starter_tools._wrap_starter(context, garment, mesh, positions, reset_ids)
            for group in starter_jacket.shoulder_groups(garment, mesh, reset_ids):
                skin = starter_tools._clearance_surface(context)
                if skin is not None:
                    positions = starter_jacket.close_shoulders(garment, mesh, positions, skin, group)
            shape_object.sync(root, garment, reset_ids, starting=(mesh, positions, left_out))
            _keep_folds(context, root, garment, reset_ids, self.report)
            state.redraw(context)
        except (body.BodyError, placement.PlacementError, meshing.MeshError, starter_jacket.StarterError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class DESIGNBLENDER_OT_place_free(Operator):
    """Place selected pieces at their table positions in the garment's XY plane"""

    bl_idname = "designblender.place_free"
    bl_label = "Place Free"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        garment = state.garment(context)
        return garment is not None and bool(garment.pieces)

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        targets = _target_pieces(context, garment)
        try:
            shape_object.check_transform(root)
            origin, normal = mirror_plane(context.scene.designblender.body)
            affected = set()
            for piece in targets:
                if piece.id in affected:
                    continue
                angle = piece.layout.rotation
                piece.placement = Placement(location=(*piece.layout.position, 0),
                                            rotation=(math.cos(angle / 2), 0, 0, math.sin(angle / 2)))
                affected.add(piece.id)
                partner = mirror_placement(garment, piece, origin, normal, root)
                if partner is not None:
                    affected.add(partner)
            _sync_and_save(context, root, garment, reset=affected)
        except (placement.PlacementError, meshing.MeshError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class DESIGNBLENDER_OT_remove_placement(Operator):
    """Take the selected pieces out of 3D"""

    bl_idname = "designblender.remove_placement"
    bl_label = "Remove"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        garment = state.garment(context)
        if root is None or garment is None:
            return False
        known = shape_object.piece_ids(root)
        return any(p.placement is not None or p.id in known for p in _target_pieces(context, garment))

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        removed = [p.id for p in _target_pieces(context, garment)]
        if not removed:
            self.report({"ERROR"}, "Select at least one piece first")
            return {"CANCELLED"}
        for piece_id in removed:
            garment.piece(piece_id).placement = None
        try:
            _sync_and_save(context, root, garment, reset=removed)
        except (placement.PlacementError, meshing.MeshError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


# --- 3D Place Piece tool ------------------------------------------------------


def _pointer_on_guide(context, event, guide, distance, fallback_height=None):
    """Map mouse coordinates in the 3D view to (around, height) on `guide`."""
    region = context.region
    rv3d = context.region_data
    coord = (event.mouse_x - region.x, event.mouse_y - region.y)
    origin = region_2d_to_origin_3d(region, rv3d, coord)
    direction = region_2d_to_vector_3d(region, rv3d, coord)
    transform = shape_object.manual_transform(state.root(context), guide.id)
    if transform is not None:
        inverse = transform.inverted()
        origin = inverse @ origin
        direction = (inverse.to_3x3() @ direction).normalized()
    point = ray_to_guide_point(origin, direction, guide, distance, fallback_height)
    return placement.closest_on_guide(guide, point)


class DESIGNBLENDER_OT_place_piece_drag(MouseTool, Operator):
    """Drag a piece to move it; hold Shift to turn it"""

    bl_idname = "designblender.place_piece_drag"
    bl_label = "Place Piece"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return (
            context.area is not None
            and context.area.type == "VIEW_3D"
            and context.region is not None
            and context.region.type == "WINDOW"
            and context.region_data is not None
            and state.root(context) is not None
        )

    def invoke(self, context, event):
        root = state.root(context)
        garment = store.load(root)
        obj = shape_object.find(root)
        if obj is None or obj.mode != 'OBJECT':
            return {"CANCELLED"}
        # Pick on the displayed frame without changing the saved drape.
        from . import cloth_view
        hits = cloth_view.pick(context, context.region, context.region_data, event.mouse_x, event.mouse_y)
        available = {p.id for p in garment.pieces if p.state != 'off'}
        piece_id = next((h.id for h in hits if h.root == root.name and h.kind == 'piece' and h.id in available), None)
        if piece_id not in shape_object.piece_ids(root):
            return {"CANCELLED"}

        state.selection.clear()
        state.selection.add(piece_id)
        state.redraw(context)

        piece = garment.piece(piece_id)
        if piece.placement is None:
            return {"CANCELLED"}
        guide = next((g for g in garment.guides if g.id == piece.placement.guide), None)
        if guide is None and piece.placement.guide is not None:
            self.report({"ERROR"}, f"{piece.name} is placed on missing guide {piece.placement.guide}")
            return {"CANCELLED"}

        self.root = root
        self.obj = obj
        self.piece_id = piece_id
        self.guide = guide
        self.base_garment = garment
        self.orig_shape = shape_object.read(obj)
        self.distance = distance_out(guide, piece.placement) if guide else 0.0
        self.plane_origin, self.plane_normal = mirror_plane(context.scene.designblender.body)

        self._pressed_at = (event.mouse_x, event.mouse_y)
        self.dragged = False
        self.turning = event.shift
        self.anchor_around = piece.placement.around
        self.anchor_height = piece.placement.height
        self.anchor_tilt = piece.placement.tilt
        self.anchor_x = event.mouse_x
        self.free_origin = shape_object.placed_positions(root, garment, piece, np.zeros((1, 2)))[0]
        self.free_normal = context.region_data.view_rotation @ Vector((0, 0, 1))
        self.start_free = self._free_pointer(context, event)
        self.start_guide = (_pointer_on_guide(context, event, guide, self.distance, self.anchor_height)
                            if guide else None)
        self.last_garment = None
        self.edit = Edit(root)

        context.workspace.status_text_set("Drag: move piece    Shift: turn piece    Esc: cancel")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self.edit.restore()
        self._clean_up(context)

    def modal(self, context, event):
        try:
            shape_object.check_transform(self.obj)
        except placement.PlacementError as error:
            self.cancel(context)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if self.navigating(event):
            return {"PASS_THROUGH"}
        if event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE"}:
            self.cancel(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            if self.last_garment is None or self.last_garment == store.load(self.root):
                self.cancel(context)
                return {"CANCELLED"}
            self._clean_up(context)
            try:
                _apply_placement(context, self.edit, self.last_garment, self.affected)
            except (placement.PlacementError, meshing.MeshError, ReferenceError) as error:
                self.cancel(context)
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            self.edit.commit()
            return {"FINISHED"}

        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFT_SHIFT", "RIGHT_SHIFT"}:
            self.read_drag(context, event)
            if event.shift != self.turning:
                self.turning = event.shift
                if self.last_garment is not None:
                    cur = self.last_garment.piece(self.piece_id).placement
                    self.anchor_around, self.anchor_height, self.anchor_tilt = (
                        cur.around, cur.height, cur.tilt
                    )
                self.anchor_x = event.mouse_x
                if self.guide is None:
                    self.base_garment = copy.deepcopy(self.last_garment or self.base_garment)
                    self.start_free = self._free_pointer(context, event)
                if self.guide is not None:
                    self.start_guide = _pointer_on_guide(
                        context, event, self.guide, self.distance, self.anchor_height)
            if self.dragged:
                self._update(context, event)
        return {"RUNNING_MODAL"}

    def _free_pointer(self, context, event):
        coord = (event.mouse_x - context.region.x, event.mouse_y - context.region.y)
        origin = region_2d_to_origin_3d(context.region, context.region_data, coord)
        direction = region_2d_to_vector_3d(context.region, context.region_data, coord)
        hit = geometry.intersect_line_plane(origin, origin + direction,
                                            Vector(self.free_origin), self.free_normal)
        return np.array(hit) if hit is not None else self.free_origin

    def _update_free(self, context, event, garment, piece):
        base = self.base_garment.piece(self.piece_id).placement
        if self.turning:
            angle = (event.mouse_x - self.anchor_x) / max(context.preferences.system.ui_scale, 0.5) * math.pi / 180
            turn = placement.rotation_matrix((math.cos(angle / 2), 0, 0, math.sin(angle / 2)))
            piece.placement.rotation = matrix_to_quat(placement.rotation_matrix(base.rotation) @ turn)
        else:
            offset = self._free_pointer(context, event) - self.start_free
            local = np.linalg.solve(np.array(self.root.matrix_world)[:3, :3], offset)
            piece.placement.location = tuple(float(v) for v in np.array(base.location) + local)

    def _update(self, context, event):
        garment = copy.deepcopy(self.base_garment)
        piece = garment.piece(self.piece_id)
        if self.guide is None:
            self._update_free(context, event, garment, piece)
        elif self.turning:
            scale = max(context.preferences.system.ui_scale, 0.5)
            delta = (event.mouse_x - self.anchor_x) / scale * (math.pi / 180.0)
            piece.placement.around = self.anchor_around
            piece.placement.height = self.anchor_height
            piece.placement.tilt = self.anchor_tilt + delta
        else:
            cur_around, cur_height = _pointer_on_guide(
                context, event, self.guide, self.distance, self.anchor_height)
            d_around = math.remainder(cur_around - self.start_guide[0], math.tau)
            d_height = cur_height - self.start_guide[1]
            piece.placement.around = self.anchor_around + d_around
            piece.placement.height = self.anchor_height + d_height
            piece.placement.tilt = self.anchor_tilt
        if self.guide is not None:
            piece.placement.location = location_at_distance(
                self.guide, piece.placement.around, piece.placement.height, self.distance)
        try:
            partner_id = mirror_placement(garment, piece, self.plane_origin, self.plane_normal, self.root)
            positions, changed = _placed(self.root, garment, self.orig_shape, (self.piece_id, partner_id))
        except placement.PlacementError as error:
            context.workspace.status_text_set(str(error) + "    Esc: cancel")
            return

        self.last_garment = garment
        self.affected = [self.piece_id, partner_id] if partner_id else [self.piece_id]
        state.set_preview(garment)
        self.edit.move(positions, only=changed)
        state.redraw(context)


class PlacePieceTool(WorkSpaceTool):
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_idname = "designblender.place_piece_tool"
    bl_label = "Place Piece"
    bl_description = "Drag a piece to move it; hold Shift to turn it"
    bl_icon = "ops.transform.translate"
    bl_keymap = (
        (DESIGNBLENDER_OT_place_piece_drag.bl_idname,
         {"type": "LEFTMOUSE", "value": "PRESS", "any": True}, None),
    )


# --- 3D guide drawing ---------------------------------------------------------


def _draw_guides():
    global _wire_cache
    context = bpy.context
    if not context.scene.designblender_placement.show_guides:
        return
    garment = state.garment(context)
    if garment is None or not garment.guides:
        _wire_cache = None
        return

    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    root = state.root(context)
    rev = state.revision()
    if _wire_cache is None or _wire_cache[0] != rev:
        batches = {}
        for guide in garment.guides:
            pts = guide_wireframe(guide)
            batches[guide.id] = batch_for_shader(shader, "LINES", {"pos": pts})
        _wire_cache = (rev, batches)
    batches = _wire_cache[1]

    active = {
        p.placement.guide for p in _target_pieces(context, garment)
        if p.placement is not None and p.placement.guide is not None
    }
    scale = context.preferences.system.ui_scale
    viewport = gpu.state.viewport_get()[2:]

    prev_depth = gpu.state.depth_test_get()
    prev_mask = gpu.state.depth_mask_get()
    prev_blend = gpu.state.blend_get()
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    gpu.state.blend_set("ALPHA")
    try:
        shader.bind()
        shader.uniform_float("viewportSize", viewport)
        for is_active in (False, True):
            color = _GUIDE_ACTIVE_COLOR if is_active else _GUIDE_COLOR
            width = (2.5 if is_active else 1.0) * scale
            shader.uniform_float("color", color)
            shader.uniform_float("lineWidth", width)
            for guide in garment.guides:
                if (guide.id in active) == is_active:
                    batch = batches.get(guide.id)
                    if batch is not None:
                        transform = shape_object.manual_transform(root, guide.id)
                        if transform is None:
                            batch.draw(shader)
                        else:
                            with gpu.matrix.push_pop():
                                gpu.matrix.multiply_matrix(transform)
                                batch.draw(shader)
    finally:
        gpu.state.depth_test_set(prev_depth)
        gpu.state.depth_mask_set(prev_mask)
        gpu.state.blend_set(prev_blend)


# --- Panel --------------------------------------------------------------------


class DESIGNBLENDER_OT_apply_size(Operator):
    """Resize the pattern to match the garment's current even object scale"""

    bl_idname = "designblender.apply_size"
    bl_label = "Apply Size to Pattern"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from . import simulate
        return state.root(context) is not None and not simulate.running()

    def execute(self, context):
        from ..core.editing import EditError
        try:
            shape_object.apply_size(state.root(context))
        except (EditError, placement.PlacementError, meshing.MeshError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _forget_field_edit()
        state.garment(context)
        state.redraw(context)
        return {"FINISHED"}


def draw_size(layout, root):
    """Show unapplied size in both garment panels."""
    if root is None:
        return
    linear = np.array(root.matrix_world)[:3, :3]
    if (np.allclose(root.scale, 1, rtol=0, atol=1e-6)
            and np.allclose(linear.T @ linear, np.eye(3), rtol=0, atol=2e-5)):
        return
    box = layout.box()
    box.label(text="Pattern still has its old size")
    try:
        factor = shape_object.size_factor(root)
        box.label(text=f"Garment size: {factor * 100:g}%")
    except placement.PlacementError:
        sizes = np.linalg.norm(linear, axis=0) * 100
        box.label(text="Size: " + " / ".join(f"{v:g}%" for v in sizes))
        box.label(text="Make the three scale values equal")
        box.label(text="Parents must be unscaled")
    box.operator(DESIGNBLENDER_OT_apply_size.bl_idname)


def _placing_label(selected):
    names = ", ".join(p.name for p in selected[:2])
    more = f" (+{len(selected) - 2} more)" if len(selected) > 2 else ""
    return f"Selected pieces ({len(selected)}): {names}{more}"


class DESIGNBLENDER_OT_choose_placement_piece(Operator):
    bl_idname = "designblender.choose_placement_piece"
    bl_label = "Choose Piece"
    bl_description = "Clear whole-piece pattern selection and use the Placement piece list"
    bl_options = {"INTERNAL"}

    def execute(self, context):
        garment = state.garment(context)
        if garment is None:
            return {"CANCELLED"}
        state.selection.difference_update(p.id for p in garment.pieces)
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_OT_select_whole_garment(Operator):
    bl_idname = "designblender.select_whole_garment"
    bl_label = "Select Whole Garment"
    bl_description = "Select the garment parent for Blender's move, rotate and uniform scale"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        if context.mode != "OBJECT" or root is None:
            return False
        if context.view_layer.objects.get(root.name) != root:
            cls.poll_message_set("Include the garment collection in this view layer first")
            return False
        if root.hide_select:
            cls.poll_message_set("Allow selection of the garment in the Outliner first")
            return False
        # visible_get also excludes objects outside the current Local View.
        view = context.space_data
        local = view and view.type == "VIEW_3D" and view.local_view
        if (root.hide_viewport or root.hide_get(view_layer=context.view_layer)
                or (not local and not root.visible_get(view_layer=context.view_layer))):
            cls.poll_message_set("Show the garment and its collection in the Outliner first")
            return False

        def selectable(layer, allowed=True):
            allowed = allowed and not (layer.exclude or layer.hide_viewport or layer.collection.hide_viewport
                                      or layer.collection.hide_select)
            return allowed and (root.name in layer.collection.objects
                                or any(selectable(child, allowed) for child in layer.children))

        if not selectable(context.view_layer.layer_collection):
            cls.poll_message_set("Allow selection of the garment collection in the Outliner first")
            return False
        return True

    def execute(self, context):
        root = state.root(context)
        view = context.space_data if context.space_data and context.space_data.type == "VIEW_3D" else None
        if view and view.local_view:
            root.local_view_set(view, True)
        if not root.visible_get(viewport=view) or root.hide_select:
            self.report({"WARNING"}, "Make the garment root visible and selectable first")
            return {"CANCELLED"}
        for obj in context.selected_objects:
            obj.select_set(False)
        root.select_set(True)
        context.view_layer.objects.active = root
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_PT_placement(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Placement"
    bl_order = 20

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_placement
        garment = state.garment(context)
        if garment is None:
            layout.label(text="Create or choose a garment first")
            return

        from . import seam_view
        root = state.root(context)
        layout.operator(DESIGNBLENDER_OT_select_whole_garment.bl_idname)
        seam_view.labels(layout, context, f"Whole garment: {root.name}")
        active = context.view_layer.objects.active
        seam_view.labels(layout, context, f"Target: {active.name if active else 'None'}")
        seam_view.labels(layout, context, "G move · R rotate")
        seam_view.labels(layout, context, "Uniform S size")
        draw_size(layout, root)
        layout.label(text="Piece Placement")

        if not garment.pieces:
            layout.label(text="Add pieces in the Pattern Editor")
            return

        selected = [p for p in garment.pieces if p.id in state.selection]
        targets = _target_pieces(context, garment)
        col = layout.column(align=True)
        if selected:
            seam_view.labels(col, context, _placing_label(selected))
            col.operator(DESIGNBLENDER_OT_choose_placement_piece.bl_idname)
        else:
            col.label(text="Choose piece")
            col.prop(settings, "piece", text="")

        box = layout.box()
        box.operator(DESIGNBLENDER_OT_place_free.bl_idname, text="Place Free")
        box.operator("wm.tool_set_by_id", text="Place Piece").name = PlacePieceTool.bl_idname
        box.operator(DESIGNBLENDER_OT_place_on_sewn_lines.bl_idname, text="On Sewn Lines")
        box.operator(DESIGNBLENDER_OT_place_on_surface.bl_idname, text="On Sewn Surface…")

        row = layout.column(align=True) if seam_view.narrow(context) else layout.row(align=True)
        row.operator(DESIGNBLENDER_OT_reset_placement.bl_idname, icon="LOOP_BACK")
        row.operator(DESIGNBLENDER_OT_remove_placement.bl_idname, icon="X")

        if len(targets) == 1:
            piece = targets[0]
            if piece.placement is not None:
                col = layout.column(align=True)
                if piece.placement.guide is not None:
                    seam_view.labels(col, context, "Guide placement: edit in Human placement guides")
                else:
                    col.prop(settings, "location")
                    col.prop(settings, "rotation")
            else:
                layout.label(text="Not placed in 3D")
        else:
            layout.label(text="Select one piece to edit placement")

        header, body = layout.panel("designblender_human_guides", default_closed=True)
        seam_view.labels(header.column(align=True), context, "Human placement guides (optional)")
        if body is not None:
            body.operator(DESIGNBLENDER_OT_fit_guides.bl_idname, text="Create / Fit Human Guides", icon="OUTLINER_OB_ARMATURE")
            body.prop(settings, "facing")
            body.prop(settings, "show_guides")
            for guide in garment.guides:
                body.label(text=guide.name)
                row = body.row(align=True)
                for side in ("FRONT", "BACK"):
                    op = row.operator(DESIGNBLENDER_OT_place_on_guide.bl_idname, text=side.title())
                    op.guide_id, op.side = guide.id, side
            if len(targets) == 1 and targets[0].placement is not None:
                body.prop(settings, "guide")
                if targets[0].placement.guide is not None:
                    for field in ("around", "height", "tilt", "wrap", "distance"):
                        body.prop(settings, field)


# --- Registration -------------------------------------------------------------


_CLASSES = (
    PlacementSettings,
    DESIGNBLENDER_OT_choose_placement_piece,
    DESIGNBLENDER_OT_select_whole_garment,
    DESIGNBLENDER_OT_apply_size,
    DESIGNBLENDER_OT_placement_report,
    DESIGNBLENDER_OT_fit_guides,
    DESIGNBLENDER_OT_place_on_guide,
    DESIGNBLENDER_OT_place_on_sewn_lines,
    DESIGNBLENDER_OT_place_on_surface,
    DESIGNBLENDER_OT_reset_placement,
    DESIGNBLENDER_OT_place_free,
    DESIGNBLENDER_OT_remove_placement,
    DESIGNBLENDER_OT_place_piece_drag,
    DESIGNBLENDER_PT_placement,
)


def register():
    global _draw_handler
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_placement = PointerProperty(type=PlacementSettings)
    bpy.utils.register_tool(PlacePieceTool, separator=True)
    _draw_handler = SpaceView3D.draw_handler_add(_draw_guides, (), "WINDOW", "POST_VIEW")


def unregister():
    global _draw_handler, _wire_cache
    if _draw_handler is not None:
        SpaceView3D.draw_handler_remove(_draw_handler, "WINDOW")
        _draw_handler = None
    _wire_cache = None
    _forget_field_edit()
    bpy.utils.unregister_tool(PlacePieceTool)
    del bpy.types.Scene.designblender_placement
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
