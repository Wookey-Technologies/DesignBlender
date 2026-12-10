# SPDX-License-Identifier: Apache-2.0
"""Controls, 3D tool, panel and guide drawing for placing pieces on a body."""

import copy
import math

import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, SpaceView3D, WorkSpaceTool
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from ..core import body_guides, meshing, placement
from ..core.document import Guide, Placement
from . import body, shape_object, state, store

_DRAG_PIXELS = 4
_GUIDE_SEGMENTS = 32
_GUIDE_COLOR = (0.4, 0.75, 0.9, 0.5)
_GUIDE_ACTIVE_COLOR = (1.0, 0.65, 0.15, 0.95)
_NAVIGATION = {
    "MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELLEFTMOUSE", "WHEELRIGHTMOUSE",
    "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION",
}

_guide_items_cache = []
_piece_items_cache = []
_wire_cache = None  # (revision, {guide_id: batch})
_draw_handler = None


# --- Geometry and document helpers --------------------------------------------


def _matrix_to_quat(rot):
    """Convert a 3x3 right-handed rotation matrix to a unit (w, x, y, z) tuple."""
    q = Matrix(np.asarray(rot, dtype=float).tolist()).to_quaternion().normalized()
    return (float(q.w), float(q.x), float(q.y), float(q.z))


def guide_frame(guide, around, height):
    """World (origin, tangent_x, tangent_y, outward_normal) on `guide` at (around, height)."""
    slope = (guide.end_radius - guide.start_radius) / guide.length
    radius = guide.start_radius + slope * height
    inv_sec = 1.0 / math.hypot(1.0, slope)
    sin_b = slope * inv_sec
    cos_a, sin_a = math.cos(around), math.sin(around)
    t_x = np.array([-sin_a, cos_a, 0.0])
    t_y = np.array([sin_b * cos_a, sin_b * sin_a, inv_sec])
    normal = np.array([inv_sec * cos_a, inv_sec * sin_a, -sin_b])
    rot = placement.rotation_matrix(guide.rotation)
    local_origin = np.array([radius * cos_a, radius * sin_a, height])
    return rot @ local_origin + guide.location, rot @ t_x, rot @ t_y, rot @ normal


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
        if guide is not None:
            guide.location = tuple(float(v) for v in location)
            guide.rotation = tuple(float(v) for v in rotation)
            guide.length = float(length)
            guide.start_radius = float(start_radius)
            guide.end_radius = float(end_radius)
            updated_ids.add(guide.id)
            kept.append(guide)
        else:
            kept.append(Guide(
                id=garment.new_id("guide"),
                name=name,
                location=tuple(float(v) for v in location),
                rotation=tuple(float(v) for v in rotation),
                length=float(length),
                start_radius=float(start_radius),
                end_radius=float(end_radius),
            ))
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
    target_dir = np.array([0.0, target_y, 0.0])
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
    """Return (origin, unit_normal) of the body's X = 0 mirror plane in world space."""
    if body_obj is None:
        return np.zeros(3), np.array([1.0, 0.0, 0.0])
    mat = np.array(body_obj.matrix_world, dtype=float)
    origin = mat[:3, 3]
    normal = mat[:3, 0]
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


def mirror_placement(garment, piece, plane_origin, plane_normal):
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
        loc_b = mirror_dir @ (np.asarray(place.location, dtype=float) - origin) + origin
        rot_b = mirror_dir @ rot_p @ np.diag([-1.0, 1.0, 1.0])
        partner.placement = Placement(
            guide=None,
            location=tuple(float(v) for v in loc_b),
            rotation=_matrix_to_quat(rot_b),
        )
        return partner.id

    guide_a = next((g for g in garment.guides if g.id == place.guide), None)
    if guide_a is None:
        return None
    guide_b = _mirror_guide(garment, guide_a, origin, mirror_dir)
    rot_a = placement.rotation_matrix(guide_a.rotation)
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
        rotation=_matrix_to_quat(mirror_dir @ rot_p @ mirror_dir),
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


def _barycentric(point, v0, v1, v2):
    """Barycentric weights of `point` on triangle (v0, v1, v2)."""
    e0 = v1 - v0
    e1 = v2 - v0
    ep = point - v0
    d00 = e0.dot(e0)
    d01 = e0.dot(e1)
    d11 = e1.dot(e1)
    d20 = ep.dot(e0)
    d21 = ep.dot(e1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-18:
        return (1.0, 0.0, 0.0)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    return (1.0 - v - w, v, w)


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
        body_mesh = body.read(context, target)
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


def _sync_and_save(context, root, garment, reset=(), in_place=False):
    """Rebuild affected pieces in 3D, then save the document."""
    reset_set = set(reset)
    obj = shape_object.find(root)
    if in_place and obj is not None and reset_set and reset_set <= shape_object.piece_ids(root):
        shape = shape_object.read(obj)
        positions = shape.positions.copy()
        for pid in reset_set:
            idx = shape.pieces.index(pid)
            own = shape.vertex_piece == idx
            positions[own] = placement.positions(garment, garment.piece(pid), shape.rest[own])
        store.save(root, garment)
        shape_object.move(obj, positions)
        state.garment(context)
        state.redraw(context)
        return
    mesh, positions, _ = shape_object.starting_shape(root, garment, reset=reset)
    store.save(root, garment)
    if mesh.pieces:
        shape_object.show(root, mesh, positions)
    else:
        shape_object.clear(root)
    state.garment(context)
    state.redraw(context)


def _edit_single_placement(context, mutate, in_place=True):
    """Apply `mutate(garment, piece)` to the one targeted piece and refresh 3D."""
    root = state.root(context)
    if root is None:
        return
    garment = store.load(root)
    targets = _target_pieces(context, garment)
    if len(targets) != 1:
        return
    piece = targets[0]
    if piece.placement is None:
        return
    try:
        mutate(garment, piece)
        affected = [piece.id]
        plane_origin, plane_normal = mirror_plane(context.scene.designblender.body)
        partner_id = mirror_placement(garment, piece, plane_origin, plane_normal)
        if partner_id is not None:
            affected.append(partner_id)
        _sync_and_save(context, root, garment, reset=affected, in_place=in_place)
    except (placement.PlacementError, meshing.MeshError, body.BodyError) as error:
        _report_error(str(error))


# --- Property callbacks -------------------------------------------------------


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
                piece.placement = Placement(
                    guide=None,
                    location=tuple(float(v) for v in loc_flat),
                    rotation=_matrix_to_quat(rot_flat),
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
        rot_new = placement.rotation_matrix(new_guide.rotation)
        local_dir = rot_new.T @ target_dir
        if math.hypot(float(local_dir[0]), float(local_dir[1])) > 1e-9:
            around = math.atan2(float(local_dir[1]), float(local_dir[0]))
        else:
            around = 0.0
        height = 0.5 * new_guide.length
        tilt = math.pi if rot_new[2, 2] < -1e-6 else 0.0
        piece.placement = Placement(
            guide=new_guide.id,
            around=around,
            height=height,
            tilt=tilt,
            wrap=wrap,
            location=location_at_distance(new_guide, around, height, dist),
            rotation=(1.0, 0.0, 0.0, 0.0),
        )

    _edit_single_placement(context, mutate)


def _get_around(self):
    _, piece = _single_piece(bpy.context)
    return piece.placement.around if piece and piece.placement else 0.0


def _set_around(self, value):
    def mutate(garment, piece):
        guide = next((g for g in garment.guides if g.id == piece.placement.guide), None)
        if guide is None:
            raise placement.PlacementError(f"{piece.name} is not placed on a guide")
        dist = distance_out(guide, piece.placement)
        piece.placement.around = float(value)
        piece.placement.location = location_at_distance(
            guide, piece.placement.around, piece.placement.height, dist)

    _edit_single_placement(bpy.context, mutate)


def _get_height(self):
    _, piece = _single_piece(bpy.context)
    return piece.placement.height if piece and piece.placement else 0.0


def _set_height(self, value):
    def mutate(garment, piece):
        guide = next((g for g in garment.guides if g.id == piece.placement.guide), None)
        if guide is None:
            raise placement.PlacementError(f"{piece.name} is not placed on a guide")
        dist = distance_out(guide, piece.placement)
        piece.placement.height = float(value)
        piece.placement.location = location_at_distance(
            guide, piece.placement.around, piece.placement.height, dist)

    _edit_single_placement(bpy.context, mutate)


def _get_tilt(self):
    _, piece = _single_piece(bpy.context)
    return piece.placement.tilt if piece and piece.placement else 0.0


def _set_tilt(self, value):
    def mutate(garment, piece):
        piece.placement.tilt = float(value)

    _edit_single_placement(bpy.context, mutate)


def _get_wrap(self):
    _, piece = _single_piece(bpy.context)
    return piece.placement.wrap if piece and piece.placement else 1.0


def _set_wrap(self, value):
    def mutate(garment, piece):
        piece.placement.wrap = min(max(float(value), 0.0), 1.0)

    _edit_single_placement(bpy.context, mutate)


def _get_distance(self):
    garment, piece = _single_piece(bpy.context)
    if piece is None or piece.placement is None or piece.placement.guide is None:
        return 0.0
    guide = next((g for g in garment.guides if g.id == piece.placement.guide), None)
    return distance_out(guide, piece.placement) if guide is not None else 0.0


def _set_distance(self, value):
    def mutate(garment, piece):
        guide = next((g for g in garment.guides if g.id == piece.placement.guide), None)
        if guide is None:
            raise placement.PlacementError(f"{piece.name} is not placed on a guide")
        piece.placement.location = location_at_distance(
            guide, piece.placement.around, piece.placement.height, float(value))

    _edit_single_placement(bpy.context, mutate)


class PlacementSettings(PropertyGroup):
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
        update=_redraw_update,
    )
    guide: EnumProperty(
        name="Guide",
        description="Guide the piece is placed on",
        items=_guide_items,
        get=_get_guide,
        set=_set_guide,
    )
    around: FloatProperty(
        name="Around",
        description="Angle around the guide",
        subtype="ANGLE",
        unit="ROTATION",
        step=100,
        get=_get_around,
        set=_set_around,
    )
    height: FloatProperty(
        name="Height",
        description="Position along the guide",
        subtype="DISTANCE",
        unit="LENGTH",
        step=1,
        precision=3,
        get=_get_height,
        set=_set_height,
    )
    tilt: FloatProperty(
        name="Tilt",
        description="Turn of the piece on the guide",
        subtype="ANGLE",
        unit="ROTATION",
        step=100,
        get=_get_tilt,
        set=_set_tilt,
    )
    wrap: FloatProperty(
        name="Wrap",
        description="How closely the piece bends around the guide (0 flat, 1 full)",
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        subtype="FACTOR",
        precision=2,
        get=_get_wrap,
        set=_set_wrap,
    )
    distance: FloatProperty(
        name="Distance",
        description="Distance outward from the guide surface",
        subtype="DISTANCE",
        unit="LENGTH",
        step=0.5,
        precision=3,
        get=_get_distance,
        set=_set_distance,
    )


# --- Operators ----------------------------------------------------------------


class DESIGNBLENDER_OT_placement_report(Operator):
    """Report a placement error from a property change"""

    bl_idname = "designblender._placement_report"
    bl_label = "Placement Report"
    bl_options = {"INTERNAL"}

    message: StringProperty()

    def execute(self, context):
        self.report({"ERROR"}, self.message)
        return {"CANCELLED"}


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
            body_mesh = body.read(context, target)
            fitted = body_guides.fit(body_mesh.positions, body_mesh.triangles)
            facing_sign = body.facing(body_mesh.positions, body_mesh.triangles)
            affected = fit_guides(garment, fitted)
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
                partner_id = mirror_placement(garment, piece, plane_origin, plane_normal)
                if partner_id is not None:
                    affected.append(partner_id)
                    done.add(partner_id)
            _sync_and_save(context, root, garment, reset=affected)
        except (body.BodyError, placement.PlacementError, meshing.MeshError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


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
        try:
            mesh, positions, _ = shape_object.starting_shape(root, garment, reset=reset_ids)
            if mesh.pieces:
                shape_object.show(root, mesh, positions)
            else:
                shape_object.clear(root)
            state.redraw(context)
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
    point = ray_to_guide_point(origin, direction, guide, distance, fallback_height)
    return placement.closest_on_guide(guide, point)


class DESIGNBLENDER_OT_place_piece_drag(Operator):
    """Drag a piece to slide it over its guide; hold Shift to turn it"""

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
        obj = shape_object.find(root)
        if obj is None:
            return {"CANCELLED"}

        coord = (event.mouse_x - context.region.x, event.mouse_y - context.region.y)
        ray_origin = region_2d_to_origin_3d(context.region, context.region_data, coord)
        ray_dir = region_2d_to_vector_3d(context.region, context.region_data, coord)
        inv = obj.matrix_world.inverted()
        local_origin = inv @ ray_origin
        local_dir = (inv.to_3x3() @ ray_dir).normalized()
        hit, location, _, face_index = obj.ray_cast(local_origin, local_dir)
        if not hit:
            return {"CANCELLED"}

        poly = obj.data.polygons[face_index]
        v0, v1, v2 = (obj.data.vertices[i].co for i in poly.vertices)
        weights = _barycentric(location, v0, v1, v2)
        piece_id, _ = shape_object.pattern_point(obj, face_index, weights)

        state.selection.clear()
        state.selection.add(piece_id)
        state.redraw(context)

        garment = store.load(root)
        piece = garment.piece(piece_id)
        if piece.placement is None or piece.placement.guide is None:
            self.report({"WARNING"}, f"{piece.name} is not placed on a guide")
            return {"CANCELLED"}
        guide = next((g for g in garment.guides if g.id == piece.placement.guide), None)
        if guide is None:
            self.report({"ERROR"}, f"{piece.name} is placed on missing guide {piece.placement.guide}")
            return {"CANCELLED"}

        self.root_name = root.name
        self.obj_name = obj.name
        self.piece_id = piece_id
        self.guide = guide
        self.base_garment = garment
        self.orig_shape = shape_object.read(obj)
        self.distance = distance_out(guide, piece.placement)
        self.plane_origin, self.plane_normal = mirror_plane(context.scene.designblender.body)

        self.pressed_at = (event.mouse_x, event.mouse_y)
        self.dragged = False
        self.turning = event.shift
        self.anchor_around = piece.placement.around
        self.anchor_height = piece.placement.height
        self.anchor_tilt = piece.placement.tilt
        self.anchor_x = event.mouse_x
        self.start_guide = _pointer_on_guide(context, event, guide, self.distance, self.anchor_height)
        self.last_garment = None
        self.last_positions = None
        self.last_partner = None

        context.workspace.status_text_set("Drag: slide over guide    Shift: turn piece    Esc: cancel")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _restore(self, context):
        obj = bpy.data.objects.get(self.obj_name)
        if obj is not None:
            shape_object.move(obj, self.orig_shape.positions)
        state.set_preview(None)
        context.workspace.status_text_set(None)
        state.redraw(context)

    def cancel(self, context):
        self._restore(context)

    def modal(self, context, event):
        if event.type in _NAVIGATION or event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}
        if event.value == "PRESS" and event.type in {"ESC", "RIGHTMOUSE"}:
            self._restore(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            context.workspace.status_text_set(None)
            state.set_preview(None)
            if not self.dragged or self.last_garment is None:
                self._restore(context)
                return {"CANCELLED"}
            root = bpy.data.objects.get(self.root_name)
            if root is None:
                return {"CANCELLED"}
            try:
                if self.last_partner is not None and self.last_partner not in self.orig_shape.pieces:
                    _sync_and_save(context, root, self.last_garment,
                                   reset=(self.piece_id, self.last_partner))
                else:
                    store.save(root, self.last_garment)
                    obj = bpy.data.objects.get(self.obj_name)
                    if obj is not None:
                        shape_object.move(obj, self.last_positions)
                    state.garment(context)
                    state.redraw(context)
            except (placement.PlacementError, meshing.MeshError) as error:
                self._restore(context)
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            return {"FINISHED"}

        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFT_SHIFT", "RIGHT_SHIFT"}:
            moved = max(abs(event.mouse_x - self.pressed_at[0]), abs(event.mouse_y - self.pressed_at[1]))
            if moved > _DRAG_PIXELS * context.preferences.system.ui_scale:
                self.dragged = True
            if event.shift != self.turning:
                self.turning = event.shift
                if self.last_garment is not None:
                    cur = self.last_garment.piece(self.piece_id).placement
                    self.anchor_around, self.anchor_height, self.anchor_tilt = (
                        cur.around, cur.height, cur.tilt
                    )
                self.anchor_x = event.mouse_x
                self.start_guide = _pointer_on_guide(
                    context, event, self.guide, self.distance, self.anchor_height)
            if self.dragged:
                self._update(context, event)
        return {"RUNNING_MODAL"}

    def _update(self, context, event):
        garment = copy.deepcopy(self.base_garment)
        piece = garment.piece(self.piece_id)
        if self.turning:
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
        piece.placement.location = location_at_distance(
            self.guide, piece.placement.around, piece.placement.height, self.distance)
        partner_id = mirror_placement(garment, piece, self.plane_origin, self.plane_normal)

        positions = self.orig_shape.positions.copy()
        try:
            for pid in (self.piece_id, partner_id):
                if pid is not None and pid in self.orig_shape.pieces:
                    idx = self.orig_shape.pieces.index(pid)
                    own = self.orig_shape.vertex_piece == idx
                    positions[own] = placement.positions(garment, garment.piece(pid), self.orig_shape.rest[own])
            if partner_id is not None and partner_id not in self.orig_shape.pieces:
                placement.positions(garment, garment.piece(partner_id), np.array([[0.0, 0.0]]))
        except placement.PlacementError:
            return

        self.last_garment = garment
        self.last_positions = positions
        self.last_partner = partner_id
        state.set_preview(garment)
        obj = bpy.data.objects.get(self.obj_name)
        if obj is not None:
            shape_object.move(obj, positions)
        state.redraw(context)


class PlacePieceTool(WorkSpaceTool):
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_idname = "designblender.place_piece_tool"
    bl_label = "Place Piece"
    bl_description = "Drag a piece to slide it over its guide; hold Shift to turn it"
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
                        batch.draw(shader)
    finally:
        gpu.state.depth_test_set(prev_depth)
        gpu.state.depth_mask_set(prev_mask)
        gpu.state.blend_set(prev_blend)


# --- Panel --------------------------------------------------------------------


class DESIGNBLENDER_PT_placement(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Placement"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_placement
        garment = state.garment(context)
        if garment is None:
            layout.label(text="Create or choose a garment first")
            return

        layout.operator(DESIGNBLENDER_OT_fit_guides.bl_idname, icon="OUTLINER_OB_ARMATURE")
        layout.prop(settings, "facing")
        layout.prop(settings, "show_guides")

        if not garment.pieces:
            layout.label(text="Add pieces in the Pattern Editor")
            return

        selected = [p for p in garment.pieces if p.id in state.selection]
        targets = _target_pieces(context, garment)
        if selected:
            label = f"Piece: {selected[0].name}" if len(selected) == 1 else f"{len(selected)} pieces selected"
            layout.label(text=label)
        else:
            layout.prop(settings, "piece")

        box = layout.box()
        box.label(text="Place")
        if not garment.guides:
            box.label(text="Fit guides to a body first")
        else:
            for guide in garment.guides:
                row = box.row(align=True)
                row.label(text=guide.name)
                front = row.operator(DESIGNBLENDER_OT_place_on_guide.bl_idname, text="Front")
                front.guide_id = guide.id
                front.side = "FRONT"
                back = row.operator(DESIGNBLENDER_OT_place_on_guide.bl_idname, text="Back")
                back.guide_id = guide.id
                back.side = "BACK"

        row = layout.row(align=True)
        row.operator(DESIGNBLENDER_OT_reset_placement.bl_idname, icon="LOOP_BACK")
        row.operator(DESIGNBLENDER_OT_remove_placement.bl_idname, icon="X")

        if len(targets) == 1:
            piece = targets[0]
            if piece.placement is not None:
                col = layout.column(align=True)
                col.prop(settings, "guide")
                sub = col.column(align=True)
                sub.enabled = piece.placement.guide is not None
                sub.prop(settings, "around")
                sub.prop(settings, "height")
                sub.prop(settings, "tilt")
                sub.prop(settings, "wrap")
                sub.prop(settings, "distance")
            else:
                layout.label(text="Not placed in 3D")
        else:
            layout.label(text="Select one piece to edit placement")


# --- Registration -------------------------------------------------------------


_CLASSES = (
    PlacementSettings,
    DESIGNBLENDER_OT_placement_report,
    DESIGNBLENDER_OT_fit_guides,
    DESIGNBLENDER_OT_place_on_guide,
    DESIGNBLENDER_OT_reset_placement,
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
    bpy.utils.unregister_tool(PlacePieceTool)
    del bpy.types.Scene.designblender_placement
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
