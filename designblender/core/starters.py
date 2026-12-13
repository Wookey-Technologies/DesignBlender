# SPDX-License-Identifier: Apache-2.0
"""Drafting, cross-section measurement and placement for starter garments.

Pure geometry and document code (numpy only, no bpy). All measurements are in
meters and radians. Free placements use a right-handed garment frame with +Z
along the body part or upward axis and +Y toward the front.
"""

from __future__ import annotations

import copy
import math
import inspect
from dataclasses import dataclass

import numpy as np

from . import body_guides, cloth_scale, curves, document, editing, fabrics, mirroring, picking, placement, polylines, sewing, symmetry
from .document import Edge, Garment, Layout, Notch, Pair, Piece, Placement, Span, piece_edges
from .editing import EditError, _vec, edge_curve

# Append new kinds: Blender saves the enum number in older files.
STARTER_KINDS = (
    ("tube", "Tube", "2 to 6 panel straight or tapered sleeve, neck, leg or tail"),
    ("scarf", "Scarf", "Looped neck scarf with hanging front ends"),
    ("poncho", "Poncho", "Square or round poncho with a smooth neck opening"),
    ("cape", "Cape", "Flared shoulder cape with a clasped neckline"),
    ("skirt", "Skirt", "Flared skirt with a fitted waistband"),
    ("sleeveless_top", "Sleeveless Top", "Shaped front and back top with curved neckline and armholes"),
    ("tshirt", "T-shirt", "Top with matched two-piece sleeves"),
    ("trousers", "Trousers", "Four-panel trousers with curved rise and matched leg seams"),
    ("hooded_jacket", "Hooded Jacket", "Zipped jacket with a three-panel hood, sleeves, cuffs and a hem band"),
    ("shirt", "Shirt", "Button-front shirt with a folded collar, yoke, long sleeves and cuffs"),
)
STARTER_IDS = tuple(item[0] for item in STARTER_KINDS)
AROUND_BODY_KINDS = ("tube", "scarf", "skirt")
HUMAN_GUIDE_KINDS = ("sleeveless_top", "tshirt", "trousers", "poncho", "cape", "hooded_jacket", "shirt")

_SMALL = 0.15  # m, a garment whose longest measurement is below this is drafted large and shrunk
_NOT_LENGTHS = ("panels", "style", "flare", "sweep", "pockets", "arm_lift", "shaping", "forearm_slope")
_HUMAN_HEIGHT = 1.70  # reference height in meters for proportional defaults


class StarterError(EditError):
    """A starter cannot be drafted or measured. The message is plain text for the user."""


MANUAL_PLACEMENT = ("For this body or pose, try Manual at Cursor. Use Select Whole Garment before G/R/S, "
                    "then Place Piece and pins.")


@dataclass
class CrossSection:
    """Closed loop through a clicked point and the local direction to follow."""

    point: np.ndarray      # (3,) snapped point on the surface
    center: np.ndarray     # (3,) arc-length centroid of the loop
    direction: np.ndarray  # (3,) unit axis, which can be oblique to the loop at a joint
    girth: float           # loop perimeter in meters
    radius: float          # equivalent circular radius, girth / (2 * pi)
    max_radius: float      # furthest loop distance from center
    loop: np.ndarray       # (k, 3) ordered loop points
    radial: np.ndarray     # (3,) from the axis toward the click

    @property
    def drag_threshold(self):
        """A shorter drag is a click with an unsteady hand."""
        return max(0.15 * self.radius, min(0.01, 0.3 * self.radius))


# --- Validation and geometry helpers ------------------------------------------


def _check_positive(value, label, minimum=1e-4):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise StarterError(f"{label} must be a finite number")
    value = float(value)
    if value < minimum:
        raise StarterError(f"{label} must be positive")
    return value


def _check_nonnegative(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise StarterError(f"{label} must be a finite number")
    value = float(value)
    if value < 0.0:
        raise StarterError(f"{label} must not be negative")
    return value


def _unit(vec):
    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise StarterError("Direction vector has no length")
    return arr / norm


def _frame_quat(x_axis, y_axis, z_axis):
    """Quaternion whose columns are the given right-handed unit basis."""
    return body_guides.matrix_to_quat(np.column_stack([x_axis, y_axis, z_axis]))


def _panel_placement(origin, x_axis, y_axis, z_axis):
    """Free placement from a panel's 3D origin and right-handed basis."""
    return Placement(
        guide=None,
        location=tuple(float(v) for v in origin),
        rotation=_frame_quat(x_axis, y_axis, z_axis),
    )


def _cubic_from_tangents(p0, t0, len0, p1, t1, len1):
    """Cubic Bezier from p0 to p1 with departure tangent t0 and arrival tangent t1."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    t0 = _unit(t0)
    t1 = _unit(t1)
    return np.array([p0, p0 + t0 * len0, p1 - t1 * len1, p1], dtype=float)


def _arc_curves(center, radius, start_angle, end_angle, max_step=math.pi / 2):
    """Smooth cubic Bezier arc(s) around center from start_angle to end_angle."""
    sweep = end_angle - start_angle
    if abs(sweep) < 1e-9:
        return []
    count = max(1, math.ceil(abs(sweep) / max_step))
    c = np.asarray(center, dtype=float)
    result = []
    for i in range(count):
        a0 = start_angle + sweep * i / count
        a1 = start_angle + sweep * (i + 1) / count
        k = (4.0 / 3.0) * math.tan((a1 - a0) / 4.0) * radius
        p0 = c + radius * np.array([math.cos(a0), math.sin(a0)])
        p1 = c + radius * np.array([math.cos(a1), math.sin(a1)])
        t0 = np.array([-math.sin(a0), math.cos(a0)])
        t1 = np.array([-math.sin(a1), math.cos(a1)])
        result.append(np.array([p0, p0 + k * t0, p1 - k * t1, p1], dtype=float))
    return result


def _outline_self_intersects(outline_curves):
    """Check whether a closed loop of curves touches or crosses itself."""
    parts = []
    groups = []
    for idx, c in enumerate(outline_curves):
        size = float(curves.length(c))
        if size < editing.MIN_LENGTH:
            return True
        pts = curves.flatten(c, max(size * 1e-3, 1e-5))
        parts.append(pts[:-1])
        groups.append(np.full(len(pts) - 1, idx, dtype=int))
    poly = np.vstack(parts)
    if len(poly) < 3:
        return True
    area = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
    if abs(area) <= 1e-10:
        return True
    return polylines.self_intersects(poly, closed=True, groups=np.concatenate(groups))


def _build_piece(garment, name, outline_curves, notches=(), symmetric=False, center_x=False, keep_origin=False):
    """Add one piece from local-frame curves, normally centered for placement."""
    if _outline_self_intersects(outline_curves):
        raise StarterError(f"{name}: measurements make the outline cross itself")
    boxes = [curves.bounds(c) for c in outline_curves]
    low = np.min([b[0] for b in boxes], axis=0)
    high = np.max([b[1] for b in boxes], axis=0)
    if (high - low).min() < editing.MIN_LENGTH:
        raise StarterError(f"{name}: piece is too narrow")
    cx = 0.0 if (symmetric or center_x) else 0.5 * (low[0] + high[0])
    cy = 0.5 * (low[1] + high[1])
    shift = np.zeros(2) if keep_origin else np.array([cx, cy], dtype=float)
    shifted = [c - shift for c in outline_curves]
    ids = [garment.new_id("point") for _ in shifted]
    points = {pid: _vec(c[0]) for pid, c in zip(ids, shifted)}
    outline = []
    for i, c in enumerate(shifted):
        edge = Edge(garment.new_id("edge"), ids[i], ids[(i + 1) % len(ids)])
        editing._set_handles(edge, c)
        outline.append(edge)
    piece = Piece(garment.new_id("piece"), name, points, outline, layout=Layout((0.0, 0.0)))
    for edge_idx, frac in notches:
        piece.notches.append(Notch(garment.new_id("notch"), outline[edge_idx].id, float(frac)))
    garment.pieces.append(piece)
    if symmetric:
        symmetry.make_symmetric(garment, piece.id)
    return piece, shift


def _patch_pocket(garment, front, top_center, width, *, tilt=0.0):
    """Sew a patch with clipped lower corners, leaving the hemmed mouth free."""
    from . import lines, stitches

    width = float(width)
    x, top = top_center
    a, b = x - width / 2, x + width / 2
    bottom, clip = top - 1.1 * width, 0.14 * width
    corners = np.array([(a, top), (a, bottom + clip), (a + clip, bottom),
                        (b - clip, bottom), (b, bottom + clip), (b, top)])
    if tilt:
        corners = (corners - top_center) @ editing._rotation(tilt).T + top_center
    try:
        lines.add_line(garment, front.id, editing.to_table(front, corners))
    except EditError as error:
        raise StarterError("There is no room for a pocket on the front. Increase the width or length") from error
    # Keep the front's origin so the two pieces bend together on a guide
    # and still line up when Save as Starter flattens their placements.
    outline = np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)
    pocket, _ = _build_piece(garment, "Left Pocket", outline, keep_origin=True)
    pocket.layer = front.layer + 1
    sewn = [e.id for e in pocket.outline[:-1]]
    sewing.add_seam(garment, [Span(edge) for edge in sewn], [Span(e.id) for e in front.lines[-1].edges])
    thread = dict(color=(0.64, 0.72, 0.80), thickness=0.003 * width, length=0.02 * width, gap=0.007 * width)
    stitches.add_stitch(garment, sewn, "Pocket Edge", offset=0.02 * width, **thread)
    stitches.add_stitch(garment, [pocket.outline[-1].id], "Pocket Hem", offset=0.07 * width, **thread)
    return pocket


def _place_pockets(garment, pieces):
    """Wrap each patch just outside its front panel."""
    for side in ("Left", "Right"):
        pocket = pieces.get(f"{side} Pocket")
        if pocket is None:
            continue
        front = pieces[f"{side} Front"].placement
        guide = next(g for g in garment.guides if g.id == front.guide)
        normal = placement.guide_frame(guide, front.around, front.height)[3]
        gap = max(0.003 * cloth_scale.pattern_unit(garment.pieces), 0.15 * garment.particle_distance)
        pocket.placement = copy.copy(front)
        pocket.placement.location = tuple(map(float, front.location + gap * normal))


def _edge_lengths(piece):
    return [curves.length(edge_curve(piece, e)) for e in piece.outline]


def _set_garment_defaults(garment, preset="Cotton Poplin", color=None):
    """Assign a sensible fabric preset and scale-appropriate particle distance."""
    fabrics.apply_preset(garment, garment.default_fabric, preset)
    if color is not None:
        fabrics.set_fabric(garment, garment.default_fabric, color=color)
    spans = []
    total_area = 0.0
    for piece in garment.pieces:
        lo, hi = picking.piece_bounds(piece)
        ext = hi - lo
        spans.append(float(np.max(ext)))
        total_area += float(ext[0] * ext[1])
    typical = float(max(spans)) if spans else 0.5
    # Target ~1000-1800 vertices regardless of scale or panel count so every starter simulates smoothly.
    spacing = min(max(max(typical / 30.0, math.sqrt(max(total_area, 1e-8)) / 36.0), 0.002), 0.25)
    garment.particle_distance = round(spacing, 4)


def _arrange_layout(garment, rows=None):
    """Place pieces cleanly on the 2D pattern table without overlap."""
    if not garment.pieces:
        return
    if rows is None:
        rows = [garment.pieces]
    boxes = {}
    widths = []
    for piece in garment.pieces:
        lo, hi = picking.piece_bounds(piece)
        boxes[piece.id] = (lo, hi)
        widths.append(float(hi[0] - lo[0]))
    gap = max(0.03, 0.14 * float(np.median(widths)))
    y_cursor = 0.0
    for row in rows:
        if not row:
            continue
        row_h = max(float(boxes[p.id][1][1] - boxes[p.id][0][1]) for p in row)
        x_cursor = 0.0
        for piece in row:
            lo, hi = boxes[piece.id]
            pw = float(hi[0] - lo[0])
            cx = x_cursor - float(lo[0])
            cy = y_cursor - float(hi[1])
            piece.layout = Layout((cx + piece.layout.position[0], cy + piece.layout.position[1]), 0.0)
            x_cursor += pw + gap
        y_cursor -= row_h + gap * 1.4


def _bisect_scalar(func, target, lo, hi, steps=28):
    """Find x in [lo, hi] where monotone func(x) ~= target."""
    flo, fhi = func(lo), func(hi)
    increasing = fhi >= flo
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        fmid = func(mid)
        if abs(fmid - target) <= 1e-6 * max(1.0, abs(target)):
            return mid
        if (fmid < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --- Cross-section finder ("Around Body Part") --------------------------------


_BLOCK_SIZE = 64


@dataclass
class CrossSectionMesh:
    """Welded mesh with Morton-ordered triangle blocks for fast repeated slicing."""

    verts: np.ndarray        # (nv, 3) welded vertices
    tris: np.ndarray         # (nt, 3) spatially sorted valid triangles
    scale: float             # bounding-box diagonal
    block_size: int          # triangles per full block
    full_blocks: int         # number of full blocks
    tris_blocks: np.ndarray  # (full_blocks, block_size, 3) view of full blocks
    blk_min: np.ndarray      # (nb, 3) block AABB mins
    blk_max: np.ndarray      # (nb, 3) block AABB maxs
    blk_center: np.ndarray   # (nb, 3) block AABB centers
    blk_half: np.ndarray     # (nb, 3) block AABB half-extents

    def find_cross_section(self, point, surface_normal=None):
        return find_cross_section(self, None, point, surface_normal=surface_normal)

    def cross_section_at_offset(self, section, offset):
        return cross_section_at_offset(self, None, section, offset)


def _weld_mesh(vertices, triangles):
    """Weld coincident vertices and discard degenerate triangles."""
    verts = np.asarray(vertices, dtype=float)
    tris = np.asarray(triangles, dtype=int)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3:
        raise StarterError("Body mesh has no usable geometry")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) < 1:
        raise StarterError("Body mesh has no triangles")
    # Loose vertices must not set the weld tolerance or minimum ring size.
    used = np.zeros(len(verts), dtype=bool)
    used[tris] = True
    if not used.all():
        verts = verts[used]
        tris = (used.cumsum() - 1)[tris]
    if not np.isfinite(verts).all():
        raise StarterError("Body mesh has invalid coordinates")
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    scale = float(np.linalg.norm(hi - lo))
    if scale <= 1e-9:
        raise StarterError("Body mesh has no size")
    tol = max(1e-6 * scale, 1e-9)
    keys = np.round(verts / tol).astype(np.int64)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    w_verts = verts[first]
    w_tris = inv[tris]
    valid = (w_tris[:, 0] != w_tris[:, 1]) & (w_tris[:, 1] != w_tris[:, 2]) & (w_tris[:, 2] != w_tris[:, 0])
    w_tris = w_tris[valid]
    if len(w_tris) == 0:
        raise StarterError("Body mesh has no usable triangles")
    return w_verts, w_tris, scale


def _morton_order(points):
    """Sort 3D points along a 10-bit Morton Z-order curve for spatial locality."""
    lo = points.min(axis=0)
    span = np.maximum(points.max(axis=0) - lo, 1e-12)
    q = np.clip(((points - lo) / span) * 1023.0, 0.0, 1023.0).astype(np.uint32)

    def _expand(v):
        v = (v | (v << 16)) & np.uint32(0x030000FF)
        v = (v | (v << 8)) & np.uint32(0x0300F00F)
        v = (v | (v << 4)) & np.uint32(0x030C30C3)
        v = (v | (v << 2)) & np.uint32(0x09249249)
        return v

    codes = _expand(q[:, 0]) | (_expand(q[:, 1]) << np.uint32(1)) | (_expand(q[:, 2]) << np.uint32(2))
    return np.argsort(codes, kind="mergesort")


def prepare_cross_section_mesh(vertices, triangles, block_size=_BLOCK_SIZE):
    """Weld and spatially block a mesh once so repeated cross-section queries stay fast."""
    if isinstance(vertices, CrossSectionMesh):
        return vertices
    w_verts, w_tris, scale = _weld_mesh(vertices, triangles)
    p0, p1, p2 = w_verts[w_tris[:, 0]], w_verts[w_tris[:, 1]], w_verts[w_tris[:, 2]]
    centers = (p0 + p1 + p2) * (1.0 / 3.0)
    order = _morton_order(centers)
    w_tris = np.ascontiguousarray(w_tris[order])
    p0, p1, p2 = p0[order], p1[order], p2[order]
    t_min = np.minimum(np.minimum(p0, p1), p2)
    t_max = np.maximum(np.maximum(p0, p1), p2)

    nt = len(w_tris)
    b = max(int(block_size), 8)
    starts = np.arange(0, nt, b, dtype=int)
    blk_min = np.minimum.reduceat(t_min, starts, axis=0)
    blk_max = np.maximum.reduceat(t_max, starts, axis=0)
    full_blocks = nt // b
    tris_blocks = w_tris[: full_blocks * b].reshape(full_blocks, b, 3)
    return CrossSectionMesh(
        verts=w_verts,
        tris=w_tris,
        scale=scale,
        block_size=b,
        full_blocks=full_blocks,
        tris_blocks=tris_blocks,
        blk_min=blk_min,
        blk_max=blk_max,
        blk_center=0.5 * (blk_min + blk_max),
        blk_half=0.5 * (blk_max - blk_min),
    )


def _block_triangles(mesh, block_indices):
    """Extract all triangles belonging to `block_indices` without Python loops."""
    if len(block_indices) == 0:
        return np.empty((0, 3), dtype=int)
    full = block_indices[block_indices < mesh.full_blocks]
    has_tail = len(block_indices) > len(full)
    if len(full) and not has_tail:
        return mesh.tris_blocks[full].reshape(-1, 3)
    if not len(full):
        return mesh.tris[mesh.full_blocks * mesh.block_size:]
    return np.vstack([
        mesh.tris_blocks[full].reshape(-1, 3),
        mesh.tris[mesh.full_blocks * mesh.block_size:],
    ])


def _nearest_surface_point(mesh, point):
    """Closest point, face normal, distance and an edge of the hit triangle."""
    from . import measure

    delta = np.maximum(0.0, np.maximum(mesh.blk_min - point, point - mesh.blk_max))
    blk_d2 = np.sum(delta * delta, axis=1)
    first_blk = int(np.argmin(blk_d2))
    first_tris = _block_triangles(mesh, np.array([first_blk], dtype=int))
    verts = mesh.verts
    ta, tb, tc = verts[first_tris[:, 0]], verts[first_tris[:, 1]], verts[first_tris[:, 2]]
    q, _ = measure.tri_closest_features(point, ta, tb, tc)
    d2 = np.sum((q - point) ** 2, axis=1)
    best_i = int(np.argmin(d2))
    best_d2 = float(d2[best_i])
    best_q = q[best_i]
    best_tri = first_tris[best_i]

    cand_blks = np.flatnonzero(blk_d2 <= best_d2 + 1e-18)
    cand_blks = cand_blks[cand_blks != first_blk]
    if len(cand_blks):
        tris = _block_triangles(mesh, cand_blks)
        ta, tb, tc = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        q2, _ = measure.tri_closest_features(point, ta, tb, tc)
        d2_2 = np.sum((q2 - point) ** 2, axis=1)
        idx2 = int(np.argmin(d2_2))
        if float(d2_2[idx2]) < best_d2:
            best_d2 = float(d2_2[idx2])
            best_q = q2[idx2]
            best_tri = tris[idx2]

    a, b, c = verts[best_tri[0]], verts[best_tri[1]], verts[best_tri[2]]
    n = np.cross(b - a, c - a)
    nl = float(np.linalg.norm(n))
    if nl <= 1e-18:
        raise StarterError("The clicked face has no area")
    return best_q, n / nl, float(math.sqrt(best_d2)), b - a


def _chain_slice_loops(verts, tri, above, c):
    """Build closed 3D loops from triangles already known to straddle the plane."""
    lone = np.where((above.sum(axis=1) == 1)[:, None], above, ~above).argmax(axis=1)
    ar = np.arange(len(tri))
    i0, i1, i2 = tri[ar, lone], tri[ar, (lone + 1) % 3], tri[ar, (lone + 2) % 3]

    c0 = c[ar, lone]
    c1 = c[ar, (lone + 1) % 3]
    c2 = c[ar, (lone + 2) % 3]
    v0, v1, v2 = verts[i0], verts[i1], verts[i2]
    p1 = v0 + (c0 / (c0 - c1))[:, None] * (v1 - v0)
    p2 = v0 + (c0 / (c0 - c2))[:, None] * (v2 - v0)

    nv = len(verts)
    e1 = np.minimum(i0, i1).astype(np.int64) * nv + np.maximum(i0, i1)
    e2 = np.minimum(i0, i2).astype(np.int64) * nv + np.maximum(i0, i2)

    m = len(e1)
    p_all = np.empty((2 * m, 3), dtype=float)
    p_all[0::2] = p1
    p_all[1::2] = p2

    # Fast 2-slot adjacency for the 99.9% manifold degree-2 case; spill to `extra` for degree > 2.
    g0 = {}
    g1 = {}
    extra = {}
    pt_idx = {}

    e1_list = e1.tolist()
    e2_list = e2.tolist()
    for seg_i in range(m):
        a = e1_list[seg_i]
        b = e2_list[seg_i]
        # Coincident shells can contribute the same edge many times.
        if a == b or g0.get(a) == b or g1.get(a) == b:
            continue
        pt_idx[a] = 2 * seg_i
        pt_idx[b] = 2 * seg_i + 1
        if a not in g0:
            g0[a] = b
        elif a not in g1:
            g1[a] = b
        else:
            extra.setdefault(a, [g0[a], g1[a]]).append(b)
        if b not in g0:
            g0[b] = a
        elif b not in g1:
            g1[b] = a
        else:
            extra.setdefault(b, [g0[b], g1[b]]).append(a)

    loops = []
    if not extra:
        # Pure manifold fast path: every interior vertex has degree <= 2.
        visited = set()
        for start, nxt0 in g0.items():
            if start in visited or start not in g1:
                continue
            loop_idx = [pt_idx[start]]
            visited.add(start)
            prev, cur = start, nxt0
            closed = False
            while True:
                if cur == start:
                    closed = True
                    break
                if cur in visited or cur not in g1:
                    break
                visited.add(cur)
                loop_idx.append(pt_idx[cur])
                nb0 = g0[cur]
                nxt = g1[cur] if nb0 == prev else nb0
                prev, cur = cur, nxt
            if closed and len(loop_idx) >= 3:
                loops.append(p_all[loop_idx])
        return loops

    # Non-manifold / overlapping-mesh path: continue straightest at degree > 2 junctions.
    visited_edges = set()

    def neighbors(node):
        if node in extra:
            return extra[node]
        if node in g1:
            return (g0[node], g1[node])
        if node in g0:
            return (g0[node],)
        return ()

    for start in g0:
        for nxt0 in neighbors(start):
            ekey = (start, nxt0) if start < nxt0 else (nxt0, start)
            if ekey in visited_edges:
                continue
            visited_edges.add(ekey)
            loop_idx = [pt_idx[start]]
            prev, cur = start, nxt0
            closed = False
            while True:
                if cur == start:
                    closed = True
                    break
                loop_idx.append(pt_idx[cur])
                nbrs = neighbors(cur)
                if len(nbrs) < 2:
                    break
                if len(nbrs) == 2:
                    cand = nbrs[1] if nbrs[0] == prev else nbrs[0]
                    ck = (cur, cand) if cur < cand else (cand, cur)
                    if ck in visited_edges:
                        break
                    visited_edges.add(ck)
                    prev, cur = cur, cand
                    continue
                # Pick the unvisited outgoing edge most aligned with incoming direction.
                in_vec = p_all[pt_idx[cur]] - p_all[pt_idx[prev]]
                in_len = float(np.linalg.norm(in_vec))
                best_cand = None
                best_dot = -2.0
                for cand in nbrs:
                    if cand == prev:
                        continue
                    ck = (cur, cand) if cur < cand else (cand, cur)
                    if ck in visited_edges:
                        continue
                    out_vec = p_all[pt_idx[cand]] - p_all[pt_idx[cur]]
                    out_len = float(np.linalg.norm(out_vec))
                    dot = float(in_vec @ out_vec) / (in_len * out_len) if (in_len > 1e-12 and out_len > 1e-12) else 0.0
                    if dot > best_dot:
                        best_dot = dot
                        best_cand = cand
                if best_cand is None:
                    break
                ck = (cur, best_cand) if cur < best_cand else (best_cand, cur)
                visited_edges.add(ck)
                prev, cur = cur, best_cand
            if closed and len(loop_idx) >= 3:
                loops.append(p_all[loop_idx])
    return loops


def _slice_closed_loops(verts, tris, normal, offset, eps):
    """Cut a raw mesh with dot(p, normal) = offset and return closed 3D loops only."""
    d = verts @ normal - offset
    c = np.where(np.abs(d) <= eps, eps, d)
    c_tri = c[tris]
    above = c_tri > 0.0
    count = above.sum(axis=1)
    mask = (count == 1) | (count == 2)
    if not np.any(mask):
        return []
    return _chain_slice_loops(verts, tris[mask], above[mask], c_tri[mask])


def _slice_closed_loops_prepared(mesh, normal, offset, eps):
    """Cut only blocks intersecting dot(p, normal) = offset and return closed 3D loops."""
    proj_r = mesh.blk_half @ np.abs(normal)
    hit_blks = np.flatnonzero(np.abs(mesh.blk_center @ normal - offset) <= proj_r + eps)
    if len(hit_blks) == 0:
        return []
    hit_tris = _block_triangles(mesh, hit_blks)
    verts = mesh.verts
    pts = verts[hit_tris]
    d = (pts[..., 0] * normal[0] + pts[..., 1] * normal[1] + pts[..., 2] * normal[2]) - offset
    c = np.where(np.abs(d) <= eps, eps, d)
    above = c > 0.0
    count = above.sum(axis=1)
    mask = (count == 1) | (count == 2)
    if not np.any(mask):
        return []
    return _chain_slice_loops(verts, hit_tris[mask], above[mask], c[mask])


def _loop_point_distance(loop, point):
    """Minimum 3D distance from `point` to the closed polyline `loop`."""
    a = loop
    b = np.roll(loop, -1, axis=0)
    d = b - a
    len2 = np.sum(d * d, axis=1)
    t = np.clip(np.divide(np.sum((point - a) * d, axis=1), len2, out=np.zeros(len(a)), where=len2 > 1e-30), 0.0, 1.0)
    proj = a + t[:, None] * d
    return float(np.sqrt(np.min(np.sum((proj - point) ** 2, axis=1))))


def _outer_union_loop(loops, e1, e2, hit_idx, origin, normal, limit=math.inf):
    """Merge any closed 2D loops overlapping loops[hit_idx] into their outer boundary."""
    n = len(loops)
    if n == 1:
        return loops[0]

    projs = [np.column_stack([lp @ e1, lp @ e2]) for lp in loops]
    bboxes = [(p.min(axis=0), p.max(axis=0)) for p in projs]

    def touches(i, j):
        lo_a, hi_a = bboxes[i]
        lo_b, hi_b = bboxes[j]
        if (hi_a < lo_b).any() or (hi_b < lo_a).any():
            return False
        pi = np.vstack([projs[i], projs[i][:1]])
        pj = np.vstack([projs[j], projs[j][:1]])
        return (bool(polylines.contains(pi, projs[j]).any())
                or bool(polylines.contains(pj, projs[i]).any())
                or bool(body_guides._segments_intersect(projs[i], projs[j])))

    # Connected component of overlapping/nested loops containing hit_idx.
    comp = {hit_idx}
    stack = [hit_idx]
    while stack:
        i = stack.pop()
        # The outside ring must reach at least this far and come back.
        if math.isfinite(limit) and 2 * np.linalg.norm(loops[i] - origin, axis=1).max() > limit:
            return None
        for j in range(n):
            if j not in comp and touches(i, j):
                comp.add(j)
                stack.append(j)
    if len(comp) == 1:
        return loops[hit_idx]

    comp_list = sorted(comp)
    closed_polys = [np.vstack([projs[i], projs[i][:1]]) for i in comp_list]

    # Split all crossing edges together. Classify the resulting midpoints
    # once per polygon, even on a body made of many intersecting shells.
    a = np.vstack([poly[:-1] for poly in closed_polys])
    edges = np.vstack([np.diff(poly, axis=0) for poly in closed_polys])
    owner = np.repeat(np.arange(len(comp_list)), [len(poly) - 1 for poly in closed_polys])
    # Small sections fit in one symmetric box test. Batch large ones.
    if len(a) <= 512:
        x, y = np.minimum(a, a + edges).T
        xmax, ymax = np.maximum(a, a + edges).T
        overlap = (x[:, None] <= xmax) & (y[:, None] <= ymax)
        i, j = np.nonzero(overlap & overlap.T)
    else:
        i, j = polylines.candidates(a, a + edges, a, a + edges)
    pairs = (i < j) & (owner[i] != owner[j])
    i, j = i[pairs], j[pairs]
    den = polylines._cross(edges[i], edges[j])
    valid = np.abs(den) > 1e-12
    i, j, den = i[valid], j[valid], den[valid]
    diff = a[j] - a[i]
    t = polylines._cross(diff, edges[j]) / den
    u = polylines._cross(diff, edges[i]) / den
    hit = (t >= -1e-7) & (t <= 1 + 1e-7) & (u >= -1e-7) & (u <= 1 + 1e-7)

    # Sort split points along their edges, including both original ends.
    ids = np.arange(len(a))
    edge = np.r_[ids, ids, i[hit], j[hit]]
    at = np.r_[np.zeros(len(a)), np.ones(len(a)), t[hit], u[hit]].clip(0, 1)
    order = np.lexsort((at, edge))
    edge, at = edge[order], at[order]
    points = a[edge] + at[:, None] * edges[edge]
    keep = (edge[1:] == edge[:-1]) & (np.diff(at) > 1e-7)
    mid = (points[1:] + points[:-1]) * 0.5
    for k, poly in enumerate(closed_polys):
        lo, hi = bboxes[comp_list[k]]
        test = keep & (owner[edge[:-1]] != k) & ((mid >= lo) & (mid <= hi)).all(axis=1)
        if test.any():
            keep[test] = ~polylines.contains(poly, mid[test])
    if keep.sum() < 3:
        return loops[hit_idx]

    # Chain outer 2D segments into closed loop(s) and return the largest / hit one.
    starts, ends = points[:-1][keep], points[1:][keep]
    span = float(np.ptp(np.vstack([starts, ends]), axis=0).max())
    snap = max(1e-5 * span, 1e-8)

    def key_of(pt):
        return (int(round(pt[0] / snap)), int(round(pt[1] / snap)))

    adj = {}
    coords = {}
    for p0, p1 in zip(starts, ends):
        k0, k1 = key_of(p0), key_of(p1)
        if k0 == k1:
            continue
        adj.setdefault(k0, []).append(k1)
        adj.setdefault(k1, []).append(k0)
        coords[k0], coords[k1] = p0, p1

    visited = set()
    candidates = []
    for start in list(adj):
        for nxt0 in adj[start]:
            ek = (start, nxt0) if start < nxt0 else (nxt0, start)
            if ek in visited:
                continue
            visited.add(ek)
            chain = [coords[start]]
            prev, cur = start, nxt0
            closed = False
            while True:
                if cur == start:
                    closed = True
                    break
                chain.append(coords[cur])
                chosen = None
                for cand in adj.get(cur, ()):
                    if cand == prev:
                        continue
                    ck = (cur, cand) if cur < cand else (cand, cur)
                    if ck not in visited:
                        chosen = cand
                        visited.add(ck)
                        break
                if chosen is None:
                    break
                prev, cur = cur, chosen
            if closed and len(chain) >= 3:
                uv = np.asarray(chain, dtype=float)
                area = abs(0.5 * float(np.sum(uv[:, 0] * np.roll(uv[:, 1], -1) - np.roll(uv[:, 0], -1) * uv[:, 1])))
                candidates.append((area, uv))

    if not candidates:
        return loops[hit_idx]
    _, best_uv = max(candidates, key=lambda item: item[0])
    plane_off = float(origin @ normal)
    return plane_off * normal[None, :] + best_uv[:, 0:1] * e1[None, :] + best_uv[:, 1:2] * e2[None, :]


def _loop_metrics(loop, e1, e2):
    """Return (perimeter, area, centroid_3d, max_radius) of a 3D planar loop."""
    nxt = np.roll(loop, -1, axis=0)
    segs = np.linalg.norm(nxt - loop, axis=1)
    perim = float(segs.sum())
    if perim <= 1e-12:
        return 0.0, 0.0, loop[0].copy(), 0.0
    mids = 0.5 * (loop + nxt)
    center = (mids * segs[:, None]).sum(axis=0) / perim
    uv = np.column_stack([loop @ e1, loop @ e2])
    area = abs(0.5 * float(np.sum(uv[:, 0] * np.roll(uv[:, 1], -1) - np.roll(uv[:, 0], -1) * uv[:, 1])))
    max_r = float(np.linalg.norm(loop - center, axis=1).max())
    return perim, area, center, max_r


def _neighbor_section(mesh, center, axis, offset, ref_girth, ref_max_r, eps, *, tilted=False):
    """Slice parallel to `axis` at signed `offset` from `center` on the same limb."""
    scale = mesh.scale
    min_perim = 1e-3 * scale
    min_area = 1e-7 * scale * scale
    e1, e2 = body_guides._plane_basis(axis)
    target = center + float(offset) * axis
    loops = _slice_closed_loops_prepared(mesh, axis, float(target @ axis), eps)
    if not loops:
        return None
    best = None
    for idx, lp in enumerate(loops):
        perim, area, c_lp, max_r = _loop_metrics(lp, e1, e2)
        if perim < min_perim or area < min_area:
            continue
        dist = float(np.linalg.norm(c_lp - target))
        if best is None or dist < best[0]:
            best = (dist, idx)
    if best is None:
        return None
    abs_off = abs(float(offset))
    if best[0] > max(2.0 * ref_max_r, 1.5 * abs_off):
        return None
    loop = _outer_union_loop(loops, e1, e2, best[1], target, axis)
    perim, area, c_lp, max_r = _loop_metrics(loop, e1, e2)
    if perim < min_perim or area < min_area:
        return None
    # Reject jumps into a trunk, head, joint or tiny end cap.
    if perim < 0.35 * ref_girth or perim > 1.85 * ref_girth:
        return None
    r_ref = ref_girth / math.tau
    r_lp = perim / math.tau
    if abs(r_lp - r_ref) > 0.90 * abs_off + 0.08 * r_ref:
        return None
    diff = c_lp - target
    lat = float(np.linalg.norm(diff - float(diff @ axis) * axis))
    # A tilted opening can be nearly 60 degrees from square. Its parallel
    # neighbor slides sideways even when the branch runs straight.
    drift = math.tan(math.radians(60)) * abs_off if tilted else min(
        max(max_r, ref_max_r), max(0.95 * abs_off, 0.35 * ref_max_r))
    if lat > drift:
        return None
    return perim, c_lp, max_r, loop


@dataclass
class _SectionCut:
    girth: float
    normal: np.ndarray
    loop: np.ndarray
    center: np.ndarray
    max_radius: float
    cost: float


def _refine_limb_axis(mesh, initial, evaluate_normal, eps):
    """Square the cut to the local centerline, staying on the clicked part."""
    cur = initial
    sign = 1
    previous = None
    for _ in range(7):
        axis, center = cur.normal, cur.center
        s_base = 0.45 * cur.girth / math.tau

        # Prefer a symmetric pair (+s, -s) so curvature on bent tubes cancels out.
        c_pos = c_neg = None
        s_pos = s_neg = None
        for frac in (1.0, 0.5, 0.25):
            s = frac * s_base
            rp = _neighbor_section(mesh, center, axis, s, cur.girth, cur.max_radius, eps)
            rm = _neighbor_section(mesh, center, axis, -s, cur.girth, cur.max_radius, eps)
            if rp is not None and rm is not None:
                # A click without a drag follows the taper.
                sign = -1 if rm[0] < rp[0] else 1
                c_pos, s_pos = rp[1], s
                c_neg, s_neg = rm[1], s
                break
            if rp is not None and c_pos is None:
                c_pos, s_pos = rp[1], s
            if rm is not None and c_neg is None:
                c_neg, s_neg = rm[1], s

        if c_pos is not None and c_neg is not None:
            if abs(s_pos - s_neg) < 1e-12:
                tangent = c_pos - c_neg
            else:
                # Quadratic-accurate tangent at 0 for uneven valid offsets.
                denom = s_pos + s_neg
                tangent = (
                    (s_neg / (s_pos * denom)) * (c_pos - center)
                    + (s_pos / (s_neg * denom)) * (center - c_neg)
                )
        elif c_pos is not None:
            sign = 1
            tangent = c_pos - center
        elif c_neg is not None:
            sign = -1
            tangent = center - c_neg
        else:
            break

        if float(np.linalg.norm(tangent)) <= 1e-9:
            break
        new_axis = _unit(tangent)
        if float(new_axis @ axis) < 0.0:
            new_axis = -new_axis
        if abs(float(new_axis @ initial.normal)) < 0.55:
            break

        # Close to a joint, alternating slices can pull toward opposite
        # sides of the joint. Halve the turn if it reverses direction.
        if previous is not None and (new_axis - axis) @ (axis - previous) < 0:
            new_axis = _unit(axis + new_axis)
        previous = axis
        ang_diff = math.acos(min(1.0, abs(float(new_axis @ axis))))
        trial = evaluate_normal(new_axis)
        if trial is None or trial.girth > 1.2 * min(cur.girth, initial.girth):
            break
        cur = trial
        if ang_diff < math.radians(0.2):
            break

    return cur, sign * cur.normal


def _branch_section(mesh, best, evaluate_normal, surface_normal, eps):
    """A cut square to a branch can also run through the wider part it joins.

    Look for a shorter oblique loop through the same point. A slice that just
    skims a rounded end has no similar loop one radius further out.
    """
    for degrees in (10, 5, 2, 1):
        step = math.tan(math.radians(degrees))
        normal = best.normal
        across = _unit(np.cross(normal, surface_normal))
        along = np.cross(normal, across)
        for turn in (across, along):
            normal = best.normal
            for sign in (1, -1):
                trial = evaluate_normal(normal + sign * step * turn)
                if trial is not None and trial.cost < best.cost:
                    best = trial

    girth, center = best.girth, best.center
    radius = girth / math.tau
    for offset in (radius, -radius):
        neighbor = _neighbor_section(mesh, center, best.normal, offset, girth, best.max_radius, eps, tilted=True)
        if neighbor is None or not 0.55 * girth <= neighbor[0] <= 1.15 * girth:
            continue
        axis = _unit(neighbor[1] - center)
        square = evaluate_normal(axis)
        if square is not None and square.girth < 1.15 * girth:
            return _refine_limb_axis(mesh, square, evaluate_normal, eps)
        # The opening must tilt to stay clear of the joint. Follow the
        # centers along the branch, not the normal of the tilted opening.
        return best, axis
    return None


def find_cross_section(vertices, triangles, point, surface_normal=None):
    """Find a closed loop through the click and the local axis of that part.

    Accepts raw vertices and triangles or a prepared CrossSectionMesh.
    Raises StarterError when no closed loop exists at the point.
    """
    mesh = vertices if isinstance(vertices, CrossSectionMesh) else prepare_cross_section_mesh(vertices, triangles)
    scale = mesh.scale
    pt = np.asarray(point, dtype=float)
    if pt.shape != (3,) or not np.isfinite(pt).all():
        raise StarterError("Clicked point must be a 3D coordinate")

    snapped, tri_normal, snap_dist, edge = _nearest_surface_point(mesh, pt)
    if snap_dist > 0.05 * scale:
        raise StarterError("Point is not on the body surface")
    s_norm = _unit(surface_normal) if surface_normal is not None and np.linalg.norm(surface_normal) > 1e-9 else tri_normal

    eps = 1e-11 * scale
    hit_tol = 1e-6 * scale
    min_perim = 1e-3 * scale
    min_area = 1e-7 * scale * scale

    def evaluate_normal(normal, limit=math.inf):
        n = normal / float(np.linalg.norm(normal))
        if abs(float(n @ s_norm)) > 0.86:  # avoid grazing the skin
            return None
        e1, e2 = body_guides._plane_basis(n)
        offset = float(snapped @ n)
        loops = _slice_closed_loops_prepared(mesh, n, offset, eps)
        if not loops:
            return None
        best_hit = None
        for idx, lp in enumerate(loops):
            if len(loops) > 1 and ((lp.min(axis=0) > snapped + hit_tol).any()
                                   or (lp.max(axis=0) < snapped - hit_tol).any()):
                continue
            dist = _loop_point_distance(lp, snapped)
            if dist <= hit_tol and (best_hit is None or dist < best_hit[0]):
                best_hit = (dist, idx)
        if best_hit is None:
            return None
        loop = _outer_union_loop(loops, e1, e2, best_hit[1], snapped, n, limit)
        if loop is None or _loop_point_distance(loop, snapped) > hit_tol * 2.5:
            return None
        perim, area, center, max_r = _loop_metrics(loop, e1, e2)
        if perim < min_perim or area < min_area:
            return None
        # On a short stub, a thin slice across both end caps can be
        # shorter than the loop around the sides. Penalize thin slices.
        compactness = 4 * math.pi * area / perim**2
        return _SectionCut(perim, n, loop, center, max_r, perim / compactness)

    def best_cut(normals, limit=math.inf):
        best = None
        for normal in normals:
            trial = evaluate_normal(normal, limit)
            if trial is not None and trial.cost < limit:
                best, limit = trial, trial.cost
        return best

    # Turn the search with the clicked face.
    tangent = edge - (edge @ s_norm) * s_norm
    t1 = _unit(tangent) if np.linalg.norm(tangent) > eps else body_guides._plane_basis(s_norm)[0]
    t2 = np.cross(s_norm, t1)
    directions = [math.cos(a) * t1 + math.sin(a) * t2 for a in np.arange(16) * math.pi / 16]
    best = best_cut(directions)

    # Only favor an oblique opening if it isolates a much smaller part.
    tilt = math.tan(math.radians(40)) * s_norm
    tilted = best_cut((sign * d + tilt for d in directions[::2] for sign in (1, -1)),
                      0.65 * best.girth if best else math.inf)
    if tilted:
        # A branch close to the trunk may only separate at a steeper angle.
        tilt = math.tan(math.radians(55)) * s_norm
        tilted = best_cut((sign * d + tilt for d in directions[::2] for sign in (1, -1)), tilted.cost) or tilted
    branch = _branch_section(mesh, tilted, evaluate_normal, s_norm, eps) if tilted else None
    if branch is not None:
        best, direction = branch
    elif best is not None:
        for degrees in (5, 2):
            step = math.tan(math.radians(degrees))
            across = np.cross(s_norm, best.normal)
            for sign in (1, -1):
                trial = evaluate_normal(best.normal + sign * step * across)
                if trial is not None and trial.cost < best.cost:
                    best = trial
        best, direction = _refine_limb_axis(mesh, best, evaluate_normal, eps)
    else:
        raise StarterError("No closed loop around this point")

    radial_vec = snapped - best.center
    radial_vec = radial_vec - float(radial_vec @ direction) * direction
    if float(np.linalg.norm(radial_vec)) <= 1e-9:
        radial_vec = body_guides._plane_basis(direction)[0]
    radial = _unit(radial_vec)

    return CrossSection(
        point=snapped,
        center=best.center,
        direction=direction,
        girth=best.girth,
        radius=best.girth / math.tau,
        max_radius=best.max_radius,
        loop=best.loop,
        radial=radial,
    )


def _spans_gap(mesh, start, end, axis, radius):
    """Even matching rings can be on opposite sides of a narrow gap."""
    eps = 1e-9 * mesh.scale
    lo, hi = np.minimum(start, end) - radius, np.maximum(start, end) + radius
    blocks = np.flatnonzero(((mesh.blk_max >= lo) & (mesh.blk_min <= hi)).all(axis=1))
    points = mesh.verts[_block_triangles(mesh, blocks)]
    # A parallel limb can pass through the box without entering the tube.
    radial = np.cross(points - 0.5 * (start + end), axis)
    nearby = (np.linalg.norm(radial, axis=2) <= radius + eps).any(axis=1)
    # Project nearby triangles onto the drag axis. Their intervals must
    # cover the whole step, including the space between sampled rings.
    along = points[nearby] @ axis
    a, b = sorted((start @ axis, end @ axis))
    left, right = along.min(axis=1), along.max(axis=1)
    order = np.argsort(left)
    reach = np.maximum.accumulate(np.r_[a, right[order]])
    return bool((np.minimum(left[order], b) > reach[:-1] + eps).any() or reach[-1] < b - eps)


def cross_section_at_offset(vertices, triangles, section, offset):
    """Return (girth, center, max_radius, loop) on this part, or None past a joint or end."""
    mesh = vertices if isinstance(vertices, CrossSectionMesh) else prepare_cross_section_mesh(vertices, triangles)
    ring = section.girth, section.center, section.max_radius, section.loop
    # Recompute the step from each new ring so samples get closer near
    # the narrow end of a taper. Bound the work on every mouse move.
    remaining = float(offset)
    for budget in range(16, 0, -1):
        if not remaining:
            break
        girth, center, max_r, _ = ring
        steps = min(budget, math.ceil(abs(remaining) / (girth / math.tau)))
        step = remaining / steps
        ring = _neighbor_section(mesh, center, section.direction, step,
                                 girth, max_r, 1e-11 * mesh.scale)
        if ring is None or _spans_gap(mesh, center, ring[1], section.direction, max(max_r, ring[2])):
            return None
        remaining -= step
    return ring


# --- Starter 1: Tube ----------------------------------------------------------


def draft_tube(
    panels=4,
    start_girth=0.36,
    end_girth=None,
    length=0.30,
    ease=0.04,
    clearance=None,
    start_max_radius=None,
    end_max_radius=None,
):
    """Draft a 2 to 6 panel straight or tapered tube placed around local +Z."""
    if isinstance(panels, bool) or not isinstance(panels, int) or not 2 <= panels <= 6:
        raise StarterError("Tube panels must be an integer from 2 to 6")
    start_girth = _check_positive(start_girth, "Start girth")
    end_girth = start_girth if end_girth is None else _check_positive(end_girth, "End girth")
    length = _check_positive(length, "Length")
    ease = _check_nonnegative(ease, "Ease")

    g0 = start_girth + ease
    g1 = end_girth + ease
    r0 = g0 / math.tau
    r1 = g1 / math.tau
    dr = r1 - r0
    slant = math.hypot(length, dr)
    w0 = g0 / panels
    w1 = g1 / panels
    if min(w0, w1) < 1e-3:
        raise StarterError("Tube panels are too narrow for this girth and panel count")

    # Cone frustum development: straight radial sides meet circular end arcs at 90 degrees.
    theta = abs(w1 - w0) / slant
    if theta >= math.pi * 0.95:
        raise StarterError("Tube taper is too steep for this length")

    def panel_curves():
        if theta < 1e-4:
            hw = 0.5 * w0
            return [
                np.array([[-hw, 0.0], [hw, 0.0]]),
                np.array([[hw, 0.0], [hw, length]]),
                np.array([[hw, length], [-hw, length]]),
                np.array([[-hw, length], [-hw, 0.0]]),
            ], 0, 1, 2, 3
        narrower_at_top = w1 < w0
        if narrower_at_top:
            r_top = w1 / theta
            r_bot = r_top + slant
            apex = np.array([0.0, r_bot])
            a_left = -0.5 * math.pi - 0.5 * theta
            a_right = -0.5 * math.pi + 0.5 * theta
            bot_arcs = _arc_curves(apex, r_bot, a_left, a_right)
            top_arcs = _arc_curves(apex, r_top, a_right, a_left)
        else:
            r_bot = w0 / theta
            r_top = r_bot + slant
            apex = np.array([0.0, -r_bot])
            a_left = 0.5 * math.pi + 0.5 * theta
            a_right = 0.5 * math.pi - 0.5 * theta
            bot_arcs = _arc_curves(apex, r_bot, a_left, a_right)
            top_arcs = _arc_curves(apex, r_top, a_right, a_left)
        p_br, p_tr = bot_arcs[-1][-1], top_arcs[0][0]
        p_tl, p_bl = top_arcs[-1][-1], bot_arcs[0][0]
        right_side = np.array([p_br, p_tr])
        left_side = np.array([p_tl, p_bl])
        all_curves = bot_arcs + [right_side] + top_arcs + [left_side]
        i_right = len(bot_arcs)
        i_left = len(bot_arcs) + 1 + len(top_arcs)
        return all_curves, 0, i_right, i_right + 1, i_left

    curves_list, i_bot, i_right, _, i_left = panel_curves()
    garment = document.new_garment("Tube")
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.015 * max(r0, r1, length), 1e-3)
    r0_place = max(r0, (start_max_radius or 0.0) + clear)
    r1_place = max(r1, (end_max_radius or 0.0) + clear)
    r_mid = 0.5 * (r0_place + r1_place)
    tilt = math.atan2(r1_place - r0_place, length)
    ct, st = math.cos(tilt), math.sin(tilt)

    piece_list = []
    n_bot = i_right
    for i in range(panels):
        notches = [(i_right, 0.5), (i_left, 0.5)]
        if i == 0:
            if n_bot == 1:
                notches.append((i_bot, 0.5))
            else:
                notches.extend([(i_bot, 0.5), (i_bot + n_bot - 1, 0.5)])
        piece, _ = _build_piece(garment, f"Panel {i + 1}", curves_list, notches=notches, symmetric=True)
        # Place tangent to the frustum around +Z; local +X runs counterclockwise around +Z.
        ang = math.pi * 0.5 + math.tau * i / panels
        ca, sa = math.cos(ang), math.sin(ang)
        radial = np.array([ca, sa, 0.0])
        tang = np.array([-sa, ca, 0.0])
        up_axis = ct * np.array([0.0, 0.0, 1.0]) + st * radial
        normal = ct * radial - st * np.array([0.0, 0.0, 1.0])
        origin = r_mid * radial + np.array([0.0, 0.0, 0.5 * length])
        piece.placement = _panel_placement(origin, tang, up_axis, normal)
        piece_list.append(piece)

    for i in range(panels):
        a = piece_list[i]
        b = piece_list[(i + 1) % panels]
        # Walk both sewn edges bottom-to-top so fronts align outward.
        sewing.add_seam(garment, [Span(a.outline[i_right].id, 0.0, 1.0)], [Span(b.outline[i_left].id, 1.0, 0.0)])

    _arrange_layout(garment, [piece_list])
    _set_garment_defaults(garment, "Cotton Poplin", color=(0.24, 0.44, 0.56))
    document.validate(garment)
    return garment


# --- Starter 2: Scarf ---------------------------------------------------------


def draft_scarf(
    neck_girth=0.36,
    width=0.14,
    length=0.45,
    ease=0.10,
    clearance=None,
    max_radius=None,
):
    """Draft a looped neck scarf with hanging front ends (Back + Left/Right Front)."""
    neck_girth = _check_positive(neck_girth, "Neck girth")
    width = _check_positive(width, "Scarf width")
    length = _check_positive(length, "Scarf length")
    ease = _check_nonnegative(ease, "Ease")

    girth = neck_girth + ease
    back_w = 0.44 * girth
    front_wrap = 0.28 * girth
    tail_w = min(width, 0.90 * front_wrap)
    if tail_w < 1e-3 or back_w < 1e-3:
        raise StarterError("Scarf dimensions are too small")
    join_h = 0.72 * width
    if length < 0.25 * width:
        raise StarterError("Scarf length is too short for its width")

    # Back neck panel (symmetric rectangle).
    hb = 0.5 * back_w
    back_curves = [
        np.array([[-hb, 0.0], [hb, 0.0]]),
        np.array([[hb, 0.0], [hb, width]]),
        np.array([[hb, width], [-hb, width]]),
        np.array([[-hb, width], [-hb, 0.0]]),
    ]

    # Left Front panel: back seam at x = -front_wrap (y=0..width), front loop/tail at x = 0.
    blend = min(0.35 * length, 0.70 * width)
    p_bl = np.array([-front_wrap, 0.0])
    p_tl = np.array([-front_wrap, width])
    p_tr = np.array([0.0, width])
    p_join = np.array([0.0, width - join_h])
    p_br = np.array([0.0, -length])
    p_hem_out = np.array([-tail_w, -length])
    p_blend = np.array([-tail_w, -blend])

    dx = front_wrap - tail_w
    # Smooth outer curve leaving back seam horizontally (+X) and entering tail vertically (-Y).
    outer_curve = _cubic_from_tangents(
        p_bl, (1.0, 0.0), max(0.55 * dx, 0.15 * blend),
        p_blend, (0.0, -1.0), max(0.55 * blend, 0.15 * dx),
    )
    # Outline runs counterclockwise around cloth:
    # 0: outer curve (p_bl -> p_blend), 1: outer tail (p_blend -> p_hem_out),
    # 2: hem (p_hem_out -> p_br), 3: inner tail (p_br -> p_join),
    # 4: throat join (p_join -> p_tr), 5: top neck (p_tr -> p_tl), 6: back seam (p_tl -> p_bl).
    left_curves = [
        outer_curve,
        np.array([p_blend, p_hem_out]),
        np.array([p_hem_out, p_br]),
        np.array([p_br, p_join]),
        np.array([p_join, p_tr]),
        np.array([p_tr, p_tl]),
        np.array([p_tl, p_bl]),
    ]

    garment = document.new_garment("Scarf")
    back, _ = _build_piece(garment, "Back", back_curves, notches=[(0, 0.5), (2, 0.5)], symmetric=True)
    left, shift_l = _build_piece(garment, "Left Front", left_curves, notches=[(6, 0.5)])
    right = mirroring.mirror_copy(garment, [left.id])[0]
    right.name = "Right Front"

    # Seams:
    # Back sits at -Y facing -Y (local +X is world +X = left, local -X is world -X = right).
    # Back edge 1 is +X (world left), runs bottom->top. Left Front edge 6 runs top->bottom.
    sewing.add_seam(garment, [Span(back.outline[1].id, 0.0, 1.0)], [Span(left.outline[6].id, 1.0, 0.0)])
    # Back edge 3 is -X (world right), runs top->bottom. Right Front edge 6 runs top->bottom (mirrored).
    sewing.add_seam(garment, [Span(back.outline[3].id, 1.0, 0.0)], [Span(right.outline[6].id, 1.0, 0.0)])
    # Center front throat seam: Left edge 4 (p_join->p_tr) to Right edge 4 (p_join->p_tr).
    sewing.add_seam(garment, [Span(left.outline[4].id, 0.0, 1.0)], [Span(right.outline[4].id, 0.0, 1.0)])

    # Free placement around local +Z (front at +Y, neck base at z = 0).
    r_neck = girth / math.tau
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.025 * max(r_neck, width), 1e-3)
    r_place = max(r_neck, (max_radius or r_neck)) + clear

    # Back panel at y = -r_place, facing -Y, centered vertically at z = 0.
    back.placement = _panel_placement(
        np.array([0.0, -r_place, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, -1.0, 0.0]),
    )

    # Left & Right Front angled around the front of the neck and pitched forward to clear the shoulders & chest.
    yaw = math.radians(24.0)
    pitch = math.radians(34.0)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Base front frame on the left (+X, +Y): outward normal points forward-left and up.
    n_l = _unit(np.array([sy * cp, cy * cp, sp]))
    x_l = _unit(np.array([-cy, sy, 0.0]))
    y_l = _unit(np.cross(n_l, x_l))
    local_tr = p_tr - shift_l
    throat_l = np.array([0.05 * r_place, r_place + 0.25 * clear, 0.5 * width])
    origin_l = throat_l - local_tr[0] * x_l - local_tr[1] * y_l
    left.placement = _panel_placement(origin_l, x_l, y_l, n_l)

    # Mirror placement across X = 0 for Right Front.
    mirror = np.diag([-1.0, 1.0, 1.0])
    origin_r = mirror @ origin_l
    x_r = -(mirror @ x_l)
    y_r = mirror @ y_l
    n_r = mirror @ n_l
    right.placement = _panel_placement(origin_r, x_r, y_r, n_r)

    _arrange_layout(garment, [[back, left, right]])
    _set_garment_defaults(garment, "Wool Suiting", color=(0.56, 0.14, 0.16))
    document.validate(garment)
    return garment


# --- Starter 3: Poncho --------------------------------------------------------


def draft_poncho(
    style="round",
    neck_girth=0.46,
    length=0.62,
    width=None,
    ease=0.04,
    clearance=None,
):
    """Draft a two-piece square or round poncho with a smooth curved neck opening."""
    if style not in ("round", "square"):
        raise StarterError("Poncho style must be 'round' or 'square'")
    neck_girth = _check_positive(neck_girth, "Neck girth")
    length = _check_positive(length, "Length")
    ease = _check_nonnegative(ease, "Ease")

    neck_circ = neck_girth + ease
    # Oval neck opening: slightly wider side-to-side than front-to-back, front deeper than back.
    neck_rx = 0.5 * neck_circ / math.pi * 1.08
    front_drop = 0.5 * neck_circ / math.pi * 1.10
    back_drop = 0.5 * neck_circ / math.pi * 0.55

    half_w = length if width is None else 0.5 * _check_positive(width, "Width")
    if half_w <= neck_rx + max(0.04, 0.15 * neck_rx):
        raise StarterError("Poncho width must be wider than the neck opening")
    if length <= front_drop + max(0.05, 0.20 * front_drop):
        raise StarterError("Poncho length must be longer than the neck drop")

    def half_curves(neck_drop):
        p_nl = np.array([-neck_rx, 0.0])
        p_nc = np.array([0.0, -neck_drop])
        p_nr = np.array([neck_rx, 0.0])
        p_sl = np.array([-half_w, 0.0])
        p_sr = np.array([half_w, 0.0])
        k = 4.0 / 3.0 * (math.sqrt(2.0) - 1.0)
        neck_r = np.array([p_nr, p_nr + np.array([0.0, -k * neck_drop]),
                           p_nc + np.array([k * neck_rx, 0.0]), p_nc])
        neck_l = np.array([p_nc, p_nc + np.array([-k * neck_rx, 0.0]),
                           p_nl + np.array([0.0, -k * neck_drop]), p_nl])
        sh_left = np.array([p_nl, p_sl])
        sh_right = np.array([p_sr, p_nr])
        if style == "round":
            p_hc = np.array([0.0, -length])
            hem_l = np.array([p_sl, p_sl + np.array([0.0, -k * length]),
                              p_hc + np.array([-k * half_w, 0.0]), p_hc])
            hem_r = np.array([p_hc, p_hc + np.array([k * half_w, 0.0]),
                              p_sr + np.array([0.0, -k * length]), p_sr])
            # 0: sh_left, 1: hem_l, 2: hem_r, 3: sh_right, 4: neck_r, 5: neck_l
            return [sh_left, hem_l, hem_r, sh_right, neck_r, neck_l], 0, 3, (1, 4)
        else:
            p_bl = np.array([-half_w, -length])
            p_br = np.array([half_w, -length])
            # 0: sh_left, 1: left_side, 2: hem, 3: right_side, 4: sh_right, 5: neck_r, 6: neck_l
            return [
                sh_left,
                np.array([p_sl, p_bl]),
                np.array([p_bl, p_br]),
                np.array([p_br, p_sr]),
                sh_right,
                neck_r,
                neck_l,
            ], 0, 4, (2, 5)

    f_curves, i_shl, i_shr, f_notches = half_curves(front_drop)
    b_curves, _, _, b_notches = half_curves(back_drop)

    garment = document.new_garment("Poncho")
    f_notches = [(i_shl, 0.5), (i_shr, 0.5)] + ([(2, 0.5)] if style == "square" else [])
    b_notches = [(i_shl, 0.5), (i_shr, 0.5)] + ([(2, 0.5)] if style == "square" else [])
    front, shift_f = _build_piece(garment, "Front", f_curves, notches=f_notches, symmetric=True)
    back, shift_b = _build_piece(garment, "Back", b_curves, notches=b_notches, symmetric=True)

    # Front +X shoulder (i_shr: outer->neck) sews to Back -X shoulder (i_shl: neck->outer).
    sewing.add_seam(garment, [Span(front.outline[i_shr].id, 1.0, 0.0)], [Span(back.outline[i_shl].id, 0.0, 1.0)])
    # Front -X shoulder (i_shl: neck->outer) sews to Back +X shoulder (i_shr: outer->neck).
    sewing.add_seam(garment, [Span(front.outline[i_shl].id, 0.0, 1.0)], [Span(back.outline[i_shr].id, 1.0, 0.0)])

    # Free placement: pitched tent-style over the shoulders at z = 0 (shoulder line).
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.03 * length, 1e-3)
    pitch = math.radians(24.0)  # angle below horizontal so chest & arms clear without pushing seams apart
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Front pitched toward +Y and down (-Z); shoulder edge (y_local = -shift_f[1]) sits close to centerline.
    y_f = np.array([0.0, -cp, sp])
    x_f = np.array([-1.0, 0.0, 0.0])
    n_f = np.cross(x_f, y_f)
    gap = 0.18 * clear
    origin_f = np.array([0.0, gap, clear]) - (-shift_f[1]) * y_f
    front.placement = _panel_placement(origin_f, x_f, y_f, n_f)

    # Back pitched toward -Y and down (-Z).
    y_b = np.array([0.0, cp, sp])
    x_b = np.array([1.0, 0.0, 0.0])
    n_b = np.cross(x_b, y_b)
    origin_b = np.array([0.0, -gap, clear]) - (-shift_b[1]) * y_b
    back.placement = _panel_placement(origin_b, x_b, y_b, n_b)

    _arrange_layout(garment, [[front, back]])
    _set_garment_defaults(garment, "Wool Suiting", color=(0.35, 0.22, 0.14))
    document.validate(garment)
    return garment


# --- Starter 4: Cape ----------------------------------------------------------


def draft_cape(
    neck_girth=0.40,
    length=0.80,
    sweep=1.35,
    ease=0.04,
    clearance=None,
):
    """Draft a three-piece circular/flared shoulder cape with a clasped neckline."""
    neck_girth = _check_positive(neck_girth, "Neck girth")
    length = _check_positive(length, "Length")
    sweep = _check_positive(sweep, "Sweep", minimum=0.6)
    if sweep > 1.85:
        raise StarterError("Cape sweep must be at most 1.85")
    ease = _check_nonnegative(ease, "Ease")

    neck_circ = neck_girth + ease
    total_angle = sweep * math.pi
    r_neck = neck_circ / total_angle
    r_hem = r_neck + length
    back_angle = 0.5 * total_angle
    front_angle = 0.25 * total_angle

    def sector_curves(a_start, a_end):
        # Arcs centered at origin; a_start -> a_end counterclockwise.
        hem_arcs = _arc_curves((0.0, 0.0), r_hem, a_start, a_end)
        neck_arcs = _arc_curves((0.0, 0.0), r_neck, a_end, a_start)
        p_hr, p_nr = hem_arcs[-1][-1], neck_arcs[0][0]
        p_nl, p_hl = neck_arcs[-1][-1], hem_arcs[0][0]
        side_end = np.array([p_hr, p_nr])
        side_start = np.array([p_nl, p_hl])
        all_c = hem_arcs + [side_end] + neck_arcs + [side_start]
        return all_c, len(hem_arcs), len(hem_arcs) + 1 + len(neck_arcs)

    # Back spans symmetric angles centered at -pi/2 (straight down in 2D).
    b_curves, b_right, b_left = sector_curves(-0.5 * math.pi - 0.5 * back_angle, -0.5 * math.pi + 0.5 * back_angle)
    # Left Front spans [-pi/2 - front_angle/2, -pi/2 + front_angle/2];
    # its side_end (+X) is center front (clasped at top) and side_start (-X) is shoulder seam.
    lf_curves, lf_cf, lf_sh = sector_curves(-0.5 * math.pi - 0.5 * front_angle, -0.5 * math.pi + 0.5 * front_angle)

    garment = document.new_garment("Cape")
    back, b_shift = _build_piece(garment, "Back", b_curves, notches=[(b_right, 0.5), (b_left, 0.5)], symmetric=True)
    left, lf_shift = _build_piece(garment, "Left Front", lf_curves, notches=[(lf_sh, 0.5)])
    right = mirroring.mirror_copy(garment, [left.id])[0]
    right.name = "Right Front"

    # Shoulder seams: Back +X (b_right, hem->neck) to Left Front -X (lf_sh, neck->hem).
    sewing.add_seam(garment, [Span(back.outline[b_right].id, 1.0, 0.0)], [Span(left.outline[lf_sh].id, 0.0, 1.0)])
    # Back -X (b_left, neck->hem) to Right Front +X (lf_sh mirrored, neck->hem).
    sewing.add_seam(garment, [Span(back.outline[b_left].id, 0.0, 1.0)], [Span(right.outline[lf_sh].id, 0.0, 1.0)])
    # Throat clasp at top of center front (12% of length from neckline downward).
    clasp = 0.12
    # lf_cf runs hem (0) -> neck (1), so top 12% is 1.0 -> 1.0 - clasp.
    sewing.add_seam(
        garment,
        [Span(left.outline[lf_cf].id, 1.0, 1.0 - clasp)],
        [Span(right.outline[lf_cf].id, 1.0, 1.0 - clasp)],
    )

    # Free placement: frustum cone around local +Z, neck top at z = 0, flaring down & out.
    r_top = neck_circ / math.tau
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.04 * length, 1e-3)
    r_top_place = r_top + clear
    cone_half = math.asin(min(0.85, sweep / 2.0))
    # Flare wide enough so shoulders and arms stay well inside the cone at start.
    flare_ang = max(cone_half, math.radians(54.0))
    sf, cf = math.sin(flare_ang), math.cos(flare_ang)

    def cone_panel(piece, ang):
        ca, sa = math.cos(ang), math.sin(ang)
        radial = np.array([ca, sa, 0.0])
        tang = np.array([-sa, ca, 0.0])
        up_axis = cf * np.array([0.0, 0.0, 1.0]) - sf * radial
        normal = cf * radial + sf * np.array([0.0, 0.0, 1.0])
        y_hi = float(np.array(list(piece.points.values()), dtype=float)[:, 1].max())
        origin = r_top_place * radial - y_hi * up_axis
        return _panel_placement(origin, tang, up_axis, normal)

    # Back centered at -Y (ang = -pi/2); Left Front at +X/+Y (ang = pi/4); Right Front at -X/+Y (ang = 3*pi/4).
    back.placement = cone_panel(back, -0.5 * math.pi)
    left.placement = cone_panel(left, math.radians(42.0))
    right.placement = cone_panel(right, math.radians(138.0))

    _arrange_layout(garment, [[back, left, right]])
    _set_garment_defaults(garment, "Wool Suiting", color=(0.14, 0.16, 0.28))
    document.validate(garment)
    return garment


# --- Starter 5: Skirt (flared, with a waist) ----------------------------------


def _skirt_heights(waist, length):
    """Height of the waistband and of the flared panel below it."""
    band = min(0.08 * length, 0.10 * waist)
    return band, length - band


def widest_flare(waist, length):
    """The fullest flare that still fits each half of the skirt in one flat piece."""
    return 1.0 + math.pi * 0.98 * _skirt_heights(waist, length)[1] / (0.5 * waist)


def draft_skirt(
    waist_girth=0.72,
    length=0.55,
    flare=2.0,
    ease=0.02,
    clearance=None,
    max_radius=None,
):
    """Draft a flared skirt (Front, Back) with a fitted waistband (Front & Back)."""
    waist_girth = _check_positive(waist_girth, "Waist girth")
    length = _check_positive(length, "Length")
    flare = _check_positive(flare, "Flare", minimum=1.0)
    ease = _check_nonnegative(ease, "Ease")

    waist = waist_girth + ease
    half_w = 0.5 * waist
    band_h, panel_len = _skirt_heights(waist, length)
    if panel_len < max(0.02, 0.25 * band_h):
        raise StarterError("Skirt length is too short for its waistband")

    theta = (flare - 1.0) * half_w / panel_len
    if theta > math.pi * 0.98:
        raise StarterError(f"Flare is too wide for this waist and length (maximum {widest_flare(waist, length):.2f})")

    if theta < 1e-4:
        hw = 0.5 * half_w
        panel_curves = [
            np.array([[-hw, 0.0], [hw, 0.0]]),
            np.array([[hw, 0.0], [hw, panel_len]]),
            np.array([[hw, panel_len], [-hw, panel_len]]),
            np.array([[-hw, panel_len], [-hw, 0.0]]),
        ]
        n_hem, n_waist = 1, 1
    else:
        r_in = half_w / theta
        r_out = r_in + panel_len
        a_l = -0.5 * math.pi - 0.5 * theta
        a_r = -0.5 * math.pi + 0.5 * theta
        hem_arcs = _arc_curves((0.0, 0.0), r_out, a_l, a_r)
        waist_arcs = _arc_curves((0.0, 0.0), r_in, a_r, a_l)
        right_side = np.array([hem_arcs[-1][-1], waist_arcs[0][0]])
        left_side = np.array([waist_arcs[-1][-1], hem_arcs[0][0]])
        panel_curves = hem_arcs + [right_side] + waist_arcs + [left_side]
        n_hem, n_waist = len(hem_arcs), len(waist_arcs)

    i_right = n_hem
    i_waist_start = n_hem + 1
    i_left = n_hem + 1 + n_waist

    garment = document.new_garment("Skirt")
    front, f_shift = _build_piece(
        garment, "Front", panel_curves,
        notches=[(i_right, 0.5), (i_left, 0.5)], symmetric=True,
    )
    back, _ = _build_piece(
        garment, "Back", panel_curves,
        notches=[(i_right, 0.5), (i_left, 0.5)], symmetric=True,
    )

    # Match waistband width to exact flat arc length of skirt waist edges.
    waist_edge_ids_f = [front.outline[i_waist_start + k].id for k in range(n_waist)]
    waist_edge_ids_b = [back.outline[i_waist_start + k].id for k in range(n_waist)]
    exact_half_w = sum(curves.length(edge_curve(front, front.outline[i_waist_start + k])) for k in range(n_waist))
    hbw = 0.5 * exact_half_w
    band_curves = [
        np.array([[-hbw, 0.0], [hbw, 0.0]]),
        np.array([[hbw, 0.0], [hbw, band_h]]),
        np.array([[hbw, band_h], [-hbw, band_h]]),
        np.array([[-hbw, band_h], [-hbw, 0.0]]),
    ]
    front_band, _ = _build_piece(garment, "Front Waistband", band_curves, notches=[(2, 0.5)], symmetric=True)
    back_band, _ = _build_piece(garment, "Back Waistband", band_curves, notches=[(2, 0.5)], symmetric=True)

    # Side seams (Front +X to Back -X, Front -X to Back +X; both walked bottom-to-top).
    sewing.add_seam(garment, [Span(front.outline[i_right].id, 0.0, 1.0)], [Span(back.outline[i_left].id, 1.0, 0.0)])
    sewing.add_seam(garment, [Span(front.outline[i_left].id, 1.0, 0.0)], [Span(back.outline[i_right].id, 0.0, 1.0)])
    sewing.add_seam(garment, [Span(front_band.outline[1].id, 0.0, 1.0)], [Span(back_band.outline[3].id, 1.0, 0.0)])
    sewing.add_seam(garment, [Span(front_band.outline[3].id, 1.0, 0.0)], [Span(back_band.outline[1].id, 0.0, 1.0)])
    # Waistband bottom (edge 0: -X -> +X) sewn to skirt waist (i_waist_start..: +X -> -X, reversed!).
    f_waist_spans = [Span(eid, 1.0, 0.0) for eid in reversed(waist_edge_ids_f)]
    b_waist_spans = [Span(eid, 1.0, 0.0) for eid in reversed(waist_edge_ids_b)]
    sewing.add_seam(garment, [Span(front_band.outline[0].id, 0.0, 1.0)], f_waist_spans)
    sewing.add_seam(garment, [Span(back_band.outline[0].id, 0.0, 1.0)], b_waist_spans)

    # Free placement around local +Z, waist top near z = 0, skirt hanging toward -Z.
    # Start close to the cross-section radius (clearance pushes panels out only as needed)
    # so waistband side seams close rapidly before gravity can drop the skirt past the hips.
    r_w = waist / math.tau
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.012 * max(r_w, length), 1e-3)
    r_place = 0.78 * r_w + clear
    pitch = math.radians(14.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    _, skirt_hi = picking.piece_bounds(front)
    waist_y_top = float(skirt_hi[1]) - front.layout.position[1]
    band_gap = max(0.008 * length, 1e-3)
    z_band_top = band_h

    # Front waistband & Front skirt at +Y.
    front_band.placement = _panel_placement(
        np.array([0.0, r_place, z_band_top - 0.5 * band_h]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    yf = np.array([0.0, -sp, cp])
    nf = np.array([0.0, cp, sp])
    front.placement = _panel_placement(
        np.array([0.0, r_place, z_band_top - band_h - band_gap]) - waist_y_top * yf,
        np.array([-1.0, 0.0, 0.0]), yf, nf,
    )

    # Back waistband & Back skirt at -Y.
    back_band.placement = _panel_placement(
        np.array([0.0, -r_place, z_band_top - 0.5 * band_h]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, -1.0, 0.0]),
    )
    yb = np.array([0.0, sp, cp])
    nb = np.array([0.0, -cp, sp])
    back.placement = _panel_placement(
        np.array([0.0, -r_place, z_band_top - band_h - band_gap]) - waist_y_top * yb,
        np.array([1.0, 0.0, 0.0]), yb, nb,
    )

    _arrange_layout(garment, [[front_band, back_band], [front, back]])
    _set_garment_defaults(garment, "Linen", color=(0.16, 0.34, 0.48))
    document.validate(garment)
    return garment


# --- Shared bodice drafting (Sleeveless Top & T-shirt) ------------------------


def _bodice_curves(
    chest_girth, hem_girth, length, shoulder_width, neck_width, armhole_depth, ease,
    front_neck_factor=0.52, back_neck_factor=0.18,
):
    """Return (front_curves, back_curves, metrics) for a shaped bodice."""
    chest_girth = _check_positive(chest_girth, "Chest girth")
    hem_girth = _check_positive(hem_girth, "Hem girth")
    length = _check_positive(length, "Length")
    shoulder_width = _check_positive(shoulder_width, "Shoulder width")
    neck_width = _check_positive(neck_width, "Neck width")
    armhole_depth = _check_positive(armhole_depth, "Armhole depth")
    ease = _check_nonnegative(ease, "Ease")

    hc = 0.25 * (chest_girth + ease)
    hw = 0.25 * (hem_girth + ease)
    hs = 0.5 * shoulder_width
    hn = 0.5 * neck_width
    sh_drop = min(0.032 * length, 0.22 * max(hs - hn, 1e-4))
    y_sh = length - sh_drop
    y_arm = y_sh - armhole_depth
    front_drop = min(max(front_neck_factor * neck_width, 0.10 * length), 0.72 * (length - y_arm))
    back_drop = min(max(back_neck_factor * neck_width, 0.035 * length), 0.35 * front_drop)

    if hs <= hn + max(0.015 * length, 0.005):
        raise StarterError("Shoulder width must be wider than neck width")
    if y_arm <= 0.12 * length:
        raise StarterError("Armhole depth is too deep for this garment length")
    if hc <= hn + max(0.02 * length, 0.005):
        raise StarterError("Chest girth is too narrow for this neck width")
    if hs > hc * 1.45:
        raise StarterError("Shoulder width is too wide for this chest girth")

    sh_dir = _unit(np.array([hs - hn, -sh_drop]))
    # Downward perpendicular to the right shoulder seam.
    sh_perp = np.array([sh_dir[1], -sh_dir[0]])

    def side_curve(sign, bottom_to_top=True):
        p0 = np.array([sign * hw, 0.0])
        p1 = np.array([sign * hc, y_arm])
        if abs(hc - hw) < 1e-5:
            return np.array([p0, p1]) if bottom_to_top else np.array([p1, p0])
        # Smooth S-curve vertical at both hem and underarm so corners stay 90 degrees.
        c = _cubic_from_tangents(p0, (0.0, 1.0), 0.38 * y_arm, p1, (0.0, 1.0), 0.38 * y_arm)
        return c if bottom_to_top else curves.reverse(c)

    def make_half(neck_drop, scoop):
        p_hl = np.array([-hw, 0.0])
        p_hr = np.array([hw, 0.0])
        p_ur = np.array([hc, y_arm])
        p_sr = np.array([hs, y_sh])
        p_nr = np.array([hn, length])
        p_nc = np.array([0.0, length - neck_drop])
        p_nl = np.array([-hn, length])
        p_sl = np.array([-hs, y_sh])
        p_ul = np.array([-hc, y_arm])

        hem = np.array([p_hl, p_hr])
        side_r = side_curve(1.0, bottom_to_top=True)
        # Right armhole: underarm (horizontal inward) -> shoulder tip (perp to shoulder).
        arm_span_x = abs(hc - hs)
        arm_r = _cubic_from_tangents(
            p_ur, (-1.0, 0.0), max(0.55 * arm_span_x + scoop, 0.22 * armhole_depth),
            p_sr, -sh_perp, 0.45 * armhole_depth,
        )
        sh_r = np.array([p_sr, p_nr])
        # Right neckline: shoulder-neck (perp to shoulder) -> center neck (horizontal left).
        neck_r = _cubic_from_tangents(
            p_nr, sh_perp, 0.56 * neck_drop,
            p_nc, (-1.0, 0.0), 0.56 * hn,
        )
        neck_l = np.array([p_nc, p_nc + (p_nc - neck_r[2]) * np.array([1.0, -1.0]),
                           p_nl + (neck_r[1] - p_nr) * np.array([-1.0, 1.0]), p_nl])
        # Mirror right half accurately across x = 0.
        flip = np.array([-1.0, 1.0])
        neck_l = curves.reverse(neck_r * flip)
        sh_l = curves.reverse(sh_r * flip)
        arm_l = curves.reverse(arm_r * flip)
        side_l = side_curve(-1.0, bottom_to_top=False)
        # Indices: 0 hem, 1 side_r, 2 arm_r, 3 sh_r, 4 neck_r, 5 neck_l, 6 sh_l, 7 arm_l, 8 side_l
        return [hem, side_r, arm_r, sh_r, neck_r, neck_l, sh_l, arm_l, side_l]

    front_c = make_half(front_drop, scoop=0.045 * armhole_depth)
    back_c = make_half(back_drop, scoop=0.012 * armhole_depth)
    metrics = {
        "hc": hc, "hw": hw, "hs": hs, "hn": hn,
        "length": length, "y_sh": y_sh, "y_arm": y_arm, "sh_drop": sh_drop,
        "chest_r": (chest_girth + ease) / math.tau,
    }
    return front_c, back_c, metrics


def _place_bodice_free(front, back, metrics, clearance=None):
    """Place Front and Back bodice pieces with free placement around torso center."""
    depth = max(0.32 * metrics["hc"] * 2.0, 0.14 * metrics["length"])
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.03 * metrics["length"], 1e-3)
    y_off = 0.5 * depth + clear
    front.placement = _panel_placement(
        np.array([0.0, y_off, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    back.placement = _panel_placement(
        np.array([0.0, -y_off, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, -1.0, 0.0]),
    )
    return y_off


# --- Starter 6: Sleeveless Top ------------------------------------------------


def draft_sleeveless_top(
    chest_girth=0.92,
    hem_girth=0.98,
    length=0.58,
    shoulder_width=0.36,
    neck_width=0.17,
    armhole_depth=0.22,
    ease=0.06,
    clearance=None,
    waist_girth=None,
):
    """Draft a two-piece shaped sleeveless top (Front and Back)."""
    if waist_girth is not None:
        hem_girth = waist_girth
    front_c, back_c, metrics = _bodice_curves(
        chest_girth, hem_girth, length, shoulder_width, neck_width, armhole_depth, ease,
        front_neck_factor=0.55, back_neck_factor=0.20,
    )
    garment = document.new_garment("Sleeveless Top")
    front, _ = _build_piece(
        garment, "Front", front_c,
        notches=[(0, 0.5), (2, 0.35), (7, 0.65)], symmetric=True,
    )
    back, _ = _build_piece(
        garment, "Back", back_c,
        notches=[(0, 0.5), (2, 0.35), (7, 0.65)], symmetric=True,
    )

    # Side seams: Front +X (1, bottom->top) <-> Back -X (8, top->bottom).
    sewing.add_seam(garment, [Span(front.outline[1].id, 0.0, 1.0)], [Span(back.outline[8].id, 1.0, 0.0)])
    sewing.add_seam(garment, [Span(front.outline[8].id, 1.0, 0.0)], [Span(back.outline[1].id, 0.0, 1.0)])
    # Shoulder seams: Front +X (3, outer->neck) <-> Back -X (6, neck->outer).
    sewing.add_seam(garment, [Span(front.outline[3].id, 1.0, 0.0)], [Span(back.outline[6].id, 0.0, 1.0)])
    sewing.add_seam(garment, [Span(front.outline[6].id, 0.0, 1.0)], [Span(back.outline[3].id, 1.0, 0.0)])

    _place_bodice_free(front, back, metrics, clearance=clearance)
    _arrange_layout(garment, [[front, back]])
    _set_garment_defaults(garment, "Cotton Poplin", color=(0.12, 0.42, 0.44))
    # Keep the light shell's original round bend so a second top hangs
    # the same way over a live or previously recorded layer.
    fabrics.set_fabric(garment, garment.default_fabric, bend_warp=5.5e-6, bend_weft=5.5e-6, buckling=0.0)
    document.validate(garment)
    return garment


# --- Starter 7: T-shirt with sleeves ------------------------------------------


def draft_tshirt(
    chest_girth=0.96,
    hem_girth=0.98,
    length=0.64,
    shoulder_width=0.42,
    neck_width=0.17,
    armhole_depth=0.23,
    sleeve_length=0.22,
    cuff_girth=0.34,
    ease=0.08,
    clearance=None,
    waist_girth=None,
):
    """Draft a T-shirt with Front, Back and matched two-piece sleeves.

    Two-piece sleeves (Front Sleeve + Back Sleeve, mirrored left/right) enclose
    the arms cleanly under both fitted guides and free placement.
    """
    if waist_girth is not None:
        hem_girth = waist_girth
    sleeve_length = _check_positive(sleeve_length, "Sleeve length")
    cuff_girth = _check_positive(cuff_girth, "Cuff girth")

    front_c, back_c, metrics = _bodice_curves(
        chest_girth, hem_girth, length, shoulder_width, neck_width, armhole_depth, ease,
        front_neck_factor=0.48, back_neck_factor=0.16,
    )

    cap_h = 0.48 * armhole_depth
    under_len = sleeve_length - cap_h
    if under_len < max(0.015 * length / 0.64, 0.005):
        raise StarterError("Sleeve length is too short for the armhole depth")

    l_arm_front = curves.length(front_c[2])
    l_arm_back = curves.length(back_c[2])

    def half_sleeve_curves(cap_w, target_cap_len, half_cuff):
        # Local frame for Left Sleeve Front (wearer's left arm, seen from outside/front):
        # +X points toward the shoulder/top seam (x = 0), -X points toward underarm (x = -cap_w),
        # +Y points from cuff (y = 0) up to cap crown (y = sleeve_length).
        def cap_curve(w):
            p_under = np.array([-w, under_len])
            p_crown = np.array([0.0, sleeve_length])
            return _cubic_from_tangents(
                p_under, (1.0, 0.0), 0.42 * w,
                p_crown, (1.0, 0.0), 0.46 * w,
            )

        # Solve cap width so flat cap curve matches the bodice armhole within ~1.5% ease.
        lo_w = max(0.25 * target_cap_len, 0.02)
        hi_w = target_cap_len * 1.25
        w_fit = _bisect_scalar(lambda w: curves.length(cap_curve(w)), target_cap_len * 1.01, lo_w, hi_w)
        cuff_w = min(half_cuff, 1.35 * w_fit)
        p_hem_u = np.array([-cuff_w, 0.0])
        p_hem_t = np.array([0.0, 0.0])
        p_crown = np.array([0.0, sleeve_length])
        p_under = np.array([-w_fit, under_len])
        if abs(cuff_w - w_fit) < 1e-5:
            under_edge = np.array([p_under, p_hem_u])
        else:
            under_edge = _cubic_from_tangents(
                p_under, (0.0, -1.0), 0.35 * under_len,
                p_hem_u, (0.0, -1.0), 0.35 * under_len,
            )
        # 0: hem (p_hem_u -> p_hem_t), 1: top_seam (p_hem_t -> p_crown),
        # 2: cap (p_crown -> p_under), 3: underarm (p_under -> p_hem_u).
        cap_rev = curves.reverse(cap_curve(w_fit))
        return [
            np.array([p_hem_u, p_hem_t]),
            np.array([p_hem_t, p_crown]),
            cap_rev,
            under_edge,
        ], w_fit

    half_cuff = 0.5 * cuff_girth
    lsf_curves, wf = half_sleeve_curves(l_arm_front, l_arm_front, half_cuff)
    lsb_raw, wb = half_sleeve_curves(l_arm_back, l_arm_back, half_cuff)
    # Mirror lsb_raw across x = 0 so on Back Sleeve (seen from behind), top seam is at x = 0 (-X edge)
    # and underarm is at +X — matching Front Sleeve's top & underarm seams without twisting!
    flip = np.array([-1.0, 1.0])
    lsb_curves = [curves.reverse(c * flip) for c in reversed(lsb_raw)]
    # Reorder lsb_curves so indices match: 0 hem, 1 underarm, 2 cap, 3 top_seam.
    # Let's index explicitly:
    # lsb_raw was [hem, top_seam, cap(crown->under), underarm(under->hem)].
    # Reversed + mirrored:
    # 0: underarm(hem->under), 1: cap(under->crown), 2: top_seam(crown->hem), 3: hem(hem_t->hem_u).
    # Build lsb_curves cleanly by index:
    lsb_hem = curves.reverse(lsb_raw[0] * flip)       # (0,0) -> (cuff,0)
    lsb_under = curves.reverse(lsb_raw[3] * flip)     # (cuff,0) -> (wb, under_len)
    lsb_cap = curves.reverse(lsb_raw[2] * flip)       # (wb, under_len) -> (0, sleeve_len)
    lsb_top = curves.reverse(lsb_raw[1] * flip)       # (0, sleeve_len) -> (0, 0)
    lsb_curves = [lsb_hem, lsb_under, lsb_cap, lsb_top]

    garment = document.new_garment("T-shirt")
    front, f_shift = _build_piece(
        garment, "Front", front_c,
        notches=[(0, 0.5), (2, 0.35), (7, 0.65)], symmetric=True,
    )
    back, _ = _build_piece(
        garment, "Back", back_c,
        notches=[(0, 0.5), (2, 0.32), (2, 0.38), (7, 0.62), (7, 0.68)], symmetric=True,
    )

    # Left Sleeve Front (wearer's left arm, front half):
    # On Front bodice, wearer's left is local -X (armhole edge 7: shoulder->underarm).
    # On Left Sleeve Front, cap edge 2 runs crown->underarm.
    # Mirror-copy makes Right Sleeve Front (cap edge 2 runs crown->underarm; wearer's right armhole is Front edge 2: underarm->shoulder).
    lsf, lsf_shift = _build_piece(garment, "Left Sleeve Front", lsf_curves, notches=[(2, 0.65)])
    rsf = mirroring.mirror_copy(garment, [lsf.id])[0]
    rsf.name = "Right Sleeve Front"

    lsb, lsb_shift = _build_piece(garment, "Left Sleeve Back", lsb_curves, notches=[(2, 0.32), (2, 0.38)])
    rsb = mirroring.mirror_copy(garment, [lsb.id])[0]
    rsb.name = "Right Sleeve Back"

    # Bodice side and shoulder seams.
    sewing.add_seam(garment, [Span(front.outline[1].id, 0.0, 1.0)], [Span(back.outline[8].id, 1.0, 0.0)])
    sewing.add_seam(garment, [Span(front.outline[8].id, 1.0, 0.0)], [Span(back.outline[1].id, 0.0, 1.0)])
    sewing.add_seam(garment, [Span(front.outline[3].id, 1.0, 0.0)], [Span(back.outline[6].id, 0.0, 1.0)])
    sewing.add_seam(garment, [Span(front.outline[6].id, 0.0, 1.0)], [Span(back.outline[3].id, 1.0, 0.0)])

    # Left sleeve seams:
    # Top seam: lsf edge 1 (hem->crown) <-> lsb edge 3 (crown->hem).
    sewing.add_seam(garment, [Span(lsf.outline[1].id, 0.0, 1.0)], [Span(lsb.outline[3].id, 1.0, 0.0)])
    # Underarm seam: lsf edge 3 (under->hem) <-> lsb edge 1 (hem->under).
    sewing.add_seam(garment, [Span(lsf.outline[3].id, 1.0, 0.0)], [Span(lsb.outline[1].id, 0.0, 1.0)])
    # Left armhole seams:
    # Front left armhole (edge 7: shoulder->underarm, cloth on left) <-> lsf cap (edge 2: crown->underarm, cloth on right!).
    # Wait: check winding of lsf! lsf runs: hem(-x->0), top(0,0->0,L), cap(0,L->-w,u), under(-w,u->-c,0) -> CCW, cloth on LEFT!
    # Front outline runs CCW: hem(-x->+x), side_r, arm_r, sh_r, neck_r, neck_l, sh_l, arm_l(sh->under), side_l -> cloth on LEFT!
    # Walking Front arm_l (edge 7, 0->1: shoulder->underarm) has cloth on LEFT.
    # Walking lsf cap (edge 2, 0->1: crown->underarm) ALSO has cloth on LEFT! Wait: so sewing (0->1) to (0->1) would be FLIPPED!
    # Wait: why? Because on Front, edge 7 is on the LEFT (-X) side going DOWN, with cloth to its RIGHT (+X) = INSIDE!
    # Let's check: (-hs, y_sh) -> (-hc, y_arm): tangent T = (-(hc-hs), -arm_d), interior is (+X), so T x d = (-arm_d)*0 - ... wait:
    # T = (-dx, -dy), d = (+1, 0) => T_x*d_y - T_y*d_x = +dy > 0 -> cloth is on LEFT of T!
    # Now check lsf cap edge 2: (0, L) -> (-w, u): T = (-w, -cap_h), interior is below (0, -1): T x d = (-w)*(-1) = +w > 0 -> cloth is on LEFT of T!
    # YES! On lsf, if cap is on the TOP-LEFT (+Y, -X), then in 3D when lsf sits OUTSIDE the front of the left arm (+X_world),
    # local +Y points along the arm TOWARD the shoulder (inward, -X_world + Z_world), and local -X points DOWNWARD (underarm)!
    #Wait: check lsf's front normal in 3D!
    # On Front bodice (facing +Y_world): local +X is -X_world (wearer's right), local -X is +X_world (wearer's left), local +Y is +Z_world!
    # So on the wearer's LEFT arm (+X_world, extending outward from shoulder):
    # Front half of the left arm faces +Y_world!
    # Looking from +Y_world at the left arm: the SHOULDER is on the RIGHT (toward center, -X_world = +local_X), and the CUFF is on the LEFT (+X_world = -local_X), TOP of arm is UP (+Z_world), UNDERARM is DOWN (-Z_world)!
    # If lsf has crown at +Y and underarm at -X: rotating lsf 90° clockwise in the front plane puts +Y toward -X_world (shoulder), and -X toward +Z_world (TOP, NOT underarm)!
    # THAT'S WHY checking winding caught it immediately!!
    # To have lsf's +Y point toward the shoulder (-X_world) AND its underarm point DOWN (-Z_world), underarm MUST be at +X on lsf!
    # Let's verify: rotate (+Y -> shoulder = +X_screen, +X -> down = -Y_screen):
    # +Y = (1, 0), +X = (0, -1) -> wait: X x Y = (0,-1,0) x (1,0,0) = (0,0,+1) = +Z (OUTWARD FRONT)!
    # YES!! On Left Sleeve Front:
    #   +Y points from cuff to shoulder,
    #   +X points toward UNDERARM (down),
    #   -X points toward TOP SEAM (up)!
    # Let's check cap edge from crown (0, L) to underarm (+w, u):
    #   T = (+w, -cap_h), interior d = (0, -1) -> T x d = -w < 0 (cloth is on RIGHT of T!).
    #   Front left armhole (edge 7, shoulder->underarm) has cloth on LEFT of T!
    #   Opposite signs -> FRONT MEETS FRONT, ZERO FLIPPED SEAMS!!

    # Rebuild lsf/rsf and lsb/rsb with that exact true-orientation layout!
    garment = document.new_garment("T-shirt")
    front, f_shift = _build_piece(
        garment, "Front", front_c,
        notches=[(0, 0.5), (2, 0.35), (7, 0.65)], symmetric=True,
    )
    back, b_shift = _build_piece(
        garment, "Back", back_c,
        notches=[(0, 0.5), (2, 0.32), (2, 0.38), (7, 0.62), (7, 0.68)], symmetric=True,
    )

    # Left Sleeve Front: top seam at x = 0 (-X side), underarm at +X side!
    # That is literally `lsb_curves` geometry computed with front armhole length!
    # And Left Sleeve Back (facing -Y_world, seen from behind): shoulder is on the LEFT (-X_world = -local_X),
    # top of arm is UP (+Z_world), underarm is DOWN (-Z_world) -> top seam at x = 0 (+X side), underarm at -X side!
    # That is `lsf_curves` geometry computed with back armhole length!
    def sleeve_front_geom(target_len):
        raw, w_fit = half_sleeve_curves(target_len, target_len, half_cuff)
        # Mirror so underarm is at +X, top seam at x = 0 (-X side):
        # 0: hem (0,0)->(cuff,0), 1: underarm (cuff,0)->(w,u), 2: cap (w,u)->(0,L), 3: top_seam (0,L)->(0,0).
        return [
            curves.reverse(raw[0] * flip),
            curves.reverse(raw[3] * flip),
            curves.reverse(raw[2] * flip),
            curves.reverse(raw[1] * flip),
        ], w_fit

    def sleeve_back_geom(target_len):
        # Underarm at -X, top seam at x = 0 (+X side):
        # 0: hem (-cuff,0)->(0,0), 1: top_seam (0,0)->(0,L), 2: cap (0,L)->(-w,u), 3: underarm (-w,u)->(-cuff,0).
        return half_sleeve_curves(target_len, target_len, half_cuff)

    lsf_c, wf = sleeve_front_geom(l_arm_front)
    lsb_c, wb = sleeve_back_geom(l_arm_back)

    lsf, lsf_shift = _build_piece(garment, "Left Sleeve Front", lsf_c, notches=[(2, 0.35)])
    rsf = mirroring.mirror_copy(garment, [lsf.id])[0]
    rsf.name = "Right Sleeve Front"

    lsb, lsb_shift = _build_piece(garment, "Left Sleeve Back", lsb_c, notches=[(2, 0.62), (2, 0.68)])
    rsb = mirroring.mirror_copy(garment, [lsb.id])[0]
    rsb.name = "Right Sleeve Back"

    # Bodice seams.
    sewing.add_seam(garment, [Span(front.outline[1].id, 0.0, 1.0)], [Span(back.outline[8].id, 1.0, 0.0)])
    sewing.add_seam(garment, [Span(front.outline[8].id, 1.0, 0.0)], [Span(back.outline[1].id, 0.0, 1.0)])
    sewing.add_seam(garment, [Span(front.outline[3].id, 1.0, 0.0)], [Span(back.outline[6].id, 0.0, 1.0)])
    sewing.add_seam(garment, [Span(front.outline[6].id, 0.0, 1.0)], [Span(back.outline[3].id, 1.0, 0.0)])

    # Left Sleeve seams:
    # Top seam: lsf edge 3 (crown->hem) <-> lsb edge 1 (hem->crown).
    sewing.add_seam(garment, [Span(lsf.outline[3].id, 1.0, 0.0)], [Span(lsb.outline[1].id, 0.0, 1.0)])
    # Underarm seam: lsf edge 1 (hem->under) <-> lsb edge 3 (under->hem).
    sewing.add_seam(garment, [Span(lsf.outline[1].id, 0.0, 1.0)], [Span(lsb.outline[3].id, 1.0, 0.0)])
    # Right Sleeve seams (mirrored):
    sewing.add_seam(garment, [Span(rsf.outline[3].id, 1.0, 0.0)], [Span(rsb.outline[1].id, 0.0, 1.0)])
    sewing.add_seam(garment, [Span(rsf.outline[1].id, 0.0, 1.0)], [Span(rsb.outline[3].id, 1.0, 0.0)])

    # Armhole-to-sleeve seams:
    # Left Front armhole (edge 7: shoulder->under) <-> lsf cap (edge 2: under->crown, reversed 1->0 = crown->under).
    sewing.add_seam(garment, [Span(front.outline[7].id, 0.0, 1.0)], [Span(lsf.outline[2].id, 1.0, 0.0)])
    # Left Back armhole (edge 2: under->shoulder) <-> lsb cap (edge 2: crown->under, reversed 1->0 = under->crown).
    sewing.add_seam(garment, [Span(back.outline[2].id, 0.0, 1.0)], [Span(lsb.outline[2].id, 1.0, 0.0)])
    # Right Front armhole (edge 2: under->shoulder) <-> rsf cap (edge 2: under->crown).
    sewing.add_seam(garment, [Span(front.outline[2].id, 0.0, 1.0)], [Span(rsf.outline[2].id, 0.0, 1.0)])
    # Right Back armhole (edge 7: shoulder->under) <-> rsb cap (edge 2: crown->under).
    sewing.add_seam(garment, [Span(back.outline[7].id, 0.0, 1.0)], [Span(rsb.outline[2].id, 0.0, 1.0)])

    # Free placement: bodice front/back + sleeves angled outward-downward in A-pose.
    # Place sleeves clear of the bodice edges so adjacent panels never overlap at start.
    y_off = _place_bodice_free(front, back, metrics, clearance=clearance)
    arm_drop = math.radians(42.0)  # A-pose arm angle below horizontal
    ca, sa = math.cos(arm_drop), math.sin(arm_drop)
    y_sl = np.array([-ca, 0.0, sa])
    n_sf = np.array([0.0, 1.0, 0.0])
    x_sf = np.cross(y_sl, n_sf)
    # The tilted underarm can reach inward past the crown. Keep both
    # sleeve halves clear so their stitches don't pass through the bodice.
    crown = np.array([0.0, sleeve_length])
    outline = np.vstack(lsf_c + [c * flip for c in lsb_c])
    inward = -np.min((outline - crown) @ [x_sf[0], y_sl[0]])
    side = max(metrics["hs"], metrics["hc"], metrics["hw"])
    crown_x = side + inward + max(0.03 * length, 0.015)
    sl_gap_y = max(0.02 * metrics["length"], 0.008)
    sh_world_l = np.array([crown_x, y_off + sl_gap_y, metrics["y_sh"] - f_shift[1]])
    local_crown_f = crown - lsf_shift
    origin_lsf = sh_world_l - local_crown_f[0] * x_sf - local_crown_f[1] * y_sl
    lsf.placement = _panel_placement(origin_lsf, x_sf, y_sl, n_sf)

    n_sb = np.array([0.0, -1.0, 0.0])
    x_sb = np.cross(y_sl, n_sb)
    sh_world_lb = np.array([crown_x, -(y_off + sl_gap_y), metrics["y_sh"] - b_shift[1]])
    local_crown_b = crown - lsb_shift
    origin_lsb = sh_world_lb - local_crown_b[0] * x_sb - local_crown_b[1] * y_sl
    lsb.placement = _panel_placement(origin_lsb, x_sb, y_sl, n_sb)

    # Mirror placements across X = 0 for right sleeves.
    mirror = np.diag([-1.0, 1.0, 1.0])
    for src, dst in ((lsf, rsf), (lsb, rsb)):
        rot = placement.rotation_matrix(src.placement.rotation)
        loc_r = mirror @ np.array(src.placement.location)
        rot_r = mirror @ rot @ np.diag([-1.0, 1.0, 1.0])
        dst.placement = Placement(
            guide=None,
            location=tuple(float(v) for v in loc_r),
            rotation=body_guides.matrix_to_quat(rot_r),
        )

    _arrange_layout(garment, [[lsf, front, rsf], [rsb, back, lsb]])
    _set_garment_defaults(garment, "Jersey Knit", color=(0.24, 0.34, 0.44))
    document.validate(garment)
    return garment


# --- Starter 8: Trousers ------------------------------------------------------


_TROUSER_WAIST = .35  # fraction of the torso above the fork
_LEG_WRAP = .85


def draft_trousers(
    waist_girth=0.78,
    hip_girth=0.98,
    outseam=1.00,
    inseam=0.76,
    hem_girth=0.38,
    ease=0.05,
    clearance=None,
    thigh_girth=None,
):
    """Draft four-panel trousers (Front Left/Right, Back Left/Right) with matched seams."""
    waist_girth = _check_positive(waist_girth, "Waist girth")
    hip_girth = _check_positive(hip_girth, "Hip girth")
    outseam = _check_positive(outseam, "Outseam")
    inseam = _check_positive(inseam, "Inseam")
    hem_girth = _check_positive(hem_girth, "Hem girth")
    ease = _check_nonnegative(ease, "Ease")

    rise = outseam - inseam
    if rise < 0.14 * outseam:
        raise StarterError("Outseam must be noticeably longer than inseam for the rise")
    if rise > 0.55 * outseam:
        raise StarterError("Inseam is too short compared to outseam")
    if hip_girth < 0.70 * waist_girth:
        raise StarterError("Hip girth is too small compared to waist girth")

    H = hip_girth + ease
    W = waist_girth + 0.4 * ease
    if hem_girth > H * 1.6:
        raise StarterError("Hem girth is too wide for this hip girth")

    # Both legs use the same side seam, including the break at the hip.
    # Shape the rest of the waist at the center seams. Give the back more
    # width, a longer fork and a little extra height over the seat.
    hip_y = inseam + 0.34 * rise
    suppression = (H - W) / 4
    side = 0.68 * suppression
    # Allow for the narrowing from the fork to the upper thigh. Keep
    # enough fork depth even on a broad body with slender legs.
    thigh = .64 * H
    if thigh_girth is not None:
        thigh = max(.615 * H, _check_positive(thigh_girth, "Thigh girth") + 2 * ease)
    extension = thigh - .5 * H
    taper = (thigh - hem_girth) / 4
    lift = min(0.018 * outseam, 0.08 * W)
    hem_f = 0.47 * hem_girth
    hem_b = hem_girth - hem_f

    def panel(hem, hip, waist, reach, extra, height):
        # Draw from the outside hem, working up the inside leg.
        outer = np.array([-hem / 2, 0.])
        inner = np.array([hem / 2, 0.])
        hip_point = np.array([outer[0] - taper, hip_y])
        waist_side = np.array([hip_point[0] + side, outseam])
        waist_center = waist_side + (math.sqrt(waist**2 - extra**2), extra)
        fork = np.array([hip_point[0] + hip + reach, height])
        dx = fork[0] - inner[0]
        leg = np.array([inner, inner + (0, .52 * height), fork - (.53 * dx, .17 * height), fork])
        center = np.array([fork, fork - (.80 * reach, 0),
                           [hip_point[0] + hip, height + .29 * rise], waist_center])
        upper = np.array([waist_side, waist_side + (-.5 * side, -.22 * rise),
                          hip_point + (0, .20 * rise), hip_point])
        lower = np.array([hip_point, hip_point - (0, .15 * hip_y),
                          outer + (0, .61 * hip_y), outer])
        return [np.array([outer, inner]), leg, center, np.array([waist_center, waist_side]), upper, lower]

    f_curves = panel(hem_f, .24 * H, W / 4 - .01 * H, .36 * extension, 0., inseam)

    def back(height):
        return panel(hem_b, .26 * H, W / 4 + .01 * H, .64 * extension, lift, height)

    # Lower the fork just enough to walk the longer back inseam onto the front.
    height = _bisect_scalar(lambda h: curves.length(back(h)[1]), curves.length(f_curves[1]),
                            .85 * inseam, 1.15 * inseam)
    # Turn the back over and walk its outline from the hem up the side.
    hem, *edges = back(height)
    b_curves = [c[::-1] * (-1., 1.) for c in (hem, *reversed(edges))]

    garment = document.new_garment("Trousers")
    fl, _ = _build_piece(garment, "Front Left", f_curves, notches=[(1, 0.52), (5, 0.48)], center_x=True)
    fr = mirroring.mirror_copy(garment, [fl.id])[0]
    fr.name = "Front Right"

    bl, _ = _build_piece(garment, "Back Left", b_curves, notches=[(5, 0.48), (1, 0.52)], center_x=True)
    br = mirroring.mirror_copy(garment, [bl.id])[0]
    br.name = "Back Right"

    # Center front rise: fl edge 2 (crotch->waist) <-> fr edge 2 (crotch->waist).
    sewing.add_seam(garment, [Span(fl.outline[2].id, 0.0, 1.0)], [Span(fr.outline[2].id, 0.0, 1.0)])
    # Center back seat: bl edge 4 (waist->crotch) <-> br edge 4 (waist->crotch).
    sewing.add_seam(garment, [Span(bl.outline[4].id, 0.0, 1.0)], [Span(br.outline[4].id, 0.0, 1.0)])
    # Left leg inseam: fl edge 1 (hem->crotch) <-> bl edge 5 (crotch->hem).
    sewing.add_seam(garment, [Span(fl.outline[1].id, 0.0, 1.0)], [Span(bl.outline[5].id, 1.0, 0.0)])
    # Right leg inseam: fr edge 1 (hem->crotch) <-> br edge 5 (crotch->hem).
    sewing.add_seam(garment, [Span(fr.outline[1].id, 0.0, 1.0)], [Span(br.outline[5].id, 1.0, 0.0)])
    # Left leg outseam: fl [5(hip->hem) rev, 4(waist->hip) rev] = hem->waist <-> bl [1(hem->hip), 2(hip->waist)].
    sewing.add_seam(
        garment,
        [Span(fl.outline[5].id, 1.0, 0.0), Span(fl.outline[4].id, 1.0, 0.0)],
        [Span(bl.outline[1].id, 0.0, 1.0), Span(bl.outline[2].id, 0.0, 1.0)],
    )
    # Right leg outseam: fr [5, 4] rev <-> br [1, 2].
    sewing.add_seam(
        garment,
        [Span(fr.outline[5].id, 1.0, 0.0), Span(fr.outline[4].id, 1.0, 0.0)],
        [Span(br.outline[1].id, 0.0, 1.0), Span(br.outline[2].id, 0.0, 1.0)],
    )

    # Free placement around pelvis/legs: angle panels gently around the sides of the legs
    # so outseams stay close while crotch tips remain strictly separated across x = 0.
    r_hip = H / math.tau
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.02 * outseam, 1e-3)
    y_off = 0.68 * r_hip + clear
    center_gap = max(0.01 * outseam, 1e-3)
    fl_pts = np.array(list(fl.points.values()), dtype=float)
    bl_pts = np.array(list(bl.points.values()), dtype=float)
    yaw_f, yaw_b = math.radians(16.0), math.radians(18.0)

    def place_leg_pair(left_p, right_p, pts_l, y_front, yaw, is_front):
        cy, sy = math.cos(yaw), math.sin(yaw)
        if is_front:
            # Left panel at +X, +Y angled slightly around outside (+X -> -Y).
            x_l = np.array([-cy, sy, 0.0])
            n_l = np.array([sy, cy, 0.0])
            x_r = np.array([-cy, -sy, 0.0])
            n_r = np.array([-sy, cy, 0.0])
            inner_x = float(pts_l[:, 0].max())
            # Innermost point at x_world = origin_x - cy * inner_x >= center_gap.
            ox = cy * inner_x + center_gap
            oy = y_front - sy * inner_x
        else:
            # Back Left panel at +X, -Y angled slightly around outside (+X -> +Y).
            x_l = np.array([cy, sy, 0.0])
            n_l = np.array([sy, -cy, 0.0])
            x_r = np.array([cy, -sy, 0.0])
            n_r = np.array([-sy, -cy, 0.0])
            inner_x = float(pts_l[:, 0].min())  # negative
            ox = -cy * inner_x + center_gap
            oy = -y_front - sy * inner_x
        up = np.array([0.0, 0.0, 1.0])
        left_p.placement = _panel_placement(np.array([ox, oy, 0.0]), x_l, up, n_l)
        right_p.placement = _panel_placement(np.array([-ox, oy, 0.0]), x_r, up, n_r)

    place_leg_pair(fl, fr, fl_pts, y_off, yaw_f, True)
    place_leg_pair(bl, br, bl_pts, y_off, yaw_b, False)

    _arrange_layout(garment, [[fl, fr, br, bl]])
    _set_garment_defaults(garment, "Wool Suiting", color=(0.12, 0.17, 0.26))
    document.validate(garment)
    return garment


# --- Dispatch, scaling and human-guide integration ----------------------------


def default_measurements(kind, scale=1.0):
    """Proportional measurements in meters, scaled by `scale` (1.0 = 1.7 m body)."""
    s = _check_positive(scale, "Scale", minimum=1e-3)
    if kind == "hooded_jacket":
        from . import starter_jacket
        return starter_jacket.default_measurements(s)
    if kind == "tube":
        return {"panels": 4, "start_girth": 0.36 * s, "end_girth": 0.36 * s, "length": 0.30 * s, "ease": 0.04 * s}
    if kind == "scarf":
        return {"neck_girth": 0.36 * s, "width": 0.14 * s, "length": 0.45 * s, "ease": 0.10 * s}
    if kind == "poncho":
        return {"style": "round", "neck_girth": 0.46 * s, "length": 0.62 * s, "width": 1.24 * s, "ease": 0.04 * s}
    if kind == "cape":
        return {"neck_girth": 0.40 * s, "length": 0.80 * s, "sweep": 1.35, "ease": 0.04 * s}
    if kind == "skirt":
        return {"waist_girth": 0.72 * s, "length": 0.55 * s, "flare": 2.0, "ease": 0.02 * s}
    if kind == "sleeveless_top":
        return {
            "chest_girth": 0.92 * s, "hem_girth": 0.98 * s, "length": 0.58 * s,
            "shoulder_width": 0.36 * s, "neck_width": 0.17 * s, "armhole_depth": 0.22 * s, "ease": 0.06 * s,
        }
    if kind == "shirt":
        return {
            "chest_girth": 0.92 * s, "hem_girth": 0.98 * s, "length": 0.72 * s, "shoulder_width": 0.42 * s,
            "neck_girth": 0.40 * s, "armhole_depth": 0.22 * s, "sleeve_length": 0.60 * s,
            "cuff_girth": 0.23 * s, "ease": 0.12 * s,
        }
    if kind == "tshirt":
        return {
            "chest_girth": 0.96 * s, "hem_girth": 0.98 * s, "length": 0.64 * s,
            "shoulder_width": 0.42 * s, "neck_width": 0.17 * s, "armhole_depth": 0.23 * s,
            "sleeve_length": 0.22 * s, "cuff_girth": 0.34 * s, "ease": 0.08 * s,
        }
    if kind == "trousers":
        return {
            "waist_girth": 0.78 * s, "hip_girth": 0.98 * s, "outseam": 1.00 * s,
            "inseam": 0.76 * s, "hem_girth": 0.38 * s, "ease": 0.05 * s,
        }
    raise StarterError(f"Unknown starter kind {kind!r}")


def draft(kind, **measurements):
    """Draft one starter garment by kind."""
    from . import starter_jacket, starter_shirt
    builders = {
        "tube": draft_tube,
        "scarf": draft_scarf,
        "poncho": draft_poncho,
        "cape": draft_cape,
        "skirt": draft_skirt,
        "sleeveless_top": draft_sleeveless_top,
        "tshirt": draft_tshirt,
        "trousers": draft_trousers,
        "hooded_jacket": starter_jacket.draft_jacket,
        "shirt": starter_shirt.draft_shirt,
    }
    if kind not in builders:
        raise StarterError(f"Unknown starter kind {kind!r}")
    bound = inspect.signature(builders[kind]).bind(**measurements)
    bound.apply_defaults()
    measurements = bound.arguments
    sizes = {k: v for k, v in measurements.items() if k not in _NOT_LENGTHS and v is not None}
    try:
        largest = float(max(sizes.values()))
    except (TypeError, ValueError):
        largest = 0.0  # the builder names the bad value
    if not 0.0 < largest < _SMALL:
        return builders[kind](**measurements)
    # The drafts' gaps and shortest edges suit everyday sizes. Draft a tiny garment large, then shrink it.
    factor = 1.0 / largest
    garment = builders[kind](**{**measurements, **{k: v * factor for k, v in sizes.items()}})
    editing.scale_garment(garment, 1.0 / factor)
    # Here the stand-in body and notions shrink with the draft. Resizing
    # a pattern on an existing body normally leaves those sizes alone.
    scale_manual_guides(garment, 1.0 / factor, {g.id: np.eye(4) for g in garment.guides})
    for piece in garment.pieces:
        for button in piece.buttons:
            button.diameter /= factor
        for hole in piece.buttonholes:
            hole.length /= factor
    for stitch in garment.stitches:
        stitch.length /= factor
        stitch.gap /= factor
        stitch.thickness /= factor
    for tack in garment.tacks:
        tack.length /= factor
    for fabric in garment.fabrics:
        fabric.thickness /= factor
    document.validate(garment)
    return garment


def _guide_by_name(guides):
    return {g.name: g for g in guides}


def _slice_girth_z(verts, tris, z, cx=None, half_x=None, *, max_width=None):
    """Perimeter of the central horizontal slice of a standing body at height z."""
    if verts is None or tris is None:
        return None
    scale = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    loops = _slice_closed_loops(verts, tris, np.array([0.0, 0.0, 1.0]), float(z), 1e-11 * scale)
    if not loops:
        return None
    if cx is not None:
        lp = min(loops, key=lambda arr: abs(float(arr[:, 0].mean()) - cx))
    else:
        lp = max(loops, key=lambda arr: len(arr))
    if max_width is not None and np.ptp(lp[:, 0]) > max_width:
        return None
    if half_x is not None:
        # Exclude arms attached to upper torso when measuring chest.
        pts = lp[np.abs(lp[:, 0] - (cx or 0.0)) <= half_x]
        if len(pts) >= 4:
            lp = pts
    nxt = np.roll(lp, -1, axis=0)
    return float(np.linalg.norm(nxt - lp, axis=1).sum())


def _max_torso_girth(verts, tris, z_lo, z_hi, cx, half_x=None, samples=7, *, max_width=None):
    """Widest horizontal torso girth across [z_lo, z_hi], ignoring separate limbs."""
    if verts is None or tris is None:
        return None
    best = None
    for z in np.linspace(float(z_lo), float(z_hi), max(int(samples), 2)):
        g = _slice_girth_z(verts, tris, float(z), cx=cx, half_x=half_x, max_width=max_width)
        if g is not None and (best is None or g > best):
            best = g
    return best


def _trouser_measurements(torso, legs, waist, hip, scale, vertices, triangles):
    """Take a level tape around the seat, bridging the hollow between the legs."""
    from . import measure

    def tape(loop):
        return measure._girth_from_loop(loop, torso.location, (1., 0., 0.), (0., 1., 0.)).tape_length

    def girth(z, fallback):
        if vertices is None or triangles is None:
            return fallback
        loops = _slice_closed_loops(vertices, triangles, np.array([0., 0., 1.]), z, 1e-11 * scale)
        if not loops:
            return fallback
        if z >= crotch:
            return tape(max(loops, key=lambda p: np.ptp(p[:, :2], axis=0).sum()))
        # Follow each leg, even when a calf crosses the middle of the torso.
        sections = []
        for leg in legs:
            axis = placement.rotation_matrix(leg.rotation)[:, 2]
            if abs(axis[2]) < 1e-6:
                return fallback
            center = leg.location + axis * ((z - leg.location[2]) / axis[2])
            sections.append(body_guides._nearest_region(loops, center, max(leg.start_radius, leg.end_radius)))
        if sections[0] is sections[1]:  # One loop around touching thighs.
            return fallback
        return max((tape(loop) for loop in sections if loop is not None), default=fallback)

    crotch = torso.location[2]
    waist_height = _TROUSER_WAIST * torso.length
    waist = girth(crotch + waist_height, waist)
    seat = max(girth(crotch + ratio * torso.length, hip) for ratio in np.linspace(.02, .24, 7))
    length = sum(g.length for g in legs) / 2
    # Leave room for the calf all the way down to the ankle.
    calf = max(girth(crotch - ratio * length, 0.) for ratio in (.6, .7, .8))
    thigh = max(girth(crotch - ratio * length, 0.) for ratio in (.10, .15))
    return {
        "waist_girth": waist,
        "hip_girth": seat,
        "thigh_girth": thigh or .56 * seat,
        "outseam": 1.012 * length + waist_height,
        "inseam": 1.012 * length - .06 * torso.length,
        "hem_girth": max(.37 * scale, calf + .025 * scale),
        "ease": .04 * scale,
    }


def measurements_from_guides(kind, guides, body_vertices=None, body_triangles=None):
    """Derive starter measurements in meters from fitted human body guides."""
    if kind == "shirt":
        from . import starter_shirt
        plain = measurements_from_guides("tshirt", guides, body_vertices, body_triangles)
        return starter_shirt.measurements(guides, plain, body_vertices, body_triangles)
    if kind == "hooded_jacket":
        from . import starter_jacket
        return starter_jacket.measurements(guides, body_vertices, body_triangles)
    by_name = _guide_by_name(guides)
    torso = by_name.get("Torso")
    neck = by_name.get("Neck")
    l_arm = by_name.get("Left Arm")
    r_arm = by_name.get("Right Arm")
    l_leg = by_name.get("Left Leg")
    r_leg = by_name.get("Right Leg")
    if torso is None:
        raise StarterError("Fitted human guides need a Torso guide")

    across, _, up = placement.rotation_matrix(torso.rotation).T
    # Estimate standing height from guides (crotch to neck base is ~36% of height).
    if l_leg is not None:
        height = (np.subtract(torso.location, l_leg.location) @ up + torso.length + l_leg.length) / 0.80
    else:
        height = torso.length / 0.36
    scale = max(height / _HUMAN_HEIGHT, 1e-3)
    clear = body_guides.CLEARANCE_FRACTION * height

    # Body radii (subtract guide clearance, clamped positive).
    r_hip = max(torso.start_radius - clear, 0.5 * torso.start_radius)
    r_chest = max(torso.end_radius - clear, 0.5 * torso.end_radius)
    r_waist = 0.5 * (r_hip + r_chest)
    r_neck = max((neck.start_radius if neck else 0.35 * r_chest) - clear, 0.03 * height)

    if kind == "trousers":
        if l_leg is None or r_leg is None:
            raise StarterError("Fitted trousers need two leg guides")
        return _trouser_measurements(torso, (l_leg, r_leg), .82 * math.tau * r_waist, .92 * math.tau * r_hip,
                                      scale, body_vertices, body_triangles)

    z_crotch = torso.location[2]
    z_waist = z_crotch + 0.30 * torso.length
    z_chest = z_crotch + 0.62 * torso.length
    z_hip = z_crotch + 0.06 * torso.length
    cx = torso.location[0]

    # Prefer real cross-section girth from the body mesh, bounded by the guide's circle
    # so attached arms at the armpits cannot inflate the torso measurement.
    g_chest = _slice_girth_z(body_vertices, body_triangles, z_chest, cx=cx, half_x=r_chest * 1.02)
    g_waist = _slice_girth_z(body_vertices, body_triangles, z_waist, cx=cx, half_x=r_waist * 1.05)
    g_hip = _max_torso_girth(
        body_vertices, body_triangles, z_crotch + 0.02 * torso.length, z_crotch + 0.22 * torso.length,
        cx=cx, half_x=max(r_hip, r_chest) * 1.15, samples=5,
    )
    g_neck = _slice_girth_z(body_vertices, body_triangles, neck.location[2] + 0.3 * neck.length, cx=cx) if neck else None

    def _bounded_girth(measured, radius, default_factor, min_factor):
        raw = measured if measured is not None else (math.tau * radius * default_factor)
        return min(max(raw, math.tau * radius * min_factor), math.tau * radius * 1.04)

    chest_girth = _bounded_girth(g_chest, r_chest, 0.88, 0.72)
    waist_girth = _bounded_girth(g_waist, r_waist, 0.82, 0.65)
    hip_girth = _bounded_girth(g_hip, r_hip, 0.92, 0.75)
    neck_girth = _bounded_girth(g_neck, r_neck, 0.95, 0.75)

    if l_arm is not None and r_arm is not None:
        shoulder_w = abs(np.subtract(l_arm.location, r_arm.location) @ across)
        arm_len = 0.5 * (l_arm.length + r_arm.length)
        arm_r = max(0.5 * (l_arm.start_radius + r_arm.start_radius) - clear, 0.025 * height)
    else:
        shoulder_w = 2.15 * r_chest
        arm_len = 0.33 * height
        arm_r = 0.032 * height

    neck_w = max(2.2 * r_neck, 0.36 * shoulder_w)
    shoulder_w = max(shoulder_w, neck_w + 0.08 * height)
    armhole_d = max(0.36 * torso.length, 2.6 * arm_r)

    if kind == "sleeveless_top":
        top_len = 0.92 * torso.length
        z_hem = max(z_crotch, z_crotch + torso.length - top_len - 0.04 * torso.length)
        widest_below = _max_torso_girth(
            body_vertices, body_triangles, z_hem, z_crotch + 0.50 * torso.length,
            cx=cx, half_x=max(r_hip, r_chest) * 1.25, samples=7,
        )
        hem_girth = max(waist_girth, hip_girth, widest_below or 0.0)
        return {
            "chest_girth": chest_girth,
            "hem_girth": hem_girth,
            "length": top_len,
            "shoulder_width": min(shoulder_w * 0.92, chest_girth * 0.48),
            "neck_width": neck_w,
            "armhole_depth": min(armhole_d, 0.52 * torso.length),
            "ease": 0.06 * scale,
        }
    if kind == "tshirt":
        tee_len = 0.98 * torso.length
        z_hem = max(z_crotch, z_crotch + torso.length - tee_len - 0.04 * torso.length)
        widest_below = _max_torso_girth(
            body_vertices, body_triangles, z_hem, z_crotch + 0.55 * torso.length,
            cx=cx, half_x=max(r_hip, r_chest) * 1.25, samples=7,
        )
        hem_girth = max(waist_girth, hip_girth, 0.92 * chest_girth, widest_below or 0.0)
        return {
            "chest_girth": chest_girth,
            "hem_girth": hem_girth,
            "length": tee_len,
            "shoulder_width": min(shoulder_w, chest_girth * 0.52),
            "neck_width": neck_w,
            "armhole_depth": min(armhole_d * 1.05, 0.55 * torso.length),
            "sleeve_length": max(0.42 * arm_len, 0.11 * height),
            "cuff_girth": max(math.tau * arm_r * 1.15, 0.16 * height),
            "ease": 0.08 * scale,
        }
    if kind == "poncho":
        return {
            "style": "round",
            "neck_girth": max(neck_girth * 1.15, neck_w * math.pi),
            "length": max(0.95 * torso.length, 0.36 * height),
            "width": max(shoulder_w + 1.2 * arm_len, 0.72 * height),
            "ease": 0.05 * scale,
        }
    if kind == "cape":
        return {
            "neck_girth": max(neck_girth * 1.10, neck_w * math.pi),
            "length": max(1.25 * torso.length, 0.46 * height),
            "sweep": 1.35,
            "ease": 0.05 * scale,
        }
    if kind == "skirt":
        leg_len = 0.5 * (l_leg.length + r_leg.length) if (l_leg and r_leg) else 0.45 * height
        return {
            "waist_girth": waist_girth,
            "length": 0.65 * leg_len,
            "flare": 2.0,
            "ease": 0.03 * scale,
        }
    if kind == "scarf":
        return {
            "neck_girth": neck_girth,
            "width": max(0.75 * (neck.length if neck else 0.08 * height), 0.07 * height),
            "length": 0.55 * torso.length,
            "ease": 0.08 * scale,
        }
    return default_measurements(kind, scale)


def _slide_sleeve(arm, panels, clear):
    """Move both halves down the arm together, at most the depth of the cap."""
    front = panels[0][0]
    cap = edge_curve(front, front.outline[2])
    length = max(np.ptp(outline[:, 1]) for _, _, outline in panels)
    limit = min(abs(cap[0, 1] - cap[-1, 1]), .99 * arm.length - length)
    if limit <= 0:
        return
    for slide in np.append(np.arange(0., limit, .02 * arm.length), limit):
        for piece, height, _ in panels:
            piece.placement.height = float(height + slide)
        if clear(arm, panels):
            return

    # No room before the wrist. Leave the sleeve at the shoulder and let
    # the usual mesh checks decide whether the pieces fit.
    for piece, height, _ in panels:
        piece.placement.height = height


def _clear_tshirt_sides(garment, torso, front, back, front_dir, sleeves, gap):
    """Keep the side seams from closing around the sleeve openings."""
    across, _, up = placement.rotation_matrix(torso.rotation).T
    # Both side seams have the same profile. A long sleeve can clear the
    # underarm while the upper sleeve still lies between the stitches.
    side = curves.sample(edge_curve(front, front.outline[1]), 24)

    def profile():
        points = placement.positions(garment, front, side) - torso.location
        return points @ up, np.abs(points @ across)

    def panels(pair):
        for piece in pair:
            outline = np.vstack([curves.sample(edge_curve(piece, e), 12) for e in piece.outline])
            yield piece, piece.placement.height, outline

    def clear(arm, pair):
        outward = across * np.sign(np.subtract(arm.location, torso.location) @ across)
        for piece, _, outline in pair:
            points = placement.positions(garment, piece, outline) - torso.location
            reach = np.interp(points @ up, heights, widths, left=0., right=0.)
            if (points @ outward <= reach).any():
                return False
        return True

    sampled = [(arm, list(panels(pair))) for arm, pair in sleeves]
    heights, widths = profile()
    if all(clear(arm, pair) for arm, pair in sampled):
        return

    # Roll the sides closer to the torso, leaving even a flared hem open.
    for piece, direction in ((front, front_dir), (back, -front_dir)):
        place = piece.placement
        place.wrap = 1.
        place.location = (0., 0., 0.)
        points = placement.positions(garment, piece, list(piece.points.values())) - torso.location
        shift = max(gap - (points @ direction).min(), 0.)
        place.location = tuple(float(v) for v in shift * direction)

    # Clear the underarm and any flare alongside the sleeve. A wide hem
    # well below the cuff should not pull the cap away from the shoulder.
    heights, widths = profile()
    widths = np.maximum(widths, widths[-1]) + gap
    for arm, pair in sampled:
        _slide_sleeve(arm, pair, clear)


def tshirt_bodices(garment):
    """Find the two panels sewn to each other and to the four sleeve halves."""
    guides = {g.id: g for g in garment.guides if g.name.startswith("Torso")}
    if not guides:
        return
    panels = {p.id: p for p in garment.pieces
              if p.placement and p.placement.guide in guides and len(p.outline) == 9}
    if len(panels) < 2:
        return
    owners = garment.edge_owners()
    joined = {}
    for seam in garment.seams:
        if len(seam.a) == len(seam.b) == 1:
            a, b = seam.a[0].edge, seam.b[0].edge
            joined[a], joined[b] = owners[b][0], owners[a][0]
    for pid, panel in panels.items():
        other = joined.get(panel.outline[1].id)
        if not other or other.id not in panels or other.id <= pid or other.placement.guide != panel.placement.guide:
            continue
        if not all(joined.get(panel.outline[i].id) is other for i in (3, 6, 8)):
            continue
        sleeves = [joined.get(p.outline[i].id) for p in (panel, other) for i in (2, 7)]
        if all(p and len(p.outline) == 4 for p in sleeves):
            yield guides[panel.placement.guide], panel, other


def tshirt_shoulders(torso, panels, positions):
    """Lay a narrow opening across the shoulders before gravity can pull it below them."""
    _, normal, up = placement.rotation_matrix(torso.rotation).T
    front, back = panels
    if not np.allclose(front.placement.location, np.negative(back.placement.location)):
        return None
    for panel in panels:
        place = panel.placement
        # Leave raised arms, wide openings and hand-edited placements alone.
        neck = [panel.points[panel.outline[i].start][0] for i in (4, 6)]
        top = max(y for x, y in panel.points.values())
        if (abs(neck[1] - neck[0]) >= torso.end_radius or place.wrap != 1. or place.tilt != 0.
                or not math.isclose(place.height + top, 1.055 * torso.length)
                or abs(math.cos(place.around)) > 1e-7 or not np.allclose(place.rotation, (1., 0., 0., 0.))):
            return None

    offset = positions - torso.location
    depth = offset @ normal
    height = offset @ up
    below = height.max() - height
    # Turn the upper strip inward, leaving a gap at the neck. Spread its
    # rise down to the hem so the hem and the side openings stay in place.
    travel = np.maximum(0., np.abs(depth) - .06 * torso.length)
    if 2 * travel.max() >= below.max():
        return None
    rise = np.minimum(below, travel * (below.max() - below) / (below.max() - travel))
    inward = np.sign(depth) * np.maximum(0., travel - below)
    return positions + np.outer(rise, up) - np.outer(inward, normal)


def place_on_human_guides(garment, kind, guides, facing_y=1, body_vertices=None, body_triangles=None):
    """Place a starter garment onto fitted human guides, clear of the body.

    Copies `guides` into `garment.guides` (reusing matching IDs) and sets each
    piece's placement so front/back/left/right align with `facing_y` (+1 or -1).
    """
    if kind == "shirt":
        from . import starter_shirt
        starter_shirt.place(garment, guides, facing_y, body_vertices, body_triangles)
        return
    if kind == "hooded_jacket":
        from . import starter_jacket
        starter_jacket.place(garment, guides, facing_y, body_vertices, body_triangles)
        return
    by_name = {}
    garment.guides = []
    for g in guides:
        copy_g = document.Guide(
            garment.new_id("guide"), g.name,
            tuple(float(v) for v in g.location),
            tuple(float(v) for v in g.rotation),
            float(g.length), float(g.start_radius), float(g.end_radius),
        )
        garment.guides.append(copy_g)
        by_name[copy_g.name] = copy_g

    torso = by_name.get("Torso")
    neck = by_name.get("Neck")
    l_arm = by_name.get("Left Arm")
    r_arm = by_name.get("Right Arm")
    l_leg = by_name.get("Left Leg")
    r_leg = by_name.get("Right Leg")
    if torso is None:
        raise StarterError("Fitted human guides need a Torso guide")

    front_dir = np.array([0.0, float(facing_y), 0.0])
    back_dir = -front_dir
    front_around = math.atan2(front_dir[1], front_dir[0])
    back_around = math.atan2(back_dir[1], back_dir[0])

    def piece_by(name):
        return next((p for p in garment.pieces if p.name == name), None)

    def piece_y_bounds(p):
        lo, hi = picking.piece_bounds(p)
        # Local y range before layout.
        pts = np.array(list(p.points.values()), dtype=float)
        return float(pts[:, 1].min()), float(pts[:, 1].max())

    z_crotch = torso.location[2]
    z_sh = z_crotch + torso.length
    minimum_gap = .001 * cloth_scale.pattern_unit(garment.pieces)
    clear = max(0.02 * torso.length, minimum_gap)

    if kind in ("sleeveless_top", "tshirt"):
        # Around is local to the guide. Offsets and arm directions are in world space.
        front_dir = placement.rotation_matrix(torso.rotation) @ front_dir
        back_dir = -front_dir
        front = piece_by("Front")
        back = piece_by("Back")
        if kind == "sleeveless_top":
            # Keep sleeveless panels close to chest depth so shoulder seams zip before gravity drops them.
            offset_d = -0.32 * torso.end_radius
            wrap_val = 0.72
            sh_lift = 0.04 * torso.length
        else:
            # Start flatter to leave room for the sleeve caps on raised arms.
            offset_d = max(0.04 * torso.length, minimum_gap)
            wrap_val = 0.58
            sh_lift = 0.055 * torso.length
        for piece, around in ((front, front_around), (back, back_around)):
            if piece is None:
                continue
            y_lo, y_hi = piece_y_bounds(piece)
            height = torso.length + sh_lift - y_hi
            piece.placement = Placement(
                guide=torso.id, around=around, height=height, tilt=0.0, wrap=wrap_val,
                location=tuple(float(v) for v in (offset_d * (front_dir if piece is front else back_dir))),
            )

        if kind == "tshirt" and l_arm is not None and r_arm is not None:
            # Left Arm is on the torso's positive X side.
            arm_l = l_arm if facing_y >= 0 else r_arm
            arm_r = r_arm if facing_y >= 0 else l_arm
            sleeves = []
            for arm_g, f_name, b_name in (
                (arm_l, "Left Sleeve Front", "Left Sleeve Back"),
                (arm_r, "Right Sleeve Front", "Right Sleeve Back"),
            ):
                pf, pb = piece_by(f_name), piece_by(b_name)
                rot_a = placement.rotation_matrix(arm_g.rotation)
                if pf is not None and pb is not None:
                    sleeves.append((arm_g, (pf, pb)))
                for piece, face_vec in ((pf, front_dir), (pb, back_dir)):
                    if piece is None:
                        continue
                    local_d = rot_a.T @ face_vec
                    around_a = math.atan2(float(local_d[1]), float(local_d[0]))
                    # Guide +Z runs shoulder -> wrist; piece +Y runs cuff -> crown (wrist -> shoulder).
                    # So tilt = pi aligns piece +Y with -Z (toward shoulder)!
                    _, y_hi = piece_y_bounds(piece)
                    # Put crown near shoulder (height = 0 along arm guide).
                    h_arm = y_hi + 0.01 * arm_g.length
                    _, _, _, norm_a = placement.guide_frame(arm_g, around_a, max(0.0, h_arm))
                    piece.placement = Placement(
                        guide=arm_g.id, around=around_a, height=h_arm, tilt=math.pi, wrap=0.85,
                        location=tuple(float(v) for v in (clear * norm_a)),
                    )
            if front is not None and back is not None and len(sleeves) == 2:
                _clear_tshirt_sides(garment, torso, front, back, front_dir, sleeves, .5 * clear)
        document.validate(garment)
        return

    if kind == "trousers":
        from . import attachments
        if l_leg is None or r_leg is None:
            raise StarterError("Fitted trousers need two leg guides")
        # Keep the waistband at the measured height on straight-sided bodies too.
        band = attachments.add_attachment(garment, [p.outline[3].id for p in garment.pieces], "waist")
        band.width = .035 * torso.length
        across, forward, _ = placement.rotation_matrix(torso.rotation).T
        for piece in garment.pieces:
            front = piece.name.startswith("Front")
            side = facing_y if piece.name.endswith("Left") else -facing_y
            leg = l_leg if side > 0 else r_leg
            face = forward * (facing_y if front else -facing_y)
            local = placement.rotation_matrix(leg.rotation).T @ face
            waist_side = piece.outline[3].end if front else piece.outline[3].start
            h = piece.points[waist_side][1] - _TROUSER_WAIST * torso.length
            piece.placement = Placement(guide=leg.id, around=math.atan2(local[1], local[0]),
                                        height=h, tilt=math.pi, wrap=_LEG_WRAP, location=tuple(clear * face))
            placed = placement.positions(garment, piece, list(piece.points.values()))
            inner = ((placed - torso.location) @ (side * across)).min()
            piece.placement.location = tuple(clear * face + side * (.01 * torso.length - inner) * across)
        document.validate(garment)
        return

    if kind == "poncho":
        front, back = piece_by("Front"), piece_by("Back")
        cx, cy = torso.location[0], torso.location[1]
        z_top = (neck.location[2] if neck else z_sh) + max(0.03 * torso.length, minimum_gap)
        pitch = math.radians(34.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        gap = max(0.015 * torso.length, minimum_gap)
        for piece, sgn in ((front, float(facing_y)), (back, -float(facing_y))):
            if piece is None:
                continue
            _, y_hi = piece_y_bounds(piece)
            y_axis = np.array([0.0, -sgn * cp, sp])
            x_axis = np.array([-sgn, 0.0, 0.0])
            n_axis = np.cross(x_axis, y_axis)
            origin = np.array([cx, cy + sgn * gap, z_top]) - y_hi * y_axis
            piece.placement = _panel_placement(origin, x_axis, y_axis, n_axis)
        document.validate(garment)
        return

    if kind == "cape":
        back = piece_by("Back")
        left = piece_by("Left Front")
        right = piece_by("Right Front")
        cx, cy = torso.location[0], torso.location[1]
        z_top = (neck.location[2] if neck else z_sh) + max(0.015 * torso.length, minimum_gap)
        r_top = (neck.start_radius if neck else 0.35 * torso.end_radius) + max(0.02 * torso.length, minimum_gap)
        flare_ang = math.radians(42.0)
        sf, cf = math.sin(flare_ang), math.cos(flare_ang)
        yaw_off = 0.0 if facing_y >= 0 else math.pi

        def place_cone(piece, ang):
            _, y_hi = piece_y_bounds(piece)
            ca, sa = math.cos(ang), math.sin(ang)
            radial = np.array([ca, sa, 0.0])
            tang = np.array([-sa, ca, 0.0])
            up_axis = cf * np.array([0.0, 0.0, 1.0]) - sf * radial
            normal = cf * radial + sf * np.array([0.0, 0.0, 1.0])
            origin = np.array([cx, cy, z_top]) + r_top * radial - y_hi * up_axis
            piece.placement = _panel_placement(origin, tang, up_axis, normal)

        place_cone(back, -0.5 * math.pi + yaw_off)
        place_cone(left, math.radians(42.0) + yaw_off)
        place_cone(right, math.radians(138.0) + yaw_off)
        document.validate(garment)
        return


@dataclass
class _TrouserPanel:
    piece: Piece
    leg: document.Guide
    inner: list
    outer: list
    waist: list


def trouser_panels(garment):
    """Find the waist, rise and leg seams, even after splitting edges."""
    guides = {g.id: g for g in garment.guides if g.name.startswith(("Left Leg", "Right Leg"))}
    torsos = [g for g in garment.guides if g.name.startswith("Torso")]
    if not guides or not torsos or not garment.attachments:
        return
    owners = {e.id: p for p in garment.pieces if p.placement and p.placement.guide in guides for e in p.outline}
    sewn, rise = set(), set()
    for seam in garment.seams:
        edges = {s.edge for s in seam.a + seam.b}
        if edges <= owners.keys():
            sewn.update(edges)
            if len({owners[e].placement.guide for e in edges}) == 2:
                rise.update(edges)
    for band in garment.attachments:
        waist = {s.edge for s in band.spans}
        if not waist <= owners.keys():
            continue
        pieces = {owners[e].id for e in waist}
        legs = {owners[e].placement.guide for e in waist}
        if len(pieces) != 4 or len(legs) != 2:
            continue
        middle = np.mean([guides[leg].location for leg in legs], axis=0)
        torso = min(torsos, key=lambda g: np.linalg.norm(middle - g.location))
        if np.linalg.norm(middle - torso.location) > .12 * torso.length:
            continue
        panels = []
        for piece in garment.pieces:
            if piece.id not in pieces:
                continue
            # The hem is open. The two sewn paths meet opposite ends of the waist.
            first, last, top = [], [], []
            for edge in piece.outline:
                if edge.id in waist:
                    top.append(edge)
                elif edge.id in sewn:
                    (last if top else first).append(edge)
            if not first or not last:
                break
            if first[-1].id in rise:
                inner, outer = first, last
            elif last[0].id in rise:
                inner, outer = last, first
            else:
                break
            panels.append(_TrouserPanel(piece, guides[piece.placement.guide], inner, outer, top))
        if len(panels) == 4:
            yield torso, panels


def _automatic_trouser_panel(panel, torso, base):
    """A guided edit replaces the fitted offset with a distance along the normal."""
    place = panel.piece.placement
    points = base.points if base else panel.piece.points
    waist = min(points[v][1] for e in panel.waist for v in (e.start, e.end))
    forward = placement.rotation_matrix(torso.rotation)[:, 1]
    local = placement.rotation_matrix(panel.leg.rotation).T @ forward
    normal = placement.guide_frame(panel.leg, place.around, place.height)[3]
    return (place.wrap == _LEG_WRAP and place.tilt == math.pi
            and math.isclose(place.height + _TROUSER_WAIST * torso.length, waist)
            and np.allclose(place.rotation, (1., 0., 0., 0.))
            and abs(math.sin(place.around - math.atan2(local[1], local[0]))) < 1e-6
            and np.linalg.norm(np.cross(place.location, normal)) > 1e-7 * torso.length)


def trouser_positions(torso, panels, base, mesh, positions, skin):
    """Roll the four panels around separate legs below the fork and one waist above."""
    length = max(p.leg.length for p in panels)
    frame = placement.rotation_matrix(torso.rotation)
    local = (skin.verts - torso.location) @ frame
    size = torso.length
    gap = .005 * size
    # Follow the gap between the legs down from the fork. A shifted calf
    # can extend past the torso on either side.
    local = local[(local[:, 2] < -.1 * size) | (np.abs(local[:, 0]) <= 1.08 * torso.start_radius)]
    legs = {p.leg.id: p.leg for p in panels}
    axes = [frame.T @ placement.rotation_matrix(g.rotation)[:, 2] for g in legs.values()]
    slope = np.mean([axis[0] / axis[2] for axis in axes if abs(axis[2]) > 1e-6] or [0.])
    levels = np.linspace(-max(length, size), .4 * size, 38)
    shapes = []
    for level in levels:
        near = local[np.abs(local[:, 2] - level) <= .055 * size]
        if len(near):
            low, high = near[:, 1].min(), near[:, 1].max()
            center = 0.
            if level < -.1 * size:
                x = near[:, 0]
                split = level * slope
                left, right = x[x < split], x[x >= split]
                if len(left) and len(right):
                    center = .5 * (left.max() + right.min())
            distance = np.abs(near[:, 0] - center)
            shapes.append([level, center, distance.min(), distance.max(),
                           (high + low) / 2, (high - low) / 2])
    if not shapes:
        return None
    heights, *profiles = np.array(shapes).T
    result = positions.copy()
    for panel in panels:
        if not _automatic_trouser_panel(panel, torso, base):
            continue
        piece = panel.piece
        rows = mesh.vertex_piece == mesh.pieces.index(piece.id)
        x, y = mesh.rest[rows].T
        offset = (positions[rows].mean(axis=0) - torso.location) @ frame
        side, face = np.sign(offset[:2])

        def profile(edges):
            path = np.vstack([curves.sample(edge_curve(piece, edge), 64) for edge in edges])
            if path[0, 1] > path[-1, 1]:
                path = path[::-1]
            return np.interp(y, path[:, 1], path[:, 0])

        inner, outer = profile(panel.inner), profile(panel.outer)
        if np.any(np.abs(inner - outer) < 1e-6 * size):
            return None
        # Distance across this row, from side seam to inseam or center.
        t = np.clip((x - outer) / (inner - outer), 0., 1.)
        waist = np.concatenate([edge_curve(piece, e)[:, 1] for e in panel.waist])
        # Level the back waist, leaving the extra seat length below it.
        z = y - waist.min() + _TROUSER_WAIST * size
        z -= t * np.ptp(waist) * np.clip((y - waist.min()) / (.3 * size) + 1, 0, 1)
        if base is not None:
            # Start a longer size at the original ankle, clear of the foot.
            ankle = min(base.points[v][1] for v in piece.points) - piece.placement.height
            if z.min() < ankle < 0:
                z = np.maximum(z, z * (ankle / z.min()))
        center, inside, outside, middle, depth = [np.interp(z, heights, p) for p in profiles]
        pad = .021 * size + .027 * size * np.clip(1 - np.abs(z) / (.18 * size), 0, 1)
        outside += pad
        inside = np.maximum(gap, inside - pad)
        # A narrow ankle must not bunch up the full width of the hem.
        radius = np.abs(outer - inner) / np.pi
        width = np.maximum(0., radius - .5 * (outside - inside))
        outside += width
        inside = np.maximum(gap, inside - width)
        depth = np.maximum(radius - pad, depth)
        # A half turn around the leg, opening out into a quarter turn at the waist.
        a = np.pi * t
        leg = inside + (outside - inside) * (.5 + .5 * np.cos(a))
        hip = gap + (outside - gap) * np.cos(.5 * a)
        blend = np.clip(1 + z / (.135 * size), 0, 1)
        across = (1 - blend) * leg + blend * hip
        along = (1 - blend) * np.sin(a) + blend * np.sin(.5 * a)
        # Keep the inseams open where the thighs nearly touch.
        space = gap + .032 * size * np.clip(1 - np.abs(z + .15 * size) / (.15 * size), 0., 1.) * t
        out = middle + face * (space + (depth + pad) * along)
        result[rows] = np.column_stack([center + side * across, out, z]) @ frame.T + torso.location
    return result


def placement_section(kind, guides):
    """Intended coverage section in the fitted guides' frame."""
    by_name = _guide_by_name(guides)
    torso = by_name["Torso"]
    target = by_name["Neck"] if kind in ("cape", "poncho") else torso
    height = 0.0
    if target is torso:
        height = (_TROUSER_WAIST if kind == "trousers" else 0.55) * torso.length
    axis = placement.rotation_matrix(target.rotation)[:, 2]
    center = np.asarray(target.location) + height * axis
    return center, axis, max(target.start_radius, target.end_radius)


def placement_problems(garment, kind, center, direction, radius, root_matrix=None):
    """Check the starter's panels or opening against an intended body section."""
    panels = []
    for piece in garment.pieces:
        if kind == "trousers":
            edges = [piece.outline[3]]  # waist
        elif kind == "cape":
            # The neck arcs lie between the first and last straight side edges.
            sides = [i for i, e in enumerate(piece.outline) if curves.is_line(edge_curve(piece, e))]
            edges = piece.outline[sides[0] + 1:sides[-1]]
        elif piece.name in ("Front", "Back", "Left Front", "Right Front"):
            edges = piece.outline
        else:
            continue
        rest = np.vstack([curves.sample(edge_curve(piece, e), 32) for e in edges])
        points = placement.positions(garment, piece, rest)
        if root_matrix is not None:
            world = np.asarray(root_matrix, float)
            points = points @ world[:3, :3].T + world[:3, 3]
        panels.append(points)
    section = {"trousers": "waist", "cape": "neck", "poncho": "neck"}.get(kind, "chest")
    return placement.section_problems(panels, center, direction, radius, section=section)


# --- Piece-vs-body starting clearance -----------------------------------------


@dataclass
class BodyClearanceSurface:
    """Prepared body surface for fast repeated piece-vs-body clearance checks."""

    verts: np.ndarray        # (nbv, 3)
    tris: np.ndarray         # (nbt, 3)
    ta: np.ndarray           # (nbt, 3)
    tb: np.ndarray           # (nbt, 3)
    tc: np.ndarray           # (nbt, 3)
    t_min: np.ndarray        # (nbt, 3)
    t_max: np.ndarray        # (nbt, 3)
    b_min: np.ndarray        # (3,)
    b_max: np.ndarray        # (3,)
    fn_u: np.ndarray         # (nbt, 3)
    edge_n: np.ndarray       # (ne, 3)
    vert_n: np.ndarray       # (nbv, 3)
    tri_edges: np.ndarray    # (nbt, 3)
    edge_b: np.ndarray       # (ne,) bool
    vert_b: np.ndarray       # (nbv,) bool
    closed: bool
    h: float
    origin: np.ndarray
    cells: dict
    large: np.ndarray


def prepare_body_clearance(body_vertices, body_triangles):
    """Precompute body pseudonormals and spatial grid for clearance checks."""
    if isinstance(body_vertices, BodyClearanceSurface):
        return body_vertices
    from . import checks

    b_verts = np.asarray(body_vertices, dtype=float)
    b_tris = np.asarray(body_triangles, dtype=int)
    if b_verts.ndim != 2 or b_verts.shape[1] != 3 or len(b_verts) < 3 or len(b_tris) < 1:
        return None
    fn_u, edge_n, vert_n, tri_edges, edge_b, vert_b, closed = checks._body_normals(b_verts, b_tris)
    ta, tb, tc = b_verts[b_tris[:, 0]], b_verts[b_tris[:, 1]], b_verts[b_tris[:, 2]]
    t_min = np.minimum(np.minimum(ta, tb), tc)
    t_max = np.maximum(np.maximum(ta, tb), tc)
    b_min = t_min.min(axis=0)
    b_max = t_max.max(axis=0)
    h = max(float(np.median(t_max - t_min)) * 2.0, float((b_max - b_min).max()) / 24.0, 1e-3)
    origin, cx, cy, cz, rep, large = checks._grid_entries(t_min, t_max, h)
    cells = {}
    for x, y, z, ti in zip(cx.tolist(), cy.tolist(), cz.tolist(), rep.tolist()):
        cells.setdefault((x, y, z), []).append(ti)
    cells = {k: np.array(v, dtype=int) for k, v in cells.items()}
    return BodyClearanceSurface(
        verts=b_verts, tris=b_tris, ta=ta, tb=tb, tc=tc,
        t_min=t_min, t_max=t_max, b_min=b_min, b_max=b_max,
        fn_u=fn_u, edge_n=edge_n, vert_n=vert_n, tri_edges=tri_edges,
        edge_b=edge_b, vert_b=vert_b, closed=closed,
        h=h, origin=origin, cells=cells, large=large,
    )


def _body_nearest_point(bsurf, point):
    """Exact closest point on `bsurf` to `point`: (dist, q, pseudonormal, tri_idx, boundary)."""
    from . import measure

    def nearest_in(idx):
        q, feat = measure.tri_closest_features(point, bsurf.ta[idx], bsurf.tb[idx], bsurf.tc[idx])
        d2 = np.sum((q - point) ** 2, axis=1)
        k = int(np.argmin(d2))
        return float(math.sqrt(d2[k])), q[k], int(feat[k]), int(idx[k])

    gx, gy, gz = np.floor((point - bsurf.origin) / bsurf.h).astype(np.int64).tolist()
    buckets = [
        bsurf.cells[(gx + dx, gy + dy, gz + dz)]
        for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
        if (gx + dx, gy + dy, gz + dz) in bsurf.cells
    ]
    if len(bsurf.large):
        buckets.append(bsurf.large)
    cands = np.unique(np.concatenate(buckets)) if buckets else np.empty(0, dtype=int)
    dist = float("inf")
    best_q = point
    best_f = 6
    best_t = 0
    if len(cands):
        dist, best_q, best_f, best_t = nearest_in(cands)
    if dist > bsurf.h:
        r = float(math.sqrt(float(np.sum((bsurf.verts - point) ** 2, axis=1).min()))) + 1e-9
        hit = np.flatnonzero(((bsurf.t_min <= point + r) & (bsurf.t_max >= point - r)).all(axis=1))
        if len(hit):
            dist, best_q, best_f, best_t = nearest_in(hit)
    if not np.isfinite(dist):
        return dist, best_q, np.array([0.0, 0.0, 1.0]), best_t, True
    if best_f < 3:
        vid = int(bsurf.tris[best_t, best_f])
        if not bsurf.closed and bsurf.vert_b[vid]:
            return dist, best_q, bsurf.vert_n[vid], best_t, True
        return dist, best_q, bsurf.vert_n[vid], best_t, False
    if best_f < 6:
        eid = int(bsurf.tri_edges[best_t, best_f - 3])
        if not bsurf.closed and bsurf.edge_b[eid]:
            return dist, best_q, bsurf.edge_n[eid], best_t, True
        return dist, best_q, bsurf.edge_n[eid], best_t, False
    return dist, best_q, bsurf.fn_u[best_t], best_t, False


def _near_faces(points, low, high, margin):
    """Yield each point and the faces whose padded bounds contain it."""
    chunk = max(1, 60000 // max(1, len(low)))
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        inside = np.ones((len(p), len(low)), dtype=bool)
        for axis in range(3):
            inside &= low[:, axis] <= p[:, axis, None] + margin
            inside &= high[:, axis] >= p[:, axis, None] - margin
        for i in np.flatnonzero(inside.any(axis=1)):
            yield start + i, inside[i]


def _piece_body_overlap_info(p_verts, p_tris, bsurf, sub_b_idx, margin, collect_normals=False):
    """Return `(collides, normals_list)` testing real piece triangles against `bsurf`."""
    from . import checks, measure

    p_lo = p_verts.min(axis=0)
    p_hi = p_verts.max(axis=0)
    if (p_hi + margin < bsurf.b_min).any() or (p_lo - margin > bsurf.b_max).any():
        return False, []

    normals = []
    collides = False

    # 1. Exact triangle-triangle intersection against local AABB-overlapping body triangles.
    if len(sub_b_idx):
        sub_min = bsurf.t_min[sub_b_idx]
        sub_max = bsurf.t_max[sub_b_idx]
        in_box = ((sub_min <= p_hi + 1e-7) & (sub_max >= p_lo - 1e-7)).all(axis=1)
        act_b = sub_b_idx[in_box]
    else:
        act_b = np.empty(0, dtype=int)

    p_tri_pts = p_verts[p_tris]
    pt_min = p_tri_pts.min(axis=1)
    pt_max = p_tri_pts.max(axis=1)

    if len(act_b):
        bt_min = bsurf.t_min[act_b]
        bt_max = bsurf.t_max[act_b]
        # Vectorized AABB pair filter (chunked if large).
        ia_parts, ib_parts = [], []
        chunk = max(1, 60000 // max(len(act_b), 1))
        for start in range(0, len(p_tris), chunk):
            end = min(start + chunk, len(p_tris))
            ov = (
                (pt_min[start:end, None, 0] <= bt_max[None, :, 0] + 1e-7)
                & (bt_min[None, :, 0] <= pt_max[start:end, None, 0] + 1e-7)
                & (pt_min[start:end, None, 1] <= bt_max[None, :, 1] + 1e-7)
                & (bt_min[None, :, 1] <= pt_max[start:end, None, 1] + 1e-7)
                & (pt_min[start:end, None, 2] <= bt_max[None, :, 2] + 1e-7)
                & (bt_min[None, :, 2] <= pt_max[start:end, None, 2] + 1e-7)
            )
            li, lj = np.nonzero(ov)
            if len(li):
                ia_parts.append(li + start)
                ib_parts.append(lj)
        if ia_parts:
            ia = np.concatenate(ia_parts)
            ib_local = np.concatenate(ib_parts)
            b_sub_tris = bsurf.tris[act_b]
            u_bv, inv_bv = np.unique(b_sub_tris, return_inverse=True)
            b_remapped = inv_bv.reshape(-1, 3) + len(p_verts)
            comb_pos = np.vstack([p_verts, bsurf.verts[u_bv]])
            comb_tris = np.vstack([p_tris, b_remapped])
            hit = checks._triangles_intersect(comb_pos, comb_tris, ia, ib_local + len(p_tris))
            if np.any(hit):
                if not collect_normals:
                    return True, []
                collides = True
                hit_bt = np.unique(act_b[ib_local[hit]])
                normals.append(bsurf.fn_u[hit_bt])

    # 2. Piece vertices strictly inside body OR within `margin` of body surface.
    # For a connected piece with zero triangle-triangle intersections on a closed body,
    # either every vertex is inside or every vertex is outside, so testing one vertex
    # catches a completely buried piece while only near-surface vertices need margin tests.
    near_b = (
        sub_b_idx[((bsurf.t_min[sub_b_idx] <= p_hi + margin) & (bsurf.t_max[sub_b_idx] >= p_lo - margin)).all(axis=1)]
        if len(sub_b_idx) else np.empty(0, dtype=int)
    )
    if not collides and bsurf.closed and len(p_verts):
        dist0, q0, nrm0, _, is_bnd0 = _body_nearest_point(bsurf, p_verts[0])
        if not is_bnd0 and (float(np.dot(p_verts[0] - q0, nrm0)) < -1e-6 or dist0 < margin):
            if not collect_normals:
                return True, []
            collides = True
            normals.append(nrm0[None, :])

    if len(near_b):
        nb_min = bsurf.t_min[near_b]
        nb_max = bsurf.t_max[near_b]
        nb_lo = nb_min.min(axis=0)
        nb_hi = nb_max.max(axis=0)
        cand_v = np.flatnonzero(
            ((p_verts >= nb_lo - margin) & (p_verts <= nb_hi + margin)).all(axis=1)
        )
        if len(cand_v):
            m2 = margin * margin
            v_norms = []
            for index, t_mask in _near_faces(p_verts[cand_v], nb_min, nb_max, margin):
                pv = p_verts[cand_v[index]]
                t_idx = near_b[t_mask]
                q, feat = measure.tri_closest_features(pv, bsurf.ta[t_idx], bsurf.tb[t_idx], bsurf.tc[t_idx])
                d2 = np.sum((q - pv) ** 2, axis=1)
                k = int(np.argmin(d2))
                if float(d2[k]) < m2:
                    if not collect_normals:
                        return True, []
                    collides = True
                    bt = int(t_idx[k])
                    fcode = int(feat[k])
                    if fcode < 3:
                        v_norms.append(bsurf.vert_n[int(bsurf.tris[bt, fcode])])
                    elif fcode < 6:
                        v_norms.append(bsurf.edge_n[int(bsurf.tri_edges[bt, fcode - 3])])
                    else:
                        v_norms.append(bsurf.fn_u[bt])
            if v_norms:
                normals.append(np.asarray(v_norms, dtype=float))

    # 3. Body vertices closer than `margin` to any piece triangle interior/edge.
    if len(near_b):
        b_vids = np.unique(bsurf.tris[near_b])
        b_pts = bsurf.verts[b_vids]
        in_m = ((b_pts >= p_lo - margin) & (b_pts <= p_hi + margin)).all(axis=1)
        b_vids = b_vids[in_m]
        b_pts = b_pts[in_m]
        if len(b_vids):
            m2 = margin * margin
            pa, pb, pc = p_tri_pts[:, 0], p_tri_pts[:, 1], p_tri_pts[:, 2]
            bv_norms = []
            for idx_k, t_mask in _near_faces(b_pts, pt_min, pt_max, margin):
                bp = b_pts[idx_k]
                q, _ = measure.tri_closest_features(bp, pa[t_mask], pb[t_mask], pc[t_mask])
                if float(np.min(np.sum((q - bp) ** 2, axis=1))) < m2:
                    if not collect_normals:
                        return True, []
                    collides = True
                    bv_norms.append(bsurf.vert_n[int(b_vids[idx_k])])
            if bv_norms:
                normals.append(np.asarray(bv_norms, dtype=float))

    return collides, normals


def placement_blocked(mesh, result, moving, skin, margin):
    """Check each moving patch with its boundary triangles, then against all cloth."""
    from . import checks
    for piece in np.unique(mesh.triangle_piece[moving]):
        faces = mesh.triangles[moving & (mesh.triangle_piece == piece)]
        rows, local = np.unique(faces, return_inverse=True)
        points = result[rows]
        low, high = points.min(0) - margin, points.max(0) + margin
        nearby = np.flatnonzero(((skin.t_min <= high) & (skin.t_max >= low)).all(1))
        blocked, _ = _piece_body_overlap_info(points, local.reshape(-1, 3), skin, nearby, margin)
        if blocked:
            return True
    return checks.check_cloth_crossings(result, mesh.triangles, moving=moving).count > 0


def _piece_outward_direction(garment, piece, p_verts, p_tris, root_matrix, straight=False):
    """Primary world-space outward unit normal of a placed cloth piece.

    `straight` leaves out the sideways lean of a piece that wraps its guide unevenly.
    """
    pts = p_verts[p_tris]
    fn = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    mean_n = fn.sum(axis=0)
    nlen = float(np.linalg.norm(mean_n))
    if nlen > 1e-12 and not straight:
        return mean_n / nlen
    place = piece.placement
    if place.guide is not None:
        guide = next((g for g in garment.guides if g.id == place.guide), None)
        if guide is not None:
            _, _, _, norm = placement.guide_frame(guide, place.around, place.height)
            return _unit(norm)
    rot_p = placement.rotation_matrix(place.rotation)
    world_n = root_matrix[:3, :3] @ rot_p[:, 2]
    return _unit(world_n) if float(np.linalg.norm(world_n)) > 1e-12 else np.array([0.0, 0.0, 1.0])


def clear_pieces_from_body(
    garment,
    mesh,
    body_vertices,
    body_triangles=None,
    root_matrix=None,
    piece_ids=None,
    margin=None,
):
    """Move each overlapping piece outward by the least amount that clears the body.

    Tests every piece's real meshed triangles against the body surface (both
    guide and free placements). Returns `(unclear_names, moved_distances)`
    where `unclear_names` lists pieces that could not be cleared within a
    reasonable garment-scaled travel limit (left untouched rather than thrown
    far away). If the moves leave pieces crossing each other, every piece moves
    straight out from its guide instead.
    """
    bsurf = prepare_body_clearance(body_vertices, body_triangles)
    if bsurf is None or not mesh.pieces:
        return [], {}

    world = np.eye(4, dtype=float) if root_matrix is None else np.asarray(root_matrix, dtype=float)
    placed = [p.placement for p in garment.pieces if p.placement is not None]

    start = [p.location for p in placed]
    result = _push_pieces(garment, mesh, bsurf, world, piece_ids, margin)
    if result[1] and _pieces_cross(garment, mesh, world):
        leaning = [p.location for p in placed]
        for place, location in zip(placed, start):
            place.location = location
        straight = _push_pieces(garment, mesh, bsurf, world, piece_ids, margin, straight=True)
        if set(straight[0]) <= set(result[0]) and not _pieces_cross(garment, mesh, world):
            return straight
        for place, location in zip(placed, leaning):
            place.location = location
    return result


def _pieces_cross(garment, mesh, world):
    """Whether any placed cloth crosses other placed cloth."""
    from . import checks
    points, ready = np.zeros((len(mesh.rest), 3)), np.zeros(len(mesh.pieces), bool)
    for i, pid in enumerate(mesh.pieces):
        piece = garment.piece(pid)
        if piece.placement is not None:
            own, ready[i] = mesh.vertex_piece == i, True
            points[own] = placement.positions(garment, piece, mesh.rest[own])
            if piece.placement.guide is None:
                points[own] = points[own] @ world[:3, :3].T + world[:3, 3]
    triangles = mesh.triangles[ready[mesh.vertex_piece[mesh.triangles[:, 0]]]]
    return bool(checks.check_cloth_crossings(points, triangles).count)


def _push_pieces(garment, mesh, bsurf, world, piece_ids, margin, straight=False):
    """Move the overlapping pieces one by one; see `clear_pieces_from_body`."""
    inv_world = np.linalg.inv(world)

    spans = []
    for piece in garment.pieces:
        lo, hi = picking.piece_bounds(piece)
        spans.append(float(np.linalg.norm(hi - lo)))
    garment_size = max(spans) if spans else 0.5
    unit = cloth_scale.mesh_unit(mesh)
    if margin is None:
        margin = max(0.008 * garment_size, 1e-4 * unit)
    max_push = max(0.35 * garment_size, 1e-3 * unit)
    step = max(0.75 * margin, max_push / 32.0)

    target_ids = None if piece_ids is None else set(piece_ids)
    unclear = []
    moved = {}

    for p_idx, pid in enumerate(mesh.pieces):
        if target_ids is not None and pid not in target_ids:
            continue
        piece = garment.piece(pid)
        if piece.placement is None:
            continue
        own_v = np.flatnonzero(mesh.vertex_piece == p_idx)
        if len(own_v) < 3:
            continue
        v_remap = np.full(len(mesh.rest), -1, dtype=int)
        v_remap[own_v] = np.arange(len(own_v), dtype=int)
        tri_mask = mesh.vertex_piece[mesh.triangles[:, 0]] == p_idx
        p_tris = v_remap[mesh.triangles[tri_mask]]
        if len(p_tris) == 0:
            continue

        pos = placement.positions(garment, piece, mesh.rest[own_v])
        if piece.placement.guide is None:
            pos = pos @ world[:3, :3].T + world[:3, 3]

        # Pre-filter body triangles in a generous radius around this piece.
        p_lo0, p_hi0 = pos.min(axis=0), pos.max(axis=0)
        pad = max_push + margin + 1e-4
        sub_b = np.flatnonzero(
            ((bsurf.t_min <= p_hi0 + pad) & (bsurf.t_max >= p_lo0 - pad)).all(axis=1)
        )

        collides, hit_normals = _piece_body_overlap_info(
            pos, p_tris, bsurf, sub_b, margin, collect_normals=True,
        )
        if not collides:
            continue

        out_dir = _piece_outward_direction(garment, piece, pos, p_tris, world, straight)
        cand_dirs = [out_dir]
        if hit_normals and not straight:
            all_n = np.vstack(hit_normals)
            avg_n = all_n.mean(axis=0)
            if float(np.linalg.norm(avg_n)) > 1e-6:
                body_n = _unit(avg_n)
                if float(body_n @ out_dir) > 0.25 and abs(float(body_n @ out_dir)) < 0.99:
                    cand_dirs.append(body_n)

        best_t = None
        best_dir = None
        for d_vec in cand_dirs:
            limit = max_push if best_t is None else min(max_push, best_t)
            if limit <= 1e-9:
                break
            # Scan upward from 0 so we always pick the nearest gap (e.g. off shoulders without hitting chin).
            t_prev = 0.0
            t_clear = None
            n_steps = max(1, int(math.ceil(limit / step)))
            for k in range(1, n_steps + 1):
                t_cur = min(k * step, limit)
                ov, _ = _piece_body_overlap_info(
                    pos + t_cur * d_vec[None, :], p_tris, bsurf, sub_b, margin, collect_normals=False,
                )
                if not ov:
                    t_clear = t_cur
                    break
                t_prev = t_cur
            if t_clear is None:
                continue
            lo_t, hi_t = t_prev, t_clear
            for _ in range(7):
                mid = 0.5 * (lo_t + hi_t)
                ov, _ = _piece_body_overlap_info(
                    pos + mid * d_vec[None, :], p_tris, bsurf, sub_b, margin, collect_normals=False,
                )
                if ov:
                    lo_t = mid
                else:
                    hi_t = mid
            if best_t is None or hi_t < best_t:
                best_t = hi_t
                best_dir = d_vec

        if best_t is None:
            unclear.append(piece.name)
            continue

        delta_w = best_t * best_dir
        if piece.placement.guide is not None:
            loc = np.asarray(piece.placement.location, dtype=float) + delta_w
        else:
            loc = np.asarray(piece.placement.location, dtype=float) + (inv_world[:3, :3] @ delta_w)
        piece.placement.location = tuple(float(v) for v in loc)
        moved[piece.id] = float(best_t)

    return unclear, moved


def around_body_properties(kind, section, drag_offset=0.0, end_section=None, body_scale=1.0, panels=None):
    """Return operator property dict for Around Body placement from a CrossSection.

    Shared by the interactive modal tool and tests/scripts so both produce
    identical measurements, ease and placement frames.
    """
    if kind not in AROUND_BODY_KINDS:
        raise StarterError("Around Body cannot infer this starter's openings from one skin point. " + MANUAL_PLACEMENT)
    drag_offset = float(drag_offset)
    drag_dist = abs(drag_offset)
    default_len = 0.75 * section.girth
    shaky = section.drag_threshold
    has_drag = drag_dist > shaky
    length = drag_dist if has_drag else default_len
    if has_drag:
        drag_dir = section.direction if drag_offset >= 0.0 else -section.direction
    else:
        # Tubes follow the taper. Skirts and scarf tails hang with gravity.
        drag_dir = section.direction
        if kind != "tube" and drag_dir[2] > 0:
            drag_dir = -drag_dir

    if not has_drag:
        end_section = None
    end_girth = end_section[0] if end_section is not None else None
    end_max_r = end_section[2] if end_section is not None else None

    props = {
        "kind": kind,
        "use_guides": False,
        "use_frame": True,
        "start_max_radius": float(section.max_radius),
        "end_max_radius": float(end_max_r or section.max_radius),
        "initialized": True,
    }
    if kind == "tube":
        g0 = float(section.girth)
        g1 = float(end_girth or section.girth)
        tube_dir = drag_dir
        tube_len = float(length)
        if end_section is not None and end_section[1] is not None:
            chord = np.asarray(end_section[1], dtype=float) - np.asarray(section.center, dtype=float)
            chord_len = float(np.linalg.norm(chord))
            if chord_len > shaky:
                tube_dir = chord / chord_len
                tube_len = chord_len
        # Keep the measured girth, but only the width across the axis
        # sets panel clearance. A tilted ring also extends along the axis.
        opening = section.loop - section.center
        props["start_max_radius"] = float(np.linalg.norm(np.cross(opening, drag_dir), axis=1).max())
        advance = float(np.max(opening @ drag_dir))
        advance = min(max(0.0, advance), 0.5 * tube_len)
        start = section.center + advance * tube_dir
        tube_len -= advance
        if panels is not None:
            props["panels"] = int(panels)
        props.update({
            "start_girth": g0,
            "end_girth": g1,
            "length": tube_len,
            "ease": float(max(0.10 * min(g0, g1), min(0.005, 0.15 * min(g0, g1)))),
            "frame_center": tuple(float(v) for v in start),
            "frame_direction": tuple(float(v) for v in tube_dir),
            "frame_radial": tuple(float(v) for v in section.radial),
        })
    elif kind == "skirt":
        ease = float(max(0.015 * section.girth, min(0.004, 0.05 * section.girth)))
        props.update({
            "waist_girth": float(section.girth),
            "length": float(length),
            "flare": min(2.0, 1.0 + 0.98 * (widest_flare(section.girth + ease, length) - 1.0)),
            "ease": ease,
            # Skirt hangs toward local -Z, so align local +Z with -drag_dir.
            "frame_center": tuple(float(v) for v in section.center),
            "frame_direction": tuple(float(v) for v in (-drag_dir)),
            "frame_radial": tuple(float(v) for v in section.radial),
        })
    elif kind == "scarf":
        props.update({
            "neck_girth": float(section.girth),
            "length": float(length),
            "width": float(min(0.40 * section.girth, 0.65 * length)),
            "ease": float(max(0.24 * section.girth, min(0.01, 0.4 * section.girth))),
            # Scarf tails hang toward local -Z, so align local +Z with -drag_dir.
            "frame_center": tuple(float(v) for v in section.center),
            "frame_direction": tuple(float(v) for v in (-drag_dir)),
            "frame_radial": tuple(float(v) for v in section.radial),
        })
    return props


def scale_manual_guides(garment, factor, frames):
    """Resize each stand-in guide about its garment origin, leaving body guides alone."""
    for guide in garment.guides:
        if guide.id in frames:
            center = frames[guide.id][:3, 3]
            guide.location = tuple(center + (guide.location - center) * factor)
            guide.length *= factor
            guide.start_radius *= factor
            guide.end_radius *= factor
    for piece in garment.pieces:
        place = piece.placement
        if place and place.guide in frames:
            place.height *= factor
            place.location = tuple(v * factor for v in place.location)


def scale_guides(guides, factor):
    """Return copies of `guides` uniformly scaled about the origin by `factor`."""
    s = _check_positive(factor, "Scale", minimum=1e-4)
    return [
        document.Guide(
            g.id, g.name,
            tuple(float(v) * s for v in g.location),
            tuple(float(v) for v in g.rotation),
            float(g.length) * s,
            float(g.start_radius) * s,
            float(g.end_radius) * s,
        )
        for g in guides
    ]


def transform_garment_placement(garment, translation, rotation_matrix):
    """Apply rigid transform `(translation, rotation_matrix)` to all guides and placements."""
    t = np.asarray(translation, dtype=float)
    r = np.asarray(rotation_matrix, dtype=float)
    for g in garment.guides:
        g.location = tuple(float(v) for v in (r @ np.asarray(g.location, dtype=float) + t))
        g.rotation = body_guides.matrix_to_quat(r @ placement.rotation_matrix(g.rotation))
    for p in garment.pieces:
        if p.placement is None:
            continue
        if p.placement.guide is not None:
            # Guide placement `location` is a world-space offset vector added to guide_frame.
            p.placement.location = tuple(float(v) for v in (r @ np.asarray(p.placement.location, dtype=float)))
            p.placement.rotation = body_guides.matrix_to_quat(r @ placement.rotation_matrix(p.placement.rotation) @ r.T)
        else:
            p.placement.location = tuple(float(v) for v in (r @ np.asarray(p.placement.location, dtype=float) + t))
            p.placement.rotation = body_guides.matrix_to_quat(r @ placement.rotation_matrix(p.placement.rotation))
    document.validate(garment)


def move_guides(garment, translation, rotation_matrix):
    """Move the guides and what hangs on them. Free placements already follow the garment."""
    t, r = np.asarray(translation, dtype=float), np.asarray(rotation_matrix, dtype=float)
    for g in garment.guides:
        g.location = tuple(float(v) for v in r @ np.asarray(g.location, dtype=float) + t)
        g.rotation = body_guides.matrix_to_quat(r @ placement.rotation_matrix(g.rotation))
    for p in garment.pieces:
        if p.placement is not None and p.placement.guide is not None:
            p.placement.location = tuple(float(v) for v in r @ np.asarray(p.placement.location, dtype=float))
            p.placement.rotation = body_guides.matrix_to_quat(r @ placement.rotation_matrix(p.placement.rotation) @ r.T)


# --- Saved starter ID renewal and garment merging -----------------------------


def prepare_for_save(garment, root_matrix=None, *, preserve_guides=False, manual_frames=None):
    """Return a clean copy ready to save as a starter.

    Preserves fabrics, graphics image keys, seams, pairs, symmetry, stitches,
    buttons, buttonholes, attachments, elastics, trims, pins and tacks. Any guide placement
    is converted to a free placement, unless `preserve_guides` keeps curved
    placements in the garment's local frame for fitted sleeves or folds.
    """
    copy_g = copy.deepcopy(garment)
    by_id = {g.id: g for g in copy_g.guides}
    world = np.eye(4) if root_matrix is None else np.asarray(root_matrix, dtype=float)
    inv_world = np.linalg.inv(world)

    if preserve_guides:
        # A rolled sleeve or folded band needs its whole curved placement.
        frames = manual_frames or {}
        transforms = {}
        for guide in copy_g.guides:
            frame = frames.get(guide.id, world)
            inverse = np.linalg.inv(frame)
            scale = float(np.linalg.norm(frame[:3, 0]))
            rotation = inverse[:3, :3] * scale
            transforms[guide.id] = inverse, scale, rotation
            guide.location = tuple(inverse[:3, :3] @ np.asarray(guide.location) + inverse[:3, 3])
            guide.rotation = body_guides.matrix_to_quat(rotation @ placement.rotation_matrix(guide.rotation))
            guide.length /= scale
            guide.start_radius /= scale
            guide.end_radius /= scale
        for piece in copy_g.pieces:
            if piece.placement is not None and piece.placement.guide is not None:
                inverse, scale, rotation = transforms[piece.placement.guide]
                piece.placement.location = tuple(inverse[:3, :3] @ np.asarray(piece.placement.location))
                piece.placement.rotation = body_guides.matrix_to_quat(
                    rotation @ placement.rotation_matrix(piece.placement.rotation) @ rotation.T)
                piece.placement.height /= scale
        document.validate(copy_g)
        return copy_g

    for piece in copy_g.pieces:
        place = piece.placement
        if place is None or place.guide is None:
            continue
        guide = by_id.get(place.guide)
        if guide is None:
            piece.placement = None
            continue
        # Convert guide frame at piece origin to free placement in garment local space.
        w_origin, tx, ty, norm = placement.guide_frame(guide, place.around, place.height)
        ct, st = math.cos(place.tilt), math.sin(place.tilt)
        u = ct * tx + st * ty
        v = -st * tx + ct * ty
        rot_p = placement.rotation_matrix(place.rotation)
        basis_w = np.column_stack([u, v, norm]) @ rot_p.T
        origin_w = w_origin + np.asarray(place.location, dtype=float)
        origin_l = inv_world[:3, :3] @ origin_w + inv_world[:3, 3]
        rot_l = inv_world[:3, :3] @ basis_w
        # Orthonormalize in case root had uniform scale.
        u_svd, _, vt_svd = np.linalg.svd(rot_l)
        rot_ortho = u_svd @ vt_svd
        if np.linalg.det(rot_ortho) < 0:
            u_svd[:, -1] *= -1
            rot_ortho = u_svd @ vt_svd
        piece.placement = Placement(
            guide=None,
            location=tuple(float(x) for x in origin_l),
            rotation=body_guides.matrix_to_quat(rot_ortho),
        )

    copy_g.guides = []
    document.validate(copy_g)
    return copy_g


def renew_ids(garment):
    """Return a copy of `garment` with fresh sequential IDs starting from 1."""
    fresh = Garment(
        name=garment.name,
        default_fabric="",
        fabrics=[],
        particle_distance=garment.particle_distance,
    )
    _, _ = merge_garment(fresh, garment, replace_default_fabric=True)
    return fresh


def merge_garment(target, source, replace_default_fabric=False):
    """Merge named looks and sizes, renewing every incoming part's ID."""
    from . import colorways
    return colorways.merge(target, source, replace_default_fabric, _merge_sizes)


def _merge_sizes(target, source, replace_default_fabric=False):
    if (target.size_base is not None or source.size_base is not None
            or target.base_size != source.base_size):
        from . import sizes
        return sizes.merge(target, source, replace_default_fabric, _merge_garment)
    return _merge_garment(target, source, replace_default_fabric)


def _merge_garment(target, source, replace_default_fabric=False):
    """Merge `source` into `target` with new IDs, shifting 2D layouts apart.

    Returns `(new_piece_ids, id_map)` where `id_map` maps every old ID in
    `source` to its new ID in `target`.
    """
    src = copy.deepcopy(source)
    id_map = {}

    def renew(old_id):
        kind = old_id.split("-")[0]
        new_id = target.new_id(kind)
        id_map[old_id] = new_id
        return new_id

    # Fabrics
    existing_fab_names = {f.name for f in target.fabrics}
    for fab in src.fabrics:
        fab.id = renew(fab.id)
        if fab.name in existing_fab_names and not replace_default_fabric:
            base, n = fab.name, 2
            while f"{base} {n}" in existing_fab_names:
                n += 1
            fab.name = f"{base} {n}"
        existing_fab_names.add(fab.name)
        target.fabrics.append(fab)
    src_default_fab = id_map.get(src.default_fabric, target.default_fabric)
    if replace_default_fabric:
        target.default_fabric = src_default_fab

    # Guides: reuse identical existing guides, update unused same-name guides,
    # and add used differing guides with fresh IDs so existing pieces never jump.
    def _guides_match(a, b):
        if a.name != b.name:
            return False
        if not (
            np.allclose(a.location, b.location, rtol=1e-5, atol=1e-5)
            and math.isclose(a.length, b.length, rel_tol=1e-5, abs_tol=1e-5)
            and math.isclose(a.start_radius, b.start_radius, rel_tol=1e-5, abs_tol=1e-5)
            and math.isclose(a.end_radius, b.end_radius, rel_tol=1e-5, abs_tol=1e-5)
        ):
            return False
        qa = np.asarray(a.rotation, dtype=float)
        qb = np.asarray(b.rotation, dtype=float)
        return abs(float(qa @ qb)) >= 1.0 - 1e-5

    def used_guides(garment):
        used = {p.placement.guide for p in garment.pieces if p.placement and p.placement.guide}
        # Trouser panels refer to the legs, but their shared waist needs the torso too.
        used.update(torso.id for torso, *_ in trouser_panels(garment))
        return used

    target_used_guides = used_guides(target)
    src_used_guides = used_guides(src)
    target_had_guides = bool(target.guides)
    existing_guide_names = {g.name for g in target.guides}
    for g in src.guides:
        old_id = g.id
        matched = next((eg for eg in target.guides if _guides_match(eg, g)), None)
        if matched is not None:
            id_map[old_id] = matched.id
            continue
        if target_had_guides and old_id not in src_used_guides:
            continue
        reusable = next(
            (eg for eg in target.guides if eg.name == g.name and eg.id not in target_used_guides),
            None,
        )
        if reusable is not None:
            reusable.location = g.location
            reusable.rotation = g.rotation
            reusable.length = g.length
            reusable.start_radius = g.start_radius
            reusable.end_radius = g.end_radius
            id_map[old_id] = reusable.id
            continue
        g.id = renew(old_id)
        if g.name in existing_guide_names:
            base, n = g.name, 2
            while f"{base} {n}" in existing_guide_names:
                n += 1
            g.name = f"{base} {n}"
        existing_guide_names.add(g.name)
        target.guides.append(g)

    # Shift incoming pieces to the right of existing pieces on the pattern table.
    offset = np.zeros(2)
    if target.pieces and src.pieces:
        existing_max_x = max(picking.piece_bounds(p)[1][0] for p in target.pieces)
        incoming_min_x = min(picking.piece_bounds(p)[0][0] for p in src.pieces)
        widths = [picking.piece_bounds(p)[1][0] - picking.piece_bounds(p)[0][0] for p in src.pieces]
        gap = max(0.05, 0.15 * float(np.median(widths)))
        offset = np.array([existing_max_x + gap - incoming_min_x, 0.0])

    new_piece_ids = []
    for piece in src.pieces:
        piece.id = renew(piece.id)
        new_piece_ids.append(piece.id)
        # JSON key order can put point-100 before point-99. Renew in
        # creation order so a saved starter keeps its mesh on reload.
        order = sorted(piece.points, key=lambda key: (len(key), key))
        piece.points = {renew(pid): piece.points[pid] for pid in order}
        for edge in piece_edges(piece):
            edge.id = renew(edge.id)
            edge.start = id_map[edge.start]
            edge.end = id_map[edge.end]
        for line in piece.lines:
            line.id = renew(line.id)
        for notch in piece.notches:
            notch.id = renew(notch.id)
            notch.edge = id_map[notch.edge]
        for graphic in piece.graphics:
            graphic.id = renew(graphic.id)
        for item in piece.hardware:
            item.id = renew(item.id)
            item.mesh = id_map.get(item.mesh) or renew(item.mesh)
        for bh in piece.buttonholes:
            bh.id = renew(bh.id)
        for btn in piece.buttons:
            btn.id = renew(btn.id)
        for pin in piece.pins:
            pin.id = renew(pin.id)
            if pin.path is not None:
                pin.path = id_map[pin.path]
            if pin.area is not None:
                from . import pins
                pin.area.frame = pins._remap_frame(pin.area.frame, id_map)
        for point in piece.tack_points:
            point.id = renew(point.id)
        if piece.symmetry is not None:
            piece.symmetry = {id_map[k]: id_map[v] for k, v in piece.symmetry.items()}
        if piece.fabric is not None:
            piece.fabric = id_map[piece.fabric]
        elif not replace_default_fabric:
            # Keep imported piece's own fabric instead of silently switching to target's default.
            piece.fabric = src_default_fab
        if piece.particle_distance is None and src.particle_distance != target.particle_distance:
            piece.particle_distance = src.particle_distance
        if piece.placement is not None and piece.placement.guide is not None:
            piece.placement.guide = id_map[piece.placement.guide]
        piece.layout.position = _vec(np.add(piece.layout.position, offset))
        target.pieces.append(piece)

    # Remap button -> buttonhole links after all pieces are renewed.
    for pid in new_piece_ids:
        piece = target.piece(pid)
        for btn in piece.buttons:
            if btn.hole is not None:
                btn.hole = id_map.get(btn.hole)
                if btn.hole is None:
                    btn.fastened = False

    # Seams, pairs and edge treatments.
    for seam in src.seams:
        seam.id = renew(seam.id)
        seam.a = [Span(id_map[s.edge], s.start, s.end) for s in seam.a]
        seam.b = [Span(id_map[s.edge], s.start, s.end) for s in seam.b]
        target.seams.append(seam)
    for pair in src.pairs:
        pair.id = renew(pair.id)
        pair.a = id_map[pair.a]
        pair.b = id_map[pair.b]
        pair.match = {id_map[k]: id_map[v] for k, v in pair.match.items()}
        target.pairs.append(pair)
    for att in src.attachments:
        att.id = renew(att.id)
        att.spans = [Span(id_map[s.edge], s.start, s.end) for s in att.spans]
        target.attachments.append(att)
    for st in src.stitches:
        st.id = renew(st.id)
        st.spans = [Span(id_map[s.edge], s.start, s.end) for s in st.spans]
        target.stitches.append(st)
    for tack in src.tacks:
        tack.id, tack.a = renew(tack.id), id_map[tack.a]
        tack.b = None if tack.b is None else id_map[tack.b]
        target.tacks.append(tack)
    for el in src.elastics:
        el.id = renew(el.id)
        el.spans = [Span(id_map[s.edge], s.start, s.end) for s in el.spans]
        target.elastics.append(el)
    for trim in src.trims:
        trim.id = renew(trim.id)
        trim.spans = [Span(id_map[s.edge], s.start, s.end) for s in trim.spans]
        if trim.fabric is not None:
            trim.fabric = id_map[trim.fabric]
        target.trims.append(trim)

    document.validate(target)
    return new_piece_ids, id_map
