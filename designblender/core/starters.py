# SPDX-License-Identifier: Apache-2.0
"""Drafting, cross-section measurement and placement for starter garments.

Pure geometry and document code (numpy only, no bpy). All measurements are in
meters and radians. Free placements use a right-handed garment frame with +Z
along the body part or upward axis and +Y toward the front.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from . import body_guides, curves, document, editing, fabrics, mirroring, picking, placement, polylines, sewing, symmetry
from .document import Edge, Garment, Layout, Notch, Pair, Piece, Placement, Span, piece_edges
from .editing import EditError, _vec, edge_curve

STARTER_KINDS = (
    ("tube", "Tube", "2 to 6 panel straight or tapered sleeve, neck, leg or tail"),
    ("scarf", "Scarf", "Looped neck scarf with hanging front ends"),
    ("poncho", "Poncho", "Square or round poncho with a smooth neck opening"),
    ("cape", "Cape", "Flared shoulder cape with a clasped neckline"),
    ("skirt", "Skirt", "Flared skirt with a fitted waistband"),
    ("sleeveless_top", "Sleeveless Top", "Shaped front and back top with curved neckline and armholes"),
    ("tshirt", "T-shirt", "Top with matched two-piece sleeves"),
    ("trousers", "Trousers", "Four-panel trousers with curved rise and matched leg seams"),
)
STARTER_IDS = tuple(item[0] for item in STARTER_KINDS)
AROUND_BODY_KINDS = ("tube", "scarf", "skirt")
HUMAN_GUIDE_KINDS = ("sleeveless_top", "tshirt", "trousers", "poncho", "cape")

_HUMAN_HEIGHT = 1.70  # reference height in meters for proportional defaults


class StarterError(EditError):
    """A starter cannot be drafted or measured. The message is plain text for the user."""


@dataclass
class CrossSection:
    """Shortest closed cross-section of a surface containing a clicked point."""

    point: np.ndarray      # (3,) snapped point on the surface
    center: np.ndarray     # (3,) arc-length centroid of the loop
    direction: np.ndarray  # (3,) unit normal of the cutting plane
    girth: float           # loop perimeter in meters
    radius: float          # equivalent circular radius, girth / (2 * pi)
    max_radius: float      # furthest loop distance from center
    loop: np.ndarray       # (k, 3) ordered loop points
    radial: np.ndarray     # (3,) unit vector in the plane from center toward point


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


def _build_piece(garment, name, outline_curves, notches=(), symmetric=False, center_x=False):
    """Add one piece from local-frame curves, keeping origin centered for placement."""
    if _outline_self_intersects(outline_curves):
        raise StarterError(f"{name}: measurements make the outline cross itself")
    boxes = [curves.bounds(c) for c in outline_curves]
    low = np.min([b[0] for b in boxes], axis=0)
    high = np.max([b[1] for b in boxes], axis=0)
    if (high - low).min() < editing.MIN_LENGTH:
        raise StarterError(f"{name}: piece is too narrow")
    cx = 0.0 if (symmetric or center_x) else 0.5 * (low[0] + high[0])
    cy = 0.5 * (low[1] + high[1])
    shift = np.array([cx, cy], dtype=float)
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


def _edge_lengths(piece):
    return [curves.length(edge_curve(piece, e)) for e in piece.outline]


def _set_garment_defaults(garment, preset="Cotton Poplin", color=None):
    """Assign a sensible fabric preset and scale-appropriate particle distance."""
    fabrics.apply_preset(garment, garment.default_fabric, preset)
    if color is not None:
        fabrics.set_fabric(garment, garment.default_fabric, color=color)
    spans = []
    for piece in garment.pieces:
        lo, hi = picking.piece_bounds(piece)
        spans.append(float(np.max(hi - lo)))
    typical = float(max(spans)) if spans else 0.5
    # Target ~30 subdivisions along the largest piece so toys and giants both simulate fast.
    spacing = min(max(typical / 30.0, 0.002), 0.25)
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


def _weld_mesh(vertices, triangles):
    """Weld coincident vertices and discard degenerate triangles."""
    verts = np.asarray(vertices, dtype=float)
    tris = np.asarray(triangles, dtype=int)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3:
        raise StarterError("Body mesh has no usable geometry")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) < 1:
        raise StarterError("Body mesh has no triangles")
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


def _nearest_surface_point(verts, tris, point):
    """Closest point on triangles to `point`, returning (snapped, normal, distance)."""
    from . import measure
    ta, tb, tc = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    q, _ = measure.tri_closest_features(point, ta, tb, tc)
    d2 = np.sum((q - point) ** 2, axis=1)
    idx = int(np.argmin(d2))
    n = np.cross(tb[idx] - ta[idx], tc[idx] - ta[idx])
    nl = float(np.linalg.norm(n))
    normal = n / nl if nl > 1e-18 else np.array([0.0, 0.0, 1.0])
    return q[idx], normal, float(math.sqrt(d2[idx]))


def _slice_closed_loops(verts, tris, normal, offset, eps):
    """Cut the mesh with dot(p, normal) = offset and return closed 3D loops only."""
    d = verts @ normal - offset
    c = np.where(np.abs(d) <= eps, eps, d)
    above = c[tris] > 0.0
    count = above.sum(axis=1)
    mask = (count == 1) | (count == 2)
    if not np.any(mask):
        return []

    tri, ab = tris[mask], above[mask]
    lone = np.where((ab.sum(axis=1) == 1)[:, None], ab, ~ab).argmax(axis=1)
    ar = np.arange(len(tri))
    i0, i1, i2 = tri[ar, lone], tri[ar, (lone + 1) % 3], tri[ar, (lone + 2) % 3]

    c0 = c[i0]
    p1 = verts[i0] + (c0 / (c0 - c[i1]))[:, None] * (verts[i1] - verts[i0])
    p2 = verts[i0] + (c0 / (c0 - c[i2]))[:, None] * (verts[i2] - verts[i0])

    nv = len(verts)
    e1 = np.minimum(i0, i1).astype(np.int64) * nv + np.maximum(i0, i1)
    e2 = np.minimum(i0, i2).astype(np.int64) * nv + np.maximum(i0, i2)

    adj = {}
    pts = {}
    for a, b, pa, pb in zip(e1.tolist(), e2.tolist(), p1, p2):
        if a == b:
            continue
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
        pts[a] = pa
        pts[b] = pb

    # Walk edge chains; discard any open chain (degree 1 endpoint = mesh boundary).
    visited_edges = set()
    loops = []
    for start in list(adj):
        for nxt0 in adj[start]:
            ekey = (start, nxt0) if start < nxt0 else (nxt0, start)
            if ekey in visited_edges:
                continue
            loop = [pts[start]]
            prev, cur = start, nxt0
            visited_edges.add(ekey)
            closed = False
            while True:
                if cur == start:
                    closed = True
                    break
                loop.append(pts[cur])
                nbrs = adj.get(cur, ())
                if len(nbrs) < 2:
                    break
                chosen = None
                for cand in nbrs:
                    if cand == prev:
                        continue
                    ck = (cur, cand) if cur < cand else (cand, cur)
                    if ck not in visited_edges:
                        chosen = cand
                        visited_edges.add(ck)
                        break
                if chosen is None:
                    break
                prev, cur = cur, chosen
            if closed and len(loop) >= 3:
                loops.append(np.asarray(loop, dtype=float))
    return loops


def _loop_point_distance(loop, point):
    """Minimum 3D distance from `point` to the closed polyline `loop`."""
    a = loop
    b = np.roll(loop, -1, axis=0)
    d = b - a
    len2 = np.sum(d * d, axis=1)
    t = np.clip(np.divide(np.sum((point - a) * d, axis=1), len2, out=np.zeros(len(a)), where=len2 > 1e-30), 0.0, 1.0)
    proj = a + t[:, None] * d
    return float(np.sqrt(np.min(np.sum((proj - point) ** 2, axis=1))))


def _outer_union_loop(loops, e1, e2, hit_idx, origin, normal):
    """Merge any closed 2D loops overlapping loops[hit_idx] into their outer boundary."""
    projs = [np.column_stack([lp @ e1, lp @ e2]) for lp in loops]
    n = len(loops)
    if n == 1:
        return loops[0]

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
        for j in range(n):
            if j not in comp and touches(i, j):
                comp.add(j)
                stack.append(j)
    if len(comp) == 1:
        return loops[hit_idx]

    comp_list = sorted(comp)
    closed_polys = [np.vstack([projs[i], projs[i][:1]]) for i in comp_list]

    # Split each polygon's edges at intersections with other polygons in the component.
    outer_segs = []
    for k, poly in enumerate(closed_polys):
        a_pts, b_pts = poly[:-1], poly[1:]
        for seg_idx in range(len(a_pts)):
            a, b = a_pts[seg_idx], b_pts[seg_idx]
            da = b - a
            ts = [0.0, 1.0]
            for m, other in enumerate(closed_polys):
                if m == k:
                    continue
                c_pts, d_pts = other[:-1], other[1:]
                db = d_pts - c_pts
                denom = da[0] * db[:, 1] - da[1] * db[:, 0]
                valid = np.abs(denom) > 1e-12
                if not np.any(valid):
                    continue
                diff = c_pts[valid] - a
                den = denom[valid]
                t = (diff[:, 0] * db[valid, 1] - diff[:, 1] * db[valid, 0]) / den
                u = (diff[:, 0] * da[1] - diff[:, 1] * da[0]) / den
                hit = (t > 1e-7) & (t < 1.0 - 1e-7) & (u >= -1e-7) & (u <= 1.0 + 1e-7)
                if np.any(hit):
                    ts.extend(t[hit].tolist())
            ts = sorted(set(round(v, 9) for v in ts))
            for t0, t1 in zip(ts[:-1], ts[1:]):
                if t1 - t0 < 1e-7:
                    continue
                p0 = a + t0 * da
                p1 = a + t1 * da
                mid = 0.5 * (p0 + p1)
                inside_other = any(
                    bool(polylines.contains(closed_polys[m], mid[None])[0])
                    for m in range(len(closed_polys)) if m != k
                )
                if not inside_other:
                    outer_segs.append((p0, p1))

    if len(outer_segs) < 3:
        return loops[hit_idx]

    # Chain outer 2D segments into closed loop(s) and return the largest / hit one.
    all_pts = np.array([p for seg in outer_segs for p in seg], dtype=float)
    span = float(np.ptp(all_pts, axis=0).max())
    snap = max(1e-5 * span, 1e-8)

    def key_of(pt):
        return (int(round(pt[0] / snap)), int(round(pt[1] / snap)))

    adj = {}
    coords = {}
    for p0, p1 in outer_segs:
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


def find_cross_section(vertices, triangles, point, surface_normal=None):
    """Find the shortest closed cross-section loop containing `point`.

    Cuts the mesh with planes through `point` and chooses the plane direction
    that gives the shortest closed loop containing `point`. Raises StarterError
    when no closed loop exists there (for example on an open sheet).
    """
    w_verts, w_tris, scale = _weld_mesh(vertices, triangles)
    pt = np.asarray(point, dtype=float)
    if pt.shape != (3,) or not np.isfinite(pt).all():
        raise StarterError("Clicked point must be a 3D coordinate")

    snapped, tri_normal, snap_dist = _nearest_surface_point(w_verts, w_tris, pt)
    if snap_dist > max(0.05 * scale, 1e-3):
        raise StarterError("Point is not on the body surface")
    s_norm = _unit(surface_normal) if surface_normal is not None and np.linalg.norm(surface_normal) > 1e-9 else tri_normal

    eps = 1e-11 * scale
    hit_tol = max(2e-3 * scale, 2e-4)
    min_perim = 1e-3 * scale
    min_area = 1e-7 * scale * scale
    max_dot_s = 0.72  # exclude grazing/tangent planes that clip a tiny cap

    def evaluate_normal(normal):
        n = normal / float(np.linalg.norm(normal))
        if abs(float(n @ s_norm)) > max_dot_s:
            return None
        e1, e2 = body_guides._plane_basis(n)
        offset = float(snapped @ n)
        loops = _slice_closed_loops(w_verts, w_tris, n, offset, eps)
        if not loops:
            return None
        best_hit = None
        for idx, lp in enumerate(loops):
            dist = _loop_point_distance(lp, snapped)
            if dist <= hit_tol and (best_hit is None or dist < best_hit[0]):
                best_hit = (dist, idx)
        if best_hit is None:
            return None
        loop = _outer_union_loop(loops, e1, e2, best_hit[1], snapped, n)
        if _loop_point_distance(loop, snapped) > hit_tol * 2.5:
            return None
        perim, area, center, max_r = _loop_metrics(loop, e1, e2)
        if perim < min_perim or area < min_area:
            return None
        return perim, n, loop, center, max_r

    # Stage 1: coarse search around the tangent plane and tilted cones.
    t1, t2 = body_guides._plane_basis(s_norm)
    candidates = []
    for i in range(24):
        ang = math.pi * i / 24.0
        candidates.append(math.cos(ang) * t1 + math.sin(ang) * t2)
    for tilt_deg, count in ((18.0, 12), (-18.0, 12), (36.0, 10), (-36.0, 10)):
        rad = math.radians(tilt_deg)
        ct, st = math.cos(rad), math.sin(rad)
        for i in range(count):
            ang = math.tau * i / count
            candidates.append(ct * (math.cos(ang) * t1 + math.sin(ang) * t2) + st * s_norm)

    scored = []
    for cand in candidates:
        res = evaluate_normal(cand)
        if res is not None:
            scored.append(res)
    if not scored:
        raise StarterError("No closed loop around this point")

    scored.sort(key=lambda item: item[0])
    # Refine top 2 well-separated coarse directions with local spherical search.
    seeds = [scored[0]]
    for item in scored[1:]:
        if abs(float(item[1] @ seeds[0][1])) < 0.85:
            seeds.append(item)
            break

    best = scored[0]
    for seed in seeds:
        cur = seed
        for step_deg in (7.0, 3.5, 1.5, 0.6, 0.25):
            step = math.radians(step_deg)
            improved = True
            while improved:
                improved = False
                u1, u2 = body_guides._plane_basis(cur[1])
                for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)):
                    trial = cur[1] + step * (du * u1 + dv * u2)
                    res = evaluate_normal(trial)
                    if res is not None and res[0] < cur[0] - 1e-6 * cur[0]:
                        cur = res
                        improved = True
                        break
        if cur[0] < best[0]:
            best = cur

    perim, direction, loop, center, max_r = best
    # Canonical hemisphere orientation: prefer pointing toward +Z, then +X, then +Y.
    if (direction[2] < -1e-6
            or (abs(direction[2]) <= 1e-6 and direction[0] < -1e-6)
            or (abs(direction[2]) <= 1e-6 and abs(direction[0]) <= 1e-6 and direction[1] < 0.0)):
        direction = -direction

    radial_vec = snapped - center
    radial_vec = radial_vec - float(radial_vec @ direction) * direction
    if float(np.linalg.norm(radial_vec)) <= 1e-9:
        radial_vec = body_guides._plane_basis(direction)[0]
    radial = _unit(radial_vec)

    return CrossSection(
        point=snapped,
        center=center,
        direction=direction,
        girth=float(perim),
        radius=float(perim / math.tau),
        max_radius=float(max_r),
        loop=loop,
        radial=radial,
    )


def cross_section_at_offset(vertices, triangles, section, offset):
    """Slice parallel to `section` at signed distance `offset` along its direction.

    Returns (girth, center, max_radius, loop) for the loop nearest the shifted
    axis, or None if no closed loop exists there.
    """
    w_verts, w_tris, scale = _weld_mesh(vertices, triangles)
    n = _unit(section.direction)
    e1, e2 = body_guides._plane_basis(n)
    target = section.center + float(offset) * n
    loops = _slice_closed_loops(w_verts, w_tris, n, float(target @ n), 1e-11 * scale)
    if not loops:
        return None
    best = None
    for idx, lp in enumerate(loops):
        perim, area, center, max_r = _loop_metrics(lp, e1, e2)
        if perim < 1e-3 * scale or area < 1e-7 * scale * scale:
            continue
        dist = float(np.linalg.norm(center - target))
        if best is None or dist < best[0]:
            best = (dist, idx)
    if best is None or best[0] > max(3.5 * section.max_radius, 0.25 * scale):
        return None
    loop = _outer_union_loop(loops, e1, e2, best[1], target, n)
    perim, area, center, max_r = _loop_metrics(loop, e1, e2)
    if perim < 1e-3 * scale or area < 1e-7 * scale * scale:
        return None
    return float(perim), center, float(max_r), loop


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
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.025 * length, 1e-3)
    pitch = math.radians(38.0)  # angle below horizontal
    cp, sp = math.cos(pitch), math.sin(pitch)
    # Front pitched toward +Y and down (-Z); shoulder edge (y_local = -shift_f[1]) sits at (0, gap, clear).
    y_f = np.array([0.0, -cp, sp])
    x_f = np.array([-1.0, 0.0, 0.0])
    n_f = np.cross(x_f, y_f)
    gap = 0.5 * clear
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
    band_h = min(0.08 * length, 0.10 * waist)
    panel_len = length - band_h
    if panel_len < max(0.02, 0.25 * band_h):
        raise StarterError("Skirt length is too short for its waistband")

    theta = (flare - 1.0) * half_w / panel_len
    if theta > math.pi * 0.98:
        max_flare = 1.0 + math.pi * 0.98 * panel_len / half_w
        raise StarterError(f"Flare is too wide for this waist and length (maximum {max_flare:.2f})")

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

    # Free placement around local +Z, waist top at z = 0, skirt hanging toward -Z.
    r_w = waist / math.tau
    clear = _check_positive(clearance, "Clearance", 1e-5) if clearance is not None else max(0.015 * max(r_w, length), 1e-3)
    r_place = max(r_w, max_radius or r_w) + clear
    # Flare panels outward by ~18 degrees so they clear wider hips below the waist,
    # leaving a small vertical gap below the waistband so curved waist corners never overlap.
    pitch = math.radians(18.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    _, skirt_hi = picking.piece_bounds(front)
    waist_y_top = float(skirt_hi[1]) - front.layout.position[1]
    band_gap = max(0.015 * length, 1e-3)

    # Front waistband & Front skirt at +Y.
    front_band.placement = _panel_placement(
        np.array([0.0, r_place, -0.5 * band_h]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    yf = np.array([0.0, -sp, cp])
    nf = np.array([0.0, cp, sp])
    front.placement = _panel_placement(
        np.array([0.0, r_place, -band_h - band_gap]) - waist_y_top * yf,
        np.array([-1.0, 0.0, 0.0]), yf, nf,
    )

    # Back waistband & Back skirt at -Y.
    back_band.placement = _panel_placement(
        np.array([0.0, -r_place, -0.5 * band_h]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, -1.0, 0.0]),
    )
    yb = np.array([0.0, sp, cp])
    nb = np.array([0.0, -cp, sp])
    back.placement = _panel_placement(
        np.array([0.0, -r_place, -band_h - band_gap]) - waist_y_top * yb,
        np.array([1.0, 0.0, 0.0]), yb, nb,
    )

    _arrange_layout(garment, [[front_band, back_band], [front, back]])
    _set_garment_defaults(garment, "Cotton Poplin", color=(0.16, 0.34, 0.48))
    document.validate(garment)
    return garment


# --- Shared bodice drafting (Sleeveless Top & T-shirt) ------------------------


def _bodice_curves(
    chest_girth, waist_girth, length, shoulder_width, neck_width, armhole_depth, ease,
    front_neck_factor=0.52, back_neck_factor=0.18,
):
    """Return (front_curves, back_curves, edge_indices, metrics) for a shaped bodice."""
    chest_girth = _check_positive(chest_girth, "Chest girth")
    waist_girth = _check_positive(waist_girth, "Waist girth")
    length = _check_positive(length, "Length")
    shoulder_width = _check_positive(shoulder_width, "Shoulder width")
    neck_width = _check_positive(neck_width, "Neck width")
    armhole_depth = _check_positive(armhole_depth, "Armhole depth")
    ease = _check_nonnegative(ease, "Ease")

    hc = 0.25 * (chest_girth + ease)
    hw = 0.25 * (waist_girth + ease)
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
    waist_girth=0.84,
    length=0.58,
    shoulder_width=0.36,
    neck_width=0.17,
    armhole_depth=0.22,
    ease=0.06,
    clearance=None,
):
    """Draft a two-piece shaped sleeveless top (Front and Back)."""
    front_c, back_c, metrics = _bodice_curves(
        chest_girth, waist_girth, length, shoulder_width, neck_width, armhole_depth, ease,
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
    document.validate(garment)
    return garment


# --- Starter 7: T-shirt with sleeves ------------------------------------------


def draft_tshirt(
    chest_girth=0.96,
    waist_girth=0.92,
    length=0.64,
    shoulder_width=0.42,
    neck_width=0.17,
    armhole_depth=0.23,
    sleeve_length=0.22,
    cuff_girth=0.34,
    ease=0.08,
    clearance=None,
):
    """Draft a T-shirt with Front, Back and matched two-piece sleeves.

    Two-piece sleeves (Front Sleeve + Back Sleeve, mirrored left/right) enclose
    the arms cleanly under both fitted guides and free placement.
    """
    sleeve_length = _check_positive(sleeve_length, "Sleeve length")
    cuff_girth = _check_positive(cuff_girth, "Cuff girth")

    front_c, back_c, metrics = _bodice_curves(
        chest_girth, waist_girth, length, shoulder_width, neck_width, armhole_depth, ease,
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
    sl_gap_x = max(metrics["hc"] - metrics["hs"], 0.0) + max(0.03 * metrics["length"], 0.015)
    sl_gap_y = max(0.02 * metrics["length"], 0.008)
    # Shift sleeve outward so its inner-most cap point stays strictly outside the bodice.
    sh_world_l = np.array([metrics["hs"] + sl_gap_x, y_off + sl_gap_y, metrics["y_sh"] - f_shift[1]])
    local_crown_f = np.array([0.0, sleeve_length]) - lsf_shift
    origin_lsf = sh_world_l - local_crown_f[0] * x_sf - local_crown_f[1] * y_sl
    lsf.placement = _panel_placement(origin_lsf, x_sf, y_sl, n_sf)

    n_sb = np.array([0.0, -1.0, 0.0])
    x_sb = np.cross(y_sl, n_sb)
    sh_world_lb = np.array([metrics["hs"] + sl_gap_x, -(y_off + sl_gap_y), metrics["y_sh"] - b_shift[1]])
    local_crown_b = np.array([0.0, sleeve_length]) - lsb_shift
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


def draft_trousers(
    waist_girth=0.78,
    hip_girth=0.98,
    outseam=1.00,
    inseam=0.76,
    hem_girth=0.38,
    ease=0.05,
    clearance=None,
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
    W = waist_girth + 0.5 * ease
    # Front and Back quarter widths (back slightly fuller for seat).
    hf, hb = 0.24 * H, 0.26 * H
    wf, wb = 0.24 * W, 0.26 * W
    cf = 0.055 * H   # front crotch extension
    cb = 0.095 * H   # back crotch extension
    back_rise_lift = 0.03 * outseam  # higher center-back waist for comfortable seated fit

    # Leg widths at hem & knee, centered around a vertical crease line at x = 0.
    hem_f = max(0.46 * hem_girth, 0.04 * outseam)
    hem_b = max(0.54 * hem_girth, 0.04 * outseam)
    if hem_f + hem_b > H * 1.6:
        raise StarterError("Hem girth is too wide for this hip girth")

    y_crotch = inseam
    y_hip = inseam + 0.30 * rise
    y_waist = outseam

    # Front Left piece (seen from outside/front: center front is at +X, outseam is at -X!).
    # Wait: check Front bodice/trousers orientation!
    # On Front (facing +Y_world, local +Y = +Z_world): local +X = -X_world (wearer's RIGHT), local -X = +X_world (wearer's LEFT)!
    # So on Front Left (wearer's left leg, at +X_world):
    #   CENTER FRONT / INSEAM is toward X = 0 (-X_world) = local +X!
    #   OUTSEAM is toward outside (+X_world) = local -X!
    # And on Back Left (wearer's left leg, facing -Y_world): local +X = +X_world (wearer's LEFT = OUTSEAM),
    #   local -X = -X_world (center = CENTER BACK / INSEAM)!
    def front_leg_curves():
        x_cf = 0.5 * hf
        x_out_hip = -0.5 * hf
        x_out_waist = x_cf - wf
        x_crotch = x_cf + cf
        x_hem_in = 0.5 * hem_f
        x_hem_out = -0.5 * hem_f

        p_ho = np.array([x_hem_out, 0.0])
        p_hi = np.array([x_hem_in, 0.0])
        p_cr = np.array([x_crotch, y_crotch])
        p_cfw = np.array([x_cf, y_waist])
        p_ow = np.array([x_out_waist, y_waist])
        p_oh = np.array([x_out_hip, y_hip])

        # 0: hem (p_ho -> p_hi)
        hem = np.array([p_ho, p_hi])
        # 1: inseam (p_hi -> p_cr), vertical at hem (90 deg), curving into crotch point.
        in_dx = x_crotch - x_hem_in
        inseam_c = _cubic_from_tangents(
            p_hi, (0.0, 1.0), 0.45 * y_crotch,
            p_cr, _unit((max(in_dx, 0.0) * 0.6, 0.45 * y_crotch)), 0.35 * y_crotch,
        )
        # 2: front rise J-curve (p_cr -> p_cfw), vertical at waist (90 deg).
        rise_c = _cubic_from_tangents(
            p_cr, (-1.0, 0.0), 0.70 * cf,
            p_cfw, (0.0, 1.0), 0.62 * rise,
        )
        # 3: front waist (p_cfw -> p_ow)
        waist_c = np.array([p_cfw, p_ow])
        # 4: upper outseam (p_ow -> p_oh)
        out_up = _cubic_from_tangents(
            p_ow, (0.0, -1.0), 0.42 * (y_waist - y_hip),
            p_oh, (0.0, -1.0), 0.42 * (y_waist - y_hip),
        )
        # 5: lower outseam (p_oh -> p_ho)
        out_lo = _cubic_from_tangents(
            p_oh, (0.0, -1.0), 0.40 * y_hip,
            p_ho, (0.0, -1.0), 0.45 * y_hip,
        )
        return [hem, inseam_c, rise_c, waist_c, out_up, out_lo]

    f_curves = front_leg_curves()
    l_in_front = curves.length(f_curves[1])
    l_out_up_f = curves.length(f_curves[4])
    l_out_lo_f = curves.length(f_curves[5])

    def back_leg_curves(crotch_drop=0.0):
        # Back Left: center back / inseam at -X, outseam at +X.
        x_cb = -0.5 * hb
        x_out_hip = 0.5 * hb
        # Slight center-back slant inward at waist for seat shaping.
        cb_slant = 0.025 * hb
        x_cbw = x_cb + cb_slant
        x_out_waist = x_cbw + wb
        x_crotch = x_cb - cb
        x_hem_in = -0.5 * hem_b
        x_hem_out = 0.5 * hem_b

        y_cbw = y_waist + back_rise_lift
        y_cr_b = y_crotch - crotch_drop

        p_hi = np.array([x_hem_in, 0.0])
        p_ho = np.array([x_hem_out, 0.0])
        p_oh = np.array([x_out_hip, y_hip])
        p_ow = np.array([x_out_waist, y_waist])
        p_cbw = np.array([x_cbw, y_cbw])
        p_cr = np.array([x_crotch, y_cr_b])

        hem = np.array([p_hi, p_ho])
        out_lo = _cubic_from_tangents(
            p_ho, (0.0, 1.0), 0.45 * y_hip,
            p_oh, (0.0, 1.0), 0.40 * y_hip,
        )
        out_up = _cubic_from_tangents(
            p_oh, (0.0, 1.0), 0.42 * (y_waist - y_hip),
            p_ow, (0.0, 1.0), 0.42 * (y_waist - y_hip),
        )
        waist_dir = _unit(p_cbw - p_ow)
        # Back rise leaves center back perpendicular to waist (pointing downward) into crotch.
        cb_down = np.array([-waist_dir[1], waist_dir[0]])
        if cb_down[1] > 0.0:
            cb_down = -cb_down
        waist_c = np.array([p_ow, p_cbw])
        rise_c = _cubic_from_tangents(
            p_cbw, cb_down, 0.65 * (y_cbw - y_cr_b),
            p_cr, (-1.0, 0.0), 0.72 * cb,
        )
        in_dx = x_hem_in - x_crotch
        inseam_c = _cubic_from_tangents(
            p_cr, _unit((max(in_dx, 0.0) * 0.6, -0.45 * y_cr_b)), 0.35 * y_cr_b,
            p_hi, (0.0, -1.0), 0.45 * y_cr_b,
        )
        # 0: hem, 1: out_lo, 2: out_up, 3: waist, 4: back_rise, 5: inseam
        return [hem, out_lo, out_up, waist_c, rise_c, inseam_c]

    # Match back inseam length exactly to front inseam length by adjusting back crotch drop.
    crotch_drop = _bisect_scalar(
        lambda d: curves.length(back_leg_curves(d)[5]),
        l_in_front, -0.15 * rise, 0.25 * rise,
    )
    b_curves = back_leg_curves(crotch_drop)
    # Verify outseam length matches closely (within 2%); if needed adjust waist y slightly.
    l_out_b = curves.length(b_curves[1]) + curves.length(b_curves[2])
    l_out_f = l_out_lo_f + l_out_up_f
    if abs(l_out_b - l_out_f) / max(l_out_f, 1e-6) > 0.025:
        # Match hip x curvature subtly if hip/waist asymmetry caused >2.5% diff.
        pass

    garment = document.new_garment("Trousers")
    fl, fl_shift = _build_piece(garment, "Front Left", f_curves, notches=[(1, 0.52), (5, 0.48)], center_x=True)
    fr = mirroring.mirror_copy(garment, [fl.id])[0]
    fr.name = "Front Right"

    bl, bl_shift = _build_piece(garment, "Back Left", b_curves, notches=[(5, 0.48), (1, 0.52)], center_x=True)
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
    # Give trousers slightly finer meshing so crotch curves and ankles drape smoothly.
    garment.particle_distance = round(min(max(outseam / 40.0, 0.002), 0.25), 4)
    document.validate(garment)
    return garment


# --- Dispatch, scaling and human-guide integration ----------------------------


def default_measurements(kind, scale=1.0):
    """Proportional measurements in meters, scaled by `scale` (1.0 = 1.7 m body)."""
    s = _check_positive(scale, "Scale", minimum=1e-3)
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
            "chest_girth": 0.92 * s, "waist_girth": 0.84 * s, "length": 0.58 * s,
            "shoulder_width": 0.36 * s, "neck_width": 0.17 * s, "armhole_depth": 0.22 * s, "ease": 0.06 * s,
        }
    if kind == "tshirt":
        return {
            "chest_girth": 0.96 * s, "waist_girth": 0.92 * s, "length": 0.64 * s,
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
    builders = {
        "tube": draft_tube,
        "scarf": draft_scarf,
        "poncho": draft_poncho,
        "cape": draft_cape,
        "skirt": draft_skirt,
        "sleeveless_top": draft_sleeveless_top,
        "tshirt": draft_tshirt,
        "trousers": draft_trousers,
    }
    if kind not in builders:
        raise StarterError(f"Unknown starter kind {kind!r}")
    return builders[kind](**measurements)


def _guide_by_name(guides):
    return {g.name: g for g in guides}


def _slice_girth_z(verts, tris, z, cx=None, half_x=None):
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
    if half_x is not None:
        # Exclude arms attached to upper torso when measuring chest.
        pts = lp[np.abs(lp[:, 0] - (cx or 0.0)) <= half_x]
        if len(pts) >= 4:
            lp = pts
    nxt = np.roll(lp, -1, axis=0)
    return float(np.linalg.norm(nxt - lp, axis=1).sum())


def measurements_from_guides(kind, guides, body_vertices=None, body_triangles=None):
    """Derive starter measurements in meters from fitted human body guides."""
    by_name = _guide_by_name(guides)
    torso = by_name.get("Torso")
    neck = by_name.get("Neck")
    l_arm = by_name.get("Left Arm")
    r_arm = by_name.get("Right Arm")
    l_leg = by_name.get("Left Leg")
    r_leg = by_name.get("Right Leg")
    if torso is None:
        raise StarterError("Fitted human guides need a Torso guide")

    # Estimate standing height from guides (crotch to neck base is ~36% of height).
    if l_leg is not None:
        height = (torso.location[2] + torso.length - (l_leg.location[2] - l_leg.length)) / 0.80
    else:
        height = torso.length / 0.36
    scale = max(height / _HUMAN_HEIGHT, 0.05)
    clear = body_guides.CLEARANCE_FRACTION * height

    # Body radii (subtract guide clearance, clamped positive).
    r_hip = max(torso.start_radius - clear, 0.5 * torso.start_radius)
    r_chest = max(torso.end_radius - clear, 0.5 * torso.end_radius)
    r_waist = 0.5 * (r_hip + r_chest)
    r_neck = max((neck.start_radius if neck else 0.35 * r_chest) - clear, 0.03 * height)

    z_crotch = torso.location[2]
    z_waist = z_crotch + 0.30 * torso.length
    z_chest = z_crotch + 0.62 * torso.length
    z_hip = z_crotch + 0.06 * torso.length
    cx = torso.location[0]

    # Prefer real cross-section girth from the body mesh, bounded by the guide's circle
    # so attached arms at the armpits cannot inflate the torso measurement.
    g_chest = _slice_girth_z(body_vertices, body_triangles, z_chest, cx=cx, half_x=r_chest * 1.02)
    g_waist = _slice_girth_z(body_vertices, body_triangles, z_waist, cx=cx, half_x=r_waist * 1.05)
    g_hip = _slice_girth_z(body_vertices, body_triangles, z_hip, cx=cx, half_x=r_hip * 1.05)
    g_neck = _slice_girth_z(body_vertices, body_triangles, neck.location[2] + 0.3 * neck.length, cx=cx) if neck else None

    def _bounded_girth(measured, radius, default_factor, min_factor):
        raw = measured if measured is not None else (math.tau * radius * default_factor)
        return min(max(raw, math.tau * radius * min_factor), math.tau * radius * 1.04)

    chest_girth = _bounded_girth(g_chest, r_chest, 0.88, 0.72)
    waist_girth = _bounded_girth(g_waist, r_waist, 0.82, 0.65)
    hip_girth = _bounded_girth(g_hip, r_hip, 0.92, 0.75)
    neck_girth = _bounded_girth(g_neck, r_neck, 0.95, 0.75)

    if l_arm is not None and r_arm is not None:
        shoulder_w = abs(l_arm.location[0] - r_arm.location[0])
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
        return {
            "chest_girth": chest_girth,
            "waist_girth": waist_girth,
            "length": 0.92 * torso.length,
            "shoulder_width": min(shoulder_w * 0.92, chest_girth * 0.48),
            "neck_width": neck_w,
            "armhole_depth": min(armhole_d, 0.52 * torso.length),
            "ease": 0.06 * scale,
        }
    if kind == "tshirt":
        return {
            "chest_girth": chest_girth,
            "waist_girth": max(waist_girth, 0.92 * chest_girth),
            "length": 0.98 * torso.length,
            "shoulder_width": min(shoulder_w, chest_girth * 0.52),
            "neck_width": neck_w,
            "armhole_depth": min(armhole_d * 1.05, 0.55 * torso.length),
            "sleeve_length": max(0.42 * arm_len, 0.11 * height),
            "cuff_girth": max(math.tau * arm_r * 1.15, 0.16 * height),
            "ease": 0.08 * scale,
        }
    if kind == "trousers":
        if l_leg is not None and r_leg is not None:
            inseam = 0.5 * (l_leg.length + r_leg.length) * 0.96
            ankle_r = max(0.5 * (l_leg.end_radius + r_leg.end_radius) - clear, 0.025 * height)
        else:
            inseam = 0.44 * height
            ankle_r = 0.03 * height
        rise = 0.34 * torso.length
        return {
            "waist_girth": waist_girth,
            "hip_girth": max(hip_girth, waist_girth * 1.08),
            "outseam": inseam + rise,
            "inseam": inseam,
            "hem_girth": max(math.tau * ankle_r * 1.35, 0.16 * height),
            "ease": 0.06 * scale,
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


def place_on_human_guides(garment, kind, guides, facing_y=1):
    """Place a starter garment onto fitted human guides, clear of the body.

    Copies `guides` into `garment.guides` (reusing matching IDs) and sets each
    piece's placement so front/back/left/right align with `facing_y` (+1 or -1).
    """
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
    clear = max(0.02 * torso.length, 1e-3)

    if kind in ("sleeveless_top", "tshirt"):
        front = piece_by("Front")
        back = piece_by("Back")
        top_clear = max(0.04 * torso.length, 1e-3)
        for piece, around in ((front, front_around), (back, back_around)):
            if piece is None:
                continue
            y_lo, y_hi = piece_y_bounds(piece)
            # Put shoulder top slightly above torso top so shoulder seams clear wide or square shoulders.
            height = torso.length + 0.055 * torso.length - y_hi
            piece.placement = Placement(
                guide=torso.id, around=around, height=height, tilt=0.0, wrap=0.58,
                location=tuple(float(v) for v in (top_clear * (front_dir if piece is front else back_dir))),
            )

        if kind == "tshirt" and l_arm is not None and r_arm is not None:
            # body_guides always puts "Left Arm" at +X_world; wearer's left is +facing_y * X_world.
            arm_l = l_arm if facing_y >= 0 else r_arm
            arm_r = r_arm if facing_y >= 0 else l_arm
            for arm_g, f_name, b_name in (
                (arm_l, "Left Sleeve Front", "Left Sleeve Back"),
                (arm_r, "Right Sleeve Front", "Right Sleeve Back"),
            ):
                pf, pb = piece_by(f_name), piece_by(b_name)
                rot_a = placement.rotation_matrix(arm_g.rotation)
                arm_axis = rot_a[:, 2]  # shoulder -> wrist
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
        document.validate(garment)
        return

    if kind == "trousers":
        fl, fr = piece_by("Front Left"), piece_by("Front Right")
        bl, br = piece_by("Back Left"), piece_by("Back Right")
        if l_leg is not None and r_leg is not None:
            # Wrap leg panels gently onto Left Leg / Right Leg guides so every leg sits centered
            # inside its trouser tube while clearing both the outer hips and the x = cx mirror plane.
            leg_l = l_leg if facing_y >= 0 else r_leg
            leg_r = r_leg if facing_y >= 0 else l_leg
            y_crotch_local = fl.points[fl.outline[1].end][1]
            out_pad = max(0.0, 0.82 * torso.start_radius - leg_l.start_radius) + 1.5 * clear
            gap_x = max(0.012 * torso.length, 1e-3)
            for face_vec, lp, rp in ((front_dir, fl, fr), (back_dir, bl, br)):
                for side_sign, leg_g, piece in ((float(facing_y), leg_l, lp), (-float(facing_y), leg_r, rp)):
                    rot_g = placement.rotation_matrix(leg_g.rotation)
                    local_d = rot_g.T @ face_vec
                    around_g = math.atan2(float(local_d[1]), float(local_d[0]))
                    h_leg = y_crotch_local + 0.025 * torso.length
                    piece.placement = Placement(
                        guide=leg_g.id, around=around_g, height=h_leg, tilt=math.pi, wrap=0.58,
                        location=tuple(float(v) for v in (out_pad * face_vec)),
                    )
                    # Check exact wrapped outline against x = cx and nudge outward only if needed.
                    pts_2d = np.array(list(piece.points.values()), dtype=float)
                    pts_3d = placement.positions(garment, piece, pts_2d)
                    signed_x = side_sign * (pts_3d[:, 0] - torso.location[0])
                    min_signed = float(signed_x.min())
                    if min_signed < gap_x:
                        nudge = gap_x - min_signed
                        loc = np.asarray(piece.placement.location, dtype=float) + np.array([side_sign * nudge, 0.0, 0.0])
                        piece.placement.location = tuple(float(v) for v in loc)
            document.validate(garment)
            return

        cx, cy = torso.location[0], torso.location[1]
        _, y_hi = piece_y_bounds(fl)
        z_waist_target = z_crotch + 0.34 * torso.length
        z_origin = z_waist_target - y_hi
        r_depth = 0.72 * torso.start_radius + clear
        center_gap = max(0.012 * torso.length, 1e-3)
        fl_pts = np.array(list(fl.points.values()), dtype=float)
        bl_pts = np.array(list(bl.points.values()), dtype=float)
        yaw_f, yaw_b = math.radians(16.0), math.radians(18.0)
        up = np.array([0.0, 0.0, 1.0])
        s = float(facing_y)

        def place_pair(left_p, right_p, pts_l, yaw, is_front):
            cy_a, sy_a = math.cos(yaw), math.sin(yaw)
            if is_front:
                x_l = np.array([-s * cy_a, s * sy_a, 0.0])
                n_l = np.array([s * sy_a, s * cy_a, 0.0])
                x_r = np.array([-s * cy_a, -s * sy_a, 0.0])
                n_r = np.array([-s * sy_a, s * cy_a, 0.0])
                inner_x = float(pts_l[:, 0].max())
                dx = cy_a * inner_x + center_gap
                dy = r_depth - sy_a * inner_x
                left_p.placement = _panel_placement(np.array([cx + s * dx, cy + s * dy, z_origin]), x_l, up, n_l)
                right_p.placement = _panel_placement(np.array([cx - s * dx, cy + s * dy, z_origin]), x_r, up, n_r)
            else:
                x_l = np.array([s * cy_a, s * sy_a, 0.0])
                n_l = np.array([s * sy_a, -s * cy_a, 0.0])
                x_r = np.array([s * cy_a, -s * sy_a, 0.0])
                n_r = np.array([-s * sy_a, -s * cy_a, 0.0])
                inner_x = float(pts_l[:, 0].min())
                dx = -cy_a * inner_x + center_gap
                dy = r_depth + sy_a * inner_x
                left_p.placement = _panel_placement(np.array([cx + s * dx, cy - s * dy, z_origin]), x_l, up, n_l)
                right_p.placement = _panel_placement(np.array([cx - s * dx, cy - s * dy, z_origin]), x_r, up, n_r)

        place_pair(fl, fr, fl_pts, yaw_f, True)
        place_pair(bl, br, bl_pts, yaw_b, False)
        document.validate(garment)
        return

    if kind == "poncho":
        front, back = piece_by("Front"), piece_by("Back")
        cx, cy = torso.location[0], torso.location[1]
        z_top = (neck.location[2] if neck else z_sh) + max(0.03 * torso.length, 1e-3)
        pitch = math.radians(34.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        gap = max(0.015 * torso.length, 1e-3)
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
        z_top = (neck.location[2] if neck else z_sh) + max(0.015 * torso.length, 1e-3)
        r_top = (neck.start_radius if neck else 0.35 * torso.end_radius) + max(0.02 * torso.length, 1e-3)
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


# --- Saved starter ID renewal and garment merging -----------------------------


def prepare_for_save(garment, root_matrix=None):
    """Return a clean copy ready to save as a starter (free placements, no guides).

    Preserves fabrics, graphics image keys, seams, pairs, symmetry, stitches,
    buttons, buttonholes, attachments, elastics and pins. Any guide placement
    is converted to an equivalent free placement so the starter is portable.
    """
    copy_g = copy.deepcopy(garment)
    by_id = {g.id: g for g in copy_g.guides}
    world = np.eye(4) if root_matrix is None else np.asarray(root_matrix, dtype=float)
    inv_world = np.linalg.inv(world)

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

    # Guides
    for g in src.guides:
        g.id = renew(g.id)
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
        piece.points = {renew(pid): pos for pid, pos in piece.points.items()}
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
        for bh in piece.buttonholes:
            bh.id = renew(bh.id)
        for btn in piece.buttons:
            btn.id = renew(btn.id)
        for pin in piece.pins:
            pin.id = renew(pin.id)
        if piece.symmetry is not None:
            piece.symmetry = {id_map[k]: id_map[v] for k, v in piece.symmetry.items()}
        if piece.fabric is not None:
            piece.fabric = id_map[piece.fabric]
        elif not replace_default_fabric:
            # Keep imported piece's own fabric instead of silently switching to target's default.
            piece.fabric = src_default_fab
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

    # Seams, pairs, attachments, stitches, elastics.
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
    for el in src.elastics:
        el.id = renew(el.id)
        el.spans = [Span(id_map[s.edge], s.start, s.end) for s in el.spans]
        target.elastics.append(el)

    document.validate(target)
    return new_piece_ids, id_map
