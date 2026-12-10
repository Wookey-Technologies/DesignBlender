# SPDX-License-Identifier: Apache-2.0
"""Pattern shaping operations on a garment document.

Each function changes the garment in place and leaves it structurally valid.
Shape-linked partner pieces receive the mirrored edit, and `Pair.match` stays
complete. If an operation is impossible, `editing.EditError` is raised and the
garment is left untouched.
"""

import copy
import math

import numpy as np

from . import curves, drafting, editing
from .document import (
    DocumentError,
    Edge,
    InternalLine,
    Pair,
    Piece,
    Seam,
    Span,
    piece_edges,
    validate,
)
from .editing import EditError, MIN_LENGTH, edge_curve, linked_partner, to_local

# Sharp expanding corners in `offset_outline` are capped at this multiple of
# `abs(distance)` from the original corner (angles sharper than ~29 degrees).
MITER_LIMIT = 4.0

# Geometry sampling settings for validation and curve offset fitting.
_FLATTEN_TOL = 5e-4  # m
_MIN_CURVE_SEGMENTS = 12
_OFFSET_SAMPLES = 65

# 8-point Gauss-Legendre rule on [0, 1] for exact Bezier signed area.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(8)
_GL_NODES = (_GL_NODES + 1.0) / 2.0
_GL_WEIGHTS = _GL_WEIGHTS / 2.0


# --- Validation and lookup helpers --------------------------------------------


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EditError(f"{name} must be a finite number")
    return float(value)


def _positive(value, name):
    result = _finite(value, name)
    if result <= 0.0:
        raise EditError(f"{name} must be positive")
    return result


def _non_negative(value, name):
    result = _finite(value, name)
    if result < 0.0:
        raise EditError(f"{name} must not be negative")
    return result


def _point2(value, name):
    try:
        x, y = value
    except (TypeError, ValueError) as error:
        raise EditError(f"{name} must be a 2D point") from error
    return np.array([_finite(x, name), _finite(y, name)], dtype=float)


def _get_piece(garment, piece_id):
    try:
        return garment.piece(piece_id)
    except KeyError as error:
        raise EditError(f"Unknown piece {piece_id}") from error


def _find_outline_edge(garment, edge_id):
    for piece in garment.pieces:
        for i, edge in enumerate(piece.outline):
            if edge.id == edge_id:
                return piece, i
        for line in piece.lines:
            if any(e.id == edge_id for e in line.edges):
                raise EditError("Darts can only be added on a piece outline")
    raise EditError(f"Unknown edge {edge_id}")


def _find_line(garment, line_id):
    for piece in garment.pieces:
        for line in piece.lines:
            if line.id == line_id:
                return piece, line
    raise EditError(f"Unknown internal line {line_id}")


def _apply(garment, operation):
    """Run `operation` on a copy with full checks; commit only if valid."""
    work = copy.deepcopy(garment)
    operation(work, True)
    try:
        validate(work)
    except DocumentError as error:
        raise EditError(str(error)) from error
    return operation(garment, False)


# --- 2D geometry helpers ------------------------------------------------------


def _curve_signed_area(curve):
    """Exact signed Green's theorem contribution of one line or cubic Bezier."""
    c = curves.as_curve(curve)
    if curves.is_line(c):
        return 0.5 * float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    pts = curves.evaluate(c, _GL_NODES)
    der = curves.derivative(c, _GL_NODES)
    return 0.5 * float((pts[:, 0] * der[:, 1] - pts[:, 1] * der[:, 0]) @ _GL_WEIGHTS)


def _path_signed_area(piece, edges):
    return sum(_curve_signed_area(edge_curve(piece, edge)) for edge in edges)


def _piece_area(piece):
    area = abs(_path_signed_area(piece, piece.outline))
    for line in piece.lines:
        if line.hole:
            area -= abs(_path_signed_area(piece, line.edges))
    return area


def _sample_curve(curve, tol=_FLATTEN_TOL, min_curved=_MIN_CURVE_SEGMENTS):
    c = curves.as_curve(curve)
    if curves.is_line(c):
        return c.copy()
    pts = curves.flatten(c, tol)
    if len(pts) - 1 < min_curved:
        pts = curves.evaluate(c, np.linspace(0.0, 1.0, min_curved + 1))
    return pts


def _sample_path(piece, edges, closed, tol=_FLATTEN_TOL, min_curved=_MIN_CURVE_SEGMENTS):
    parts = [_sample_curve(edge_curve(piece, edge), tol, min_curved) for edge in edges]
    if closed:
        return np.concatenate([p[:-1] for p in parts])
    return np.concatenate([parts[0]] + [p[1:] for p in parts[1:]])


def _point_in_loop(loop, points):
    """Whether each (k, 2) point lies inside a closed polyline (even-odd rule)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    a, b = loop, np.roll(loop, -1, axis=0)
    odd = np.zeros(len(points), dtype=bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1:
            spans = (points[:, 1] >= y0) != (points[:, 1] >= y1)
            x = x0 + (points[:, 1] - y0) / (y1 - y0) * (x1 - x0)
            odd ^= spans & (points[:, 0] < x)
    return odd


def _min_distance_to_segments(seg_a, seg_b, points):
    """Minimum distance from each point in `points` to any segment `(seg_a, seg_b)`."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    d = seg_b - seg_a
    d2 = (d * d).sum(axis=1)
    best = np.full(len(points), np.inf)
    for a, dv, len2 in zip(seg_a, d, d2):
        offset = points - a
        t = np.clip((offset @ dv) / len2, 0.0, 1.0) if len2 > 1e-30 else np.zeros(len(points))
        gap = offset - t[:, None] * dv
        best = np.minimum(best, np.hypot(gap[:, 0], gap[:, 1]))
    return best


def _min_distance_to_loop(loop, points):
    return _min_distance_to_segments(loop, np.roll(loop, -1, axis=0), points)


def _inside_loops(loops, points):
    result = _point_in_loop(loops[0], points)
    for hole in loops[1:]:
        result &= ~_point_in_loop(hole, points)
    return result


def _strictly_inside_loops(loops, points, margin=MIN_LENGTH):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not _inside_loops(loops, points).all():
        return False
    for loop in loops:
        if (_min_distance_to_loop(loop, points) <= margin).any():
            return False
    return True


def _segments_touch(p, q, r, s, eps=1e-9):
    """Whether closed segments pq and rs intersect or touch."""
    if (max(p[0], q[0]) < min(r[0], s[0]) - eps or max(r[0], s[0]) < min(p[0], q[0]) - eps
            or max(p[1], q[1]) < min(r[1], s[1]) - eps or max(r[1], s[1]) < min(p[1], q[1]) - eps):
        return False

    def cross(a, b, c):
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    scale = max(
        float(np.hypot(*(q - p))),
        float(np.hypot(*(s - r))),
        1e-9,
    )
    slack = eps * scale
    d1, d2 = cross(p, q, r), cross(p, q, s)
    d3, d4 = cross(r, s, p), cross(r, s, q)
    if abs(d1) <= slack:
        d1 = 0.0
    if abs(d2) <= slack:
        d2 = 0.0
    if abs(d3) <= slack:
        d3 = 0.0
    if abs(d4) <= slack:
        d4 = 0.0
    if d1 * d2 < 0.0 and d3 * d4 < 0.0:
        return True

    def on_seg(a, b, c):
        return (min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
                and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps)

    return (
        (d1 == 0.0 and on_seg(p, q, r))
        or (d2 == 0.0 and on_seg(p, q, s))
        or (d3 == 0.0 and on_seg(r, s, p))
        or (d4 == 0.0 and on_seg(r, s, q))
    )


def _segments_share_point_only(p, q, r, s, allowed_points, eps=1e-9):
    """True if pq and rs touch ONLY at one of `allowed_points` without overlapping."""
    for pt in allowed_points:
        p_hit = float(np.hypot(*(p - pt))) <= eps
        q_hit = float(np.hypot(*(q - pt))) <= eps
        r_hit = float(np.hypot(*(r - pt))) <= eps
        s_hit = float(np.hypot(*(s - pt))) <= eps
        if (p_hit or q_hit) and (r_hit or s_hit):
            u = (q - p) if p_hit else (p - q)
            v = (s - r) if r_hit else (r - s)
            ulen, vlen = float(np.hypot(*u)), float(np.hypot(*v))
            if ulen <= eps or vlen <= eps:
                return False
            # Collinear in the same direction means the segments overlap.
            cross = abs(float(u[0] * v[1] - u[1] * v[0]))
            dot = float(u @ v)
            if cross <= eps * ulen * vlen and dot > 0.0:
                return False
            # Also check they don't share BOTH endpoints.
            other1 = q if p_hit else p
            other2 = s if r_hit else r
            if float(np.hypot(*(other1 - other2))) <= eps:
                return False
            return True
    return False


def _poly_segments(poly, closed):
    if closed:
        return poly, np.roll(poly, -1, axis=0)
    return poly[:-1], poly[1:]


def _polylines_collide(poly1, closed1, poly2, closed2, allowed_points=(), eps=1e-9):
    """Whether two polylines cross or touch anywhere outside `allowed_points`."""
    a1, b1 = _poly_segments(poly1, closed1)
    a2, b2 = _poly_segments(poly2, closed2)
    # Fast bounding-box rejection
    if ((poly1.max(axis=0) < poly2.min(axis=0) - eps).any()
            or (poly2.max(axis=0) < poly1.min(axis=0) - eps).any()):
        return False
    allowed = [np.asarray(pt, dtype=float) for pt in allowed_points]
    for p, q in zip(a1, b1):
        pmin, pmax = np.minimum(p, q) - eps, np.maximum(p, q) + eps
        for r, s in zip(a2, b2):
            if ((pmax < np.minimum(r, s)).any() or (np.maximum(r, s) < pmin).any()):
                continue
            if _segments_touch(p, q, r, s, eps):
                if allowed and _segments_share_point_only(p, q, r, s, allowed, eps=1e-7):
                    continue
                return True
    return False


def _open_polyline_self_intersects(poly, eps=1e-9):
    """Whether an open polyline crosses or touches itself."""
    a, b = poly[:-1], poly[1:]
    n = len(a)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1:
                u, v = b[i] - a[i], b[j] - a[j]
                ulen, vlen = float(np.hypot(*u)), float(np.hypot(*v))
                if ulen <= eps or vlen <= eps:
                    return True
                cross = abs(float(u[0] * v[1] - u[1] * v[0]))
                if cross <= eps * ulen * vlen and float(u @ v) < 0.0:
                    return True
            elif _segments_touch(a[i], b[i], a[j], b[j], eps):
                return True
    return False


def _check_piece_geometry(piece):
    """Raise EditError if the piece's outline, holes, or lines are invalid."""
    for edge in piece_edges(piece):
        if curves.length(edge_curve(piece, edge)) <= MIN_LENGTH:
            raise EditError("An edge would shrink to nothing")

    outline_area = abs(_path_signed_area(piece, piece.outline))
    if outline_area <= MIN_LENGTH * MIN_LENGTH:
        raise EditError("The piece would have no area")
    outline_poly = _sample_path(piece, piece.outline, True)
    if drafting.crosses_itself(outline_poly):
        raise EditError("The piece outline would cross itself")

    outline_pt_ids = {e.start for e in piece.outline}
    hole_polys = []
    for line in piece.lines:
        if not line.hole:
            continue
        if abs(_path_signed_area(piece, line.edges)) <= MIN_LENGTH * MIN_LENGTH:
            raise EditError("A hole would have no area")
        hpoly = _sample_path(piece, line.edges, True)
        if drafting.crosses_itself(hpoly):
            raise EditError("A hole would cross itself")
        if _polylines_collide(hpoly, True, outline_poly, True):
            raise EditError("A hole would touch or leave the piece outline")
        if not _strictly_inside_loops([outline_poly], hpoly):
            raise EditError("A hole would leave the piece")
        for other in hole_polys:
            if (_polylines_collide(hpoly, True, other, True)
                    or _point_in_loop(other, hpoly[:1])[0]
                    or _point_in_loop(hpoly, other[:1])[0]):
                raise EditError("Two holes would overlap")
        hole_polys.append(hpoly)

    loops = [outline_poly, *hole_polys]
    for line in piece.lines:
        if line.hole:
            continue
        lpoly = _sample_path(piece, line.edges, line.closed)
        if line.closed:
            if drafting.crosses_itself(lpoly):
                raise EditError("An internal line would cross itself")
            if _polylines_collide(lpoly, True, outline_poly, True):
                raise EditError("A closed internal line would cross the piece outline")
            if not _strictly_inside_loops(loops, lpoly):
                raise EditError("An internal line would leave the piece")
        else:
            if _open_polyline_self_intersects(lpoly):
                raise EditError("An internal line would cross itself")
            start_id, end_id = line.edges[0].start, line.edges[-1].end
            # Intermediate vertices may not be outline points.
            for edge in line.edges[:-1]:
                if edge.end in outline_pt_ids:
                    raise EditError("An internal line touches the outline in its middle")
            allowed = [piece.points[p] for p in (start_id, end_id) if p in outline_pt_ids]
            if _polylines_collide(lpoly, False, outline_poly, True, allowed_points=allowed):
                raise EditError("An internal line would cross the piece outline")
            for hpoly in hole_polys:
                if _polylines_collide(lpoly, False, hpoly, True):
                    raise EditError("An internal line would cross a hole")
            # Check all segment midpoints and interior vertices stay inside cloth.
            mids = 0.5 * (lpoly[:-1] + lpoly[1:])
            interior = mids if len(lpoly) <= 2 else np.concatenate([mids, lpoly[1:-1]])
            if not _strictly_inside_loops(loops, interior, margin=1e-7):
                raise EditError("An internal line would leave the piece")


def _reverse_edge(edge, new_id):
    return Edge(
        id=new_id,
        start=edge.end,
        end=edge.start,
        start_handle=edge.end_handle,
        end_handle=edge.start_handle,
    )


def _split_outline_by_line(piece, line):
    """Divide `piece.outline` at an open line's two outline endpoints.

    Returns `(start_pt, end_pt, chain_1, chain_2)` where `chain_1` runs from
    `start_pt` to `end_pt` and `chain_2` runs from `end_pt` to `start_pt`.
    """
    if line.closed:
        raise EditError("This operation requires an open internal line")
    outline_starts = {e.start: i for i, e in enumerate(piece.outline)}
    start_pt, end_pt = line.edges[0].start, line.edges[-1].end
    if start_pt not in outline_starts or end_pt not in outline_starts:
        raise EditError("Both ends of the line must be attached to the piece outline")
    for edge in line.edges[:-1]:
        if edge.end in outline_starts:
            raise EditError("The line must only touch the outline at its two ends")
    ia, ib = outline_starts[start_pt], outline_starts[end_pt]
    if ia == ib:
        raise EditError("Both ends of the line meet at the same outline point")
    outline = piece.outline
    if ia < ib:
        chain_1 = outline[ia:ib]
        chain_2 = outline[ib:] + outline[:ia]
    else:
        chain_1 = outline[ia:] + outline[:ib]
        chain_2 = outline[ib:ia]
    return start_pt, end_pt, chain_1, chain_2


def _check_cut_line_against_piece(piece, line):
    """Verify an open cut/spread line does not cross outline, holes, or other lines."""
    start_pt, end_pt = line.edges[0].start, line.edges[-1].end
    outline_poly = _sample_path(piece, piece.outline, True)
    cut_poly = _sample_path(piece, line.edges, False)
    if _open_polyline_self_intersects(cut_poly):
        raise EditError("The line crosses itself")
    allowed = [piece.points[start_pt], piece.points[end_pt]]
    if _polylines_collide(cut_poly, False, outline_poly, True, allowed_points=allowed):
        raise EditError("The line crosses or touches the outline between its ends")
    mids = 0.5 * (cut_poly[:-1] + cut_poly[1:])
    interior = mids if len(cut_poly) <= 2 else np.concatenate([mids, cut_poly[1:-1]])
    if not _strictly_inside_loops([outline_poly], interior, margin=1e-7):
        raise EditError("The line leaves the piece")

    for other in piece.lines:
        if other.id == line.id:
            continue
        opoly = _sample_path(piece, other.edges, other.closed)
        if other.closed:
            if _polylines_collide(cut_poly, False, opoly, True):
                what = "A hole" if other.hole else "An internal line"
                raise EditError(f"{what} crosses or touches the line")
            if _point_in_loop(opoly, interior[:1])[0]:
                raise EditError("The line passes through a hole or closed internal line")
        else:
            o_ends = {other.edges[0].start, other.edges[-1].end}
            shared = o_ends & {start_pt, end_pt}
            # Reject if an intermediate point of `other` is on `line` or if `other`
            # shares an intermediate point of `line`.
            line_pts = {e.start for e in line.edges} | {line.edges[-1].end}
            other_mid_pts = {e.end for e in other.edges[:-1]}
            if other_mid_pts & line_pts:
                raise EditError("An internal line touches the cut in its middle")
            if (o_ends & line_pts) - {start_pt, end_pt}:
                raise EditError("An internal line touches the cut away from its ends")
            shared_coords = [piece.points[p] for p in shared]
            if _polylines_collide(cut_poly, False, opoly, False, allowed_points=shared_coords):
                raise EditError("An internal line crosses or touches the cut")


def _line_side_membership(piece, line, loop_1, loop_2, start_pt, end_pt):
    """Classify every other internal line as side 1 (True) or side 2 (False)."""
    membership = {}
    for other in piece.lines:
        if other.id == line.id:
            continue
        opoly = _sample_path(piece, other.edges, other.closed)
        if other.closed:
            test_pts = opoly
        else:
            mids = 0.5 * (opoly[:-1] + opoly[1:])
            test_pts = mids if len(opoly) <= 2 else np.concatenate([mids, opoly[1:-1]])
        in_1 = _point_in_loop(loop_1, test_pts)
        in_2 = _point_in_loop(loop_2, test_pts)
        if in_1.all() and not in_2.any():
            membership[other.id] = True
        elif in_2.all() and not in_1.any():
            membership[other.id] = False
        else:
            raise EditError("An internal line crosses the cut")
    return membership


# --- 1. Add dart --------------------------------------------------------------


def add_dart(garment, edge_id, position, width, depth):
    """Cut a V-shaped dart notch into an outline edge and sew its legs together.

    `position` is a fraction along the edge for the middle of the opening,
    `width` is the opening measured along the edge, and `depth` is the distance
    perpendicular to the edge into the piece. Returns the new dart seam ID.
    """
    position = _finite(position, "position")
    width = _positive(width, "width")
    depth = _positive(depth, "depth")
    if not 0.0 < position < 1.0:
        raise EditError("Dart position must be between 0 and 1")
    if width <= MIN_LENGTH or depth <= MIN_LENGTH:
        raise EditError("Dart size is too small")

    def run(g, check):
        piece, index = _find_outline_edge(g, edge_id)
        link = linked_partner(g, piece)
        seam_id, created, removed_notches = _add_dart_one(
            g, piece, index, position, width, depth, check
        )
        if link:
            pair, partner = link
            ids = editing._partner_ids(pair, piece)
            partner_edge_id = ids[edge_id]
            partner_index = next(i for i, e in enumerate(partner.outline) if e.id == partner_edge_id)
            _, p_created, p_removed = _add_dart_one(
                g, partner, partner_index, position, width, depth, check
            )
            # Keep matched notches consistent if either side dropped one.
            drop_partner = {ids[n] for n in removed_notches if n in ids}
            rev = editing._partner_ids(pair, partner)
            drop_own = {rev[n] for n in p_removed if n in rev}
            if drop_partner:
                partner.notches[:] = [n for n in partner.notches if n.id not in drop_partner]
            if drop_own:
                piece.notches[:] = [n for n in piece.notches if n.id not in drop_own]
            for own_id, other_id in zip(created, p_created):
                editing._match(pair, piece, own_id, other_id)
            editing._forget_missing_matches(g, pair)
            editing._mirror_geometry(g, piece)
            if check:
                _check_piece_geometry(partner)
        return seam_id

    return _apply(garment, run)


def _add_dart_one(garment, piece, index, position, width, depth, check):
    edge = piece.outline[index]
    curve = edge_curve(piece, edge)
    total = curves.length(curve)
    if total <= MIN_LENGTH:
        raise EditError("This edge is too short for a dart")
    half = (width / 2.0) / total
    f0, f1 = position - half, position + half
    if f0 * total <= MIN_LENGTH or (1.0 - f1) * total <= MIN_LENGTH:
        raise EditError("The dart opening does not fit on this edge")

    area = _path_signed_area(piece, piece.outline)
    if abs(area) <= MIN_LENGTH * MIN_LENGTH:
        raise EditError("The piece has no area")
    inward_sign = 1.0 if area > 0.0 else -1.0

    t0 = float(curves.fraction_to_t(curve, f0))
    t1 = float(curves.fraction_to_t(curve, f1))
    tm = float(curves.fraction_to_t(curve, position))
    before_curve = curves.subcurve(curve, 0.0, t0)
    after_curve = curves.subcurve(curve, t1, 1.0)
    mid = curves.evaluate(curve, tm)
    tang = curves.tangent(curve, tm)
    inward = np.array([-inward_sign * tang[1], inward_sign * tang[0]])
    tip = mid + depth * inward

    if check:
        loops = [_sample_path(piece, piece.outline, True)]
        loops += [_sample_path(piece, line.edges, True) for line in piece.lines if line.hole]
        if not _strictly_inside_loops(loops, tip):
            raise EditError("The dart tip leaves the piece")

    p_m0 = garment.new_id("point")
    p_tip = garment.new_id("point")
    p_m1 = garment.new_id("point")
    piece.points[p_m0] = editing._vec(before_curve[-1])
    piece.points[p_tip] = editing._vec(tip)
    piece.points[p_m1] = editing._vec(after_curve[0])

    old_end = edge.end
    edge.end = p_m0
    editing._set_handles(edge, before_curve)
    leg1 = Edge(garment.new_id("edge"), p_m0, p_tip)
    leg2 = Edge(garment.new_id("edge"), p_tip, p_m1)
    after_edge = Edge(garment.new_id("edge"), p_m1, old_end)
    editing._set_handles(after_edge, after_curve)
    piece.outline[index : index + 1] = [edge, leg1, leg2, after_edge]

    # Rewrite existing seams on the edge to keep only the parts outside the opening.
    def rewrite(span):
        if span.edge != edge.id:
            return [span]
        low, high = sorted((span.start, span.end))
        parts = []
        if low < f0 - 1e-9:
            a0 = low / f0
            a1 = min(1.0, high / f0)
            if a1 - a0 > 1e-9:
                parts.append(Span(edge.id, a0, a1))
        if high > f1 + 1e-9:
            rest = 1.0 - f1
            b0 = max(0.0, (low - f1) / rest)
            b1 = min(1.0, (high - f1) / rest)
            if b1 - b0 > 1e-9:
                parts.append(Span(after_edge.id, b0, b1))
        if span.start > span.end:
            parts = [Span(p.edge, p.end, p.start) for p in reversed(parts)]
        return parts

    editing._rewrite_spans(garment, rewrite)

    # Update notches on the edge; drop any strictly inside the dart opening.
    kept_notches = []
    removed_notches = []
    for notch in piece.notches:
        if notch.edge != edge.id:
            kept_notches.append(notch)
        elif notch.position <= f0 + 1e-9:
            notch.position = min(1.0, notch.position / f0)
            kept_notches.append(notch)
        elif notch.position >= f1 - 1e-9:
            notch.edge = after_edge.id
            notch.position = max(0.0, (notch.position - f1) / (1.0 - f1))
            kept_notches.append(notch)
        else:
            removed_notches.append(notch.id)
    piece.notches[:] = kept_notches

    # Sew the dart legs from the opening to the tip.
    seam = Seam(
        garment.new_id("seam"),
        [Span(leg1.id, 0.0, 1.0)],
        [Span(leg2.id, 1.0, 0.0)],
    )
    garment.seams.append(seam)

    if check:
        _check_piece_geometry(piece)

    created = (p_m0, p_tip, p_m1, leg1.id, leg2.id, after_edge.id)
    return seam.id, created, removed_notches


# --- 2. Add diamond dart ------------------------------------------------------


def add_diamond_dart(garment, piece_id, center, width, height, angle=0.0):
    """Add a four-sided diamond dart hole inside a piece and sew its sides.

    `center` is in pattern-table coordinates, `width` and `height` are in meters,
    and `angle` rotates the diamond counterclockwise in radians on the table.
    Returns the new internal line ID.
    """
    center_pt = _point2(center, "center")
    width = _positive(width, "width")
    height = _positive(height, "height")
    angle = _finite(angle, "angle")
    if width <= MIN_LENGTH or height <= MIN_LENGTH:
        raise EditError("Diamond dart size is too small")

    def run(g, check):
        piece = _get_piece(g, piece_id)
        link = linked_partner(g, piece)

        rot = editing._rotation(angle)
        local_offsets = np.array([
            [0.0, -height / 2.0],  # bottom tip
            [width / 2.0, 0.0],    # right corner
            [0.0, height / 2.0],   # top tip
            [-width / 2.0, 0.0],   # left corner
        ])
        table_corners = local_offsets @ rot.T + center_pt
        corners = to_local(piece, table_corners)

        line_id, created = _add_diamond_one(g, piece, corners, check)
        if link:
            pair, partner = link
            mirrored = corners * np.array([-1.0, 1.0])
            _, p_created = _add_diamond_one(g, partner, mirrored, check)
            for own_id, other_id in zip(created, p_created):
                editing._match(pair, piece, own_id, other_id)
            editing._mirror_geometry(g, piece)
            if check:
                _check_piece_geometry(partner)
        return line_id

    return _apply(garment, run)


def _add_diamond_one(garment, piece, corners, check):
    pt_ids = [garment.new_id("point") for _ in range(4)]
    for pid, coord in zip(pt_ids, corners):
        piece.points[pid] = editing._vec(coord)
    # Edges: bottom->right, right->top, top->left, left->bottom.
    edges = [
        Edge(garment.new_id("edge"), pt_ids[i], pt_ids[(i + 1) % 4])
        for i in range(4)
    ]
    line = InternalLine(garment.new_id("line"), edges, closed=True, hole=True)
    piece.lines.append(line)

    # Sew right legs (bottom -> right -> top) to left legs (bottom -> left -> top).
    seam = Seam(
        garment.new_id("seam"),
        [Span(edges[0].id, 0.0, 1.0), Span(edges[1].id, 0.0, 1.0)],
        [Span(edges[3].id, 1.0, 0.0), Span(edges[2].id, 1.0, 0.0)],
    )
    garment.seams.append(seam)

    if check:
        _check_piece_geometry(piece)

    created = (*pt_ids, *(e.id for e in edges), line.id)
    return line.id, created


# --- 3. Cut -------------------------------------------------------------------


def cut(garment, line_id, sew=True):
    """Cut a piece along an internal line into two pieces.

    An open line whose ends both use outline points splits the piece in two;
    outline edges keep their IDs so existing seams stay attached. A closed line
    becomes a hole and its inside becomes a new piece. Both pieces keep the
    original local frame, table position, and 3D placement. With `sew=True`,
    the two new cut boundaries are sewn together. Returns `[kept_id, new_id]`.
    """
    def run(g, check):
        piece, line = _find_line(g, line_id)
        link = linked_partner(g, piece)
        if line.closed:
            new_piece, cut_map, moved_ids = _cut_closed_one(g, piece, line, sew, check)
            if link:
                pair, partner = link
                ids = editing._partner_ids(pair, piece)
                p_line = next(l for l in partner.lines if l.id == ids[line.id])
                p_new, p_cut_map, _ = _cut_closed_one(g, partner, p_line, sew, check)
                _pair_cut_pieces(g, pair, piece, new_piece, partner, p_new, cut_map, p_cut_map, moved_ids)
                editing._mirror_geometry(g, piece)
                editing._mirror_geometry(g, new_piece)
                if check:
                    _check_piece_geometry(partner)
                    _check_piece_geometry(p_new)
        else:
            new_piece, cut_map, moved_ids = _cut_open_one(g, piece, line, sew, check)
            if link:
                pair, partner = link
                ids = editing._partner_ids(pair, piece)
                p_line = next(l for l in partner.lines if l.id == ids[line.id])
                p_new, p_cut_map, _ = _cut_open_one(g, partner, p_line, sew, check)
                _pair_cut_pieces(g, pair, piece, new_piece, partner, p_new, cut_map, p_cut_map, moved_ids)
                editing._mirror_geometry(g, piece)
                editing._mirror_geometry(g, new_piece)
                if check:
                    _check_piece_geometry(partner)
                    _check_piece_geometry(p_new)
        return [piece.id, new_piece.id]

    return _apply(garment, run)


def _new_piece_like(garment, piece, points, outline, lines, notches):
    return Piece(
        id=garment.new_id("piece"),
        name=f"{piece.name} 2",
        points=points,
        outline=outline,
        lines=lines,
        notches=notches,
        grain=piece.grain,
        fabric=piece.fabric,
        particle_distance=piece.particle_distance,
        state=piece.state,
        layout=copy.deepcopy(piece.layout),
        placement=copy.deepcopy(piece.placement),
    )


def _cut_open_one(garment, piece, line, sew, check):
    start_pt, end_pt, chain_1, chain_2 = _split_outline_by_line(piece, line)
    if check:
        _check_cut_line_against_piece(piece, line)

    # Build temporary closed loops to classify other internal lines and holes.
    rev_preview = [_reverse_edge(e, e.id) for e in reversed(line.edges)]
    loop_1 = _sample_path(piece, [*chain_1, *rev_preview], True)
    loop_2 = _sample_path(piece, [*chain_2, *line.edges], True)
    side_1_lines = _line_side_membership(piece, line, loop_1, loop_2, start_pt, end_pt)

    # Drop any existing seams/notches on the cut line itself.
    editing._drop_edges(garment, piece, {e.id for e in line.edges})

    # Interior point IDs along the cut line (excluding start_pt and end_pt).
    cut_inner = [e.end for e in line.edges[:-1]]

    # Build cut edges for piece A (keeps piece.id, uses chain_1 + reversed cut).
    a_inner = [garment.new_id("point") for _ in cut_inner]
    a_pt_map = {start_pt: start_pt, end_pt: end_pt, **dict(zip(cut_inner, a_inner))}
    a_cut_edges = []
    for orig_edge in reversed(line.edges):
        rev = _reverse_edge(orig_edge, garment.new_id("edge"))
        rev.start = a_pt_map[orig_edge.end]
        rev.end = a_pt_map[orig_edge.start]
        a_cut_edges.append(rev)

    # Build cut edges for piece B (new piece, uses chain_2 + forward cut).
    start_pt_b = garment.new_id("point")
    end_pt_b = garment.new_id("point")
    b_inner = [garment.new_id("point") for _ in cut_inner]
    b_pt_map = {start_pt: start_pt_b, end_pt: end_pt_b, **dict(zip(cut_inner, b_inner))}
    b_cut_edges = []
    for orig_edge in line.edges:
        fwd = Edge(
            id=garment.new_id("edge"),
            start=b_pt_map[orig_edge.start],
            end=b_pt_map[orig_edge.end],
            start_handle=orig_edge.start_handle,
            end_handle=orig_edge.end_handle,
        )
        b_cut_edges.append(fwd)

    # Remap chain_2's endpoints at end_pt and start_pt to B's new point IDs.
    chain_2[0].start = end_pt_b
    chain_2[-1].end = start_pt_b

    # Partition other internal lines and remap endpoints attached to start_pt/end_pt on side B.
    lines_a, lines_b = [], []
    for other in piece.lines:
        if other.id == line.id:
            continue
        if side_1_lines[other.id]:
            lines_a.append(other)
        else:
            for e in other.edges:
                if e.start in (start_pt, end_pt):
                    e.start = b_pt_map[e.start]
                if e.end in (start_pt, end_pt):
                    e.end = b_pt_map[e.end]
            lines_b.append(other)

    outline_a = [*chain_1, *a_cut_edges]
    outline_b = [*chain_2, *b_cut_edges]

    # Build point dictionaries for A and B.
    old_points = piece.points
    points_a = {start_pt: old_points[start_pt], end_pt: old_points[end_pt]}
    for old_id, new_id in zip(cut_inner, a_inner):
        points_a[new_id] = old_points[old_id]
    for e in outline_a:
        for pid in (e.start, e.end):
            if pid not in points_a:
                points_a[pid] = old_points[pid]
    for other in lines_a:
        for e in other.edges:
            for pid in (e.start, e.end):
                if pid not in points_a:
                    points_a[pid] = old_points[pid]

    points_b = {start_pt_b: old_points[start_pt], end_pt_b: old_points[end_pt]}
    for old_id, new_id in zip(cut_inner, b_inner):
        points_b[new_id] = old_points[old_id]
    for e in outline_b:
        for pid in (e.start, e.end):
            if pid not in points_b:
                points_b[pid] = old_points[pid]
    for other in lines_b:
        for e in other.edges:
            for pid in (e.start, e.end):
                if pid not in points_b:
                    points_b[pid] = old_points[pid]

    # Partition notches by which piece owns their edge.
    edges_b_ids = {e.id for e in outline_b} | {e.id for l in lines_b for e in l.edges}
    notches_a = [n for n in piece.notches if n.edge not in edges_b_ids]
    notches_b = [n for n in piece.notches if n.edge in edges_b_ids]

    piece.points = points_a
    piece.outline = outline_a
    piece.lines = lines_a
    piece.notches = notches_a

    new_piece = _new_piece_like(garment, piece, points_b, outline_b, lines_b, notches_b)
    garment.pieces.append(new_piece)

    if sew:
        # a_cut_edges runs end_pt -> start_pt; reversed(b_cut_edges) reversed runs end_pt_b -> start_pt_b.
        seam = Seam(
            garment.new_id("seam"),
            [Span(e.id, 0.0, 1.0) for e in a_cut_edges],
            [Span(e.id, 1.0, 0.0) for e in reversed(b_cut_edges)],
        )
        garment.seams.append(seam)

    if check:
        _check_piece_geometry(piece)
        _check_piece_geometry(new_piece)

    # Track newly created IDs in canonical order so linked pairs can match them.
    cut_map = (
        (*a_inner, *(e.id for e in a_cut_edges)),
        (start_pt_b, end_pt_b, *b_inner, *(e.id for e in b_cut_edges)),
    )
    moved_ids = (
        set(points_b)
        | {e.id for e in outline_b}
        | {l.id for l in lines_b}
        | {e.id for l in lines_b for e in l.edges}
        | {n.id for n in notches_b}
    )
    return new_piece, cut_map, moved_ids


def _cut_closed_one(garment, piece, line, sew, check):
    if line.hole:
        raise EditError("Cannot cut along an existing hole")
    cut_poly = _sample_path(piece, line.edges, True)
    outline_poly = _sample_path(piece, piece.outline, True)
    if check:
        if abs(_path_signed_area(piece, line.edges)) <= MIN_LENGTH * MIN_LENGTH:
            raise EditError("The closed line has no area")
        if drafting.crosses_itself(cut_poly):
            raise EditError("The closed line crosses itself")
        if _polylines_collide(cut_poly, True, outline_poly, True):
            raise EditError("The closed line touches or crosses the piece outline")
        if not _strictly_inside_loops([outline_poly], cut_poly):
            raise EditError("The closed line is not inside the piece")

    # Classify other internal lines and holes as inside vs outside the closed cut.
    inner_lines, outer_lines = [], []
    for other in piece.lines:
        if other.id == line.id:
            continue
        opoly = _sample_path(piece, other.edges, other.closed)
        if check and _polylines_collide(cut_poly, True, opoly, other.closed):
            what = "A hole" if other.hole else "An internal line"
            raise EditError(f"{what} crosses or touches the cut")
        if other.hole and _point_in_loop(opoly, cut_poly[:1])[0]:
            raise EditError("The closed line lies inside an existing hole")
        test_pts = opoly if other.closed else 0.5 * (opoly[:-1] + opoly[1:])
        inside = _point_in_loop(cut_poly, test_pts)
        if inside.all():
            inner_lines.append(other)
        elif not inside.any():
            outer_lines.append(other)
        else:
            raise EditError("An internal line crosses the cut")

    # Convert the line on the outer piece into a hole.
    line.hole = True

    # Copy the closed line's points and edges as the outline of the new inner piece.
    orig_pts = [e.start for e in line.edges]
    new_pt_ids = [garment.new_id("point") for _ in orig_pts]
    pt_map = dict(zip(orig_pts, new_pt_ids))
    points_b = {new_id: piece.points[old_id] for old_id, new_id in pt_map.items()}
    outline_b = [
        Edge(
            id=garment.new_id("edge"),
            start=pt_map[e.start],
            end=pt_map[e.end],
            start_handle=e.start_handle,
            end_handle=e.end_handle,
        )
        for e in line.edges
    ]

    # Move points of inner lines/holes to the new piece.
    moved_pt_ids = set()
    for other in inner_lines:
        for e in other.edges:
            for pid in (e.start, e.end):
                points_b[pid] = piece.points[pid]
                moved_pt_ids.add(pid)

    # Remove moved lines and their private points from the outer piece.
    piece.lines = [line, *outer_lines]
    used_a = {p for e in piece_edges(piece) for p in (e.start, e.end)}
    piece.points = {pid: coord for pid, coord in piece.points.items() if pid in used_a}

    # Partition notches: notches on moved inner lines go to the new piece.
    inner_edge_ids = {e.id for l in inner_lines for e in l.edges}
    notches_b = [n for n in piece.notches if n.edge in inner_edge_ids]
    piece.notches = [n for n in piece.notches if n.edge not in inner_edge_ids]

    new_piece = _new_piece_like(garment, piece, points_b, outline_b, inner_lines, notches_b)
    garment.pieces.append(new_piece)

    if sew:
        seam = Seam(
            garment.new_id("seam"),
            [Span(e.id, 0.0, 1.0) for e in line.edges],
            [Span(e.id, 0.0, 1.0) for e in outline_b],
        )
        garment.seams.append(seam)

    if check:
        _check_piece_geometry(piece)
        _check_piece_geometry(new_piece)

    cut_map = ((), (*new_pt_ids, *(e.id for e in outline_b)))
    moved_ids = (
        moved_pt_ids
        | {l.id for l in inner_lines}
        | inner_edge_ids
        | {n.id for n in notches_b}
    )
    return new_piece, cut_map, moved_ids


def _pair_cut_pieces(garment, pair, piece, new_piece, partner, p_new, cut_map, p_cut_map, moved_ids):
    """Update the existing Pair and add a new Pair for the cut-off pieces."""
    old_ids = editing._partner_ids(pair, piece)
    new_a_ids, new_b_ids = cut_map
    p_new_a_ids, p_new_b_ids = p_cut_map

    # Add newly created cut IDs to the original pair.
    for own_id, other_id in zip(new_a_ids, p_new_a_ids):
        editing._match(pair, piece, own_id, other_id)

    # Build match dict for the new pair (keeping pair.a / pair.b ordering).
    new_match = {}
    piece_is_a = piece.id == pair.a

    def link_id(own_id, other_id):
        if piece_is_a:
            new_match[own_id] = other_id
        else:
            new_match[other_id] = own_id

    for own_id in moved_ids:
        if own_id in old_ids:
            link_id(own_id, old_ids[own_id])
    for own_id, other_id in zip(new_b_ids, p_new_b_ids):
        link_id(own_id, other_id)

    editing._forget_missing_matches(garment, pair)

    a_id, b_id = (new_piece.id, p_new.id) if piece_is_a else (p_new.id, new_piece.id)
    garment.pairs.append(
        Pair(garment.new_id("pair"), a_id, b_id, pair.shape, pair.placement, new_match)
    )


# --- 4. Spread ----------------------------------------------------------------


def spread(garment, line_id, start, end):
    """Slash and spread a piece along an open line between two outline points.

    `start` and `end` are the widths of the gap opened at the line's start and
    end points, in meters; either may be 0 to pivot at that end. The smaller
    part of the piece moves rigidly, the gap is closed with straight outline
    edges, and the slash line is removed. Any seam running across an opened end
    extends across the new gap edge.

    A straight slash line is allowed whenever the spread fits without the
    outline crossing itself. A curved or bent slash line is allowed when moving
    the smaller part opens a clean gap without the two halves overlapping or
    the resulting outline crossing itself.
    """
    start = _non_negative(start, "start")
    end = _non_negative(end, "end")
    if start == 0.0 and end == 0.0:
        raise EditError("At least one spread distance must be positive")
    if (0.0 < start <= MIN_LENGTH) or (0.0 < end <= MIN_LENGTH):
        raise EditError("Spread distance is too small")

    def run(g, check):
        piece, line = _find_line(g, line_id)
        link = linked_partner(g, piece)
        move_part_1 = _choose_spread_side(piece, line)
        created = _spread_one(g, piece, line, start, end, move_part_1, check)
        if link:
            pair, partner = link
            ids = editing._partner_ids(pair, piece)
            p_line = next(l for l in partner.lines if l.id == ids[line.id])
            p_created = _spread_one(g, partner, p_line, start, end, move_part_1, check)
            for own_id, other_id in zip(created, p_created):
                editing._match(pair, piece, own_id, other_id)
            editing._forget_missing_matches(g, pair)
            editing._mirror_geometry(g, piece)
            if check:
                _check_piece_geometry(partner)

    return _apply(garment, run)


def _choose_spread_side(piece, line):
    """Return True if part_1 (chain_1 side) is the smaller half that moves."""
    start_pt, end_pt, chain_1, chain_2 = _split_outline_by_line(piece, line)
    rev_cut = [_reverse_edge(e, e.id) for e in reversed(line.edges)]
    area_1 = abs(_path_signed_area(piece, [*chain_1, *rev_cut]))
    area_2 = abs(_path_signed_area(piece, [*chain_2, *line.edges]))
    loop_1 = _sample_path(piece, [*chain_1, *rev_cut], True)
    loop_2 = _sample_path(piece, [*chain_2, *line.edges], True)
    for other in piece.lines:
        if other.id != line.id and other.hole:
            hpoly = _sample_path(piece, other.edges, True)
            if _point_in_loop(loop_1, hpoly[:1])[0]:
                area_1 -= abs(_path_signed_area(piece, other.edges))
            elif _point_in_loop(loop_2, hpoly[:1])[0]:
                area_2 -= abs(_path_signed_area(piece, other.edges))
    return area_1 <= area_2


def _insert_gap_in_seams(garment, before_edge_id, after_edge_id, gap_edge_id):
    """Extend any seam side that ran across the corner between two outline edges."""
    for seam in garment.seams:
        for side in ("a", "b"):
            old = getattr(seam, side)
            if len(old) < 2:
                continue
            updated = [old[0]]
            for span in old[1:]:
                prev = updated[-1]
                if (prev.edge == before_edge_id and abs(prev.end - 1.0) <= 1e-9
                        and span.edge == after_edge_id and abs(span.start - 0.0) <= 1e-9):
                    updated.append(Span(gap_edge_id, 0.0, 1.0))
                elif (prev.edge == after_edge_id and abs(prev.end - 0.0) <= 1e-9
                        and span.edge == before_edge_id and abs(span.start - 1.0) <= 1e-9):
                    updated.append(Span(gap_edge_id, 1.0, 0.0))
                updated.append(span)
            setattr(seam, side, updated)


def _spread_one(garment, piece, line, start, end, move_part_1, check):
    start_pt, end_pt, chain_1, chain_2 = _split_outline_by_line(piece, line)
    if check:
        _check_cut_line_against_piece(piece, line)

    rev_cut = [_reverse_edge(e, e.id) for e in reversed(line.edges)]
    loop_1 = _sample_path(piece, [*chain_1, *rev_cut], True)
    loop_2 = _sample_path(piece, [*chain_2, *line.edges], True)
    side_1_lines = _line_side_membership(piece, line, loop_1, loop_2, start_pt, end_pt)

    # Determine outward direction from still part into moving part.
    a_coord = np.array(piece.points[start_pt], dtype=float)
    b_coord = np.array(piece.points[end_pt], dtype=float)
    chord = b_coord - a_coord
    chord_len = float(np.hypot(*chord))
    if chord_len <= MIN_LENGTH:
        raise EditError("The slash line ends are too close together")
    u = chord / chord_len

    area = _path_signed_area(piece, piece.outline)
    winding = 1.0 if area > 0.0 else -1.0
    # For CCW (winding=+1), part_2 lies to the left of start->end and part_1 to the right.
    side_sign = -winding if move_part_1 else winding
    normal = np.array([-side_sign * u[1], side_sign * u[0]])

    # Exact symmetric rigid motion: ||A' - A|| = start, ||B' - B|| = end, ||B' - A'|| = L.
    sin_half = (end - start) / (2.0 * chord_len)
    if abs(sin_half) >= 1.0 - 1e-9:
        raise EditError("The spread difference is too large for this line")
    half_angle = math.asin(sin_half)
    cos_half = math.cos(half_angle)
    gap_dir = -sin_half * u + cos_half * normal
    a_moved = a_coord + start * gap_dir
    b_moved = b_coord + end * gap_dir

    # Rotation matrix mapping u -> (b_moved - a_moved) / L.
    s_dir = float(u[0] * normal[1] - u[1] * normal[0])
    rot_angle = s_dir * 2.0 * half_angle
    rot = editing._rotation(rot_angle)

    def move_pt(pt):
        return a_moved + rot @ (np.asarray(pt, dtype=float) - a_coord)

    # Check whether opening overlaps the still and moving halves.
    if check:
        still_loop = loop_2 if move_part_1 else loop_1
        moving_loop = loop_1 if move_part_1 else loop_2
        moved_loop = (moving_loop - a_coord) @ rot.T + a_moved
        pivots = []
        if start == 0.0:
            pivots.append(a_coord)
        if end == 0.0:
            pivots.append(b_coord)
        if _polylines_collide(still_loop, True, moved_loop, True, allowed_points=pivots):
            raise EditError("Opening this line would overlap cloth")
        # Also verify neither half's interior falls inside the other.
        still_test = _non_pivot_sample(still_loop, pivots)
        moved_test = _non_pivot_sample(moved_loop, pivots)
        if (still_test is not None and _point_in_loop(moved_loop, [still_test])[0]) or (
            moved_test is not None and _point_in_loop(still_loop, [moved_test])[0]
        ):
            raise EditError("Opening this line would overlap cloth")

    # Organize still and moving chains in outline order:
    # chain_still runs p_first -> p_second, chain_moving runs p_second -> p_first.
    if move_part_1:
        chain_still, chain_moving = chain_2, chain_1
        p_first, p_second = end_pt, start_pt
        gap_first, gap_second = end, start
        moved_first, moved_second = b_moved, a_moved
    else:
        chain_still, chain_moving = chain_1, chain_2
        p_first, p_second = start_pt, end_pt
        gap_first, gap_second = start, end
        moved_first, moved_second = a_moved, b_moved

    # Drop any seams or notches attached to the slash line itself.
    editing._drop_edges(garment, piece, {e.id for e in line.edges})

    # Collect moving internal lines and points belonging exclusively to the moving side.
    moving_lines = [
        other for other in piece.lines
        if other.id != line.id and (side_1_lines[other.id] == move_part_1)
    ]
    moving_pts = set()
    for e in chain_moving:
        moving_pts.update((e.start, e.end))
    for other in moving_lines:
        for e in other.edges:
            moving_pts.update((e.start, e.end))
    moving_pts -= {p_first, p_second}

    for pid in moving_pts:
        piece.points[pid] = editing._vec(move_pt(piece.points[pid]))
    for e in [*chain_moving, *(e for l in moving_lines for e in l.edges)]:
        if e.start_handle is not None:
            e.start_handle = editing._vec(rot @ e.start_handle)
            e.end_handle = editing._vec(rot @ e.end_handle)

    created = []
    remap = {}
    new_outline = list(chain_still)

    # Gap at p_second: between end of chain_still and start of chain_moving.
    if gap_second > 0.0:
        p_second_m = garment.new_id("point")
        piece.points[p_second_m] = editing._vec(moved_second)
        gap_edge_second = Edge(garment.new_id("edge"), p_second, p_second_m)
        before_id, after_id = chain_still[-1].id, chain_moving[0].id
        chain_moving[0].start = p_second_m
        new_outline.append(gap_edge_second)
        remap[p_second] = p_second_m
        created.extend((p_second_m, gap_edge_second.id))
        _insert_gap_in_seams(garment, before_id, after_id, gap_edge_second.id)

    new_outline.extend(chain_moving)

    # Gap at p_first: between end of chain_moving and start of chain_still.
    if gap_first > 0.0:
        p_first_m = garment.new_id("point")
        piece.points[p_first_m] = editing._vec(moved_first)
        gap_edge_first = Edge(garment.new_id("edge"), p_first_m, p_first)
        before_id, after_id = chain_moving[-1].id, chain_still[0].id
        chain_moving[-1].end = p_first_m
        new_outline.append(gap_edge_first)
        remap[p_first] = p_first_m
        created.extend((p_first_m, gap_edge_first.id))
        _insert_gap_in_seams(garment, before_id, after_id, gap_edge_first.id)

    # Reattach moving internal lines that shared an opened outline endpoint.
    if remap:
        for other in moving_lines:
            for e in other.edges:
                if e.start in remap:
                    e.start = remap[e.start]
                if e.end in remap:
                    e.end = remap[e.end]

    piece.outline = new_outline
    piece.lines.remove(line)
    used = {p for e in piece_edges(piece) for p in (e.start, e.end)}
    piece.points = {pid: coord for pid, coord in piece.points.items() if pid in used}

    if check:
        _check_piece_geometry(piece)

    return tuple(created)


def _non_pivot_sample(loop, pivots):
    """Return a midpoint of a segment of `loop` that is away from any pivot."""
    mids = 0.5 * (loop + np.roll(loop, -1, axis=0))
    for mid in mids:
        if all(float(np.hypot(*(mid - p))) > 1e-6 for p in pivots):
            return mid
    return None


# --- 5. Offset outline --------------------------------------------------------


def offset_outline(garment, piece_id, distance):
    """Move every outline edge outward (negative: inward) by `distance` meters.

    All point and edge IDs stay unchanged so seams, notches, and attached
    internal lines stay attached. Straight corners meet at the intersection of
    the moved edges. Curved edges remain one cubic Bezier each, fitted to the
    true offset curve. Sharp expanding corners are limited to `MITER_LIMIT`
    (4.0) times `abs(distance)` from the original corner.
    """
    distance = _finite(distance, "distance")
    if distance == 0.0:
        _get_piece(garment, piece_id)
        return

    def run(g, check):
        piece = _get_piece(g, piece_id)
        link = linked_partner(g, piece)
        _offset_outline_one(piece, distance, check)
        if link:
            _, partner = link
            editing._mirror_geometry(g, piece)
            if check:
                _check_piece_geometry(partner)

    return _apply(garment, run)


def _offset_polyline(curve, distance, winding):
    """Sample `(ts, points, tangents)` of the true offset of one edge."""
    if curves.is_line(curve):
        tang = curves.tangent(curve, 0.0)
        normal = np.array([winding * tang[1], -winding * tang[0]])
        return np.array([0.0, 1.0]), curve + distance * normal, np.array([tang, tang])
    ts = np.linspace(0.0, 1.0, _OFFSET_SAMPLES)
    pts = curves.evaluate(curve, ts)
    ders = curves.derivative(curve, ts)
    norms = np.hypot(ders[:, 0], ders[:, 1])
    tang = np.zeros_like(ders)
    ok = norms > 1e-12
    tang[ok] = ders[ok] / norms[ok, None]
    for i in np.where(~ok)[0]:
        tang[i] = curves.tangent(curve, float(ts[i]))
    normals = np.column_stack([winding * tang[:, 1], -winding * tang[:, 0]])
    return ts, pts + distance * normals, tang


def _seg_intersect_param(a, b, c, d):
    r, s = b - a, d - c
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-15:
        return None
    q = c - a
    t = float(q[0] * s[1] - q[1] * s[0]) / denom
    u = float(q[0] * r[1] - q[1] * r[0]) / denom
    if -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9:
        t = min(max(t, 0.0), 1.0)
        u = min(max(u, 0.0), 1.0)
        return t, u, a + t * r
    return None


def _miter_corner(corner, t1, n1, t2, n2, distance, miter_limit):
    """Intersection of two offset tangent lines, optionally capped by miter_limit."""
    bisector = n1 + n2
    blen = float(np.hypot(*bisector))
    dot = float(n1 @ n2)
    if blen < 1e-12 or 1.0 + dot < 1e-12:
        if miter_limit is not None:
            return corner + abs(distance) * miter_limit * t1
        raise EditError("Offset is too large for a sharp corner")
    vec = (distance / (1.0 + dot)) * bisector
    if miter_limit is not None:
        dist = float(np.hypot(*vec))
        cap = miter_limit * abs(distance)
        if dist > cap:
            vec = vec * (cap / dist)
    return corner + vec


def _fit_offset_cubic(p0, p3, interior, orig_ts=None):
    """Fit one cubic Bezier with endpoints `p0, p3` to true offset samples `interior`."""
    chord = p3 - p0
    chord_len = float(np.hypot(*chord))
    if chord_len <= MIN_LENGTH:
        raise EditError("Offset causes a curved edge to collapse")
    # If all target points lie on the straight chord, return an exact straight cubic.
    unit = chord / chord_len
    perp = np.abs((interior[:, 0] - p0[0]) * unit[1] - (interior[:, 1] - p0[1]) * unit[0])
    if float(perp.max()) <= 1e-10:
        return curves.line_to_cubic([p0, p3])

    d_start = float(np.hypot(*(interior[0] - p0)))
    d_end = float(np.hypot(*(p3 - interior[-1])))
    segs = np.hypot(*np.diff(interior, axis=0).T) if len(interior) > 1 else np.empty(0)
    cum = np.concatenate([[0.0], np.cumsum(segs)]) + d_start
    total = cum[-1] + d_end
    if total <= MIN_LENGTH:
        return curves.line_to_cubic([p0, p3])

    u_chord = np.clip(cum / total, 0.0, 1.0)
    starts = [u_chord]
    if orig_ts is not None and len(orig_ts) == len(interior) and orig_ts[-1] > orig_ts[0]:
        u0, u1 = d_start / total, (total - d_end) / total
        frac = (orig_ts - orig_ts[0]) / (orig_ts[-1] - orig_ts[0])
        starts.append(np.clip(u0 + frac * (u1 - u0), 0.0, 1.0))

    best_err, best_curve = float("inf"), None
    for u_init in starts:
        u = u_init.copy()
        for _ in range(15):
            s = 1.0 - u
            b1 = 3.0 * s * s * u
            b2 = 3.0 * s * u * u
            rhs = interior - np.outer(s**3, p0) - np.outer(u**3, p3)
            q12, _, _, _ = np.linalg.lstsq(np.column_stack([b1, b2]), rhs, rcond=None)
            candidate = np.array([p0, q12[0], q12[1], p3])
            for _ in range(2):
                pts = curves.evaluate(candidate, u)
                d1 = curves.derivative(candidate, u)
                diff = pts - interior
                d2 = 6.0 * (
                    (1.0 - u)[:, None] * (candidate[2] - 2.0 * candidate[1] + candidate[0])
                    + u[:, None] * (candidate[3] - 2.0 * candidate[2] + candidate[1])
                )
                num = (diff * d1).sum(axis=1)
                den = (d1 * d1).sum(axis=1) + (diff * d2).sum(axis=1)
                den = np.where(den > 1e-16, den, (d1 * d1).sum(axis=1))
                step = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-20)
                u = np.clip(u - step, 0.0, 1.0)
            err = float(np.hypot(*(curves.evaluate(candidate, u) - interior).T).max())
            if err < best_err:
                best_err, best_curve = err, candidate
    return best_curve


def _offset_outline_one(piece, distance, check):
    edges = piece.outline
    n = len(edges)
    orig = [edge_curve(piece, e) for e in edges]
    old_area = _path_signed_area(piece, edges)
    if abs(old_area) <= MIN_LENGTH * MIN_LENGTH:
        raise EditError("The piece has no area")
    winding = 1.0 if old_area > 0.0 else -1.0

    offsets = [_offset_polyline(c, distance, winding) for c in orig]

    # Compute corner join positions and trim bounds on curved offset edges.
    corners = [None] * n
    trim_start = [None] * n  # (seg_index, local_t, point)
    trim_end = [None] * n

    for k in range(n):
        i = (k - 1) % n
        j = k
        t1 = curves.tangent(orig[i], 1.0)
        t2 = curves.tangent(orig[j], 0.0)
        n1 = np.array([winding * t1[1], -winding * t1[0]])
        n2 = np.array([winding * t2[1], -winding * t2[0]])
        cross = float(t1[0] * t2[1] - t1[1] * t2[0])
        expanding = distance * cross * winding > 1e-12
        limit = MITER_LIMIT if expanding else None

        if curves.is_line(orig[i]) and curves.is_line(orig[j]):
            corners[k] = _miter_corner(orig[j][0], t1, n1, t2, n2, distance, limit)
            continue

        _, pi, _ = offsets[i]
        _, pj, _ = offsets[j]
        if float(np.hypot(*(pi[-1] - pj[0]))) <= 1e-9:
            corners[k] = 0.5 * (pi[-1] + pj[0])
            continue

        # Search for a trim intersection near corner k.
        a_min = 0 if curves.is_line(orig[i]) else (len(pi) // 2 if n == 2 else len(pi) // 5)
        b_max = 1 if curves.is_line(orig[j]) else (len(pj) // 2 if n == 2 else (4 * len(pj)) // 5)
        hit = None
        for a in range(len(pi) - 2, a_min - 1, -1):
            for b in range(0, b_max):
                res = _seg_intersect_param(pi[a], pi[a + 1], pj[b], pj[b + 1])
                if res is not None:
                    hit = (a, res[0], b, res[1], res[2])
                    break
            if hit is not None:
                break

        if hit is not None:
            a, ta, b, tb, pt = hit
            corners[k] = pt
            trim_end[i] = (a, ta, pt)
            trim_start[j] = (b, tb, pt)
        else:
            corners[k] = _miter_corner(orig[j][0], t1, n1, t2, n2, distance, limit)

    # Apply new corner positions and fit curved edges.
    for i, edge in enumerate(edges):
        piece.points[edge.start] = editing._vec(corners[i])

    for i, edge in enumerate(edges):
        s_pt, e_pt = corners[i], corners[(i + 1) % n]
        if curves.is_line(orig[i]):
            tang = curves.tangent(orig[i], 0.0)
            if float((e_pt - s_pt) @ tang) <= MIN_LENGTH:
                raise EditError("Offset is too large; an edge would vanish")
            edge.start_handle = edge.end_handle = None
        else:
            ts, poly, tangs = offsets[i]
            lo_pos = trim_start[i][0] + trim_start[i][1] if trim_start[i] is not None else 0.0
            hi_pos = trim_end[i][0] + trim_end[i][1] if trim_end[i] is not None else float(len(poly) - 1)
            if hi_pos - lo_pos <= 1e-6:
                raise EditError("Offset is too large; a curved edge would vanish")
            lo_i = trim_start[i][0] + 1 if trim_start[i] is not None else 0
            hi_i = trim_end[i][0] if trim_end[i] is not None else len(poly) - 1
            if lo_i > hi_i:
                interior = np.array([s_pt, e_pt])
                interior_ts = None
            else:
                interior = poly[lo_i : hi_i + 1]
                interior_ts = ts[lo_i : hi_i + 1]
                # Check for local cusps / reversals on the true offset curve.
                if check and len(interior) >= 2:
                    steps = np.diff(interior, axis=0)
                    mid_tang = tangs[lo_i:hi_i] + tangs[lo_i + 1 : hi_i + 1]
                    if ((steps * mid_tang).sum(axis=1) <= 0.0).any():
                        raise EditError("Offset is too large for a curved edge")
            fitted = _fit_offset_cubic(s_pt, e_pt, interior, interior_ts)
            editing._set_handles(edge, fitted)

    if check:
        new_area = _path_signed_area(piece, edges)
        if new_area * old_area <= 0.0 or abs(new_area) <= MIN_LENGTH * MIN_LENGTH:
            raise EditError("Offset makes the piece vanish or turn inside out")
        _check_piece_geometry(piece)
