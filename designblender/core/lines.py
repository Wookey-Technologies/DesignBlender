# SPDX-License-Identifier: Apache-2.0
"""Operations for internal lines, holes, folds and notches on a garment document.

As in core.editing, every function validates before changing the garment, raises
EditError when an edit is refused, and mirrors the change to a shape-linked
partner while keeping Pair.match complete. The exception is `line_to_piece`,
which only makes one new piece.

What may touch what
- Only the two ends of an open internal line may touch the outline, and only by
  attaching to an outline point or outline edge. Two open lines may attach to
  the same outline point if their edges do not overlap.
- Unattached points, closed lines, and edge interiors must stay strictly inside
  the piece's outline and outside any holes, away from them by more than
  `editing.MIN_LENGTH`.
- Internal lines may not cross or touch themselves, holes, or other internal
  lines (except two non-hole open lines meeting at a shared outline point).
- A closed line cannot become a hole if another internal line lies inside it or
  touches it.
"""

import math

import numpy as np

from . import curves, editing
from .document import Edge, Fold, InternalLine, Layout, Notch, Piece, piece_edges
from .editing import EditError, MIN_LENGTH

_FLATTEN_TOL = 5e-6  # m
_FOLD_DIRECTIONS = ("mountain", "valley")


# --- Geometry checks ----------------------------------------------------------


def _vec(value):
    return (float(value[0]), float(value[1]))


def _find_piece(garment, piece_id):
    try:
        return garment.piece(piece_id)
    except KeyError as error:
        raise EditError(f"Unknown piece {piece_id}") from error


def _find_line(garment, line_id):
    for piece in garment.pieces:
        for line in piece.lines:
            if line.id == line_id:
                return piece, line
    raise EditError(f"Unknown internal line {line_id}")


def _find_notch(garment, notch_id):
    for piece in garment.pieces:
        for notch in piece.notches:
            if notch.id == notch_id:
                return piece, notch
    raise EditError(f"Unknown notch {notch_id}")


def _check_fraction(value, label="Position along an edge"):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EditError(f"{label} must be from 0 to 1")
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise EditError(f"{label} must be from 0 to 1")
    return value


def _flatten_edges(piece, edges, splits=None):
    """Flatten edges into one local polyline. `splits` maps edge_id -> sorted fractions."""
    runs = []
    for edge in edges:
        curve = editing.edge_curve(piece, edge)
        cuts = splits.get(edge.id) if splits else None
        if cuts and not curves.is_line(curve):
            ts = [0.0, *(float(curves.fraction_to_t(curve, f)) for f in cuts), 1.0]
            for t0, t1 in zip(ts, ts[1:]):
                if t1 > t0 + 1e-12:
                    runs.append(curves.flatten(curves.subcurve(curve, t0, t1), _FLATTEN_TOL))
        else:
            runs.append(curves.flatten(curve, _FLATTEN_TOL))
    return np.concatenate([run[:-1] for run in runs] + [runs[-1][-1:]])


def _points_in_polygon(polygon, points):
    """Whether each point lies inside a closed polyline, by odd crossings."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    a, b = polygon[:-1], polygon[1:]
    odd = np.zeros(len(points), dtype=bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1:
            spans = (points[:, 1] > y0) != (points[:, 1] > y1)
            x = x0 + (points[:, 1] - y0) * (x1 - x0) / (y1 - y0)
            odd ^= spans & (x > points[:, 0])
    return odd


def _point_segment_dist(pt, seg0, seg1):
    """Euclidean distance from point(s) `pt` to segment(s) `(seg0, seg1)`."""
    e = seg1 - seg0
    length_sq = (e * e).sum(axis=-1)
    proj = ((pt - seg0) * e).sum(axis=-1)
    r = np.clip(np.divide(proj, length_sq, out=np.zeros_like(proj), where=length_sq > 1e-30), 0.0, 1.0)
    closest = seg0 + r[..., None] * e
    diff = pt - closest
    return np.hypot(diff[..., 0], diff[..., 1])


def _segments_info(p0, p1, q0, q1):
    """Return `(distance, crossing, point)` for paired arrays of segments."""
    u = p1 - p0
    v = q1 - q0
    w = q0 - p0
    denom = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    scale = np.hypot(u[:, 0], u[:, 1]) * np.hypot(v[:, 0], v[:, 1])
    non_parallel = np.abs(denom) > 1e-12 * np.maximum(scale, 1e-30)
    safe = np.where(non_parallel, denom, 1.0)
    t = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / safe
    s = (w[:, 0] * u[:, 1] - w[:, 1] * u[:, 0]) / safe
    cross = non_parallel & (t >= 0.0) & (t <= 1.0) & (s >= 0.0) & (s <= 1.0)
    d1 = _point_segment_dist(p0, q0, q1)
    d2 = _point_segment_dist(p1, q0, q1)
    d3 = _point_segment_dist(q0, p0, p1)
    d4 = _point_segment_dist(q1, p0, p1)
    dist = np.where(cross, 0.0, np.minimum.reduce([d1, d2, d3, d4]))
    hit = p0 + np.clip(t, 0.0, 1.0)[:, None] * u
    return dist, cross, hit


def _candidate_pairs(p0, p1, q0, q1, pad):
    """Indices `(i, j)` whose padded bounding boxes overlap."""
    p_min, p_max = np.minimum(p0, p1) - pad, np.maximum(p0, p1) + pad
    q_min, q_max = np.minimum(q0, q1), np.maximum(q0, q1)
    overlap = ((p_min[:, None, :] <= q_max[None, :, :]) & (q_min[None, :, :] <= p_max[:, None, :])).all(axis=2)
    return np.nonzero(overlap)


def _segments_from_curves(local_curves):
    """Flatten curves into segment arrays and per-segment curve indices."""
    p0, p1, owner = [], [], []
    for edge_index, curve in enumerate(local_curves):
        run = curves.flatten(curve, _FLATTEN_TOL)
        p0.append(run[:-1])
        p1.append(run[1:])
        owner.append(np.full(len(run) - 1, edge_index, dtype=int))
    return np.concatenate(p0), np.concatenate(p1), np.concatenate(owner)


def _check_self(local_curves, closed, p0, p1, owner):
    """Refuse edges that shrink to nothing, coincide, double back or cross."""
    n = len(local_curves)
    for curve in local_curves:
        if curves.length(curve) < MIN_LENGTH:
            raise EditError("Two points of the line are at the same place")
    corners = np.array([c[0] for c in local_curves] + ([] if closed else [local_curves[-1][-1]]), dtype=float)
    for i in range(len(corners)):
        if i + 1 < len(corners):
            dists = np.hypot(*(corners[i + 1:] - corners[i]).T)
            if dists.min() < MIN_LENGTH:
                raise EditError("Two points of the line are at the same place")

    m = len(p0)
    # Consecutive segments share a vertex; check they do not double straight back.
    next_i = np.arange(m)
    next_j = (next_i + 1) % m if closed else next_i[:-1] + 1
    if not closed:
        next_i = next_i[:-1]
    if len(next_i):
        u = p1[next_i] - p0[next_i]
        v = p1[next_j] - p0[next_j]
        lu, lv = np.hypot(u[:, 0], u[:, 1]), np.hypot(v[:, 0], v[:, 1])
        dot = (u * v).sum(axis=1)
        cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        if ((dot < 0.0) & (cross <= 1e-7 * lu * lv)).any():
            raise EditError("The internal line crosses itself")
        # Also catch very sharp fold-backs where one segment lands on the neighbor.
        sharp = dot < 0.0
        if sharp.any():
            si, sj = next_i[sharp], next_j[sharp]
            d_back = np.minimum(_point_segment_dist(p0[si], p0[sj], p1[sj]),
                                _point_segment_dist(p1[sj], p0[si], p1[si]))
            if (d_back <= MIN_LENGTH).any():
                raise EditError("The internal line crosses itself")

    i, j = _candidate_pairs(p0, p1, p0, p1, MIN_LENGTH)
    keep = j > i + 1
    if closed:
        keep &= ~((i == 0) & (j == m - 1))
    i, j = i[keep], j[keep]
    if not len(i):
        return
    dist, _, _ = _segments_info(p0[i], p1[i], p0[j], p1[j])
    same_edge = owner[i] == owner[j]
    adjacent_edges = ((owner[j] - owner[i]) == 1) | (closed & (owner[i] == 0) & (owner[j] == n - 1))
    # Same-curve or curve-adjacent chords only fail on true crossing; distant edges must stay apart.
    limit = np.where(same_edge | adjacent_edges, 1e-9, MIN_LENGTH)
    if (dist <= limit).any():
        raise EditError("The internal line crosses itself")


def _touches_segments(p0, p1, q0, q1, allowed_points=(), start_attached=False, end_attached=False):
    """Whether segments `(p0, p1)` cross or touch `(q0, q1)` outside `allowed_points`."""
    i, j = _candidate_pairs(p0, p1, q0, q1, MIN_LENGTH)
    if not len(i):
        return False
    dist, cross, hit = _segments_info(p0[i], p1[i], q0[j], q1[j])
    near = dist <= MIN_LENGTH
    if not near.any():
        return False
    i, j, dist, cross, hit = i[near], j[near], dist[near], cross[near], hit[near]
    if not allowed_points:
        return True

    m = len(p0)
    for k in range(len(i)):
        pi, qj = int(i[k]), int(j[k])
        a0, a1 = p0[pi], p1[pi]
        b0, b1 = q0[qj], q1[qj]
        ends = []
        if start_attached and pi == 0:
            ends.append(a0)
        if end_attached and pi == m - 1:
            ends.append(a1)
        matching = [pt for pt in ends
                    if any(np.hypot(*(pt - ap)) <= MIN_LENGTH for ap in allowed_points)
                    and float(_point_segment_dist(pt, b0, b1)) <= MIN_LENGTH]
        if not matching:
            return True
        # Allowed to meet at `matching` only: midpoint must stay away from `b`,
        # non-shared endpoints must stay away, and any crossing must be at `matching`.
        mid = (a0 + a1) * 0.5
        if float(_point_segment_dist(mid, b0, b1)) <= MIN_LENGTH:
            return True
        if cross[k] and not any(np.hypot(*(hit[k] - pt)) <= MIN_LENGTH for pt in matching):
            return True
        for pt, is_shared in ((a0, start_attached and pi == 0), (a1, end_attached and pi == m - 1)):
            if not is_shared and float(_point_segment_dist(pt, b0, b1)) <= MIN_LENGTH:
                return True
        for bpt in (b0, b1):
            if not any(np.hypot(*(bpt - pt)) <= MIN_LENGTH for pt in matching):
                if float(_point_segment_dist(bpt, a0, a1)) <= MIN_LENGTH:
                    return True
    return False


def _check_geometry(piece, local_curves, closed, start_attach=None, end_attach=None,
                    start_point_id=None, end_point_id=None, outline_splits=None):
    """Validate that `local_curves` lie cleanly inside `piece`."""
    p0, p1, owner = _segments_from_curves(local_curves)
    _check_self(local_curves, closed, p0, p1, owner)

    # Every unattached corner and every flattened segment midpoint must be inside the cloth.
    test_points = [0.5 * (p0 + p1)]
    corners = []
    for k, curve in enumerate(local_curves):
        if k > 0 or start_attach is None:
            corners.append(curve[0])
    if not closed and end_attach is None:
        corners.append(local_curves[-1][-1])
    if corners:
        test_points.append(np.array(corners, dtype=float))
    test_points = np.concatenate(test_points)

    outline_poly = _flatten_edges(piece, piece.outline, outline_splits)
    if not _points_in_polygon(outline_poly, test_points).all():
        raise EditError("The internal line must stay inside the piece")

    outline_allowed = [pt for pt in (start_attach, end_attach) if pt is not None]
    if _touches_segments(p0, p1, outline_poly[:-1], outline_poly[1:],
                         outline_allowed, start_attach is not None, end_attach is not None):
        raise EditError("The internal line cannot cross or touch the outline")

    for other in piece.lines:
        other_poly = _flatten_edges(piece, other.edges)
        if other.hole:
            if _points_in_polygon(other_poly, test_points).any():
                raise EditError("The internal line cannot enter a hole")
            if _touches_segments(p0, p1, other_poly[:-1], other_poly[1:]):
                raise EditError("The internal line cannot cross or touch a hole")
        else:
            other_points = {p for e in other.edges for p in (e.start, e.end)}
            shared = []
            if start_point_id is not None and start_point_id in other_points:
                shared.append(start_attach)
            if end_point_id is not None and end_point_id in other_points:
                shared.append(end_attach)
            if _touches_segments(p0, p1, other_poly[:-1], other_poly[1:],
                                 shared, start_point_id in other_points, end_point_id in other_points):
                raise EditError("The internal line crosses another internal line")


# --- Place and curve parsing --------------------------------------------------


def _resolve_places(piece, places, closed):
    """Parse places into `(specs, local_curves)` without mutating the garment."""
    places = list(places)
    minimum = 3 if closed else 2
    if len(places) < minimum:
        raise EditError(f"A {'closed' if closed else 'internal'} line needs at least {minimum} points")

    outline_points = {e.start for e in piece.outline}
    outline_edges = {e.id: e for e in piece.outline}
    specs = []
    for index, place in enumerate(places):
        is_end = (not closed) and index in (0, len(places) - 1)
        if isinstance(place, str):
            if not is_end:
                raise EditError("Only the ends of an open line can attach to the outline")
            if place not in outline_points:
                raise EditError("Lines can only attach to points on the piece's outline")
            specs.append(("point", place, np.array(piece.points[place], dtype=float)))
        elif isinstance(place, (tuple, list)) and len(place) == 2 and isinstance(place[0], str):
            if not is_end:
                raise EditError("Only the ends of an open line can attach to the outline")
            edge_id, fraction = place
            if edge_id not in outline_edges:
                raise EditError("Lines can only attach to edges of the piece's outline")
            fraction = _check_fraction(fraction)
            edge = outline_edges[edge_id]
            curve = editing.edge_curve(piece, edge)
            total = curves.length(curve)
            if fraction * total <= MIN_LENGTH:
                specs.append(("point", edge.start, np.array(piece.points[edge.start], dtype=float)))
            elif (1.0 - fraction) * total <= MIN_LENGTH:
                specs.append(("point", edge.end, np.array(piece.points[edge.end], dtype=float)))
            else:
                local = curves.evaluate(curve, float(curves.fraction_to_t(curve, fraction)))
                specs.append(("edge", (edge_id, fraction), local))
        else:
            try:
                pos = np.asarray(place, dtype=float)
            except (TypeError, ValueError) as error:
                raise EditError("A place must be a 2D position or an outline attachment") from error
            if pos.shape != (2,) or not np.isfinite(pos).all():
                raise EditError("A place must be a 2D position or an outline attachment")
            specs.append(("free", None, editing.to_local(piece, pos)))

    coords = [spec[2] for spec in specs]
    pairs = list(zip(coords, coords[1:] + (coords[:1] if closed else [])))
    local_curves = [np.array([a, b], dtype=float) for a, b in pairs]
    return specs, local_curves


def _resolve_curves(piece, table_curves):
    """Parse table-space curves of a closed line into local curves."""
    table_curves = list(table_curves)
    if len(table_curves) < 2:
        raise EditError("A closed line needs at least 2 curves")
    local_curves = []
    for curve in table_curves:
        try:
            c = curves.as_curve(curve)
        except ValueError as error:
            raise EditError(str(error)) from error
        local_curves.append(editing.to_local(piece, c))
    if all(curves.is_line(c) for c in local_curves) and len(local_curves) < 3:
        raise EditError("A closed line needs at least 3 points")
    n = len(local_curves)
    for i in range(n):
        gap = float(np.hypot(*(local_curves[i][-1] - local_curves[(i + 1) % n][0])))
        if gap > MIN_LENGTH:
            raise EditError("Curves of a closed line must connect end to start")
    return local_curves


# --- Creating internal lines --------------------------------------------------


def check_line(garment, piece_id, places, closed=False):
    """Raise EditError if `add_line` with these arguments would be refused."""
    piece = _find_piece(garment, piece_id)
    specs, local_curves = _resolve_places(piece, places, closed)
    start_attach = specs[0][2] if specs[0][0] != "free" else None
    end_attach = specs[-1][2] if specs[-1][0] != "free" else None
    start_pid = specs[0][1] if specs[0][0] == "point" else None
    end_pid = specs[-1][1] if specs[-1][0] == "point" else None
    splits = {}
    for kind, ref, _ in specs:
        if kind == "edge":
            splits.setdefault(ref[0], []).append(ref[1])
    for cuts in splits.values():
        cuts.sort()
    _check_geometry(piece, local_curves, closed, start_attach, end_attach, start_pid, end_pid, splits)
    return piece, specs, local_curves


def check_curved_line(garment, piece_id, table_curves):
    """Raise EditError if `add_curved_line` with these curves would be refused."""
    piece = _find_piece(garment, piece_id)
    local_curves = _resolve_curves(piece, table_curves)
    _check_geometry(piece, local_curves, True)
    return piece, local_curves


def _attach_edges(garment, specs):
    """Split outline edges for edge attachments and return resolved point IDs."""
    edge_splits = [(i, ref[0], ref[1]) for i, (kind, ref, _) in enumerate(specs) if kind == "edge"]
    resolved = {i: ref for i, (kind, ref, _) in enumerate(specs) if kind == "point"}
    if len(edge_splits) == 2 and edge_splits[0][1] == edge_splits[1][1]:
        # Split the higher fraction first so the lower fraction stays on the original edge.
        edge_splits.sort(key=lambda item: item[2], reverse=True)
        high_i, edge_id, high_f = edge_splits[0]
        low_i, _, low_f = edge_splits[1]
        resolved[high_i] = editing.split_edge(garment, edge_id, high_f)[0]
        resolved[low_i] = editing.split_edge(garment, edge_id, low_f / high_f)[0]
    else:
        for i, edge_id, fraction in edge_splits:
            resolved[i] = editing.split_edge(garment, edge_id, fraction)[0]
    return resolved


def _insert_line(garment, piece, point_ids, new_points, local_curves, closed):
    """Add an InternalLine to `piece` and mirror it onto a shape-linked partner."""
    edges = []
    for i, curve in enumerate(local_curves):
        start = point_ids[i]
        end = point_ids[(i + 1) % len(point_ids) if closed else i + 1]
        edge = Edge(garment.new_id("edge"), start, end)
        editing._set_handles(edge, curve)
        edges.append(edge)
    line = InternalLine(garment.new_id("line"), edges, closed=closed)
    piece.lines.append(line)

    link = editing.linked_partner(garment, piece)
    if link:
        pair, partner = link
        ids = editing._partner_ids(pair, piece)
        for pid in new_points:
            other_pid = garment.new_id("point")
            x, y = piece.points[pid]
            partner.points[other_pid] = (-x, y)
            editing._match(pair, piece, pid, other_pid)
            ids[pid] = other_pid
        other_edges = []
        for edge in edges:
            other_edge = Edge(garment.new_id("edge"), ids[edge.start], ids[edge.end])
            if edge.start_handle is not None:
                other_edge.start_handle = (-edge.start_handle[0], edge.start_handle[1])
                other_edge.end_handle = (-edge.end_handle[0], edge.end_handle[1])
            editing._match(pair, piece, edge.id, other_edge.id)
            other_edges.append(other_edge)
        other_line = InternalLine(garment.new_id("line"), other_edges, closed=closed)
        partner.lines.append(other_line)
        editing._match(pair, piece, line.id, other_line.id)
    return line.id


def add_line(garment, piece_id, places, closed=False):
    """Add a straight-edged internal line inside a piece and return its line ID.

    Each place is a table position `(x, y)`, an outline point ID, or
    `(outline_edge_id, fraction)`. Only the ends of an open line may attach.
    """
    piece, specs, local_curves = check_line(garment, piece_id, places, closed)
    attached = _attach_edges(garment, specs)
    point_ids, new_points = [], []
    for i, (_, _, local) in enumerate(specs):
        if i in attached:
            point_ids.append(attached[i])
        else:
            pid = garment.new_id("point")
            piece.points[pid] = _vec(local)
            point_ids.append(pid)
            new_points.append(pid)
    return _insert_line(garment, piece, point_ids, new_points, local_curves, closed)


def add_curved_line(garment, piece_id, table_curves):
    """Add a closed internal line from table-space Bezier curves and return its line ID."""
    piece, local_curves = check_curved_line(garment, piece_id, table_curves)
    point_ids = []
    for curve in local_curves:
        pid = garment.new_id("point")
        piece.points[pid] = _vec(curve[0])
        point_ids.append(pid)
    return _insert_line(garment, piece, point_ids, point_ids, local_curves, closed=True)


def add_rectangle(garment, piece_id, corner, opposite):
    """Add a closed rectangular internal line between two table-space corners."""
    return add_curved_line(garment, piece_id, editing.rectangle_curves(corner, opposite))


def add_ellipse(garment, piece_id, corner, opposite):
    """Add a closed elliptical internal line filling the box between two table-space corners."""
    return add_curved_line(garment, piece_id, editing.ellipse_curves(corner, opposite))


# --- Holes, folds and making pieces -------------------------------------------


def _check_can_be_hole(piece, line):
    hole_poly = _flatten_edges(piece, line.edges)
    outline_poly = _flatten_edges(piece, piece.outline)
    hole_pts = np.concatenate([hole_poly[:-1], 0.5 * (hole_poly[:-1] + hole_poly[1:])])
    if not _points_in_polygon(outline_poly, hole_pts).all():
        raise EditError("A hole must stay inside the piece")
    if _touches_segments(hole_poly[:-1], hole_poly[1:], outline_poly[:-1], outline_poly[1:]):
        raise EditError("A hole cannot touch or cross the outline")
    for other in piece.lines:
        if other.id == line.id:
            continue
        other_poly = _flatten_edges(piece, other.edges)
        other_pts = np.concatenate([other_poly, 0.5 * (other_poly[:-1] + other_poly[1:])])
        if _points_in_polygon(hole_poly, other_pts).any():
            raise EditError("A hole cannot contain another internal line")
        if _touches_segments(hole_poly[:-1], hole_poly[1:], other_poly[:-1], other_poly[1:]):
            raise EditError("A hole cannot touch another internal line")


def set_hole(garment, line_ids, hole):
    """Turn closed internal lines into holes or back into cloth."""
    hole = bool(hole)
    targets = [_find_line(garment, line_id) for line_id in dict.fromkeys(line_ids)]
    if hole:
        for piece, line in targets:
            if not line.closed:
                raise EditError("Only closed lines can be holes")
            _check_can_be_hole(piece, line)
    for piece, line in targets:
        line.hole = hole
        if hole:
            line.fold = Fold()
        link = editing.linked_partner(garment, piece)
        if link:
            pair, partner = link
            other_id = editing._partner_ids(pair, piece)[line.id]
            other = next(item for item in partner.lines if item.id == other_id)
            other.hole = hole
            if hole:
                other.fold = Fold()


def set_fold(garment, line_ids, angle, direction="mountain"):
    """Set the fold angle (0 to pi radians) and direction on internal lines."""
    if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not math.isfinite(angle):
        raise EditError("Fold angle must be from 0 to pi")
    angle = float(angle)
    if not 0.0 <= angle <= math.pi:
        raise EditError("Fold angle must be from 0 to pi")
    if direction not in _FOLD_DIRECTIONS:
        raise EditError("Fold direction must be mountain or valley")
    targets = [_find_line(garment, line_id) for line_id in dict.fromkeys(line_ids)]
    for _, line in targets:
        if line.hole:
            raise EditError("Holes cannot fold")
    for piece, line in targets:
        line.fold = Fold(angle, direction)
        link = editing.linked_partner(garment, piece)
        if link:
            pair, partner = link
            other_id = editing._partner_ids(pair, piece)[line.id]
            other = next(item for item in partner.lines if item.id == other_id)
            other.fold = Fold(angle, direction)


def _unused_cutout_name(garment, base):
    names = {piece.name for piece in garment.pieces}
    name = f"{base} Cutout"
    if name not in names:
        return name
    number = 2
    while f"{name} {number}" in names:
        number += 1
    return f"{name} {number}"


def line_to_piece(garment, line_id):
    """Make one new piece from a closed internal line, lying right over it."""
    piece, line = _find_line(garment, line_id)
    if not line.closed:
        raise EditError("Only closed lines can be made into pieces")
    local_curves = [editing.edge_curve(piece, edge) for edge in line.edges]
    boxes = [curves.bounds(c) for c in local_curves]
    low = np.min([b[0] for b in boxes], axis=0)
    high = np.max([b[1] for b in boxes], axis=0)
    if (high - low).min() < MIN_LENGTH:
        raise EditError("The line has no area")
    center = (low + high) / 2.0

    new_ids = {}
    points = {}
    for edge in line.edges:
        pid = garment.new_id("point")
        new_ids[edge.start] = pid
        points[pid] = _vec(np.subtract(piece.points[edge.start], center))
    outline = [
        Edge(garment.new_id("edge"), new_ids[edge.start], new_ids[edge.end],
             edge.start_handle, edge.end_handle)
        for edge in line.edges
    ]
    new_piece = Piece(
        id=garment.new_id("piece"),
        name=_unused_cutout_name(garment, piece.name),
        points=points,
        outline=outline,
        grain=piece.grain,
        fabric=piece.fabric,
        particle_distance=piece.particle_distance,
        layout=Layout(_vec(editing.to_table(piece, center)), piece.layout.rotation),
    )
    garment.pieces.append(new_piece)
    return new_piece.id


# --- Notches ------------------------------------------------------------------


def add_notch(garment, edge_id, position):
    """Place a notch on an outline or internal edge and return its notch ID."""
    position = _check_fraction(position, "Notch position")
    owners = garment.edge_owners()
    if edge_id not in owners:
        raise EditError(f"Unknown edge {edge_id}")
    piece, _ = owners[edge_id]
    notch = Notch(garment.new_id("notch"), edge_id, position)
    piece.notches.append(notch)
    link = editing.linked_partner(garment, piece)
    if link:
        pair, partner = link
        other_edge = editing._partner_ids(pair, piece)[edge_id]
        other = Notch(garment.new_id("notch"), other_edge, position)
        partner.notches.append(other)
        editing._match(pair, piece, notch.id, other.id)
    return notch.id


def move_notch(garment, notch_id, position):
    """Slide a notch to a new fraction along its edge."""
    position = _check_fraction(position, "Notch position")
    piece, notch = _find_notch(garment, notch_id)
    notch.position = position
    link = editing.linked_partner(garment, piece)
    if link:
        pair, partner = link
        other_id = editing._partner_ids(pair, piece)[notch.id]
        other = next(item for item in partner.notches if item.id == other_id)
        other.position = position


def delete_notches(garment, ids):
    """Remove notches by ID, along with their shape-linked partner notches."""
    for notch_id in dict.fromkeys(ids):
        found = next(((p, n) for p in garment.pieces for n in p.notches if n.id == notch_id), None)
        if found is None:
            continue
        piece, notch = found
        piece.notches.remove(notch)
        link = editing.linked_partner(garment, piece)
        if link:
            pair, partner = link
            other_id = editing._partner_ids(pair, piece)[notch.id]
            partner.notches[:] = [n for n in partner.notches if n.id != other_id]
            editing._forget_missing_matches(garment, pair)
