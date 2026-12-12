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

from . import cloth_scale, curves, editing, lines, polylines
from .document import Edge, Fold, Pair, Seam, Span, piece_edges, validate
from .editing import EditError, MIN_LENGTH, edge_curve, linked_partner, to_local

MITER_LIMIT = 4.0

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(8)
_GL_NODES = (_GL_NODES + 1.0) / 2.0
_GL_WEIGHTS = _GL_WEIGHTS / 2.0


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EditError(f"{name} must be a finite number")
    return float(value)


def _size(value, name, allow_zero=False):
    value = _finite(value, name)
    if value < 0 or (0 < value <= MIN_LENGTH) or (value == 0 and not allow_zero):
        raise EditError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return value


def _point2(value, name):
    try:
        x, y = value
    except (TypeError, ValueError) as error:
        raise EditError(f"{name} must be a 2D point") from error
    return np.array([_finite(x, name), _finite(y, name)], dtype=float)


def _get_piece(garment, piece_id):
    return lines._find(garment, piece_id, "pieces")[0]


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
    return lines._find(garment, line_id, "lines")


def _apply(garment, operation):
    """Run `operation` on a copy with full checks; commit only if valid."""
    work = copy.deepcopy(garment)
    try:
        operation(work, True)
        from . import buttons, colorways
        buttons.reconcile(work)
        colorways.sync(work)
        validate(work)
        before = {p.id: p for p in garment.pieces}
        for piece in work.pieces:
            if piece != before.get(piece.id):
                _check_piece_geometry(work, piece)
    except (ValueError, np.linalg.LinAlgError) as error:
        raise EditError(str(error)) from error
    result = operation(garment, False)
    buttons.reconcile(garment)
    return result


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


def _strictly_inside_loops(loops, points, margin=MIN_LENGTH):
    points = np.asarray(points, float).reshape(-1, 2)
    for i, loop in enumerate(loops):
        inside = polylines.contains(loop, points)
        if not (inside if i == 0 else ~inside).all():
            return False
        if (polylines.distance_to_segments(points, loop[:-1], loop[1:]) <= margin).any():
            return False
    return True


def _check_piece_geometry(garment, piece):
    if abs(_path_signed_area(piece, piece.outline)) <= MIN_LENGTH ** 2:
        raise EditError("The piece would have no area")
    if any(curves.length(edge_curve(piece, e)) <= MIN_LENGTH for e in piece_edges(piece)):
        raise EditError("An edge would shrink to nothing")
    spacing = piece.particle_distance or garment.particle_distance
    for distance in (None, spacing):
        path = lines._path(piece, piece.outline, spacing=distance)
        if polylines.self_intersects(path[:-1], True):
            raise EditError("The piece outline would cross itself; reduce the particle distance")
    outline_points = _points(piece.outline)
    for line in piece.lines:
        shape = [edge_curve(piece, e) for e in line.edges]
        specs, splits = [], {}
        if not line.closed:
            shared = _points(e for other in piece.lines if other is not line and not other.hole for e in other.edges)
            for pid in (line.edges[0].start, line.edges[-1].end):
                pos = np.array(piece.points[pid])
                spec = ("point" if pid in outline_points or pid in shared else "free", pid, pos)
                if pid not in outline_points:
                    for edge in piece.outline:
                        curve = edge_curve(piece, edge)
                        t, _, gap = curves.nearest(curve, pos)
                        if gap <= 1e-9:
                            f = float(curves.t_to_fraction(curve, t))
                            spec = ("edge", (edge.id, f), pos)
                            splits.setdefault(edge.id, []).append(f)
                            break
                specs.append(spec)
            for cuts in splits.values():
                cuts.sort()
        if any(e.end in outline_points for e in line.edges[:-1]):
            raise EditError("An internal line touches the outline in its middle")
        others = copy.copy(piece)
        others.lines = [other for other in piece.lines if other.id != line.id]
        lines._check_self(shape, line.closed, lines._path(piece, line.edges))
        for distance in (None, spacing):
            path = lines._path(piece, line.edges, spacing=distance)
            if polylines.self_intersects(path[:-1] if line.closed else path, line.closed):
                raise EditError("The sampled line crosses itself; reduce the particle distance")
            try:
                lines._check_paths(others, path, line.closed, specs, splits, distance, _points(line.edges))
                if line.hole and any(polylines.contains(path, lines._path(piece, other.edges)).any()
                                     for other in others.lines):
                    raise EditError("A hole cannot contain another internal line")
            except EditError as error:
                if distance:
                    raise EditError("Reduce the particle distance or move the line farther from curved boundaries") from error
                raise


def _points(edges):
    return {pid for edge in edges for pid in (edge.start, edge.end)}


def _collect_points(points, edges):
    return {pid: points[pid] for pid in _points(edges)}


def _linked_edit(garment, piece, change):
    """Apply a change returning (result, new IDs) on both linked shapes."""
    link = linked_partner(garment, piece)
    ids = editing._partner_ids(link[0], piece) if link else {}
    result, created = change(piece, {}, False)
    if link:
        pair, partner = link
        _, other_created = change(partner, ids, True)
        for own, other in zip(created, other_created):
            editing._match(pair, piece, own, other)
        # A paired notch removed on either side must disappear on both.
        own_notches, other_notches = {n.id for n in piece.notches}, {n.id for n in partner.notches}
        piece.notches[:] = [n for n in piece.notches if n.id not in ids or ids[n.id] in other_notches]
        reverse = {b: a for a, b in ids.items()}
        partner.notches[:] = [n for n in partner.notches if n.id not in reverse or reverse[n.id] in own_notches]
        editing._forget_missing_matches(garment, pair)
        editing._mirror_geometry(garment, piece)
    return result


def _copy_edges(garment, edges, point_map, reverse=False):
    result = []
    for edge in reversed(edges) if reverse else edges:
        a, b = (edge.end, edge.start) if reverse else (edge.start, edge.end)
        h0, h1 = (edge.end_handle, edge.start_handle) if reverse else (edge.start_handle, edge.end_handle)
        result.append(Edge(garment.new_id("edge"), point_map[a], point_map[b], h0, h1, edge.seam_allowance, edge.pucker))
    return result


def _reverse_edge(edge, new_id):
    return Edge(new_id, edge.end, edge.start, edge.end_handle, edge.start_handle, edge.seam_allowance, edge.pucker)


def _remap_edges(edges, ids):
    for edge in edges:
        edge.start, edge.end = ids.get(edge.start, edge.start), ids.get(edge.end, edge.end)


def _split_outline_by_line(piece, line):
    """Divide `piece.outline` at an open line's two outline endpoints."""
    if line.closed:
        raise EditError("This operation requires an open internal line")
    outline_starts = {e.start: i for i, e in enumerate(piece.outline)}
    start_pt, end_pt = line.edges[0].start, line.edges[-1].end
    if start_pt not in outline_starts or end_pt not in outline_starts:
        raise EditError("Both ends of the line must be attached to the piece outline")
    if any(edge.end in outline_starts for edge in line.edges[:-1]):
        raise EditError("The line must only touch the outline at its two ends")
    ia, ib = outline_starts[start_pt], outline_starts[end_pt]
    if ia == ib:
        raise EditError("Both ends of the line meet at the same outline point")
    outline = piece.outline[ia:] + piece.outline[:ia]
    split = (ib - ia) % len(outline)
    return start_pt, end_pt, outline[:split], outline[split:]



def _line_side_membership(piece, line, loop_1, loop_2):
    """Classify every other internal line as side 1 (True) or side 2 (False)."""
    membership = {}
    for other in piece.lines:
        if other.id == line.id:
            continue
        opoly = lines._path(piece, other.edges)
        if other.closed:
            test_pts = opoly
        else:
            mids = 0.5 * (opoly[:-1] + opoly[1:])
            test_pts = mids if len(opoly) <= 2 else np.concatenate([mids, opoly[1:-1]])
        in_1 = polylines.contains(loop_1, test_pts)
        in_2 = polylines.contains(loop_2, test_pts)
        if in_1.all() and not in_2.any():
            membership[other.id] = True
        elif in_2.all() and not in_1.any():
            membership[other.id] = False
        else:
            raise EditError("An internal line crosses the cut")
    return membership


def add_dart(garment, edge_id, position, width, depth):
    """Sew a V dart: arc-length position fraction, width and inward depth in meters."""
    position = _finite(position, "position")
    width = _size(width, "width")
    depth = _size(depth, "depth")
    if not 0.0 < position < 1.0:
        raise EditError("Dart position must be between 0 and 1")

    def run(g, check):
        piece, index = _find_outline_edge(g, edge_id)
        if piece.symmetry is not None:
            from . import symmetry
            edge = piece.outline[index]
            image_edge = piece.symmetry[edge_id]
            midpoint = curves.evaluate(edge_curve(piece, edge), float(curves.fraction_to_t(edge_curve(piece, edge), position)))
            self_image = image_edge == edge_id and abs(midpoint[0]) * 2 <= 0.0001
            if image_edge == edge_id and not self_image:
                total = curves.length(edge_curve(piece, edge))
                if abs(1 - 2 * position) * total <= width + MIN_LENGTH:
                    raise EditError("The internal line crosses another internal line")
            seam, created = _add_dart_one(g, piece, index, 0.5 if self_image else position, width, depth, check)
            if not self_image:
                legs = [e for e in piece.outline if e.id in created[3:5]]
                path = lines._path(piece, legs)
                if polylines.collide(path, path[::-1] * (-1, 1), MIN_LENGTH):
                    raise EditError("The internal line crosses another internal line")
                image = midpoint * (-1, 1)
                target = min(piece.outline, key=lambda e: curves.nearest(edge_curve(piece, e), image)[2])
                curve = edge_curve(piece, target)
                t = curves.nearest(curve, image)[0]
                _add_dart_one(g, piece, piece.outline.index(target), float(curves.t_to_fraction(curve, t)), width, depth, check)
            symmetry.rematch(piece, g)
            return seam
        def change(target, ids, mirror):
            target_edge = ids[edge_id] if mirror else edge_id
            index = next(i for i, e in enumerate(target.outline) if e.id == target_edge)
            seam, created = _add_dart_one(g, target, index, position, width, depth, check)
            return seam, created
        return _linked_edit(g, piece, change)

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
        loops = [lines._path(piece, piece.outline)]
        loops += [lines._path(piece, line.edges) for line in piece.lines if line.hole]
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
    leg1 = Edge(garment.new_id("edge"), p_m0, p_tip, seam_allowance=edge.seam_allowance)
    leg2 = Edge(garment.new_id("edge"), p_tip, p_m1, seam_allowance=edge.seam_allowance)
    after_edge = Edge(garment.new_id("edge"), p_m1, old_end, seam_allowance=edge.seam_allowance, pucker=edge.pucker)
    editing._set_handles(after_edge, after_curve)
    piece.outline[index : index + 1] = [edge, leg1, leg2, after_edge]
    editing._split_pins(garment, piece, edge, after_edge)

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

    kept_notches = []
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
    piece.notches[:] = kept_notches

    seam = Seam(garment.new_id("seam"), [Span(leg1.id)], [Span(leg2.id, 1.0, 0.0)])
    garment.seams.append(seam)

    created = (p_m0, p_tip, p_m1, leg1.id, leg2.id, after_edge.id)
    return seam.id, created


def add_diamond_dart(garment, piece_id, center, width, height, angle=0.0):
    """Sew a diamond hole at a table-space center, with sizes in meters and angle in radians."""
    center_pt = _point2(center, "center")
    width = _size(width, "width")
    height = _size(height, "height")
    angle = _finite(angle, "angle")

    def run(g, check):
        piece = _get_piece(g, piece_id)
        rot = editing._rotation(angle)
        local_offsets = np.array([
            [0.0, -height / 2.0],  # bottom tip
            [width / 2.0, 0.0],    # right corner
            [0.0, height / 2.0],   # top tip
            [-width / 2.0, 0.0],   # left corner
        ])
        table_corners = local_offsets @ rot.T + center_pt
        corners = to_local(piece, table_corners)

        shape = [np.array([a, b]) for a, b in zip(corners, np.roll(corners, -1, axis=0))]
        lines._check_geometry(g, piece, shape, True)
        line_id = lines._insert_line(g, piece, shape, True)
        for target, line in lines._targets(g, [line_id], "lines"):
            line.hole = True
            edges = line.edges
            g.seams.append(Seam(g.new_id("seam"), [Span(edges[0].id), Span(edges[1].id)],
                                [Span(edges[3].id, 1, 0), Span(edges[2].id, 1, 0)]))
        return line_id

    return _apply(garment, run)



def cut(garment, line_id, sew=True, gap=False):
    """Cut a piece along an internal line into two pieces.

    `gap` slides one of them away on the pattern table. Nothing else depends on it.
    """
    def run(g, check):
        piece, line = _find_line(g, line_id)
        from .symmetry import require_asymmetric
        require_asymmetric(piece)
        link = linked_partner(g, piece)
        if check:
            from . import sewing
            sewing.check_cut(g, [e.id for _, target in lines._targets(g, [line_id], "lines") for e in target.edges], sew)
        operation = _cut_closed_one if line.closed else _cut_open_one
        from . import pins
        pins.reframe(piece)
        if link:
            pins.reframe(link[1])
        chord = None if line.closed else np.subtract(piece.points[line.edges[-1].end], piece.points[line.edges[0].start])
        new_piece, cut_map, moved_ids = operation(g, piece, line, sew, check)
        if link:
            pair, partner = link
            ids = editing._partner_ids(pair, piece)
            p_line = next(l for l in partner.lines if l.id == ids[line.id])
            p_new, p_cut_map, _ = operation(g, partner, p_line, sew, check)
            _pair_cut_pieces(g, pair, piece, new_piece, partner, p_new, cut_map, p_cut_map, moved_ids)
            editing._mirror_geometry(g, piece)
            editing._mirror_geometry(g, new_piece)
        if gap:
            partners = {piece.id: partner, new_piece.id: p_new} if link else {}
            moved, offset = _cut_gap(g, piece, new_piece, chord, partners)
            _move_on_table(moved, offset)
            if link:
                _move_on_table(partner if moved is piece else p_new, offset * (-1, 1))
        return [piece.id, new_piece.id]

    return _apply(garment, run)


_CUT_GAP = 0.02  # between two cut edges on the pattern table, as a part of the largest piece's size


def _move_on_table(piece, offset):
    """Slide a piece on the pattern table by an offset in its own frame."""
    piece.layout.position = editing._vec(editing.to_table(piece, offset))


def _apart(first, second, margin):
    return not (polylines.collide(first, second, margin) or polylines.contains(first, second[:1])[0]
                or polylines.contains(second, first[:1])[0])


def _cut_gap(garment, piece, new_piece, chord, partners):
    """Choose which side of a cut to slide away, and how far, in its own frame.

    Both new edges can then be picked. The smaller side moves straight away
    from the cut, unless it would land on another piece. A piece cut out of
    the middle (no chord) moves past the outline.
    """
    outlines = {p.id: to_local(piece, editing.to_table(p, lines._path(p, p.outline))) for p in garment.pieces}
    gap = _CUT_GAP * max(float(np.hypot(*np.ptp(outline, axis=0))) for outline in outlines.values())
    small, large = piece, new_piece
    if _piece_area(piece) > _piece_area(new_piece) * (1 - 1e-6):  # linked halves choose the same side
        small, large = large, small
    if chord is None:
        sides, directions = [(new_piece, piece)], np.array([(1, 0), (-1, 0), (0, 1), (0, -1)], float)
    else:
        normal = np.array([-chord[1], chord[0]]) / np.hypot(*chord)
        sides, directions = [(small, large), (large, small)], np.array([normal, -normal])

    def slides(moving, still, step):
        """The shortest way out in each direction, nearest first."""
        a, b = outlines[moving.id], outlines[still.id]
        furthest = float(np.hypot(*np.ptp(a, axis=0)) + np.hypot(*np.ptp(b, axis=0)))
        distances = step * np.arange(1, math.ceil(furthest / step) + 2)
        found = [next(d for d in distances if _apart(a + d * way, b, step * .45)) * way for way in directions]
        return sorted(found, key=lambda offset: round(float(np.hypot(*offset)), 9))

    def clear(moving, offset, step):
        proposed = {moving.id: outlines[moving.id] + offset}
        if moving.id in partners:
            other = partners[moving.id]
            mirrored = offset * (-1, 1) @ editing._rotation(other.layout.rotation - piece.layout.rotation).T
            proposed[other.id] = outlines[other.id] + mirrored
        return all(_apart(outline, proposed.get(pid, old), step * .45)
                   for moved_id, outline in proposed.items() for pid, old in outlines.items() if pid != moved_id)

    for step in (gap, gap / 2, gap / 4):
        for moving, still in sides:
            found = slides(moving, still, step)
            for offset in found if chord is None else found[:1]:
                if clear(moving, offset, step):
                    return moving, offset
    return sides[0][0], slides(*sides[0], gap)[0]


def _new_piece_like(garment, piece, points, outline, lines, notches):
    result = copy.copy(piece)
    number = 2
    names = {p.name for p in garment.pieces}
    while f"{piece.name} {number}" in names:
        number += 1
    result.id, result.name = garment.new_id("piece"), f"{piece.name} {number}"
    result.points, result.outline, result.lines, result.notches = points, outline, lines, notches
    result.layout, result.placement = copy.deepcopy(piece.layout), copy.deepcopy(piece.placement)
    result.interfacing = copy.deepcopy(piece.interfacing)
    result.steam = copy.deepcopy(piece.steam)
    from . import graphics
    graphics.split(garment, piece, result)
    from . import steam
    steam.clip(piece)
    steam.clip(result)
    return result


def _cut_open_one(garment, piece, line, sew, check):
    start_pt, end_pt, chain_1, chain_2 = _split_outline_by_line(piece, line)
    inner = _points(line.edges) - {start_pt, end_pt}
    if any(inner & _points(other.edges) for other in piece.lines if other is not line):
        raise EditError("An internal line crosses or touches the cut")
    if check:
        _check_piece_geometry(garment, piece)

    rev_preview = [_reverse_edge(e, e.id) for e in reversed(line.edges)]
    loop_1 = lines._path(piece, [*chain_1, *rev_preview])
    loop_2 = lines._path(piece, [*chain_2, *line.edges])
    side_1_lines = _line_side_membership(piece, line, loop_1, loop_2)

    cut_inner = [e.end for e in line.edges[:-1]]

    a_inner = [garment.new_id("point") for _ in cut_inner]
    a_pt_map = {start_pt: start_pt, end_pt: end_pt, **dict(zip(cut_inner, a_inner))}
    a_cut_edges = _copy_edges(garment, line.edges, a_pt_map, reverse=True)
    b_pt_map = {pid: garment.new_id("point") for pid in (start_pt, end_pt, *cut_inner)}
    start_pt_b, end_pt_b = b_pt_map[start_pt], b_pt_map[end_pt]
    b_inner = [b_pt_map[p] for p in cut_inner]
    b_cut_edges = _copy_edges(garment, line.edges, b_pt_map)

    from . import stitches
    stitches.cut_spans(garment, piece, line, a_cut_edges, b_cut_edges)

    # Existing marks and seams follow the kept cut boundary, in reversed order.
    edge_map = {old.id: new.id for old, new in zip(line.edges, reversed(a_cut_edges))}
    editing._rewrite_spans(garment, lambda span:
                           [Span(edge_map[span.edge], 1 - span.start, 1 - span.end)]
                           if span.edge in edge_map else [span])
    for notch in piece.notches:
        if notch.edge in edge_map:
            notch.edge, notch.position = edge_map[notch.edge], 1 - notch.position

    chain_2[0].start = end_pt_b
    chain_2[-1].end = start_pt_b

    lines_a, lines_b = [], []
    for other in piece.lines:
        if other.id == line.id:
            continue
        if side_1_lines[other.id]:
            lines_a.append(other)
        else:
            _remap_edges(other.edges, b_pt_map)
            lines_b.append(other)

    outline_a = [*chain_1, *a_cut_edges]
    outline_b = [*chain_2, *b_cut_edges]

    old_points = dict(piece.points)
    old_points.update({new: piece.points[old] for old, new in a_pt_map.items()})
    old_points.update({new: piece.points[old] for old, new in b_pt_map.items()})
    points_a = _collect_points(old_points, [*outline_a, *(e for l in lines_a for e in l.edges)])
    points_b = _collect_points(old_points, [*outline_b, *(e for l in lines_b for e in l.edges)])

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
        seam = Seam(
            garment.new_id("seam"),
            [Span(e.id, 0.0, 1.0) for e in a_cut_edges],
            [Span(e.id, 1.0, 0.0) for e in reversed(b_cut_edges)],
            fold=copy.deepcopy(line.fold),
        )
        garment.seams.append(seam)

    cut_map = ((*a_inner, *(e.id for e in a_cut_edges)),
               (start_pt_b, end_pt_b, *b_inner, *(e.id for e in b_cut_edges)))
    moved_ids = (set(points_b) | {e.id for e in outline_b} | {l.id for l in lines_b}
                 | {e.id for l in lines_b for e in l.edges} | {n.id for n in notches_b}
                 | {x.id for x in new_piece.buttons + new_piece.buttonholes + new_piece.hardware})
    return new_piece, cut_map, moved_ids


def _cut_closed_one(garment, piece, line, sew, check):
    if line.hole:
        raise EditError("Cannot cut along an existing hole")
    cut_poly = lines._path(piece, line.edges)
    if check:
        _check_piece_geometry(garment, piece)

    inner_lines, outer_lines = [], []
    for other in piece.lines:
        if other.id == line.id:
            continue
        opoly = lines._path(piece, other.edges)
        if check and polylines.collide(cut_poly, opoly):
            what = "A hole" if other.hole else "An internal line"
            raise EditError(f"{what} crosses or touches the cut")
        if other.hole and polylines.contains(opoly, cut_poly[:1])[0]:
            raise EditError("The closed line lies inside an existing hole")
        test_pts = opoly if other.closed else 0.5 * (opoly[:-1] + opoly[1:])
        inside = polylines.contains(cut_poly, test_pts)
        if inside.all():
            inner_lines.append(other)
        elif not inside.any():
            outer_lines.append(other)
        else:
            raise EditError("An internal line crosses the cut")

    fold = line.fold
    line.hole = True
    line.fold = Fold()

    orig_pts = [e.start for e in line.edges]
    new_pt_ids = [garment.new_id("point") for _ in orig_pts]
    pt_map = dict(zip(orig_pts, new_pt_ids))
    points_b = {new_id: piece.points[old_id] for old_id, new_id in pt_map.items()}
    outline_b = _copy_edges(garment, line.edges, pt_map)
    moved_pt_ids = _points(e for other in inner_lines for e in other.edges)
    points_b.update({pid: piece.points[pid] for pid in moved_pt_ids})

    piece.lines = [line, *outer_lines]
    piece.points = _collect_points(piece.points, piece_edges(piece))

    inner_edge_ids = {e.id for l in inner_lines for e in l.edges}
    notches_b = [n for n in piece.notches if n.edge in inner_edge_ids]
    piece.notches = [n for n in piece.notches if n.edge not in inner_edge_ids]

    new_piece = _new_piece_like(garment, piece, points_b, outline_b, inner_lines, notches_b)
    garment.pieces.append(new_piece)
    from . import stitches
    stitches.closed_cut_spans(garment, piece, line, new_piece)

    if sew:
        seam = Seam(
            garment.new_id("seam"),
            [Span(e.id, 0.0, 1.0) for e in line.edges],
            [Span(e.id, 0.0, 1.0) for e in outline_b],
            fold=copy.deepcopy(fold),
        )
        garment.seams.append(seam)

    cut_map = ((), (*new_pt_ids, *(e.id for e in outline_b)))
    moved_ids = (moved_pt_ids | {l.id for l in inner_lines} | inner_edge_ids | {n.id for n in notches_b}
                 | {x.id for x in new_piece.buttons + new_piece.buttonholes + new_piece.hardware})
    return new_piece, cut_map, moved_ids


def _pair_cut_pieces(garment, pair, piece, new_piece, partner, p_new, cut_map, p_cut_map, moved_ids):
    """Update the existing Pair and add a new Pair for the cut-off pieces."""
    old_ids = editing._partner_ids(pair, piece)
    new_a_ids, new_b_ids = cut_map
    p_new_a_ids, p_new_b_ids = p_cut_map

    for own_id, other_id in zip(new_a_ids, p_new_a_ids):
        editing._match(pair, piece, own_id, other_id)

    matches = {own: old_ids[own] for own in moved_ids if own in old_ids}
    matches.update(zip(new_b_ids, p_new_b_ids))
    a_id, b_id = new_piece.id, p_new.id
    if piece.id != pair.a:
        matches = {b: a for a, b in matches.items()}
        a_id, b_id = b_id, a_id
    editing._forget_missing_matches(garment, pair)
    garment.pairs.append(Pair(garment.new_id("pair"), a_id, b_id, pair.shape, pair.placement, matches))



JOIN_TOLERANCE = 0.0001  # m


def _join_run(garment, spans):
    from . import sewing
    if not spans:
        raise EditError("A join needs two seam sides")
    owners = garment.edge_owners()
    if any(s.edge not in owners for s in spans):
        raise EditError("The join seam uses a missing edge")
    piece = owners[spans[0].edge][0]
    if any(owners[s.edge][0] is not piece or s.edge not in {e.id for e in piece.outline} for s in spans):
        raise EditError("Each join side must use the outline of one piece")
    if any({s.start, s.end} != {0.0, 1.0} for s in spans):
        raise EditError("Each join side must use whole outline edges")
    if sewing.side_path(garment, spans) is None or len({s.edge for s in spans}) != len(spans):
        raise EditError("Each join side must be one unbroken run of outline edges")
    if len(spans) == len(piece.outline):
        raise EditError("Joining a closed outline would close a ring of cloth")
    edges = [owners[s.edge][1] if s.start == 0 else _reverse_edge(owners[s.edge][1], s.edge) for s in spans]
    return piece, edges


def _join_path(piece, edges):
    shape = [edge_curve(piece, e) for e in edges]
    sizes = np.array([curves.length(c) for c in shape])
    if sizes.min() <= MIN_LENGTH:
        raise EditError("A joined edge is too short")
    return shape, np.r_[0.0, np.cumsum(sizes)] / sizes.sum(), float(sizes.sum())


def _join_part(shape, stops, low, high):
    mid = (low + high) / 2
    i = min(int(np.searchsorted(stops, mid, side="right")) - 1, len(shape) - 1)
    fractions = np.clip((np.array([low, high]) - stops[i]) / (stops[i + 1] - stops[i]), 0, 1)
    return curves.subcurve(shape[i], *curves.fraction_to_t(shape[i], fractions))


def _join_remaining(piece, edges):
    removed = {e.id for e in edges}
    start = next(i for i, e in enumerate(piece.outline)
                 if e.id not in removed and piece.outline[i - 1].id in removed)
    return [e for e in piece.outline[start:] + piece.outline[:start] if e.id not in removed]


def _join_span_map(spans, stops, target, target_stops, span):
    index = next(i for i, s in enumerate(spans) if s.edge == span.edge)
    side = spans[index]
    def along(f):
        return stops[index] + (f if side.start == 0 else 1 - f) * (stops[index + 1] - stops[index])
    start, end = along(span.start), along(span.end)
    low, high = sorted((start, end))
    result = []
    for i, edge in enumerate(target):
        a, b = max(low, target_stops[i]), min(high, target_stops[i + 1])
        if b - a > 1e-12:
            a, b = (np.array([a, b]) - target_stops[i]) / (target_stops[i + 1] - target_stops[i])
            result.append(Span(edge.id, float(a), float(b)))
    if start > end:
        result = [Span(s.edge, s.end, s.start) for s in reversed(result)]
    return result


def _join_corner(garment, piece, pid, redirects, pinned):
    """Remove an outline split only when one curve reproduces both halves."""
    from .symmetry import _curve_gap
    before = next(e for e in piece.outline if e.end == pid)
    after = next(e for e in piece.outline if e.start == pid)
    # An edge pin holds the whole edge. Keep the corner that limits its reach.
    if before is after or len(piece.outline) <= 2 or before.id in pinned or after.id in pinned:
        return
    from .seam_allowance import amount
    if amount(piece, before) != amount(piece, after) or before.pucker != after.pucker:
        return
    a, b = edge_curve(piece, before), edge_curve(piece, after)
    length_a, length_b = curves.length(a), curves.length(b)
    fraction = length_a / (length_a + length_b)
    candidate = editing._join(a, b, fraction)
    chord = np.array([a[0], b[-1]])
    straight = (abs(length_a + length_b - np.linalg.norm(chord[1] - chord[0])) <= 1e-10
                and np.max(polylines.point_segment_distance(np.concatenate([a, b]), *chord)) <= 1e-10)
    if straight:
        candidate = np.array([a[0], b[-1]])
        t = fraction
    elif not curves.is_line(a) and not curves.is_line(b):
        left, right = np.linalg.norm(a[-1] - a[-2]), np.linalg.norm(b[1] - b[0])
        t = left / (left + right) if left + right > 1e-15 else fraction
    else:
        return
    parts = curves.split(candidate, t)
    if not straight and max(_curve_gap(a, parts[0]), _curve_gap(b, parts[1])) > 1e-9:
        return
    before.end = after.end
    editing._set_handles(before, candidate)
    piece.outline.remove(after)
    both = {before.id, after.id}
    def moved(edge, f):
        return f * fraction if edge == before.id else fraction + f * (1 - fraction)
    editing._rewrite_spans(garment, lambda s: [Span(before.id, moved(s.edge, s.start), moved(s.edge, s.end))]
                           if s.edge in both else [s])
    for notch in piece.notches:
        if notch.edge in both:
            notch.position, notch.edge = moved(notch.edge, notch.position), before.id
    redirects[after.id] = before.id


def _join_graphics(first, second):
    """Merge matching copies in order, preserving each piece's layer order."""
    def same(a, b):
        return (a.image == b.image and a.width == b.width and a.height == b.height
                and np.linalg.norm(np.subtract(a.position, b.position)) <= 1e-10
                and abs(math.remainder(a.rotation - b.rotation, math.tau)) <= 1e-10)
    # Longest common subsequence keeps independently reordered layers intact.
    counts = np.zeros((len(first) + 1, len(second) + 1), int)
    for i in range(len(first) - 1, -1, -1):
        for j in range(len(second) - 1, -1, -1):
            counts[i, j] = 1 + counts[i + 1, j + 1] if same(first[i], second[j]) else max(counts[i + 1, j], counts[i, j + 1])
    result, i, j = [], 0, 0
    while i < len(first) and j < len(second):
        if same(first[i], second[j]):
            result.append(first[i])
            i += 1
            j += 1
        elif (counts[i + 1, j] > counts[i, j + 1]
              or (counts[i + 1, j] == counts[i, j + 1]
                  and int(first[i].id.split("-")[-1]) < int(second[j].id.split("-")[-1]))):
            result.append(first[i])
            i += 1
        else:
            result.append(second[j])
            j += 1
    return result + first[i:] + second[j:]


def _join_one(garment, seam, keep_line, pinned):
    from . import graphics, mirroring, pins, stitches, symmetry
    if seam.zipper is not None:
        raise EditError("Turn the zipper into a plain seam before joining pieces")
    if not seam.enabled:
        raise EditError("Enable the seam before joining pieces")
    a, run_a = _join_run(garment, seam.a)
    b, run_b = _join_run(garment, seam.b)
    if a is b:
        raise EditError("Both join sides are on the same piece; joining would close a ring of cloth")
    for piece in (a, b):
        symmetry.require_asymmetric(piece)
        _check_piece_geometry(garment, piece)
    shape_a, stops_a, length_a = _join_path(a, run_a)
    shape_b, stops_b, length_b = _join_path(b, run_b)
    difference = abs(length_a - length_b)
    if difference > JOIN_TOLERANCE + 1e-12:
        raise EditError(f"Join edge lengths differ by {difference * 1000:.3f} mm (limit 0.1 mm)")
    u, v = shape_a[-1][-1] - shape_a[0][0], shape_b[-1][-1] - shape_b[0][0]
    if min(np.linalg.norm(u), np.linalg.norm(v)) <= MIN_LENGTH:
        raise EditError("The join ends meet; joining would close a ring of cloth")
    angle = math.atan2(u[1], u[0]) - math.atan2(v[1], v[0])
    rot = editing._rotation(angle)
    offset = (shape_a[0][0] + shape_a[-1][-1] - rot @ (shape_b[0][0] + shape_b[-1][-1])) / 2
    moved = [c @ rot.T + offset for c in shape_b]
    stops = sorted(set([*stops_a, *stops_b]))
    gap = 0.0
    for low, high in zip(stops, stops[1:]):
        if high - low > 1e-12:
            first = _join_part(shape_a, stops_a, low, high)
            second = _join_part(moved, stops_b, low, high)
            if all(np.max(polylines.point_segment_distance(c, c[0], c[-1])) <= 1e-12 for c in (first, second)):
                first, second = first[[0, -1]], second[[0, -1]]
            gap = max(gap, symmetry._curve_gap(first, second))
    if gap > JOIN_TOLERANCE + 1e-12:
        raise EditError(f"Join edge shapes differ by {gap * 1000:.3f} mm after turning and moving (limit 0.1 mm)")

    messages = []
    if (a.fabric or garment.default_fabric) != (b.fabric or garment.default_fabric):
        messages.append(f"Fabrics differ; kept {a.name}'s fabric")
    if (a.shrink_warp, a.shrink_weft, a.interfacing) != (b.shrink_warp, b.shrink_weft, b.interfacing):
        messages.append(f"Piece treatments differ; kept {a.name}'s shrinkage and interfacing")
    if (a.layer, a.pressure) != (b.layer, b.pressure):
        messages.append(f"Layers or pressures differ; kept {a.name}'s layer and pressure")
    if abs(math.remainder(a.grain - b.grain - angle, math.pi)) > 1e-8:
        messages.append(f"Grains differ after turning; kept {a.name}'s grain")
    if (a.particle_distance or garment.particle_distance) != (b.particle_distance or garment.particle_distance):
        messages.append(f"Particle distances differ; kept {a.name}'s particle distance")
    old_a, old_b = copy.deepcopy(seam.a), copy.deepcopy(seam.b)
    removed = {s.edge for s in old_a + old_b}
    if not keep_line and removed & pinned:
        raise EditError("An edge on this seam is pinned. Turn on Keep join line or remove the pin first")
    if not keep_line and any(s.edge in removed for other in garment.seams if other.id != seam.id for s in other.a + other.b):
        raise EditError("Another seam uses the joined edge; turn on Keep join line first")

    b.points = {pid: editing._vec(rot @ pos + offset) for pid, pos in b.points.items()}
    for edge in piece_edges(b):
        if edge.start_handle is not None:
            edge.start_handle, edge.end_handle = editing._vec(rot @ edge.start_handle), editing._vec(rot @ edge.end_handle)
    placed = any(p.print_x or p.print_y or p.print_angle for p in (a, b))
    graphics.reframe(b, -rot.T @ offset, -angle)
    if placed:
        turn = a.grain + a.print_angle - (b.grain + b.print_angle + angle)
        shift = math.hypot(a.print_x - b.print_x, a.print_y - b.print_y)
        if (shift > 1e-9 * cloth_scale.pattern_unit(garment.pieces)
                or abs(math.remainder(turn, math.tau)) > 1e-8):
            messages.append(f"Print placements differ after joining. Kept {a.name}'s print placement")
    from . import steam
    steam.join(a, b)
    rest_a, rest_b = _join_remaining(a, run_a), _join_remaining(b, run_b)
    a_on_left = (_path_signed_area(a, a.outline) > 0) == (seam.a[0].start == 0)  # along the joined edge
    ends = [shape_a[0][0], shape_a[-1][-1]]
    path_a = lines._path(a, rest_a)
    # Snap only the shared endpoints, never the rest of the moving cloth.
    ends_b = [run_b[0].start, run_b[-1].end]
    for pid, pos in zip(ends_b, ends):
        b.points[pid] = editing._vec(pos)
    path_b = lines._path(b, rest_b)
    loop_a = lines._path(a, a.outline)
    loop_b = lines._path(b, b.outline)
    tests_a, tests_b = (path_a[:-1] + path_a[1:]) / 2, (path_b[:-1] + path_b[1:]) / 2
    if (polylines.collide(path_a, path_b, MIN_LENGTH, ends)
            or (polylines.contains(loop_b, tests_a) & (polylines.distance_to_segments(tests_a, loop_b[:-1], loop_b[1:]) > MIN_LENGTH)).any()
            or (polylines.contains(loop_a, tests_b) & (polylines.distance_to_segments(tests_b, loop_a[:-1], loop_a[1:]) > MIN_LENGTH)).any()):
        raise EditError("The pieces would overlap or touch away from the joined edge")

    redirects, created = {}, []
    a_ends = run_a[0].start, run_a[-1].end
    canonical = [copy.copy(e) for e in run_a]
    # Retain join points used by internal lines and area pins.
    needed = _points(e for line in b.lines for e in line.edges)
    needed.update(key for pin in b.pins if pin.area for key in pin.area.frame)
    for i, edge in enumerate(run_b[:-1]):
        f = stops_b[i + 1]
        if edge.end not in needed:
            # Only the uncovered parts of the retained side inherit the other side's folds.
            if not keep_line or seam.pucker or edge.pucker == run_b[i + 1].pucker:
                continue
            if run_a[np.searchsorted(stops_a, f) - 1].pucker:
                continue
        if not keep_line:
            for j, point in enumerate([run_a[0].start] + [e.end for e in run_a]):
                if abs(stops_a[j] - f) <= 1e-9:
                    redirects[edge.end] = point
                    break
            continue
        _, current, _ = _join_path(a, canonical)
        j = min(int(np.searchsorted(current, f, side="right")) - 1, len(canonical) - 1)
        local = (f - current[j]) / (current[j + 1] - current[j])
        target = canonical[j]
        if local <= 1e-9:
            pid = target.start
        elif local >= 1 - 1e-9:
            pid = target.end
        else:
            curve = edge_curve(a, target)
            left, right = curves.split(curve, float(curves.fraction_to_t(curve, local)))
            pid, eid = garment.new_id("point"), garment.new_id("edge")
            a.points[pid] = editing._vec(right[0])
            added = Edge(eid, pid, target.end, pucker=target.pucker)
            target.end = pid
            editing._set_handles(target, left)
            editing._set_handles(added, right)
            canonical.insert(j + 1, added)
            created.extend((pid, eid))
        redirects[edge.end] = pid
    canonical_stops = _join_path(a, canonical)[1]
    redirects.update({run_b[0].start: a_ends[0], run_b[-1].end: a_ends[1]})
    _remap_edges([*rest_b, *(e for line in b.lines for e in line.edges)], redirects)
    if rest_a[-1].end == rest_b[0].start:
        outline_b = rest_b
    else:
        mirroring._reverse_path(garment, b, rest_b)
        outline_b = rest_b
    a.points.update(b.points)
    # Keep the moving cloth's real allowance when the piece defaults differ.
    if a.seam_allowance != b.seam_allowance:
        for edge in outline_b:
            if edge.seam_allowance is None:
                edge.seam_allowance = b.seam_allowance
    a.outline = rest_a + outline_b
    a.lines += b.lines
    a.notches += b.notches
    a.graphics = _join_graphics(a.graphics, b.graphics)
    a.hardware += b.hardware
    a.buttons += b.buttons
    a.buttonholes += b.buttonholes
    a.pins += b.pins
    a.tack_points += b.tack_points
    garment.seams[:] = [s for s in garment.seams if s.id != seam.id]
    if keep_line:
        from .document import InternalLine
        for i, edge in enumerate(canonical):
            edge.seam_allowance = None
            middle = (canonical_stops[i] + canonical_stops[i + 1]) / 2
            other = run_b[np.searchsorted(stops_b, middle) - 1]
            edge.pucker = seam.pucker or edge.pucker or other.pucker
        line = InternalLine(garment.new_id("line"), canonical, fold=copy.deepcopy(seam.fold))
        a.lines.append(line)
        created.append(line.id)
    dropped_notches = sum(n.edge in removed for n in a.notches) if not keep_line else 0
    dropped_spans = sum(s.edge in removed for item in garment.attachments for s in item.spans) if not keep_line else 0
    dropped_thread = sum(s.edge in removed for item in garment.stitches for s in item.spans) if not keep_line else 0
    dropped_elastic = sum(s.edge in removed for item in garment.elastics for s in item.spans) if not keep_line else 0
    dropped_trim = sum(s.edge in removed for item in garment.trims for s in item.spans) if not keep_line else 0
    def rewrite(span):
        if span.edge not in removed:
            return [span]
        if not keep_line:
            return []
        ours = span.edge in {s.edge for s in old_a}
        return _join_span_map(old_a if ours else old_b, stops_a if ours else stops_b,
                              canonical, canonical_stops, span)
    for pin in a.pins:
        if pin.path in removed:
            spans = rewrite(Span(pin.path))
            if len(spans) != 1 or abs(spans[0].end - spans[0].start) < 1 - 1e-9:
                raise EditError("The join would change how much cloth is pinned. Match the edge splits or remove the pin first")
            pin.path = spans[0].edge
    for notch in a.notches:
        if keep_line and notch.edge in removed:
            spans, stops = (old_a, stops_a) if notch.edge in {s.edge for s in old_a} else (old_b, stops_b)
            i = next(i for i, span in enumerate(spans) if span.edge == notch.edge)
            f = notch.position if spans[i].start == 0 else 1 - notch.position
            along = stops[i] + f * (stops[i + 1] - stops[i])
            j = min(int(np.searchsorted(canonical_stops, along, side="right")) - 1, len(canonical) - 1)
            notch.edge = canonical[j].id
            notch.position = float(np.clip((along - canonical_stops[j]) / (canonical_stops[j + 1] - canonical_stops[j]), 0, 1))
    a.notches[:] = [n for n in a.notches if keep_line or n.edge not in removed]
    thread = garment.stitches
    if keep_line:  # each side's rows stay on their own cloth
        garment.stitches = []
    editing._rewrite_spans(garment, rewrite)
    if keep_line:
        garment.stitches = thread
        stitches.join_spans(garment, {s.edge for s in old_a}, rewrite, a_on_left)
        stitches.join_spans(garment, {s.edge for s in old_b}, rewrite, not a_on_left)
    if dropped_trim:
        messages.append("Removed piping or binding along the joined edge")
    if dropped_thread:
        messages.append("Dropped the topstitching along the joined edge")
    if dropped_elastic:
        messages.append("Removed elastic along the joined edge")
    if dropped_notches or dropped_spans:
        notches = "notch" if dropped_notches == 1 else "notches"
        spans = "attachment span" if dropped_spans == 1 else "attachment spans"
        messages.append(f"Dropped {dropped_notches} {notches} and {dropped_spans} {spans} on the joined edge")
    if a.id not in pinned and b.id not in pinned:
        for pid in a_ends:
            _join_corner(garment, a, pid, redirects, pinned)
    a.points = _collect_points(a.points, piece_edges(a))
    # Grade each area from its own side. Reframing on the combined outline
    # would let changes to the other panel stretch the pin across the join.
    ids = {pid: pid for pid in a.points}
    ids.update((pid, dest) for pid, dest in redirects.items() if dest in a.points)
    splits = {e.end: a_ends for e in run_a[:-1]}
    splits.update((e.end, a_ends[::-1]) for e in run_b[:-1])
    for pin in a.pins:
        if pin.area:
            pin.area.frame = pins._remap_frame(pin.area.frame, ids, splits)
    garment.pieces.remove(b)
    return dict(pieces=[a.id], messages=messages,
                moves=[(a.id, b.id, rot, offset, shape_a, shape_b)], redirects=redirects, created=created)


def join(garment, seam_id, keep_line=False):
    """Join whole outline runs, keeping seam side a's piece and its settings.

    Returns kept piece IDs, messages and local frame moves for carrying a drape.
    Shape-linked pairs require the matching join and are joined together.
    """
    def run(g, check):
        seam = next((s for s in g.seams if s.id == seam_id), None)
        if seam is None:
            raise EditError(f"Unknown seam {seam_id}")
        if not seam.enabled:
            raise EditError("Enable the seam before joining pieces")
        a, _ = _join_run(g, seam.a)
        b, _ = _join_run(g, seam.b)
        if a is b:
            raise EditError("Both join sides are on the same piece; joining would close a ring of cloth")
        pinned = {pin.path for piece in g.pieces for pin in piece.pins if pin.path}
        # Keep the two corners that locate the old boundary in every size.
        pinned.update(p.id for p in g.pieces if any(pin.area for pin in p.pins))
        links = linked_partner(g, a), linked_partner(g, b)
        if any(links):
            if not all(links) or links[0][0] is links[1][0]:
                raise EditError("Both mirrored joins need matching seams; turn off the shape links first")
            pair_a, pa = links[0]
            pair_b, pb = links[1]
            ids_a, ids_b = editing._partner_ids(pair_a, a), editing._partner_ids(pair_b, b)
            expected_a = [Span(ids_a[s.edge], s.start, s.end) for s in seam.a]
            expected_b = [Span(ids_b[s.edge], s.start, s.end) for s in seam.b]
            def same_join(other):
                for x, y in ((other.a, other.b), (other.b, other.a)):
                    if x == expected_a and y == expected_b:
                        return True
                    if ([Span(s.edge, s.end, s.start) for s in reversed(x)] == expected_a
                            and [Span(s.edge, s.end, s.start) for s in reversed(y)] == expected_b):
                        return True
                return False
            partner = next((s for s in g.seams if s.id != seam.id and same_join(s)), None)
            if partner is None:
                raise EditError("Both mirrored joins need matching seams; turn off the shape links first")
            partner = copy.copy(partner)
            partner.a, partner.b = expected_a, expected_b
            matches = {**ids_a, **ids_b}
            # Linked outlines need matching corners even when only one is pinned.
            for x, y in (*matches.items(), (a.id, pa.id), (b.id, pb.id)):
                if x in pinned or y in pinned:
                    pinned.update((x, y))
            first = _join_one(g, seam, keep_line, pinned)
            second = _join_one(g, partner, keep_line, pinned)
            def redirected(ids, value):
                while value in ids:
                    value = ids[value]
                return value
            matches = {redirected(first['redirects'], x): redirected(second['redirects'], y) for x, y in matches.items()}
            matches.update(zip(first['created'], second['created']))
            from .document import _part_kinds
            own_parts = set().union(*_part_kinds(a).values())
            other_parts = set().union(*_part_kinds(pa).values())
            matches = {x: y for x, y in matches.items() if x in own_parts and y in other_parts}
            pair_a.match = matches if pair_a.a == a.id else {y: x for x, y in matches.items()}
            g.pairs.remove(pair_b)
            first['pieces'] += second['pieces']
            first['messages'] += second['messages']
            first['moves'] += second['moves']
            return first
        result = _join_one(g, seam, keep_line, pinned)
        # Unlinked pair records follow deletion, as in Delete Pieces.
        if any(b.id in (p.a, p.b) for p in g.pairs):
            result['messages'].append("Removed the deleted piece's unlinked mirror pair")
        g.pairs[:] = [p for p in g.pairs if b.id not in (p.a, p.b)]
        return result
    return _apply(garment, run)


def spread(garment, line_id, start, end):
    """Open a slash by start/end gaps in meters, moving the smaller side rigidly."""
    start = _size(start, "start", True)
    end = _size(end, "end", True)
    if start == 0.0 and end == 0.0:
        raise EditError("At least one spread distance must be positive")

    def run(g, check):
        piece, line = _find_line(g, line_id)
        from .symmetry import require_asymmetric
        require_asymmetric(piece)
        move_part_1 = _choose_spread_side(piece, line)
        def change(target, ids, mirror):
            target_line = next(l for l in target.lines if l.id == (ids[line_id] if mirror else line_id))
            return None, _spread_one(g, target, target_line, start, end, move_part_1, check)
        return _linked_edit(g, piece, change)

    return _apply(garment, run)


def _choose_spread_side(piece, line):
    """Return True if part_1 (chain_1 side) is the smaller half that moves."""
    start_pt, end_pt, chain_1, chain_2 = _split_outline_by_line(piece, line)
    rev_cut = [_reverse_edge(e, e.id) for e in reversed(line.edges)]
    area_1 = abs(_path_signed_area(piece, [*chain_1, *rev_cut]))
    area_2 = abs(_path_signed_area(piece, [*chain_2, *line.edges]))
    loop_1 = lines._path(piece, [*chain_1, *rev_cut])
    loop_2 = lines._path(piece, [*chain_2, *line.edges])
    for other in piece.lines:
        if other.id != line.id and other.hole:
            hpoly = lines._path(piece, other.edges)
            if polylines.contains(loop_1, hpoly[:1])[0]:
                area_1 -= abs(_path_signed_area(piece, other.edges))
            elif polylines.contains(loop_2, hpoly[:1])[0]:
                area_2 -= abs(_path_signed_area(piece, other.edges))
    return area_1 <= area_2


def _insert_gap_in_seams(garment, before_edge_id, after_edge_id, gap_edge_id):
    """Extend sewn or held lines across a newly opened outline corner."""
    targets = [(s, side) for s in garment.seams for side in ("a", "b")]
    targets += [(a, "spans") for a in garment.attachments]
    targets += [(s, "spans") for s in garment.stitches]
    targets += [(s, "spans") for s in garment.elastics]
    targets += [(s, "spans") for s in garment.trims]
    for item, side in targets:
        old = getattr(item, side)
        if len(old) < 2:
            continue

        def bridge(prev, span):
            if (prev.edge == before_edge_id and abs(prev.end - 1.0) <= 1e-9
                    and span.edge == after_edge_id and abs(span.start) <= 1e-9):
                return [Span(gap_edge_id)]
            if (prev.edge == after_edge_id and abs(prev.end) <= 1e-9
                    and span.edge == before_edge_id and abs(span.start - 1.0) <= 1e-9):
                return [Span(gap_edge_id, 1.0, 0.0)]
            return []

        updated = [old[0]]
        for prev, span in zip(old, old[1:]):
            updated.extend(bridge(prev, span))
            updated.append(span)
        if side == "spans":
            updated.extend(bridge(old[-1], old[0]))
        setattr(item, side, updated)


def _spread_one(garment, piece, line, start, end, move_part_1, check, *, bridge=True, keep_line=False):
    start_pt, end_pt, chain_1, chain_2 = _split_outline_by_line(piece, line)
    if check:
        _check_piece_geometry(garment, piece)

    rev_cut = [_reverse_edge(e, e.id) for e in reversed(line.edges)]
    loop_1 = lines._path(piece, [*chain_1, *rev_cut])
    loop_2 = lines._path(piece, [*chain_2, *line.edges])
    side_1_lines = _line_side_membership(piece, line, loop_1, loop_2)

    a_coord = np.array(piece.points[start_pt], dtype=float)
    b_coord = np.array(piece.points[end_pt], dtype=float)
    chord = b_coord - a_coord
    chord_len = float(np.hypot(*chord))
    if chord_len <= MIN_LENGTH:
        raise EditError("The slash line ends are too close together")
    u = chord / chord_len

    area = _path_signed_area(piece, piece.outline)
    winding = 1.0 if area > 0.0 else -1.0
    side_sign = -winding if move_part_1 else winding
    normal = np.array([-side_sign * u[1], side_sign * u[0]])

    sin_half = (end - start) / (2.0 * chord_len)
    if abs(sin_half) >= 1.0 - 1e-9:
        raise EditError("The spread difference is too large for this line")
    half_angle = math.asin(sin_half)
    cos_half = math.cos(half_angle)
    gap_dir = -sin_half * u + cos_half * normal
    a_moved = a_coord + start * gap_dir
    b_moved = b_coord + end * gap_dir

    s_dir = float(u[0] * normal[1] - u[1] * normal[0])
    rot_angle = s_dir * 2.0 * half_angle
    rot = editing._rotation(rot_angle)

    def move_pt(pt):
        return a_moved + rot @ (np.asarray(pt, dtype=float) - a_coord)

    if check:
        still_loop = loop_2 if move_part_1 else loop_1
        moving_loop = loop_1 if move_part_1 else loop_2
        moved_loop = (moving_loop - a_coord) @ rot.T + a_moved
        pivots = []
        if start == 0.0:
            pivots.append(a_coord)
        if end == 0.0:
            pivots.append(b_coord)
        if polylines.collide(still_loop, moved_loop, allowed_points=pivots):
            raise EditError("Opening this line would overlap cloth")
        still_test = _non_pivot_sample(still_loop, pivots)
        moved_test = _non_pivot_sample(moved_loop, pivots)
        if (still_test is not None and polylines.contains(moved_loop, [still_test])[0]) or (
            moved_test is not None and polylines.contains(still_loop, [moved_test])[0]
        ):
            raise EditError("Opening this line would overlap cloth")

    from . import buttons
    moving_loop = loop_1 if move_part_1 else loop_2
    for item in buttons.anchors(piece):
        if polylines.contains(moving_loop, [item.position])[0]:
            item.position = editing._vec(move_pt(item.position))
            if hasattr(item, 'rotation'):
                item.rotation = math.remainder(item.rotation + rot_angle, math.tau if item in piece.hardware else math.pi)

    moving_chain = chain_1 if move_part_1 else chain_2
    moving_lines = [other for other in piece.lines if other.id != line.id
                    and side_1_lines[other.id] == move_part_1]
    moving_edges = [*moving_chain, *(e for other in moving_lines for e in other.edges)]
    for pid in _points(moving_edges) - {start_pt, end_pt}:
        piece.points[pid] = editing._vec(move_pt(piece.points[pid]))
    for edge in moving_edges:
        if edge.start_handle is not None:
            edge.start_handle = editing._vec(rot @ edge.start_handle)
            edge.end_handle = editing._vec(rot @ edge.end_handle)

    created, remap = [], {}
    for pid, gap, position in ((start_pt, start, a_moved), (end_pt, end, b_moved)):
        if gap > 0:
            remap[pid] = garment.new_id("point")
            piece.points[remap[pid]] = editing._vec(position)
    _remap_edges(moving_edges, remap)
    outline = []
    for before, after, pid in ((chain_1, chain_2, end_pt), (chain_2, chain_1, start_pt)):
        outline.extend(before)
        if pid in remap:
            gap = Edge(garment.new_id("edge"), before[-1].end, after[0].start)
            outline.append(gap)
            created.extend((remap[pid], gap.id))
            if bridge:
                _insert_gap_in_seams(garment, before[-1].id, after[0].id, gap.id)
    piece.outline = outline
    if not keep_line:
        editing._drop_edges(garment, piece, {e.id for e in line.edges})
        piece.lines.remove(line)
    piece.points = _collect_points(piece.points, piece_edges(piece))
    return tuple(created)


def _non_pivot_sample(loop, pivots):
    """Return a midpoint of a segment of `loop` that is away from any pivot."""
    mids = 0.5 * (loop + np.roll(loop, -1, axis=0))
    for mid in mids:
        if all(float(np.hypot(*(mid - p))) > 1e-6 for p in pivots):
            return mid
    return None


def pleat(garment, line_id, depth, kind="knife", flip=False, count=1, spacing=0.0, sew=True,
          close="start"):
    """Insert cloth at a straight outline-to-outline line; return fold IDs and moves.

    Looking from start to end, cloth opens to the right (left with flip).
    Repeats go that way too: spacing is their distance on the finished cloth,
    so pattern pitch is spacing + 2 * depth (knife) or 4 * depth (box).
    Spacing leaves 3 mm beyond the folded width: depth for knife, twice for box.
    Knife folds are mountain then valley. A box has a front central panel;
    flip makes it inverted. All folds are pi radians.

    Existing seams and attachments skip the added cloth. Optional end seams
    close start, end or both. Graphics move with the side holding their center.
    Ends use straight gap edges, including on slanted or curved outlines.
    """
    depth = _size(depth, "depth")
    spacing = _size(spacing, "spacing", True)
    if kind not in ("knife", "box"):
        raise EditError("Pleat kind must be knife or box")
    if not isinstance(flip, bool) or not isinstance(sew, bool):
        raise EditError("Flip and sew must be on or off")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100:
        raise EditError("Pleat count must be a whole number from 1 to 100")
    if count > 1 and spacing <= MIN_LENGTH:
        raise EditError("Spacing must be positive for repeated pleats")
    if close not in ("start", "end", "both"):
        raise EditError("Close must be start, end or both")
    width = depth * (2 if kind == "knife" else 4)
    minimum_spacing = depth * (1 if kind == "knife" else 2) + .003
    if count > 1 and spacing < minimum_spacing - 1e-9:
        raise EditError(f"Use spacing of at least {minimum_spacing * 100:g} cm for this pleat depth")

    def run(g, check):
        from .symmetry import require_asymmetric
        piece, source = _find_line(g, line_id)
        require_asymmetric(piece)
        _straight_pleat_line(piece, source)
        a = np.array(piece.points[source.edges[0].start])
        b = np.array(piece.points[source.edges[-1].end])
        u = (b - a) / np.linalg.norm(b - a)
        normal = np.array([u[1], -u[0]]) * (-1 if flip else 1)
        move_part_1 = (_path_signed_area(piece, piece.outline) > 0) != flip
        result = {"lines": [], "moves": []}
        for i in range(count):
            current = source.id
            if i:
                shift = i * (width + spacing) * normal
                try:
                    specs = [_offset_attachment(piece, p + shift, u)[0] for p in (a, b)]
                    shape = [np.array([spec[2] for spec in specs])]
                    if np.dot(shape[0][1] - shape[0][0], u) <= MIN_LENGTH:
                        raise EditError("The pleat ends meet")
                    lines._check_geometry(g, piece, shape, False, specs)
                    current = lines._insert_line(g, piece, shape, False, specs)
                except EditError as error:
                    raise EditError(f"Pleat {i + 1} leaves the piece or crosses a line: {error}") from error

            def change(target, ids, mirror):
                target_line = next(l for l in target.lines if l.id == (ids[current] if mirror else current))
                folds, created, move = _pleat_one(g, target, target_line, depth, kind, flip,
                                                  sew, close, move_part_1, check)
                result["lines"].extend(folds)
                result["moves"].append(move)
                return None, created
            _linked_edit(g, piece, change)
        return result

    return _apply(garment, run)


def _straight_pleat_line(piece, line):
    _split_outline_by_line(piece, line)
    a = np.array(piece.points[line.edges[0].start])
    b = np.array(piece.points[line.edges[-1].end])
    chord = b - a
    length = float(np.linalg.norm(chord))
    if length <= MIN_LENGTH:
        raise EditError("The pleat line ends are too close together")
    u = chord / length
    for edge in line.edges:
        curve = edge_curve(piece, edge)
        across = (curve - a) @ np.array([u[1], -u[0]])
        if np.abs(across).max() > 1e-9 or np.dot(curve[-1] - curve[0], u) <= MIN_LENGTH:
            raise EditError("Select one straight open line for a pleat")
        if edge.start_handle is not None:
            along = (curve - a) @ u
            if (np.diff(along) < -1e-9).any():
                raise EditError("Select one straight open line for a pleat")
    inner = _points(line.edges) - {line.edges[0].start, line.edges[-1].end}
    if any(inner & _points(other.edges) for other in piece.lines if other is not line):
        raise EditError("An internal line crosses or touches the pleat line")


def _pleat_one(g, piece, line, depth, kind, flip, sew, close, move_part_1, check):
    _straight_pleat_line(piece, line)
    a = np.array(piece.points[line.edges[0].start])
    b = np.array(piece.points[line.edges[-1].end])
    u = (b - a) / np.linalg.norm(b - a)
    winding = np.sign(_path_signed_area(piece, piece.outline))
    side = -winding if move_part_1 else winding
    normal = np.array([-side * u[1], side * u[0]])
    width = depth * (2 if kind == "knife" else 4)
    # Artwork keeps its rectangular frame and its anchor on the same cloth.
    graphics_to_move = []
    if piece.graphics:
        _, _, first, second = _split_outline_by_line(piece, line)
        boundary = [*first, *[_reverse_edge(e, e.id) for e in reversed(line.edges)]] if move_part_1 else [*second, *line.edges]
        loop = lines._path(piece, boundary)
        graphics_to_move = [graphic for graphic in piece.graphics
                            if polylines.contains(loop, [graphic.position])[0]
                            and abs((np.array(graphic.position) - a) @ normal) > 1e-9]
    created = list(_spread_one(g, piece, line, width, width, move_part_1, check,
                               bridge=False, keep_line=True))
    for graphic in graphics_to_move:
        graphic.position = editing._vec(np.array(graphic.position) + width * normal)

    # Split each gap into depth-wide legs, walked in increasing x.
    ends, legs = [], []
    gap_ids = created[1::2]
    for origin in (a, b):
        gap = next(e for e in piece.outline if e.id in gap_ids
                   and min(np.linalg.norm(np.array(piece.points[p]) - origin)
                           for p in (e.start, e.end)) < 1e-9)
        forward = (np.array(piece.points[gap.end]) - piece.points[gap.start]) @ normal > 0
        parts, points, remaining = [gap], [], int(round(width / depth))
        while remaining > 1:
            index = piece.outline.index(gap)
            pid, eid = editing._split_edge(g, piece, piece.outline, index, 1 / remaining)
            created.extend((pid, eid))
            points.append(pid)
            gap = piece.outline[index + 1]
            parts.append(gap)
            remaining -= 1
        boundary = [parts[0].start, *points, parts[-1].end]
        ends.append(boundary if forward else boundary[::-1])
        legs.append([Span(e.id) for e in parts] if forward else
                    [Span(e.id, 1, 0) for e in reversed(parts)])

    positions = (0, 1) if kind == "knife" else (0, 1, 3, 4)
    directions = ("mountain", "valley") if kind == "knife" else (
        ("mountain", "valley", "valley", "mountain") if flip else
        ("valley", "mountain", "mountain", "valley"))
    folds = []
    for x, direction in zip(positions, directions):
        if x == 0:
            fold = line
        else:
            shape = [np.array([piece.points[ends[0][x]], piece.points[ends[1][x]]])]
            fold, _ = lines._make_line(g, piece, shape, False, {0: ends[0][x], 1: ends[1][x]})
            created.extend((fold.edges[0].id, fold.id))
        fold.fold = Fold(math.pi, direction)
        folds.append(fold.id)
    if kind == "knife":
        # Constrain the return to the old front, without authoring another fold.
        shape = [np.array([piece.points[ends[0][-1]], piece.points[ends[1][-1]]])]
        join, _ = lines._make_line(g, piece, shape, False, {0: ends[0][-1], 1: ends[1][-1]})
        created.extend((join.edges[0].id, join.id))
    if sew:
        for index in (0, 1):
            if close != "both" and close != ("start" if index == 0 else "end"):
                continue
            for j in range(0, len(legs[index]), 2):
                first, second = legs[index][j:j + 2]
                g.seams.append(Seam(g.new_id("seam"), [first],
                                    [Span(second.edge, second.end, second.start)]))
    move = dict(piece=piece.id, origin=a, end=b, normal=normal, depth=depth, width=width,
                positions=positions, directions=directions)
    return folds, tuple(created), move


def offset_outline(garment, piece_id, distance):
    """Move every outline edge outward (negative: inward) by `distance` meters."""
    distance = _finite(distance, "distance")
    if distance == 0.0:
        _get_piece(garment, piece_id)
        return

    def run(g, check):
        piece = _get_piece(g, piece_id)
        _offset_outline_one(piece, distance, check)
        editing._mirror_geometry(g, piece)

    return _apply(garment, run)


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


def _offset_outline_one(piece, distance, check):
    edges = piece.outline
    n = len(edges)
    orig = [edge_curve(piece, e) for e in edges]
    old_area = _path_signed_area(piece, edges)
    if abs(old_area) <= MIN_LENGTH * MIN_LENGTH:
        raise EditError("The piece has no area")
    winding = 1.0 if old_area > 0.0 else -1.0

    offsets = [curves.offset_samples(c, distance, winding) for c in orig]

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
                if check and len(interior) >= 2:
                    steps = np.diff(interior, axis=0)
                    mid_tang = tangs[lo_i:hi_i] + tangs[lo_i + 1 : hi_i + 1]
                    if ((steps * mid_tang).sum(axis=1) <= 0.0).any():
                        raise EditError("Offset is too large for a curved edge")
            fitted = curves.fit_cubic(s_pt, e_pt, interior, interior_ts)
            editing._set_handles(edge, fitted)

    if check:
        new_area = _path_signed_area(piece, edges)
        if new_area * old_area <= 0.0 or abs(new_area) <= MIN_LENGTH * MIN_LENGTH:
            raise EditError("Offset makes the piece vanish or turn inside out")


def offset_line(garment, line_id, distance):
    """Copy a line at a distance: open positive is left, closed positive grows.

    A piece ID or outline edge ID instead makes an inward hem at abs(distance).
    Open ends attached to the outline meet it again. Linked copies follow.
    """
    distance = _finite(distance, "distance")
    if abs(distance) <= MIN_LENGTH:
        raise EditError("Offset distance is too small")

    def run(g, check):
        piece = next((p for p in g.pieces if p.id == line_id or any(e.id == line_id for e in p.outline)), None)
        if piece is None:
            piece, source = _find_line(g, line_id)
            edges, closed = source.edges, source.closed
            amount = distance
        else:
            edges, closed, amount = piece.outline, True, -abs(distance)
        shape = [edge_curve(piece, e) for e in edges]
        if closed:
            temporary = copy.deepcopy(piece)
            temporary.outline, temporary.lines, temporary.notches = copy.deepcopy(edges), [], []
            _offset_outline_one(temporary, amount, check)
            shape = [edge_curve(temporary, e) for e in temporary.outline]
        else:
            samples = [curves.offset_samples(c, amount, -1) for c in shape]
            corners = [samples[0][1][0]]
            for i in range(1, len(shape)):
                u, v = samples[i - 1][2][-1], samples[i][2][0]
                corners.append(_miter_corner(shape[i][0], u, np.array([-u[1], u[0]]), v,
                                             np.array([-v[1], v[0]]), amount, MITER_LIMIT))
            corners.append(samples[-1][1][-1])
            outline_points = _points(piece.outline)
            specs = []
            for index, pid, curve_index, t in ((0, edges[0].start, 0, 0),
                                                (-1, edges[-1].end, -1, 1)):
                if pid in outline_points:
                    tangent = curves.tangent(shape[curve_index], t)
                    spec, corners[index] = _offset_attachment(piece, corners[index], tangent)
                    specs.append(spec)
                else:
                    specs.append(("free", None, corners[index]))
            shape = [np.array([corners[i], corners[i + 1]]) if curves.is_line(c) else
                     curves.fit_cubic(corners[i], corners[i + 1], sample[1], sample[0])
                     for i, (c, sample) in enumerate(zip(shape, samples))]
        if closed:
            specs = []
        # This checks both analytic curves and their particle-distance samples.
        lines._check_geometry(g, piece, shape, closed, specs)
        return lines._insert_line(g, piece, shape, closed, specs)

    return _apply(garment, run)


def _offset_attachment(piece, point, tangent):
    extent = np.ptp(np.array(list(piece.points.values())), axis=0).max() * 2
    a, b = point - extent * tangent, point + extent * tangent
    hits = []
    for edge in piece.outline:
        curve = edge_curve(piece, edge)
        path = lines._sample(tuple(map(tuple, curve)))[0]
        for c, d in zip(path, path[1:]):
            hit = _seg_intersect_param(a, b, c, d)
            if hit is None:
                continue
            t = curves.nearest(curve, hit[2])[0]
            for _ in range(8):
                pos, derivative = curves.evaluate(curve, t), curves.derivative(curve, t)
                cross = polylines._cross(derivative, tangent)
                if abs(cross) < 1e-14:
                    break
                t = float(np.clip(t - polylines._cross(pos - point, tangent) / cross, 0, 1))
            pos = curves.evaluate(curve, t)
            fraction = float(curves.t_to_fraction(curve, t))
            pid = edge.start if fraction * curves.length(curve) <= MIN_LENGTH else (
                edge.end if (1 - fraction) * curves.length(curve) <= MIN_LENGTH else None)
            spec = ("point", pid, np.array(piece.points[pid])) if pid else ("edge", (edge.id, fraction), pos)
            hits.append((float(np.linalg.norm(pos - point)), spec))
    if not hits:
        raise EditError("The offset does not meet the outline")
    _, spec = min(hits, key=lambda hit: hit[0])
    return spec, spec[2]


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add_dart', 'add_diamond_dart', 'cut', 'join', 'spread', 'pleat',
                               'offset_outline', 'offset_line'))
