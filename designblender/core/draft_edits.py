# SPDX-License-Identifier: Apache-2.0
"""Drafting edits: round corners, divide edges, extend and trim lines, flip and align.

Each edit keeps marks on the cloth they were on, repeats on shape-linked and
symmetric halves, and leaves the garment untouched if it raises EditError.
"""

import math
from dataclasses import dataclass

import numpy as np

from . import buttons, curves, editing, polylines, shaping, sizes, steam, stitches
from .document import Edge, Span, piece_edges
from .editing import EditError, MIN_LENGTH, _vec, edge_curve
from .seam_allowance import amount

MIN_EDGE = 0.001  # m, kept of an edge between roundings, and the least part of a divided one
CORNER_REACH = 0.0001  # m, a line ending this close to a corner joins it
MAX_PARTS = 100
_SMOOTH = math.radians(1)
_SIDES = (("seams", ("a", "b")), ("attachments", ("spans",)), ("stitches", ("spans",)),
          ("elastics", ("spans",)), ("trims", ("spans",)))

_cross = polylines._cross


# --- Marks on edges that change -----------------------------------------------


def _lengths(piece):
    return {e.id: curves.length(edge_curve(piece, e)) for e in piece_edges(piece)}


def _part(spans, lengths, start, end):
    """The stretch of a side between two fractions of its whole length."""
    sizes_ = [abs(s.end - s.start) * lengths[s.edge] for s in spans]
    total, at, result = sum(sizes_), 0.0, []
    for span, size in zip(spans, sizes_):
        low, high = (min(max((f * total - at) / size, 0.0), 1.0) for f in (start, end))
        if high - low > 1e-9:
            step = span.end - span.start
            result.append(Span(span.edge, span.start + low * step if low else span.start,
                               span.start + high * step if high < 1 else span.end))
        at += size
    return result


def _leave_out(garment, item, sides, edge_id, low, high, lengths):
    """Take a stretch of an edge out of an item, unless nothing else would be left.

    When a seam loses one of its ends, its other side gives up the same share,
    so the rest stays sewn to the same cloth.
    """
    for side in sides:
        spans = getattr(item, side)
        kept, removed, at = [], [], 0.0
        for span in spans:
            size = abs(span.end - span.start) * lengths[span.edge]
            a, b = sorted((span.start, span.end))
            if span.edge != edge_id or min(b, high) - max(a, low) <= 1e-9:
                kept.append(span)
            else:
                parts = [(a, min(b, low)), (max(a, high), b)]
                parts = [Span(edge_id, x, y) for x, y in parts if y - x > 1e-9]
                ends = [(max(a, low) - a) / (b - a), (min(b, high) - a) / (b - a)]
                if span.start > span.end:
                    parts = [Span(p.edge, p.end, p.start) for p in reversed(parts)]
                    ends = [1 - ends[1], 1 - ends[0]]
                kept += parts
                removed.append((at + ends[0] * size, at + ends[1] * size))
            at += size
        if not removed or not kept:
            continue
        setattr(item, side, kept)
        if len(sides) == 2 and len(removed) == 1:
            (first, last), other = removed[0], sides[1 - sides.index(side)]
            share = ((last / at, 1.0) if first <= 1e-9 * at else
                     (0.0, first / at) if last >= (1 - 1e-9) * at else None)
            if share:
                setattr(item, other, _part(getattr(item, other), lengths, *share))


def _move_marks(garment, piece, table):
    """Carry spans and notches over to new edges.

    `table` maps an old edge ID to rows (low, high, new edge, new low, new high).
    """
    lengths = _lengths(piece)

    def rewrite(span):
        if span.edge not in table:
            return [span]
        a, b = sorted((span.start, span.end))
        parts = []
        for low, high, edge, new_low, new_high in table[span.edge]:
            x, y = max(a, low), min(b, high)
            if y - x > 1e-9:
                scale = (new_high - new_low) / (high - low)
                x = new_low + (x - low) * scale if x > low else new_low
                y = new_low + (y - low) * scale if y < high else new_high
                parts.append(Span(edge, x, y))
        # A sliver too short to mesh stays out.
        long = [p for p in parts if (p.end - p.start) * lengths[p.edge] > 2 * MIN_LENGTH]
        parts = long or parts
        if span.start > span.end:
            parts = [Span(p.edge, p.end, p.start) for p in reversed(parts)]
        return parts

    editing._rewrite_spans(garment, rewrite)
    for notch in piece.notches:
        for low, high, edge, new_low, new_high in table.get(notch.edge, ()):
            if notch.position <= high:
                notch.edge = edge
                notch.position = new_low + (notch.position - low) * (new_high - new_low) / (high - low)
                break


def _images(garment, piece, item_id):
    """The same part on the piece itself, its symmetric half and its linked partner."""
    result = {item_id}
    if piece.symmetry is not None:
        result.add(piece.symmetry[item_id])
    link = editing.linked_partner(garment, piece)
    if link:
        result.add(editing._partner_ids(link[0], piece)[item_id])
    return result


def _edit_both(garment, piece, item_ids, change):
    """Run change(piece, item ID) -> new IDs on parts and on all their images."""
    if piece.symmetry is None:
        for item_id in item_ids:
            shaping._linked_edit(garment, piece, lambda target, ids, mirror: (
                None, change(target, ids[item_id] if mirror else item_id)))
        return
    from . import symmetry
    images = piece.symmetry
    piece.symmetry = None
    for item_id in item_ids:
        for own in dict.fromkeys((item_id, images[item_id])):
            change(piece, own)
    piece.symmetry = images
    symmetry.rematch(piece, garment)


def _check_parts_kept(garment):
    for piece in garment.pieces:
        for item in buttons.anchors(piece):
            if not buttons.on_cloth(piece, item.position):
                kind = item.id.split("-")[0]
                raise EditError(f"This would cut away the cloth under a {'piece of hardware' if kind == 'hardware' else kind}"
                                f" on {piece.name}. Move it first, or use a smaller radius")


# --- Round corner -------------------------------------------------------------


def _second_derivative(curve, t):
    if curves.is_line(curve):
        return np.zeros(2)
    return 6 * ((1 - t) * (curve[2] - 2 * curve[1] + curve[0]) + t * (curve[3] - 2 * curve[2] + curve[1]))


def _beside(curve, t, distance):
    """A point beside a curve, positive to the left, and how it moves with t."""
    d, dd = curves.derivative(curve, t), _second_derivative(curve, t)
    speed = np.hypot(*d)
    along = d / speed
    turn = (dd - along * (along @ dd)) / speed
    return (curves.evaluate(curve, t) + distance * np.array([-along[1], along[0]]),
            d + distance * np.array([-turn[1], turn[0]]))


def _tangent_circle(a, b, distance):
    """Where a circle touches both curves nearest their shared corner, as two t, or None."""
    radius = abs(distance)
    first, p, _ = curves.offset_samples(a, radius, -math.copysign(1, distance), 129)
    second, q, _ = curves.offset_samples(b, radius, -math.copysign(1, distance), 129)
    r, s = np.diff(p, axis=0)[:, None], np.diff(q, axis=0)[None]
    gap = q[None, :-1] - p[:-1, None]
    area = _cross(r, s)
    safe = np.where(np.abs(area) > 1e-30, area, np.inf)
    x, y = _cross(gap, s) / safe, _cross(gap, r) / safe
    hits = np.argwhere((np.abs(area) > 1e-30) & (x >= -1e-6) & (x <= 1 + 1e-6) & (y >= -1e-6) & (y <= 1 + 1e-6))
    guesses = [(first[i] + x[i, j] * (first[i + 1] - first[i]), second[j] + y[i, j] * (second[j + 1] - second[j]))
               for i, j in hits]
    size_a, size_b = curves.length(a), curves.length(b)
    for t, u in sorted(guesses, key=lambda g: (1 - g[0]) * size_a + g[1] * size_b):
        for _ in range(20):
            (here, along), (there, across) = _beside(a, t, distance), _beside(b, u, distance)
            det = _cross(along, -across)
            if abs(det) < 1e-30:
                break
            error = there - here
            step = _cross(error, -across) / det, _cross(along, error) / det
            t, u = float(np.clip(t + step[0], 0, 1)), float(np.clip(u + step[1], 0, 1))
            if max(map(abs, step)) < 1e-15:
                break
        center = _beside(a, t, distance)[0]
        if not (0 < t < 1 and 0 < u < 1) or np.hypot(*(_beside(b, u, distance)[0] - center)) > 1e-9:
            continue
        # A tighter bend farther along must not reach into the circle.
        if min(curves.nearest(curves.subcurve(a, 0, t), center)[2],
               curves.nearest(curves.subcurve(b, u, 1), center)[2]) >= radius - 1e-7:
            return t, u
    return None


def _rounding(a, b, radius):
    """(t on a, t on b, arc) for a circle touching two curves around the corner between them.

    None if the curves are too short for it.
    """
    u, v = curves.tangent(a, 1.0), curves.tangent(b, 0.0)
    turn = math.atan2(_cross(u, v), u @ v)
    if abs(turn) < _SMOOTH:
        raise EditError("The edges already run smoothly through this point. Choose a corner")
    if abs(turn) > math.pi - _SMOOTH:
        raise EditError("This corner is too sharp to round")
    if curves.is_line(a) and curves.is_line(b):
        trim = radius * math.tan(abs(turn) / 2)
        if trim >= min(curves.length(a), curves.length(b)):
            return None
        ta, tb = 1 - trim / curves.length(a), trim / curves.length(b)
    else:
        found = _tangent_circle(a, b, math.copysign(radius, turn))
        if found is None:
            return None
        ta, tb = found
    u, v = curves.tangent(a, ta), curves.tangent(b, tb)
    sweep = math.atan2(_cross(u, v), u @ v) * math.copysign(1, turn)
    if sweep <= 1e-6:
        return None
    start, end = curves.evaluate(a, ta), curves.evaluate(b, tb)
    reach = 4 / 3 * math.tan(sweep / 4) * radius
    return ta, tb, np.array([start, start + reach * u, end - reach * v, end])


def _corner(piece, point_id):
    """(path, edge before, edge after) at a point where exactly two edges meet."""
    uses = [(path, line) for path, _, line in editing._paths(piece)
            if any(point_id in (e.start, e.end) for e in path)]
    if len(uses) > 1:
        raise EditError("An internal line ends at this corner. Move the end of the line first")
    path = uses[0][0]
    before = next((e for e in path if e.end == point_id), None)
    after = next((e for e in path if e.start == point_id), None)
    if before is None or after is None:
        raise EditError("Choose a corner where two edges meet, not the end of a line")
    return path, before, after


def _one_of_each(garment, item_ids, owner):
    """Group selected parts by piece, leaving out images of parts already there."""
    groups, done = {}, set()
    for item_id in dict.fromkeys(item_ids):
        piece = owner(garment, item_id)
        if item_id not in done:
            groups.setdefault(piece.id, []).append(item_id)
            done |= _images(garment, piece, item_id)
    return groups


def _fits(piece, corners, radius):
    left = _lengths(piece)
    for before, after, a, b in corners:
        found = _rounding(a, b, radius)
        if found is None:
            return False
        left[before.id] -= (1 - float(curves.t_to_fraction(a, found[0]))) * curves.length(a)
        left[after.id] -= float(curves.t_to_fraction(b, found[1])) * curves.length(b)
    return all(left[e.id] >= MIN_EDGE for corner in corners for e in corner[:2])


def _largest(garment, point_ids):
    result = math.inf
    for piece_id, own in _one_of_each(garment, point_ids, editing._find_point).items():
        piece = garment.piece(piece_id)
        if piece.symmetry is not None:
            own = list(dict.fromkeys(i for p in own for i in (p, piece.symmetry[p])))
        corners = []
        high = math.inf
        for pid in own:
            _, before, after = _corner(piece, pid)
            a, b = edge_curve(piece, before), edge_curve(piece, after)
            corners.append((before, after, a, b))
            _rounding(a, b, MIN_LENGTH)  # says why a corner cannot be rounded at all
            u, v = curves.tangent(a, 1), curves.tangent(b, 0)
            turn = abs(math.atan2(_cross(u, v), u @ v))
            high = min(high, 2 * min(curves.length(a), curves.length(b)) / math.tan(turn / 2))
        low = 0.0
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (middle, high) if _fits(piece, corners, middle) else (low, middle)
            if high - low < 1e-7:
                break
        result = min(result, low)
    return result


def largest_radius(garment, point_ids):
    """The largest radius in meters that fits all these corners in every size."""
    point_ids = list(point_ids)
    if not point_ids:
        raise EditError("Select corners to round")
    return min(_largest(sizes.at_size(garment, size.name), point_ids) for size in garment.sizes)


def _covered(items, names, edge_id, low, high):
    return any(span.edge == edge_id and min(max(span.start, span.end), high) - max(min(span.start, span.end), low) > 1e-9
               for item in items for name in names for span in getattr(item, name))


def _round_one(garment, piece, point_id, radius):
    """Replace a corner by an arc. The corner's point becomes the arc's start."""
    path, before, after = _corner(piece, point_id)
    a, b = edge_curve(piece, before), edge_curve(piece, after)
    found = _rounding(a, b, radius)
    if found is None:
        raise EditError("The radius is too large for these edges")
    ta, tb, shape = found
    end_a, start_b = float(curves.t_to_fraction(a, ta)), float(curves.t_to_fraction(b, tb))
    lengths = {}
    for own in garment.pieces:
        lengths.update(_lengths(own))

    # A row that runs around the corner follows the arc. One that stops at the
    # corner stops where the arc begins, so it never turns along the next edge.
    sewn = [_covered(garment.seams, ("a", "b"), *place) for place in
            ((before.id, end_a, 1.0), (after.id, 0.0, start_b))]
    for name, sides in _SIDES:
        items = getattr(garment, name)
        tail = _covered(items, sides, before.id, end_a, 1.0)
        head = _covered(items, sides, after.id, 0.0, start_b)
        if tail != head:
            place = (before.id, end_a, 1.0) if tail else (after.id, 0.0, start_b)
            for item in items:
                _leave_out(garment, item, sides, *place, lengths)

    # An open corner belongs to the edge that is not sewn, such as a hem.
    widest = max((before, after), key=lambda e: amount(piece, e))
    owner = after if sewn == [True, False] else before if sewn == [False, True] else widest
    new_point = garment.new_id("point")
    arc = Edge(garment.new_id("edge"), point_id, new_point, seam_allowance=owner.seam_allowance)
    piece.points[point_id], piece.points[new_point] = _vec(shape[0]), _vec(shape[3])
    editing._set_handles(arc, shape)
    after.start = new_point
    editing._set_handles(before, curves.subcurve(a, 0.0, ta))
    editing._set_handles(after, curves.subcurve(b, tb, 1.0))
    path.insert(path.index(before) + 1, arc)
    _move_marks(garment, piece, {
        before.id: [(0.0, end_a, before.id, 0.0, 1.0), (end_a, 1.0, arc.id, 0.0, 0.5)],
        after.id: [(0.0, start_b, arc.id, 0.5, 1.0), (start_b, 1.0, after.id, 0.0, 1.0)]})
    return new_point, arc.id


def round_corners(garment, point_ids, radius):
    """Round corners of outlines and internal lines with one radius in meters."""
    radius = shaping._size(radius, "Radius")
    point_ids = list(point_ids)
    if not point_ids:
        raise EditError("Select corners to round")

    def run(g, check):
        if check:
            largest = _largest(g, point_ids)
            if largest < MIN_LENGTH:
                raise EditError("The edges here are too short to round this corner")
            if radius > largest + 2e-6:  # the search stops just short of the limit
                raise EditError(f"This radius is too large. Up to {math.floor(largest * 10000 + .01) / 100:g} cm fits here")
        for piece_id, own in _one_of_each(g, point_ids, editing._find_point).items():
            _edit_both(g, g.piece(piece_id), own, lambda piece, pid: _round_one(g, piece, pid, radius))
        if check:
            _check_parts_kept(g)

    return shaping._apply(garment, run)


# --- Divide edge --------------------------------------------------------------


def divide_edges(garment, edge_ids, parts):
    """Add points that divide each edge into equal lengths. Returns the new point IDs."""
    if isinstance(parts, bool) or not isinstance(parts, int) or not 2 <= parts <= MAX_PARTS:
        raise EditError(f"Divide an edge into 2 to {MAX_PARTS} parts")
    edge_ids = list(edge_ids)
    if not edge_ids:
        raise EditError("Select edges to divide")

    def run(g, check):
        points = []

        def divide(piece, edge_id):
            _, path, i = editing._find_edge(g, edge_id)
            if curves.length(edge_curve(piece, path[i])) < parts * MIN_EDGE:
                raise EditError(f"An edge on {piece.name} is too short for {parts} parts")
            created = []
            for left in range(parts, 1, -1):
                created += editing._split_edge(g, piece, path, i, (left - 1) / left)
            points.extend(created[::2])
            return created

        for piece_id, own in _one_of_each(g, edge_ids, lambda g, e: editing._find_edge(g, e)[0]).items():
            _edit_both(g, g.piece(piece_id), own, divide)
        return points

    return shaping._apply(garment, run)


# --- Extend and trim internal lines -------------------------------------------


@dataclass(frozen=True)
class Meeting:
    """Where the straight continuation of a line first meets something."""

    point: str | None  # ID of a corner there
    edge: str | None  # otherwise the edge it meets
    fraction: float
    start: tuple  # local positions
    end: tuple
    other: bool  # meets another internal line, not the outline


def _open_line(piece, line_id):
    line = next(line for line in piece.lines if line.id == line_id)
    if line.closed:
        raise EditError("This line is closed, so it has no end to extend or trim")
    return line


def _junctions(piece, line):
    """Points of the outline and of other internal lines."""
    return shaping._points(piece.outline) | shaping._points(
        e for other in piece.lines if other is not line for e in other.edges)


def _meeting(piece, line, at_end):
    edge = line.edges[-1 if at_end else 0]
    pid = edge.end if at_end else edge.start
    if pid in _junctions(piece, line):
        raise EditError("This end already meets the outline or another line")
    curve = edge_curve(piece, edge)
    start = curve[-1 if at_end else 0]
    ahead = curves.tangent(curve, 1.0) if at_end else -curves.tangent(curve, 0.0)
    owners = {e.id: other for other in piece.lines for e in other.edges}
    best = None
    for other in piece_edges(piece):
        shape = edge_curve(piece, other)
        if other is edge:
            if curves.is_line(curve):
                continue
        ts = set(curves._roots_in_unit_interval(_cross(curves._power_basis(shape - start), ahead)))
        ts |= {t for t, end in ((0.0, shape[0]), (1.0, shape[-1])) if abs(_cross(end - start, ahead)) <= 1e-7}
        for t in ts:
            where = curves.evaluate(shape, t)
            distance = float((where - start) @ ahead)
            if distance > MIN_LENGTH and (best is None or distance < best[0]):
                best = distance, other, float(t), where
    if best is None:
        raise EditError("The line does not meet the outline in this direction")
    _, other, t, where = best
    owner = owners.get(other.id)
    if owner is line:
        raise EditError("The line would meet itself")
    if owner is not None and owner.hole:
        raise EditError("A hole is in the way")
    if piece.symmetry is not None and piece.symmetry[line.id] != line.id and (
            owner is not None and piece.symmetry[line.id] == owner.id or start[0] * where[0] < 0):
        raise EditError("The line would meet its own mirror image")
    fraction, size = float(curves.t_to_fraction(edge_curve(piece, other), t)), curves.length(edge_curve(piece, other))
    point = (other.start if fraction * size <= CORNER_REACH else
             other.end if (1 - fraction) * size <= CORNER_REACH else None)
    return Meeting(point, None if point else other.id, fraction, _vec(start),
                   tuple(piece.points[point]) if point else _vec(where), owner is not None)


def extension(garment, line_id, at_end=True):
    """Where an end of an open internal line would meet the outline or another line."""
    piece, _ = shaping._find_line(garment, line_id)
    return _meeting(piece, _open_line(piece, line_id), at_end)


def _extend_one(garment, piece, line_id, at_end):
    line = _open_line(piece, line_id)
    meeting = _meeting(piece, line, at_end)
    edge = line.edges[-1 if at_end else 0]
    old, tip = (edge.end, 1.0) if at_end else (edge.start, 0.0)
    curve = edge_curve(piece, edge)
    target, created = meeting.point, []
    if target is None:
        _, path, i = editing._find_edge(garment, meeting.edge)
        target, other = editing._split_edge(garment, piece, path, i, meeting.fraction)
        created += [target, other]
    # Seams, held bands and elastic keep their place and length. Thread and
    # cord that ran to the end of the line still do.
    decorations = [*garment.stitches, *garment.trims]
    if curves.is_line(curve):
        share = curves.length(curve) / float(np.hypot(*np.subtract(piece.points[target], curve[0 if at_end else 1])))
        edge.start, edge.end = (edge.start, target) if at_end else (target, edge.end)
        del piece.points[old]
        low, high = (0.0, share) if at_end else (1 - share, 1.0)
        _move_marks(garment, piece, {edge.id: [(0.0, 1.0, edge.id, low, high)]})
        stop = high if at_end else low
        for item in decorations:
            for span in item.spans:
                if span.edge == edge.id:
                    span.start, span.end = (tip if f == stop else f for f in (span.start, span.end))
    else:
        added = Edge(garment.new_id("edge"), *((old, target) if at_end else (target, old)))
        line.edges.insert(len(line.edges) if at_end else 0, added)
        created.append(added.id)
        for item in decorations:
            for i, span in reversed(list(enumerate(item.spans))):
                if span.edge == edge.id and span.end == tip:
                    item.spans.insert(i + 1, Span(added.id, 1 - tip, tip))
                elif span.edge == edge.id and span.start == tip:
                    item.spans.insert(i, Span(added.id, tip, 1 - tip))
    return created


def _both_ends(piece, line_id, at_end):
    """The ends to change: both when the line is its own mirror image."""
    if piece.symmetry is not None and piece.symmetry[line_id] == line_id:
        edges = _open_line(piece, line_id).edges
        if piece.symmetry[edges[0].start] == edges[-1].end:
            return (True, False)
    return (at_end,)


def _change_line(garment, line_id, at_end, change):
    def run(g, check):
        piece, line = shaping._find_line(g, line_id)
        _open_line(piece, line_id)
        ends = _both_ends(piece, line_id, at_end)
        # An image runs the other way along its edges.
        flips = {line_id: False}
        if piece.symmetry is not None and piece.symmetry[line_id] != line_id:
            other = piece.symmetry[line_id]
            first = next(l for l in piece.lines if l.id == other).edges[0].start
            flips[other] = piece.symmetry[line.edges[0].start] != first
        _edit_both(g, piece, [line_id], lambda target, own: [
            new for end in ends for new in change(g, target, own, end != flips.get(own, False))])

    return shaping._apply(garment, run)


def _extend(garment, line_id, at_end):
    _change_line(garment, line_id, at_end, _extend_one)


_extend = sizes.edit(_extend, shared=True)


def extend_line(garment, line_id, at_end=True):
    """Continue an open internal line straight on to the outline or the next line."""
    here = extension(garment, line_id, at_end)
    for size in garment.sizes:
        try:
            there = extension(sizes.at_size(garment, size.name), line_id, at_end)
        except EditError as error:
            raise EditError(f"Size {size.name!r}: {error}") from error
        if (there.point, there.edge) != (here.point, here.edge):
            raise EditError(f"Size {size.name!r}: the line would meet a different edge than in "
                            f"size {garment.current_size!r}. Draw its end closer to the edge first")
    _extend(garment, line_id, at_end)


def trimming(garment, line_id, at_end=True):
    """Edge IDs between an end of an open internal line and the next line that ends on it."""
    piece, _ = shaping._find_line(garment, line_id)
    return [e.id for e in _loose_edges(piece, _open_line(piece, line_id), at_end)]


def _loose_edges(piece, line, at_end):
    junctions = _junctions(piece, line)
    edges = line.edges[::-1] if at_end else line.edges
    for i, edge in enumerate(edges[:-1]):
        if (edge.start if at_end else edge.end) in junctions:
            return edges[:i + 1]
    raise EditError("No other line ends on this one, so there is nothing to trim it to")


def _trim_one(garment, piece, line_id, at_end):
    line = _open_line(piece, line_id)
    lengths = {}
    for own in garment.pieces:
        lengths.update(_lengths(own))
    loose = _loose_edges(piece, line, at_end)
    removed = {e.id for e in loose}
    if any(n.edge in removed for n in piece.notches):
        raise EditError("This end carries a notch. Move it onto the part of the line you are keeping first")
    for name, sides in _SIDES:
        for item in getattr(garment, name):
            if any(all(s.edge in removed for s in getattr(item, side)) for side in sides):
                raise EditError("This end carries sewing or a cloth detail. Move it onto the part of the line you are keeping first")
    for edge in loose:
        for name, sides in _SIDES:
            for item in getattr(garment, name):
                _leave_out(garment, item, sides, edge.id, 0.0, 1.0, lengths)
    editing._drop_edges(garment, piece, {e.id for e in loose})
    line.edges = [e for e in line.edges if e not in loose]
    piece.points = shaping._collect_points(piece.points, piece_edges(piece))
    return []


def trim_line(garment, line_id, at_end=True):
    """Cut an open internal line back to the nearest other line that ends on it."""
    _change_line(garment, line_id, at_end, _trim_one)


# --- Flip ---------------------------------------------------------------------


@dataclass(frozen=True)
class FlipPlan:
    """What flipping some pieces means for the garment.

    pieces    all pieces that flip, with linked partners
    together  those sewn to one another, which swap sides of the body as one
    crossing  names of (flipped, unflipped) pieces whose seams would cross
    """

    pieces: list
    together: set
    crossing: list


def flip_plan(garment, piece_ids):
    piece_ids = list(piece_ids)
    wanted = set(piece_ids)
    for piece_id in piece_ids:
        link = editing.linked_partner(garment, garment.piece(piece_id))
        if link:
            wanted.add(link[1].id)
    pieces = [p for p in garment.pieces if p.id in wanted]
    owners = garment.edge_owners()
    groups = {p.id: {p.id} for p in pieces}
    crossing = []
    for seam in garment.seams:
        if not seam.enabled:
            continue
        sewn = list({owners[s.edge][0].id: owners[s.edge][0] for s in seam.a + seam.b}.values())
        inside = [p for p in sewn if p.id in wanted]
        outside = [p for p in sewn if p.id not in wanted]
        for other in inside[1:]:
            joined = groups[inside[0].id] | groups[other.id]
            groups.update((i, joined) for i in joined)
        crossing += [(p, o) for p in inside for o in outside]
    together = {i for i, group in groups.items() if len(group) > 1}
    for pair in garment.pairs:
        if pair.shape and {pair.a, pair.b} & together:
            together |= {pair.a, pair.b}
    crossing = [(p.name, o.name) for p, o in crossing if p.symmetry is None or p.id in together]
    return FlipPlan([p.id for p in pieces], together, list(dict.fromkeys(crossing)))


def _flip_one(piece, vertical, center):
    """Mirror the cloth across its local x = center, and its layout on the table."""
    from . import picking
    low, high = picking.piece_bounds(piece)
    table = (low + high) / 2

    def point(p):
        return (2 * center - p[0] if center else 0.0 - p[0], p[1])

    piece.points = {i: _vec(point(p)) for i, p in piece.points.items()}
    for edge in piece_edges(piece):
        if edge.start_handle is not None:
            edge.start_handle, edge.end_handle = ((0.0 - h[0], h[1]) for h in (edge.start_handle, edge.end_handle))
    for item in [*piece.graphics, *buttons.anchors(piece)]:
        item.position = _vec(point(item.position))
    # Artwork and hardware turn with the cloth but are never reversed themselves.
    for item in [*piece.graphics, *piece.hardware]:
        item.rotation = math.remainder(0.0 - item.rotation, math.tau)
    for item in piece.buttonholes:
        item.rotation = math.remainder(0.0 - item.rotation, math.pi)
    steam.transform(piece, np.diag([-1.0, 1.0]), offset=(2 * center, 0.0))
    piece.grain = math.remainder(0.0 - piece.grain, math.tau)
    piece.print_x = 2 * center - piece.print_x
    piece.print_angle = -piece.print_angle

    # Turning a mirrored piece over the other way is the same as a half turn.
    x, y = piece.layout.position
    turn = math.remainder((math.pi if vertical else 0.0) - piece.layout.rotation, math.tau)
    place = (x, 2 * table[1] - y) if vertical else (2 * table[0] - x, y)
    piece.layout.rotation = turn
    piece.layout.position = _vec(np.subtract(place, editing._rotation(turn) @ (2 * center, 0.0)))


def _keep_sides(garment, flipped):
    """On symmetric pieces, joins to unflipped pieces stay on their side."""
    owners = garment.edge_owners()
    turned = {p.id for p in garment.pieces if p.id in flipped and p.symmetry is not None}
    from . import symmetry
    for seam in garment.seams:
        spans = seam.a + seam.b
        if all(owners[s.edge][0].id in flipped for s in spans):
            continue
        for span in spans:
            piece = owners[span.edge][0]
            if piece.id in turned:
                span.start, span.end = (symmetry.image_fraction(piece, span.edge, f) for f in (span.start, span.end))
                span.edge = piece.symmetry[span.edge]
    holes = {h.id: p for p in garment.pieces for h in p.buttonholes}
    for piece in garment.pieces:
        old = {b.id: (b.hole, b.fastened) for b in piece.buttons}
        for button in piece.buttons:
            hole = holes.get(button.hole)
            if hole is not None and hole.id in turned and piece.id not in flipped:
                button.hole = hole.symmetry[button.hole]
        if piece.id in turned:
            outside = {i for i, (hole, _) in old.items() if hole in holes and holes[hole].id not in flipped}
            for button in piece.buttons:
                image = piece.symmetry[button.id]
                if button.id in outside or image in outside:
                    button.hole, button.fastened = old[image]
    from . import tacks
    for tack in garment.tacks:
        ends = tacks.ends(garment, tack)
        if len(ends) == 2 and any(piece.id not in flipped for piece, _ in ends):
            for piece, point in ends:
                if piece.id in turned:
                    point.position = (0.0 - point.position[0], point.position[1])


def flip_pieces(garment, piece_ids, vertical=False):
    """Turn pieces into their mirror image, each where it lies on the table.

    Marks, seams and artwork go with the cloth. A shape-linked partner flips
    too. Placement in 3D is up to the caller, following flip_plan.
    """
    piece_ids = list(piece_ids)
    if not piece_ids:
        raise EditError("Select pieces to flip")

    def run(g, check):
        plan = flip_plan(g, piece_ids)
        done = set()
        for piece_id in plan.pieces:
            if piece_id in done:
                continue
            piece = g.piece(piece_id)
            center = 0.0
            if piece.symmetry is None and piece_id not in plan.together:
                boxes = [curves.bounds(edge_curve(piece, e)) for e in piece.outline]
                center = (min(b[0][0] for b in boxes) + max(b[1][0] for b in boxes)) / 2
            _flip_one(piece, vertical, center)
            link = editing.linked_partner(g, piece)
            if link:
                _flip_one(link[1], vertical, -center)
                done.add(link[1].id)
        flipped = set(plan.pieces)
        stitches.flip_offsets(g, {e.id for p in g.pieces if p.id in flipped for line in p.lines for e in line.edges})
        _keep_sides(g, flipped)

    return shaping._apply(garment, run)


# --- Align and distribute -----------------------------------------------------


_ALIGN = {"left": (0, 0.0), "center": (0, 0.5), "right": (0, 1.0),
          "bottom": (1, 0.0), "middle": (1, 0.5), "top": (1, 1.0)}


def _boxes(garment, piece_ids, least):
    from . import picking
    pieces = [garment.piece(i) for i in dict.fromkeys(piece_ids)]
    if len(pieces) < least:
        raise EditError(f"Select at least {least} pieces")
    return [(p, *picking.piece_bounds(p)) for p in pieces]


def _shift(piece, axis, distance):
    position = list(piece.layout.position)
    position[axis] += float(distance)
    piece.layout.position = tuple(position)


def align_pieces(garment, piece_ids, side):
    """Line pieces up on the table within the box around all of them."""
    if side not in _ALIGN:
        raise EditError("Align left, center, right, top, middle or bottom")
    axis, part = _ALIGN[side]
    boxes = _boxes(garment, piece_ids, 2)
    low, high = min(b[1][axis] for b in boxes), max(b[2][axis] for b in boxes)
    for piece, own_low, own_high in boxes:
        _shift(piece, axis, (1 - part) * (low - own_low[axis]) + part * (high - own_high[axis]))


def distribute_pieces(garment, piece_ids, axis):
    """Make the gaps between pieces equal, across (0) or up (1). The outer two stay."""
    if axis not in (0, 1):
        raise EditError("Distribute horizontally or vertically")
    boxes = sorted(_boxes(garment, piece_ids, 3), key=lambda b: b[1][axis] + b[2][axis])
    sizes_ = [high[axis] - low[axis] for _, low, high in boxes]
    start = boxes[0][1][axis]
    gap = (boxes[-1][2][axis] - start - sum(sizes_)) / (len(boxes) - 1)
    for (piece, low, _), size in zip(boxes, sizes_):
        _shift(piece, axis, start - low[axis])
        start += size + gap


sizes.bind(globals(), shared=("round_corners", "divide_edges", "trim_line", "flip_pieces"))
