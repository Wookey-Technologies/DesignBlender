# SPDX-License-Identifier: Apache-2.0
"""Creating, changing and measuring seams on a garment document.

As in core.editing, a function that cannot do what was asked raises EditError
before changing anything.
"""

import math
from dataclasses import replace

import numpy as np

from . import curves
from .document import Seam, Span, Zipper, zipper_problems
from .editing import EditError, edge_curve, to_table
from .picking import Hit


def _find_path(garment, edge_id):
    """Return (piece, edges, closed, index) for an edge, or raise EditError."""
    for piece in garment.pieces:
        paths = [(piece.outline, True)] + [(line.edges, line.closed) for line in piece.lines]
        for edges, closed in paths:
            for i, edge in enumerate(edges):
                if edge.id == edge_id:
                    return piece, edges, closed, i
    raise EditError(f"Unknown edge {edge_id}")


def _check_fraction(fraction):
    if not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise EditError("Position along an edge must be from 0 to 1")
    return float(fraction)


def _snap_corner(u):
    nearest = round(u)
    return float(nearest) if abs(u - nearest) <= 1e-9 else u


def path_spans(garment, start, end, forward):
    """Spans walking an outline or internal line from `start` to `end`.

    `start` and `end` are `(edge_id, fraction)` on the same path. `forward`
    follows the path's own edge order. On a closed path, equal start and end
    make a full turn; an open line does not wrap around.
    """
    _, edges, closed, i_start = _find_path(garment, start[0])
    _, end_edges, _, i_end = _find_path(garment, end[0])
    if edges is not end_edges:
        raise EditError("Start and end must be on the same outline or internal line")
    f_start = _check_fraction(start[1])
    f_end = _check_fraction(end[1])

    n = len(edges)
    u_start = _snap_corner(i_start + f_start)
    u_end = _snap_corner(i_end + f_end)
    if closed:
        u_start %= n
        u_end %= n
        delta = (u_end - u_start) % n if forward else (u_start - u_end) % n
        if delta <= 1e-9 or n - delta <= 1e-9:
            delta = float(n)
    else:
        delta = (u_end - u_start) if forward else (u_start - u_end)
        if delta <= 1e-9:
            raise EditError("End cannot be reached in that direction on an open line")

    spans = []
    pos, left = u_start, delta
    if forward:
        while left > 1e-9:
            edge_pos = math.floor(pos + 1e-9)
            start_f = max(0.0, pos - edge_pos)
            step = min(left, 1.0 - start_f)
            end_f = 1.0 if abs(start_f + step - 1.0) <= 1e-9 else start_f + step
            spans.append(Span(edges[edge_pos % n].id, float(start_f), float(end_f)))
            pos += step
            left -= step
    else:
        while left > 1e-9:
            edge_pos = math.ceil(pos - 1e-9) - 1
            start_f = min(1.0, pos - edge_pos)
            step = min(left, start_f)
            end_f = 0.0 if start_f - step <= 1e-9 else start_f - step
            spans.append(Span(edges[edge_pos % n].id, float(start_f), float(end_f)))
            pos -= step
            left -= step
    return spans


class Path:
    """Measure an outline or internal line once while choosing seam endpoints."""

    def __init__(self, garment, edge_id):
        piece, self.edges, self.closed, _ = _find_path(garment, edge_id)
        self.index = {edge.id: i for i, edge in enumerate(self.edges)}
        self.lengths = [curves.length(edge_curve(piece, e)) for e in self.edges]
        self.offsets = [0.]
        for length in self.lengths:
            self.offsets.append(self.offsets[-1] + length)
        self.total = self.offsets[-1]

    def _at(self, place):
        if place[0] not in self.index:
            raise EditError("Start and end must be on the same outline or internal line")
        i = self.index[place[0]]
        return self.offsets[i] + _check_fraction(place[1]) * self.lengths[i]

    def length(self, spans):
        return sum(self.lengths[self.index[s.edge]] * abs(s.end - s.start) for s in spans)

    def limit(self, start, forward):
        here = self._at(start)
        if self.closed:
            return float(self.total)
        return float(self.total - here if forward else here)

    def walk(self, start, distance, forward):
        here = self._at(start)
        if not isinstance(distance, (int, float)) or not math.isfinite(distance) or distance < 0.0:
            raise EditError("Distance must not be negative")
        if distance == 0.0:
            return start[0], float(start[1])
        if self.total <= 0.0:
            raise EditError("The path has no length")
        target = here + distance if forward else here - distance
        if self.closed:
            if distance >= self.total - 1e-12:
                return start[0], float(start[1])
            target %= self.total
        elif forward and target >= self.total - 1e-12:
            return self.edges[-1].id, 1.0
        elif not forward and target <= 1e-12:
            return self.edges[0].id, 0.0
        for i, size in enumerate(self.lengths):
            if target <= self.offsets[i + 1] + 1e-12:
                part = min(max((target - self.offsets[i]) / size, 0.0), 1.0) if size > 0 else 0.0
                return self.edges[i].id, float(part)
        return self.edges[-1].id, 1.0

    def distance(self, start, end, forward):
        delta = self._at(end) - self._at(start)
        dist = delta if forward else -delta
        if self.closed:
            dist %= self.total
            if dist <= 1e-9 or self.total - dist <= 1e-9:
                return 0.0
        elif dist < -1e-9:
            return None
        return float(max(0.0, dist))


def walk_path(garment, start, distance, forward):
    """Walk at most one turn on a closed path, or to the end of an open line."""
    return Path(garment, start[0]).walk(start, distance, forward)


def max_walk_distance(garment, start, forward):
    """Maximum distance walkable from `start` in `forward` before a full turn or open end."""
    return Path(garment, start[0]).limit(start, forward)


def path_distance(garment, start, end, forward):
    """Return `(distance, total, closed)` from `start` to `end` in `forward`.

    `distance` is 0 when start and end are the same place, and None when `end`
    lies behind `start` on an open line.
    """
    path = Path(garment, start[0])
    return path.distance(start, end, forward), float(path.total), path.closed


def place_position(garment, place):
    """Table coordinates `(x, y)` of a place `(edge_id, fraction)`."""
    piece, edges, _, i = _find_path(garment, place[0])
    fraction = _check_fraction(place[1])
    curve = to_table(piece, edge_curve(piece, edges[i]))
    pos = curves.evaluate(curve, float(curves.fraction_to_t(curve, fraction)))
    return (float(pos[0]), float(pos[1]))


def nearest_on_path(garment, edge_id, position):
    """Closest place on the path containing `edge_id` to a table position.

    Returns `((edge_id, fraction), (x, y), distance)`.
    """
    position = np.asarray(position, dtype=float)
    piece, edges, _, _ = _find_path(garment, edge_id)
    best = None
    for edge in edges:
        curve = to_table(piece, edge_curve(piece, edge))
        t, where, dist = curves.nearest(curve, position)
        if best is None or dist < best[0]:
            best = dist, edge, curve, t, where
    dist, edge, curve, t, where = best
    fraction = float(curves.t_to_fraction(curve, t))
    return (edge.id, fraction), (float(where[0]), float(where[1])), float(dist)


def path_points(garment, edge_id):
    """Places and table coordinates of every point along the path of `edge_id`."""
    piece, edges, closed, _ = _find_path(garment, edge_id)
    result = []
    for edge in edges:
        pos = to_table(piece, piece.points[edge.start])
        result.append(((edge.id, 0.0), (float(pos[0]), float(pos[1]))))
    if not closed:
        pos = to_table(piece, piece.points[edges[-1].end])
        result.append(((edges[-1].id, 1.0), (float(pos[0]), float(pos[1]))))
    return result


def side_path(garment, spans):
    """If `spans` walk continuously along one path, return `(start, end, forward)`, else None."""
    if not spans:
        return None
    first = spans[0]
    forward = first.end > first.start
    start = (first.edge, first.start)
    end = (spans[-1].edge, spans[-1].end)
    try:
        expected = path_spans(garment, start, end, forward)
    except EditError:
        return None
    if len(expected) != len(spans):
        return None
    if all(a.edge == b.edge and abs(a.start - b.start) <= 1e-6 and abs(a.end - b.end) <= 1e-6
           for a, b in zip(expected, spans)):
        return start, end, forward
    return None


def edge_span(edge_id, from_fraction):
    """A span over a whole edge, starting at the end nearer to a place on it."""
    return Span(edge_id, 0.0, 1.0) if from_fraction <= 0.5 else Span(edge_id, 1.0, 0.0)


def continue_side(garment, spans, edge_id, from_fraction):
    """The span that adds a whole edge to a side.

    If the edge touches the side's last span, the side carries on from there.
    Otherwise it starts at the end nearer to from_fraction.
    """
    if spans:
        owners = garment.edge_owners()
        last = owners[spans[-1].edge][1]
        corner = {1.0: last.end, 0.0: last.start}.get(spans[-1].end)
        edge = owners[edge_id][1]
        if corner is not None and (edge.start == corner) != (edge.end == corner):
            return Span(edge_id, 0.0, 1.0) if edge.start == corner else Span(edge_id, 1.0, 0.0)
    return edge_span(edge_id, from_fraction)


def span_length(owners, span):
    return curves.length(edge_curve(*owners[span.edge])) * abs(span.end - span.start)


def side_length(garment, spans):
    """Length of cloth along one side of a seam, in meters."""
    owners = garment.edge_owners()
    return sum(span_length(owners, span) for span in spans)


def _overlap(first, second):
    if first.edge != second.edge:
        return False
    low = max(min(first.start, first.end), min(second.start, second.end))
    high = min(max(first.start, first.end), max(second.start, second.end))
    return high - low > 1e-9


def _check_seam(garment, a, b, ignore=None):
    if not a or not b:
        raise EditError("A seam needs two sides")
    from . import trims
    trims.check_seam(garment, [*a, *b])
    owners = garment.edge_owners()
    spans = [*a, *b]
    for span in spans:
        if span.edge not in owners:
            raise EditError(f"Unknown edge {span.edge}")
        if not (0.0 <= span.start <= 1.0 and 0.0 <= span.end <= 1.0) or abs(span.end - span.start) <= 1e-9:
            raise EditError("Each span must cover a positive part of an edge")
    for i, span in enumerate(spans):
        if any(_overlap(span, other) for other in spans[i + 1:]):
            raise EditError("A seam cannot use the same part of an edge twice")

    def same(one, other):
        return len(one) == len(other) and all(
            x.edge == y.edge and np.allclose(sorted((x.start, x.end)), sorted((y.start, y.end)))
            for x, y in zip(one, other))

    for seam in garment.seams:
        if seam.id == ignore:
            continue
        for x, y in ((seam.a, seam.b), (seam.b, seam.a)):
            if same(a, x) and same(b, y):
                raise EditError("These edges are already sewn together")


def add_seam(garment, a, b):
    """Sew one side to the other. Each is a list of spans, walked from matching ends."""
    _check_seam(garment, a, b)
    seam = Seam(garment.new_id("seam"), list(a), list(b))
    garment.seams.append(seam)
    return seam


def set_seam_side(garment, seam_id, side, spans):
    """Replace side "a" or "b" of an existing seam."""
    if side not in ("a", "b"):
        raise EditError(f"Unknown seam side {side!r}")
    seam = next((s for s in garment.seams if s.id == seam_id), None)
    if seam is None:
        raise EditError(f"Unknown seam {seam_id}")
    a = list(spans) if side == "a" else seam.a
    b = list(spans) if side == "b" else seam.b
    _check_seam(garment, a, b, ignore=seam.id)
    setattr(seam, side, list(spans))


def reverse_seam(garment, seam_id):
    """Sew the same cloth the other way around, so the opposite ends meet."""
    seam = next(s for s in garment.seams if s.id == seam_id)
    seam.b[:] = [Span(s.edge, s.end, s.start) for s in reversed(seam.b)]


def set_fold(garment, seam_ids, **values):
    """Change crease settings on seams, preserving fields that were not edited."""
    wanted = set(seam_ids)
    seams = [s for s in garment.seams if s.id in wanted]
    if not wanted or len(seams) != len(wanted):
        raise EditError("Select a seam first")
    if values.keys() - {"angle", "direction"}:
        raise EditError("Unknown seam fold field")
    checked = [replace(s.fold, **values) for s in seams]
    for fold in checked:
        if not math.isfinite(fold.angle) or not 0 <= fold.angle <= math.pi:
            raise EditError("Fold angle must be from 0 to pi")
        if fold.direction not in ("mountain", "valley"):
            raise EditError("Fold direction must be mountain or valley")
    for seam, fold in zip(seams, checked):
        seam.fold = fold


def set_zipper(garment, seam_ids, enabled=True, **values):
    """Change selected hardware atomically. Each seam owns its own settings."""
    wanted = set(seam_ids)
    seams = [s for s in garment.seams if s.id in wanted]
    if not wanted or len(seams) != len(wanted):
        raise EditError('Select a seam first')
    if values.keys() - {'closed', 'width', 'color'}:
        raise EditError('Unknown zipper field')
    checked = []
    for seam in seams:
        candidate = replace(seam.zipper or Zipper(), **values)
        problems = list(zipper_problems(candidate))
        if problems:
            raise EditError('; '.join(problems))
        candidate.color = tuple(candidate.color)
        checked.append(candidate if enabled else None)
    for seam, zipper in zip(seams, checked):
        seam.zipper = zipper


def flip_zipper(garment, seam_ids):
    """Reverse both walks, keeping all pairs and starting closure at the other end."""
    wanted = set(seam_ids)
    seams = [s for s in garment.seams if s.id in wanted]
    if not seams or len(seams) != len(wanted) or any(s.zipper is None for s in seams):
        raise EditError('Select zipper seams first')
    for seam in seams:
        for side in ('a', 'b'):
            setattr(seam, side, [Span(s.edge, s.end, s.start) for s in reversed(getattr(seam, side))])


def sewn_runs(garment, mesh):
    """The enabled, sewn part of each full pairing, in unbroken runs.

    Mesh chains always describe the whole pairing. Fractions retain the seam's
    arc-length parameter across unequal sampling, multiple spans and breaks.
    Ties close through every pair at that same place, including shared corners.
    A zipper's lone pair stays open: one point can't hold two edges together.
    """
    seams = {s.id: s for s in garment.seams}
    stops = {}
    for seam in garment.seams:
        zipper = seam.zipper
        if not seam.enabled or zipper is None or zipper.closed in (0, 1):
            continue
        fractions = [c.fractions for c in mesh.chains if c.seam == seam.id and len(c.a)]
        if fractions:
            along = np.concatenate(fractions)
            distance = np.abs(along - zipper.closed)
            stops[seam.id] = float(along[distance <= distance.min() + 1e-12].min())
    result = []
    for chain in mesh.chains:
        seam = seams.get(chain.seam)
        if seam is None or not seam.enabled:
            continue
        zipper = seam.zipper
        if zipper is None:
            result.append(chain)
        elif zipper.closed == 1:
            if len(chain.a) > 1:
                result.append(chain)
        elif zipper.closed > 0 and chain.seam in stops:
            count = int(np.searchsorted(chain.fractions, stops[chain.seam] + 1e-12, side='right'))
            if count > 1:
                result.append(replace(chain, a=chain.a[:count], b=chain.b[:count],
                                      fractions=chain.fractions[:count]))
    return result


def seam_locations(garment, runs):
    """Name the pieces and edges actually joined, up to the zipper slider."""
    owners = garment.edge_owners()
    seams = {s.id: s for s in garment.seams}
    by_seam = {}
    for run in runs:
        by_seam.setdefault(run.seam, []).append(run)

    def edges(side, intervals):
        if not intervals or len(side) == 1:
            return [s.edge for s in side]
        lengths = [span_length(owners, s) for s in side]
        ends = np.cumsum(lengths) / sum(lengths)
        return [s.edge for s, start, end in zip(side, [0., *ends[:-1]], ends)
                if any(start < high - 1e-12 and end > low + 1e-12 for low, high in intervals)]

    result = {}
    for sid, chains in by_seam.items():
        seam = seams[sid]
        intervals = []
        if seam.zipper:
            intervals = [(c.fractions[0], c.fractions[-1]) for c in chains if c.fractions is not None and len(c.a)]
        joined = edges(seam.a, intervals) + edges(seam.b, intervals)
        pieces = {owners[e][0].id: owners[e][0].name for e in joined}
        result[sid] = dict(name=' and '.join(dict.fromkeys(pieces.values())), pieces=list(pieces), edges=joined)
    return result


def check_cut(garment, edges, sew):
    """Raise EditError if pieces sewn to these internal edges prevent a cut along them.

    Cloth sewn onto an internal line keeps its own surface. Along a cut edge it
    joins the other cloth instead, and only two edges can be joined. `sew` means
    that the two sides of the cut will also be sewn together.
    """
    edges = set(edges)
    owners = garment.edge_owners()
    boundary = edges | {e.id for piece in garment.pieces
                        for path in [piece.outline, *(line.edges for line in piece.lines if line.hole)] for e in path}
    uses = []
    for seam in garment.seams:
        spans = seam.a + seam.b
        ours = [s for s in spans if s.edge in edges]
        if seam.enabled and ours and all(s.edge in boundary for s in spans):
            names = [owners[s.edge][0].name for s in spans if s.edge not in edges]
            uses.append((dict.fromkeys(names or [owners[ours[0].edge][0].name]), ours))
    crowded = [i for i, (_, spans) in enumerate(uses)
               if any(_overlap(x, y) for j, (_, others) in enumerate(uses) if i != j for x in spans for y in others)]
    blocking = uses if sew else [uses[i] for i in crowded]
    if not blocking:
        return
    names = " and ".join(dict.fromkeys(name for found, _ in blocking for name in found))
    if sew:
        remedy = "." if crowded else ", or turn off Sew the cut."
        raise EditError(f"Sewn to this line: {names}. A sewn cut can join only its own two edges. "
                        f"Remove the other sewing from the line first{remedy}")
    raise EditError(f"Sewn to the same part of this line: {names}. A cut edge can hold only one of these seams. "
                    "Remove the others first.")


def crowded_pieces(garment, mesh, chains=None):
    """Names of pieces whose seams would join more than two cloth edges into one; empty if none.

    Seams onto internal lines keep their surfaces apart, so they do not count.
    """
    parent = {}

    def root(edge):
        parent.setdefault(edge, edge)
        while parent[edge] != edge:
            parent[edge] = parent[parent[edge]]
            edge = parent[edge]
        return edge

    for chain in sewn_runs(garment, mesh) if chains is None else chains:
        if chain.gap:
            continue
        sides = [[tuple(sorted(pair)) for pair in zip(ids.tolist(), ids[1:].tolist())] for ids in (chain.a, chain.b)]
        for a, b in zip(*sides):
            parent[root(b)] = root(a)
    groups = {}
    for edge in parent:
        groups.setdefault(root(edge), []).append(edge)
    for edges in groups.values():
        if len(edges) > 2:
            owners = sorted({int(mesh.vertex_piece[a]) for a, _ in edges})
            return [garment.piece(mesh.pieces[i]).name for i in owners]
    return []


def delete_seams(garment, seam_ids):
    garment.seams[:] = [s for s in garment.seams if s.id not in seam_ids]


def pick_seam(garment, position, radius, selected=()):
    """Hit for the seam or selected seam end handle nearest to a table position.

    Handles of seams in `selected` win over seam bodies. Where seams share an
    edge, the newest is found first.
    """
    position = np.asarray(position, dtype=float)
    owners = garment.edge_owners()
    if selected:
        best_handle = None
        for seam in reversed(garment.seams):
            if seam.id not in selected:
                continue
            for side_name, spans in (("a", seam.a), ("b", seam.b)):
                ends = (("start", spans[0], spans[0].start), ("end", spans[-1], spans[-1].end))
                for which, span, frac in ends:
                    piece, edge = owners[span.edge]
                    curve = to_table(piece, edge_curve(piece, edge))
                    where = curves.evaluate(curve, float(curves.fraction_to_t(curve, frac)))
                    distance = float(np.hypot(*(where - position)))
                    if distance <= radius and (best_handle is None or distance < best_handle[0] - 1e-9):
                        best_handle = distance, Hit(
                            f"{side_name}_{which}_handle", seam.id, piece.id, (float(where[0]), float(where[1])))
        if best_handle is not None:
            return best_handle[1]

    best = None
    for seam in reversed(garment.seams):
        for span in seam.a + seam.b:
            piece, edge = owners[span.edge]
            curve = to_table(piece, edge_curve(piece, edge))
            if ((position < curve.min(axis=0) - radius) | (position > curve.max(axis=0) + radius)).any():
                continue
            t0, t1 = sorted(float(t) for t in curves.fraction_to_t(curve, [span.start, span.end]))
            _, where, distance = curves.nearest(curves.subcurve(curve, t0, t1), position)
            if distance <= radius and (best is None or distance < best[0] - 1e-9):
                best = distance, Hit("seam", seam.id, "", (float(where[0]), float(where[1])))
    return None if best is None else best[1]


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add_seam', 'set_seam_side', 'reverse_seam', 'set_fold', 'set_zipper', 'flip_zipper', 'delete_seams'))
