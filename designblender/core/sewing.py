# SPDX-License-Identifier: Apache-2.0
"""Creating, changing and measuring seams on a garment document.

As in core.editing, a function that cannot do what was asked raises EditError
before changing anything.
"""

import numpy as np

from . import curves
from .document import Seam, Span
from .editing import EditError, edge_curve, to_table
from .picking import Hit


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


def side_length(garment, spans):
    """Length of cloth along one side of a seam, in meters."""
    owners = garment.edge_owners()
    return sum(
        curves.length(edge_curve(*owners[span.edge])) * abs(span.end - span.start) for span in spans)


def _overlap(first, second):
    if first.edge != second.edge:
        return False
    low = max(min(first.start, first.end), min(second.start, second.end))
    high = min(max(first.start, first.end), max(second.start, second.end))
    return high - low > 1e-9


def add_seam(garment, a, b):
    """Sew one side to the other. Each is a list of spans, walked from matching ends."""
    if not a or not b:
        raise EditError("A seam needs two sides")
    spans = [*a, *b]
    for i, span in enumerate(spans):
        if any(_overlap(span, other) for other in spans[i + 1:]):
            raise EditError("A seam cannot use the same part of an edge twice")

    def same(one, other):
        return len(one) == len(other) and all(
            x.edge == y.edge and np.allclose(sorted((x.start, x.end)), sorted((y.start, y.end)))
            for x, y in zip(one, other))

    for seam in garment.seams:
        for x, y in ((seam.a, seam.b), (seam.b, seam.a)):
            if same(a, x) and same(b, y):
                raise EditError("These edges are already sewn together")
    seam = Seam(garment.new_id("seam"), list(a), list(b))
    garment.seams.append(seam)
    return seam


def reverse_seam(garment, seam_id):
    """Sew the same cloth the other way around, so the opposite ends meet."""
    seam = next(s for s in garment.seams if s.id == seam_id)
    seam.b[:] = [Span(s.edge, s.end, s.start) for s in reversed(seam.b)]


def delete_seams(garment, seam_ids):
    garment.seams[:] = [s for s in garment.seams if s.id not in seam_ids]


def pick_seam(garment, position, radius):
    """Hit for the seam nearest to a table position, or None if none is in reach.

    Where seams share an edge, the newest is found first.
    """
    position = np.asarray(position, dtype=float)
    owners = garment.edge_owners()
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
