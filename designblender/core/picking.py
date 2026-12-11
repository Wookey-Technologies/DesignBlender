# SPDX-License-Identifier: Apache-2.0
"""Finds what is under the pointer, or inside a box, on the pattern table.

Positions and distances are in table space, in meters. Pieces later in the
garment are drawn on top, so they are found first.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import curves, editing, polylines
from .document import piece_edges

TOLERANCE = 1e-4  # m, how closely polylines follow curves


@dataclass(frozen=True)
class Hit:
    """Something under the pointer.

    `kind` is "start_handle", "end_handle", "point", "notch", "edge", "line", "piece"
    or "attachment", or, from sewing.pick_seam, "seam".
    `id` is the ID of that thing, or of the edge for a handle.
    `fraction` is the position along the edge, for an edge or a notch.
    """

    kind: str
    id: str
    piece: str  # ID, or empty for a seam
    position: tuple[float, float]
    fraction: Optional[float] = None


def path_polyline(piece, edges):
    """Table-space polyline along connected edges, including both ends."""
    runs = [curves.flatten(editing.edge_curve(piece, e), TOLERANCE) for e in edges]
    points = np.concatenate([run[:-1] for run in runs] + [runs[-1][-1:]])
    return editing.to_table(piece, points)


def piece_bounds(piece):
    """Table-space corners of the box around a piece's outline."""
    boxes = [curves.bounds(editing.to_table(piece, editing.edge_curve(piece, e))) for e in piece.outline]
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def garment_bounds(garment, piece_ids=None):
    """Box around the given pieces, or all of them. None if there are none."""
    boxes = [piece_bounds(p) for p in garment.pieces if piece_ids is None or p.id in piece_ids]
    if not boxes:
        return None
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def contains(polygon, point):
    """Whether a closed polyline goes around a point an odd number of times."""
    return bool(polylines.contains(polygon, point))


def pick(garment, position, radius, selected=(), kinds=None):
    """Return the Hit nearest the pointer, or None.

    Small things win over large ones: handles, points, notches, edges, then
    the piece whose cloth is under the pointer. Only handles of edges in
    `selected` can be hit, because only those are shown. `kinds` limits the
    search to some kinds of Hit.
    """
    position = np.asarray(position, dtype=float)
    found = {}  # rank -> (distance, Hit)

    def offer(rank, kind, item_id, piece, where, fraction=None):
        if kinds is not None and kind not in kinds:
            return
        distance = float(np.hypot(*(where - position)))
        if distance <= radius and (rank not in found or distance < found[rank][0]):
            hit = Hit(kind, item_id, piece.id, (float(where[0]), float(where[1])), fraction)
            found[rank] = distance, hit

    wanted = set(kinds) if kinds is not None else {"start_handle", "end_handle", "point", "notch", "edge", "line", "piece"}
    inside = None
    for piece in reversed(garment.pieces):
        edges = {e.id: editing.to_table(piece, editing.edge_curve(piece, e)) for e in piece_edges(piece)}
        hull = np.concatenate(list(edges.values()))
        if (position < hull.min(axis=0) - radius).any() or (position > hull.max(axis=0) + radius).any():
            continue
        if wanted & {"start_handle", "end_handle"}:
            for edge_id, curve in edges.items():
                if edge_id in selected and not curves.is_line(curve):
                    offer(0, "start_handle", edge_id, piece, curve[1])
                    offer(0, "end_handle", edge_id, piece, curve[2])
        if "point" in wanted:
            for point_id, point in piece.points.items():
                offer(1, "point", point_id, piece, editing.to_table(piece, point))
        if "notch" in wanted:
            for notch in piece.notches:
                curve = edges[notch.edge]
                where = curves.evaluate(curve, float(curves.fraction_to_t(curve, notch.position)))
                offer(2, "notch", notch.id, piece, where, notch.position)
        if wanted & {"edge", "line"}:
            line_ids = {e.id: line.id for line in piece.lines for e in line.edges}
            for edge_id, curve in edges.items():
                if "edge" not in wanted and edge_id not in line_ids:
                    continue
                if (position < curve.min(axis=0) - radius).any() or (position > curve.max(axis=0) + radius).any():
                    continue
                t, where, _ = curves.nearest(curve, position)
                offer(3, "edge", edge_id, piece, where, t)
                if edge_id in line_ids and inside is None:
                    offer(4, "line", line_ids[edge_id], piece, where)
        if inside is None and (kinds is None or "piece" in kinds) and contains(path_polyline(piece, piece.outline), position):
            inside = piece
    if found:
        hit = found[min(found)][1]
        if hit.kind != "edge":
            return hit
        # Converted only now: it is the slowest step and needed once.
        piece, edge = garment.edge_owners()[hit.id]
        fraction = float(curves.t_to_fraction(editing.edge_curve(piece, edge), hit.fraction))
        return Hit("edge", hit.id, hit.piece, hit.position, fraction)
    if inside is not None:
        return Hit("piece", inside.id, inside.id, (float(position[0]), float(position[1])))
    return None


def pick_box(garment, corner, opposite, kinds=("point", "edge")):
    """IDs of the points, edges or pieces that lie completely inside a box."""
    low, high = np.minimum(corner, opposite), np.maximum(corner, opposite)

    def inside(box):
        return bool((box[0] >= low).all() and (box[1] <= high).all())

    result = set()
    for piece in garment.pieces:
        if "piece" in kinds and inside(piece_bounds(piece)):
            result.add(piece.id)
        if "point" in kinds:
            for point_id, point in piece.points.items():
                point = editing.to_table(piece, point)
                if inside((point, point)):
                    result.add(point_id)
        if "edge" in kinds:
            for edge in piece_edges(piece):
                if inside(curves.bounds(editing.to_table(piece, editing.edge_curve(piece, edge)))):
                    result.add(edge.id)
        if "line" in kinds:
            for line in piece.lines:
                boxes = [curves.bounds(editing.to_table(piece, editing.edge_curve(piece, e))) for e in line.edges]
                if inside((np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0))):
                    result.add(line.id)
    return result


def pick_attachment(garment, position):
    """Pick a held band inside its own cloth, newest first where bands overlap."""
    position = np.asarray(position, dtype=float)
    piece = next((p for p in reversed(garment.pieces)
                  if contains(path_polyline(p, p.outline), position)
                  and not any(contains(path_polyline(p, l.edges), position) for l in p.lines if l.hole)), None)
    if piece is None:
        return None
    local = editing.to_local(piece, position)
    edges = {e.id: e for e in piece_edges(piece)}
    for attachment in reversed(garment.attachments):
        for span in attachment.spans:
            if span.edge not in edges:
                continue
            curve = editing.edge_curve(piece, edges[span.edge])
            low, high = sorted(float(t) for t in curves.fraction_to_t(curve, [span.start, span.end]))
            _, _, distance = curves.nearest(curves.subcurve(curve, low, high), local)
            if distance <= attachment.width:
                return Hit("attachment", attachment.id, piece.id, tuple(float(v) for v in position))
    return None
