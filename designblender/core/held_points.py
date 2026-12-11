# SPDX-License-Identifier: Apache-2.0
"""Cloth points covered by held lines, in the flat pattern."""

import numpy as np

from . import curves, polylines
from .editing import edge_curve


def attachment_points(garment, mesh):
    """Return enabled attachment IDs and their particle indices in `mesh`.

    Spans reach only into their own piece. Indices are sorted and unique;
    frozen pieces are included, pieces that are off or absent are skipped.
    """
    enabled = [a for a in garment.attachments if a.enabled]
    if not enabled:
        return {}
    owners = garment.edge_owners()
    pieces = {pid: i for i, pid in enumerate(mesh.pieces)}
    result = {}
    for attachment in enabled:
        held = np.zeros(len(mesh.rest), bool)
        for span in attachment.spans:
            piece, edge = owners[span.edge]
            if piece.state == "off" or piece.id not in pieces:
                continue
            curve = edge_curve(piece, edge)
            low, high = curves.fraction_to_t(curve, sorted((span.start, span.end)))
            curve = curves.subcurve(curve, low, high)
            ids = np.flatnonzero(mesh.vertex_piece == pieces[piece.id])
            points = mesh.rest[ids]
            tolerance = min(1e-5, attachment.width / 100)
            path = curves.flatten(curve, tolerance)
            distance = np.empty(len(points))
            batch = max(1, 262144 // max(1, len(path) - 1))
            for start in range(0, len(points), batch):
                distance[start:start + batch] = polylines.distance_to_segments(points[start:start + batch], path[:-1], path[1:])
            covered = distance <= attachment.width + 1e-10
            # Only points at the boundary need the exact cubic distance.
            if len(curve) == 4:
                for i in np.flatnonzero(np.abs(distance - attachment.width) <= tolerance):
                    covered[i] = curves.nearest(curve, points[i])[2] <= attachment.width + 1e-10
            held[ids[covered]] = True
        if held.any():
            result[attachment.id] = np.flatnonzero(held)
    return result
