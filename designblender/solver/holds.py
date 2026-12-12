# SPDX-License-Identifier: Apache-2.0
"""Body springs measured per square meter of flat cloth."""

from dataclasses import dataclass

import numpy as np

from ..core.held_points import attachment_points
from ..core import curves, measure
from ..core.editing import edge_curve

DEFAULT_STIFFNESS = 30_000_000.0  # N/m³; firm hold compensates for few solver passes per step


@dataclass
class BodyHold:
    vertices: np.ndarray
    stiffness: np.ndarray  # N/m, including the area represented by each point
    reference: np.ndarray  # original placement; keep this when continuing a drape
    across: np.ndarray  # unit cloth direction perpendicular to the nearest held span


def _across(garment, mesh, positions, attachment, vertices):
    owners = garment.edge_owners()
    nearest = np.full(len(vertices), np.inf)
    locations = np.zeros((len(vertices), 2))
    tangents = np.zeros_like(locations)
    for span in attachment.spans:
        piece, edge = owners[span.edge]
        if piece.id not in mesh.pieces:
            continue
        own = np.flatnonzero(mesh.vertex_piece[vertices] == mesh.pieces.index(piece.id))
        curve = edge_curve(piece, edge)
        curve = curves.subcurve(curve, *curves.fraction_to_t(curve, sorted((span.start, span.end))))
        for i in own:
            t, point, distance = curves.nearest(curve, mesh.rest[vertices[i]])
            if distance < nearest[i]:
                nearest[i], locations[i], tangents[i] = distance, point, curves.tangent(curve, t)
    result = np.zeros((len(vertices), 3))
    for piece in np.unique(mesh.vertex_piece[vertices]):
        faces = mesh.triangles[mesh.triangle_piece == piece]
        a, b, c = (mesh.rest[faces[:, k]] for k in range(3))
        for i in np.flatnonzero(mesh.vertex_piece[vertices] == piece):
            foot, _ = measure.tri_closest_features(locations[i], a, b, c)
            face = faces[np.argmin(np.linalg.norm(foot - locations[i], axis=1))]
            flat, shape = mesh.rest[face], positions[face]
            weights = np.linalg.solve((flat[1:] - flat[0]).T, tangents[i])
            along = weights @ (shape[1:] - shape[0])
            normal = np.cross(shape[1] - shape[0], shape[2] - shape[0])
            across = np.cross(normal, along)
            result[i] = across / max(np.linalg.norm(across), 1e-30)
    return result


def vertex_areas(mesh):
    corners = mesh.rest[mesh.triangles]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    thirds = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 6
    area = np.zeros(len(mesh.rest))
    for k in range(3):
        np.add.at(area, mesh.triangles[:, k], thirds)
    return area


def body_holds(garment, mesh, positions):
    points = attachment_points(garment, mesh)
    if not points:
        return []
    area = vertex_areas(mesh)
    return [BodyHold(points[a.id], area[points[a.id]] * (DEFAULT_STIFFNESS if a.stiffness is None else a.stiffness),
                     np.array(positions[points[a.id]], copy=True),
                     _across(garment, mesh, positions, a, points[a.id]))
            for a in garment.attachments if a.id in points]
