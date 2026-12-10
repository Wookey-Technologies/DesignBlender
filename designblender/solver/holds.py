# SPDX-License-Identifier: Apache-2.0
"""Body springs measured per square meter of flat cloth."""

from dataclasses import dataclass

import numpy as np

from ..core.held_points import attachment_points

DEFAULT_STIFFNESS = 30_000_000.0  # N/m³; measured with a heavy skirt at 10 and 20 mm


@dataclass
class BodyHold:
    vertices: np.ndarray
    stiffness: np.ndarray  # N/m, including the area represented by each point
    reference: np.ndarray  # original placement; keep this when continuing a drape


def body_holds(garment, mesh, positions):
    points = attachment_points(garment, mesh)
    if not points:
        return []
    corners = mesh.rest[mesh.triangles]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    thirds = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 6
    area = np.zeros(len(mesh.rest))
    for k in range(3):
        np.add.at(area, mesh.triangles[:, k], thirds)
    return [BodyHold(points[a.id], area[points[a.id]] * (DEFAULT_STIFFNESS if a.stiffness is None else a.stiffness),
                     np.array(positions[points[a.id]], copy=True))
            for a in garment.attachments if a.id in points]
