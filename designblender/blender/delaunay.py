# SPDX-License-Identifier: Apache-2.0
"""Blender's constrained Delaunay triangulation, as core.meshing wants it."""

from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

import numpy as np

_EPSILON = 1e-7


def cdt(points, edges):
    result = delaunay_2d_cdt(
        [Vector(p) for p in points], [tuple(map(int, e)) for e in edges], [], 0, _EPSILON)
    out = np.array(result[0], dtype=float).reshape(-1, 2)
    faces = np.array(result[2], dtype=int).reshape(-1, 3)
    a, b, c = (out[faces[:, k]] for k in range(3))
    u, v = b - a, c - a
    longest = np.maximum.reduce([np.linalg.norm(e, axis=1) for e in (u, v, c - b)])
    area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    # Float conversion can leave sliver faces between collinear edge samples.
    faces = faces[area > _EPSILON * longest]
    return out, faces, result[3]
