# SPDX-License-Identifier: Apache-2.0
"""Blender's constrained Delaunay triangulation, as core.meshing wants it."""

from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt


def cdt(points, edges):
    result = delaunay_2d_cdt(
        [Vector(p) for p in points], [tuple(map(int, e)) for e in edges], [], 0, 1e-7)
    return [tuple(p) for p in result[0]], result[2], result[3]
