# SPDX-License-Identifier: Apache-2.0
"""Reads the avatar or any other object that cloth collides with."""

import numpy as np

from ..solver import Body


class BodyError(ValueError):
    """The object cannot be used as a body. The message says why."""


def read(context, obj):
    """The object as it looks now, with modifiers and pose, in world space."""
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        n, m = len(mesh.vertices), len(mesh.loop_triangles)
        points, triangles = np.empty(3 * n, np.float32), np.empty(3 * m, np.int32)
        mesh.vertices.foreach_get("co", points)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        world = np.array(evaluated.matrix_world)
    finally:
        evaluated.to_mesh_clear()
    if m == 0:
        raise BodyError(f"{obj.name} has no faces")
    points = points.reshape(n, 3) @ world[:3, :3].T + world[:3, 3]
    triangles = triangles.reshape(m, 3).astype(int)

    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    _, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if (count != 2).any():
        raise BodyError(f"{obj.name} is not a closed surface: {(count == 1).sum()} open edges, "
                        f"{(count > 2).sum()} shared by more than two faces")
    if len(np.unique(edges, axis=0)) != len(edges):
        raise BodyError(f"{obj.name} has faces pointing both in and out; recalculate its normals")
    a, b, c = (points[triangles[:, k]] - points.mean(axis=0) for k in range(3))
    if np.einsum("ij,ij->", a, np.cross(b, c)) < 0:
        triangles = triangles[:, ::-1]
    return Body(points, triangles)
