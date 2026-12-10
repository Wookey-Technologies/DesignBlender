# SPDX-License-Identifier: Apache-2.0
"""Reads the avatar or any other object that cloth collides with."""

import bmesh
import numpy as np

from ..solver import Body


class BodyError(ValueError):
    """The object cannot be used as a body. The message says why."""


def read(context, obj):
    """The object as it looks now, with modifiers and pose, in world space."""
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    if not evaluated.is_evaluated:
        raise BodyError(f"{obj.name} is not in this scene or is disabled in viewports")
    bm = bmesh.new()
    try:
        mesh = evaluated.to_mesh()
        bm.from_mesh(mesh)
        evaluated.to_mesh_clear()
        if not bm.faces:
            raise BodyError(f"{obj.name} has no faces")
        count = [len(edge.link_faces) for edge in bm.edges]
        loose = sum(n < 2 for n in count)
        crowded = sum(n > 2 for n in count)
        if loose or crowded:
            raise BodyError(f"{obj.name} is not a closed surface: {loose} open edges, "
                            f"{crowded} shared by more than two faces")
        bm.transform(evaluated.matrix_world)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)  # outward, for every separate part
        bm.verts.index_update()
        positions = np.array([v.co for v in bm.verts])
        triangles = np.array([[corner.vert.index for corner in t] for t in bm.calc_loop_triangles()])
    finally:
        bm.free()
    return Body(positions, triangles)
