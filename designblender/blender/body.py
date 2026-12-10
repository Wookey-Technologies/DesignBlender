# SPDX-License-Identifier: Apache-2.0
"""Reads the avatar or any other object that cloth collides with."""

import bmesh
import numpy as np

from ..solver import Body


class BodyError(ValueError):
    """The object cannot be used as a body. The message says why."""


def read(context, obj, require_closed=True):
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
        if require_closed and (loose or crowded):
            raise BodyError(f"{obj.name} is not a closed surface: {loose} open edges, "
                            f"{crowded} shared by more than two faces")
        bm.transform(evaluated.matrix_world)
        if not loose and not crowded:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)  # outward, for every separate part
        bm.verts.index_update()
        positions = np.array([v.co for v in bm.verts])
        triangles = np.array([[corner.vert.index for corner in t] for t in bm.calc_loop_triangles()])
    finally:
        bm.free()
    return Body(positions, triangles)


def _slice_y(verts, tris, z):
    """Y coordinates where mesh edges cross the horizontal plane at `z`."""
    edges = tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    za, zb = verts[edges[:, 0], 2], verts[edges[:, 1], 2]
    cross = ((za <= z) & (zb > z)) | ((zb <= z) & (za > z))
    if not np.any(cross):
        return np.empty(0, dtype=float)
    a, b = edges[cross, 0], edges[cross, 1]
    t = (z - verts[a, 2]) / (verts[b, 2] - verts[a, 2])
    return verts[a, 1] + t * (verts[b, 1] - verts[a, 1])


def facing(positions, triangles):
    """Return +1 if a standing body faces +Y, or -1 if it faces -Y.

    Decides from the feet: toes reach further from the ankle than heels.
    """
    verts = np.asarray(positions, dtype=float)
    tris = np.asarray(triangles, dtype=int)
    if len(verts) == 0 or len(tris) == 0:
        raise BodyError("Body has no geometry to find which way it faces")
    surface = verts[np.unique(tris)]
    z_min, z_max = float(surface[:, 2].min()), float(surface[:, 2].max())
    height = z_max - z_min
    if height <= 1e-6:
        raise BodyError("Body is flat; cannot find which way it faces")

    foot_parts = [surface[surface[:, 2] <= z_min + 0.045 * height, 1]]
    for frac in (0.01, 0.02, 0.03, 0.04):
        ys = _slice_y(verts, tris, z_min + frac * height)
        if len(ys):
            foot_parts.append(ys)
    foot_y = np.concatenate([p for p in foot_parts if len(p)])
    foot_min, foot_max = float(foot_y.min()), float(foot_y.max())

    ankle_mids = []
    for frac in (0.07, 0.08, 0.09, 0.10, 0.11):
        ys = _slice_y(verts, tris, z_min + frac * height)
        if len(ys):
            ankle_mids.append(0.5 * (float(ys.min()) + float(ys.max())))
    if not ankle_mids:
        band = surface[(surface[:, 2] >= z_min + 0.06 * height) & (surface[:, 2] <= z_min + 0.14 * height), 1]
        ankle_y = 0.5 * (float(band.min()) + float(band.max())) if len(band) else 0.5 * (foot_min + foot_max)
    else:
        ankle_y = float(np.median(ankle_mids))

    plus_reach = foot_max - ankle_y
    minus_reach = ankle_y - foot_min
    return 1 if plus_reach >= minus_reach else -1
