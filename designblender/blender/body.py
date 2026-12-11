# SPDX-License-Identifier: Apache-2.0
"""Reads the avatar or any other object that cloth collides with."""

import bmesh
import hashlib
from collections import OrderedDict
import numpy as np

from ..solver import Body
from . import collision_body

_cache = OrderedDict()


class BodyError(ValueError):
    """The object cannot be used as a body. The message says why."""


def read(context, obj, require_closed=True, report=None):
    """World-space collision copy, or the visible surface for measurements.

    `require_closed=False` reads the visible surface without adding caps.
    """
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    if not evaluated.is_evaluated:
        raise BodyError(f"{obj.name} is not in this scene or is disabled in viewports")
    mesh = evaluated.to_mesh()
    try:
        digest = hashlib.sha256()
        for collection, attribute, width, dtype in (
                (mesh.vertices, "co", 3, np.float32),
                (mesh.edges, "vertices", 2, np.int32),
                (mesh.loops, "vertex_index", 1, np.int32),
                (mesh.polygons, "loop_total", 1, np.int32)):
            values = np.empty(len(collection) * width, dtype=dtype)
            collection.foreach_get(attribute, values)
            digest.update(values.tobytes())
        digest.update(np.asarray(evaluated.matrix_world).tobytes())
        key = (obj.session_uid, require_closed, digest.digest())
        if key not in _cache:
            _cache[key] = _read(context, mesh, evaluated.matrix_world, obj.name, require_closed)
        _cache.move_to_end(key)
        while len(_cache) > 4:
            _cache.popitem(last=False)
        result, message, reported = _cache[key]
        if report is not None and message and not reported:
            report(message)
            _cache[key] = result, message, True
        return result
    finally:
        evaluated.to_mesh_clear()


def _read(context, mesh, matrix, name, closed):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if not bm.faces:
            raise BodyError(f"{name} has no faces. Choose a mesh with a surface.")
        bm.transform(matrix)
        if any(not np.isfinite(v.co).all() for v in bm.verts):
            raise BodyError(f"{name}, part with invalid coordinates: fix or delete its damaged vertices.")
        if closed:
            try:
                return collision_body.prepare(context, bm, name)
            except collision_body.PreparationError as error:
                raise BodyError(str(error)) from error
        count = [len(edge.link_faces) for edge in bm.edges]
        loose = sum(n < 2 for n in count)
        crowded = sum(n > 2 for n in count)
        if not loose and not crowded:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)  # outward, for every separate part
        bm.verts.index_update()
        positions = np.array([v.co for v in bm.verts])
        triangles = np.array([[corner.vert.index for corner in t] for t in bm.calc_loop_triangles()])
    finally:
        bm.free()
    return Body(positions, triangles), "", False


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
