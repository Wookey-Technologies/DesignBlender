# SPDX-License-Identifier: Apache-2.0
"""Reads the avatar or any other object that cloth collides with."""

import bmesh
import hashlib
from collections import OrderedDict
import numpy as np
from mathutils import Matrix

from ..solver import Body
from . import collision_body

_cache = OrderedDict()


class BodyError(ValueError):
    """The object cannot be used as a body. The message says why."""


class AnimationBody:
    """Keep one cap recipe and winding for the entire evaluated animation."""

    def __init__(self, context, obj):
        self.name = obj.name
        positions, self.faces = self._evaluated(context, obj)
        self.count = len(positions)
        self.parts = []
        bm = bmesh.new()
        try:
            vertices = [bm.verts.new(p) for p in positions]
            for face in self.faces:
                bm.faces.new([vertices[i] for i in face])
            bm.verts.index_update()
            for faces in collision_body._parts(bm):
                source = list(dict.fromkeys(v.index for f in faces for v in f.verts))
                part = collision_body._copy(faces)
                try:
                    if any(len(e.link_faces) > 2 for e in part.edges):
                        raise BodyError(f"{self.name}: separate or repair faces that share more than two sides before animating.")
                    collision_body.recalculate(part)
                    open_triangles = collision_body.arrays(part).triangles
                    boundary = [e for e in part.edges if e.is_boundary]
                    bmesh.ops.holes_fill(part, edges=boundary, sides=0)
                    collision_body.recalculate(part)
                    size = float(np.ptp(positions[source], axis=0).max())
                    if size <= 1e-10:
                        raise BodyError(f"{self.name}: close or thicken its damaged surface before animating.")
                    sheet = (not collision_body._closed(part) or
                             abs(part.calc_volume()) <= sum(f.calc_area() for f in part.faces) * size * .01)
                    triangles = open_triangles if sheet else collision_body.solid_arrays(part, self.name).triangles
                    if sheet:
                        # Both sides and each boundary keep their original indices.
                        n = len(source)
                        sides = []
                        edges = {}
                        for tri in triangles:
                            for a, b in zip(tri, np.roll(tri, -1)):
                                edges.setdefault(tuple(sorted((a, b))), []).append((a, b))
                        for uses in edges.values():
                            if len(uses) == 1:
                                a, b = uses[0]
                                sides.extend(((b, a, a+n), (b, a+n, b+n)))
                        closed = np.concatenate((triangles, triangles[:, ::-1]+n,
                                                 np.asarray(sides, int).reshape(-1, 3)))
                    else:
                        closed = triangles
                    self.parts.append((np.asarray(source), triangles, closed, size / 2000 if sheet else 0))
                finally:
                    part.free()
            if not self.parts:
                raise BodyError(f"{self.name} has no faces. Choose a mesh with a surface.")
        except collision_body.PreparationError as error:
            raise BodyError(str(error)) from error
        finally:
            bm.free()
        self.initial = self._prepare(positions)

    def _evaluated(self, context, obj):
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        if not evaluated.is_evaluated:
            raise BodyError(f"{self.name} is disabled in viewports.")
        mesh = evaluated.to_mesh()
        try:
            points = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get('co', points)
            matrix = np.asarray(evaluated.matrix_world)
            points = points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            if not np.isfinite(points).all():
                raise BodyError(f"{self.name} has invalid coordinates.")
            return points, tuple(tuple(f.vertices) for f in mesh.polygons)
        finally:
            evaluated.to_mesh_clear()

    def _prepare(self, positions):
        points, faces, offset = [], [], 0
        for source, triangles, closed, thickness in self.parts:
            part = positions[source]
            if thickness:
                normals = np.zeros_like(part)
                corners = part[triangles]
                face_n = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
                for k in range(3):
                    np.add.at(normals, triangles[:, k], face_n)
                normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-30)
                part = np.concatenate((part + normals * thickness, part - normals * thickness))
            points.append(part)
            faces.append(closed + offset)
            offset += len(part)
        return Body(np.concatenate(points), np.concatenate(faces))

    def read(self, context, obj):
        positions, faces = self._evaluated(context, obj)
        if len(positions) != self.count or faces != self.faces:
            raise BodyError(f"{self.name} changed its topology at frame {context.scene.frame_current}. "
                            "Keep the same points and faces throughout the animation.")
        return self._prepare(positions)


def read(context, obj, require_closed=True, report=None, *, repeat_report=False, local=False):
    """Collision copy in world space, or in object space for old drape records.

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
        # Keep the evaluated shape separate from the object's placement so
        # an outfit can move with its body without losing its wear order.
        matrix = Matrix.Identity(4) if local else evaluated.matrix_world
        frame = digest.hexdigest(), np.array(matrix)
        digest.update(frame[1].tobytes())
        key = (obj.session_uid, require_closed, digest.digest())
        if key not in _cache:
            surface, message, reported = _read(context, mesh, matrix, obj.name, require_closed)
            surface.contact_frame = frame
            # Blender can enumerate identical polygons in different orders.
            # Contact normals and BVH ties depend on face order. Keep the
            # original rows for saved fingerprints and the winding for contact.
            faces = surface.triangles
            keys = np.sort(faces, axis=1)
            surface.collision_order = np.lexsort((*faces.T[::-1], *keys.T[::-1]))
            _cache[key] = surface, message, reported
        _cache.move_to_end(key)
        while len(_cache) > 4:
            _cache.popitem(last=False)
        result, message, reported = _cache[key]
        if report is not None and message and (repeat_report or not reported):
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
            collision_body.recalculate(bm)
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
