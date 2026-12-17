# SPDX-License-Identifier: Apache-2.0
"""Light local meshes for rigid parts. Keep the original for fitting and baking."""

from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent
import numpy as np

from ..core import simplify
from . import game_mesh


def triangles(mesh):
    return len(mesh.loops) - 2 * len(mesh.polygons)


def face_bounds(points, corners):
    """Loose edges and vertices are left out of the GLB."""
    used = np.zeros(len(points), bool)
    used[corners] = True
    if not used.all():
        points = points[used]
    return np.array([points.min(axis=0), points.max(axis=0)], float)


def bounds(mesh, cache):
    """Share local bounds between automatic detail and the part anchor."""
    if isinstance(mesh, Reduced):
        # Reduction already removes unused vertices.
        if mesh not in cache:
            cache[mesh] = np.array([mesh.points.min(axis=0), mesh.points.max(axis=0)])
        return cache[mesh]
    key = mesh.session_uid
    if key not in cache:
        points = game_mesh._array(mesh.vertices, 'co', 3, np.float32)
        corners = game_mesh._array(mesh.loops, 'vertex_index', 1, np.int32)
        cache[key] = face_bounds(points, corners)
    return cache[key]


def choice(mesh, scale, cache):
    """Return the export mesh and, only if it needs reducing, a target."""
    light = mesh.designblender_light_mesh
    if light and light.polygons:
        return light, 0
    count = triangles(mesh)
    target = mesh.designblender_part_target
    if not target and count > 100:
        low, high = bounds(mesh, cache)
        # Use the longest mounted dimension, including nonuniform scales.
        # Round away float32 noise in both the coordinates and the scale.
        size = round(float(max((high - low) * np.abs(scale))), 7)
        target = (100, 148, 256, 512)[np.searchsorted((.01, .02, .04), size, side='right')]
    return mesh, target if target < count else 0


@dataclass(eq=False)
class Reduced:
    source: bpy.types.Mesh
    points: np.ndarray
    faces: np.ndarray
    slots: np.ndarray
    smooth: np.ndarray
    uvs: tuple
    normals: np.ndarray | None

    def build(self):
        mesh = game_mesh.build(self.source.name, self.points, self.faces, self.uvs)
        for material in self.source.materials:
            mesh.materials.append(material)
        mesh.polygons.foreach_set('material_index', self.slots)
        mesh.polygons.foreach_set('use_smooth', self.smooth)
        mesh.update()
        if self.normals is not None:
            # Store vectors directly. Packing split normals again in the
            # new face frames loses precision near the back of a face.
            normals = self.normals.copy()
            if not self.source.has_custom_normals:
                flat = ~self.smooth.repeat(3)
                normals[flat] = game_mesh._array(mesh.corner_normals, 'vector', 3, np.float32)[flat]
            attr = mesh.attributes.new('custom_normal', 'FLOAT_VECTOR', 'CORNER')
            attr.data.foreach_set('vector', normals.ravel())
            mesh.update()
        return mesh


def reduce(mesh, target):
    """Keep UV seams and material boundaries as separate charts of the same surface."""
    points = game_mesh._array(mesh.vertices, 'co', 3, np.float32).astype(float)
    vertices, loops, polygons = game_mesh._triangles(mesh)
    slots = game_mesh._array(mesh.polygons, 'material_index', 1, np.int32)[polygons]
    smooth = game_mesh._array(mesh.polygons, 'use_smooth', 1, bool)[polygons]
    layer = next((layer for layer in mesh.uv_layers if layer.active_render), None)
    flat = np.zeros((vertices.size, 2))
    if layer:
        uv = game_mesh._array(layer.uv, 'vector', 2, np.float32)[loops.ravel()]
        # Measure UV error at the scale of the part, in meters.
        flat = uv.astype(float) * (np.ptp(points, axis=0).max() / max(np.ptp(uv, axis=0).max(), 1e-12))
    charts = (slots * 2 + smooth).repeat(3)
    normals = None
    if mesh.has_custom_normals or (smooth.any() and 'sharp_edge' in mesh.attributes):
        normals = game_mesh._array(mesh.corner_normals, 'vector', 3, np.float32)[loops.ravel()]
        # Flat faces need no split unless the maker supplied normals.
        splits = normals.copy()
        if not mesh.has_custom_normals:
            splits[~smooth.repeat(3)] = 0
        elif not smooth.all() and mesh.attributes['custom_normal'].data_type == 'INT16_2D':
            # On flat faces Blender packs the same normal in different
            # frames. Ignore sub-degree differences from that conversion.
            _, first, at = np.unique(vertices.ravel(), return_index=True, return_inverse=True)
            reference = normals[first][at]
            same = ~smooth.repeat(3) & ((normals * reference).sum(axis=1) > np.cos(np.deg2rad(1)))
            splits[same] = reference[same]
        charts = np.column_stack((charts, splits))
    original = _corners(points, vertices, charts, flat, slots, target)
    _counts[mesh.session_uid, target] = len(original)
    faces = original[:, 0] // 3
    used, indices = np.unique(vertices.ravel()[original], return_inverse=True)
    return Reduced(mesh, points[used], indices.reshape(-1, 3), slots[faces], smooth[faces],
                   ((layer.name, uv[original]),) if layer else (),
                   normals[original.ravel()] if normals is not None else None)


def _corners(points, vertices, charts, flat, slots, target):
    """Return indices into the source triangle corners, including at UV seams."""
    # Keep the local extents, including the back that rests on the cloth.
    locked = np.zeros(len(points), bool)
    locked[points.argmin(axis=0)] = True
    locked[points.argmax(axis=0)] = True
    if np.ptp(slots):
        # Even an inlay a single triangle across must keep its material.
        _, keep = np.unique(slots, return_index=True)
        locked[vertices[keep]] = True
    one = np.ones(len(vertices))
    ids = vertices.ravel()

    # Keep even small splits in the render UVs and corner normals distinct.
    key = np.column_stack((ids, charts, flat))
    _, first, corners = np.unique(key, axis=0, return_index=True, return_inverse=True)
    surface = simplify.Surface(corners.reshape(-1, 3), ids[first], flat[first], points, one, one * 0, one)
    reduced, = game_mesh._finish(simplify.levels(surface, [target], locked=locked, rigid=True))
    return first[reduced.triangles]


# Preview targets until export has measured the mesh. A reduction can take
# seconds, even if it runs in a timer after the panel has finished drawing.
preview_bounds = {}
_counts = {}


def preview(mesh, target):
    return _counts.get((mesh.session_uid, target))


@persistent
def _changed(scene, graph):
    if (_counts or preview_bounds) and graph.id_type_updated('MESH'):
        changed = {u.id.original.session_uid for u in graph.updates if isinstance(u.id, bpy.types.Mesh)}
        for uid in changed:
            preview_bounds.pop(uid, None)
        for key in list(_counts):
            if key[0] in changed:
                del _counts[key]


@persistent
def clear(*_):
    preview_bounds.clear()
    _counts.clear()


def register():
    bpy.app.handlers.depsgraph_update_post.append(_changed)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.append(clear)


def unregister():
    clear()
    bpy.app.handlers.depsgraph_update_post.remove(_changed)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.remove(clear)
