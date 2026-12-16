# SPDX-License-Identifier: Apache-2.0
"""Light local meshes for rigid parts. Keep the original for fitting and baking."""

from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent
import numpy as np

from ..core import simplify
from . import game_mesh, state


def triangles(mesh):
    return len(mesh.loops) - 2 * len(mesh.polygons)


def choice(mesh, scale, spans):
    """Return the export mesh and, only if it needs reducing, a target."""
    light = mesh.designblender_light_mesh
    if light and light.polygons:
        return light, 0
    count = triangles(mesh)
    target = mesh.designblender_part_target
    if not target and count > 100:
        key = mesh.session_uid
        if key not in spans:
            points = game_mesh._array(mesh.vertices, 'co', 3, np.float32)
            spans[key] = np.ptp(points, axis=0)
        # Use the longest mounted dimension, including nonuniform scales.
        size = max(spans[key] * np.abs(scale))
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

    def build(self):
        mesh = game_mesh.build(self.source.name, self.points, self.faces, self.uvs)
        for material in self.source.materials:
            mesh.materials.append(material)
        mesh.polygons.foreach_set('material_index', self.slots)
        mesh.polygons.foreach_set('use_smooth', self.smooth)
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
    original = _corners(points, vertices, charts, flat, slots, target)
    faces = original[:, 0] // 3
    used, indices = np.unique(vertices.ravel()[original], return_inverse=True)
    return Reduced(mesh, points[used], indices.reshape(-1, 3), slots[faces], smooth[faces],
                   ((layer.name, uv[original]),) if layer else ())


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

    def collapse(uv, relax=False):
        corners, first = simplify.corners(ids, charts, uv)
        layout = np.zeros((len(first), 2)) if relax else uv[first]
        surface = simplify.Surface(corners.reshape(-1, 3), ids[first], layout, points, one, one * 0, one)
        reduced, = game_mesh._finish(simplify.levels(surface, [target], locked=locked))
        return first[reduced.triangles], ids[first]

    original, distinct = collapse(flat)
    if len(original) <= target or not flat.any():
        return original
    # The cloth reducer holds flat outlines nearly fixed. On a curved UV
    # island allow the boundary to move, still keeping the islands apart.
    # A pole can have a separate UV for every meridian. Hold it still but
    # let the surrounding ring lose edges.
    poles = np.flatnonzero(np.bincount(distinct) > 2)
    locked[poles] = True
    shared = flat.copy()
    at_pole = np.isin(ids, poles)
    shared[at_pole] = 0
    relaxed, _ = collapse(shared, relax=True)
    if len(relaxed) >= len(original):
        return original
    choices = {}
    for i in np.flatnonzero(at_pole):
        choices.setdefault((ids[i], charts[i]), []).append(i)
    # Pick the pole UV nearest the other two corners in this chart.
    for row, col in zip(*np.nonzero(at_pole[relaxed])):
        i = relaxed[row, col]
        edge = relaxed[row, [(col + 1) % 3, (col + 2) % 3]]
        candidates = choices[ids[i], charts[i]]
        delta = flat[candidates] - flat[edge].mean(axis=0)
        relaxed[row, col] = candidates[np.argmin((delta**2).sum(axis=1))]
    return relaxed


# Panel drawing can show the targets immediately. Measure difficult meshes
# after drawing, without creating scene objects or keeping Blender references.
preview_spans = {}
_counts = {}
_pending = set()


def preview(mesh, target):
    key = mesh.session_uid, target
    if key not in _counts:
        _pending.add(key)
        if not bpy.app.timers.is_registered(_measure):
            bpy.app.timers.register(_measure, first_interval=.2)
    return _counts.get(key)


def _measure():
    uid, target = _pending.pop()
    mesh = next((m for m in bpy.data.meshes if m.session_uid == uid), None)
    if mesh and triangles(mesh) > target and not mesh.is_editmode:
        _counts[uid, target] = len(reduce(mesh, target).faces)
        state.redraw(bpy.context)
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'FILE_BROWSER':
                    area.tag_redraw()
    return .01 if _pending else None


@persistent
def _changed(scene, graph):
    if (_counts or preview_spans) and graph.id_type_updated('MESH'):
        changed = {u.id.original.session_uid for u in graph.updates if isinstance(u.id, bpy.types.Mesh)}
        for uid in changed:
            preview_spans.pop(uid, None)
        for key in list(_counts):
            if key[0] in changed:
                del _counts[key]


@persistent
def clear(*_):
    preview_spans.clear()
    _counts.clear()
    _pending.clear()
    if bpy.app.timers.is_registered(_measure):
        bpy.app.timers.unregister(_measure)


def register():
    bpy.app.handlers.depsgraph_update_post.append(_changed)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.append(clear)


def unregister():
    clear()
    bpy.app.handlers.depsgraph_update_post.remove(_changed)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.remove(clear)
