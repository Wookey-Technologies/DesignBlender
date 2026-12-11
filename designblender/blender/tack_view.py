# SPDX-License-Identifier: Apache-2.0
"""Tack marks in the 3D view, and the cloth or body under the pointer."""

from dataclasses import dataclass

import blf
import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..core import buttons, tacks
from . import cloth_drag, hidden_pieces, shape_object, state, surface_parts, tack_body

REACH = 14  # pixels
_prints = {}  # body fingerprints, for drawing
pending = None  # (first point in the scene, pointer in the region) while placing a tack


@dataclass
class Hit:
    distance: float
    point: np.ndarray
    piece: str = None  # None: the body
    flat: tuple = None
    side: str = 'front'  # the side seen
    body: tuple = None  # fingerprint, triangle and weights


def _along(origin, direction, corners):
    """(distance, triangle, weights) of every triangle the ray goes through."""
    a, u, v = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    p = np.cross(direction, v)
    det = np.einsum('ij,ij->i', u, p)
    with np.errstate(divide='ignore', invalid='ignore'):
        s = origin - a
        x = np.einsum('ij,ij->i', s, p) / det
        q = np.cross(s, u)
        y = np.einsum('ij,j->i', q, direction) / det
        t = np.einsum('ij,ij->i', v, q) / det
        found = np.flatnonzero((np.abs(det) > 1e-20) & (x >= 0) & (y >= 0) & (x + y <= 1) & (t > 0))
    return [(float(t[i]), int(i), np.array((1 - x[i] - y[i], x[i], y[i]))) for i in found]


def hits(context, event):
    """Everything under the pointer that can hold a tack, nearest first, or None off the view."""
    view = cloth_drag.view_at(context, event.mouse_x, event.mouse_y)
    if view is None:
        return None
    area, region, space = view
    origin, direction = (np.array(v, float) for v in cloth_drag.ray(region, space, event.mouse_x, event.mouse_y))
    root, result = state.root(context), []
    source = surface_parts._source(root)
    if source is not None and source.visible_get() and source.visible_in_viewport_get(area.spaces.active):
        surface = surface_parts._surface(source, context.evaluated_depsgraph_get(), both=True)
        for back, (own, rest, solid) in enumerate([surface[1:], surface.back] if surface is not None else []):
            if not len(solid):
                continue
            for distance, i, weights in _along(origin, direction, solid):
                facing = np.dot(np.cross(solid[i, 1] - solid[i, 0], solid[i, 2] - solid[i, 0]), direction) < 0
                result.append(Hit(distance, weights @ solid[i], surface[0][own[i]],
                                  tuple(float(v) for v in weights @ rest[i]), 'front' if facing != bool(back) else 'back'))
    target = context.scene.designblender.body
    if target is not None and target.visible_get() and target.visible_in_viewport_get(area.spaces.active):
        fingerprint, points, triangles = tack_body.surface(context, target)
        for distance, i, weights in _along(origin, direction, points[triangles]):
            result.append(Hit(distance, weights @ points[triangles[i]], body=(fingerprint, triangles[i], weights)))
    return sorted(result, key=lambda hit: hit.distance)


def _on_body(context, root, point):
    obj = context.scene.designblender.body
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get()) if obj is not None else None
    if evaluated is not None and evaluated.is_evaluated:
        mesh = evaluated.data
        key = obj.session_uid, len(mesh.vertices), len(mesh.loops), len(mesh.polygons)
        if key not in _prints:
            if len(_prints) > 8:
                _prints.clear()
            _prints[key] = tack_body.surface(context, obj)[0]
        if _prints[key] == point.mesh:
            corners = [evaluated.matrix_world @ mesh.vertices[i].co for i in point.vertices]
            return np.asarray(point.weights) @ np.array(corners)
    return np.array(shape_object.world_matrix(root) @ Vector(point.position))


def markers(context, garment, mesh=None, positions=None, root=None):
    """(tack, both places in the scene, both on screen) of each visible tack."""
    if not garment.tacks:
        return []
    root = root or state.root(context)
    obj = surface_parts._source(root) if root else None
    if obj is None or obj.mode != 'OBJECT' or not obj.visible_get() or not obj.visible_in_viewport_get(context.space_data):
        return []
    if mesh is None:
        surface = surface_parts._surface(obj, context.evaluated_depsgraph_get())
    else:
        surface = mesh.pieces, mesh.vertex_piece[mesh.triangles[:, 0]], mesh.rest[mesh.triangles], positions[mesh.triangles]
    if surface is None:
        return []
    places, hidden = {}, hidden_pieces.hidden(root)
    for piece in garment.pieces:
        if piece.state == 'off' or not piece.tack_points or piece.id in hidden:
            continue
        found = buttons._frames(surface, piece.id, [p.position for p in piece.tack_points])
        if found is not None:
            places.update((p.id, frame[0]) for p, frame, valid in zip(piece.tack_points, *found) if valid)
    result = []
    for tack in garment.tacks:
        if tack.a not in places or tack.b is not None and tack.b not in places:
            continue
        ends = np.array((places[tack.a], _on_body(context, root, tack.body) if tack.b is None else places[tack.b]))
        screen = [view3d_utils.location_3d_to_region_2d(context.region, context.region_data, Vector(p)) for p in ends]
        if None not in screen:
            result.append((tack, ends, np.array(screen)))
    return result


def near(screen, pointer):
    """Pixels from the pointer to a tack's line."""
    a, b = screen
    along = np.clip(np.dot(pointer - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
    return np.linalg.norm(a + along * (b - a) - pointer)


def shown(context):
    """Every garment whose tacks are drawn: (root, garment, mesh, positions)."""
    from . import simulate
    if simulate._operator is not None:
        return [(bpy.data.objects.get(m.root), m.garment, m.drag.mesh, m.drag.positions)
                for m in simulate._operator.members]
    root = state.root(context)
    return [(root, state.garment(context), None, None)] if root is not None else []


def _line(shader, points, color, width):
    shader.uniform_float('lineWidth', width)
    shader.uniform_float('color', color)
    flat = np.column_stack((np.asarray(points, np.float32), np.zeros(len(points), np.float32)))
    batch_for_shader(shader, 'LINE_STRIP', {'pos': flat}).draw(shader)


def draw():
    from . import tack_tools

    context = bpy.context
    if context.region_data is None or state.root(context) is None:
        return
    marks = [(root, *mark) for root, garment, mesh, positions in shown(context) if root is not None
             for mark in markers(context, garment, mesh, positions, root)]
    if not marks and pending is None:
        return
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    before = gpu.state.depth_test_get(), gpu.state.blend_get()
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('ALPHA')
    shader.bind()
    shader.uniform_float('viewportSize', (context.region.width, context.region.height))
    try:
        for root, tack, _, screen in marks:
            chosen = tack_tools.selected == (root.name, tack.id)
            color = (1, .75, .1, 1) if chosen else (.3, .85, 1, 1) if tack.b is None else (1, .55, .85, 1)
            _line(shader, screen, (.04, .04, .04, .9), 4)
            _line(shader, screen, color, 2)
            for place in screen:
                cross = np.array(((-5, -5), (5, 5), (5, -5), (-5, 5)))
                for width, shade in ((5, (.04, .04, .04, .9)), (2, color)):
                    _line(shader, place + cross[:2], shade, width)
                    _line(shader, place + cross[2:], shade, width)
            if chosen and tack.length:
                blf.size(0, 12)
                blf.enable(0, blf.SHADOW)
                blf.shadow(0, 3, 0, 0, 0, 1)
                blf.color(0, *color)
                blf.position(0, *(screen.mean(axis=0) + (10, -14)), 0)
                blf.draw(0, f'{tack.length * 1000:g} mm')
                blf.disable(0, blf.SHADOW)
                shader.bind()
        if pending is not None:
            start = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, Vector(pending[0]))
            if start is not None:
                _line(shader, (start, pending[1]), (1, .75, .1, 1), 2)
    finally:
        gpu.state.depth_test_set(before[0])
        gpu.state.blend_set(before[1])
