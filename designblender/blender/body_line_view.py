# SPDX-License-Identifier: Apache-2.0
"""Surface lines, cloth choices and a visible, movable mirror plane."""

import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..core import body_lines
from . import body_lines as store

preview = None


def screen(context, point):
    return view3d_utils.location_3d_to_region_2d(context.region, context.region_data, Vector(point))


def ray_at(context, obj, xy):
    origin = view3d_utils.region_2d_to_origin_3d(context.region, context.region_data, xy)
    direction = view3d_utils.region_2d_to_vector_3d(context.region, context.region_data, xy)
    return store.ray(context, obj[store.BODY], origin, direction)


def hit(context, obj, event):
    return ray_at(context, obj, (event.mouse_region_x, event.mouse_region_y))


def visible(context, obj, spot, xy):
    front = ray_at(context, obj, xy)
    return front is not None and np.linalg.norm(front[1] - spot[1]) < .0005


def target(context, obj, drawing, event):
    """Snap only to visible nearby points and curves on the clicked surface."""
    at = hit(context, obj, event)
    if at is None:
        return None, None
    surface = store.surface(context, obj[store.BODY])
    plane = store.plane(obj)
    pointer = np.array((event.mouse_region_x, event.mouse_region_y))
    if not event.ctrl:
        candidates = []
        for name, point in body_lines.spots(drawing, surface, plane).items():
            xy = screen(context, point[1])
            if xy is not None and np.linalg.norm(np.array(xy) - pointer) < 12 and visible(context, obj, point, xy):
                candidates.append((float(np.linalg.norm(np.array(xy) - pointer)), name, point))
        if candidates:
            _, name, point = min(candidates, key=lambda item: item[0])
            return point, name
        for line, runs in body_lines.traces(drawing, surface, plane).items():
            for run in runs:
                _, segment, spot = body_lines.nearest_on(run.trace, at[1])
                xy = screen(context, spot[1])
                if (xy is not None and np.linalg.norm(np.array(xy) - pointer) < 10
                        and visible(context, obj, spot, xy)):
                    name = body_lines.insert(drawing, surface, line, run, segment, spot, plane)
                    return spot, name
    return at, None


def draw():
    context = bpy.context
    obj = store.current(context)
    if (context.region_data is None or obj is None or not obj.visible_get()
            or not obj[store.BODY].visible_get() or not context.space_data.overlay.show_overlays):
        return
    try:
        found = store.found(context, obj)
        surface = found.surface
        drawing = preview[1] if preview is not None and preview[0] == obj else found.drawing
        plane = store.plane(obj)
        runs = body_lines.traces(drawing, surface, plane) if preview else found.runs
        spots = body_lines.spots(drawing, surface, plane) if preview else found.spots
    except (ValueError, ReferenceError):
        return
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    line_shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    depth, blend = gpu.state.depth_test_get(), gpu.state.blend_get()
    gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.blend_set('ALPHA')

    def paint(kind, points, color):
        active = line_shader if kind == 'LINE_STRIP' else shader
        active.bind()
        active.uniform_float('color', color)
        if active is line_shader:
            active.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
            active.uniform_float('lineWidth', 3)
        batch_for_shader(active, kind, {'pos': np.asarray(points, np.float32)}).draw(active)

    try:
        if obj[store.MIRROR] or any(line.mirror for line in drawing.lines.values()):
            normal = plane.normal
            u = np.cross(normal, (0, 0, 1) if abs(normal[2]) < .9 else (0, 1, 0))
            u /= np.linalg.norm(u)
            v = np.cross(normal, u)
            corners = np.array([plane.center + surface.size * .55 * (a * u + b * v)
                                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            paint('TRIS', corners[[0, 1, 2, 0, 2, 3]], (.25, .65, 1, .07))
            paint('LINE_STRIP', corners[[0, 1, 2, 3, 0]], (.3, .7, 1, .7))
        if found.regions is not None and found.chosen and not preview:
            cut = found.regions.cut
            faces = cut.triangles[np.isin(found.regions.labels, list(found.chosen))]
            points = cut.vertices + .0003 * cut.normals
            paint('TRIS', points[faces].reshape(-1, 3), (.2, .8, .6, .3))
        for rows in runs.values():
            for run in rows:
                offset = np.array([surface.normal((int(run.trace.faces[min(k, len(run.trace.faces) - 1)]), p))
                                   for k, p in enumerate(run.trace.points)]) * .0004
                paint('LINE_STRIP', run.trace.points + offset, (1, .65, .15, 1))
        gpu.state.depth_test_set('NONE')
        angles = np.linspace(0, 2 * np.pi, 17)
        for at in spots.values():
            xy = screen(context, at[1])
            if xy is None or not visible(context, obj, at, xy):
                continue
            center = Vector(at[1])
            beside = view3d_utils.region_2d_to_location_3d(context.region, context.region_data, xy + Vector((5, 0)), center)
            radius = (beside - center).length
            u = np.array(context.region_data.view_rotation @ Vector((radius, 0, 0)))
            v = np.array(context.region_data.view_rotation @ Vector((0, radius, 0)))
            ring = np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
            for scale, color in ((1, (.025, .025, .025, 1)), (.65, (1, .85, .4, 1))):
                p = np.array(center) + ring * scale
                disk = np.array([[center, a, b] for a, b in zip(p[:-1], p[1:])]).reshape(-1, 3)
                paint('TRIS', disk, color)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)
