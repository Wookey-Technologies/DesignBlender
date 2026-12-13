# SPDX-License-Identifier: Apache-2.0
"""Pick the displayed cloth and hold a small patch in the view's plane."""

import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector, geometry

from ..core import cloth_scale


def view_at(context, x, y):
    """The 3D window region under window coordinates, excluding its controls."""
    for area in context.window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        regions = [r for r in area.regions
                   if r.x <= x < r.x + r.width and r.y <= y < r.y + r.height]
        if any(r.type != "WINDOW" for r in regions):
            return None
        for region in regions:
            with context.temp_override(area=area, region=region):
                return area, region, context.region_data
    return None


def ray(region, view, x, y):
    point = x - region.x, y - region.y
    return (view3d_utils.region_2d_to_origin_3d(region, view, point),
            view3d_utils.region_2d_to_vector_3d(region, view, point))


def visible_hit(obj, matrix, viewport, depsgraph):
    """Instances belong to the view through their parent, not their source."""
    if obj.matrix_world == matrix and obj.visible_in_viewport_get(viewport):
        return True
    return any(instance.is_instance and instance.object.original == obj
               and instance.matrix_world == matrix
               and instance.parent.original.visible_in_viewport_get(viewport)
               for instance in depsgraph.object_instances)


def flat_point(mesh, triangle, positions, point):
    corners = mesh.triangles[triangle]
    pattern = geometry.barycentric_transform(
        Vector(point), *(Vector(p) for p in positions[corners]),
        *(Vector((p[0], p[1], 0)) for p in mesh.rest[corners]))
    return np.array(pattern)[:2]


def patch(mesh, locked, triangle, positions, point):
    """Points within 2 working cm in this piece's pattern, and their starting offsets."""
    corners = mesh.triangles[triangle]
    pattern = flat_point(mesh, triangle, positions, point)
    distance = np.linalg.norm(mesh.rest - pattern, axis=1)
    own = (mesh.vertex_piece == mesh.vertex_piece[corners[0]]) & ~locked
    vertices = np.flatnonzero(own & (distance <= .02 * cloth_scale.mesh_unit(mesh)))
    if not len(vertices) and own[corners].any():  # coarse cloth can have no point inside
        available = corners[own[corners]]
        vertices = available[[np.argmin(distance[available])]]
    return vertices, positions[vertices] - np.array(point)


def hit(context, event, obj):
    from . import simulate
    member = simulate.member(obj.parent)
    if member and getattr(member, 'pending', False):
        return None  # the visible faces still belong to the previous drape
    view = view_at(context, event.mouse_x, event.mouse_y)
    if view is None or not obj.visible_get() or not obj.visible_in_viewport_get(view[0].spaces.active):
        return None
    area, region, space = view
    origin, direction = ray(region, space, event.mouse_x, event.mouse_y)
    depsgraph = context.evaluated_depsgraph_get()
    while True:
        hit, point, _, face, found, matrix = context.scene.ray_cast(depsgraph, origin, direction)
        if not hit or visible_hit(found, matrix, area.spaces.active, depsgraph):
            break
        # Scene rays also hit objects excluded from this view.
        following = point + direction * 1e-5
        if following == origin:
            return None
        origin = following
    if not hit or found != obj or face < 0:
        return None
    return view, point, face


class Drag:
    def __init__(self, runner, mesh, locked, positions):
        self.runner, self.mesh, self.locked = runner, mesh, locked
        self.positions = positions
        self.held = False

    def press(self, context, event, obj):
        found = hit(context, event, obj)
        if found is None:
            return False
        (area, region, space), point, face = found
        if face >= len(self.mesh.triangles):
            return False
        vertices, offsets = patch(self.mesh, self.locked, face, self.positions, point)
        if not len(vertices):
            return False
        self.area, self.region, self.view = area, region, space
        self.point = point
        self.target = np.array(point)
        self.pattern = flat_point(self.mesh, face, self.positions, point)
        self.piece = self.mesh.pieces[self.mesh.vertex_piece[self.mesh.triangles[face, 0]]]
        self.normal = space.view_rotation @ Vector((0, 0, 1))
        self.vertices, self.offsets = vertices, offsets
        self.held = True
        self.runner.grab(vertices, offsets + np.array(point))
        return True

    def move(self, context, event):
        if (not 0 <= event.mouse_x < context.window.width
                or not 0 <= event.mouse_y < context.window.height
                or self.area not in context.window.screen.areas[:]
                or self.area.type != "VIEW_3D" or self.region not in self.area.regions[:]):
            self.release()
            return
        origin, direction = ray(self.region, self.view, event.mouse_x, event.mouse_y)
        point = geometry.intersect_line_plane(origin, origin + direction, self.point, self.normal)
        if point is not None:
            self.target = np.array(point)
            self.runner.grab(self.vertices, self.offsets + np.array(point))

    def release(self):
        if self.held:
            self.runner.release()
            self.held = False
