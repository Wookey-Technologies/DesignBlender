# SPDX-License-Identifier: Apache-2.0
"""Keeps the garment lines drawn on a body, and reads the body's posed surface.

The lines live on their own Empty, so neither the body nor the garment
document changes. The Empty's place is also the mirror plane: its local X
axis points across the plane.
"""

import bpy
from bpy.app.handlers import persistent
from bpy.props import PointerProperty
from bpy.types import Object
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from ..core import body_lines, body_pattern, body_surface
from ..core.body_surface import SurfaceError
from .delaunay import cdt

PROPERTY = "designblender_body_lines"
BODY = "designblender_body"
MIRROR = "designblender_mirror"
MAX_FACES = 200000

_surfaces = {}  # body session ID: (surface, BVH)
_found = {}     # lines session ID: what was found for the current lines


def is_lines(obj):
    return obj is not None and PROPERTY in obj


def find(body):
    """The lines drawn on a body, or None."""
    return next((obj for obj in bpy.context.scene.objects if is_lines(obj) and obj.get(BODY) == body), None)


def current(context):
    """The lines being worked on: those of the last body drawn on."""
    obj = context.scene.designblender_lines
    return obj if is_lines(obj) and obj.get(BODY) is not None and obj.name in context.scene.objects else None


def surface(context, body):
    """The body's visible surface in world meters, welded and facing out."""
    cached = _surfaces.get(body.session_uid)
    if cached is not None:
        return cached[0]
    evaluated = body.evaluated_get(context.evaluated_depsgraph_get())
    if not evaluated.is_evaluated:
        raise SurfaceError(f"{body.name} is disabled in viewports")
    mesh = evaluated.to_mesh()
    try:
        vertices = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", vertices)
        mesh.calc_loop_triangles()
        triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        world = np.asarray(evaluated.matrix_world, float)
    finally:
        evaluated.to_mesh_clear()
    triangles = triangles.reshape(-1, 3).astype(int)
    vertices = vertices.reshape(-1, 3).astype(float) @ world[:3, :3].T + world[:3, 3]
    if not len(triangles):
        raise SurfaceError(f"{body.name} has no faces to draw on")
    if len(triangles) > MAX_FACES:
        raise SurfaceError(f"{body.name} has {len(triangles):,} triangles; draw on a copy with at most "
                           f"{MAX_FACES:,}, for example with a Decimate modifier")
    if not np.isfinite(vertices).all() or abs(np.linalg.det(world[:3, :3])) < 1e-18:
        raise SurfaceError(f"{body.name} has a zero scale or invalid points; fix it first")
    if np.linalg.det(world[:3, :3]) < 0:
        triangles = triangles[:, ::-1]
    triangles = body_surface.face_outward(vertices, body_surface.weld(vertices, triangles))
    tree = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)

    def nearest(position):
        point, _, face, _ = tree.find_nearest(Vector(position))
        return face, np.array(point)

    result = body_surface.Surface(vertices, triangles, nearest)
    _surfaces[body.session_uid] = result, tree
    return result


def ray(context, body, origin, direction):
    """The spot where a view ray meets the body, or None."""
    surface(context, body)
    point, _, face, _ = _surfaces[body.session_uid][1].ray_cast(Vector(origin), Vector(direction))
    return None if point is None else (face, np.array(point))


def create(context, body):
    """Start a drawing on a body, with a mirror plane found from its shape."""
    on = surface(context, body)
    axis = body.matrix_world.to_3x3() @ Vector((1, 0, 0))
    center, normal, error = body_surface.mirror_plane(on.vertices, on.triangles, on.nearest, (axis,))
    obj = bpy.data.objects.new(f"{body.name} Lines", None)
    obj[PROPERTY] = body_lines.dumps(body_lines.Drawing())
    obj[BODY] = body
    obj[MIRROR] = error < .01
    obj.empty_display_type = "PLAIN_AXES"
    obj.empty_display_size = on.size * .05
    collections = {context.scene.collection, *context.scene.collection.children_recursive}
    for collection in body.users_collection:
        if collection.library is None and collection in collections:
            collection.objects.link(obj)
            break
    else:
        context.scene.collection.objects.link(obj)
    obj.parent = body
    obj.matrix_parent_inverse = body.matrix_world.inverted_safe()
    obj.matrix_basis = Matrix.Translation(center) @ Vector((1, 0, 0)).rotation_difference(
        Vector(normal)).to_matrix().to_4x4()
    context.scene.designblender_lines = obj
    context.view_layer.update()
    return obj


def load(obj):
    return body_lines.loads(obj[PROPERTY])


def save(obj, drawing):
    obj[PROPERTY] = body_lines.dumps(drawing)
    _found.pop(obj.session_uid, None)


def plane(obj):
    """The plane used by saved mirrored lines, also when new lines are one-sided."""
    return shown_plane(obj)


def shown_plane(obj):
    world = obj.matrix_world
    normal = world.inverted_safe().transposed().to_3x3() @ Vector((1, 0, 0))
    return body_lines.Plane(world.translation, normal if normal.length > 1e-9 else (1, 0, 0))


class Found:
    """The surface, lines and regions of a drawing, worked out once."""

    def __init__(self, context, obj):
        self.text, self.matrix = obj[PROPERTY], obj.matrix_world.copy()
        self.drawing = load(obj)
        self.surface = surface(context, obj[BODY])
        self.plane = plane(obj)
        self.error = ""
        self.regions, self.chosen = None, {}
        self.spots = body_lines.spots(self.drawing, self.surface, self.plane)
        self.runs = {}
        for line_id in self.drawing.lines:
            try:
                self.runs[line_id] = body_lines.trace_line(self.drawing, self.surface, line_id, self.spots, self.plane)
            except SurfaceError as error:
                self.error = str(error)
        try:
            if self.drawing.lines and not self.error:
                self.regions = body_pattern.regions(self.surface, self.drawing, self.plane, cdt)
                self.chosen = body_pattern.picked(self.surface, self.drawing, self.plane, self.regions)
        except SurfaceError as error:
            self.error = str(error)


def found(context, obj):
    result = _found.get(obj.session_uid)
    key = bool(obj[MIRROR])
    if (result is None or result[0] != key or result[1].text != obj[PROPERTY]
            or result[1].matrix != obj.matrix_world or result[1].surface is not surface(context, obj[BODY])):
        result = key, Found(context, obj)
        _found[obj.session_uid] = result
    return result[1]


@persistent
def _changed(scene, depsgraph):
    if not _surfaces:
        return
    updated = {u.id.original.session_uid for u in depsgraph.updates
               if isinstance(u.id, Object) and (u.is_updated_geometry or u.is_updated_transform)}
    for uid in updated & set(_surfaces):
        del _surfaces[uid]


@persistent
def _forget(*_):
    _surfaces.clear()
    _found.clear()


_HANDLERS = (bpy.app.handlers.load_post, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post,
             bpy.app.handlers.frame_change_post)


def register():
    bpy.types.Scene.designblender_lines = PointerProperty(
        name="Lines", description="The garment lines being drawn", type=Object, poll=lambda self, obj: is_lines(obj))
    bpy.app.handlers.depsgraph_update_post.append(_changed)
    for handlers in _HANDLERS:
        handlers.append(_forget)


def unregister():
    bpy.app.handlers.depsgraph_update_post.remove(_changed)
    for handlers in _HANDLERS:
        handlers.remove(_forget)
    _forget()
    del bpy.types.Scene.designblender_lines
