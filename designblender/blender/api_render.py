# SPDX-License-Identifier: Apache-2.0
"""Fixed Workbench views of the chosen surface, cloth and pattern."""

from contextlib import contextmanager
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from ..core import editing, meshing
from ..export import sansar
from . import animation_cache, body, shape_object, store
from .delaunay import cdt


@contextmanager
def _studio(size):
    """Use a separate scene. Keep the user's cameras, visibility and lights."""
    scene = bpy.data.scenes.new("Garment review")
    created = [scene]

    def add(data, color=None):
        created.append(data)
        obj = bpy.data.objects.new(data.name, data)
        created.append(obj)
        scene.collection.objects.link(obj)
        if color is not None:
            obj.color = (*color, 1.)
        return obj

    try:
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.render.image_settings.file_format = 'PNG'
        scene.render.resolution_x = scene.render.resolution_y = size
        scene.render.resolution_percentage = 100
        scene.view_settings.view_transform = 'Standard'
        scene.world = bpy.data.worlds.new("Review background")
        created.append(scene.world)
        scene.world.color = (.055, .07, .095)
        shading = scene.display.shading
        shading.background_type = 'WORLD'
        shading.color_type = 'OBJECT'
        shading.light = 'STUDIO'
        shading.show_specular_highlight = False
        shading.show_cavity = True
        shading.cavity_type = 'BOTH'
        camera = add(bpy.data.cameras.new("Review camera"))
        camera.data.type = 'ORTHO'
        scene.camera = camera
        yield scene, add
    finally:
        bpy.data.batch_remove(created)


def _surface(add, name, points, triangles, color, smooth=True):
    data = bpy.data.meshes.new(name)
    data.from_pydata(points.tolist(), [], triangles.tolist())
    data.update()
    if smooth:
        data.polygons.foreach_set('use_smooth', np.ones(len(triangles), bool))
    return add(data, color)


def _panel(add, mesh, points, index, piece, color, smooth):
    triangles = mesh.triangles[mesh.vertex_piece[mesh.triangles[:, 0]] == index]
    vertices, inverse = np.unique(triangles, return_inverse=True)
    local = points[vertices]
    _surface(add, piece.name, local, inverse.reshape(-1, 3), color, smooth)


def _label(add, title, location, size, *, center=False):
    label = bpy.data.curves.new(title, 'FONT')
    label.body = title
    label.align_x, label.align_y = ('CENTER' if center else 'LEFT'), 'CENTER'
    label.size = size
    text = add(label, (.012, .04, .08) if center else (.95, .97, 1.))
    text.location = location


def _number(add, mesh, index, piece, points):
    # Choose an interior triangle away from the cut edge, even for a crescent.
    border = np.concatenate([mesh.edge_vertices[e.id] for e in piece.outline])
    tree = KDTree(len(border))
    for i in border:
        tree.insert(points[i], int(i))
    tree.balance()
    inside = points[mesh.triangles[mesh.triangle_piece == index]].mean(1)
    radius, at = max((tree.find(p)[2], i) for i, p in enumerate(inside))
    _label(add, str(index + 1), inside[at] + (0, 0, .01), min(.04, radius), center=True)


def _pattern(scene, add, garment):
    mesh = meshing.build(garment, cdt)
    xy = mesh.rest.copy()
    for i, pid in enumerate(mesh.pieces):
        own = mesh.vertex_piece == i
        xy[own] = editing.to_table(garment.piece(pid), xy[own])
    size = np.ptp(xy, axis=0).max()
    xy = (xy - (xy.max(0) + xy.min(0)) / 2) / size
    points = np.column_stack((xy, np.zeros(len(xy))))
    rows = (len(mesh.pieces) + 1) // 2
    height = np.ptp(xy[:, 1])
    for i, pid in enumerate(mesh.pieces):
        piece = garment.piece(pid)
        _panel(add, mesh, points, i, piece, (.68, .81, .86), False)
        _number(add, mesh, i, piece, points)
        column, row = divmod(i, rows)
        at = (-.49 + column * .52, -height / 2 - .06 - row * .044, 0.)
        title = f"{i + 1}   {piece.name}   /   {pid}"
        _label(add, title, at, min(.03, .84 / len(title)))
    legend = .06 + rows * .044
    scene.display.shading.light = 'FLAT'
    scene.display.shading.show_cavity = False
    scene.camera.location = (0, -legend / 2, 3)
    scene.camera.data.ortho_scale = max(1., height + legend) + .1


def _drape(context, root, add, garment):
    target = context.scene.designblender.body
    obj = shape_object.find(root)
    if target is None or obj is None:
        raise ValueError("Choose a body and place the garment in 3D first")
    skin = body.read(context, target, require_closed=False)
    cloth = shape_object.read(obj)
    if animation_cache.enabled(obj):
        cloth.positions = animation_cache.positions(obj, context.scene.frame_current_final, clamp=True)
    low = np.minimum(skin.positions.min(0), cloth.positions.min(0))
    high = np.maximum(skin.positions.max(0), cloth.positions.max(0))
    center, scale = (low + high) / 2, (high - low).max()
    _surface(add, "Body", (skin.positions - center) / scale, skin.triangles, (.42, .37, .33))
    colors = {f.id: f.color for f in garment.fabrics}
    xyz = (cloth.positions - center) / scale
    for i, pid in enumerate(cloth.pieces):
        piece = garment.piece(pid)
        color = colors[piece.fabric or garment.default_fabric]
        _panel(add, cloth, xyz, i, piece, color, True)
    return (high - low) / scale


def render(context, root, views, size, folder, facing):
    x, y = sansar.facing_axes(facing)[1]
    directions = dict(front=(x, y, 0), side=(-y, x, 0), back=(-x, -y, 0),
                      three_quarter=(x - y, x + y, 0))
    if isinstance(views, str):
        views = [views]
    if not views or set(views) - (set(directions) | {"pattern"}):
        raise ValueError("Choose front, side, back, three_quarter or pattern")
    if type(size) is not int or size < 4:
        raise ValueError("Use a square image size in pixels")
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    garment = store.load(root)
    images = {}

    def save(scene, view):
        path = folder / (view + ".png")
        scene.render.filepath = str(path)
        if 'FINISHED' not in bpy.ops.render.render(scene=scene.name, write_still=True):
            raise RuntimeError(f"Could not render {view}")
        images[view] = str(path)

    if any(v != "pattern" for v in views):
        with _studio(size) as (scene, add):
            extent = _drape(context, root, add, garment)
            for name, direction in directions.items():
                if name not in views:
                    continue
                camera = scene.camera
                axis = Vector(direction).normalized()
                camera.location = axis * 3
                camera.rotation_euler = (-axis).to_track_quat('-Z', 'Y').to_euler()
                width = abs(axis.y) * extent[0] + abs(axis.x) * extent[1]
                camera.data.ortho_scale = 1.13 * max(width, extent[2])
                save(scene, name)
    if "pattern" in views:
        with _studio(size) as (scene, add):
            _pattern(scene, add, garment)
            save(scene, "pattern")
    return images
