# SPDX-License-Identifier: Apache-2.0
"""Render the triangle and quad finishes to build/ for a visual comparison."""
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

import designblender
from designblender.blender import fabric_look, finished_mesh, graphic_look, shape_object, store
from designblender.core import buttons, fabrics, graphics, stitches
from blender.test_check_tools import _make_draped_tube
from graphic_samples import arrow_image

bpy.ops.wm.read_factory_settings(use_empty=True)
designblender.register()
root, cloth, _ = _make_draped_tube(radius=.16)
g = store.load(root)
g.fabrics[0].color = (.65, .34, .13)
other = fabrics.add_fabric(g, 'Denim')
other.color = (.035, .18, .3)
g.pieces[1].fabric = other.id
image = arrow_image()
key = graphic_look.link_image(root, g, image)
graphic = graphics.add_graphic(g, g.pieces[0].id, key)
graphic.position, graphic.width, graphic.height = (.26, .24), .18, .24
for piece in g.pieces:
    stitches.add_stitch(g, [piece.outline[0].id], offset=.008, color=(.94, .85, .58))
buttons.add(g, g.pieces[0].id, (.46, .35))
store.save(root, g)
root.designblender_finish.density = 0
root.designblender_finish.quad_size = .025

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = 800, 800
scene.render.resolution_percentage = 100
scene.world = bpy.data.worlds.new('Comparison world')
scene.world.color = (.28, .28, .28)
camera = bpy.data.objects.new('Comparison camera', bpy.data.cameras.new('Comparison camera'))
scene.collection.objects.link(camera)
camera.location = (.95, -1.65, 1.08)
camera.rotation_euler = (Vector((0, 0, .5))-camera.location).to_track_quat('-Z', 'Y').to_euler()
camera.data.type, camera.data.ortho_scale = 'ORTHO', .8
scene.camera = camera
for name, location, energy, size in (('Key', (.2, -1, 1.6), 80, 1.3), ('Fill', (-1, .3, 1), 60, 1)):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy, data.shape, data.size = energy, 'DISK', size
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (Vector((0, 0, .5))-obj.location).to_track_quat('-Z', 'Y').to_euler()

for topology, name in (('TRIANGLES', 'quad-before'), ('QUADS', 'quad-after')):
    root.designblender_finish.topology = topology
    obj, _ = finished_mesh.create(root, g)
    # Real mesh edges, so the render shows quads rather than render triangles.
    data = bpy.data.curves.new('Mesh lines', 'CURVE')
    data.dimensions, data.bevel_depth, data.bevel_resolution = '3D', .00032, 0
    positions = np.array([v.co[:] for v in obj.data.vertices])
    normals = np.array([v.normal[:] for v in obj.data.vertices])
    positions += normals*.0008
    for edge in obj.data.edges:
        spline = data.splines.new('POLY')
        spline.points.add(1)
        for point, vertex in zip(spline.points, edge.vertices):
            point.co = (*positions[vertex], 1)
    lines = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(lines)
    lines.matrix_world = obj.matrix_world
    scene.render.filepath = str(ROOT/'build'/f'{name}.png')
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(lines, do_unlink=True)
    bpy.data.curves.remove(data)
    print(f'{name}: {len(obj.data.vertices)} vertices, {obj["designblender_quad_share"]:.1%} quads')
