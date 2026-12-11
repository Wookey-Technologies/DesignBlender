# SPDX-License-Identifier: Apache-2.0
"""Render the Hardware example: Blender -b --python tests/render_hardware.py."""
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import designblender
from designblender.blender import finished_mesh, hardware_mesh, shape_object, state, store, surface_parts
from designblender.blender.delaunay import cdt
from designblender.core import document as d, editing, hardware, meshing


def metal(name, color):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = (*color, 1)
    shader.inputs['Metallic'].default_value = .88
    shader.inputs['Roughness'].default_value = .25
    return material


def aim(obj, target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat('-Z', 'Y').to_euler()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    designblender.register()
    g = d.new_garment('Leather belt with Hardware')
    g.particle_distance = .012
    piece = editing.add_rectangle(g, 'Belt', (-.37, -.045), (.37, .045))
    piece.placement = d.Placement()
    g.fabrics[0].color = (.105, .035, .016)
    g.fabrics[0].thickness = .0025
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    gold = metal('Brushed brass', (.62, .32, .09))
    silver = metal('Warm silver', (.52, .55, .58))
    # A modeled rectangular buckle with an opening and rounded edges.
    points = []
    for z in (0, .006):
        for x, y in ((.039, .037), (-.039, .037), (-.039, -.037), (.039, -.037),
                     (.029, .026), (-.029, .026), (-.029, -.026), (.029, -.026)):
            points.append((x, y, z))
    faces = []
    for k in range(4):
        n = (k+1) % 4
        faces += [(k, n, n+8, k+8), (k+4, k+12, n+12, n+4),
                  (k+8, n+8, n+12, k+12), (k+4, n+4, n, k)]
    data = bpy.data.meshes.new('Buckle mesh')
    data.from_pydata(points, [], faces)
    buckle = bpy.data.objects.new('Brass buckle', data)
    bpy.context.scene.collection.objects.link(buckle)
    bpy.context.view_layer.objects.active = buckle
    bevel = buckle.modifiers.new('Modeled rounded corners', 'BEVEL')
    bevel.width, bevel.segments = .002, 4
    bpy.ops.object.modifier_apply(modifier=bevel.name)
    buckle.data.materials.append(gold)
    key = hardware_mesh.link_mesh(root, g, buckle.data)
    hardware.add(g, piece.id, key, (-.07, 0), 'Brass buckle', lift=.002)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=26, radius=1)
    stud = bpy.context.object
    stud.name = 'Silver stud'
    stud.data.vertices.foreach_set('co', (np.array([v.co[:] for v in stud.data.vertices])*(.0055, .0055, .0035)+(0, 0, .001)).ravel().astype(np.float32))
    for face in stud.data.polygons:
        face.use_smooth = True
    stud.data.materials.append(silver)
    key = hardware_mesh.link_mesh(root, g, stud.data)
    first = hardware.add(g, piece.id, key, (.005, 0), 'Silver stud', lift=.0005)
    hardware.copy_along(g, first.id, 7, (.035, 0), (.215, 0))
    buckle.hide_render = stud.hide_render = True
    buckle.hide_set(True); stud.hide_set(True)
    store.save(root, g)
    mesh = meshing.build(g, cdt)
    angle = mesh.rest[:, 0]/.17
    positions = np.column_stack((.17*np.sin(angle), -.13*np.cos(angle), .95+mesh.rest[:, 1]))
    shape_object.show(root, mesh, positions)
    root.designblender_finish.density = 2
    finished_mesh.create(root, g)
    bpy.context.view_layer.update()
    surface_parts.refresh(root)
    # A quiet display form gives the belt a readable silhouette.
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=1, depth=1, location=(0, 0, .9))
    form = bpy.context.object
    form.name = 'Display form'
    form.scale = (.157, .117, .27)
    material = bpy.data.materials.new('Warm charcoal form')
    material.use_nodes = True
    material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.035, .045, .055, 1)
    form.data.materials.append(material)
    for face in form.data.polygons:
        face.use_smooth = True
    bpy.ops.object.camera_add(location=(.33, -.72, 1.16))
    camera = bpy.context.object
    aim(camera, (0, -.035, .95))
    camera.data.type, camera.data.ortho_scale = 'ORTHO', .51
    scene = bpy.context.scene
    scene.camera = camera
    for location, energy, size in (((-.35, -.4, 1.45), 35, .6), ((.4, .1, 1.2), 24, .4), ((-.1, .2, .7), 14, .4)):
        bpy.ops.object.light_add(type='AREA', location=location)
        light = bpy.context.object
        light.data.energy, light.data.shape, light.data.size = energy, 'DISK', size
        aim(light, (0, 0, .95))
    scene.world = bpy.data.worlds.new('Studio')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.12, .15, .19, 1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = .35
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 48
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 1200, 800, 100
    scene.render.image_settings.file_format = 'PNG'
    (ROOT/'build').mkdir(exist_ok=True)
    scene.render.filepath = str(ROOT/'build'/'hardware.png')
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'build'/'hardware.blend'))
    bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    main()
