# SPDX-License-Identifier: Apache-2.0
"""Render three walking poses with a buckle, buttons and piping in build/."""
from dataclasses import replace
from pathlib import Path
import sys

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

import designblender
from designblender import solver
from designblender.blender import animation_cache, hardware_mesh, shape_object, store, surface_parts
from designblender.core import buttons, hardware, trims
from held_bands import skirt
from moving_body import fast_walking
from render_hardware import aim, metal


def buckle():
    vertices = [(x, y, z) for z in (0, .004) for x, y in
                ((-.028, -.017), (.028, -.017), (.028, .017), (-.028, .017),
                 (-.021, -.011), (.021, -.011), (.021, .011), (-.021, .011))]
    faces = []
    for a in range(4):
        b = (a+1) % 4
        faces.extend(((a, b, b+8, a+8), (a+4, a+12, b+12, b+4),
                      (a+8, b+8, b+12, a+12), (a+4, b+4, b, a)))
    mesh = bpy.data.meshes.new('Brass buckle')
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(metal('Brass', (.65, .36, .09)))
    return mesh


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    designblender.register()
    _, bodies, pose = fast_walking(.04)
    g, mesh, data, _ = skirt(distance=.04, height=.4, flare=.3, body=bodies[0])
    g.fabrics[0].color = (.018, .07, .19)
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    front = g.pieces[1]
    key = hardware_mesh.link_mesh(root, g, buckle())
    hardware.add(g, front.id, key, (0, .16), 'Waist buckle', lift=.005)
    for y in (.07, -.02, -.11):
        buttons.add(g, front.id, (0, y), diameter=.017, color=(.68, .4, .12))
    for piece in g.pieces:
        trims.add_trim(g, [piece.outline[0].id], width=.004, color=(.7, .42, .15))
    trims.add_trim(g, [front.outline[2].id], width=.004, color=(.7, .42, .15))
    store.save(root, g)
    data = solver.cloth_input(g, mesh, data.positions)[0]
    sim = solver.backend().start(data, bodies, gravity=-9.81)
    try:
        for _ in range(240):
            sim.step(1/120)
        data = replace(data, positions=sim.positions())
    finally:
        sim.close()
    obj = shape_object.show(root, mesh, data.positions)
    bpy.context.view_layer.update()
    surface_parts.refresh(root)
    collider = bpy.data.meshes.new('Walking body')
    collider.from_pydata(bodies[0].positions.tolist(), [], bodies[0].triangles.tolist())
    target = bpy.data.objects.new('Walking body', collider)
    bpy.context.scene.collection.objects.link(target)
    collider.materials.append(metal('Display form', (.16, .19, .23)))
    for face in collider.polygons:
        face.use_smooth = True
    bpy.context.scene.designblender.body = target
    output = ROOT/'build'
    output.mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output/'walking-parts.blend'))
    cache = animation_cache.writer(len(data.positions))
    body_cache = animation_cache.writer(len(collider.vertices))
    sim = solver.backend().start_animation(data, bodies, gravity=-9.81)
    try:
        for frame in range(1, 26):
            current = pose((frame-1)/32)
            if frame > 1:
                steps = sim.begin_frame(current, np.eye(4), 1/32)
                for step in range(steps):
                    sim.animation_step((step+1)/steps, 1/32/steps)
            cache.append(sim.positions())
            body_cache.append(current[0].positions)
            print('Walking frame', frame, flush=True)
    finally:
        sim.close()
    animation_cache.attach(root, obj, cache, 1, [])
    cache.close(); body_cache.close()
    modifier = target.modifiers.new('Walking poses', 'MESH_CACHE')
    modifier.cache_format, modifier.filepath, modifier.frame_start = 'PC2', bpy.path.relpath(body_cache.path), 1
    bpy.ops.object.camera_add(location=(.5, -1.5, 1.15))
    camera = bpy.context.object
    camera.data.type, camera.data.ortho_scale = 'ORTHO', 1.12
    aim(camera, (0, 0, .8))
    scene = bpy.context.scene
    scene.render.fps = 32
    scene.camera = camera
    for frame in range(1, 26):
        offset = pose((frame-1)/32)[0].positions.mean(0)-bodies[0].positions.mean(0)
        camera.location = np.array((.5, -1.5, 1.15))+offset
        camera.keyframe_insert('location', frame=frame)
    for location, energy, size in (((-1, -2, 3), 220, 2), ((2, -1, 2), 160, 1.5), ((0, 2, 3), 260, 2)):
        bpy.ops.object.light_add(type='AREA', location=location)
        light = bpy.context.object
        light.data.energy, light.data.size = energy, size
        aim(light, (.5, 0, .9))
    scene.world = bpy.data.worlds.new('Studio')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.12, .15, .2, 1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = .4
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 32
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 960, 960, 100
    scene.render.image_settings.file_format = 'PNG'
    scene.frame_start, scene.frame_end, scene.frame_step = 1, 25, 12
    scene.render.filepath = str(output/'walking-parts-')
    bpy.ops.wm.save_as_mainfile(filepath=str(output/'walking-parts.blend'))
    bpy.ops.render.render(animation=True)


if __name__ == '__main__':
    main()
