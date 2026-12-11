# SPDX-License-Identifier: Apache-2.0
"""Render a draped shirt with a placed tube jacket in build/."""
from pathlib import Path
import sys

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests'), str(ROOT/'tests'/'blender')]

import designblender
from designblender import solver
from designblender.blender import body, drape_record, outfit, shape_object, store
from designblender.core import checks
from designblender.solver.outfit import combine
from render_hardware import aim
from run_blender_tests import solver_threads


def solve(data, collider, close=360, hang=240):
    sim = solver.backend().start(data, [collider], gravity=0)
    try:
        for _ in range(close):
            sim.step(1/120)
        sim.set_gravity(-9.81)
        for _ in range(hang):
            sim.step(1/120)
        result = sim.positions()
        assert sim.sewn(), 'The example still has open seams'
        assert checks.check_body_penetration(collider.positions, collider.triangles, result).count == 0
        assert checks.check_cloth_crossings(result, data.triangles, data.seams).count == 0
        return result
    finally:
        sim.close()


def main():
    from mathutils import Matrix
    from held_bands import skirt
    from designblender.core import starters
    bpy.ops.wm.read_factory_settings(use_empty=True)
    designblender.register()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1,
        location=(0, 0, 1.15), scale=(.18, .13, .24))
    target = bpy.context.object
    target.name = 'Display form'
    bpy.context.scene.designblender.body = target
    g = starters.draft_sleeveless_top(length=.5)
    g.name, g.particle_distance = 'Shirt', .025
    shirt = store.create(bpy.context, g)
    shirt.matrix_world = Matrix.Translation((0, 0, 1.15))
    g.fabrics[0].color = (.76, .68, .49)
    store.save(shirt, g)
    collider = body.read(bpy.context, target)
    mesh, positions, _ = shape_object.starting_shape(shirt, g)
    data = solver.cloth_input(g, mesh, positions, shape_object.world_matrix(shirt))[0]
    positions = solve(data, collider, close=280, hang=80)
    obj = shape_object.show(shirt, mesh, positions)
    drape_record.write(obj.data, collider, positions, False)
    jacket_g, jacket_mesh, tube, _ = skirt(body=collider, height=.36, distance=.025,
        ease=1.0, flare=1.05, offset=.035, gap=.001)
    jacket_g.name = 'Jacket'
    jacket_g.fabrics[0].color = (.018, .065, .13)
    jacket = store.create(bpy.context, jacket_g)
    jacket.matrix_world = Matrix.Translation((.2, -.1, 0)) @ shirt.matrix_world
    jacket_positions = tube.positions+(0, 0, .10)
    # Show the fitting placement clearly; the integration tests cover both solve modes.
    assert checks.check_body_penetration(collider.positions, collider.triangles, jacket_positions).count == 0
    lower = solver.cloth_input(g, mesh, positions, shape_object.world_matrix(shirt))[0]
    upper = solver.cloth_input(jacket_g, jacket_mesh, jacket_positions, shape_object.world_matrix(jacket))[0]
    combined, _ = combine([('Shirt', lower, True), ('Jacket', upper, False)])
    assert checks.check_cloth_crossings(combined.positions, combined.triangles, combined.seams).count == 0
    obj = shape_object.show(jacket, jacket_mesh, jacket_positions)
    bpy.context.scene.designblender.garment = jacket
    outfit.choose(jacket, shirt, 'STILL')
    for root in (shirt, jacket):
        obj = shape_object.find(root)
        solid = obj.modifiers.new('Cloth edge', 'SOLIDIFY')
        solid.thickness, solid.offset = .0007, 0
    material = bpy.data.materials.new('Slate display form')
    material.diffuse_color = (.12, .15, .17, 1)
    target.data.materials.append(material)
    for face in target.data.polygons:
        face.use_smooth = True
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new('Studio')
    scene.world.color = (.16, .16, .16)
    for location, energy in (((1, 2, 3), 280), ((-2, 1, 2), 180), ((0, -2, 3), 300)):
        bpy.ops.object.light_add(type='AREA', location=location)
        light = bpy.context.object
        light.data.energy, light.data.size = energy, 2
        aim(light, (0, 0, 1.1))
    bpy.ops.object.camera_add(location=(1.3, 2.5, 1.8))
    camera = bpy.context.object
    camera.data.type, camera.data.ortho_scale = 'ORTHO', 1.3
    scene.camera = camera
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    for name, location in (('front', (.9, 2.5, 1.6)), ('back', (-1.2, -2.5, 1.65))):
        camera.location = location
        aim(camera, (0, 0, 1.12))
        scene.render.filepath = str(ROOT/'build'/f'outfit-{name}.png')
        bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'build'/'outfit.blend'))


if __name__ == '__main__':
    with solver_threads('1'):
        main()
