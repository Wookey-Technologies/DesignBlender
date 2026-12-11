# SPDX-License-Identifier: Apache-2.0
"""Render the same flared hem before and after Steam to build/."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

from steam_shapes import hem, neckline


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes['Principled BSDF']
    shader.inputs['Base Color'].default_value = (*color, 1)
    shader.inputs['Roughness'].default_value = .8
    return mat


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    g, mesh, body, before, after, measurements = hem()
    measurements['neckline'] = neckline()
    (ROOT/'build/steam-shapes.json').write_text(json.dumps(measurements, indent=2)+'\n')
    np.savez(ROOT/'build/steam-hem.npz', before=before, after=after, triangles=mesh.triangles)
    cloth_data = bpy.data.meshes.new('Flared hem')
    cloth_data.from_pydata(before, [], mesh.triangles)
    cloth = bpy.data.objects.new('Flared hem', cloth_data)
    bpy.context.scene.collection.objects.link(cloth)
    cloth_data.materials.append(material('Ochre wool', (.34, .13, .035)))
    for polygon in cloth_data.polygons:
        polygon.use_smooth = True
    shell = cloth.modifiers.new('Cloth thickness', 'SOLIDIFY')
    shell.thickness = .0006
    form_data = bpy.data.meshes.new('Form')
    form_data.from_pydata(body.positions, [], body.triangles)
    form = bpy.data.objects.new('Form', form_data)
    bpy.context.scene.collection.objects.link(form)
    form_data.materials.append(material('Charcoal form', (.025, .032, .04)))
    scene = bpy.context.scene
    bpy.ops.object.camera_add(location=(.82, -1.35, .93))
    camera = bpy.context.object
    target = Vector((0, 0, .88))
    camera.rotation_euler = (target-camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.type, camera.data.ortho_scale = 'ORTHO', .72
    scene.camera = camera
    for loc, energy in (((-.4, -.6, 1.5), 55), ((.5, .25, 1.2), 40)):
        bpy.ops.object.light_add(type='AREA', location=loc)
        light = bpy.context.object
        light.data.energy, light.data.size = energy, .7
        light.rotation_euler = (target-light.location).to_track_quat('-Z', 'Y').to_euler()
    scene.world = bpy.data.worlds.new('Studio')
    scene.world.color = (.2, .2, .2)
    scene.render.engine = 'CYCLES'
    scene.cycles.samples, scene.cycles.use_denoising = 24, True
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 900, 900, 100
    for name, positions in (('before', before), ('after', after)):
        cloth_data.vertices.foreach_set('co', positions.astype(np.float32).ravel())
        cloth_data.update()
        scene.render.filepath = str(ROOT/f'build/steam-hem-{name}.png')
        bpy.ops.render.render(write_still=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'build/steam-hem.blend'))
    print(json.dumps(measurements), flush=True)


if __name__ == '__main__':
    main()
