# SPDX-License-Identifier: Apache-2.0
"""Render the tested worn outfits in both modes, from the front and back."""
from dataclasses import replace
from pathlib import Path
import sys

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests'), str(ROOT/'tests'/'blender')]

import designblender
from designblender.blender import drape_record, outfit as controls, shape_object, store
from render_hardware import aim
from worn_outfit import blankets, clean, outfit, solve, tops, touching_order


def studio():
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.color_type = 'MATERIAL'
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = 'BOTH'
    scene.display.shading.background_type = 'WORLD'
    scene.world = bpy.data.worlds.new('Studio')
    scene.world.color = (.08, .08, .08)
    scene.render.resolution_x = scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.data.type = 'ORTHO'
    scene.camera = camera
    return scene, camera


def show(root, garment, mesh, positions, collider):
    if root is None:
        root = store.create(bpy.context, garment)
    obj = shape_object.show(root, mesh, positions)
    drape_record.write(obj.data, collider, positions, True)
    edge = obj.modifiers.new('Cloth edge', 'SOLIDIFY')
    edge.thickness, edge.offset = .0006, 0
    for face in obj.data.polygons:
        face.use_smooth = True
    return root


def main():
    for kind, fixture in (('tops', tops), ('blanket', blankets)):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        collider, garments = fixture()
        lower, upper = garments
        lower_positions, report = solve(lower[3], collider, 240 if kind == 'tops' else 0, 360)
        lower = (*lower[:3], replace(lower[3], positions=lower_positions))
        if kind == 'blanket':
            mesh = bpy.data.meshes.new('Four-legged body')
            mesh.from_pydata(collider.positions.tolist(), [], collider.triangles.tolist())
            target = bpy.data.objects.new('Four-legged body', mesh)
            bpy.context.collection.objects.link(target)
        else:
            target = bpy.context.scene.designblender.body
        bpy.context.scene.designblender.body = target
        material = bpy.data.materials.new('Warm grey body')
        material.diffuse_color = (.24, .26, .28, 1)
        target.data.materials.clear()
        target.data.materials.append(material)
        scene, camera = studio()
        for still, mode in ((True, 'still'), (False, 'both')):
            data, regions, positions, report = outfit(lower, upper, collider, still, 700 if kind == 'tops' else 0)
            clean(data, collider, positions)
            assert report['sewn'], 'Close all seams before rendering'
            assert report['settled'] and report['motion'] < .001, 'Settle with gravity before rendering'
            near, under = touching_order(positions[regions[0]], lower[3].triangles, positions[regions[1]])
            assert near > 20 and under == 0, (near, under)
            roots = [show(*entry[:3], positions[region], collider) for entry, region in zip((lower, upper), regions)]
            bpy.context.scene.designblender.garment = roots[1]
            controls.choose(roots[1], roots[0], 'STILL' if still else 'SIMULATE')
            camera.data.ortho_scale = 1.25 if kind == 'tops' else 2.25
            views = (('front', (.9, 3, 1.65)), ('back', (-.9, -3, 1.65))) if kind == 'tops' else (
                ('front', (2.8, -3.5, 2.8)), ('back', (-2.8, 3.5, 2.8)))
            for view, location in views:
                camera.location = location
                aim(camera, (0, 0, 1.15) if kind == 'tops' else (.25, 0, .75))
                scene.render.filepath = str(ROOT/'build'/f'outfit-{kind}-{mode}-{view}.png')
                bpy.ops.render.render(write_still=True)
                if kind == 'tops' and still:
                    scene.render.filepath = str(ROOT/'build'/f'outfit-{view}.png')
                    bpy.ops.render.render(write_still=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'build'/f'outfit-{kind}-{mode}.blend'))
            for root in roots:
                obj = shape_object.find(root)
                obj.modifiers.clear()
                if kind == 'blanket':
                    for child in list(root.children):
                        bpy.data.objects.remove(child, do_unlink=True)
                    bpy.data.objects.remove(root, do_unlink=True)
        designblender.unregister()


if __name__ == '__main__':
    main()
