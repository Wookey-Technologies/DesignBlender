# SPDX-License-Identifier: Apache-2.0
"""Render three checked frames of walking outfits in both participation modes."""
import json
from pathlib import Path
import sys

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests'), str(ROOT/'tests/blender')]

import designblender
from animated_outfit import animate, prepare
from render_hardware import aim
from render_outfit import studio


def main():
    reports = {}
    for kind in ('tops', 'blanket'):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        roots, target, data, _ = prepare(kind)
        material = bpy.data.materials.new('Warm grey body')
        material.diffuse_color = (.24, .26, .28, 1)
        target.data.materials.clear()
        target.data.materials.append(material)
        scene, camera = studio()
        bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'build'/f'animated-outfit-{kind}-start.blend'))
        camera.data.ortho_scale = 2.1 if kind == 'tops' else 2.25
        for mode in ('SIMULATE', 'STILL'):
            label = f'{kind}-{mode.lower()}'
            try:
                reports[label] = animate(roots, target, data, mode)
            except AssertionError as error:
                if mode != 'STILL' or 'cached garment cannot move safely' not in str(error):
                    raise
                reports[label] = dict(refused=str(error))
                (ROOT/'build/animated-outfit.json').write_text(json.dumps(reports, indent=2)+'\n')
                print(label, str(error), flush=True)
                continue
            for frame in (1, 4, 10):
                scene.frame_set(frame)
                travel = .30*(frame-1)/12
                camera.location = ((.9+travel, 3, 1.5) if kind == 'tops' else (2.8+travel, -3.5, 2.8))
                aim(camera, (travel, 0, .9) if kind == 'tops' else (.25+travel, 0, .75))
                scene.render.filepath = str(ROOT/'build'/f'animated-outfit-{label}-{frame:02}.png')
                bpy.ops.render.render(write_still=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'build'/f'animated-outfit-{label}.blend'))
            (ROOT/'build/animated-outfit.json').write_text(json.dumps(reports, indent=2)+'\n')
        designblender.unregister()
    print(json.dumps(reports), flush=True)


if __name__ == '__main__':
    main()
