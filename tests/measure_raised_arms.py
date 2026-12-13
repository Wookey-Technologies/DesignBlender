# SPDX-License-Identifier: Apache-2.0
"""Drape full-size shirts with the add-on's default solver and mesh spacing.

Run with Blender -b --factory-startup --python-exit-code 1 -P tests/measure_raised_arms.py
"""
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'tests/blender')]

import designblender
import odd_avatars
from designblender.blender import body, shape_object, simulate, state, store
from measure_shirt import check_fit
from test_outfit import Run


def check_shirt(**pose):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    context = bpy.context
    form = odd_avatars.skin(odd_avatars.person(**pose))
    context.view_layer.update()
    context.scene.designblender.body = form
    print('Adding shirt', pose, flush=True)
    assert bpy.ops.designblender.add_starter(kind='shirt') == {'FINISHED'}
    run = Run()
    run._start(context)
    simulate._operator = run
    event = SimpleNamespace(type='TIMER', value='NOTHING')
    try:
        while 'PASS_THROUGH' in run.modal(context, event):
            assert run.runner.steps < 6000, 'Shirt still moving after 6000 steps'
            time.sleep(1 / 30)
    finally:
        if simulate._operator is run:
            run._finish(context, 'Stopped')
    print(simulate._message, flush=True)
    assert run.settled, simulate._message
    assert not run.sewing.gaps.open.any(), 'Open seams'
    root = state.root(context)
    garment = store.load(root)
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    skin = body.read(context, form)
    check_fit(garment, mesh, positions, skin.positions, skin.triangles)


if __name__ == '__main__':
    designblender.register()
    try:
        check_shirt(arm_angle=90, arm_r=.07)
        check_shirt(arm_angle=90, right_arm_angle=40)
        check_shirt(arm_angle=90)
    finally:
        designblender.unregister()
