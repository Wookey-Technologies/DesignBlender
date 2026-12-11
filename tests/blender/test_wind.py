# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile
import time
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import animation, animation_cache, outfit, shape_object, store, wind
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing, pins
from designblender.solver.runner import _between
from samples import add_rectangle


def flag(name='Flag', x=0.):
    g = document.new_garment(name)
    g.particle_distance = .03
    piece = add_rectangle(g, 'Flag', .2, .3)
    for side in (.02, .18):
        pins.add(g, piece.id, (side, .29))
    root = store.create(bpy.context, g)
    mesh = meshing.build(g, cdt)
    shape_object.show(root, mesh, np.column_stack((mesh.rest[:, 0] + x, np.zeros(len(mesh.rest)), mesh.rest[:, 1])))
    return root


class WindFieldTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.root = flag()
        bpy.context.scene.designblender.garment = self.root
        self.settings = bpy.context.scene.designblender_simulation
        bpy.context.view_layer.update()

    def test_add_wind_blows_across_the_garment_and_off_or_hidden_is_still(self):
        self.assertFalse(self.settings.wind)
        bpy.ops.designblender.add_wind()
        field = wind.sources(bpy.context)[0]
        bpy.context.view_layer.update()
        self.assertTrue(self.settings.wind)
        (velocity, gusts, seed), = wind.read(bpy.context)
        np.testing.assert_allclose(velocity, (3, 0, 0), atol=1e-5)
        self.assertEqual((gusts, seed), (1, field.field.seed))
        self.assertLess(field.location.x, 0)
        self.assertAlmostEqual(field.location.z, .15, places=2)
        field.rotation_euler = (math.pi / 2, 0, 0)  # its arrow now points to -Y
        field.scale = (5, 5, 5)
        field.field.strength = 2
        bpy.context.view_layer.update()
        np.testing.assert_allclose(wind.read(bpy.context)[0][0], (0, -2, 0), atol=1e-5)
        field.hide_set(True)
        self.assertEqual(wind.read(bpy.context), [])
        field.hide_set(False)
        self.settings.wind = False
        self.assertEqual(wind.read(bpy.context), [])

    def test_blend_reopen_keeps_wind_switch_fields_and_animation(self):
        bpy.ops.designblender.add_wind()
        field = wind.sources(bpy.context)[0].field
        field.strength, field.noise, field.seed = 4., .7, 19
        field.keyframe_insert('strength', frame=1)
        field.strength = 8.
        field.keyframe_insert('strength', frame=12)
        bpy.context.scene.frame_set(12)
        before = wind.read(bpy.context)
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'wind.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        self.assertTrue(bpy.context.scene.designblender_simulation.wind)
        self.assertEqual(wind.read(bpy.context), before)
        bpy.context.scene.frame_set(1)
        self.assertAlmostEqual(np.linalg.norm(wind.read(bpy.context)[0][0]), 4., places=6)

    def test_wind_ramps_from_and_to_zero_between_frames(self):
        bpy.ops.designblender.add_wind()
        field = wind.sources(bpy.context)[0].field
        field.strength = 0
        field.keyframe_insert('strength', frame=1)
        field.strength = 8
        field.keyframe_insert('strength', frame=2)
        bpy.context.scene.frame_set(1)
        calm = wind.read(bpy.context)
        bpy.context.scene.frame_set(2)
        blowing = wind.read(bpy.context)
        self.assertAlmostEqual(np.linalg.norm(_between(calm, blowing, 1/20)[0][0]), .4, delta=1e-6)
        self.assertAlmostEqual(np.linalg.norm(_between(blowing, calm, 1/20)[0][0]), 7.6, delta=1e-6)

    def animate(self, end=10):
        self.settings.start_frame, self.settings.end_frame = 1, end
        job = animation.Job(bpy.context)
        message = None
        try:
            deadline = time.monotonic() + 90
            while message is None and time.monotonic() < deadline:
                message = job.tick(bpy.context)
                time.sleep(.001)
        finally:
            message = job.close(message or 'Timed out')
        self.assertIn('Animation complete', message)
        objects = [member.obj for member in job.members]
        return [np.array([animation_cache.positions(obj, frame) for frame in range(1, end + 1)]) for obj in objects]

    def test_animated_wind_blows_every_garment_the_same_way_each_time(self):
        other = flag('Second flag', 1.)
        outfit.choose(self.root, other, 'SIMULATE')
        still = self.animate()
        bpy.ops.designblender.add_wind()
        field = wind.sources(bpy.context)[0]
        field.rotation_euler = (-math.pi / 2, 0, 0)  # +Y
        field.field.strength = 0
        field.field.keyframe_insert('strength', frame=3)
        field.field.strength = 8
        field.field.keyframe_insert('strength', frame=6)
        first, again = self.animate(), self.animate()
        self.assertEqual(len(first), 2)
        for calm, blown, repeat in zip(still, first, again):
            np.testing.assert_array_equal(blown, repeat)
            np.testing.assert_array_equal(calm[:3], blown[:3])  # it starts after frame 3
            self.assertGreater(blown[-1, :, 1].mean() - calm[-1, :, 1].mean(), .02)


if __name__ == '__main__':
    unittest.main()
