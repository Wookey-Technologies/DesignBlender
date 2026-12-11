# SPDX-License-Identifier: Apache-2.0
"""Small workflow regression; the larger rendered trial is measure_odd_avatars.py."""
import unittest

import bpy
import numpy as np
from mathutils import Matrix, Vector

import designblender
from designblender import solver
from designblender.blender import body, shape_object, store
import dressing
import odd_avatars


class OddAvatarTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        body._cache.clear()

    def test_tiny_avatar_keeps_small_starter_measurements(self):
        avatar = odd_avatars.build('3 cm tall')
        root, _ = dressing.start(bpy.context, avatar, 'tube', 'left arm')
        garment = store.load(root)
        self.assertLess(garment.particle_distance, .002)
        self.assertTrue(all(f.thickness < .0001 for f in garment.fabrics))
        self.assertLess(np.ptp(shape_object.read(shape_object.find(root)).positions, axis=0).max(), .02)
        # The operator used to clamp both widths to 5 mm and refuse the shirt.
        top, _ = dressing.start(bpy.context, avatar, 'tshirt')
        self.assertIsNotNone(top)
        self.assertLess(store.load(top).particle_distance, .002)

    def test_intersecting_round_parts_are_usable_by_the_solver(self):
        for name in ('separate pieces', 'crowded edges'):
            with self.subTest(avatar=name):
                avatar = odd_avatars.build(name)
                surface = body.read(bpy.context, avatar.object)
                root, _ = dressing.start(bpy.context, avatar, 'tube', 'left arm')
                dressing.coarsen(root)
                garment, mesh, positions = dressing.drape(root)
                cloth, _ = solver.cloth_input(garment, mesh, positions, np.array(root.matrix_world))
                simulation = solver.backend().start(cloth, [surface], gravity=0.)
                try:
                    simulation.step(1 / 120)
                    self.assertTrue(np.isfinite(simulation.positions()).all())
                finally:
                    simulation.close()

    def test_turned_snake_can_be_dressed_finished_rebuilt_and_exported(self):
        avatar = odd_avatars.build('snake')
        matrix = Matrix.Translation((1, -2, .3)) @ Matrix.Rotation(.7, 4, 'Z')
        avatar.object.matrix_world = matrix
        avatar.parts = {key: tuple(np.array(matrix @ Vector(p)) for p in points)
                        for key, points in avatar.parts.items()}
        bpy.context.view_layer.update()
        root, _ = dressing.start(bpy.context, avatar, 'tube', 'neck')
        dressing.coarsen(root)
        dressing.hold_top(root)
        result = dressing.simulate(bpy.context, close=100, hang=120, fit=1.03)
        self.assertFalse(result.refused, result.refused)
        self.assertAlmostEqual(result.fit, 1.03, places=3)
        self.assertGreater(result.motion, .001)
        properties = dressing.around(bpy.context, avatar, 'tube', 'neck')
        dressing.inspect(bpy.context, root, result, (properties['frame_center'], properties['frame_direction']))
        self.assertFalse(result.problems, result.problems)
        self.assertFalse(result.worn, result.worn)
        self.assertEqual(dressing.finish(bpy.context, root), '')
        for version in ('V1', 'V2'):
            self.assertEqual(dressing.export(bpy.context, root, version), '')
        # Another head shape, with the dressed neck unchanged.
        other = avatar.object.copy()
        other.data = avatar.object.data.copy()
        for vertex in other.data.vertices:
            if vertex.co.z > .65:
                vertex.co.z += .01
        bpy.context.scene.collection.objects.link(other)
        bpy.context.view_layer.update()
        self.assertEqual(dressing.rebuild(bpy.context, root, other), '')
