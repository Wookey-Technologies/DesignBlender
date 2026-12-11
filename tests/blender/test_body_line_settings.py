# SPDX-License-Identifier: Apache-2.0
"""Ease, stretch and adding to a moved garment through the drawing operator."""
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import body_lines, shape_object, state, store
from designblender.core import body_pattern, sizes
from body_shapes import Pen, four_legged, saddle


class BodyLineSettingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        designblender.register()

    @classmethod
    def tearDownClass(cls):
        designblender.unregister()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        body_lines._forget()
        state.selection.clear()

    def test_ease_and_adding_in_the_frame_of_a_moved_garment_in_all_sizes(self):
        bpy.ops.mesh.primitive_plane_add(size=1)
        pen = Pen(bpy.context.object, mirror=False)
        pen.line((-.3, -.3, 0), (.3, -.3, 0), (.3, .3, 0), (-.3, .3, 0),
                 closed=True, corners=(0, 1, 2, 3))
        pen.choose((0, 0, 0))
        drawing = pen.save()
        text = drawing[body_lines.PROPERTY]
        self.assertEqual(bpy.ops.designblender.body_make_pattern(ease=0), {'FINISHED'})
        root = state.root(bpy.context)
        garment = store.load(root)
        _, first, _ = shape_object.starting_shape(root, garment)
        first_height = first[:, 2].mean()
        sizes.add(garment, 'Small')
        sizes.add(garment, 'Large')
        store.save(root, garment)
        root.location, root.rotation_euler = (3, 2, 1), (.3, .2, .4)
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.designblender.body_make_pattern(ease=20, new_garment=False), {'FINISHED'})
        self.assertEqual(state.root(bpy.context), root)
        garment = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        index = mesh.pieces.index(garment.pieces[-1].id)
        np.testing.assert_allclose(positions[mesh.vertex_piece == index, 2], first_height + .020, atol=1e-6)
        for size in garment.sizes:
            self.assertEqual(len(sizes.at_size(garment, size.name).pieces), 2)
        self.assertEqual(drawing[body_lines.PROPERTY], text)

    def test_max_stretch_control_makes_a_stricter_pattern(self):
        obj = four_legged()
        drawing = saddle(obj)
        surface = body_lines.surface(bpy.context, obj)
        drawn = body_lines.load(drawing)
        plane = body_lines.plane(drawing)
        loose = body_pattern.make(surface, drawn, plane, body_lines.cdt, .0175, .1)
        self.assertGreater(loose.worst_stretch, .05)
        results = []
        make = body_pattern.make
        def capture(*args, **kwargs):
            result = make(*args, **kwargs)
            results.append(result)
            return result
        with patch.object(body_pattern, 'make', capture):
            self.assertEqual(bpy.ops.designblender.body_make_pattern(max_stretch=5), {'FINISHED'})
        self.assertLessEqual(results[0].worst_stretch, .05)
        self.assertTrue(store.load(state.root(bpy.context)).pieces)


if __name__ == '__main__':
    unittest.main()
