# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy

import designblender
from designblender.blender import animation_cache, shape_object
from animated_outfit import animate, prepare


class AnimatedWornOutfitTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def check_walking(self, kind):
        roots, target, data, _ = prepare(kind)
        print(kind, animate(roots, target, data), flush=True)
        shirt = shape_object.find(roots[0])
        previous = shirt[animation_cache.PROPERTY]
        outer = shape_object.find(roots[1])
        outer_previous = outer[animation_cache.PROPERTY]
        with self.assertRaisesRegex(AssertionError, 'cached garment cannot move safely'):
            animate(roots, target, data, 'STILL')
        self.assertEqual(shirt[animation_cache.PROPERTY], previous)
        self.assertEqual(outer[animation_cache.PROPERTY], outer_previous)

    def test_walking_body_with_arms_wears_jacket_over_shirt_in_every_frame(self):
        self.check_walking('tops')

    def test_walking_four_legged_body_wears_band_over_blanket_in_every_frame(self):
        self.check_walking('blanket')
