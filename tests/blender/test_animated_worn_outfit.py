# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import animation_cache, shape_object
from animated_outfit import animate, prepare, record_alone


class AnimatedWornOutfitTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def keep_still(self, roots, target, data):
        """Simulate the top garment over the lower one's recording, checking every frame."""
        lower = shape_object.find(roots[0])
        previous = lower[animation_cache.PROPERTY]
        print(animate(roots, target, data, 'STILL'), flush=True)
        self.assertEqual(lower[animation_cache.PROPERTY], previous)
        return self.recorded(roots[1])

    def recorded(self, root):
        settings = bpy.context.scene.designblender_simulation
        return np.array([animation_cache.positions(shape_object.find(root), frame)
                         for frame in range(settings.start_frame, settings.end_frame+1)])

    def check_walking(self, kind, close):
        roots, target, data, _ = prepare(kind)
        print(kind, animate(roots, target, data), flush=True)
        together = self.recorded(roots[1])
        still = self.keep_still(roots, target, data)
        apart = np.linalg.norm(still-together, axis=2)
        print(kind, 'median difference from together (mm)', np.round(1000*np.median(apart, axis=1), 1), flush=True)
        self.assertLess(np.median(apart, axis=1).max(), close)

    def test_walking_body_with_arms_wears_jacket_over_shirt_in_every_frame(self):
        self.check_walking('tops', .012)

    def test_walking_four_legged_body_wears_band_over_blanket_in_every_frame(self):
        self.check_walking('blanket', .030)

    def test_a_loose_jacket_fits_over_a_shirt_animated_by_itself(self):
        roots, target, data, _ = prepare('tops', frames=7, loose=.15, alone=True)
        record_alone(roots[0])
        self.assertIsNone(animation_cache.record(shape_object.find(roots[1])))
        self.keep_still(roots, target, data)

    def test_a_band_stays_on_a_blanket_animated_by_itself_at_a_fast_walk(self):
        # The same gait at twice the pace and a longer stride.
        roots, target, data, _ = prepare('blanket', frames=25, fps=24, travel=1.2, cycles=2, stride=1.5, alone=True)
        record_alone(roots[0])
        band = self.keep_still(roots, target, data)
        blanket = self.recorded(roots[0])
        slip = (band.mean(axis=1)-band[0].mean(axis=0)) - (blanket.mean(axis=1)-blanket[0].mean(axis=0))
        print('band slip along the walk (mm)', np.round(1000*slip[:, 0], 1), flush=True)
        self.assertLess(abs(slip[:, 0]).max(), .05)
