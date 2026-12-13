# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy
import numpy as np

import designblender
from animated_outfit import animate, keep_still, prepare, recorded


class AnimatedWornOutfitTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def check_walking(self, kind, close, preset=None):
        roots, target, data, _ = prepare(kind, preset=preset)
        print(kind, animate(roots, target, data), flush=True)
        together = recorded(roots[1])
        still = keep_still(roots, target, data)
        apart = np.linalg.norm(still-together, axis=2)
        print(kind, 'median difference from together (mm)', np.round(1000*np.median(apart, axis=1), 1), flush=True)
        self.assertLess(np.median(apart, axis=1).max(), close)

    def test_walking_body_with_arms_wears_jacket_over_shirt_in_every_frame(self):
        self.check_walking('tops', .012)

    def test_walking_after_reapplying_cotton_poplin_to_both_layers(self):
        self.check_walking('tops', .012, 'Cotton Poplin')

    def test_walking_four_legged_body_wears_band_over_blanket_in_every_frame(self):
        self.check_walking('blanket', .030)
