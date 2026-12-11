# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import animation_cache, shape_object
from animated_outfit import keep_still, prepare, record_alone, recorded


class AnimatedOutfitTrialsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_a_loose_jacket_fits_over_a_shirt_animated_by_itself(self):
        roots, target, data, _ = prepare('tops', frames=7, loose=.15, alone=True)
        record_alone(roots[0])
        self.assertIsNone(animation_cache.record(shape_object.find(roots[1])))
        keep_still(roots, target, data)

    def test_a_band_stays_on_a_blanket_animated_by_itself_at_a_fast_walk(self):
        # The same gait at twice the pace and a longer stride, for two seconds.
        roots, target, data, _ = prepare('blanket', frames=49, fps=24, travel=2.4, cycles=4, stride=1.5, alone=True)
        record_alone(roots[0])
        band = keep_still(roots, target, data)
        blanket = recorded(roots[0])
        slip = (band.mean(axis=1)-band[0].mean(axis=0)) - (blanket.mean(axis=1)-blanket[0].mean(axis=0))
        print('band slip along the walk (mm)', np.round(1000*slip[:, 0], 1), flush=True)
        self.assertLess(abs(slip[:, 0]).max(), .05)
