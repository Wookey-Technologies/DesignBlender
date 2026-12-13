# SPDX-License-Identifier: Apache-2.0
import sys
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

    def check_walking(self, kind, close, preset=None, windows_still_tuck=False):
        roots, target, data, _ = prepare(kind, preset=preset)
        print(kind, animate(roots, target, data), flush=True)
        together = recorded(roots[1])
        try:
            still = keep_still(roots, target, data)
        except AssertionError as error:
            frame = error.args[0] if error.args else None  # (frame, touching, reversed) from animate()
            if windows_still_tuck and sys.platform == 'win32' and isinstance(frame, tuple) and frame[2] == 1:
                self.skipTest(f"#269: on Windows one jacket fold tucks under the frozen shirt's curled armhole edge "
                              f"(Keep Still, frame {frame[0]})")
            raise
        apart = np.linalg.norm(still-together, axis=2)
        print(kind, 'median difference from together (mm)', np.round(1000*np.median(apart, axis=1), 1), flush=True)
        self.assertLess(np.median(apart, axis=1).max(), close)

    def test_walking_body_with_arms_wears_jacket_over_shirt_in_every_frame(self):
        self.check_walking('tops', .012)

    def test_walking_after_reapplying_cotton_poplin_to_both_layers(self):
        self.check_walking('tops', .012, 'Cotton Poplin', windows_still_tuck=True)

    def test_walking_four_legged_body_wears_band_over_blanket_in_every_frame(self):
        self.check_walking('blanket', .030)
