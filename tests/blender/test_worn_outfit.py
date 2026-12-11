# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import unittest

import bpy
import numpy as np

import designblender
from worn_outfit import blankets, clean, outfit, solve, tops, touching_order


class WornOutfitTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def check_outfit(self, collider, garments, sewing):
        lower, upper = garments
        lower_positions, settled = solve(lower[3], collider, 240 if sewing else 0, 360)
        self.assertTrue(settled['sewn'])
        self.assertTrue(settled['settled'], 'Drape the lower garment before adding the upper garment')
        lower = (*lower[:3], replace(lower[3], positions=lower_positions))
        for still in (True, False):
            with self.subTest(keep_still=still):
                data, regions, positions, result = outfit(lower, upper, collider, still, sewing)
                clean(data, collider, positions)
                self.assertTrue(result['sewn'], 'Close every shoulder and side seam')
                self.assertTrue(result['settled'], 'Let the worn outfit settle with gravity')
                self.assertLess(result['motion'], .001)
                near, reversed_order = touching_order(positions[regions[0]], lower[3].triangles, positions[regions[1]])
                print('Touching points, under the lower garment:', near, reversed_order, flush=True)
                self.assertGreater(near, 20, 'The upper garment must touch and cover the lower garment')
                self.assertEqual(reversed_order, 0)
                if still:
                    np.testing.assert_array_equal(positions[regions[0]], lower_positions)

    def test_sewn_jacket_worn_over_shirt_on_body_with_arms_both_modes(self):
        self.check_outfit(*tops(.025), 700)

    def test_scarf_worn_over_blanket_on_four_legged_body_both_modes(self):
        self.check_outfit(*blankets(), 0)
