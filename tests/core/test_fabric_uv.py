# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core.fabrics import pattern_uv


class FabricUVTest(unittest.TestCase):
    def test_warp_and_weft_in_meters(self):
        for angle in (0, math.pi / 2, -math.pi / 2, 0.37, -1.2):
            warp = np.array([-math.sin(angle), math.cos(angle)])
            weft = np.array([math.cos(angle), math.sin(angle)])
            np.testing.assert_allclose(pattern_uv([warp, weft], angle), [(0, 1), (1, 0)], atol=1e-14)
            np.testing.assert_allclose(pattern_uv([warp * 0.17, weft * 0.23], angle),
                                       [(0, 0.17), (0.23, 0)], atol=1e-14)

    def test_front_print_stays_right_handed_on_both_sides_of_a_pair(self):
        for grain in (0.4, -0.4):
            uv = pattern_uv([(0, 0), (1, 0), (0, 1)], grain)
            self.assertAlmostEqual(np.linalg.det(uv[1:] - uv[0]), 1)
