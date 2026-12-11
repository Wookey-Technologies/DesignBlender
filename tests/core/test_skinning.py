# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import skinning


class SkinningTest(unittest.TestCase):
    def test_light_smoothing_four_influences_normalized_and_deterministic(self):
        weights = np.eye(6)
        edges = np.array([[i, (i+1) % 6] for i in range(6)])
        value = skinning.smooth(weights, edges)
        np.testing.assert_allclose(value.sum(axis=1), 1)
        self.assertTrue(((value > 0).sum(axis=1) == 4).all())
        self.assertTrue((value.diagonal() > .5).all())
        self.assertTrue((value[edges[:, 0], edges[:, 1]] > 0).all())
        np.testing.assert_array_equal(value, skinning.smooth(weights, edges))

    def test_small_scales_invert_without_clamping_and_singular_blends_refuse(self):
        matrix = np.array([np.diag([1e-5, 2, .5]), np.eye(3)])
        delta = np.array([[.2, .3, -.1], [.5, -.3, .1]])
        rest = skinning.inverse(matrix, delta)
        np.testing.assert_allclose(np.einsum('nij,nj->ni', matrix, rest), delta)
        matrix[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'Restore their scale'):
            skinning.inverse(matrix, delta)
