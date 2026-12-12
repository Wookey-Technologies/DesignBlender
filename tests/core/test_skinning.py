# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import skinning


class SkinningTest(unittest.TestCase):
    def test_four_influence_limit_preserves_ties_zero_rows_and_source(self):
        weights = np.array([[1., 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0]])
        before = weights.copy()
        np.testing.assert_array_equal(skinning.limit(weights), [[.25, .25, .25, .25, 0, 0], [0, 0, 0, 0, 0, 0]])
        np.testing.assert_array_equal(weights, before)

    def test_triangle_interpolation_handles_turn_scale_and_collapsed_edges(self):
        corners = np.array([[0., 0, 0], [2, 0, 0], [0, 4, 0]])
        weights = np.eye(3)
        for scale in (1e-5, 1, 1e5):
            rotated = corners[:, (2, 0, 1)]*scale + (2, -3, 4)
            hit = np.array([.5, .25, .25]) @ rotated
            np.testing.assert_allclose(skinning.interpolate(rotated, hit, weights), [.5, .25, .25], atol=1e-9)
        collapsed = np.zeros((3, 3))
        np.testing.assert_allclose(skinning.interpolate(collapsed, [0, 0, 0], weights), [1, 0, 0])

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
