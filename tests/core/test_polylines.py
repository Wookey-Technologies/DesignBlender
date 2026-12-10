# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import polylines as poly


class PolylinesTest(unittest.TestCase):
    def test_contains_concavity_winding_and_boundary_convention(self):
        outline = np.array([(0, 0), (4, 0), (4, 4), (3, 4), (3, 1), (1, 1), (1, 4), (0, 4), (0, 0)])
        points = np.array([(.5, 2), (2, .5), (2, 2), (4.1, 2), (0, 0), (4, 0), (0, 4), (1, 1)])
        expected = [True, True, False, False, True, False, False, False]
        for path in (outline, outline[::-1]):
            np.testing.assert_array_equal(poly.contains(path, points), expected)
        self.assertTrue(poly.contains(outline, (.5, 2)))
        self.assertEqual(poly.contains(outline, np.empty((0, 2))).shape, (0,))

    def test_point_distances_broadcast_and_handle_degenerate_segments(self):
        starts = np.array([(0., 0.), (2., 0.)])
        ends = np.array([(1., 0.), (2., 0.)])
        points = np.array([(.5, 1), (3, 0)])
        np.testing.assert_allclose(poly.distance_to_segments(points, starts, ends), [1, 1])
        np.testing.assert_allclose(poly.point_segment_distance(points, starts, ends), [1, 1])
        self.assertTrue(np.isinf(poly.distance_to_segments(points, np.empty((0, 2)), np.empty((0, 2)))).all())

    def test_segment_distances_cross_touch_overlap_parallel_and_points(self):
        a = np.array([(0., 0.)] * 6)
        b = np.array([(2., 0.)] * 5 + [(0., 0.)])
        c = np.array([(1., -1.), (2., 0.), (1., 0.), (0., 1.), (3., 0.), (0., 1.)])
        d = np.array([(1., 1.), (3., 1.), (3., 0.), (2., 1.), (4., 0.), (0., 1.)])
        np.testing.assert_allclose(poly.segment_distance(a, b, c, d), [0, 0, 0, 1, 1, 1])

    def test_collision_allows_only_shared_endpoints_and_no_overlapping_ray(self):
        first = np.array([(0., 0.), (1., 0.)])
        def hits(second, allowed=()):
            return poly.collide(first, np.array(second, float), 1e-5, allowed)
        self.assertTrue(hits([(0, 0), (0, 1)]))
        self.assertFalse(hits([(0, 0), (0, 1)], [(0, 0)]))
        self.assertFalse(hits([(-1, 0), (0, 0)], [(0, 0)]))
        self.assertTrue(hits([(0, 0), (.5, 0)], [(0, 0)]))
        self.assertTrue(hits([(.5, -1), (.5, 1)], [(0, 0)]))
        self.assertTrue(hits([(0, .000005), (1, .000005)]))
        self.assertFalse(hits([(0, .00002), (1, .00002)]))

    def test_self_intersections_keep_drafting_behavior_at_different_scales(self):
        cases = [([(0, 0), (1, 0), (1, 1), (0, 1)], False),
                 ([(0, 0), (1, 1), (1, 0), (0, 1)], True),
                 ([(0, 0), (2, 0), (1, 0), (1, 1)], True),
                 ([(0, 0), (2, 0), (2, 2), (1, 0), (0, 2)], True),
                 ([(0, 0), (1, 0), (2, 0), (2, 1)], False)]
        for scale in (1e-3, 1, 100):
            for path, expected in cases:
                for closed in (False, True):
                    self.assertEqual(poly.self_intersects(np.array(path) * scale, closed), expected)

    def test_candidates_batching_matches_direct_bounding_boxes(self):
        rng = np.random.default_rng(31)
        a, c = rng.random((2, 700, 2))
        b, d = a + .003, c + .003
        i, j = poly.candidates(a, b, c, d, .001)
        expected = np.nonzero(((a[:, None] - .001 <= d) & (c <= b[:, None] + .001)).all(axis=2))
        np.testing.assert_array_equal(i, expected[0])
        np.testing.assert_array_equal(j, expected[1])

    def test_clearance_and_curve_groups(self):
        path = np.array([(0, 0), (1, 0), (1, 1), (.5, 1), (.5, .000005)], float)
        self.assertFalse(poly.self_intersects(path))
        self.assertTrue(poly.self_intersects(path, margin=1e-5))
        straight = np.column_stack([np.linspace(0, 1e-4, 31), np.zeros(31)])
        self.assertFalse(poly.self_intersects(straight, margin=1e-5, groups=np.zeros(30, int)))
        square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
        for k in range(4):
            self.assertFalse(poly.self_intersects(np.roll(square, k, axis=0), True, 1e-5, np.arange(4)))


if __name__ == "__main__":
    unittest.main()
