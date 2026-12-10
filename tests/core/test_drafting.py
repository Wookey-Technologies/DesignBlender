# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import drafting


class DraftingTest(unittest.TestCase):
    def assertClose(self, a, b):
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_snap_direction(self):
        self.assertClose(drafting.snap_direction((1, 1), (3, 1.1)), (3, 1))
        self.assertClose(drafting.snap_direction((0, 0), (1, 1.05), math.radians(45)), (1.025, 1.025))
        self.assertClose(drafting.snap_direction((1, 1), (1, 1)), (1, 1))

    def test_at_distance(self):
        self.assertClose(drafting.at_distance((1, 1), (1, 5), 2), (1, 3))
        self.assertClose(drafting.at_distance((1, 1), (1, 1), 2), (3, 1))

    def test_snap_to_points(self):
        points = [(0.0, 0.0), (1.0, 0.5)]
        self.assertEqual(drafting.snap_to_points((0.01, 0.01), points, 0.05)[1], True)
        self.assertClose(drafting.snap_to_points((0.01, 0.01), points, 0.05)[0], (0, 0))
        self.assertClose(drafting.snap_to_points((0.6, 0.48), points, 0.05)[0], (0.6, 0.5))
        self.assertClose(drafting.snap_to_points((0.02, 0.52), points, 0.05)[0], (0, 0.5))
        position, snapped = drafting.snap_to_points((0.5, 0.2), points, 0.05)
        self.assertFalse(snapped)
        self.assertClose(position, (0.5, 0.2))
        self.assertFalse(drafting.snap_to_points((0, 0), [], 1)[1])

    def test_snap_move(self):
        square = [(0, 0), (1, 0)]
        self.assertClose(drafting.snap_move(square, (0.52, 0.28), [(1.5, 0.3)], [], 0.05), (0.5, 0.3))
        # Nothing in reach to land on: line up with each axis separately.
        self.assertClose(drafting.snap_move(square, (0.52, 0.28), [(9, 9)], [(1.5, 5), (7, 0.3)], 0.05), (0.5, 0.3))
        self.assertClose(drafting.snap_move(square, (0.5, 0.2), [(9, 9)], [(9, 9)], 0.05), (0.5, 0.2))
        self.assertClose(drafting.snap_move(square, (0.5, 0.2), [], [], 0.05), (0.5, 0.2))

    def test_snap_to_rays(self):
        rays = [(1, 0), (0, 2), (1, 1), (0, 0)]
        self.assertClose(drafting.snap_to_rays((1, 1), (3, 1.04), rays, 0.05)[0], (3, 1))
        self.assertClose(drafting.snap_to_rays((1, 1), (2, 2.02), rays, 0.05)[0], (2.01, 2.01))
        position, snapped = drafting.snap_to_rays((1, 1), (-1, 1), rays, 0.05)
        self.assertFalse(snapped, "behind the ray")
        self.assertClose(position, (-1, 1))

    def test_crosses_itself(self):
        fine = {
            "square": [(0, 0), (1, 0), (1, 1), (0, 1)],
            "clockwise": [(0, 1), (1, 1), (1, 0), (0, 0)],
            "extra point on a side": [(0, 0), (0.5, 0), (1, 0), (1, 1), (0, 1)],
            "notched": [(0, 0), (4, 0), (4, 3), (2, 1), (0, 3)],
            "sides in line": [(0, 0), (1, 0), (1, 1), (2, 1), (2, 0), (3, 0), (3, 2), (0, 2)],
        }
        crossed = {
            "bow tie": [(0, 0), (1, 1), (1, 0), (0, 1)],
            "spike": [(0, 0), (2, 0), (1, 0), (1, 1)],
            "corner touches a side": [(0, 0), (4, 0), (4, 3), (2, 0), (0, 3)],
            "spike at the start": [(1, 0), (0, 0), (2, 0), (1, 1)],
        }
        for scale in (1.0, 0.01):
            for name, polygon in fine.items():
                self.assertFalse(drafting.crosses_itself(np.array(polygon) * scale), name)
            for name, polygon in crossed.items():
                for k in range(len(polygon)):
                    turned = np.roll(np.array(polygon) * scale, k, axis=0)
                    self.assertTrue(drafting.crosses_itself(turned), name)


if __name__ == "__main__":
    unittest.main()
