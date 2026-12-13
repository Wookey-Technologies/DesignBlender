# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import retarget


class Plane:
    def __call__(self, points):
        return points[:, 2], np.tile([0., 0., 1.], (len(points), 1))

    def crossings(self, points, triangles):
        return []


class RetargetTest(unittest.TestCase):
    def test_grade_scales_ease_when_fitting_a_different_surface(self):
        points = np.array([[0., 0., .04], [.1, 0., .04], [0., .1, .04]])
        faces = np.array([[0, 1, 2]])
        mapped = points * .25
        mapped[:, 2] = .02
        moved = retarget.clearance(points, faces, mapped, Plane(), Plane(), .001, factor=.25)
        np.testing.assert_allclose(moved[:, 2], .01, atol=.00001)

    def test_keep_clear_placement_when_restoring_ease_would_cross_a_fold(self):
        start = np.array([[0., 0., .1], [.1, 0., .1], [0., .1, .1],
                          [.02, .02, .11], [.09, .01, .11], [.01, .09, .11]])
        # The high corner of the first piece used to be clear of the second.
        old = start.copy()
        old[0, 2] = .3
        old[3:, 0] += .2
        moved = retarget.clearance(old, np.arange(6).reshape(2, 3), start, Plane(), Plane(), .001)
        np.testing.assert_array_equal(moved, start)

    def test_only_a_uniform_copy_can_skip_surface_fitting(self):
        vertices = np.array([[0., 0., 1.], [1., 0., 1.], [0., 2., 0.], [1., 1., 0.]])
        turn = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
        copy = .1 * vertices @ turn.T + [2, 3, 4]
        rotation, factor, offset = retarget.similarity(vertices, copy)
        np.testing.assert_allclose(rotation, turn, atol=1e-12)
        self.assertAlmostEqual(factor, .1)
        np.testing.assert_allclose(offset, [2, 3, 4])
        self.assertIsNone(retarget.similarity(vertices, copy * [-1, 1, 1]))
        copy[1, 0] += .01
        self.assertIsNone(retarget.similarity(vertices, copy))


if __name__ == "__main__":
    unittest.main()
