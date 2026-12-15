# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.solver.openings import separate

# Two squares that meet along x = 1: vertices 1, 2 and 4, 7 coincide.
POSITIONS = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                      (1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0)], float)
TRIANGLES = np.array([(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)])
FREE = np.zeros(8, bool)


class OpeningsTest(unittest.TestCase):
    def test_unsewn_points_move_toward_their_own_cloth(self):
        for scale in (.001, 1, 50):
            moved = separate(POSITIONS * scale, TRIANGLES, [], FREE) / scale
            self.assertTrue((moved[[1, 2], 0] < 1).all())
            self.assertTrue((moved[[4, 7], 0] > 1).all())
            self.assertLess(np.abs(moved - POSITIONS).max(), .05)
            np.testing.assert_array_equal(moved[[0, 3, 5, 6]] * scale, (POSITIONS * scale)[[0, 3, 5, 6]])

    def test_sewn_points_stay_together(self):
        both = [(np.array([1, 2]), np.array([4, 7]))]
        np.testing.assert_array_equal(separate(POSITIONS, TRIANGLES, both, FREE), POSITIONS)
        moved = separate(POSITIONS, TRIANGLES, [(np.array([1]), np.array([4]))], FREE)
        np.testing.assert_array_equal(moved[[1, 4]], POSITIONS[[1, 4]])
        self.assertLess(moved[2, 0], moved[7, 0])

    def test_fixed_points_stay_and_the_other_side_moves(self):
        fixed = np.arange(8) < 4
        moved = separate(POSITIONS, TRIANGLES, [], fixed)
        np.testing.assert_array_equal(moved[:4], POSITIONS[:4])
        self.assertTrue((moved[[4, 7], 0] > 1).all())

    def test_a_short_edge_in_a_fold_stays_together_when_a_seam_opens(self):
        # These two neighbors round to one place but are still distinct.
        folded = POSITIONS.copy()
        folded[3] = (0, .0000004, 0)
        moved = separate(folded, TRIANGLES, [], FREE)
        np.testing.assert_array_equal(moved[[0, 3]], folded[[0, 3]])
        self.assertTrue((moved[[1, 2], 0] < 1).all())
        self.assertTrue((moved[[4, 7], 0] > 1).all())

    def test_cloth_without_shared_places_is_returned_as_it_is(self):
        apart = POSITIONS + np.where(np.arange(8) < 4, 0, .1)[:, None]
        self.assertIs(separate(apart, TRIANGLES, [], FREE), apart)


if __name__ == "__main__":
    unittest.main()
