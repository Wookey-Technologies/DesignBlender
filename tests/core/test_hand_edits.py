# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import hand_edits


class HandEditsTest(unittest.TestCase):
    def test_each_surface_turns_with_its_own_drape(self):
        before = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0],
                           [3, 0, 0], [4, 0, 0], [3, 1, 0]])
        triangles = np.array([[0, 1, 2], [3, 4, 5]])
        edges = np.array([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]])
        rotation = np.array([[0., 0, 1], [0, 1, 0], [-1, 0, 0]])
        after = before.copy()
        after[:3] = before[:3] @ rotation.T * 2 + (7, -3, 2)
        turns = hand_edits.turns(edges, triangles, before, after)
        np.testing.assert_allclose(turns[:3], np.tile(rotation, (3, 1, 1)), atol=1e-14)
        np.testing.assert_allclose(turns[3:], np.tile(np.eye(3), (3, 1, 1)), atol=1e-14)

    def test_unknown_vertices_do_not_turn_a_known_surface(self):
        before = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [100, -20, 9]])
        after = before.copy()
        after[3] = (-200, 11, -30)
        edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3]])
        turns = hand_edits.turns(edges, np.array([[0, 1, 2], [0, 1, 3]]), before, after,
                                 np.array([True, True, True, False]))
        np.testing.assert_allclose(turns, np.tile(np.eye(3), (4, 1, 1)), atol=1e-14)

    def test_new_cloth_continues_the_change_without_a_step_at_its_border(self):
        values = np.array([[.02, -.01], [0, 0], [0, 0], [9, 9]])
        result = hand_edits.spread(values, np.array([True, False, False, False]), np.array([[0, 1], [1, 2]]))
        np.testing.assert_allclose(result[:3], np.tile(values[0], (3, 1)), atol=1e-7)
        np.testing.assert_array_equal(result[3], 0)
