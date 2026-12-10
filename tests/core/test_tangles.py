# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from tangles import crossings


class TangleTest(unittest.TestCase):
    def setUp(self):
        self.points = np.array([(0, 0, 0), (2, 0, 0), (0, 2, 0),
                                (0.5, 0.5, -1), (0.5, 0.5, 1), (3, 3, 1)], float)
        self.faces = np.array([(0, 1, 2), (3, 4, 5)])

    def test_crossed_faces_and_reversed_winding(self):
        self.assertEqual(crossings(self.points, self.faces), 2)
        self.assertEqual(crossings(self.points, self.faces[:, ::-1]), 2)

    def test_separated_faces(self):
        self.points[3:, 2] += 2
        self.assertEqual(crossings(self.points, self.faces), 0)

    def test_shared_points_are_ignored(self):
        self.assertEqual(crossings(self.points, [(0, 1, 2), (0, 2, 3)]), 0)
        # Sharing a triangle corner does not excuse its opposite edge.
        self.faces[1, 2] = 0
        self.assertEqual(crossings(self.points, self.faces), 1)

    def test_touching_and_coplanar_faces(self):
        self.points[3, 2] = 0
        self.assertEqual(crossings(self.points, self.faces), 0)
        self.points[:, 2] = 0
        self.assertEqual(crossings(self.points, self.faces), 0)

    def test_empty_cloth(self):
        self.assertEqual(crossings(np.empty((0, 3)), np.empty((0, 3), int)), 0)

    def test_an_edge_shared_by_faces_is_only_counted_once(self):
        points = np.vstack([self.points, (3, 3, -1)])
        faces = np.vstack([self.faces, (4, 3, 6)])
        # The upright pair shares its crossing edge, but each also meets the
        # horizontal triangle's diagonal. Three edge/face pairs cross.
        self.assertEqual(crossings(points, faces), 3)

    def test_large_faces_and_edges_are_not_lost_by_the_grid(self):
        points, faces = self.points.tolist(), self.faces.tolist()
        for i in range(30):
            start = len(points)
            points.extend([(10 + i, 10, 10), (10.0001 + i, 10, 10), (10 + i, 10.0001, 10)])
            faces.append((start, start + 1, start + 2))
        self.assertEqual(crossings(points, faces), 2)
