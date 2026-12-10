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

    def test_repeated_checks_use_current_positions_and_triangle_indices(self):
        self.assertEqual(crossings(self.points, self.faces), 2)
        self.faces[1, 2] = 0
        self.assertEqual(crossings(self.points, self.faces), 1)
        self.points[3:, 2] += 2
        self.assertEqual(crossings(self.points, self.faces), 0)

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

    def test_pairs_in_several_cells_and_batches_are_counted_once(self):
        copies = 240
        points = np.tile(self.points, (copies, 1))
        faces = np.concatenate([self.faces + i * len(self.points) for i in range(copies)])
        self.assertEqual(crossings(points, faces), 2 * copies * copies)

    def test_distant_tiny_faces_do_not_overflow_grid_keys(self):
        points, faces = self.points.tolist(), self.faces.tolist()
        for i in range(30):
            start = len(points)
            points.extend([(10000 + i, 10000, 10000), (10000 + i + 1e-8, 10000, 10000),
                           (10000 + i, 10000 + 1e-8, 10000)])
            faces.append((start, start + 1, start + 2))
        self.assertEqual(crossings(points, faces), 2)

    def test_random_cloth_matches_all_edge_face_intersections_without_a_grid(self):
        for seed in range(20):
            rng = np.random.default_rng(seed)
            points = rng.normal(size=(12, 3))
            faces = np.array([rng.choice(len(points), 3, replace=False) for _ in range(8)])
            edges = {tuple(sorted((a, b))) for face in faces for a, b in zip(face, np.roll(face, -1))}
            expected = 0
            for a, b in edges:
                for face in faces:
                    if a in face or b in face:
                        continue
                    origin, second, third = points[face]
                    direction = points[b] - points[a]
                    u, v = second - origin, third - origin
                    normal = np.cross(u, v)
                    if np.dot(points[a] - origin, normal) * np.dot(points[b] - origin, normal) >= 0:
                        continue
                    fraction, s, t = np.linalg.solve(np.column_stack([direction, -u, -v]), origin - points[a])
                    expected += 0 < fraction < 1 and s >= -1e-10 and t >= -1e-10 and s + t <= 1 + 1e-10
            with self.subTest(seed=seed):
                self.assertEqual(crossings(points, faces), expected)
