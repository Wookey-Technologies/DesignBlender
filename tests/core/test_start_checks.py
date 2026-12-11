# SPDX-License-Identifier: Apache-2.0
"""Start surface checks on sparse, sewn and nearly touching triangles."""
import unittest

import numpy as np

from designblender.core import checks


def trousers_corner():
    # Two triangles at a pleated leg / cut waistband corner. Rounding their
    # nearly shared corner is enough to pierce the adjacent face.
    return np.array([
        [-.22019895911216736, -.2193865031003952, 1.0835559368133545],
        [-.21275070309638977, -.22026650607585907, 1.0716935396194458],
        [-.2082645148038864, -.21972288191318512, 1.083190679550171],
        [-.2071388214826584, -.21878986060619354, 1.1007916927337646],
        [-.2082645297050476, -.21972288191318512, 1.083190679550171],
        [-.19633184373378754, -.21966548264026642, 1.0828039646148682]])


class StartChecksTest(unittest.TestCase):
    def setUp(self):
        self.triangles = np.array([[0, 1, 2], [3, 4, 5]])
        self.positions = np.array([[-1,-1,0], [1,-1,0], [0,1,0],
                                   [0,0,-1], [0,0,1], [2,0,1]], float)

    def test_crossing_between_vertices_and_sewn_corner_is_not_exempt(self):
        for seams in ((), [(np.array([0]), np.array([5]))]):
            result = checks.check_cloth_crossings(self.positions, self.triangles, seams)
            np.testing.assert_array_equal(result.detail['face_pairs'], [[0, 1]])
        # Even a shared actual corner does not excuse the opposite edge.
        self.triangles[1, 2] = 0
        self.assertEqual(checks.check_cloth_crossings(self.positions, self.triangles).count, 2)

    def test_large_body_face_between_cloth_points_and_nonhuman_facing(self):
        body = np.array([[-1,-1,0], [1,-1,0], [0,1,0], [0,0,-1]], float)
        faces = np.array([[0,1,2], [0,3,1], [1,3,2], [2,3,0]])
        cloth = np.array([[-2,0,-.2], [2,0,-.2], [0,0,2.]])
        frame = np.array([[0,1,0], [0,0,1], [1,0,0]])
        for rotation, scale in ((np.eye(3), 1.), (frame, .03), (frame, 7.)):
            b, p = body @ rotation * scale, cloth @ rotation * scale
            self.assertEqual(checks.check_body_penetration(b, faces, p).count, 0)
            result = checks.check_surface_crossings(p, [[0,1,2]], b, faces)
            self.assertEqual(result.count, 1)
            self.assertGreater(result.detail['pairs'], 0)

    def test_shallow_contact_and_touching_sewn_edges_are_quiet(self):
        first = np.array([[-.1,-.1,0], [.1,-.1,0], [0,.1,0]])
        second = first.copy()
        second[:, 2] = [-5e-11, -5e-11, 5e-11]
        self.assertEqual(checks.check_cloth_crossings(np.r_[first, second], self.triangles).count, 0)
        second = np.array([[-.1,-.1,0], [.1,-.1,0], [0,-.2,0]])
        self.assertEqual(checks.check_cloth_crossings(np.r_[first, second], self.triangles).count, 0)

    def test_coplanar_positive_area_and_fixed_pairs(self):
        first = self.positions[:3]
        self.assertEqual(checks.check_cloth_crossings(np.r_[first, first], self.triangles).count, 2)
        self.assertEqual(checks.check_cloth_crossings(np.r_[first, first], self.triangles,
                                                     moving=np.zeros(2, bool)).count, 0)

    def test_trousers_corner_survives_the_broad_phase_and_sewing(self):
        positions = trousers_corner()
        result = checks.check_cloth_crossings(positions, self.triangles, [(np.array([2]), np.array([4]))])
        self.assertEqual(result.count, 2)
        np.testing.assert_array_equal(result.detail['face_pairs'], [[0, 1]])


if __name__ == '__main__':
    unittest.main()
