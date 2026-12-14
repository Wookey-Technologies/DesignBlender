# SPDX-License-Identifier: Apache-2.0
import unittest

from collision_obj import parse_obj


class CollisionObjTest(unittest.TestCase):
    def test_vertex_colors_do_not_change_the_geometry(self):
        points = ["v 2 0 0", "v 3 0 0", "v 2 1 0"]
        face = "f 1/5/2 2/3/2 3/1/2"
        plain = parse_obj("\n".join([*points, face]))
        colored = parse_obj("\n".join([p + " 0.7 0.4 0.3" for p in points] + [face]))
        self.assertEqual(colored, plain)

    def test_relative_indices_count_only_vertices_before_the_face(self):
        points, triangles = parse_obj("v 0 0 0\nv 1 0 0\nv 1 1 0\nf -3//1 -2//1 -1//1\n"
                                      "v 0 1 0\nf 1 -2 -1\n")
        self.assertEqual(len(points), 4)
        self.assertEqual(triangles, [(0, 1, 2), (0, 2, 3)])

    def test_zero_and_out_of_range_indices_are_rejected(self):
        for index in (0, -4, 4):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, f"index {index} on OBJ line 4"):
                parse_obj(f"v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 {index}\n")

    def test_held_band_quads_still_split_into_triangles(self):
        _, triangles = parse_obj("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4 # base\n")
        self.assertEqual(triangles, [(0, 1, 2), (0, 2, 3)])
