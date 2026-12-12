# SPDX-License-Identifier: Apache-2.0
"""Small overlaps beside a seam open at the start; everything else is left alone."""
import unittest

import numpy as np

from designblender.core import checks, seam_clearance


def sewn_overlap(overlap=.0004):
    """Two unit squares sewn along one edge, the second tilted and `overlap` too far in."""
    rest = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (3, 0), (4, 0), (4, 1), (3, 1)], float)
    positions = np.column_stack([rest, np.zeros(8)])
    positions[4:, 0] -= 2 + overlap
    positions[4:, 2] = positions[4:, 0] - 1 + overlap / 2
    triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    return positions, rest, triangles, [(np.array([1, 2]), np.array([4, 7]))]


def crossings(positions, triangles):
    return checks.check_cloth_crossings(positions, triangles).detail['pairs']


class SeamClearanceTest(unittest.TestCase):
    def test_small_overlap_opens_along_the_cloth_at_any_size_and_angle(self):
        p, rest, triangles, seams = sewn_overlap()
        turn, _ = np.linalg.qr(np.array([[1., 2, 3], [-3, 1, 2], [2, -3, 1]]))
        for scale in (.02, 1, 30):
            start = p @ turn * scale
            self.assertTrue(crossings(start, triangles))
            result = seam_clearance.separate(start, rest * scale, triangles, seams)
            self.assertFalse(crossings(result, triangles))
            self.assertFalse(crossings(result.astype(np.float32), triangles))
            # No more than about twice the overlap, and only beside the seam.
            self.assertLess(np.linalg.norm(result - start, axis=1).max(), .0012 * scale)
            np.testing.assert_array_equal(result[[0, 3, 5, 6]], start[[0, 3, 5, 6]])
            flat = result @ turn.T / scale
            np.testing.assert_allclose(flat[:4, 2], 0, atol=1e-12)
            np.testing.assert_allclose(flat[4:, 2], flat[4:, 0] - 1 + .0002, atol=1e-12)

    def test_clear_start_is_returned_as_it_is(self):
        p, rest, triangles, seams = sewn_overlap(-.01)
        read = []
        self.assertIs(seam_clearance.separate(p, rest, triangles, seams, obstacles=(read.append(1) for _ in '1')), p)
        self.assertEqual(read, [])

    def test_rounding_moves_the_crossing_to_the_next_stitch(self):
        # Two folded strips. The last stitch crosses in the solver and
        # the first crosses when the same positions are saved by Blender.
        edges = [(.046, 1.628), (.064, 1.62), (.064, 1.62), (.049, 1.632)]
        p = np.array([(x, y, z) for x, z in edges for y in (0, .02, .04)])
        p[3, 0] += 2e-8
        p[4, 0] -= 1e-8
        p[6, 2] += 1e-8
        p[8, 2] -= 1e-8
        rest = np.array([(x, y) for x in range(4) for y in range(3)]) * .02
        faces = np.array([[0, 3, 1], [1, 3, 4], [1, 4, 2], [2, 4, 5],
                          [6, 9, 7], [7, 9, 10], [7, 10, 8], [8, 10, 11]])
        seams = [(np.array([3, 4, 5]), np.array([6, 7, 8]))]
        self.assertTrue(crossings(p, faces))
        self.assertTrue(crossings(p.astype(np.float32), faces))
        result = seam_clearance.separate(p, rest, faces, seams)
        self.assertFalse(crossings(result, faces))
        self.assertFalse(crossings(result.astype(np.float32), faces))
        # Keep a small opening on both sides along the affected run.
        moved = np.linalg.norm(result[3:9] - p[3:9], axis=1)
        self.assertTrue(np.all((moved > 0) & (moved < 1e-5)))
        np.testing.assert_array_equal(result[[0, 1, 2, 9, 10, 11]], p[[0, 1, 2, 9, 10, 11]])

    def test_later_opening_clears_only_the_rounded_crossings(self):
        # A tilted strip meets a flap stored at Blender mesh precision.
        # Opening the far end first fails. Opening the near end leaves
        # the solver's crossings invisible on the rounded mesh.
        edges = [(.046, 1.628), (.064, 1.62), (.064, 1.62), (.049, 1.632)]
        p = np.array([(x, y * .02, z) for x, z in edges for y in range(5)])
        p[:10, 2] += np.tile([3, 2, 1, 0, -1], 2) * 6e-9
        p[10:15, 0] += np.array([5, 5, 28, -4, -30]) * 1e-9
        p[10:] = p[10:].astype(np.float32)
        rest = np.array([(x, y) for x in range(4) for y in range(5)]) * .02
        faces = np.vstack([np.array([[1, 0, 6], [0, 5, 6]]) + i for i in (0, 1, 2, 3, 10, 11, 12, 13)])
        seams = [(np.arange(5, 10), np.arange(10, 15))]
        self.assertTrue(crossings(p, faces))
        self.assertTrue(crossings(p.astype(np.float32), faces))
        result = seam_clearance.separate(p, rest, faces, seams)
        self.assertFalse(crossings(result, faces))
        self.assertFalse(crossings(result.astype(np.float32), faces))
        self.assertLess(np.linalg.norm(result - p, axis=1).max(), 1e-5)

    def test_deep_unsewn_and_held_crossings_stay(self):
        for overlap, sewn, held in ((.25, True, False), (.0004, False, False), (.0004, True, True)):
            p, rest, triangles, seams = sewn_overlap(overlap)
            result = seam_clearance.separate(p, rest, triangles, seams if sewn else [],
                                             locked=np.full(len(p), held))
            self.assertIs(result, p)

    def test_small_overlap_opens_beside_a_deep_one(self):
        p, rest, triangles, seams = sewn_overlap()
        deep, *_ = sewn_overlap(.25)
        points = np.concatenate([p, deep + (0, 5, 0)])
        faces = np.concatenate([triangles, triangles + 8])
        result = seam_clearance.separate(points, np.concatenate([rest, rest]), faces,
                                         seams + [(seams[0][0] + 8, seams[0][1] + 8)])
        np.testing.assert_array_equal(result[8:], points[8:])
        left = checks.check_cloth_crossings(result, faces).triangles
        self.assertTrue(len(left) and left.min() >= 4)

    def test_cloth_does_not_move_into_the_body(self):
        p, rest, triangles, seams = sewn_overlap()
        body = np.array([[.9999, -.1, -.1], [.9999, 1.1, -.1], [.9999, .5, .1]])
        self.assertIs(seam_clearance.separate(p, rest, triangles, seams, obstacles=[(body, np.array([[0, 1, 2]]))]), p)

    def test_thin_cloth_cannot_clear_a_crossing_by_turning_its_face_over(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [-1, .0001, 0],
                      [-.01, .00004, -.01], [.01, .00004, -.01], [0, .00004, .01]])
        rest = np.vstack([p[:3, :2], [[2, 0], [2.02, 0], [2.01, .02]]])
        triangles = np.array([[0, 1, 2], [3, 4, 5]])
        seams = [(np.array([0, 1]), np.array([3, 4]))]
        self.assertTrue(crossings(p, triangles))
        result = seam_clearance.separate(p, rest, triangles, seams,
                                         locked=np.array([False]*3 + [True]*3))
        self.assertIs(result, p)


if __name__ == '__main__':
    unittest.main()
