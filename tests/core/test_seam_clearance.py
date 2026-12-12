# SPDX-License-Identifier: Apache-2.0
"""Clear starting overlaps and touching stitches at open junctions."""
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

    def test_touching_outer_layers_of_an_open_join(self):
        # Both outer layers are sewn to the middle one, not directly to each other.
        p, rest, triangles, _ = sewn_overlap(0)
        seams = [(np.array([1]), np.array([8])), (np.array([8]), np.array([4]))]
        p = np.vstack([p, [[1., 0., 1.], [2., 0., 1.], [1., 1., 1.]]])
        rest = np.vstack([rest, [[6., 0.], [7., 0.], [6., 1.]]])
        triangles = np.vstack([triangles, [8, 9, 10]])
        locked = np.arange(len(p)) < 4
        for offset in (0., 3e-8):
            p[4, 0] = 1. + offset
            result = seam_clearance.separate(p, rest, triangles, seams, locked=locked)
            np.testing.assert_array_equal(result[locked], p[locked])
            np.testing.assert_array_equal(result[5:], p[5:])
            self.assertGreater(result[4, 0] - p[4, 0], seam_clearance.TOUCH)
            self.assertAlmostEqual(np.linalg.norm(result[4] - p[4]), seam_clearance.SETBACK)
            self.assertFalse(crossings(result, triangles))
            np.testing.assert_array_equal(result, seam_clearance.separate(
                p, rest, triangles, seams[::-1], locked=locked))

        # With both sides free, roundoff either side of the common corner
        # gives exactly the same start as storing the corner once.
        p[4] = p[1]
        exact = seam_clearance.separate(p, rest, triangles, seams)
        self.assertGreater(np.linalg.norm(exact[1] - exact[4]), seam_clearance.TOUCH)
        p[[1, 4], 2] = [-3e-8, 3e-8]
        np.testing.assert_array_equal(seam_clearance.separate(p, rest, triangles, seams), exact)

    def test_closed_junction_stays_exact(self):
        p, rest, triangles, seams = sewn_overlap(0)
        p = np.vstack([p, [p[1], [1., 0., -1.], [1., 1., -1.]]])
        rest = np.vstack([rest, [[6., 0.], [7., 0.], [6., 1.]]])
        triangles = np.vstack([triangles, [8, 9, 10]])
        seams.append((np.array([1]), np.array([8])))
        for gap in (0., .0008):
            p[8, 2] = -gap
            self.assertIs(seam_clearance.separate(p, rest, triangles, seams), p)

    def test_another_join_beyond_a_closed_collar_stays_separate(self):
        # The collar touches the stand at 1. The stand halves are 0.8 mm
        # apart all along their seam. Only the neckline at 0 is open.
        p, rest, triangles, seams = sewn_overlap(0)
        p = np.vstack([p, p[[0, 1, 3]] - [0, 0, .0008], p[[0, 1, 3]] - [0, 0, .06]])
        rest = np.vstack([rest, rest[[0, 1, 3]] + 6, rest[[0, 1, 3]] + 8])
        triangles = np.vstack([triangles, [8, 9, 10], [11, 12, 13]])
        seams.extend([(np.array([0, 1]), np.array([8, 9])), (np.array([0]), np.array([11]))])
        self.assertIs(seam_clearance.separate(p, rest, triangles, seams), p)

    def test_an_aligned_edge_needs_only_a_small_clearance(self):
        p, rest, triangles, seams = sewn_overlap(0)
        p = np.vstack([p, p[[0, 1, 3]] - [0, 0, 1.]]) * .02
        rest = np.vstack([rest, rest[[0, 1, 3]] + 6]) * .02
        triangles = np.vstack([triangles, [8, 9, 10]])
        seams.append((np.array([1]), np.array([9])))
        result = seam_clearance.separate(p, rest, triangles, seams)
        a, b = seams[0]
        self.assertTrue((np.linalg.norm(result[a] - result[b], axis=1) > seam_clearance.TOUCH).all())
        self.assertLess(np.linalg.norm(result - p, axis=1).max(), .000005)

        # Far from the origin the smallest move would disappear on save.
        saved = seam_clearance.separate(p + 128., rest, triangles, seams).astype(np.float32)
        self.assertTrue((np.linalg.norm(saved[a] - saved[b], axis=1) > seam_clearance.TOUCH).all())

    def test_candidate_faces_along_a_long_edge_match_all_pairs(self):
        # Include one large triangle outside the normal grid size and
        # stationary faces on both sides of the moving row.
        x, y = np.indices((80, 3)).reshape(2, -1)
        low = np.column_stack([x, y, np.zeros(len(x))]) * .01
        high = low + .011
        high[0] = (.705, .02, .01)
        moving = y == 1
        a, b = checks._box_pairs(low, high, moving=moving)
        overlap = (low[:, None] <= high[None]).all(axis=2)
        expected = overlap & overlap.T & (moving[:, None] | moving[None])
        np.testing.assert_array_equal([a, b], np.nonzero(np.triu(expected, 1)))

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
