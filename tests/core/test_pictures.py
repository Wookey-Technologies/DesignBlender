# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import pictures
from designblender.core.pictures import Placement


def photographed(points, tilt=35.0, distance=1.4):
    """Where a camera leaning over a flat table sees these places, as picture fractions."""
    angle = math.radians(tilt)
    x, y = np.asarray(points, dtype=float).T
    depth = distance + y * math.sin(angle)
    return np.column_stack((0.5 + x / depth, 0.5 + y * math.cos(angle) / depth / 0.75))


class PicturesTest(unittest.TestCase):
    def setUp(self):
        self.placement = Placement((0.2, -0.1), math.radians(20), 0.8, 0.75)

    def table(self, placement, points):
        return pictures.project(pictures.matrix(placement), points)

    def test_places_outline_and_picking(self):
        flat = Placement((0.2, -0.1), 0.0, 0.8, 0.5)
        np.testing.assert_allclose(pictures.outline(flat), [(-0.2, -0.3), (0.6, -0.3), (0.6, 0.1), (-0.2, 0.1)])
        np.testing.assert_allclose(pictures.box(flat), pictures.outline(flat))
        turned = pictures.turned(flat, math.radians(90), (0.2, -0.1))
        np.testing.assert_allclose(pictures.outline(turned)[0], (0.4, -0.5), atol=1e-12)
        self.assertTrue(pictures.contains(turned, (0.3, -0.45)))
        self.assertFalse(pictures.contains(flat, (0.3, -0.45)))

    def test_two_marks_set_the_size_about_their_middle(self):
        marks = self.table(self.placement, [(0.1, 0.2), (0.7, 0.9)])
        result = pictures.sized(self.placement, *marks, 0.254)
        after = self.table(result, [(0.1, 0.2), (0.7, 0.9)])
        self.assertAlmostEqual(math.dist(*after), 0.254, places=12)
        np.testing.assert_allclose(after.mean(axis=0), marks.mean(axis=0), atol=1e-12)
        for a, b, length in ((marks[0], marks[0], 0.1), (*marks, 0.0), (*marks, -1.0)):
            with self.assertRaises(pictures.PictureError):
                pictures.sized(self.placement, a, b, length)

    def test_straighten_uses_the_nearer_direction_or_the_chosen_one(self):
        spots = [(0.3, 0.1), (0.35, 0.9)]
        for axis, across in ((None, 0), (1, 0), (0, 1)):
            for order in (spots, spots[::-1]):  # the order of clicking doesn't matter
                marks = self.table(Placement(width=0.8, aspect=0.75), order)
                result = pictures.straightened(Placement(width=0.8, aspect=0.75), *marks, axis)
                after = self.table(result, order)
                self.assertAlmostEqual(after[0][across], after[1][across], places=12)
                np.testing.assert_allclose(after[1], marks[1], atol=1e-12)
                self.assertLessEqual(abs(result.rotation), math.pi / 2)

    def test_four_marks_undo_perspective(self):
        sheet = np.array([(-0.2, -0.1), (0.097, -0.1), (0.097, 0.11), (-0.2, 0.11)])
        elsewhere = np.array([(-0.35, -0.25), (0.4, -0.2), (0.3, 0.35), (-0.3, 0.3), (0.0, 0.0)])
        seen = self.table(self.placement, photographed(sheet))
        for order in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]):
            result = pictures.flattened(self.placement, seen[order], 0.297, 0.21)
            after = self.table(result, photographed(np.concatenate((sheet, elsewhere))))
            offset = after[0] - sheet[0]
            np.testing.assert_allclose(after - offset, np.concatenate((sheet, elsewhere)), atol=1e-9)
            for spot in after[4:]:
                self.assertTrue(pictures.contains(result, spot))
        # A corrected picture is still moved, sized and corrected like any other.
        marks = after[:2]
        again = self.table(pictures.sized(result, *marks, 0.5), photographed(sheet[:2]))
        self.assertAlmostEqual(math.dist(*again), 0.5, places=9)
        twice = pictures.flattened(result, after[:4], 0.594, 0.42)
        self.assertAlmostEqual(math.dist(*self.table(twice, photographed(elsewhere[:2]))),
                               2 * math.dist(*elsewhere[:2]), places=9)

    def test_far_part_of_a_steep_photo_is_left_out(self):
        sheet = np.array([(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)])
        result = pictures.flattened(
            Placement(aspect=0.75), self.table(Placement(aspect=0.75), photographed(sheet, 80, 0.6)), 0.2, 0.2)
        outline = pictures.outline(result)
        self.assertTrue(np.isfinite(outline).all())
        self.assertLess(np.ptp(outline, axis=0).max(), 12.0)
        for corner in outline:
            self.assertTrue(pictures.contains(result, corner + (outline.mean(axis=0) - corner) * 1e-6))

    def test_bad_rectangles_are_refused(self):
        for marks in ([(0, 0), (1, 0), (2, 0), (3, 0)], [(0, 0), (1, 0), (1, 1), (0, 0)],
                      [(0, 0), (1, 0), (0.3, 0.3), (0, 1)]):
            with self.assertRaises(pictures.PictureError):
                pictures.flattened(self.placement, marks, 0.2, 0.3)


if __name__ == "__main__":
    unittest.main()
