# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import flatten
from surface_samples import grid, tube


class FlattenTest(unittest.TestCase):
    def test_cylinder_and_cone_develop_exactly_at_real_size(self):
        for taper in (0., .6, .95):
            vertices, faces = tube(taper=taper, slit=True)
            before = vertices.copy()
            flat = flatten.flatten(vertices, faces)
            self.assertFalse(flat.flipped)
            self.assertLess(flat.stretch.max(), 1e-8)
            np.testing.assert_array_equal(vertices, before)
            edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
            np.testing.assert_allclose(np.linalg.norm(flat.points[edges[:, 0]] - flat.points[edges[:, 1]], axis=1),
                                       np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1), atol=1e-9)

    def test_cone_with_an_apex_develops_exactly(self):
        angle = np.linspace(0, 2 * np.pi, 65)
        vertices = np.r_[np.column_stack([.2 * np.cos(angle), .2 * np.sin(angle), np.zeros(len(angle))]), [[0, 0, 1]]]
        faces = np.array([(i, i + 1, len(angle)) for i in range(len(angle) - 1)])
        result = flatten.flatten(vertices, faces)
        self.assertFalse(result.flipped)
        self.assertLess(result.stretch.max(), 1e-8)

    def test_curved_disk_has_no_flips_and_low_isometry_error(self):
        vertices, faces = grid()
        vertices[:, 2] = .04 * np.sin(vertices[:, 0] * np.pi) * np.sin(vertices[:, 1] * np.pi)
        result = flatten.flatten(vertices, faces)
        self.assertFalse(result.flipped)
        self.assertLess(result.stretch.max(), .025)
        self.assertLess(result.mean_stretch, .01)

    def test_scale_and_rigid_motion_do_not_change_stretch(self):
        vertices, faces = tube(taper=.5, slit=True)
        for factor in (.2, 8.):
            result = flatten.flatten(vertices[:, [2, 0, 1]] * factor + (4, 2, 3), faces)
            self.assertLess(result.stretch.max(), 1e-8)

    def test_crossings_and_touches(self):
        self.assertFalse(flatten.outline_crosses([(0, 0), (1, 0), (1, 1), (0, 1)]))
        self.assertTrue(flatten.outline_crosses([(0, 0), (1, 1), (0, 1), (1, 0)]))
        self.assertTrue(flatten.outline_crosses([(0, 0), (2, 0), (2, 2), (1, 0), (0, 2)]))

    def test_degenerate_faces_are_refused(self):
        with self.assertRaisesRegex(flatten.FlattenError, "zero area|thin"):
            flatten.flatten(np.array([(0, 0, 0), (1, 0, 0), (2, 0, 0)]), np.array([(0, 1, 2)]))


if __name__ == "__main__":
    unittest.main()
