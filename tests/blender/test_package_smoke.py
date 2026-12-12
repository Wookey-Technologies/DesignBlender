# SPDX-License-Identifier: Apache-2.0
"""Regression cases for the installed T-shirt checks."""
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from designblender.core import seam_gaps
from package import smoke


class ShirtTest(unittest.TestCase):
    def test_a_whole_shirt_moved_sideways_is_no_longer_worn(self):
        # A tube and form away from the world origin.
        center = np.array([2., 3., -1.])
        ring = np.array([[-.2, -.1, 0], [.2, -.1, 0], [.2, .1, 0], [-.2, .1, 0]])
        positions = np.vstack([ring - (0, 0, .3), ring + (0, 0, .3)]) + center
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            faces.extend([(i, j, j + 4), (i, j + 4, i + 4)])
        body = SimpleNamespace(positions=center + (positions - center) * .9)
        smoke.check_worn(body, positions, np.array(faces))
        with self.assertRaisesRegex(AssertionError, "fell off"):
            smoke.check_worn(body, positions + (1, 0, 0), np.array(faces))
        with self.assertRaisesRegex(AssertionError, "touches nothing"):
            smoke.check_worn(body, center + 2 * (positions - center), np.array(faces))

    def test_widest_gap_includes_indirect_pairs_at_a_corner(self):
        chains = [SimpleNamespace(seam=str(i), a=np.array([i]), b=np.array([i + 1]), gap=0) for i in (0, 1)]
        mesh = SimpleNamespace(chains=chains, triangles=[])
        end = np.zeros((3, 3))
        with mock.patch.object(smoke, "installed", return_value=seam_gaps):
            self.assertEqual(smoke.check_seams(mesh, end), 0.)
            end[:, 0] = [-.75e-6, 0, .75e-6]
            with self.assertRaisesRegex(AssertionError, "Open seam"):
                smoke.check_seams(mesh, end)
