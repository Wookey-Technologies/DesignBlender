# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import placement
from designblender.core.document import Placement
from samples import two_panels


class PlacementTest(unittest.TestCase):
    def test_flat(self):
        g = two_panels()
        piece, half = g.pieces[0], math.sqrt(0.5)
        points = np.array([(0.0, 0.0), (0.1, 0.0), (0.0, 0.2)])
        with self.assertRaisesRegex(placement.PlacementError, "Front is not placed"):
            placement.positions(g, piece, points)
        # A quarter turn about +X stands the piece up, its front toward -Y.
        piece.placement = Placement(location=(1.0, 2.0, 3.0), rotation=(half, half, 0.0, 0.0))
        np.testing.assert_allclose(placement.positions(g, piece, points),
                                   [(1, 2, 3), (1.1, 2, 3), (1, 2, 3.2)], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
