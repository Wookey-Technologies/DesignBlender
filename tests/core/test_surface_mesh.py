# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import surface_mesh, surface_pattern
from surface_samples import tube


class SurfaceMeshTest(unittest.TestCase):
    def test_dense_curved_copy_keeps_boundaries_seams_and_topology(self):
        vertices, faces = tube(96, 64, bend=1.2)
        before = vertices.copy()
        marked = list(range(0, len(vertices), 96))
        points, triangles = surface_mesh.coarsen(vertices, faces, marked)
        self.assertLess(len(triangles), len(faces) / 2)
        np.testing.assert_array_equal(vertices, before)
        owners, old = surface_pattern._edges(triangles), surface_pattern._edges(faces)
        self.assertTrue(all(len(sides) <= 2 for sides in owners.values()))
        self.assertEqual({e for e, sides in owners.items() if len(sides) == 1},
                         {e for e, sides in old.items() if len(sides) == 1})
        self.assertTrue(set(marked) <= set(triangles.ravel()))
        np.testing.assert_array_equal(points[marked], vertices[marked])
        self.assertEqual(len(np.unique(triangles)) - len(owners) + len(triangles),
                         len(np.unique(faces)) - len(old) + len(faces))

    def test_dense_developable_surface_stays_exact(self):
        for taper in (0., .6, 1.):
            vertices, faces = tube(96, 64, taper=taper)
            if taper == 1:
                tip = 96 * 64
                vertices = vertices[:tip + 1]
                faces = np.where(faces >= tip, tip, faces)
                faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
            points, triangles = surface_mesh.coarsen(vertices, faces)
            np.testing.assert_array_equal(points, vertices)
            np.testing.assert_array_equal(triangles, faces)


if __name__ == "__main__":
    unittest.main()
