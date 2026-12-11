# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import surface_mesh, surface_pattern
from surface_samples import tube


class SurfaceMeshTest(unittest.TestCase):
    def test_even_mesh_keeps_openings_winding_and_marked_paths(self):
        vertices, faces = tube(24, 8, bend=1.2)
        marked = {(24 * j, 24 * (j + 1)) for j in range(8)}
        before = vertices.copy(), faces.copy()
        points, triangles, seams = surface_mesh.even(vertices, faces, marked, target=700)
        owners = surface_pattern._edges(triangles)
        chart = surface_pattern._open(triangles, np.arange(len(triangles)), set())
        self.assertEqual(len(chart.source), len(np.unique(triangles)))
        self.assertEqual(len(chart.boundary), 2)
        self.assertEqual(len(chart.source) - len(owners) + len(triangles), 0)
        self.assertTrue(all(len(sides) <= 2 for sides in owners.values()))
        self.assertTrue(seams <= owners.keys())
        original = vertices[np.unique(list(marked))]
        np.testing.assert_array_equal(points[np.unique(list(marked))], original)
        for a, b in seams:
            samples = points[[a, b]]
            distance = []
            for c, d in marked:
                along = vertices[d] - vertices[c]
                t = np.clip((samples - vertices[c]) @ along / (along @ along), 0, 1)
                distance.append(np.linalg.norm(samples - vertices[c] - t[:, None] * along, axis=1))
            self.assertLess(np.min(distance, axis=0).max(), 1e-10)
        for a, b in zip(before, (vertices, faces)):
            np.testing.assert_array_equal(a, b)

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
