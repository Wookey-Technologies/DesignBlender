# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np

from designblender.core import curves, document, editing, flatten, sewing, surface_mesh, surface_panels, surface_pattern as surface
from surface_samples import lowpoly, organic, tube


class LowPolyTest(unittest.TestCase):
    def test_rotated_uneven_creature_keeps_the_limit_after_size_correction(self):
        vertices, faces, all_faces, _ = lowpoly()
        axis = np.array([.3, -.5, .8])
        axis /= np.linalg.norm(axis)
        x, y, z = axis
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        rotation = np.eye(3) + np.sin(1.1) * cross + (1 - np.cos(1.1)) * (cross @ cross)
        vertices = (vertices * (1.2, .83, 1.08)) @ rotation.T + (2, -.4, .7)
        normals = surface.vertex_normals(vertices, all_faces)
        result = surface.build(vertices, faces, normals=normals)
        self.assertTrue(result.rounded)
        self.assertLessEqual(len(result.charts), 6)
        self.assertTrue(all(surface._good_panel(c, .1) for c in result.charts))

    def test_creature_recovers_six_simple_panels_without_changing_the_body(self):
        vertices, faces, _, normals = lowpoly()
        before = vertices.copy(), faces.copy(), normals.copy()
        result = surface.build(vertices, faces, normals=normals)
        self.assertTrue(result.rounded)
        self.assertLessEqual(len(result.charts), 6)
        self.assertLessEqual(result.worst_stretch, .1)
        garment = document.new_garment("Coarse creature")
        surface.add_to_garment(garment, result)
        for chart in result.charts:
            self.assertTrue(surface._good_panel(chart, .1))
        for piece in garment.pieces:
            outline = np.concatenate([curves.flatten(editing.edge_curve(piece, e), .0005)[:-1] for e in piece.outline])
            self.assertTrue(surface_panels.good_shape(outline))
            self.assertFalse(flatten.outline_crosses(outline))
            self.assertLessEqual(len(piece.outline), 12)
        for seam in garment.seams:
            a, b = sewing.side_length(garment, seam.a), sewing.side_length(garment, seam.b)
            self.assertLess(abs(a - b) / min(a, b), .01)
        for a, b in zip(before, (vertices, faces, normals)):
            np.testing.assert_array_equal(a, b)

    def test_rounding_keeps_the_exact_boundary_and_marked_paths(self):
        vertices, faces = tube(8, 3, bend=1.2)
        normals = surface.vertex_normals(vertices, faces)
        seams = {(j * 8, (j + 1) * 8) for j in range(3)}
        p, t, n, marked, size = surface_mesh._rounded(vertices, faces, normals, seams)
        again = surface_mesh._rounded(vertices, faces, normals, seams)
        for a, b in zip((p, t, n), again[:3]):
            np.testing.assert_array_equal(a, b)
        boundary = {e for e, sides in surface._edges(faces).items() if len(sides) == 1}
        edges = {e for e, sides in surface._edges(t).items() if len(sides) == 1} | marked
        self.assertEqual(len(edges), 4 * len(boundary | seams))
        for a, b in edges:
            matched = False
            for c, d in boundary | seams:
                direction = vertices[d] - vertices[c]
                weights = (p[[a, b]] - vertices[c]) @ direction / (direction @ direction)
                projected = vertices[c] + weights[:, None] * direction
                if np.allclose(p[[a, b]], projected, atol=1e-12) and (weights >= -1e-12).all() and (weights <= 1 + 1e-12).all():
                    matched = True
                    break
            self.assertTrue(matched)
        self.assertGreaterEqual(size, 1)
        np.testing.assert_array_equal(p[np.unique(list(boundary | seams))], vertices[np.unique(list(boundary | seams))])

    def test_coarse_cylinder_uses_its_plain_exact_development_first(self):
        vertices, faces = tube(8, 2)
        self.assertTrue(surface_mesh._coarse(vertices, faces))
        with patch.object(surface_mesh, "_rounded", side_effect=AssertionError("Plain development was skipped")):
            result = surface.build(vertices, faces, ease=0)
        self.assertFalse(result.rounded)
        self.assertEqual(len(result.charts), 1)
        self.assertLess(result.worst_stretch, 1e-10)
        smooth, triangles = tube(64, 4, bend=1.2)
        self.assertFalse(surface_mesh._coarse(smooth, triangles))

    def test_reducing_a_fine_source_does_not_enable_rounding(self):
        vertices, faces = tube(32, 2)
        _, reduced = tube(8, 2)
        reduced = (reduced // 8) * 32 + (reduced % 8) * 4
        self.assertFalse(surface_mesh._coarse(vertices, faces))
        self.assertTrue(surface_mesh._coarse(vertices, reduced))
        with patch.object(surface_mesh, "coarsen", return_value=(vertices, reduced)), \
                patch.object(surface, "_plan", side_effect=surface.SurfaceError("Plain solve refused")), \
                patch.object(surface_mesh, "_rounded", side_effect=AssertionError("Fine source was rounded")):
            with self.assertRaisesRegex(surface.SurfaceError, "Plain solve refused"):
                surface.build(vertices, faces)

    def test_strict_torso_stops_with_a_useful_message(self):
        vertices, faces, normals = organic("torso")
        with self.assertRaisesRegex(surface.SurfaceError, r"Stopped.*5%.*mark simpler seams.*smaller region"):
            surface.build(vertices, faces, normals=normals, max_stretch=.05)

    def test_hem_meets_the_saved_sewn_curve_squarely(self):
        vertices, faces, normals = organic("torso")
        result = surface.build(vertices, faces, normals=normals)
        garment = document.new_garment("Torso")
        surface.add_to_garment(garment, result)
        sewn = {span.edge for seam in garment.seams for span in seam.a + seam.b}
        corners = 0
        for piece in garment.pieces:
            for previous, edge in zip(piece.outline, piece.outline[1:] + piece.outline[:1]):
                if (previous.id in sewn) == (edge.id in sewn):
                    continue
                a, b = editing.edge_curve(piece, previous), editing.edge_curve(piece, edge)
                incoming, outgoing = a[-1] - a[-2], b[1] - b[0]
                cosine = abs(incoming @ outgoing) / (np.linalg.norm(incoming) * np.linalg.norm(outgoing))
                self.assertLess(cosine, .01)
                corners += 1
        self.assertGreater(corners, 12)

    def test_hem_fairing_stays_within_one_face_width(self):
        t = np.linspace(0, 1, 31)
        points = np.column_stack([t, .03 * np.sin(t * np.pi)])
        curve = surface._hem(points, np.array([-.1, 1]), np.array([.1, 1]), .04)
        self.assertIsNotNone(curve)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        fitted = curves.evaluate(curve, arc / arc[-1])
        self.assertLessEqual(np.linalg.norm(fitted - points, axis=1).max(), .04)
        np.testing.assert_array_equal(curve[[0, -1]], points[[0, -1]])
        self.assertIsNone(surface._hem(points, np.array([.1, 1]), np.array([-.1, 1]), .04))


if __name__ == "__main__":
    unittest.main()
