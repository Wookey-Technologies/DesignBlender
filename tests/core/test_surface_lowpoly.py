# SPDX-License-Identifier: Apache-2.0
import unittest
from functools import lru_cache
from unittest.mock import patch

import numpy as np

from designblender.core import curves, document, editing, flatten, sewing, surface_mesh, surface_panels, surface_pattern as surface
from surface_samples import animal, lowpoly, organic, tube


@lru_cache(maxsize=1)
def creature_pattern():
    vertices, faces, _, normals = lowpoly()
    before = vertices.copy(), faces.copy(), normals.copy()
    result = surface.build(vertices, faces, normals=normals)
    return result, (vertices, faces, normals), before


class LowPolyTest(unittest.TestCase):
    def test_a_sparse_rim_corner_is_not_recut_as_repeated_zigzags(self):
        vertices, faces, body, normals = lowpoly()
        chart = surface._open(faces, np.arange(len(faces)), set())
        loops = [chart.source[l] for l in chart.boundary]
        edges = np.array(list(surface._edges(faces)))
        width = np.median(np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1))
        p, t, n = surface._fair_selection(vertices, faces, normals, loops, (), body, width)
        np.testing.assert_array_equal(p, vertices)
        np.testing.assert_array_equal(t, faces)
        np.testing.assert_array_equal(n, normals)

    def test_a_refused_broad_plan_keeps_the_valid_plain_pattern(self):
        from designblender.core import surface_tailor
        vertices, faces, body, normals, seams = animal("barrel-rug")
        with patch.object(surface_tailor, "halves", side_effect=surface.SurfaceError("No broad plan")):
            result = surface.build(vertices, faces, seams, normals=normals, body_triangles=body,
                                   ease=.0163, collision_gap=.0013)
        self.assertFalse(result.rounded)
        self.assertTrue(all(surface._good_panel(c, .1) for c in result.charts))

    def test_animal_coat_has_broad_panels_without_scraps_or_marked_seams(self):
        vertices, faces, body, normals, seams = animal()
        before = vertices.copy(), faces.copy(), normals.copy()
        result = surface.build(vertices, faces, seams, normals=normals, body_triangles=body,
                               ease=.0163, collision_gap=.0013)
        self.assertTrue(result.rounded)
        self.assertLessEqual(len(result.charts), 8)
        self.assertLessEqual(result.worst_stretch, .1)
        areas = []
        garment = document.new_garment("Animal coat")
        surface.add_to_garment(garment, result)
        for chart, piece in zip(result.charts, garment.pieces):
            self.assertTrue(surface._good_panel(chart, .1))
            outline = np.concatenate([curves.flatten(editing.edge_curve(piece, e), .0005)[:-1]
                                      for e in piece.outline])
            self.assertFalse(flatten.outline_crosses(outline))
            self.assertTrue(surface_panels.good_shape(outline))
            self.assertLessEqual(len(piece.outline), 12)
            areas.append(abs(np.cross(outline, np.roll(outline, -1, axis=0)).sum()) / 2)
        self.assertGreater(min(areas), sum(areas) * .03)
        for a, b in zip(before, (vertices, faces, normals)):
            np.testing.assert_array_equal(a, b)

    def test_new_cuts_keep_both_sides_of_marked_animal_seams_together(self):
        for name in ("marked-back", "marked-rug", "marked-short"):
            with self.subTest(name=name):
                vertices, faces, body, normals, seams = animal(name)
                result = surface.build(vertices, faces, seams, normals=normals, body_triangles=body,
                                       ease=.0163, collision_gap=.0013, smooth_edges=False)
                self.assertLessEqual(len(result.charts), 8)
                boundary = np.array([e for e, sides in surface._edges(faces).items() if len(sides) == 1])
                offset = vertices + .0163 * normals
                a, b = offset[boundary[:, 0]], offset[boundary[:, 1]]
                direction = b - a
                paired = {side for pair in result.seams for side in pair}
                for i, chart in enumerate(result.charts):
                    for loop in chart.boundary:
                        for u, v in zip(loop, np.roll(loop, -1)):
                            if (i, int(u), int(v)) in paired:
                                continue
                            points = result.positions[chart.source[[u, v]]]
                            fraction = np.clip(np.einsum('ijk,jk->ij', points[:, None] - a, direction)
                                               / (direction**2).sum(axis=1), 0, 1)
                            distance = np.linalg.norm(points[:, None] - a - fraction[:, :, None] * direction, axis=2)
                            self.assertLess(distance.min(axis=1).max(), 1e-7,
                                            "An internal cut was left as a free hem")

    def test_rotated_uneven_creature_keeps_the_limit_after_size_correction(self):
        vertices, faces, all_faces, _ = lowpoly()
        axis = np.array([.3, -.5, .8])
        axis /= np.linalg.norm(axis)
        x, y, z = axis
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        rotation = np.eye(3) + np.sin(1.1) * cross + (1 - np.cos(1.1)) * (cross @ cross)
        vertices = (vertices * (1.2, .83, 1.08)) @ rotation.T + (2, -.4, .7)
        normals = surface.vertex_normals(vertices, all_faces)
        result = surface.build(vertices, faces, normals=normals, ease=.0163, collision_gap=.0013)
        self.assertTrue(result.rounded)
        self.assertLessEqual(len(result.charts), 6)
        self.assertTrue(all(surface._good_panel(c, .1) for c in result.charts))

    def test_creature_recovers_six_simple_panels_without_changing_the_body(self):
        result, (vertices, faces, normals), before = creature_pattern()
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

    def test_a_rigid_move_and_collision_gap_keep_the_creature_cuts(self):
        vertices, faces, _, normals = lowpoly()
        rotation = np.array([[.36, -.48, .8], [.8, .6, 0], [-.48, .64, .6]])
        moved = surface.build(vertices @ rotation.T + (2, -.4, .7), faces,
                              normals=normals @ rotation.T, ease=.018, collision_gap=.003)
        original = creature_pattern()[0]
        self.assertEqual(len(moved.charts), len(original.charts))
        self.assertTrue(moved.rounded)
        for a, b in zip(original.charts, moved.charts):
            np.testing.assert_array_equal(a.source, b.source)
            np.testing.assert_array_equal(a.triangles, b.triangles)
            p, q = a.flat.points, b.flat.points
            p, q = p - p.mean(axis=0), q - q.mean(axis=0)
            u, _, vh = np.linalg.svd(p.T @ q)
            np.testing.assert_allclose(p @ u @ vh, q, atol=1e-7)

    def test_coarse_torso_chooses_six_balanced_pieces_instead_of_scraps(self):
        vertices, faces, body, normals = lowpoly("ring-torso")
        result = surface.build(vertices, faces, normals=normals, body_triangles=body,
                               ease=.0163, collision_gap=.0013)
        self.assertTrue(result.rounded)
        self.assertLessEqual(len(result.charts), 6)
        self.assertGreaterEqual(len(result.charts), 2)
        areas = []
        for chart in result.charts:
            self.assertTrue(surface._good_panel(chart, .1))
            points = surface._panel_outline(chart)
            areas.append(abs(np.cross(points, np.roll(points, -1, axis=0)).sum()) / 2)
        self.assertGreater(min(areas), np.median(areas) * .2)
        areas = sorted(areas)
        np.testing.assert_allclose(areas[::2], areas[1::2], rtol=.01)
        garment = document.new_garment("Coarse torso")
        surface.add_to_garment(garment, result)
        sewn = {s.edge for seam in garment.seams for s in seam.a + seam.b}
        for piece in garment.pieces:
            for a, b in zip(piece.outline, piece.outline[1:] + piece.outline[:1]):
                if (a.id in sewn) == (b.id in sewn):
                    continue
                ca, cb = editing.edge_curve(piece, a), editing.edge_curve(piece, b)
                u, v = ca[-1] - ca[-2], cb[1] - cb[0]
                self.assertGreater(np.linalg.norm(u) * np.linalg.norm(v), 0)
                self.assertLess(abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)), .01)

    def test_whole_back_hem_is_fair_on_the_body_and_within_one_face(self):
        vertices, faces, body, normals = lowpoly("neck")
        chart = surface._open(faces, np.arange(len(faces)), set())
        loops = [chart.source[l] for l in chart.boundary]
        rim = max(loops, key=len)
        edges = np.array(list(surface._edges(faces)))
        width = float(np.median(np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)))
        points, triangles, _ = surface._fair_selection(vertices, faces, normals, loops, (), body, width)
        fitted = surface._open(triangles, np.arange(len(triangles)), set())
        boundary = max((fitted.source[l] for l in fitted.boundary), key=len)
        center = vertices[rim].mean(axis=0)
        _, _, axes = np.linalg.svd(vertices[rim] - center, full_matrices=False)
        before = (vertices[rim] - center) @ axes[-1]
        after = (points[boundary] - center) @ axes[-1]
        self.assertLess(np.std(after), np.std(before) * .1)
        start = vertices[rim]
        direction = np.roll(start, -1, axis=0) - start
        samples = np.r_[points[boundary], (points[boundary] + np.roll(points[boundary], -1, axis=0)) / 2]
        fraction = np.clip(np.einsum('ijk,jk->ij', samples[:, None] - start, direction)
                           / (direction**2).sum(axis=1), 0, 1)
        distance = np.linalg.norm(samples[:, None] - start - fraction[:, :, None] * direction, axis=2).min(axis=1)
        self.assertLessEqual(distance.max(), width)
        np.testing.assert_array_equal(points[:len(vertices)], vertices)
        # A marked corner keeps its entire boundary, including its exact path.
        marked = {(int(rim[0]), int(rim[1]))}
        p, t, _ = surface._fair_selection(vertices, faces, normals, loops, marked, body, width)
        boundary_vertices = {v for e, sides in surface._edges(t).items() if len(sides) == 1 for v in e}
        self.assertTrue(set(rim) <= boundary_vertices)
        np.testing.assert_array_equal(p[rim], vertices[rim])
        p, t, _ = surface._fair_selection(vertices, faces, normals, loops, (), faces, width)
        np.testing.assert_array_equal(p, vertices)
        np.testing.assert_array_equal(t, faces)
        # A seam just inside a stepped rim must not be trimmed away either.
        vertices, body = tube(32, 10, taper=.3)
        vertices[64:96, 2] += .02 * np.sin(np.arange(32) * 1.7)
        vertices[96, 2] = .19
        faces = body[128:512]
        chart = surface._open(faces, np.arange(len(faces)), set())
        loops = [chart.source[l] for l in chart.boundary]
        normals = surface.vertex_normals(vertices, body)
        p, t, _ = surface._fair_selection(vertices, faces, normals, loops, {(96, 97)}, body, .1)
        np.testing.assert_array_equal(p, vertices)
        np.testing.assert_array_equal(t, faces)

    def test_outline_refusal_tries_another_plan(self):
        vertices, faces = tube(16, 4, bend=1.2)
        attempts = []

        def accept(charts, points, marked):
            attempts.append(tuple(tuple(c.source) for c in charts))
            return len(attempts) > 1

        charts, _, _, _, _ = surface._plan(vertices, faces, set(), .1, vertices,
                                          accept=accept, fallbacks=True)
        self.assertGreaterEqual(len(attempts), 2)
        self.assertNotEqual(attempts[0], attempts[-1])
        self.assertTrue(all(surface._good_panel(c, .1) for c in charts))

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
