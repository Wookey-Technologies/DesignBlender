# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np

from designblender.core import checks, curves, document, drape, flatten, sewing, sizes, starters, surface_pattern as surface
from surface_samples import capped_bands, grid, tube


class SurfacePatternTest(unittest.TestCase):
    def assertPattern(self, result):
        garment = document.new_garment("Surface")
        shape = surface.add_to_garment(garment, result)
        document.validate(document.loads(document.dumps(garment)))
        for seam in garment.seams:
            a, b = sewing.side_length(garment, seam.a), sewing.side_length(garment, seam.b)
            self.assertLessEqual(abs(a - b) / min(a, b), .0102)
        for chart in result.charts:
            self.assertFalse(chart.flat.flipped)
            self.assertFalse(flatten.outline_crosses(chart.flat.points[chart.boundary[0]]))
        return garment, shape

    def test_panels_join_every_size_of_a_garment(self):
        vertices, faces = tube()
        result = surface.build(vertices, faces, ease=0)
        garment = starters.draft_tube()
        sizes.rename(garment, garment.base_size, "M")
        sizes.from_percent(garment, {"S": 90, "M": 100, "L": 110})
        sizes.switch(garment, "L")
        old = [p.id for p in garment.pieces]
        widths = {n: np.ptp([*sizes.at_size(garment, n).pieces[0].points.values()], axis=0) for n in "SML"}
        shape = surface.add_to_garment(garment, result)
        garment = document.loads(document.dumps(garment))
        added = [p.id for p in garment.pieces if p.id not in old]
        self.assertEqual(len(added), 1)
        self.assertEqual(shape.pieces, added)
        self.assertEqual((garment.current_size, garment.base_size), ("L", "M"))
        for name in "SML":
            view = sizes.at_size(garment, name)
            self.assertEqual(view.piece(added[0]).points, garment.piece(added[0]).points)
            np.testing.assert_allclose(np.ptp([*view.pieces[0].points.values()], axis=0), widths[name], atol=1e-9)

    def test_tube_is_one_rectangle_with_a_matching_closing_seam(self):
        vertices, faces = tube()
        result = surface.build(vertices, faces, ease=0)
        garment, shape = self.assertPattern(result)
        self.assertEqual(len(garment.pieces), 1)
        self.assertEqual(len(garment.pieces[0].outline), 4)
        self.assertEqual(len(garment.seams), 1)
        self.assertLess(result.worst_stretch, 1e-8)
        np.testing.assert_allclose(shape.positions, vertices[result.charts[0].source])

    def test_cone_uses_smooth_curves_and_one_seam(self):
        vertices, faces = tube(taper=.6, segments=64)
        result = surface.build(vertices, faces, ease=0)
        garment, _ = self.assertPattern(result)
        self.assertEqual(len(garment.pieces), 1)
        self.assertLessEqual(len(garment.pieces[0].outline), 8)
        self.assertTrue(any(e.start_handle is not None for e in garment.pieces[0].outline))

    def test_marked_seams_and_components_are_respected(self):
        vertices, faces = tube()
        seams = [(j * 32 + i, (j + 1) * 32 + i) for j in range(8) for i in (0, 16)]
        result = surface.build(vertices, faces, seams, ease=0)
        garment, _ = self.assertPattern(result)
        self.assertEqual(len(garment.pieces), 2)
        self.assertEqual(len(garment.seams), 2)
        v, f = grid(2)
        result = surface.build(np.r_[v, v + (2, 0, 0)], np.r_[f, f + len(v)], ease=0)
        self.assertEqual(len(result.charts), 2)

    def test_warn_about_an_unopened_mark_even_when_another_cut_is_sewn(self):
        vertices, faces = grid(6)
        # Mark the middle column, a free edge and an edge outside the selection.
        cuts = [(i, i + 7) for i in range(3, 38, 7)] + [(0, 1), (47, 48)]
        selected = faces[vertices[faces, 1].max(axis=1) < 1]
        panel = surface.build(vertices, selected, cuts, ease=0)
        self.assertTrue(panel.seams)
        self.assertFalse(panel.has_unsewn_marks())
        panel = surface.build(vertices, selected, cuts + [(15, 16)], ease=0)
        self.assertTrue(panel.seams)
        self.assertTrue(panel.has_unsewn_marks())

    def test_curved_end_does_not_recut_good_marked_bands_or_leave_free_seams(self):
        vertices, faces, seams = capped_bands()
        for limit, cap in ((.1, 22), (.05, 28)):
            with self.subTest(limit=limit):
                result = surface.build(vertices, faces, seams, max_stretch=limit)
                self.assertLessEqual(len(result.charts), cap)
                self.assertLessEqual(result.worst_stretch, limit)
                self.assertPattern(result)
                for j in range(17):
                    bands = [c for c in result.charts if c.source.min() == j * 32
                             and c.source.max() == (j + 2) * 32 - 1]
                    self.assertEqual(len(bands), 1, "A good marked band was cut again")
                paired = {side for pair in result.seams for side in pair}
                for i, chart in enumerate(result.charts):
                    for loop in chart.boundary:
                        for a, b in zip(loop, np.roll(loop, -1)):
                            if (i, int(a), int(b)) not in paired:
                                self.assertTrue((chart.source[[a, b]] < 32).all(),
                                                "An internal cut was left as a free hem")

    def test_bent_tube_splits_to_the_stretch_limit(self):
        vertices, faces = tube(bend=1.2)
        result = surface.build(vertices, faces, ease=.015, max_stretch=.05)
        self.assertLessEqual(result.worst_stretch, .05)
        self.assertLessEqual(len(result.charts), 12)
        garment, _ = self.assertPattern(result)
        self.assertLess(np.mean([len(p.outline) for p in garment.pieces]), 10)

    def test_a_planar_hole_stays_open_without_an_unneeded_cut(self):
        vertices, faces = grid(9, hole=True)
        result = surface.build(vertices, faces, ease=0)
        garment, _ = self.assertPattern(result)
        self.assertEqual(len(garment.pieces), 1)
        self.assertEqual(len(garment.seams), 0)
        self.assertEqual(len(garment.pieces[0].lines), 1)
        self.assertTrue(garment.pieces[0].lines[0].hole)
        # All original inside and outside edges stay free.
        paired = {tuple(sorted((int(result.charts[a[0]].source[a[1]]), int(result.charts[a[0]].source[a[2]]))))
                  for a, b in result.seams}
        original_boundary = {e for e, owners in surface._edges(faces).items() if len(owners) == 1}
        self.assertFalse(paired & original_boundary)

    def test_ease_is_outward_and_does_not_modify_source(self):
        vertices, faces = tube()
        before, connectivity = vertices.copy(), faces.copy()
        result = surface.build(vertices, faces, ease=.02)
        np.testing.assert_array_equal(vertices, before)
        np.testing.assert_array_equal(faces, connectivity)
        np.testing.assert_allclose(np.linalg.norm(result.positions[:, :2], axis=1), .22, atol=1e-9)

    def test_grain_follows_each_limb_when_limbs_point_in_different_directions(self):
        vertices, faces = tube()
        other = np.column_stack([vertices[:, 2], vertices[:, 1], -vertices[:, 0]]) + (2, 0, 0)
        result = surface.build(np.r_[vertices, other], np.r_[faces, faces + len(vertices)], ease=0)
        self.assertEqual(len(result.charts), 2)
        for chart in result.charts:
            axis = 2 if chart.source.max() < len(vertices) else 0
            flat = np.column_stack([chart.flat.points, np.ones(len(chart.source))])
            gradient = np.linalg.lstsq(flat, result.positions[chart.source, axis], rcond=None)[0]
            self.assertLess(abs(gradient[0]), 1e-6)
            self.assertGreater(abs(gradient[1]), .9)

    def test_fit_pair_shares_knots_and_matches_lengths(self):
        t = np.linspace(0, 1, 80)
        a = np.column_stack([t, .3 * t**2])
        b = a @ np.array([[0, 1], [-1, 0]]) + (2, 3)
        fitted = surface.fit_pair(a, b, .0005)
        self.assertLessEqual(len(fitted), 3)
        for first, last, ca, cb in fitted:
            self.assertAlmostEqual(curves.length(ca), curves.length(cb), places=8)
            np.testing.assert_allclose(ca[[0, -1]], a[[first, last]])
        with self.assertRaisesRegex(surface.SurfaceError, "length difference"):
            surface.fit_pair(a, b * 1.1)

    def test_piece_cap_and_nonmanifold_input_are_clear_refusals(self):
        vertices, faces = tube(bend=1.2)
        with patch.object(surface, "MAX_PIECES", 1):
            with self.assertRaisesRegex(surface.SurfaceError, "more than 1 pieces"):
                surface.build(vertices, faces)
        with self.assertRaisesRegex(surface.SurfaceError, "non-manifold"):
            surface.build(np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]),
                          np.array([(0, 1, 2), (1, 0, 3), (0, 1, 4)]))

    def test_transfer_keeps_rounded_boundary_points_on_their_triangle(self):
        rest = np.array([(.123456789, -.35), (.123456789, .35), (.17, .35)])
        shape = drape.Shape(["piece-1"], np.zeros(3, int), rest, np.array([(0, 1, 2)]),
                            np.column_stack([rest, np.zeros(3)]))
        points = rest.astype(np.float32).astype(float)
        found, weights = drape._locate(rest, shape.triangles, points)
        np.testing.assert_array_equal(found, 0)
        np.testing.assert_allclose((weights[:, :, None] * shape.positions[shape.triangles[found]]).sum(1)[:, :2], points)

    def test_plane_intervals_do_not_invent_a_crossing_near_a_flat_face(self):
        projection = np.array([(0., 1., 2.), (0., 1., 2.), (0., 1., 2.)])
        distance = np.array([(5e-8, 2e-7, 8e-8), (0., 0., 1.), (-1., 1., 1.)])
        low, high = checks._plane_interval(projection, distance)
        self.assertEqual(low[0], np.inf)
        self.assertEqual(high[0], -np.inf)
        np.testing.assert_allclose(low[1:], [0, .5])
        np.testing.assert_allclose(high[1:], [1, 1])

    def test_coincident_triangles_overlap_but_shared_geometric_edges_do_not(self):
        a = np.array([(0., 0, 0), (1., 0, 0), (0., 1, 0)])
        triangles = np.array([(0, 1, 2), (3, 4, 5)])
        self.assertEqual(checks.check_cloth_crossings(np.r_[a, a], triangles).count, 2)
        b = np.array([(1., 0, 0), (1., 1, 0), (0., 1, 0)])
        self.assertEqual(checks.check_cloth_crossings(np.r_[a, b], triangles).count, 0)


if __name__ == "__main__":
    unittest.main()
