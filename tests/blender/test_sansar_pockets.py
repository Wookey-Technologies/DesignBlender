# SPDX-License-Identifier: Apache-2.0
"""Version 1 stitches at corners, shared edges and small scales."""

import unittest

import bpy
import numpy as np

from designblender.blender import sansar_export
from designblender.blender.delaunay import cdt
from designblender.core import buttons, checks, editing, meshing, sewing, steam, steam_brush
from designblender.core.document import Span, new_garment
from designblender.export import sansar, sansar_glb
from pockets import coupon, line
from samples import add_rectangle


def _flap():
    g = new_garment("Flap")
    g.particle_distance = .025
    panel = add_rectangle(g, "Panel", .4, .4)
    flap = add_rectangle(g, "Flap", .1, .1)
    target = line(g, panel, [(.15, .2), (.25, .2)])
    sewing.add_seam(g, [Span(flap.outline[0].id)], [Span(target.edges[0].id)])
    return g, panel, flap


def _flat(mesh):
    pos = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
    pos[mesh.vertex_piece == 1] += (.15, .2, mesh.chains[0].gap)
    return pos


class SansarPocketTest(unittest.TestCase):
    def _decode(self, g, mesh, pos):
        self.assertEqual(checks.check_cloth_crossings(pos, mesh.triangles).count, 0)
        welded = sansar.prepare(g, mesh, pos, facing="+Y")
        doc, binary = sansar_export._export_render_glb(bpy.context, welded)
        _, payload = sansar_glb.verify_garment_glb(sansar.finish_glb(welded, doc, binary))
        triangles = np.array(payload.triangles).reshape(-1, 3)
        points = np.array(payload.arranged)
        self.assertEqual(checks.check_cloth_crossings(points, triangles).count, 0)
        self.assertFalse(payload.seams)
        owners = {tuple(sorted(t)): i for t, i in zip(welded.triangles, welded.texture_mesh.triangle_piece)}
        labels = np.array([owners[tuple(sorted(t))] for t in triangles])
        return points, [triangles[labels == i] for i in range(len(mesh.pieces))]

    def test_buttoning_the_panel_keeps_the_flap_separate_from_the_underlap(self):
        g, panel, _ = _flap()
        under = add_rectangle(g, "Under", .4, .4)
        for y in (.08, .16, .24):
            hole = buttons.add(g, panel.id, (.08, y), buttonhole=True)
            buttons.add(g, under.id, (.08, y), hole=hole.id, fastened=True)
        mesh = meshing.build(g, cdt)
        pos = _flat(mesh)
        pos[mesh.vertex_piece == 2, 2] = -.003
        _, (front, flap, back) = self._decode(g, mesh, pos)
        self.assertEqual(len(np.intersect1d(front, back)), 3)
        self.assertEqual(len(np.intersect1d(flap, back)), 0)
        self.assertEqual(len(np.intersect1d(front, flap)), 2 * len(mesh.chains[0].a) - 1)

    def test_side_seam_at_a_stitch_does_not_lift_panel_through_lower_flap(self):
        g, panel, flap = _flap()
        g.fabrics[0].thickness = .0001
        side = add_rectangle(g, "Side", .1, .1)
        lower = add_rectangle(g, "Lower flap", .1, .1)
        sewing.add_seam(g, [Span(flap.outline[3].id)], [Span(side.outline[1].id, 1, 0)])
        target = line(g, panel, [(.1, .099), (.2, .099)])
        sewing.add_seam(g, [Span(lower.outline[0].id)], [Span(target.edges[0].id)])
        mesh = meshing.build(g, cdt)
        pos = _flat(mesh)
        pos[mesh.vertex_piece == 2] += (.05, .2, mesh.chains[0].gap)
        low = mesh.vertex_piece == 3
        pos[low] += (.1, .099, mesh.chains[0].gap)
        pos[low, 2] -= .0095 * mesh.rest[low, 1]
        points, faces = self._decode(g, mesh, pos)
        np.testing.assert_array_equal(points[faces[0], 2], 0)

    def test_weld_checks_displaced_ordinary_seams_away_from_pocket(self):
        g, _, _ = _flap()
        left = add_rectangle(g, "Left", .1, .1)
        right = add_rectangle(g, "Right", .1, .1)
        add_rectangle(g, "Trim", .07, .1)
        sewing.add_seam(g, [Span(left.outline[1].id)], [Span(right.outline[3].id, 1, 0)])
        mesh = meshing.build(g, cdt)
        pos = _flat(mesh)
        pos[mesh.vertex_piece == 2] += (1, 0, 0)
        pos[mesh.vertex_piece == 3] += (1.1, 0, .0018)
        pos[mesh.vertex_piece == 4] += (1.02, 0, .0002)
        self.assertEqual(checks.check_cloth_crossings(pos, mesh.triangles).count, 0)
        with self.assertRaisesRegex(sansar.ExportError, "Left and Trim.*cloth crosses"):
            sansar.prepare(g, mesh, pos)

    def test_two_piece_flap_keeps_every_edge_of_the_join(self):
        g, _, flap = _flap()
        lower = add_rectangle(g, "Lower half", .1, .1)
        sewing.add_seam(g, [Span(flap.outline[0].id)], [Span(lower.outline[2].id, 1, 0)])
        mesh = meshing.build(g, cdt)
        pos = _flat(mesh)
        pos[mesh.vertex_piece == 2] += (.15, .1, mesh.chains[0].gap)
        pos[mesh.vertex_piece == 0, 1] += .001
        points, (panel, top, bottom) = self._decode(g, mesh, pos)
        shared = np.intersect1d(top, bottom)
        self.assertEqual(len(shared), 4 * (len(mesh.chains[0].a) - 1) + 1)
        self.assertEqual(len(np.intersect1d(shared, panel)), 2 * len(mesh.chains[0].a) - 1)
        path = shared[points[shared, 0].argsort()]
        for faces, order in ((top, path), (bottom, path[::-1])):
            edges = {(a, b) for t in faces for a, b in zip(t, np.roll(t, -1))}
            self.assertTrue(set(zip(order, order[1:])) <= edges)

    def test_miniature_pocket_keeps_original_stitches_and_only_midpoints_that_fit(self):
        g, _, _ = coupon()
        scale = .02
        editing.scale_garment(g, scale)
        g.fabrics[0].thickness *= scale
        mesh = meshing.build(g, cdt)
        pos = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        pos[mesh.vertex_piece == 1] += (.15 * scale, .1 * scale, mesh.chains[0].gap)
        points, (panel, patch) = self._decode(g, mesh, pos)
        shared = np.intersect1d(panel, patch)
        original = np.unique(np.concatenate([chain.b for chain in mesh.chains]))
        for point in pos[original]:
            self.assertLess(np.linalg.norm(points[shared] - point, axis=1).min(), 1e-8)
        self.assertGreater(len(shared), len(original))
        self.assertLess(len(shared), 2 * len(original) - 1)

    def test_both_supports_share_the_same_stitches_in_either_seam_order(self):
        g, front, flap = _flap()
        lining = add_rectangle(g, "Lining", .4, .4)
        front.layer, lining.layer = 1, -1
        target = line(g, lining, [(.15, .2), (.25, .2)])
        sewing.add_seam(g, [Span(flap.outline[0].id)], [Span(target.edges[0].id)])
        for _ in range(2):
            mesh = meshing.build(g, cdt)
            pos = _flat(mesh)
            pos[:, 2] = (1 - mesh.vertex_piece) * mesh.chains[0].gap
            points, (outer, patch, inner) = self._decode(g, mesh, pos)
            joined = np.intersect1d(outer, patch)
            np.testing.assert_array_equal(joined, np.intersect1d(inner, patch))
            self.assertEqual(len(joined), 2 * len(mesh.chains[0].a) - 1)
            np.testing.assert_allclose(points[joined, 2], 0)
            g.seams.reverse()

    def test_steam_between_samples_does_not_shrink_new_stitches(self):
        g, mesh, pos = coupon()
        pos[mesh.vertex_piece == 1, 2] = 1 + mesh.chains[0].gap
        plain = sansar.prepare(g, mesh, pos)
        a, b = mesh.chains[1].a[:2]
        face = np.flatnonzero(np.isin(mesh.triangles, [a, b]).sum(axis=1) == 2)[0]
        brush = steam_brush.Surface(g, mesh)
        steam.paint(g, brush.stamp(g, pos, face, (pos[a] + pos[b]) / 2, .009), 40)
        self.assertTrue(g.pieces[1].steam.values)
        np.testing.assert_array_equal(steam.triangle_values(g, mesh), 0)
        steamed = sansar.prepare(g, mesh, pos)
        np.testing.assert_allclose(steamed.corner_rest, plain.corner_rest, atol=1e-12)

        # A dab that reaches a vertex must still shrink the same amount of cloth.
        from designblender.core.fabric_metric import rest_metric
        steam.paint(g, brush.stamp(g, pos, face, pos[a], .009), 40)
        self.assertGreater(steam.triangle_values(g, mesh).max(), 0)
        steamed = sansar.prepare(g, mesh, pos)

        def area(corners):
            return np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum() / 2

        self.assertAlmostEqual(area(steamed.corner_rest[:, :, :2]), area(rest_metric(g, mesh)), places=12)

    def test_texture_geometry_has_no_stale_seams_or_edge_paths(self):
        g, mesh, pos = coupon()
        pos[mesh.vertex_piece == 1, 2] = 1 + mesh.chains[0].gap
        baked = sansar.prepare(g, mesh, pos)
        pattern = baked.texture_mesh
        self.assertFalse(hasattr(pattern, "chains"))
        self.assertFalse(hasattr(pattern, "edge_vertices"))
        self.assertEqual(pattern.triangles.shape, baked.triangles.shape)
        np.testing.assert_array_equal(pattern.vertex_piece[pattern.triangles], np.repeat(
            pattern.triangle_piece[:, None], 3, axis=1))
        self.assertTrue(mesh.chains and mesh.edge_vertices)
