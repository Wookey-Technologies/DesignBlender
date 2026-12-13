# SPDX-License-Identifier: Apache-2.0
"""Pocket stitches at corners, shared edges and small scales."""

import unittest

import bpy
import numpy as np

from designblender.blender import sansar_export
from designblender.blender.delaunay import cdt
from designblender.core import buttons, checks, editing, meshing, sewing, steam, steam_brush
from designblender.core.document import Span, new_garment
from designblender.export import sansar, sansar_v2
from sansar_file import Cloth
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
    def test_welding_an_ordinary_seam_cannot_push_the_cloth_through_a_facing(self):
        g, _, _ = _flap()
        left, right = [add_rectangle(g, name, .1, .1) for name in ('Left', 'Right')]
        add_rectangle(g, 'Facing', .07, .1)
        sewing.add_seam(g, [Span(left.outline[1].id)], [Span(right.outline[3].id, 1, 0)])
        mesh = meshing.build(g, cdt)
        pos = _flat(mesh)
        pos[mesh.vertex_piece == 2] += (1., 0, 0)
        pos[mesh.vertex_piece == 3] += (1.1, 0, .0018)
        pos[mesh.vertex_piece == 4] += (1.02, 0, .0002)
        self.assertFalse([f.message for f in checks.run_all(g, mesh, pos) if f.count])
        with self.assertRaisesRegex(sansar.ExportError, 'Left and Facing.*cross'):
            sansar_v2.prepare(g, mesh, pos)
        pos[mesh.vertex_piece == 4, 2] = .002
        self._decode(g, mesh, pos)

    def _decode(self, g, mesh, pos):
        self.assertEqual(checks.check_cloth_crossings(pos, mesh.triangles).count, 0)
        welded = sansar_v2.prepare(g, mesh, pos, facing="+Y")
        doc, binary = sansar_export._export_render_glb(bpy.context, welded)
        cloth = Cloth(sansar_v2.finish_glb(welded, doc, binary))
        self.assertEqual(checks.check_cloth_crossings(cloth.positions, cloth.triangles).count, 0)
        joins = {s['id']: cloth.read(s['pairs']) for s in cloth.extension['seams'] if s['kind'] == 'stitched'}
        for chain in mesh.chains:
            if chain.gap:
                self.assertIn(chain.seam, joins)
        return cloth.positions, [cloth.triangles[cloth.triangle_piece == i] for i in range(len(mesh.pieces))], joins

    def test_buttoning_the_panel_keeps_the_flap_separate_from_the_underlap(self):
        g, panel, _ = _flap()
        under = add_rectangle(g, "Under", .4, .4)
        for y in (.08, .16, .24):
            hole = buttons.add(g, panel.id, (.08, y), buttonhole=True)
            buttons.add(g, under.id, (.08, y), hole=hole.id, fastened=True)
        mesh = meshing.build(g, cdt)
        pos = _flat(mesh)
        pos[mesh.vertex_piece == 2, 2] = -.003
        _, (front, flap, back), joins = self._decode(g, mesh, pos)
        for button in under.buttons:
            (a, b), = joins[button.id]
            self.assertIn(a, back)
            self.assertIn(b, front)
            self.assertNotIn(a, flap)
        self.assertFalse(np.intersect1d(front, flap).size)
        chain, = mesh.chains
        np.testing.assert_array_equal(joins[chain.seam], np.column_stack((chain.a, chain.b)))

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
        points, faces, _ = self._decode(g, mesh, pos)
        np.testing.assert_array_equal(points[faces[0], 2], 0)

    def test_two_piece_flap_keeps_every_edge_of_the_join(self):
        g, _, flap = _flap()
        lower = add_rectangle(g, "Lower half", .1, .1)
        sewing.add_seam(g, [Span(flap.outline[0].id)], [Span(lower.outline[2].id, 1, 0)])
        mesh = meshing.build(g, cdt)
        pos = _flat(mesh)
        pos[mesh.vertex_piece == 2] += (.15, .1, mesh.chains[0].gap)
        pos[mesh.vertex_piece == 0, 1] += .001
        points, (panel, top, bottom), joins = self._decode(g, mesh, pos)
        shared = np.intersect1d(top, bottom)
        self.assertEqual(len(shared), len(mesh.chains[0].a))
        self.assertFalse(np.intersect1d(shared, panel).size)
        np.testing.assert_array_equal(np.sort(joins[mesh.chains[0].seam][:, 0]), shared)
        path = shared[points[shared, 0].argsort()]
        for faces, order in ((top, path), (bottom, path[::-1])):
            edges = {(a, b) for t in faces for a, b in zip(t, np.roll(t, -1))}
            self.assertTrue(set(zip(order, order[1:])) <= edges)

    def test_miniature_pocket_keeps_original_stitches(self):
        g, _, _ = coupon()
        scale = .02
        editing.scale_garment(g, scale)
        g.fabrics[0].thickness = .0001
        mesh = meshing.build(g, cdt)
        pos = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        pos[mesh.vertex_piece == 1] += (.15 * scale, .1 * scale, mesh.chains[0].gap)
        points, (panel, patch), joins = self._decode(g, mesh, pos)
        self.assertFalse(np.intersect1d(panel, patch).size)
        np.testing.assert_allclose(points, pos, atol=1e-8)
        self.assertEqual({tuple(pair) for pairs in joins.values() for pair in pairs},
                         {pair for chain in mesh.chains for pair in zip(chain.a, chain.b)})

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
            points, (outer, patch, inner), joins = self._decode(g, mesh, pos)
            self.assertEqual(len(joins), 2)
            a, b = joins.values()
            np.testing.assert_array_equal(a[:, 0], b[:, 0])
            self.assertEqual(len(a), len(mesh.chains[0].a))
            self.assertTrue(set(a[:, 0]) <= set(patch.ravel()))
            self.assertTrue(set(a[:, 1]).isdisjoint(b[:, 1]))
            np.testing.assert_allclose(points[a[:, 0], 2], 0)
            g.seams.reverse()

    def test_steam_by_the_stitches_keeps_the_same_rest_area(self):
        g, mesh, pos = coupon()
        pos[mesh.vertex_piece == 1, 2] = 1 + mesh.chains[0].gap
        plain = sansar_v2.prepare(g, mesh, pos)
        a, b = mesh.chains[1].a[:2]
        face = np.flatnonzero(np.isin(mesh.triangles, [a, b]).sum(axis=1) == 2)[0]
        brush = steam_brush.Surface(g, mesh)
        steam.paint(g, brush.stamp(g, pos, face, (pos[a] + pos[b]) / 2, .009), 40)
        self.assertTrue(g.pieces[1].steam.values)
        np.testing.assert_array_equal(steam.triangle_values(g, mesh), 0)
        steamed = sansar_v2.prepare(g, mesh, pos)
        np.testing.assert_array_equal(steamed.scales, plain.scales)

        # A dab that reaches a vertex must still shrink the same amount of cloth.
        from designblender.core.fabric_metric import rest_metric
        steam.paint(g, brush.stamp(g, pos, face, pos[a], .009), 40)
        self.assertGreater(steam.triangle_values(g, mesh).max(), 0)
        steamed = sansar_v2.prepare(g, mesh, pos)

        def area(corners):
            return np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum() / 2

        self.assertAlmostEqual(area(steamed.corner_rest * steamed.scales[:, None, None]),
                               area(rest_metric(g, mesh)), places=9)
