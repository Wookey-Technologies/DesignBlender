# SPDX-License-Identifier: Apache-2.0
import copy
from dataclasses import replace
import unittest

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import drape_run, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import document as d, lines, meshing, sewing, shaping, surface_seams
from designblender.core.editing import EditError
from designblender.export import sansar_v2, sansar_v2_check
from designblender.solver import outfit
from core.test_sansar_v2_export import listing, render
from pockets import coupon
from samples import add_rectangle


class PocketReviewTest(unittest.TestCase):
    def test_cut_supporting_line_names_attached_piece_and_changes_nothing(self):
        g = d.new_garment('Cut under a pocket')
        base = add_rectangle(g, 'Coat', .4, .4)
        patch = add_rectangle(g, 'Patch pocket', .1, .2)
        line_id = lines.add_line(g, base.id, [(base.outline[0].id, .5), (base.outline[2].id, .5)])
        target = next(line for line in base.lines if line.id == line_id)
        sewing.add_seam(g, [d.Span(patch.outline[3].id, 1, 0)], [d.Span(target.edges[0].id, .25, .75)])
        before = d.dumps(g)
        with self.assertRaisesRegex(EditError, 'Patch pocket.*sew'):
            shaping.cut(g, target.id, sew=True)
        self.assertEqual(d.dumps(g), before)
        shaping.cut(g, target.id, sew=False)
        meshing.build(g, cdt)

    def test_export_permanent_seam_gaps_survive_glb(self):
        g, mesh, positions = coupon(closed=True)
        prepared = sansar_v2.prepare(g, mesh, positions)
        for seam in prepared.extension['seams']:
            self.assertIn('restLength', seam)
            pairs = listing(prepared, seam, 'pairs')
            np.testing.assert_allclose(listing(prepared, seam, 'restLength'),
                                       np.where(pairs[:, 0] == pairs[:, 1], 0, mesh.chains[0].gap))
        doc, binary = render(prepared)
        saved = sansar_v2_check.check(sansar_v2.finish_glb(prepared, doc, binary))
        self.assertTrue(all('restLength' in s for s in saved['extensions']['SANSAR_cloth']['seams']))

    def test_inside_lining_can_be_placed_and_separated_from_frozen_coat(self):
        g, mesh, positions = coupon('lining', frozen=True)
        base, lining = g.pieces
        lining.layer = -1
        positions[:, 2] = 1
        frames = surface_seams.placements(g, mesh, positions, [lining.id])
        rotation, location = frames[lining.id]
        own = mesh.vertex_piece == 1
        placed = np.column_stack((mesh.rest[own], np.zeros(own.sum()))) @ rotation.T + location
        np.testing.assert_allclose(placed[:, 2], 1-mesh.chains[0].gap)
        separated = surface_seams.separate(g, mesh, positions, mesh.chains)
        np.testing.assert_array_equal(separated[~own], positions[~own])
        np.testing.assert_allclose(separated[own, 2], 1-mesh.chains[0].gap)

    def test_keep_still_pockets_allow_thicker_moving_cloth_to_finish_sewing(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        g, mesh, positions = coupon()
        positions[mesh.vertex_piece == 1, 2] = 1+mesh.chains[0].gap
        root = store.create(bpy.context, g)
        shape_object.show(root, mesh, positions)
        still = drape_run.obstacle(root).data
        self.assertEqual(still.seams, [])
        other = replace(still, positions=still.positions+(1, 0, 0), locked=np.zeros(len(positions), bool),
                        seams=[], fabrics=copy.deepcopy(still.fabrics))
        other.fabrics[0].thickness += .002
        data, regions = outfit.combine([('Coat', still, True), ('Jacket', other, False)])
        sim = solver.backend().start(data, gravity=0)
        try:
            sim.step(1/120)
            self.assertTrue(sim.sewn())
            np.testing.assert_array_equal(sim.positions()[regions[0]], still.positions)
        finally:
            sim.close()


if __name__ == '__main__':
    unittest.main()
