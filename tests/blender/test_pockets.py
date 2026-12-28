# SPDX-License-Identifier: Apache-2.0
import copy
import unittest

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, drape, finish, meshing, quads, surface_seams
from designblender.core.document import Fold
from designblender.export import sansar_v3
from pockets import STEP, coupon, cuff_join, cuffed_sleeve, line, measure, worn


class InteriorSewingTest(unittest.TestCase):
    def test_coupon_point_order_and_mesh_survive_a_document_round_trip(self):
        g, before, _ = coupon()
        restored = document.loads(document.dumps(g))
        for piece, saved in zip(g.pieces, restored.pieces):
            self.assertEqual(list(piece.points), list(saved.points))
        after = meshing.build(restored, cdt)
        np.testing.assert_array_equal(after.rest, before.rest)
        np.testing.assert_array_equal(after.triangles, before.triangles)
        for a, b in zip(before.chains, after.chains):
            np.testing.assert_array_equal(a.a, b.a)
            np.testing.assert_array_equal(a.b, b.b)

    def test_issue_156_four_steps(self):
        # 40 x 40 cm panel; 10 x 10 cm patch; 10 cm internal line; free placement, no gravity.
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        g = new_garment('Issue 156')
        g.particle_distance = .025
        panel = add_rectangle(g, 'Panel', .4, .4)
        patch = add_rectangle(g, 'Patch', .1, .1)
        target = line(g, panel, [(.15, .15), (.25, .15)])
        g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[0].id)], [Span(target.edges[0].id)]))
        mesh = meshing.build(g, cdt)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        start[mesh.vertex_piece == 1] += (.15, -.02, .04)
        data, _ = solver.cloth_input(g, mesh, start)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(2400):
                sim.step(STEP)
            print('issue 156', measure(g, mesh, sim.positions()), flush=True)
            self.assertTrue(sim.sewn())
            report = measure(g, mesh, sim.positions())
            self.assertLess(report['gap_error_mm'], 1)
            self.assertGreater(report['side_mm'], 0)
            self.assertEqual(report['crossings'], 0)
        finally:
            sim.close()

    def test_three_sides_closed_line_easing_loop_and_internal_to_internal(self):
        for kind, closed, ease in [('pocket', False, 1), ('pocket', True, 1), ('pocket', False, 1.15),
                                   ('loop', False, 1), ('lining', False, 1)]:
            for side in (1, -1):
                with self.subTest(kind=kind, closed=closed, ease=ease, side=side):
                    g, mesh, start = coupon(kind, side, ease, closed, frozen=True)
                    data, _ = solver.cloth_input(g, mesh, start)
                    sim = solver.backend().start(data, gravity=0)
                    try:
                        for _ in range(480):
                            sim.step(STEP)
                        self.assertTrue(sim.sewn())
                        now = sim.positions()
                        np.testing.assert_array_equal(now[mesh.vertex_piece == 0], start[mesh.vertex_piece == 0])
                        report = measure(g, mesh, now, side=side)
                        self.assertLess(report['gap_error_mm'], 1)
                        self.assertGreater(report['side_mm'], 0)
                        self.assertGreater(report['surface_side_mm'], 0)
                        self.assertEqual(report['crossings'], 0)
                    finally:
                        sim.close()

    def test_layers_override_starting_side_and_coincident_cloth_uses_front(self):
        for layer, start_side, expected in [(2, -1, 1), (-1, 1, -1), (0, 0, 1), (0, -1, -1)]:
            g, mesh, start = coupon(side=start_side, frozen=True)
            g.pieces[1].layer = layer
            data, _ = solver.cloth_input(g, mesh, start)
            sim = solver.backend().start(data, gravity=0)
            try:
                for _ in range(360):
                    sim.step(STEP)
                now = sim.positions()
                self.assertGreater(((now[mesh.vertex_piece == 1, 2]-1)*expected).min(), 0)
                self.assertTrue(sim.sewn())
            finally:
                sim.close()

    def test_finish_quads_and_sansar_keep_separate_sheets(self):
        g, mesh, start = coupon(frozen=True)
        start[mesh.vertex_piece == 1, 2] = 1+mesh.chains[0].gap
        self.assertEqual(checks.check_open_seams(start, mesh.chains).count, 0)
        shape = drape.Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles, start)
        result = finish.build(g, shape, mesh.chains)
        self.assertEqual(len(result.positions), len(start))
        self.assertEqual(result.open_seams, 0)
        target = quads.mesh(g, cdt, .02)
        carried = quads.carry(shape, target, mesh.chains)
        for chain in target.chains:
            self.assertGreater(np.linalg.norm(carried.positions[chain.a]-carried.positions[chain.b], axis=1).min(), .001)
        finished = quads.build(g, carried, target)
        self.assertEqual(finished.open_seams, 0)
        welded = sansar_v3.prepare(g, mesh, start, facing='+Y')
        faces = welded.triangles
        np.testing.assert_array_equal(welded.positions, start)
        np.testing.assert_array_equal(faces, mesh.triangles)
        pairs = {tuple(pair) for seam in welded.extension['seams'] for pair in welded.lists[seam['pairs']][0]}
        self.assertEqual(pairs, {pair for chain in mesh.chains for pair in zip(chain.a, chain.b)})
        # Only the two top corners are sewn. All the original mouth points
        # in between still belong to the patch alone.
        top = mesh.edge_vertices[g.pieces[1].outline[2].id][1:-1]
        self.assertGreater(len(top), 0)
        self.assertTrue(set(top).isdisjoint(v for pair in pairs for v in pair))
        self.assertEqual(checks.check_cloth_crossings(welded.positions, faces).count, 0)

    def test_sansar_sewn_corners_keep_the_flat_pattern_and_face_direction(self):
        for kind in ('pocket', 'loop', 'lining'):
            with self.subTest(kind=kind):
                g, mesh, start = coupon(kind, closed=True)
                start[mesh.vertex_piece == 1, 2] = 1 + mesh.chains[0].gap
                welded = sansar_v3.prepare(g, mesh, start)
                a, b, c = welded.positions[welded.triangles].transpose(1, 0, 2)
                self.assertTrue((np.cross(b - a, c - a)[:, 2] > 0).all())
                a, b, c = welded.corner_rest.transpose(1, 0, 2)
                areas = np.linalg.det(np.stack((b - a, c - a), axis=1)) / 2
                self.assertTrue((areas > 0).all())
                self.assertAlmostEqual(areas.sum(), sum(np.prod(np.ptp(mesh.rest[mesh.vertex_piece == i], axis=0))
                                                        for i in (0, 1)))
                self.assertEqual(checks.check_cloth_crossings(welded.positions, welded.triangles).count, 0)

    def test_seam_fold_ignored_and_line_fold_preserved_in_input(self):
        g, mesh, start = coupon()
        g.seams[0].fold = Fold(.7)
        g.pieces[0].lines[0].fold = Fold(.4)
        data, warnings = solver.cloth_input(g, mesh, start)
        self.assertEqual(data.seam_angles, [0, 0, 0])
        self.assertEqual(set(data.folds.values()), {.4})
        self.assertTrue(any('Coat front' in w and 'Patch pocket' in w and 'ignored' in w for w in warnings))

    def test_supporting_line_keeps_its_fold_while_the_flap_hinges(self):
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        from test_folds import angle_at_fold
        for direction, sign in [('mountain', 1), ('valley', -1)]:
            g = new_garment('Fold under a flap')
            g.particle_distance = .01
            base = add_rectangle(g, 'Folded front', .08, .06)
            fold = line(g, base, [(.04, 0), (.04, .06)])
            fold.fold = Fold(.8, direction)
            patch = add_rectangle(g, 'Flap', .02, .06)
            g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[3].id, 1, 0)], [Span(fold.edges[0].id)]))
            mesh = meshing.build(g, cdt)
            start = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
            start[mesh.vertex_piece == 1] += (.04, 0, .006)
            data, _ = solver.cloth_input(g, mesh, start)
            data.locked[:] = (mesh.vertex_piece == 0) & (mesh.rest[:, 0] <= .04+1e-8)
            sim = solver.backend().start(data, gravity=0)
            try:
                for _ in range(7200):
                    sim.step(STEP)
                self.assertAlmostEqual(angle_at_fold(mesh, sim.positions(), 'line'), sign*np.degrees(.8), delta=3)
                self.assertTrue(sim.sewn())
                self.assertEqual(checks.check_cloth_crossings(sim.positions(), mesh.triangles, mesh.chains).count, 0)
            finally:
                sim.close()

    def test_one_periodic_seam_and_drape_reuse_after_thickness_change(self):
        from designblender.core.document import Seam
        g, _, _ = coupon(closed=True, frozen=True)
        seams = g.seams[:]
        g.seams[:] = [Seam(seams[0].id, [span for s in seams for span in s.a], [span for s in seams for span in s.b])]
        mesh = meshing.build(g, cdt)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        start[mesh.vertex_piece == 1] += (.15, .1, mesh.chains[0].gap)
        data, _ = solver.cloth_input(g, mesh, start)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(120):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
        finally:
            sim.close()
        shape = drape.Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles, start,
                            mesh.pattern, drape.topology(mesh))
        g.fabrics[0].thickness *= 2
        new = meshing.build(g, cdt)
        kept = drape.reuse(shape, new)
        self.assertIsNotNone(kept)
        self.assertEqual(kept.chains[0].gap, g.fabrics[0].thickness+.0015)

    def test_place_on_lines_matches_corners_and_saved_topology_retains_gap(self):
        g, mesh, start = coupon()
        own = mesh.vertex_piece == 1
        start[own] += (1, 2, .3)
        frames = surface_seams.placements(g, mesh, start, [g.pieces[1].id])
        rotation, location = frames[g.pieces[1].id]
        start[own] = np.column_stack((mesh.rest[own], np.zeros(own.sum()))) @ rotation.T + location
        self.assertEqual(checks.check_open_seams(start, mesh.chains).count, 0)
        self.assertGreater(np.linalg.det(rotation), .999)
        topology = drape.topology(mesh)
        self.assertEqual([c['gap'] for c in topology['chains']], [c.gap for c in mesh.chains])

    def test_wrong_side_pocket_needs_a_higher_layer_to_place_outside(self):
        g, mesh, start = coupon(side=-1)
        patch = g.pieces[1]
        for layer, side in ((0, -1), (1, 1)):
            patch.layer = layer
            rotation, location = surface_seams.placements(g, mesh, start, [patch.id])[patch.id]
            flat = mesh.rest[mesh.vertex_piece == 1]
            placed = np.column_stack((flat, np.zeros(len(flat)))) @ rotation.T + location
            np.testing.assert_allclose(placed[:, 2], 1 + side * mesh.chains[0].gap)

    def test_single_line_placement_keeps_the_lining_upright(self):
        g, mesh, start = coupon('lining')
        own = mesh.vertex_piece == 1
        start[own] += (1, 2, .3)
        rotation, location = surface_seams.placements(g, mesh, start, [g.pieces[1].id])[g.pieces[1].id]
        np.testing.assert_allclose(rotation, np.eye(3), atol=1e-7)
        start[own] = np.column_stack((mesh.rest[own], np.zeros(own.sum()))) @ rotation.T + location
        self.assertEqual(checks.check_open_seams(start, mesh.chains).count, 0)

    def test_worn_gravity_pocket_on_leg_and_four_legged_coat_loop_and_lining(self):
        for kind, animal in [('pocket', False), ('pocket', True), ('loop', False), ('lining', False)]:
            with self.subTest(kind=kind, animal=animal):
                g, mesh, data, body = worn(kind, animal)
                sim = solver.backend().start(data, [body])
                try:
                    for step in range(720):
                        sim.step(STEP)
                        if step % 120 == 119:
                            report = measure(g, mesh, sim.positions(), body)
                            self.assertEqual(report['crossings'], 0)
                            self.assertEqual(report['inside'], 0)
                    self.assertTrue(sim.sewn())
                    self.assertLess(report['gap_error_mm'], 1)
                    self.assertGreater(report['side_mm'], 0)
                    print(kind, animal, report, flush=True)
                finally:
                    sim.close()

    def test_issue_337_turned_back_cuff_closed_into_a_loop(self):
        # One run around the cuff must do at least as well as two half runs.
        joins = {}
        for split in (False, True):
            g, mesh, data, body = cuffed_sleeve(split)
            sim = solver.backend().start(data, [body], gravity=0)
            try:
                for step in range(1200):
                    if step == 480:
                        self.assertTrue(sim.sewn())
                        sim.set_gravity(-9.81)
                    sim.step(STEP)
                    if step % 120 == 119:
                        report = measure(g, mesh, sim.positions(), body)
                        self.assertEqual((report['crossings'], report['inside']), (0, 0))
                self.assertTrue(sim.sewn())
                now = sim.positions()
            finally:
                sim.close()
            self.assertGreater(report['surface_side_mm'], 0)
            for chain in mesh.chains:
                if not chain.gap:
                    np.testing.assert_array_equal(now[chain.a], now[chain.b])
            joins[split] = cuff_join(mesh, now)
            print('issue 337', 'two halves' if split else 'one run', joins[split], report, flush=True)
            self.assertLess(joins[split]['error_mm'], .01)
            shape = drape.Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles, now)
            self.assertEqual(finish.build(g, shape, mesh.chains).open_seams, 0)
            # Simulating again starts with the ends already joined.
            sim = solver.backend().start(solver.cloth_input(g, mesh, now)[0], [body])
            try:
                for _ in range(60):
                    sim.step(STEP)
                self.assertTrue(sim.sewn())
                again = sim.positions()
                self.assertEqual(measure(g, mesh, again, body)['crossings'], 0)
                self.assertLess(cuff_join(mesh, again)['error_mm'], .01)
            finally:
                sim.close()
        one, halves = joins[False], joins[True]
        self.assertLess(one['join_stretch'], halves['join_stretch']+.005)
        self.assertLess(one['stretch'], halves['stretch']+.005)

    def test_sewn_cuff_starts_again_and_checks_closed(self):
        # Heavy cloth bends sharply where the cuff's ends meet, under the arm.
        from types import SimpleNamespace
        from designblender.core.document import Seam, Span
        from designblender.solver.sewing import MovingSeams
        from samples import add_rectangle
        for fabric, spacing in (('Wool Coating', .02), ('Quilted Padding', .025)):
            with self.subTest(fabric=fabric):
                g, mesh, data, body = cuffed_sleeve(spacing=spacing, fabric=fabric)
                sim = solver.backend().start(data, [body], gravity=0)
                try:
                    for step in range(700):
                        if step == 400:
                            sim.set_gravity(-9.81)
                        sim.step(STEP)
                    self.assertTrue(sim.sewn())
                    now = sim.positions()
                finally:
                    sim.close()
                finding = checks.check_open_seams(now, mesh.chains, triangles=mesh.triangles)
                self.assertEqual(finding.count, 0, finding.message)
                again, _ = solver.cloth_input(g, mesh, now)
                # Gravity waits for sewing to finish. This cuff is sewn, even
                # while a frozen piece elsewhere keeps the solver from saying so.
                self.assertFalse(MovingSeams(again).pending(SimpleNamespace(sewn=lambda: False), now))
                for animation in (False, True):
                    start = solver.backend().start_animation if animation else solver.backend().start
                    sim = start(again, [body])
                    try:
                        self.assertTrue(sim.sewn())
                        self.assertFalse(MovingSeams(again).pending(sim))
                    finally:
                        sim.close()

                # Now with two loose panels that still have to be sewn.
                loose = [add_rectangle(g, name, .06, .06) for name in ('Loose left', 'Loose right')]
                g.seams.append(Seam(g.new_id('seam'), [Span(loose[0].outline[1].id)],
                                    [Span(loose[1].outline[3].id, 1, 0)]))
                more = meshing.build(g, cdt)
                np.testing.assert_array_equal(more.rest[:len(now)], mesh.rest)
                start = np.column_stack((more.rest, np.ones(len(more.rest))))
                start[:len(now)] = now
                start[more.vertex_piece == 2] += (0, .3, 0)
                start[more.vertex_piece == 3] += (.1, .3, 0)
                sim = solver.backend().start(solver.cloth_input(g, more, start)[0], [body], gravity=0)
                try:
                    self.assertFalse(sim.sewn())
                    for _ in range(300):
                        sim.step(STEP)
                    self.assertTrue(sim.sewn())
                    report = measure(g, more, sim.positions(), body)
                    self.assertEqual((report['crossings'], report['inside']), (0, 0))
                finally:
                    sim.close()

    def test_moving_body_and_hard_hand_pull_keep_pocket_on_chosen_side(self):
        from pockets import moving_pull
        _, _, _, _, report = moving_pull()
        self.assertEqual(report['inside'], 0)
        self.assertEqual(report['crossings'], 0)
        self.assertGreater(report['min_pull_side_mm'], 0)
        self.assertGreater(report['surface_side_mm'], 0)
        self.assertGreater(report['hand_move_mm'], 5)
        # A hard held pull can briefly open stitches; see native/POCKETS.md.
        self.assertLess(report['max_pull_gap_error_mm'], 3)
        self.assertLess(report['gap_error_mm'], 1)
        print('moving/pull', report, flush=True)

    def test_fit_steam_fastened_button_and_multiple_garments(self):
        from designblender.core import buttons
        from designblender.solver import outfit
        g, mesh, positions = coupon(frozen=True)
        button = buttons.add(g, g.pieces[0].id, (.2, .19))
        hole = buttons.add(g, g.pieces[1].id, (.05, .09), buttonhole=True)
        buttons.fasten(g, [button.id], [hole.id])
        data, _ = solver.cloth_input(g, mesh, positions)
        other = copy.deepcopy(data)
        other.positions = other.positions+(0, 0, .2)
        combined, regions = outfit.combine([('First coat', data, False), ('Second coat', other, False)])
        self.assertTrue(combined.surface_names)
        thick = copy.deepcopy(other)
        thick.fabrics[0].thickness = data.fabrics[0].thickness+.002
        with self.assertRaisesRegex(solver.SolverError, 'First coat:.*Patch pocket.*within 1 mm'):
            outfit.combine([('First coat', data, False), ('Thick coat', thick, False)])
        sim = solver.backend().start(combined, gravity=0)
        try:
            for _ in range(240):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            self.assertAlmostEqual(sim.set_rest_scale(1.01), 1.01)
            target = np.where(combined.locked[combined.triangles].all(axis=1), 1, .99)
            for _ in range(20):
                sim.set_triangle_rest_scales(target)
                sim.step(STEP)
            for _ in range(240):
                sim.step(STEP)
            now = sim.positions()
            for region in regions:
                report = measure(g, mesh, now[region])
                self.assertLess(report['gap_error_mm'], 1)
                self.assertGreater(report['side_mm'], 0)
                self.assertEqual(report['crossings'], 0)
        finally:
            sim.close()

    def test_a_thicker_garment_in_the_outfit_keeps_pocket_seams_closed(self):
        from designblender.core.seam_gaps import MAX_SEAM_GAP, SeamGaps
        from designblender.solver import outfit
        g, mesh, positions = coupon(frozen=True)
        data, _ = solver.cloth_input(g, mesh, positions)
        thick = copy.deepcopy(data)
        thick.positions = thick.positions+(0, 0, .2)
        thick.fabrics[0].thickness = data.fabrics[0].thickness+.0009
        combined, regions = outfit.combine([('Shirt', data, False), ('Denim jacket', thick, False)])
        sim = solver.backend().start(combined, gravity=0)
        try:
            for _ in range(600):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            result = sim.positions()
        finally:
            sim.close()
        # The shirt's own check still uses its thinner fabric.
        seams = SeamGaps(mesh.chains)
        self.assertFalse(seams.open_seams(seams.measure(result[regions[0]], MAX_SEAM_GAP)))
        self.assertEqual(checks.check_cloth_crossings(result, combined.triangles).count, 0)

    def test_sansar_v3_keeps_sewn_on_pieces_as_unfolded_stitches(self):
        from designblender.export import sansar_v3, sansar_v3_check
        from core.test_sansar_v3_export import listing, render
        for closed in (False, True):
            with self.subTest(closed=closed):
                g, mesh, positions = coupon(closed=closed, frozen=True)
                data, _ = solver.cloth_input(g, mesh, positions)
                prepared = sansar_v3.prepare(g, mesh, data.positions)
                self.assertEqual(len(prepared.positions), len(mesh.rest), 'The two surfaces stay separate')
                seams = prepared.extension['seams']
                self.assertEqual({s['kind'] for s in seams}, {'stitched'})
                self.assertFalse(any('fold' in s for s in seams))
                lengths = np.concatenate([listing(prepared, s, 'restLength') for s in seams])
                np.testing.assert_allclose(lengths, mesh.chains[0].gap)
                pairs = np.concatenate([listing(prepared, s, 'pairs') for s in seams])
                sewn = {tuple(sorted(map(int, pair))) for c in mesh.chains for pair in zip(c.a, c.b)}
                self.assertEqual({tuple(sorted(map(int, pair))) for pair in pairs}, sewn)
                self.assertEqual(len(pairs), len(sewn), 'List a shared corner once')
                doc, binary = render(prepared)
                data = sansar_v3.finish_glb(prepared, doc, binary)
                saved = sansar_v3_check.check(data)
                access = sansar_v3_check.Accessors(saved, sansar_v3.glb.read_glb(data)[1])
                for seam in saved['extensions']['SANSAR_cloth']['seams']:
                    written = access.read(seam['restLength'])
                    self.assertEqual(len(written), len(access.read(seam['pairs'])))
                    np.testing.assert_allclose(written, mesh.chains[0].gap)

    def test_sansar_v3_gives_the_tip_of_an_internal_dart_no_rest_length(self):
        from designblender.core.document import Seam, Span, new_garment
        from designblender.export import sansar_v3, sansar_v3_check
        from core.test_sansar_v3_export import listing, render
        from samples import add_rectangle
        g = new_garment('Dart between lines')
        g.particle_distance = .025
        front = add_rectangle(g, 'Front', .4, .4)
        left, right = line(g, front, [(.15, .1), (.2, .25)]), line(g, front, [(.25, .1), (.2, .25)])
        g.seams.append(Seam(g.new_id('seam'), [Span(left.edges[0].id)], [Span(right.edges[0].id)]))
        mesh = meshing.build(g, cdt)
        self.assertGreater(mesh.chains[0].gap, 0)
        prepared = sansar_v3.prepare(g, mesh, np.column_stack((mesh.rest, np.ones(len(mesh.rest)))))
        seam, = prepared.extension['seams']
        pairs, lengths = listing(prepared, seam, 'pairs'), listing(prepared, seam, 'restLength')
        same = pairs[:, 0] == pairs[:, 1]
        self.assertEqual(same.sum(), 1)
        np.testing.assert_allclose(lengths, np.where(same, 0, mesh.chains[0].gap))
        doc, binary = render(prepared)
        sansar_v3_check.check(sansar_v3.finish_glb(prepared, doc, binary))

    def test_cut_under_a_pocket_simulates_without_sewing_the_cut(self):
        from designblender.core import editing, lines, shaping
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        g = new_garment('Cut under a pocket')
        g.particle_distance = .025
        front, pocket = add_rectangle(g, 'Front', .3, .3), add_rectangle(g, 'Pocket', .3, .1)
        ends = [editing.split_edge(g, front.outline[i].id, .5)[0] for i in (3, 1)]
        lid = lines.add_line(g, front.id, ends)
        g.seams.append(Seam(g.new_id('seam'), [Span(pocket.outline[0].id)], [Span(front.lines[0].edges[0].id)]))
        shaping.cut(g, lid, sew=False)
        mesh = meshing.build(g, cdt)
        self.assertEqual([c.gap for c in mesh.chains], [0])
        solver.check_sewing(g, mesh)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        positions[mesh.vertex_piece == 1] += (0, .15, .02)
        data, _ = solver.cloth_input(g, mesh, positions)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(480):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            self.assertEqual(checks.check_open_seams(sim.positions(), mesh.chains).count, 0)
        finally:
            sim.close()

    def test_three_cloth_edges_in_one_seam_are_refused_by_name(self):
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        def sew(a, b):
            g.seams.append(Seam(g.new_id('seam'), [a], [b]))
            return g.seams[-1]
        g = new_garment('Three edges')
        g.particle_distance = .025
        front, pocket, flap = [add_rectangle(g, name, .2, .2) for name in ('Front', 'Pocket', 'Flap')]
        target = line(g, front, [(.05, .1), (.15, .1)])
        first = sew(Span(pocket.outline[0].id), Span(target.edges[0].id))
        second = sew(Span(flap.outline[0].id), Span(target.edges[0].id))
        solver.check_sewing(g, meshing.build(g, cdt))  # two pieces share an internal line
        second.b = [Span(pocket.outline[0].id)]
        solver.check_sewing(g, meshing.build(g, cdt))  # on a line and on another edge
        first.b = [Span(front.outline[2].id)]
        with self.assertRaisesRegex(solver.SolverError, '^Front and Pocket and Flap: .*Remove one of those seams'):
            solver.check_sewing(g, meshing.build(g, cdt))
        # Only part of the edge is shared, and only once both seams are on.
        first.a, second.b = [Span(pocket.outline[0].id, 0, .5)], [Span(pocket.outline[0].id, .4, 1)]
        with self.assertRaisesRegex(solver.SolverError, 'more than two'):
            solver.check_sewing(g, meshing.build(g, cdt))
        second.b = [Span(pocket.outline[0].id, .5, 1)]
        solver.check_sewing(g, meshing.build(g, cdt))
        second.b, second.enabled = [Span(pocket.outline[0].id)], False
        solver.check_sewing(g, meshing.build(g, cdt))

    def inside_lining(self, coat='active', lining='active', layer=-1):
        g, mesh, start = coupon('lining')
        g.pieces[0].state, g.pieces[1].state, g.pieces[1].layer = coat, lining, layer
        own = mesh.vertex_piece == 1
        start[own, 2] = 1
        return g, mesh, start, own

    def test_three_edge_refusal_survives_splits_merges_and_crossing_lines(self):
        from designblender.core import editing, lines
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        for edit in ('split', 'merge', 'line'):
            with self.subTest(edit=edit):
                g = new_garment('Three edges after editing')
                front, pocket, flap = [add_rectangle(g, name, .2, .2) for name in ('Front', 'Pocket', 'Flap')]
                for piece in (front, flap):
                    g.seams.append(Seam(g.new_id('seam'), [Span(piece.outline[1].id)], [Span(pocket.outline[3].id, 1, 0)]))
                if edit == 'line':
                    lines.add_line(g, pocket.id, [(pocket.outline[3].id, .5), (.1, .1)])
                else:
                    point, _ = editing.split_edge(g, pocket.outline[3].id, .5)
                    if edit == 'merge':
                        editing.delete_point(g, point)
                mesh = meshing.build(g, cdt)
                start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
                with self.assertRaisesRegex(solver.SolverError, 'Front and Pocket and Flap: .*Remove one'):
                    solver.cloth_input(g, mesh, start)

    def test_two_pieces_can_share_an_internal_line_on_opposite_sides(self):
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        g = new_garment('Shared sewing line')
        g.particle_distance = .025
        front = add_rectangle(g, 'Front', .4, .4)
        front.state = 'frozen'
        target = line(g, front, [(.15, .15), (.25, .15)])
        for layer, name in ((1, 'Pocket'), (-1, 'Facing')):
            piece = add_rectangle(g, name, .1, .1)
            piece.layer = layer
            g.seams.append(Seam(g.new_id('seam'), [Span(piece.outline[0].id)], [Span(target.edges[0].id)]))
        mesh = meshing.build(g, cdt)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        for index, side in ((1, 1), (2, -1)):
            start[mesh.vertex_piece == index] += (.15, .15, side*.006)
        data, _ = solver.cloth_input(g, mesh, start)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(240):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            now = sim.positions()
            self.assertGreater(now[mesh.vertex_piece == 1, 2].min(), 1)
            self.assertLess(now[mesh.vertex_piece == 2, 2].max(), 1)
            self.assertEqual(checks.check_cloth_crossings(now, mesh.triangles, mesh.chains).count, 0)
        finally:
            sim.close()

    def test_joining_panels_keeps_a_shared_pocket_edge_as_an_internal_seam(self):
        from designblender.core import document, shaping
        from designblender.core.document import Seam, Span, new_garment
        from designblender.core.editing import EditError
        from samples import add_rectangle
        g = new_garment('Join under a pocket')
        g.particle_distance = .025
        front, side, pocket = [add_rectangle(g, name, .2, .2) for name in ('Front', 'Side', 'Pocket')]
        for piece in (front, pocket):
            g.seams.append(Seam(g.new_id('seam'), [Span(piece.outline[1].id)], [Span(side.outline[3].id, 1, 0)]))
        before = document.dumps(g)
        with self.assertRaisesRegex(EditError, 'Another seam.*Keep join line'):
            shaping.join(g, g.seams[0].id)
        self.assertEqual(document.dumps(g), before)
        shaping.join(g, g.seams[0].id, keep_line=True)
        mesh = meshing.build(g, cdt)
        self.assertGreater(mesh.chains[0].gap, 0)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        start[mesh.vertex_piece == 1, 2] += .006
        data, _ = solver.cloth_input(g, mesh, start)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(240):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
        finally:
            sim.close()

    def test_place_an_inside_lining_behind_its_coat(self):
        g, mesh, start, own = self.inside_lining()
        for layer, side in ((-1, -1), (1, 1)):
            g.pieces[1].layer = layer
            frames = surface_seams.placements(g, mesh, start, [g.pieces[1].id])
            self.assertEqual(list(frames), [g.pieces[1].id])
            rotation, location = frames[g.pieces[1].id]
            np.testing.assert_allclose(rotation, np.eye(3), atol=1e-7)
            placed = start.copy()
            placed[own] = np.column_stack((mesh.rest[own], np.zeros(own.sum()))) @ rotation.T + location
            np.testing.assert_allclose(placed[own, 2], 1+side*mesh.chains[0].gap)

    def test_frozen_cloth_stays_and_the_other_side_moves_off_it(self):
        for layer in (-1, 0, 1):
            for frozen in (0, 1):
                with self.subTest(layer=layer, frozen=('coat', 'lining')[frozen]):
                    states = ['active', 'active']
                    states[frozen] = 'frozen'
                    g, mesh, start, own = self.inside_lining(*states, layer)
                    data, _ = solver.cloth_input(g, mesh, start)
                    still = own if frozen else ~own
                    np.testing.assert_array_equal(data.positions[still], start[still])
                    sim = solver.backend().start(data, gravity=0)
                    try:
                        for _ in range(240):
                            sim.step(STEP)
                        self.assertTrue(sim.sewn())
                        now = sim.positions()
                    finally:
                        sim.close()
                    side = now[own, 2].mean()-now[~own, 2].mean()
                    self.assertGreater(side*(layer or 1), 0)
                    self.assertEqual(checks.check_cloth_crossings(now, mesh.triangles, mesh.chains).count, 0)

    def test_a_piece_sewn_behind_follows_a_support_moved_off_frozen_cloth(self):
        from designblender.core.document import Seam, Span
        from samples import add_rectangle
        g, _, _ = coupon()
        g.pieces[1].state = 'frozen'
        back = add_rectangle(g, 'Facing', .1, .1)
        back.layer = -1
        target = line(g, g.pieces[0], [(.05, .3), (.15, .3)])
        g.seams.append(Seam(g.new_id('seam'), [Span(back.outline[0].id)], [Span(target.edges[0].id)]))
        mesh = meshing.build(g, cdt)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        gap = mesh.chains[0].gap
        start[mesh.vertex_piece == 1] += (.15, .1, 0)
        start[mesh.vertex_piece == 2] += (.05, .3, -gap)
        moved = surface_seams.separate(g, mesh, start, mesh.chains)
        for piece, height in enumerate((1-gap, 1, 1-2*gap)):
            np.testing.assert_allclose(moved[mesh.vertex_piece == piece, 2], height)

    def test_separation_only_lifts_a_tilted_pocket_away_from_its_support(self):
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        g = new_garment('Raised pocket')
        g.particle_distance = .025
        front = add_rectangle(g, 'Front', .4, .4)
        front.state = 'frozen'
        patch = add_rectangle(g, 'Pocket', .1, .1)
        target = line(g, front, [(.15, .15), (.25, .15)])
        g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[0].id)], [Span(target.edges[0].id)]))
        mesh = meshing.build(g, cdt)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        own = mesh.vertex_piece == 1
        start[own] += (.15, .15, 0)
        start[own, 2] += .0002+.05*mesh.rest[own, 0]
        data, _ = solver.cloth_input(g, mesh, start)
        np.testing.assert_array_equal(data.positions[~own], start[~own])
        self.assertGreaterEqual((data.positions[own, 2]-start[own, 2]).min(), 0)
        self.assertGreaterEqual(data.positions[own, 2].min(), 1+mesh.chains[0].gap-1e-10)
        self.assertEqual(checks.check_cloth_crossings(data.positions, mesh.triangles).count, 0)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(480):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            self.assertEqual(checks.check_cloth_crossings(sim.positions(), mesh.triangles).count, 0)
        finally:
            sim.close()

    def test_nested_surface_sewing_follows_support_in_either_seam_order(self):
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                g = new_garment('Pocket on facing')
                g.particle_distance = .025
                front = add_rectangle(g, 'Front', .4, .4)
                front.state = 'frozen'
                facing = add_rectangle(g, 'Facing', .16, .16)
                patch = add_rectangle(g, 'Pocket', .08, .08)
                for a, b in [(facing.outline[0], line(g, front, [(.12, .1), (.28, .1)]).edges[0]),
                             (patch.outline[0], line(g, facing, [(.04, .06), (.12, .06)]).edges[0])]:
                    g.seams.append(Seam(g.new_id('seam'), [Span(a.id)], [Span(b.id)]))
                if reverse:
                    g.seams.reverse()
                mesh = meshing.build(g, cdt)
                start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
                start[mesh.vertex_piece == 1] += (.12, .1, 0)
                start[mesh.vertex_piece == 2] += (.16, .16, 0)
                data, _ = solver.cloth_input(g, mesh, start)
                for piece in range(3):
                    np.testing.assert_allclose(data.positions[mesh.vertex_piece == piece, 2], 1+piece*mesh.chains[0].gap)
                np.testing.assert_array_equal(start[:, 2], 1)
                sim = solver.backend().start(data, gravity=0)
                try:
                    for _ in range(240):
                        sim.step(STEP)
                    self.assertTrue(sim.sewn())
                    self.assertEqual(checks.check_cloth_crossings(sim.positions(), mesh.triangles).count, 0)
                finally:
                    sim.close()

    def test_facing_internal_stitches_meet_an_ordinary_edge_seam(self):
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        g = new_garment('Facing at top edge')
        g.particle_distance = .025
        front = add_rectangle(g, 'Front', .4, .4)
        front.state = 'frozen'
        patch = add_rectangle(g, 'Facing', .1, .12)
        target = line(g, front, [(.15, .4), (.15, .28), (.25, .28), (.25, .4)])
        for i, edge in zip((3, 0, 1), target.edges):
            g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[i].id)], [Span(edge.id)]))
        g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[2].id)], [Span(front.outline[2].id, .375, .625)]))
        mesh = meshing.build(g, cdt)
        start = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        start[mesh.vertex_piece == 1] += (.15, .28, mesh.chains[0].gap)
        data, _ = solver.cloth_input(g, mesh, start)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(480):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            now = sim.positions()
            ordinary = mesh.chains[-1]
            np.testing.assert_array_equal(now[ordinary.a], now[ordinary.b])
            for chain in mesh.chains[:3]:
                gaps = np.linalg.norm(now[chain.a[1:-1]]-now[chain.b[1:-1]], axis=1)
                np.testing.assert_allclose(gaps, chain.gap, atol=.001)
            self.assertEqual(checks.check_cloth_crossings(now, mesh.triangles, mesh.chains).count, 0)
        finally:
            sim.close()

    def test_named_sizes_and_mirrored_pieces_keep_their_interior_sewing(self):
        from designblender.core import mirroring, sizes
        g, _, _ = coupon()
        originals = [p.id for p in g.pieces]
        mirrored = mirroring.mirror_copy(g, originals)
        self.assertEqual(len(g.seams), 6)
        sizes.from_percent(g, {'Large': 105})
        sizes.switch(g, 'Large')
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        for i in (0, 2):
            own = mesh.vertex_piece == i
            positions[own, 0] += i
        selected = [originals[1], mirrored[1].id]
        frames = surface_seams.placements(g, mesh, positions, selected)
        for pid, (rotation, location) in frames.items():
            own = mesh.vertex_piece == mesh.pieces.index(pid)
            positions[own] = np.column_stack((mesh.rest[own], np.zeros(own.sum()))) @ rotation.T + location
        data, _ = solver.cloth_input(g, mesh, positions)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(240):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            self.assertEqual(checks.check_open_seams(sim.positions(), mesh.chains).count, 0)
        finally:
            sim.close()

    def test_refusal_names_both_pieces_before_simulating(self):
        g, mesh, positions = coupon()
        data, _ = solver.cloth_input(g, mesh, positions)
        a, b = data.seams[0]
        data.seams[0] = (np.array([a[0], a[-1]]), np.array([b[0], b[-1]]))
        with self.assertRaisesRegex(solver.SolverError, 'Coat front and Patch pocket.*sewing line'):
            solver.backend().start(data, gravity=0)

    def test_pocket_crosses_a_join_between_two_supporting_pieces(self):
        from designblender.core.document import Seam, Span, new_garment
        from samples import add_rectangle
        g = new_garment('Pocket over a panel join')
        g.particle_distance = .025
        left, right = [add_rectangle(g, name, .2, .4) for name in ('Left front', 'Right front')]
        patch = add_rectangle(g, 'Pocket', .1, .12)
        a = line(g, left, [(.15, .22), (.15, .1), (.2, .1)])
        b = line(g, right, [(0, .1), (.05, .1), (.05, .22)])
        g.seams.append(Seam(g.new_id('seam'), [Span(left.outline[1].id)], [Span(right.outline[3].id, 1, 0)]))
        g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[3].id), Span(patch.outline[0].id, 0, .5)],
                           [Span(e.id) for e in a.edges]))
        g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[0].id, .5, 1), Span(patch.outline[1].id)],
                           [Span(e.id) for e in b.edges]))
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        positions[mesh.vertex_piece == 1, 0] += .2
        positions[mesh.vertex_piece == 2] += (.15, .1, .006)
        data, _ = solver.cloth_input(g, mesh, positions)
        data.locked[:] = mesh.vertex_piece != 2
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(480):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            report = measure(g, mesh, sim.positions())
            self.assertLess(report['gap_error_mm'], 1)
            self.assertEqual(report['crossings'], 0)
            self.assertGreater(report['side_mm'], 0)
        finally:
            sim.close()

    def test_second_pocket_near_an_edge_and_across_a_sewn_dart(self):
        from designblender.core import shaping
        from designblender.core.document import Seam, Span
        from samples import add_rectangle
        from designblender.core.document import new_garment
        g = new_garment('Pocket across a dart')
        g.particle_distance = .025
        base = add_rectangle(g, 'Darted front', .4, .4)
        patch = add_rectangle(g, 'Pocket', .1, .12)
        shaping.add_dart(g, base.outline[0].id, .5, .02, .16)
        base = g.pieces[0]
        left = line(g, base, [(.15, .22), (.15, .1), (.19625, .1)])
        right = line(g, base, [(.20375, .1), (.25, .1), (.25, .22)])
        g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[3].id), Span(patch.outline[0].id, 0, .5)],
                           [Span(e.id) for e in left.edges]))
        g.seams.append(Seam(g.new_id('seam'), [Span(patch.outline[0].id, .5, 1), Span(patch.outline[1].id)],
                           [Span(e.id) for e in right.edges]))
        pocket = add_rectangle(g, 'Small pocket', .06, .08)
        target = line(g, base, [(.004, .28), (.004, .2), (.064, .2), (.064, .28)])
        for i, edge in zip((3, 0, 1), target.edges):
            g.seams.append(Seam(g.new_id('seam'), [Span(pocket.outline[i].id)], [Span(edge.id)]))
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        positions[mesh.vertex_piece == 1] += (.15, .1, .006)
        positions[mesh.vertex_piece == 2] += (.004, .2, .006)
        data, _ = solver.cloth_input(g, mesh, positions)
        data.locked[:] = (mesh.vertex_piece == 0) & (mesh.rest[:, 1] > .3)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(2400):
                sim.step(STEP)
            self.assertTrue(sim.sewn())
            report = measure(g, mesh, sim.positions())
            self.assertLess(report['gap_error_mm'], 1)
            self.assertEqual(report['crossings'], 0)
        finally:
            sim.close()


if __name__ == '__main__':
    unittest.main()
