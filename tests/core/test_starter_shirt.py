# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import (body_guides, buttons, checks, curves, document, fabrics,
                                placement, sewing, starter_shirt, starters, tacks)
from designblender.core.editing import edge_curve
from designblender.core.starters import _edge_lengths
from test_starters import _check_garment_geometry, _make_cylinder, _merge_meshes


class ShirtDraftTest(unittest.TestCase):
    def test_straight_shirt_keeps_round_interfacing_until_poplin_is_reapplied(self):
        g = starters.draft('shirt', ease=.14, shaping=0)
        cloth = g.fabrics[0]
        self.assertEqual((cloth.bend_warp, cloth.bend_weft, cloth.buckling), (5.5e-6, 5.5e-6, 0))
        self.assertEqual(cloth.original_bend(), (6e-6, 5e-6))
        for piece in g.pieces:
            if piece.interfacing:
                factor = piece.interfacing.bending
                mean = (6e-6 * factor + 5e-6 * factor) / 2
                self.assertEqual(cloth.scaled_bend(factor), (mean, mean))
        fabrics.apply_preset(g, cloth.id, 'Cotton Poplin')
        shaped = starters.draft('shirt', shaping=.5).fabrics[0]
        for fabric in (cloth, shaped):
            self.assertEqual((fabric.bend_warp, fabric.bend_weft, fabric.buckling), (6e-6, 5e-6, .5))
            self.assertIsNone(fabric.legacy_bend)

    def test_raised_arms_move_sleeve_length_from_the_cap_to_the_underarm(self):
        guides = starters.draft('shirt').guides
        arms = [g for g in guides if g.name.endswith(' Arm')]
        caps = []
        for angle in (0, 45, 67.5, 75, 90):
            for arm in arms:
                x = math.copysign(math.sin(math.radians(angle)), arm.location[0])
                arm.rotation = body_guides._limb_rotation((x, 0., -math.cos(math.radians(angle))))
            fit = starters.measurements_from_guides('shirt', guides)
            if angle == 67.5:
                self.assertAlmostEqual(fit['arm_lift'], .5)
            g = starters.draft('shirt', **fit)
            by = starter_shirt._named(g)
            sleeve = by['Left Sleeve']
            cap = sleeve.outline[2]
            caps.append(sleeve.points[cap.end][1] - sleeve.points[cap.start][1])
            self.assertFalse(checks.check_seam_lengths(g).count)
        self.assertTrue(all(a > b for a, b in zip(caps[1:], caps[2:])))
        self.assertLess(caps[-1], caps[0] / 3)
        # With the arm straight out both sides must reach the wrist.
        underarm = _edge_lengths(sleeve)[1] + _edge_lengths(by['Left Cuff'])[1]
        self.assertAlmostEqual(underarm, arms[0].length, delta=.04)
        self.assertAlmostEqual(fit['sleeve_length'], arms[0].length, delta=.04)
        self.assertAlmostEqual(fit['shoulder_width'], 2 * abs(arms[0].location[0]), delta=.02)

    def test_one_raised_arm_keeps_the_extra_reach_for_a_tall_cap(self):
        guides = starters.draft('shirt').guides
        left = next(g for g in guides if g.name == 'Left Arm')
        # Halfway through the last 30 degrees, avoid giving the raised
        # sleeve the full allowance for a horizontal arm.
        angle = math.radians(75)
        left.rotation = body_guides._limb_rotation((math.sin(angle), 0., -math.cos(angle)))
        partial = starters.measurements_from_guides('shirt', guides)
        left.rotation = body_guides._limb_rotation((1., 0., 0.))
        fit = starters.measurements_from_guides('shirt', guides)
        self.assertGreater(fit['sleeve_difference'], .02)
        self.assertGreater(partial['sleeve_difference'], 0.)
        self.assertLess(partial['sleeve_difference'], .6 * fit['sleeve_difference'])
        self.assertEqual(fit['arm_lift'], 0.)
        self.assertFalse(checks.check_seam_lengths(starters.draft('shirt', **fit)).count)

    def test_miniature_shirt_keeps_the_same_cap_proportions(self):
        widths = []
        for scale in (1., .02):
            g = starters.draft('shirt', **starters.default_measurements('shirt', scale), arm_lift=1.)
            sleeve = starter_shirt._named(g)['Left Sleeve']
            widths.append(np.ptp([p[0] for p in sleeve.points.values()]) / scale)
        self.assertAlmostEqual(*widths, delta=1e-5)

    def test_stand_meets_at_back_and_overlaps_at_button(self):
        for scale in (.03, 1., 4.):
            g = starters.draft('shirt', **starters.default_measurements('shirt', scale))
            by = {p.name: p for p in g.pieces}
            left, right = by['Left Collar Stand'], by['Right Collar Stand']

            def back(piece):
                seam = piece.outline[2]
                return placement.positions(g, piece, [piece.points[seam.start], piece.points[seam.end]])

            np.testing.assert_allclose(back(left), back(right)[::-1], atol=1e-8 * scale)
            button = placement.positions(g, right, [right.buttons[0].position])[0]
            hole = placement.positions(g, left, [left.buttonholes[0].position])[0]
            self.assertGreater(hole[1], button[1])
            self.assertLess(np.linalg.norm(hole - button), .004 * scale)

    def test_measures_high_chest_and_level_shoulders(self):
        guides = starters.draft('shirt').guides
        torso = next(g for g in guides if g.name == 'Torso')
        v, t = _make_cylinder(.16, torso.length, n_rings=21)
        v[v[:, 2] > .30, 0] *= 1.25
        v[:, 2] += torso.location[2] + torso.length / 2
        level = (v[:, 2] - torso.location[2]) / torso.length
        v[(level > .69) & (level < .79), 1] *= 1.3
        neck, faces = _make_cylinder(.055, .12)
        neck[:, 2] += torso.location[2] + torso.length + .06
        fit = starters.measurements_from_guides('shirt', guides, *_merge_meshes((v, t), (neck, faces)))
        self.assertGreater(fit['chest_girth'], 1.13)
        g = starters.draft('shirt', **fit)
        for piece in g.pieces:
            if piece.name in ('Left Front', 'Yoke'):
                edge = piece.outline[4 if piece.name == 'Left Front' else 2]
                self.assertAlmostEqual(piece.points[edge.start][1], piece.points[edge.end][1])
        _check_garment_geometry(self, g)

    def test_stand_follows_the_neck_in_both_facings(self):
        guides = starters.draft('shirt').guides
        guide = next(g for g in guides if g.name == 'Neck')
        for facing, degrees in ((1, 0), (1, 10), (-1, 10)):
            neck, faces = _make_cylinder(.046, .14)
            neck[:, 2] += .07
            neck[:, 1] += facing * neck[:, 2] * math.tan(math.radians(degrees))
            neck += guide.location
            _, tilt = starter_shirt._collar_seat(guide, .064, .035, .033, facing, neck, faces)
            self.assertAlmostEqual(math.degrees(tilt), degrees)

    def test_waist_shaping_leaves_room_for_wide_hips(self):
        guides = starters.draft('shirt').guides
        torso = next(g for g in guides if g.name == 'Torso')
        v, t = _make_cylinder(.16, torso.length, n_rings=21)
        level = v[:, 2] / torso.length + .5
        v[:, 2] += torso.location[2] + torso.length / 2

        def fit():
            return starters.measurements_from_guides('shirt', guides, v, t)

        self.assertEqual(fit()['shaping'], 0.)
        v[(level > .20) & (level < .50), :2] *= .8
        slim = fit()
        self.assertGreater(slim['shaping'], .9)
        # Keep the room to reach over wider hips even with a narrow waist.
        v[level < .2, :2] *= 1.25
        self.assertGreater(fit()['hem_girth'], slim['hem_girth'])
        self.assertEqual(fit()['shaping'], 0.)

    def _slim_torso(self, torso):
        v, t = _make_cylinder(.16, torso.length, n_rings=21)
        level = v[:, 2] / torso.length + .5
        v[:, 2] += torso.location[2] + torso.length / 2
        v[(level > .20) & (level < .50), :2] *= .8
        return v, t

    def test_waist_shaping_needs_a_single_clear_outline(self):
        guides = starters.draft('shirt').guides
        torso = next(g for g in guides if g.name == 'Torso')
        v, t = self._slim_torso(torso)
        self.assertGreater(starters.measurements_from_guides('shirt', guides, v, t)['shaping'], .9)
        # The same flat plate in front of the waist, with coarse and fine faces.
        for segments in (8, 128):
            plate, faces = _make_cylinder(1., .19, n_seg=segments, n_rings=2, capped=False)
            plate[:, :2] /= np.abs(plate[:, :2]).max(axis=1, keepdims=True)
            plate[:, :2] *= (.115, .006)
            plate += (0., -.15, torso.location[2] + .36 * torso.length)
            mesh = _merge_meshes((v, t), (plate, faces))
            self.assertEqual(starters.measurements_from_guides('shirt', guides, *mesh)['shaping'], 0.)

    def test_sleeve_clears_a_full_forearm_above_a_small_wrist(self):
        guides = starters.draft('shirt').guides
        torso = next(g for g in guides if g.name == 'Torso')
        neck, faces = _make_cylinder(.055, .12)
        neck[:, 2] += torso.location[2] + torso.length + .06
        parts = [self._slim_torso(torso), (neck, faces)]
        for arm in (g for g in guides if g.name.endswith(' Arm')):
            points, faces = _make_cylinder(.03, arm.length, n_rings=21)
            points[:, 2] += .5 * arm.length
            if arm.name == 'Right Arm':
                points[np.abs(points[:, 2] / arm.length - .70) < .06, :2] *= .049 / .03
            parts.append((points @ placement.rotation_matrix(arm.rotation).T + arm.location, faces))
        fit = starters.measurements_from_guides('shirt', guides, *_merge_meshes(*parts))
        self.assertGreater(fit['shaping'], .9)
        self.assertLess(fit['cuff_girth'], .25)
        by = starter_shirt._named(starters.draft('shirt', **fit))
        arm = next(g for g in guides if g.name == 'Right Arm')
        sleeve = by['Right Sleeve']
        height = .30 * arm.length - _edge_lengths(by['Right Cuff'])[1]
        edges = [edge_curve(sleeve, sleeve.outline[i]) for i in (1, 4)]
        y = edges[0][0, 1] + height
        widths = [starter_shirt._cut_at_height(c, y)[0][-1, 0] for c in (edges[0], edges[1][::-1])]
        self.assertGreater(abs(widths[0] - widths[1]), math.tau * .049)

    def test_fitted_side_and_sleeve_seams_keep_their_ends(self):
        for scale in (1., .02):
            measures = starters.default_measurements('shirt', scale)
            plain = starter_shirt._named(starters.draft('shirt', **measures))
            fitted = starters.draft('shirt', shaping=1., **measures)
            self.assertFalse(checks.check_seam_lengths(fitted).count)
            by = starter_shirt._named(fitted)
            for name, index in (('Left Front', 2), ('Back', 2), ('Left Sleeve', 1)):
                a, b = [edge_curve(p, p.outline[index]) for p in (plain[name], by[name])]
                np.testing.assert_allclose(a[[0, -1]], b[[0, -1]], atol=1e-7 * scale)
                self.assertLess(curves.evaluate(b, .5)[0], curves.evaluate(a, .5)[0] - .01 * scale)

    def test_shaping_preserves_room_for_raised_arms_pockets_and_wide_cuffs(self):
        for measures, pieces in ((dict(arm_lift=1.), ('Left Front', 'Left Sleeve')),
                                 (dict(pockets=True), ('Left Front', 'Back', 'Left Sleeve')),
                                 (dict(cuff_girth=.48), ('Left Sleeve',))):
            straight, fitted = [starter_shirt._named(starters.draft('shirt', shaping=s, **measures))
                                for s in (0., 1.)]
            for name in pieces:
                a, b = straight[name], fitted[name]
                for edge, other in zip(a.outline, b.outline):
                    np.testing.assert_allclose(edge_curve(a, edge), edge_curve(b, other))

    def test_fitted_cuff_measures_the_forearm_clear_of_the_hand(self):
        guides = starters.draft('shirt').guides
        arms = []
        for guide in guides:
            if guide.name.endswith(' Arm'):
                v, t = _make_cylinder(.028, .30, n_rings=16)
                v[v[:, 2] > .04, :2] *= 2
                v[:, 2] += guide.length
                arms.append((v @ placement.rotation_matrix(guide.rotation).T + guide.location, t))
        fit = starters.measurements_from_guides('shirt', guides, *_merge_meshes(*arms))
        self.assertGreater(fit['cuff_girth'], math.tau * .028)
        self.assertLess(fit['cuff_girth'], .235)

    def test_slim_forearm_gets_a_smaller_cuff_and_less_sleeve_ease(self):
        guides = starters.draft('shirt').guides

        def fit(radius):
            arms = []
            for guide in guides:
                if guide.name.endswith(' Arm'):
                    v, t = _make_cylinder(radius, .20)
                    v[:, 2] += guide.length
                    arms.append((v @ placement.rotation_matrix(guide.rotation).T + guide.location, t))
            return starters.measurements_from_guides('shirt', guides, *_merge_meshes(*arms))

        slim, broad = fit(.024), fit(.034)
        self.assertGreater(slim['cuff_girth'], math.tau * .024)
        self.assertLess(slim['cuff_girth'], .20)
        self.assertLess(slim['sleeve_length'], broad['sleeve_length'] - .01)

    def test_bottom_button_holds_the_fronts_together_to_the_tail(self):
        for length in (.55, .80):
            front = starter_shirt._named(starters.draft('shirt', length=length))['Left Front']
            hem = front.points[front.outline[0].start][1]
            last = min(h.position[1] for h in front.buttonholes)
            self.assertGreater(last, hem)
            self.assertLess(last - hem, .12 * length)

    def test_deep_waist_keeps_the_sides_of_the_front_forward(self):
        g = starters.draft('shirt')
        torso = next(guide for guide in g.guides if guide.name == 'Torso')
        v, t = _make_cylinder(.20, torso.length)
        v[:, 2] += torso.location[2] + torso.length / 2
        for facing in (1, -1):
            starter_shirt.place(g, g.guides, facing, v, t)
            front = starter_shirt._named(g)['Left Front']
            side = front.points[front.outline[2].start]
            at_hem, = placement.positions(g, front, [side])
            self.assertGreater(facing * at_hem[1], .13)

    def test_fitted_hem_leaves_room_below_the_last_button(self):
        guides = starters.draft('shirt').guides
        for hem in (.95, 1.20):
            base = dict(starters.default_measurements('tshirt'), hem_girth=hem)
            fit = starter_shirt.measurements(guides, base)
            self.assertGreaterEqual(fit['hem_girth'], hem)
            self.assertGreater(fit['hem_girth'] + fit['ease'] / 2, fit['chest_girth'] + fit['ease'])

    def test_higher_armholes_leave_more_room_across_the_chest(self):
        guides = starters.draft('shirt').guides
        base = starters.default_measurements('tshirt')
        high = starter_shirt.measurements(guides, base)
        for guide in guides:
            if guide.name.endswith(' Arm'):
                guide.location = tuple(np.subtract(guide.location, (0., 0., .07)))
        low = starter_shirt.measurements(guides, base)
        self.assertLess(high['armhole_depth'], low['armhole_depth'])
        self.assertGreater(high['ease'], low['ease'])
        self.assertEqual(high['chest_girth'], low['chest_girth'])
        # Raising the armhole must not narrow the hem relative to the chest.
        high_hem = high['hem_girth'] + high['ease'] / 2
        low_hem = low['hem_girth'] + low['ease'] / 2
        self.assertAlmostEqual(high_hem - low_hem, high['ease'] - low['ease'])

    def test_pocket_sewing_line_follows_the_shoulder_adjustment(self):
        for drop in (0., .04):
            g = starters.draft('shirt', shoulder_drop=drop, pockets=True)
            by = {p.name: p for p in g.pieces}
            front, pocket = by['Left Front'], by['Left Pocket']
            line, = front.lines
            for sewn, marked in zip(pocket.outline[:-1], line.edges, strict=True):
                np.testing.assert_allclose(pocket.points[sewn.start], front.points[marked.start])
                np.testing.assert_allclose(pocket.points[sewn.end], front.points[marked.end])
            opening = pocket.outline[-1]
            rise = pocket.points[opening.start][1] - pocket.points[opening.end][1]
            if drop:
                self.assertGreater(rise, 0)
            else:
                self.assertAlmostEqual(rise, 0)

    def test_tilt_keeps_the_middle_of_a_narrow_pocket_near_the_placket(self):
        g = starters.draft('shirt', shoulder_width=.36, neck_girth=.38, chest_girth=.86,
                           shoulder_drop=.04, pockets=True)
        by = starter_shirt._named(g)
        pocket = by['Left Pocket']
        x = [pocket.points[edge.start][0] for edge in pocket.outline]
        center = (x[0] + x[5] + x[2] + x[3]) / 4  # midpoints of opening and bottom
        self.assertLess(center - by['Left Front'].buttonholes[0].position[0], _edge_lengths(pocket)[-1])

    def test_pocket_mesh_follows_the_flare_of_the_front(self):
        for scale in (1., .03):
            measurements = starters.default_measurements('shirt', scale)
            straight = starters.draft('shirt', **measurements, pockets=True)
            self.assertIsNone(starter_shirt._named(straight)['Left Pocket'].particle_distance)
            measurements['hem_girth'] += .10 * scale
            g = starters.draft('shirt', **measurements, pockets=True)
            by = starter_shirt._named(g)
            pocket, cuff = by['Left Pocket'], by['Left Cuff']
            self.assertEqual(pocket.particle_distance, cuff.particle_distance)
            self.assertLess(pocket.particle_distance, g.particle_distance)

    def test_one_left_chest_pocket_scales_with_the_shirt(self):
        for scale in (1., .03):
            g = starters.draft('shirt', **starters.default_measurements('shirt', scale), pockets=True)
            _check_garment_geometry(self, g)
            pocket, = [p for p in g.pieces if p.name.endswith(' Pocket')]
            front = next(p for p in g.pieces if p.name == 'Left Front')
            self.assertEqual(pocket.placement.guide, front.placement.guide)
            line, = front.lines
            seam, = [s for s in g.seams if s.b[0].edge == line.edges[0].id]
            self.assertEqual([s.edge for s in seam.a], [e.id for e in pocket.outline[:-1]])
            self.assertGreater(min(x for x, y in pocket.points.values()),
                               max(b.position[0] + b.length for b in front.buttonholes))
            underarm = front.points[front.outline[3].start][1]
            heights = [y for x, y in pocket.points.values()]
            self.assertGreater((min(heights) + max(heights)) / 2, underarm)
            self.assertGreater(_edge_lengths(pocket)[-1], .09 * scale)
            self.assertLess(_edge_lengths(pocket)[-1], .13 * scale)

    def test_miniature_placements_and_notions_shrink_with_the_pattern(self):
        scale = .03 / 1.7
        full = starters.draft('shirt')
        tiny = starters.draft('shirt', **starters.default_measurements('shirt', scale))
        for piece, small in zip(full.pieces, tiny.pieces):
            self.assertEqual(piece.name, small.name)
            x = placement.positions(full, piece, list(piece.points.values()))
            y = placement.positions(tiny, small, list(small.points.values()))
            np.testing.assert_allclose(y, x * scale, atol=2e-6)
            for button in small.buttons:
                self.assertAlmostEqual(button.diameter, .0115 * scale)
            for hole in small.buttonholes:
                self.assertAlmostEqual(hole.length, .0145 * scale)
                self.assertTrue(all(buttons.on_cloth(small, p) for p in buttons.slit(hole)))
        for name in ('length', 'thickness', 'gap', 'offset'):
            self.assertAlmostEqual(getattr(tiny.stitches[0], name), getattr(full.stitches[0], name) * scale)
        self.assertAlmostEqual(tiny.tacks[0].length, full.tacks[0].length * scale)

    def test_matching_armhole_notches_walk_from_the_underarm(self):
        for difference in (0., .2):
            g = starter_shirt.draft_shirt(sleeve_difference=difference)
            owners = g.edge_owners()

            def along(side):
                marks, distance = [], 0.
                for span in side:
                    piece, edge = owners[span.edge]
                    for notch in piece.notches:
                        if notch.edge == edge.id:
                            part = document.Span(edge.id, span.start, notch.position)
                            marks.append(distance + sewing.span_length(owners, part))
                    distance += sewing.span_length(owners, span)
                return np.sort(marks) / distance

            for seam in g.seams[5:9]:
                marks = along(seam.a)
                front = owners[seam.a[0].edge][0].name.endswith('Front')
                self.assertEqual(len(marks), 1 if front else 2)
                np.testing.assert_allclose(marks, along(seam.b), atol=.0001)

    def test_collar_threads_join_the_near_side_of_the_stand(self):
        g = starters.draft('shirt')
        self.assertEqual(len(g.tacks), 4)
        for tack in g.tacks:
            (collar, a), (stand, b) = tacks.ends(g, tack)
            self.assertEqual(collar.name, 'Collar')
            self.assertTrue(stand.name.endswith('Collar Stand'))
            x, y = (placement.positions(g, p, [v.position])[0] for p, v in ((collar, a), (stand, b)))
            self.assertLess(np.linalg.norm((x - y)[:2]), .025)

    def test_cuff_girth_is_not_capped_by_the_sleeve_cap(self):
        for cuff in (.23, .60, 1.00):
            with self.subTest(cuff=cuff):
                g = starter_shirt.draft_shirt(cuff_girth=cuff)
                _check_garment_geometry(self, g)
                for p in g.pieces:
                    if p.name.endswith(('Cuff', 'Sleeve')):
                        self.assertAlmostEqual(_edge_lengths(p)[0], cuff)

    def test_shirt_details_and_fastened_front(self):
        for scale in (.18, 1, 3.5):
            with self.subTest(scale=scale):
                g = starters.draft('shirt', **starters.default_measurements('shirt', scale))
                _check_garment_geometry(self, g)
                by = {p.name: p for p in g.pieces}
                self.assertEqual(len(by), 11)
                self.assertIn('Yoke', by)
                self.assertTrue({'Collar', 'Left Collar Stand', 'Right Collar Stand'} <= by.keys())
                self.assertTrue(all(by[n].interfacing is not None for n in ('Collar', 'Left Cuff', 'Right Cuff')))
                self.assertEqual(g.fabrics[0].name, 'Cotton Poplin')
                roll = starter_shirt.collar_seam(g)
                self.assertIsNotNone(roll)
                self.assertGreater(roll.fold.angle, math.radians(170))
                self.assertLess(roll.fold.angle, math.radians(175))
                self.assertEqual(roll.fold.direction, 'valley')
                self.assertEqual(starter_shirt.folds(g), [roll.id])
                self.assertEqual(len(by['Right Front'].buttons), 6)
                self.assertEqual(len(by['Left Front'].buttonholes), 6)
                for b in by['Right Front'].buttons:
                    self.assertTrue(b.fastened)
                    self.assertIn(b.hole, {h.id for h in by['Left Front'].buttonholes})
                button, = by['Right Collar Stand'].buttons
                hole, = by['Left Collar Stand'].buttonholes
                self.assertTrue(button.fastened)
                self.assertEqual(button.hole, hole.id)
                self.assertEqual([len(by[side + ' Cuff'].buttons) for side in ('Left', 'Right')], [1, 1])
                self.assertIn('Placket', {stitch.name for stitch in g.stitches})
                self.assertTrue(all(not p.lines for p in g.pieces if 'Sleeve' in p.name))
                self.assertEqual(checks.check_seam_lengths(g).count, 0)

    def test_button_bands_start_vertical_and_level(self):
        g = starters.draft('shirt')
        by = {p.name: p for p in g.pieces}
        right, left = by['Right Front'], by['Left Front']
        holes = {h.id: h.position for h in left.buttonholes}
        buttons = placement.positions(g, right, [b.position for b in right.buttons])
        slits = placement.positions(g, left, [holes[b.hole] for b in right.buttons])
        np.testing.assert_allclose(buttons[:, [0, 2]], slits[:, [0, 2]], atol=1e-7)
        self.assertLess(np.max(np.ptp(buttons[:, :2], axis=0)), 1e-7)
        self.assertTrue(np.all((slits[:, 1] - buttons[:, 1]) > 0))
        self.assertLess(np.max(slits[:, 1] - buttons[:, 1]), .005)

    def test_fitting_needs_a_neck_and_both_arms(self):
        g = starters.draft('shirt')
        for missing in ('Neck', 'Left Arm', 'Right Arm'):
            guides = [guide for guide in g.guides if guide.name != missing]
            with self.subTest(missing=missing):
                with self.assertRaisesRegex(starters.StarterError, 'neck and two arms'):
                    starters.measurements_from_guides('shirt', guides)
                with self.assertRaisesRegex(starters.StarterError, 'neck and two arms'):
                    starters.place_on_human_guides(g, 'shirt', guides)

    def test_shirt_rejects_impossible_measurements(self):
        for values in ({'neck_girth': 0}, {'ease': -.01}, {'sleeve_length': 0}, {'arm_lift': 1.1}, {'shaping': 1.1},
                       {'forearm_slope': -.01}, {'shoulder_width': .03}, {'armhole_depth': .7}, {'length': .08}):
            with self.subTest(values=values):
                with self.assertRaises(starters.StarterError):
                    starter_shirt.draft_shirt(**values)
