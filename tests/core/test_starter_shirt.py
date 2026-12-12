# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import buttons, checks, document, placement, sewing, starter_shirt, starters, tacks
from designblender.core.starters import _edge_lengths
from test_starters import _check_garment_geometry


class ShirtDraftTest(unittest.TestCase):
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
        for values in ({'neck_girth': 0}, {'ease': -.01}, {'sleeve_length': 0},
                       {'shoulder_width': .03}, {'armhole_depth': .7}, {'length': .08}):
            with self.subTest(values=values):
                with self.assertRaises(starters.StarterError):
                    starter_shirt.draft_shirt(**values)
