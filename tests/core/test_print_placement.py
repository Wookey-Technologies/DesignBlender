# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

import numpy as np

from designblender.core import colorways, curves, document, editing, fabrics, lines, mirroring, sewing, shaping, sizes
from designblender.core.document import Span
from designblender.export import texture_bake


def uv(piece, points):
    return fabrics.print_uv(points, fabrics.print_frame(piece))


class PrintPlacementTest(unittest.TestCase):
    def setUp(self):
        self.g = document.new_garment('Checks')
        self.a = editing.add_rectangle(self.g, 'Left', (-.3, -.2), (0., .2))
        self.a.grain = .29

    def test_older_grain_mapping_and_round_trip(self):
        for version in range(1, 20):
            data = json.loads(document.dumps(self.g))
            data['schema_version'] = version
            for key in ('print_x', 'print_y', 'print_angle'):
                del data['garment']['pieces'][0][key]
            a = document.loads(json.dumps(data)).pieces[0]
            self.assertEqual(fabrics.print_frame(a), (0., 0., .29))
            np.testing.assert_array_equal(uv(a, np.eye(2)), fabrics.pattern_uv(np.eye(2), a.grain))
        fabrics.set_piece(self.g, [self.a.id], print_x=.04, print_y=-.1, print_angle=1.)
        self.assertEqual(document.loads(document.dumps(self.g)), self.g)
        before = copy.deepcopy(self.g)
        for field in ('print_x', 'print_y', 'print_angle'):
            with self.assertRaises(editing.EditError):
                fabrics.set_piece(self.g, [self.a.id], grain=.7, **{field: math.inf})
            self.assertEqual(before, self.g)

    def test_shared_look_only_and_bake_derivative(self):
        g, a = self.g, self.a
        sizes.add(g, 'Large')
        colorways.add(g, 'Red')
        before = copy.deepcopy(g)
        fabrics.set_piece(g, [a.id], print_x=.012, print_y=-.08, print_angle=math.pi/2 - .29)
        self.assertEqual(colorways.physical_key(g), colorways.physical_key(before))
        colorways.copy_looks(before, g)
        self.assertEqual(before, g)
        points = [[.012, -.08], [.032, -.06]]
        for look in g.colorways:
            view = sizes.at_size(colorways.at_colorway(g, look.id), 'Large')
            np.testing.assert_allclose(uv(view.piece(a.id), points), [[0., 0.], [.02, -.02]], atol=1e-12)

        class Image:
            def sample(self, at, basis, repeat):
                self.at, self.basis = at, basis
                return np.ones((len(at), 4))
        image = Image()
        look = texture_bake.Look((1., 1., 1.), image, np.diag([5., 10., 1.]))
        texture_bake.colors(look, g.piece(a.id), points, .001)
        np.testing.assert_allclose(image.at, [[0., 0.], [.1, -.2]], atol=1e-12)
        np.testing.assert_allclose(image.basis, [[0., -.01], [.005, 0.]], atol=1e-12)

    def test_mirror_copy_independent_edits_and_cut(self):
        g, a = self.g, self.a
        fabrics.set_piece(g, [a.id], print_x=.02, print_y=-.01, print_angle=.13)
        frame = fabrics.print_frame(a)
        b = mirroring.mirror_copy(g, [a.id])[0]
        np.testing.assert_allclose(fabrics.print_frame(b), (-.02, -.01, -.42))
        fabrics.set_piece(g, [b.id], print_x=.04)
        self.assertEqual(fabrics.print_frame(a), frame)
        c = editing.duplicate_pieces(g, [a.id], (1., 0.))[0]
        self.assertEqual(fabrics.print_frame(c), frame)
        line = lines.add_line(g, a.id, [(a.outline[0].id, .3), (a.outline[2].id, .7)])
        ids = shaping.cut(g, line, gap=True)
        for pid in ids:
            self.assertEqual(fabrics.print_frame(g.piece(pid)), frame)
        self.assertEqual(sum(p.print_x == .04 for p in g.pieces), 2)

    def test_match_whole_mirrored_seam_in_both_directions(self):
        g, a = self.g, self.a
        b = mirroring.mirror_copy(g, [a.id])[0]
        fabrics.set_piece(g, [a.id], print_x=-.1, print_y=.05, print_angle=.2)
        b.layout.rotation = .3
        seam = sewing.add_seam(g, [Span(a.outline[1].id)], [Span(b.outline[1].id)])
        for direction in (1, -1):
            for side in ('a', 'b'):
                fixed = a if side == 'b' else b
                before = copy.deepcopy(fixed)
                fabrics.match_print(g, seam.id, move=side)
                self.assertEqual(fixed, before)
                self.assertEqual((a.grain, b.grain), (.29, -.29))
                ys = np.linspace(-.2, .2, 101)
                np.testing.assert_allclose(uv(a, [[.15, y] for y in ys]),
                                           uv(b, [[-.15, y * direction] for y in ys]), atol=1e-12)
            sewing.reverse_seam(g, seam.id)

    def test_join_compares_placed_prints_in_the_joined_frame(self):
        g, a = self.g, self.a
        b = editing.add_rectangle(g, 'Right', (0., -.2), (.3, .2))
        b.grain = a.grain
        seam = sewing.add_seam(g, [Span(a.outline[1].id)], [Span(b.outline[3].id, 1., 0.)])
        fabrics.set_piece(g, [b.id], print_x=.029, print_angle=.6)
        conflict = copy.deepcopy(g)
        result = shaping.join(conflict, seam.id)
        self.assertIn("Kept Left's print placement", ' '.join(result['messages']))
        self.assertEqual(fabrics.print_frame(conflict.piece(a.id)), fabrics.print_frame(a))
        fabrics.match_print(g, seam.id)
        self.assertNotEqual(a.print_x, b.print_x)
        self.assertEqual(shaping.join(copy.deepcopy(g), seam.id)['messages'], [])
        for change in (dict(print_angle=.1), dict(print_x=.03)):
            changed = copy.deepcopy(g)
            fabrics.set_piece(changed, [b.id], **change)
            self.assertIn('Print placements differ', ' '.join(shaping.join(changed, seam.id)['messages']))

    def test_miniature_midpoint_at_a_corner_uses_the_outgoing_tangent(self):
        g, a = self.g, self.a
        editing.scale_garment(g, .05)
        b = editing.add_rectangle(g, 'Corner', (0, 0), (.02, math.nextafter(.02, 0.)))
        seam = sewing.add_seam(g, [Span(a.outline[1].id)], [Span(e.id) for e in b.outline[:2]])
        fabrics.match_print(g, seam.id)
        anchor = np.array(b.points[b.outline[1].start])
        step = np.array((0., .00001))
        np.testing.assert_allclose(uv(a, [[.0075, 0], [.0075, step[1]]]),
                                   uv(b, [anchor, anchor + step]), rtol=0, atol=1e-15)

    def test_join_compares_miniature_print_origins_in_working_meters(self):
        g, a = self.g, self.a
        b = editing.add_rectangle(g, 'Right', (0., -.2), (.3, .2))
        b.grain = a.grain
        seam = sewing.add_seam(g, [Span(a.outline[1].id)], [Span(b.outline[3].id, 1., 0.)])
        editing.scale_garment(g, .05)
        fabrics.match_print(g, seam.id)
        self.assertEqual(shaping.join(copy.deepcopy(g), seam.id)['messages'], [])
        fabrics.set_piece(g, [b.id], print_x=b.print_x + 5e-10)
        self.assertIn('Print placements differ', ' '.join(shaping.join(g, seam.id)['messages']))

    def test_collapsed_span_does_not_move_a_print(self):
        g, a = self.g, self.a
        b = editing.add_rectangle(g, 'Right', (0., -.2), (.3, .2))
        seam = sewing.add_seam(g, [Span(a.outline[1].id), Span(a.outline[2].id)],
                               [Span(b.outline[3].id, 1., 0.)])
        editing.transform_points(g, [a.outline[1].end], offset=(0., -.4))
        before = copy.deepcopy(g)
        with self.assertRaisesRegex(editing.EditError, 'no length'):
            fabrics.match_print(g, seam.id)
        self.assertEqual(g, before)

    def test_partial_curved_side_against_longer_reversed_spans(self):
        g, a = self.g, self.a
        b = editing.add_rectangle(g, 'Pocket', (.2, -.4), (.5, .4))
        edge = a.outline[1]
        edge.start_handle, edge.end_handle = (.1, .05), (.12, -.2)
        curve = editing.edge_curve(a, edge)
        seam = sewing.add_seam(g, [Span(edge.id, .15, .95)],
                               [Span(b.outline[3].id, .9, .6), Span(b.outline[3].id, .6, .1)])
        for f in (0., .5, 1.):
            fabrics.match_print(g, seam.id, fraction=f)
            t = curves.fraction_to_t(curve, .15 + f * .8)
            start = curves.evaluate(curve, t)
            step = .001 * curves.tangent(curve, t)
            y = -.32 + .64 * f
            np.testing.assert_allclose(uv(a, [start, start + step]), uv(b, [[-.15, y], [-.15, y + .001]]),
                                       atol=1e-10)
        seam.b = [Span(a.outline[0].id)]
        before = copy.deepcopy(g)
        with self.assertRaisesRegex(editing.EditError, 'different pieces'):
            fabrics.match_print(g, seam.id)
        self.assertEqual(before, g)
