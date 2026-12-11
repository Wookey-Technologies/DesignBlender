# SPDX-License-Identifier: Apache-2.0
import copy
import math
import unittest

import numpy as np

from designblender.core import document as doc, editing, lines, mirroring, sewing, shaping, symmetry
from designblender.core.editing import EditError
from pleat_samples import panel


class PleatTest(unittest.TestCase):
    def check(self, g):
        doc.validate(g)
        for piece in g.pieces:
            shaping._check_piece_geometry(g, piece)

    def refuse(self, g, lid, message, **kwargs):
        before = doc.dumps(g)
        with self.assertRaisesRegex(EditError, message):
            shaping.pleat(g, lid, kwargs.pop('depth', .015), **kwargs)
        self.assertEqual(doc.dumps(g), before)

    def test_kinds_directions_counts_spacing_and_winding(self):
        for kind in ('knife', 'box'):
            for flip in (False, True):
                for reverse in (False, True):
                    for clockwise in (False, True):
                        for count in (1, 3):
                            with self.subTest(kind=kind, flip=flip, reverse=reverse, clockwise=clockwise, count=count):
                                g, p, lid = panel(reverse=reverse)
                                if clockwise:
                                    p.outline = [shaping._reverse_edge(e, e.id) for e in reversed(p.outline)]
                                # Center the slash to fit repetitions on either side.
                                for pid in shaping._points(shaping._find_line(g, lid)[1].edges):
                                    x, y = p.points[pid]
                                    p.points[pid] = (0, y)
                                width = .02 if kind == 'knife' else .04
                                result = shaping.pleat(g, lid, .01, kind, flip, count, .025, close='both')
                                self.check(g)
                                self.assertEqual(len(result['lines']), count * (2 if kind == 'knife' else 4))
                                self.assertAlmostEqual(shaping._piece_area(p), (.24 + count * width) * .12)
                                first = result['moves'][0]
                                expected = np.array([(-1 if reverse else 1) * (-1 if flip else 1), 0])
                                np.testing.assert_allclose(first['normal'], expected)
                                origins = np.array([move['origin'] for move in result['moves']])
                                np.testing.assert_allclose((origins - origins[0]) @ expected,
                                                           np.arange(count) * (.025 + width), atol=1e-10)
                                self.assertTrue(all(shaping._find_line(g, lid)[1].fold.angle == math.pi
                                                    for lid in result['lines']))
                                self.assertEqual([l.fold.direction for l in p.lines[:2]],
                                                 ['mountain', 'valley'] if kind == 'knife' or flip else ['valley', 'mountain'])

    def test_existing_seams_and_attachments_skip_added_cloth(self):
        for kind in ('knife', 'box'):
            for flip in (False, True):
                for close, n in (('start', 1), ('end', 1), ('both', 2)):
                    g, p, lid = panel(band=True)
                    seam = g.seams[0]
                    seam.enabled = False
                    held = doc.Attachment(g.new_id('attachment'), 'other', copy.deepcopy(seam.a))
                    g.attachments.append(held)
                    old = sewing.side_length(g, seam.a)
                    shaping.pleat(g, lid, .015, kind, flip, close=close)
                    self.check(g)
                    self.assertAlmostEqual(sewing.side_length(g, seam.a), old)
                    self.assertAlmostEqual(sewing.side_length(g, seam.b), old)
                    self.assertAlmostEqual(sewing.side_length(g, held.spans), old)
                    self.assertEqual(len(g.seams), 1 + n * (1 if kind == 'knife' else 2))
                    for sewn in g.seams[1:]:
                        self.assertAlmostEqual(sewing.side_length(g, sewn.a), .015)
                        self.assertAlmostEqual(sewing.side_length(g, sewn.b), .015)
                        edge = g.edge_owners()[sewn.a[0].edge][1]
                        y = p.points[edge.start][1]
                        if close != 'both':
                            self.assertAlmostEqual(y, -.06 if close == 'start' else .06)
        g, p, lid = panel(band=True)
        shaping.pleat(g, lid, .01, sew=False, count=3, spacing=.03)
        self.assertEqual(len(g.seams), 1)
        self.assertAlmostEqual(sewing.side_length(g, g.seams[0].a), .24)
        self.check(g)

    def test_points_curves_holes_notches_graphics_spans_and_source_marks_survive(self):
        g, p, lid = panel()
        left = lines.add_ellipse(g, p.id, (.01, .03), (.04, .07))
        right = lines.add_line(g, p.id, [(.14, .02), (.18, .08)])
        hole = lines.add_rectangle(g, p.id, (.19, .04), (.22, .07))
        lines.set_hole(g, [hole], True)
        source = shaping._find_line(g, lid)[1]
        source_edge = source.edges[0]
        lines.add_notch(g, source_edge.id, .4)
        lines.add_notch(g, p.outline[0].id, .8)
        g.seams.append(doc.Seam(g.new_id('seam'), [doc.Span(source_edge.id, .2, .8)],
                                [doc.Span(p.outline[-1].id, .8, .2)]))
        for x in (.02, .17):
            p.graphics.append(doc.Graphic(g.new_id('graphic'), 'Print', None, (x - .12, -.02), 0, .02, .01))
        before = copy.deepcopy(p)
        old_seams = copy.deepcopy(g.seams)
        shaping.pleat(g, lid, .02)
        self.check(g)
        for pid, pos in before.points.items():
            shift = (.04, 0) if pos[0] > -.06 + 1e-9 else (0, 0)
            # The moved slash endpoint gets a new ID; the original stays at x=0.
            np.testing.assert_allclose(p.points[pid], np.array(pos) + shift, atol=1e-12)
        for old in before.lines:
            now = next(l for l in p.lines if l.id == old.id)
            self.assertEqual(now.hole, old.hole)
            self.assertEqual(now.edges, old.edges)
        self.assertEqual(p.notches, before.notches)
        self.assertEqual(g.seams[0], old_seams[0])
        self.assertEqual(p.graphics[0], before.graphics[0])
        np.testing.assert_allclose(p.graphics[1].position, np.array(before.graphics[1].position) + (.04, 0))

    def test_linked_partners_from_either_side_with_repeats(self):
        for second in (False, True):
            for kind in ('knife', 'box'):
                g, p, lid = panel()
                partner, = mirroring.mirror_copy(g, [p.id])
                pair = g.pairs[0]
                if second:
                    p, lid = partner, pair.match[lid]
                result = shaping.pleat(g, lid, .01, kind, count=2, spacing=.03)
                self.check(g)
                self.assertEqual(len(result['moves']), 4)
                a, b = g.piece(pair.a), g.piece(pair.b)
                for pid, pos in a.points.items():
                    np.testing.assert_allclose(b.points[pair.match[pid]], np.array(pos) * (-1, 1))
                for line in a.lines:
                    other = next(l for l in b.lines if l.id == pair.match[line.id])
                    self.assertEqual(line.fold, other.fold)

    def test_slanted_and_curved_outlines_keep_their_original_edges(self):
        for slant, curved in ((True, False), (False, True), (True, True)):
            for kind in ('knife', 'box'):
                g, p, lid = panel(slant=slant, curved=curved)
                old = {e.id: copy.deepcopy(e) for e in p.outline}
                shaping.pleat(g, lid, .01, kind, count=2, spacing=.03)
                self.check(g)
                self.assertTrue(set(old) <= {e.id for e in p.outline})
                for edge in p.outline:
                    if edge.id in old and old[edge.id].start_handle is not None:
                        self.assertIsNotNone(edge.start_handle)

    def test_straight_multisegment_source_and_its_marks(self):
        g, p, lid = panel()
        source = shaping._find_line(g, lid)[1]
        editing.split_edge(g, source.edges[0].id, .4)
        lines.add_notch(g, source.edges[1].id, .25)
        shaping.pleat(g, lid, .01)
        self.check(g)
        self.assertEqual(len(source.edges), 2)
        self.assertEqual(len(p.notches), 1)

    def test_bad_settings_are_atomic(self):
        g, p, lid = panel()
        for depth in (0, -1, 1e-6, float('nan'), float('inf'), True, 'x'):
            self.refuse(g, lid, 'depth must', depth=depth)
        for count in (0, -1, 101, 1.5, True, '2'):
            self.refuse(g, lid, 'Pleat count', count=count)
        for spacing in (-1, 1e-6, float('nan'), True):
            self.refuse(g, lid, 'spacing must', spacing=spacing)
        self.refuse(g, lid, 'Spacing must be positive', count=2)
        self.refuse(g, lid, 'Pleat kind', kind='accordion')
        self.refuse(g, lid, 'Close must', close='none')
        self.refuse(g, lid, 'Flip and sew', flip=1)
        self.refuse(g, lid, 'Flip and sew', sew='yes')
        self.refuse(g, 'line-9999', 'Unknown')

    def test_bad_sources_and_repeats_are_atomic(self):
        g, p, lid = panel()
        self.refuse(g, lid, 'Pleat 3 leaves', count=3, spacing=.12)
        free = lines.add_line(g, p.id, [(.14, .03), (.18, .09)])
        self.refuse(g, free, 'Both ends')
        closed = lines.add_rectangle(g, p.id, (.19, .03), (.22, .08))
        self.refuse(g, closed, 'requires an open')
        source = shaping._find_line(g, lid)[1]
        editing.set_curved(g, source.edges[0].id, True)
        editing.set_handles(g, source.edges[0].id, (.02, .04), (.02, -.04))
        self.refuse(g, lid, 'straight open')
        g, p, lid = panel()
        lines.add_line(g, p.id, [(p.outline[1].id, 1 / 3), (p.outline[3].id, 2 / 3)])
        self.refuse(g, lid, 'Pleat 2 leaves', count=2, spacing=.06)
        g, p, lid = panel()
        # Corrupt crossing geometry to check the operation's own preflight.
        line = doc.InternalLine(g.new_id('line'), [doc.Edge(g.new_id('edge'), g.new_id('point'), g.new_id('point'))])
        edge = line.edges[0]
        p.points.update({edge.start: (-.1, 0), edge.end: (.1, 0)})
        p.lines.append(line)
        self.refuse(g, lid, 'crosses')
        g, p, lid = panel()
        for pid in shaping._points(shaping._find_line(g, lid)[1].edges):
            p.points[pid] = (0, p.points[pid][1])
        symmetry.make_symmetric(g, p.id)
        self.refuse(g, lid, 'Turn off symmetric editing')

    def test_repeat_into_hole_is_atomic(self):
        g, p, lid = panel()
        hole = lines.add_rectangle(g, p.id, (.13, .03), (.17, .09))
        lines.set_hole(g, [hole], True)
        self.refuse(g, lid, 'Pleat 2 leaves.*hole', count=2, spacing=.08)

    def test_junction_backtracking_and_short_sources_are_atomic(self):
        g, p, lid = panel()
        line = shaping._find_line(g, lid)[1]
        middle, _ = editing.split_edge(g, line.edges[0].id, .5)
        pid = g.new_id('point')
        p.points[pid] = (-.09, .02)
        p.lines.append(doc.InternalLine(g.new_id('line'), [doc.Edge(g.new_id('edge'), middle, pid)]))
        self.refuse(g, lid, 'crosses or touches the pleat line')
        g, p, lid = panel()
        edge = shaping._find_line(g, lid)[1].edges[0]
        edge.start_handle, edge.end_handle = (0, -.03), (0, -.02)
        self.refuse(g, lid, 'straight open')
        g, p, lid = panel()
        edge = shaping._find_line(g, lid)[1].edges[0]
        p.points[edge.end] = tuple(np.array(p.points[edge.start]) + (0, 1e-7))
        self.refuse(g, lid, 'ends are too close')

    def test_dense_repeat_spacing_is_measured_on_finished_cloth(self):
        for kind in ('knife', 'box'):
            for spacing in (.002, .02, .04):
                g, p, lid = panel()
                if spacing < (.013 if kind == 'knife' else .023):
                    self.refuse(g, lid, 'Use spacing of at least', depth=.01,
                                kind=kind, count=3, spacing=spacing)
                    continue
                result = shaping.pleat(g, lid, .01, kind, count=3, spacing=spacing)
                self.check(g)
                moves = result['moves']
                width = .02 if kind == 'knife' else .04
                for first, second in zip(moves, moves[1:]):
                    pattern = (second['origin'] - first['origin']) @ first['normal']
                    self.assertAlmostEqual(pattern - width, spacing)

    def test_topstitching_along_a_pleated_edge_skips_the_new_cloth(self):
        from designblender.core import stitches
        for flip in (False, True):
            g, p, lid = panel()
            stitch = stitches.add_stitch(g, [e.id for e in p.outline], length=.01)
            before = stitches.segments(g, p.id).positions
            old = {e.id for e in p.outline}
            result = shaping.pleat(g, lid, .02, flip=flip, close='both')
            self.check(g)
            self.assertEqual({s.edge for s in stitch.spans}, old)
            x = (stitches.segments(g, p.id).positions.mean(axis=1) - result['moves'][0]['origin']) @ result['moves'][0]['normal']
            self.assertFalse(((x > .001) & (x < .039)).any())
            length = lambda seg: np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1).sum()
            self.assertAlmostEqual(length(stitches.segments(g, p.id).positions), length(before), delta=.02)
