# SPDX-License-Identifier: Apache-2.0
import copy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from designblender.core import document as doc, editing, lines, meshing, mirroring, sewing, shaping, symmetry, zippers
from samples import add_rectangle, assert_outward, two_panels
from test_shaping import add_internal_line


class ZipperTest(unittest.TestCase):
    def test_round_trip_and_every_old_version(self):
        g = two_panels()
        sewing.set_zipper(g, [g.seams[0].id], closed=.5, width=.007, color=(.2, .3, .4))
        self.assertEqual(doc.loads(doc.dumps(g)), g)
        self.assertEqual(json.loads(doc.dumps(g))['schema_version'], doc.SCHEMA_VERSION)
        plain = two_panels()
        for version in range(1, doc.SCHEMA_VERSION):
            data = json.loads(doc.dumps(plain))
            data['schema_version'] = version
            if version < 6:
                for seam in data['garment']['seams']:
                    del seam['zipper']
            self.assertEqual(doc.loads(json.dumps(data)), plain)

    def test_validation_and_atomic_refusals(self):
        g = two_panels()
        before = doc.dumps(g)
        ids = [s.id for s in g.seams]
        for values, message in (({'closed': -.1}, 'Closed must be from 0 to 1'),
                                ({'closed': float('nan')}, 'Closed must be from 0 to 1'),
                                ({'closed': True}, 'Closed must be from 0 to 1'),
                                ({'width': 0}, 'Width must be positive and finite'),
                                ({'width': float('inf')}, 'Width must be positive and finite'),
                                ({'color': (0, 2, 0)}, 'Color must be linear RGB from 0 to 1'),
                                ({'color': None}, 'Color must be linear RGB from 0 to 1'),
                                ({'extra': 1}, 'Unknown zipper field')):
            with self.subTest(values), self.assertRaisesRegex(editing.EditError, message):
                sewing.set_zipper(g, ids, **values)
            self.assertEqual(doc.dumps(g), before)
        sewing.set_zipper(g, ids)
        self.assertIsNot(g.seams[0].zipper, g.seams[1].zipper)
        g.seams[0].zipper.width = -1
        with self.assertRaisesRegex(doc.DocumentError, 'Width must be positive'):
            doc.dumps(g)

    def test_closed_uses_lengths_across_two_chains_and_disabled_seams(self):
        g = two_panels()
        seam = g.seams[0]
        fractions = (np.array([0, .1, .3]), np.array([.3, .8, 1]))
        mesh = SimpleNamespace(chains=[meshing.SeamChain(seam.id, np.arange(i*3, i*3+3),
                                                       np.arange(i*3+6, i*3+9), f)
                                      for i, f in enumerate(fractions)])
        sewing.set_zipper(g, [seam.id])
        for closed, expected in ((0, []), (.1, [2]), (.3, [3]), (.5, [3]), (.9, [3, 2]), (1, [3, 3])):
            seam.zipper.closed = closed
            runs = sewing.sewn_runs(g, mesh)
            self.assertEqual([len(c.a) for c in runs], expected)
        seam.enabled = False
        self.assertEqual(sewing.sewn_runs(g, mesh), [])

    def test_copy_mirror_resize_and_split_keep_independent_settings(self):
        g = two_panels()
        sewing.set_zipper(g, [s.id for s in g.seams], closed=.37, width=.006)
        settings = copy.deepcopy(g.seams[0].zipper)
        copies = mirroring.mirror_copy(g, [p.id for p in g.pieces])
        self.assertEqual(len(g.seams), 4)
        self.assertEqual(g.seams[2].zipper, settings)
        self.assertIsNot(g.seams[2].zipper, g.seams[0].zipper)
        editing.split_edge(g, g.seams[0].a[0].edge, .4)
        self.assertEqual(len(g.seams[0].a), 2)
        self.assertEqual(g.seams[0].zipper, settings)
        editing.scale_garment(g, 2)
        self.assertTrue(all(s.zipper == settings for s in g.seams))
        editing.duplicate_pieces(g, [p.id for p in copies], (.5, 0))
        self.assertEqual(len(g.seams), 6)
        self.assertEqual(g.seams[-1].zipper, settings)
        doc.validate(g)

    def test_flip_both_walks_twice_and_refuse_plain_seams(self):
        g = two_panels()
        sewing.set_zipper(g, [g.seams[0].id], closed=.3)
        before = doc.dumps(g)
        seam = g.seams[0]
        sewing.flip_zipper(g, [seam.id])
        self.assertEqual(seam.a[0].start, 1)
        self.assertEqual(seam.b[0].start, 1)
        self.assertEqual(seam.zipper.closed, .3)
        sewing.flip_zipper(g, [seam.id])
        self.assertEqual(doc.dumps(g), before)
        with self.assertRaisesRegex(editing.EditError, 'Select zipper seams first'):
            sewing.flip_zipper(g, [s.id for s in g.seams])
        self.assertEqual(doc.dumps(g), before)

    def test_cut_and_spread_preserve_zipper_and_join_refuses(self):
        for operation in ('cut', 'spread'):
            g = two_panels()
            sewing.set_zipper(g, [s.id for s in g.seams], closed=.4)
            piece = g.pieces[0]
            line = add_internal_line(g, piece, [(0, .3), (.5, .3)])
            # Attach the slash by splitting the outline at both ends.
            for edge, fraction, index in ((piece.outline[1], .5, -1), (piece.outline[3], .5, 0)):
                point, _ = editing.split_edge(g, edge.id, fraction)
                old = line.edges[0].end if index == -1 else line.edges[0].start
                if index == -1:
                    line.edges[0].end = point
                else:
                    line.edges[0].start = point
                del piece.points[old]
            if operation == 'cut':
                shaping.cut(g, line.id)
            else:
                shaping.spread(g, line.id, .02, .02)
            self.assertTrue(all(s.zipper.closed == .4 for s in g.seams if s.zipper))
            doc.validate(g)
        g = two_panels()
        sewing.set_zipper(g, [g.seams[0].id])
        before = doc.dumps(g)
        with self.assertRaisesRegex(editing.EditError, 'Turn the zipper into a plain seam before joining pieces'):
            shaping.join(g, g.seams[0].id)
        self.assertEqual(doc.dumps(g), before)

    def test_symmetric_edits_and_unfold_keep_zipper(self):
        g = doc.new_garment('Symmetric')
        p = editing.add_rectangle(g, 'Panel', (-.1, 0), (.1, .3))
        other = add_rectangle(g, 'Other', .2, .3)
        seam = sewing.add_seam(g, [doc.Span(p.outline[1].id)], [doc.Span(other.outline[3].id, 1, 0)])
        sewing.set_zipper(g, [seam.id], closed=.5)
        symmetry.make_symmetric(g, p.id)
        editing.split_edge(g, p.outline[1].id, .4)
        self.assertEqual(seam.zipper.closed, .5)
        doc.validate(g)
        symmetry.clear_symmetry(g, [p.id])
        symmetry.unfold(g, p.id, p.outline[3].id)
        self.assertEqual(g.seams[0].zipper.closed, .5)
        doc.validate(g)

    def test_internal_cut_keeps_hardware_on_the_retained_boundary(self):
        g = two_panels()
        piece = g.pieces[0]
        p0, _ = editing.split_edge(g, piece.outline[0].id, .5)
        p1, _ = editing.split_edge(g, piece.outline[3].id, .5)
        line = add_internal_line(g, piece, [(0.25, 0), (0.25, .6)], attach_ends={0: p0, -1: p1})
        seam = sewing.add_seam(g, [doc.Span(line.edges[0].id)], [doc.Span(g.pieces[1].outline[0].id)])
        sewing.set_zipper(g, [seam.id], closed=.6, width=.009)
        old_edge = line.edges[0].id
        shaping.cut(g, line.id, sew=False)
        self.assertNotEqual(seam.a[0].edge, old_edge)
        self.assertEqual((seam.a[0].start, seam.a[0].end), (1, 0))
        self.assertEqual(seam.zipper, doc.Zipper(.6, .009))
        doc.validate(g)

    def test_faces_look_outward_on_both_sides(self):
        g = two_panels()
        sewing.set_zipper(g, [g.seams[0].id], closed=.5, width=.006)
        flat = []
        for piece in g.pieces:
            p = np.array([piece.points[e.start] for e in piece.outline])
            flat.append([p[[0, 1, 2]], p[[0, 2, 3]]])
        rest = np.array(flat).reshape(-1, 3, 2)
        cloth = np.concatenate((rest, np.zeros((len(rest), 3, 1))), axis=2)
        surface = ([p.id for p in g.pieces], np.repeat((0, 1), 2), rest, cloth)
        assert_outward(self, *zippers.hardware(g, surface))
        turned = (*surface[:2], rest[:, ::-1], cloth[:, ::-1])
        before, after = [zippers._sample(g, g.seams[0].a, [.5], s) for s in (surface, turned)]
        np.testing.assert_allclose(after[2], -before[2])
        np.testing.assert_allclose(after[3], before[3])

    def test_seam_edits_folds_and_deleted_spans_keep_or_remove_hardware(self):
        g = two_panels()
        seam = g.seams[0]
        sewing.set_zipper(g, [seam.id], closed=.3)
        settings = copy.deepcopy(seam.zipper)
        sewing.set_seam_side(g, seam.id, 'a', [doc.Span(seam.a[0].edge, .2, .8)])
        sewing.reverse_seam(g, seam.id)
        self.assertEqual(seam.zipper, settings)
        for x, direction in ((.1, 'valley'), (.2, 'mountain')):
            line = add_internal_line(g, g.pieces[0], [(x, .1), (x, .5)])
            lines.set_fold(g, [line.id], .4, direction)
        self.assertEqual(seam.zipper, settings)
        copies = editing.duplicate_pieces(g, [p.id for p in g.pieces], (1, 0))
        duplicate = next(s for s in g.seams if s.id != seam.id and s.zipper is not None)
        self.assertEqual(duplicate.zipper, settings)
        editing.delete_pieces(g, [p.id for p in copies])
        self.assertNotIn(duplicate, g.seams)
        editing.delete_pieces(g, [g.pieces[0].id])
        self.assertEqual(g.seams, [])
        doc.validate(g)
