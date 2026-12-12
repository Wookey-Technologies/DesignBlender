# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

import numpy as np

from designblender.core import document as doc, editing, lines, mirroring, shaping, sizes, starters, symmetry, tacks

BODY = doc.BodyPoint('body', (0, 1, 2), (.2, .3, .5), (1., 2., 3.))


class TacksTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment('Tacks')
        self.a = editing.add_rectangle(self.g, 'Front', (-.2, -.3), (.2, .3))
        self.b = editing.add_rectangle(self.g, 'Back', (.3, -.3), (.7, .3))
        self.tack = tacks.add(self.g, self.a.id, (.05, .05), self.b.id, (-.1, .1))

    def test_roundtrip_and_older_files_have_no_tacks(self):
        tacks.add(self.g, self.a.id, (0, -.1), body=BODY, length=.02)
        self.assertEqual(doc.loads(doc.dumps(self.g)), self.g)
        self.assertEqual(doc.SCHEMA_VERSION, 20)
        for version in range(1, 19):
            data = json.loads(doc.dumps(self.g))
            data['schema_version'] = version
            del data['garment']['tacks']
            for piece in data['garment']['pieces']:
                del piece['tack_points']
            loaded = doc.loads(json.dumps(data))
            self.assertEqual(loaded.tacks, [])
            self.assertTrue(all(not p.tack_points for p in loaded.pieces))

    def test_invalid_add_and_length_are_atomic(self):
        before = doc.dumps(self.g)
        for options in ({'position': (9, 0)}, {'position': (0, math.nan)}, {'length': -1},
                        {'length': math.inf}, {'length': True}, {'side': 'inside'},
                        {'other_position': None}, {'other_piece_id': self.a.id, 'other_position': (.051, .05)}):
            args = dict(position=(.05, .05), other_piece_id=self.b.id, other_position=(0, 0))
            args.update(options)
            with self.subTest(options=options), self.assertRaises(editing.EditError):
                tacks.add(self.g, self.a.id, **args)
            self.assertEqual(doc.dumps(self.g), before)
        for value in (-1, math.nan, math.inf, True):
            with self.assertRaises(editing.EditError):
                tacks.set_length(self.g, self.tack.id, value)
            self.assertEqual(doc.dumps(self.g), before)

    def test_invalid_links_and_body_places_are_rejected(self):
        for attr, value in (('a', 'tackpoint-999'), ('b', self.tack.a), ('body', BODY), ('side', 'inside')):
            garment = copy.deepcopy(self.g)
            setattr(garment.tacks[0], attr, value)
            with self.subTest(attr=attr), self.assertRaises(doc.DocumentError):
                doc.validate(garment)
        tack = tacks.add(self.g, self.a.id, (0, -.1), body=BODY)
        for body in (None, doc.BodyPoint('', (0, 1, 2), (1., 0., 0.), (0., 0., 0.)),
                     doc.BodyPoint('body', (-1, 1, 2), (1., 0., 0.), (0., 0., 0.)),
                     doc.BodyPoint('body', (0, 1, 2), (-.1, .2, .9), (0., 0., 0.))):
            before = doc.dumps(self.g)
            with self.assertRaises(editing.EditError):
                tacks.set_body(self.g, tack.id, body)
            self.assertEqual(doc.dumps(self.g), before)
        replacement = copy.deepcopy(BODY)
        replacement.position = (4., 5., 6.)
        tacks.set_body(self.g, tack.id, replacement)
        replacement.position = (0., 0., 0.)
        self.assertEqual(tacks.find(self.g, tack.id).body.position, (4., 5., 6.))
        np.testing.assert_allclose(tacks.place(BODY, np.eye(3)), BODY.weights)

    def test_edits_carry_ends_and_fit_keeps_thread_length_and_body_place(self):
        body = tacks.add(self.g, self.a.id, (-.1, -.1), body=BODY, length=.03)
        editing.scale_pieces(self.g, [self.a.id], (1.2, .8), (0, 0))
        np.testing.assert_allclose(tacks.ends(self.g, self.tack)[0][1].position, (.06, .04))
        np.testing.assert_allclose(tacks.ends(self.g, self.tack)[1][1].position, (-.1, .1))
        editing.scale_garment(self.g, 1.5)
        body = tacks.find(self.g, body.id)
        np.testing.assert_allclose(tacks.ends(self.g, body)[0][1].position, (-.18, -.12))
        self.assertEqual(body.body, BODY)
        self.assertEqual(body.length, .03)
        doc.validate(self.g)

    def test_cut_moves_ends_once_join_keeps_them_and_boundary_cut_drops_tack(self):
        cut = lines.add_line(self.g, self.a.id, [(self.a.outline[0].id, .5), (self.a.outline[2].id, .5)])
        ids = shaping.cut(self.g, cut)
        self.assertIn(tacks.ends(self.g, self.tack)[0][0].id, ids)
        self.assertEqual(sum(len(p.tack_points) for p in self.g.pieces), 2)
        shaping.join(self.g, self.g.seams[-1].id)
        doc.validate(self.g)
        a = tacks.ends(self.g, self.tack)[0][0]
        point = tacks.ends(self.g, self.tack)[0][1].position
        cut = lines.add_rectangle(self.g, a.id, (point[0], point[1] - .02), (point[0] + .04, point[1] + .02))
        shaping.cut(self.g, cut)
        self.assertEqual(self.g.tacks, [])
        self.assertTrue(all(not p.tack_points for p in self.g.pieces))
        doc.validate(self.g)

    def test_holes_and_piece_delete_drop_both_ends_and_preview_is_private(self):
        work = editing.copy_pieces(self.g, [self.a.id])
        editing.delete_pieces(work, [self.a.id])
        self.assertEqual(work.tacks, [])
        self.assertEqual(len(self.g.tacks), 1)
        hole = lines.add_rectangle(self.g, self.a.id, (.02, .02), (.09, .09))
        lines.set_hole(self.g, [hole], True)
        self.assertEqual(self.g.tacks, [])
        self.assertEqual(self.b.tack_points, [])
        with self.assertRaisesRegex(editing.EditError, 'outside its holes'):
            tacks.add(self.g, self.a.id, (.05, .05), body=BODY)
        doc.validate(self.g)

    def test_mirrors_and_symmetry_keep_independent_tacks_without_repeating_them(self):
        other = mirroring.mirror_copy(self.g, [self.a.id])[0]
        self.assertEqual(other.tack_points, [])
        self.assertEqual(len(self.g.tacks), 1)
        own = tacks.add(self.g, other.id, (.1, -.1), body=BODY)
        editing.scale_pieces(self.g, [self.a.id], (1.2, .8), (0, 0))
        np.testing.assert_allclose(tacks.ends(self.g, own)[0][1].position, (.12, -.08))
        self.assertTrue(all(point.id not in pair.match and point.id not in pair.match.values()
                            for p in self.g.pieces for point in p.tack_points for pair in self.g.pairs))
        symmetry.make_symmetric(self.g, self.b.id)
        self.assertEqual(len(self.g.tacks), 2)
        self.assertNotIn(self.tack.b, self.b.symmetry)
        doc.validate(self.g)

    def test_named_sizes_map_each_end_on_its_own_piece_and_share_length_and_deletion(self):
        sizes.from_percent(self.g, {'Large': 150})
        sizes.switch(self.g, 'Large')
        extra = tacks.add(self.g, self.a.id, (.12, .12), self.b.id, (-.15, .15), length=.02)
        base = sizes.at_size(self.g, 'Base')
        np.testing.assert_allclose([e.position for _, e in tacks.ends(base, tacks.find(base, extra.id))],
                                   ((.08, .08), (-.1, .1)))
        tacks.set_length(self.g, extra.id, .04)
        self.assertEqual(tacks.find(sizes.at_size(self.g, 'Base'), extra.id).length, .04)
        before = doc.dumps(self.g)
        with self.assertRaises(editing.EditError):
            tacks.add(self.g, self.a.id, (.001, .001), self.a.id, (.007, .001))
        self.assertEqual(doc.dumps(self.g), before)
        tacks.delete(self.g, [extra.id])
        for size in self.g.sizes:
            view = sizes.at_size(self.g, size.name)
            self.assertEqual(len(view.tacks), 1)
            self.assertEqual(sum(len(p.tack_points) for p in view.pieces), 2)
            doc.validate(view)

    def test_starter_merge_renews_tacks_and_end_references(self):
        body = tacks.add(self.g, self.a.id, (0, -.1), body=BODY)
        target = doc.loads(doc.dumps(self.g))
        starters.merge_garment(target, starters.prepare_for_save(self.g))
        self.assertEqual(len(target.tacks), 4)
        self.assertEqual(len({t.id for t in target.tacks}), 4)
        self.assertEqual(target.tacks[-1].body, body.body)
        doc.validate(target)


if __name__ == '__main__':
    unittest.main()
