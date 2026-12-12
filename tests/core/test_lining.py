# SPDX-License-Identifier: Apache-2.0
import copy
import unittest

from designblender.core import (
    attachments, buttons, document as d, editing, elastic, graphics, hardware, layers,
    lines, mirroring, picking, pins, sewing, shaping, sizes, starters, stitches, trims,
)


def panel(g, name='Front'):
    return editing.add_rectangle(g, name, (-.2, -.2), (.2, .2))


class LiningTest(unittest.TestCase):
    def test_top_keeps_both_sets_of_side_and_shoulder_seams_and_joins_only_openings(self):
        g = starters.draft_sleeveless_top()
        before = copy.deepcopy(g)
        copies, neighbors = layers.add_layer(g, [p.id for p in g.pieces], outside=False)
        self.assertEqual(neighbors, [p.id for p in before.pieces])
        self.assertEqual(g.seams[:4], before.seams)
        self.assertEqual(g.pieces[:2], before.pieces)
        self.assertEqual([q.layer for q in copies], [-1, -1])
        self.assertTrue(all(q.symmetry for q in copies))
        self.assertLess(picking.garment_bounds(g, {q.id for q in copies})[1][1],
                        picking.garment_bounds(before)[0][1])
        ids = {a.id: b.id for p, q in zip(before.pieces, copies) for a, b in zip(p.outline, q.outline)}
        for original, duplicate in zip(before.seams, g.seams[4:8]):
            self.assertEqual(duplicate.a + duplicate.b,
                             [d.Span(ids[s.edge], s.start, s.end) for s in original.a + original.b])
        joins = g.seams[8:]
        self.assertEqual(len(joins), 10)
        self.assertEqual({s.a[0].edge for s in joins},
                         {p.outline[i].id for p in before.pieces for i in (0, 2, 4, 5, 7)})
        for seam in joins:
            self.assertEqual(seam.b, [d.Span(ids[seam.a[0].edge])])
        self.assertEqual(d.loads(d.dumps(g)), g)

    def test_partial_seam_to_other_piece_and_binding_leave_only_free_intervals(self):
        g = d.new_garment('Facing')
        p, q = panel(g), panel(g, 'Band')
        edge = p.outline[0].id
        sewing.add_seam(g, [d.Span(edge, .8, .2)], [d.Span(q.outline[0].id)])
        trims.add_trim(g, kind='binding', spans=[d.Span(edge, .9, 1.)])
        old = copy.deepcopy(g)
        (lining,), _ = layers.add_layer(g, [p.id], [edge], outside=False)
        self.assertEqual(g.seams[:1], old.seams)
        self.assertEqual(g.trims, old.trims)
        self.assertEqual([s.a[0] for s in g.seams[1:]], [d.Span(edge, 0., .2), d.Span(edge, .8, .9)])
        self.assertEqual([s.b[0] for s in g.seams[1:]],
                         [d.Span(lining.outline[0].id, 0., .2), d.Span(lining.outline[0].id, .8, .9)])
        d.validate(g)

    def test_mirror_pairs_darts_and_folds_follow_cloth_but_fittings_stay(self):
        g = d.new_garment('Mirrored fronts')
        p = panel(g)
        shaping.add_dart(g, p.outline[0].id, .5, .04, .08)
        lines.add_line(g, p.id, [(-.1, .03), (.1, .03)])
        p.lines[0].fold = d.Fold(.4, 'valley')
        q, = mirroring.mirror_copy(g, [p.id])
        buttons.add(g, p.id, (0, .1))
        buttons.add(g, p.id, (.1, .1), buttonhole=True)
        hardware.add(g, p.id, 'mesh-1', (-.1, .1))
        pins.add(g, p.id, (0, 0))
        graphics.add_graphic(g, p.id)
        edge = p.outline[-1].id
        stitches.add_stitch(g, [edge])
        attachments.add_attachment(g, [edge], 'waist')
        elastic.set_edges(g, [edge])
        zip_seam = sewing.add_seam(g, [d.Span(edge)], [d.Span(q.outline[-1].id)])
        sewing.set_zipper(g, [zip_seam.id], closed=.5)
        p.state = 'frozen'
        old = copy.deepcopy(g)
        (a, b), _ = layers.add_layer(g, [p.id, q.id], outside=True)
        self.assertEqual(g.pieces[:2], old.pieces)
        self.assertEqual((g.pairs[-1].a, g.pairs[-1].b), (a.id, b.id))
        for item in (a, b):
            self.assertEqual(item.lines[0].fold, p.lines[0].fold)
            self.assertEqual(item.state, 'active')
            self.assertFalse(item.pins + item.buttons + item.buttonholes + item.hardware + item.graphics)
            self.assertTrue(any(all(s.edge in {e.id for e in item.outline} for s in seam.a + seam.b)
                                for seam in g.seams))
        for field in ('attachments', 'stitches', 'elastics'):
            self.assertEqual(getattr(g, field), getattr(old, field))
        self.assertEqual([s for s in g.seams if s.zipper], [zip_seam])
        self.assertFalse(any(s.edge == a.outline[-1].id for seam in g.seams for s in seam.a + seam.b))
        d.validate(g)

    def test_sizes_and_repeated_layers_after_reload(self):
        g = d.new_garment('Graded panel')
        p = panel(g)
        p.layer, p.pressure = 4, -20.
        sizes.from_percent(g, {'Large': 115})
        layers.add_layer(g, [p.id], [p.outline[0].id], outside=True)
        g = d.loads(d.dumps(g))
        g.pieces[1].name = 'Wool'
        layers.add_layer(g, [p.id], [p.outline[1].id], outside=True)
        layers.add_layer(g, [p.id], [p.outline[2].id], outside=False)
        for size in g.sizes:
            view = sizes.at_size(g, size.name)
            self.assertEqual([p.layer for p in view.pieces], [4, 5, 6, 3])
            self.assertEqual([p.pressure for p in view.pieces], [-20., 20., 20., 20.])
            for q in view.pieces[1:]:
                self.assertEqual([q.points[e.start] for e in q.outline],
                                 [view.pieces[0].points[e.start] for e in view.pieces[0].outline])
        self.assertEqual(d.loads(d.dumps(g)), g)

    def test_layout_leaves_room_for_largest_size_and_existing_name(self):
        g = d.new_garment('Graded panel')
        p = editing.add_rectangle(g, 'Body', (-.3, -.3), (.3, .3))
        editing.add_rectangle(g, 'Body Lining', (.4, 0.), (.5, .1))
        sizes.from_percent(g, {'Large': 115})
        layers.add_layer(g, [p.id], outside=False)
        sizes.switch(g, 'Large')
        self.assertEqual(g.pieces[-1].name, 'Body Lining 2')
        self.assertAlmostEqual(picking.piece_bounds(g.pieces[0])[0][1]
                               - picking.piece_bounds(g.pieces[-1])[1][1], .05)

    def test_mixed_selection_joins_whole_front_and_only_one_back_edge(self):
        g = d.new_garment('Mixed')
        p, q = panel(g), panel(g, 'Back')
        copies, _ = layers.add_layer(g, [p.id, q.id], [q.outline[1].id], outside=False)
        self.assertEqual([s.b[0].edge for s in g.seams],
                         [e.id for e in copies[0].outline] + [copies[1].outline[1].id])

    def test_mixed_selection_refuses_an_unattached_bound_copy(self):
        g = d.new_garment('Mixed')
        p, q = panel(g), panel(g, 'Back')
        for edge in p.outline:
            trims.add_trim(g, kind='binding', spans=[d.Span(edge.id)])
        before = d.dumps(g)
        with self.assertRaises(editing.EditError):
            layers.add_layer(g, [p.id, q.id], [q.outline[1].id], outside=False)
        self.assertEqual(d.dumps(g), before)

    def test_disabled_join_does_not_attach_the_next_shell_to_hidden_cloth(self):
        g = d.new_garment('Panel')
        p = panel(g)
        (copy,), _ = layers.add_layer(g, [p.id], [p.outline[0].id], outside=True)
        g.seams[0].enabled = False
        copy.state = 'off'
        (outer,), neighbors = layers.add_layer(g, [p.id], [p.outline[1].id], outside=True)
        self.assertEqual(neighbors, [p.id])
        self.assertEqual(outer.layer, 1)

    def test_independent_cloth_keeps_its_number_when_a_panel_is_lined(self):
        g = d.new_garment('Panel')
        p, q = panel(g), panel(g, 'Belt')
        p.layer, q.layer = 4, 7
        layers.add_layer(g, [p.id], outside=False)
        self.assertEqual(layers.contact_layers(g, g.pieces), [4, 7, 4])
        self.assertEqual(layers.contact_layers(g, g.pieces[1:]), [7, 3])

    def test_invalid_or_occupied_edges_and_limits_leave_no_partial_copy(self):
        g = d.new_garment('Panel')
        p = panel(g)
        lines.add_line(g, p.id, [(-.1, .1), (.1, .1)])
        first = p.outline[0].id
        layers.add_layer(g, [p.id], [first], outside=True)
        for edges, level, outside in (([first], 0, True), ([p.lines[0].edges[0].id], 0, True),
                                     ([], 1000, True), ([], -1000, False)):
            p.layer = level
            before = d.dumps(g)
            with self.assertRaises(editing.EditError):
                layers.add_layer(g, [p.id], edges, outside=outside)
            self.assertEqual(d.dumps(g), before)
