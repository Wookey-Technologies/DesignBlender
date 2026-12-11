# SPDX-License-Identifier: Apache-2.0
import copy
import json
import unittest

from designblender.core import document as d, editing, elastic, lines, mirroring, shaping, symmetry


def panel():
    g = d.new_garment('Elastic')
    p = editing.add_rectangle(g, 'Panel', (-.2, -.2), (.2, .2))
    elastic.set_pieces(g, [p.id], shrink_warp=12, shrink_weft=-3, interfacing=d.Interfacing())
    return g, p


class ElasticDocumentTest(unittest.TestCase):
    def test_v10_round_trip_and_v9_migration(self):
        g, p = panel()
        elastic.set_edges(g, [p.outline[0].id])
        self.assertEqual(d.loads(d.dumps(g)), g)
        data = json.loads(d.dumps(g))
        data['schema_version'] = 9
        del data['garment']['elastics']
        for name in ('shrink_warp', 'shrink_weft', 'interfacing'):
            del data['garment']['pieces'][0][name]
        migrated = d.loads(json.dumps(data))
        self.assertEqual(migrated.elastics, [])
        self.assertEqual((migrated.pieces[0].shrink_warp, migrated.pieces[0].shrink_weft,
                          migrated.pieces[0].interfacing), (0, 0, None))
        data['schema_version'] = 10
        with self.assertRaisesRegex(d.DocumentError, 'missing or unknown fields'):
            d.loads(json.dumps(data))

    def test_checks_and_refused_edits_are_atomic(self):
        g, p = panel()
        mark = elastic.set_edges(g, [p.outline[0].id])
        before = d.dumps(g)
        for key, bad in [('relaxed', 0), ('relaxed', 100), ('strength', -1),
                         ('relaxed', True), ('strength', float('nan'))]:
            values = {'relaxed': 80, 'strength': 5, key: bad}
            with self.assertRaises(editing.EditError):
                elastic.set_edges(g, [p.outline[0].id], **values)
            self.assertEqual(d.dumps(g), before)
            broken = copy.deepcopy(g)
            setattr(broken.elastics[0], key, bad)
            with self.assertRaises(d.DocumentError):
                d.validate(broken)
        for values in ({'shrink_warp': 100}, {'shrink_weft': float('inf')},
                       {'shrink_warp': True}, {'interfacing': d.Interfacing(0, 1)},
                       {'interfacing': True}, {'interfacing': d.Interfacing(1, float('nan'))}):
            with self.assertRaises(editing.EditError):
                elastic.set_pieces(g, [p.id], **values)
            self.assertEqual(d.dumps(g), before)
        for spans in ([], [d.Span('edge-999')], [d.Span(p.outline[0].id, .4, .4)],
                      [d.Span(p.outline[0].id, -.1, 1)]):
            mark.spans = spans
            with self.assertRaises(d.DocumentError):
                d.validate(g)

    def test_copy_mirror_linked_change_and_remove(self):
        g, p = panel()
        elastic.set_edges(g, [p.outline[0].id], 70, 8)
        q = editing.duplicate_pieces(g, [p.id], (.5, 0))[0]
        self.assertEqual((q.shrink_warp, q.shrink_weft, q.interfacing), (12, -3, d.Interfacing()))
        self.assertEqual(g.elastics[-1].spans[0].edge, q.outline[0].id)
        other = mirroring.mirror_copy(g, [p.id])[0]
        elastic.set_pieces(g, [other.id], shrink_warp=7, interfacing=d.Interfacing(3, 20))
        self.assertEqual(p.shrink_warp, 7)
        self.assertEqual(p.interfacing, other.interfacing)
        elastic.set_edges(g, [p.outline[1].id], 75, 4)
        pair = next(pair for pair in g.pairs if pair.a == p.id)
        self.assertEqual({s.edge for s in g.elastics[-1].spans}, {p.outline[1].id, pair.match[p.outline[1].id]})
        elastic.remove(g, [other.outline[1].id])
        self.assertFalse(any(s.edge == p.outline[1].id for e in g.elastics for s in e.spans))
        d.validate(g)

    def test_split_scale_and_delete_keep_percentages(self):
        g, p = panel()
        mark = elastic.set_edges(g, [p.outline[0].id], 76, 3)
        mark.spans = [d.Span(p.outline[0].id, .2, .8)]
        editing.split_edge(g, p.outline[0].id, .5)
        self.assertEqual(len(mark.spans), 2)
        self.assertAlmostEqual(mark.spans[0].start, .4)
        self.assertAlmostEqual(mark.spans[1].end, .6)
        before = copy.deepcopy(g)
        editing.scale_garment(g, 1.7)
        self.assertEqual(g.elastics, before.elastics)
        self.assertEqual((p.shrink_warp, p.shrink_weft, p.interfacing), (12, -3, d.Interfacing()))
        editing.delete_pieces(g, [p.id])
        self.assertEqual(g.elastics, [])

    def test_cut_join_and_both_joined_elastics(self):
        g, p = panel()
        lid = lines.add_line(g, p.id, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
        line = p.lines[-1]
        elastic.set_edges(g, [line.edges[0].id], 71, 4)
        ids = shaping.cut(g, lid)
        self.assertEqual(len(ids), 2)
        for q in g.pieces:
            self.assertEqual((q.shrink_warp, q.shrink_weft, q.interfacing), (12, -3, d.Interfacing()))
        seam = g.seams[-1]
        self.assertEqual(g.elastics[0].spans[0].edge, seam.a[0].edge)
        elastic.set_edges(g, [seam.b[0].edge], 65, 2)
        result = shaping.join(g, seam.id, keep_line=True)
        self.assertEqual(len(g.pieces), 1)
        self.assertEqual(len(g.elastics), 2)
        self.assertEqual(g.elastics[0].spans[0].edge, g.elastics[1].spans[0].edge)
        self.assertEqual({(e.relaxed, e.strength) for e in g.elastics}, {(71, 4), (65, 2)})
        d.validate(g)
        lid = g.pieces[0].lines[-1].id
        editing.delete_line(g, lid)
        self.assertEqual(g.elastics, [])

    def test_closed_cut_and_line_to_piece(self):
        for operation in ('copy', 'cut'):
            g, p = panel()
            lid = lines.add_rectangle(g, p.id, (-.1, -.1), (.1, .1))
            elastic.set_edges(g, [e.id for e in p.lines[0].edges])
            if operation == 'copy':
                pid = lines.line_to_piece(g, lid)
                self.assertEqual(len(g.elastics), 2)
            else:
                pid = shaping.cut(g, lid)[1]
                self.assertEqual(len(g.elastics), 1)
            q = g.piece(pid)
            self.assertEqual((q.shrink_warp, q.shrink_weft, q.interfacing), (12, -3, d.Interfacing()))
            d.validate(g)

    def test_edit_keeps_other_fields_partial_spans_and_independent_elastic_layers(self):
        g, p = panel()
        first = elastic.set_edges(g, [p.outline[0].id, p.outline[1].id], 70, 3)
        second = d.Elastic(g.new_id('elastic'), [d.Span(p.outline[0].id, .2, .8)], 80, 5)
        g.elastics.append(second)
        elastic.set_values(g, [p.outline[0].id], strength=6)
        self.assertEqual(first.strength, 3)
        self.assertEqual(first.spans, [d.Span(p.outline[1].id)])
        selected = [item for item in g.elastics if any(s.edge == p.outline[0].id for s in item.spans)]
        self.assertEqual({item.relaxed for item in selected}, {70, 80})
        self.assertEqual({item.strength for item in selected}, {6})
        self.assertEqual(second.spans, [d.Span(p.outline[0].id, .2, .8)])
        before = d.dumps(g)
        with self.assertRaises(editing.EditError):
            elastic.set_values(g, [p.outline[0].id], relaxed=100)
        self.assertEqual(d.dumps(g), before)

    def test_join_reports_removed_elastic_and_different_piece_treatments(self):
        g, p = panel()
        lid = lines.add_line(g, p.id, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
        elastic.set_edges(g, [p.lines[0].edges[0].id])
        shaping.cut(g, lid)
        self.assertIsNot(g.pieces[0].interfacing, g.pieces[1].interfacing)
        g.pieces[1].shrink_warp = 4
        result = shaping.join(g, g.seams[-1].id)
        self.assertTrue(any('Removed elastic' in message for message in result['messages']))
        self.assertTrue(any('shrinkage and interfacing' in message for message in result['messages']))
        self.assertEqual(g.elastics, [])
        self.assertEqual(g.pieces[0].shrink_warp, 12)

    def test_unfold_and_symmetric_edge_edit(self):
        g, p = panel()
        elastic.set_edges(g, [p.outline[0].id], 79, 2)
        symmetry.unfold(g, p.id, p.outline[3].id)
        self.assertEqual(len(g.elastics[0].spans), 2)
        eid = p.outline[0].id
        elastic.set_edges(g, [eid], 77, 6)
        self.assertEqual({s.edge for s in g.elastics[-1].spans}, {eid, p.symmetry[eid]})
        d.validate(g)
