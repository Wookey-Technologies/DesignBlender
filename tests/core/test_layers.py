# SPDX-License-Identifier: Apache-2.0
import copy
import json
import unittest

import numpy as np

from designblender.core import document as d, editing, elastic, lines, mirroring, shaping, symmetry
from designblender.export import sansar
from test_sansar_export import _make_two_piece_garment, _two_piece_mesh


def panel():
    g = d.new_garment('Layers and pressure')
    p = editing.add_rectangle(g, 'Panel', (-.2, -.2), (.2, .2))
    elastic.set_pieces(g, [p.id], layer=3, pressure=-250)
    return g, p


class LayerDocumentTest(unittest.TestCase):
    def test_v11_round_trip_and_old_documents_default_to_zero(self):
        g, _ = panel()
        self.assertEqual(json.loads(d.dumps(g))['schema_version'], d.SCHEMA_VERSION)
        self.assertEqual(d.loads(d.dumps(g)), g)
        data = json.loads(d.dumps(g))
        for version in (9, 10):
            old = copy.deepcopy(data)
            old['schema_version'] = version
            for field in ('layer', 'pressure'):
                del old['garment']['pieces'][0][field]
            p = d.loads(json.dumps(old)).pieces[0]
            self.assertEqual((p.layer, p.pressure), (0, 0))
        for field in ('layer', 'pressure'):
            bad = copy.deepcopy(data)
            del bad['garment']['pieces'][0][field]
            with self.assertRaisesRegex(d.DocumentError, 'missing or unknown fields'):
                d.loads(json.dumps(bad))

    def test_invalid_settings_are_refused_without_partial_linked_edits(self):
        g, p = panel()
        mirroring.mirror_copy(g, [p.id])
        before = d.dumps(g)
        for field, values in [('layer', (True, .5, -1001, 1001, '1')),
                              ('pressure', (True, float('nan'), float('inf'), -100001, 100001, '5'))]:
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(editing.EditError):
                        elastic.set_pieces(g, [p.id], **{field: value})
                    self.assertEqual(d.dumps(g), before)
                    broken = copy.deepcopy(g)
                    setattr(broken.pieces[0], field, value)
                    with self.assertRaises(d.DocumentError):
                        d.dumps(broken)
        elastic.set_pieces(g, [p.id], layer=-1000, pressure=100000)
        d.validate(g)

    def test_copy_mirror_linked_edit_unfold_and_resize_keep_both_settings(self):
        g, p = panel()
        q = editing.duplicate_pieces(g, [p.id], (.5, 0))[0]
        other = mirroring.mirror_copy(g, [p.id])[0]
        for piece in (q, other):
            self.assertEqual((piece.layer, piece.pressure), (3, -250))
        elastic.set_pieces(g, [other.id], layer=4, pressure=300)
        self.assertEqual((p.layer, p.pressure), (4, 300))
        symmetry.unfold(g, q.id, q.outline[3].id)
        editing.scale_garment(g, 1.2)
        self.assertEqual((q.layer, q.pressure), (3, -250))
        d.validate(g)

    def test_open_closed_cut_and_cutout_keep_both_settings(self):
        for operation in ('open', 'closed', 'cutout'):
            g, p = panel()
            if operation == 'open':
                lid = lines.add_line(g, p.id, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
            else:
                lid = lines.add_rectangle(g, p.id, (-.1, -.1), (.1, .1))
            if operation == 'cutout':
                lines.line_to_piece(g, lid)
            else:
                shaping.cut(g, lid)
            self.assertEqual(len(g.pieces), 2)
            for piece in g.pieces:
                self.assertEqual((piece.layer, piece.pressure), (3, -250))
            d.validate(g)

    def test_join_keeps_first_settings_and_reports_a_difference(self):
        for keep in (False, True):
            g, p = panel()
            lid = lines.add_line(g, p.id, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
            shaping.cut(g, lid)
            g.pieces[1].layer, g.pieces[1].pressure = 1, 50
            result = shaping.join(g, g.seams[-1].id, keep_line=keep)
            self.assertEqual((g.pieces[0].layer, g.pieces[0].pressure), (3, -250))
            self.assertTrue(any('layer and pressure' in m for m in result['messages']))
            d.validate(g)

    def test_export_warns_once_and_keeps_drape_and_rest(self):
        g = _make_two_piece_garment()
        mesh, positions = _two_piece_mesh(g)
        plain = sansar.prepare(g, mesh, positions)
        for p in g.pieces:
            p.layer, p.pressure = 2, 500
        result = sansar.prepare(g, mesh, positions)
        self.assertEqual(len(result.warnings), 1)
        self.assertIn('no layer or pressure settings', result.warnings[0])
        for name in ('positions', 'triangles', 'corner_rest', 'corner_uvs'):
            np.testing.assert_array_equal(getattr(result, name), getattr(plain, name))
        for p in g.pieces:
            p.state = 'off'
        self.assertFalse(sansar.prepare(g, mesh, positions).warnings)
