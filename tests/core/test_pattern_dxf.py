# SPDX-License-Identifier: Apache-2.0
import math
import time
import unittest

import numpy as np

from designblender.core import document, pattern_dxf as dxf
from designblender.core.pattern_files import PatternError
from test_pattern_files import dxf as file, lw, marked_garment

_RECT = [(0, 0), (100, 0), (100, 200), (0, 200)]


def block(name, entities, base=(0, 0)):
    return f'0\nBLOCK\n2\n{name}\n10\n{base[0]}\n20\n{base[1]}\n' + entities + '0\nENDBLK\n'


def insert(name, x=0, y=0, sx=1, sy=1, angle=0):
    return f'0\nINSERT\n2\n{name}\n10\n{x}\n20\n{y}\n41\n{sx}\n42\n{sy}\n50\n{angle}\n'


def bounds(p):
    return np.ptp(list(p.points.values()), axis=0)


class DXFTest(unittest.TestCase):
    def test_r12_layout_and_layer_constants(self):
        text = dxf.dumps(marked_garment())
        self.assertTrue(text.isascii())
        self.assertIn('AC1009', text)
        self.assertEqual(text.count('\nBLOCK\n'), 2)
        self.assertEqual(text.count('\nINSERT\n'), 2)
        self.assertIn('Units: METRIC', text)
        self.assertIn('Quantity: 1', text)
        self.assertEqual(dxf._LAYERS, ('1', '2', '3', '4', '6', '7', '8', '11', '14', '15'))
        self.assertNotIn('8\n14\n', text)

    def test_plain_polylines_and_contained_lines(self):
        inner = [(20, 20), (40, 20), (40, 40), (20, 40)]
        r = dxf.loads(file(lw(_RECT) + lw(inner)))
        self.assertEqual(len(r.pieces), 1)
        self.assertEqual(len(r.pieces[0].lines), 1)
        self.assertFalse(r.pieces[0].lines[0].hole)
        text = '0\nPOLYLINE\n70\n1\n' + ''.join(f'0\nVERTEX\n10\n{x}\n20\n{y}\n' for x, y in _RECT) + '0\nSEQEND\n'
        np.testing.assert_allclose(bounds(dxf.loads(file(text)).pieces[0]), [.1, .2])

    def test_polyline_bulges_both_dialects(self):
        for text in ['0\nLWPOLYLINE\n90\n2\n70\n1\n10\n0\n20\n0\n42\n1\n10\n100\n20\n0\n42\n1\n',
                     '0\nPOLYLINE\n70\n1\n0\nVERTEX\n10\n0\n20\n0\n42\n1\n0\nVERTEX\n10\n100\n20\n0\n42\n1\n0\nSEQEND\n']:
            p = dxf.loads(file(text)).pieces[0]
            self.assertTrue(any(e.start_handle is not None for e in p.outline))
            np.testing.assert_allclose(bounds(p), [.1, .1], atol=1e-8)

    def test_line_arc_chains_are_joined_in_either_direction(self):
        text = '0\nARC\n10\n0\n20\n0\n40\n100\n50\n0\n51\n180\n0\nLINE\n10\n100\n20\n0\n11\n-100\n21\n0\n'
        p = dxf.loads(file(text)).pieces[0]
        self.assertTrue(any(e.start_handle for e in p.outline))
        np.testing.assert_allclose(bounds(p), [.2, .1])

    def test_circle_ellipse_spline(self):
        for entity, expected in [
            ('0\nCIRCLE\n10\n50\n20\n60\n40\n20\n', [.04, .04]),
            ('0\nELLIPSE\n10\n0\n20\n0\n11\n100\n21\n0\n40\n.5\n41\n0\n42\n6.283185307179586\n', [.2, .1]),
        ]:
            np.testing.assert_allclose(bounds(dxf.loads(file(entity)).pieces[0]), expected, atol=1e-8)
        # A clamped cubic B-spline, closed by a straight segment.
        spline = '0\nSPLINE\n70\n0\n71\n3\n72\n8\n73\n4\n' + '40\n0\n' * 4 + '40\n1\n' * 4
        spline += '10\n0\n20\n0\n10\n0\n20\n100\n10\n100\n20\n100\n10\n100\n20\n0\n'
        p = dxf.loads(file(spline + '0\nLINE\n10\n100\n20\n0\n11\n0\n21\n0\n')).pieces[0]
        self.assertTrue(any(e.start_handle for e in p.outline))

    def test_rational_and_multiple_span_splines(self):
        from designblender.core import editing, curves
        from designblender.core.pattern_files import samples
        rational = '0\nSPLINE\n71\n2\n72\n6\n73\n3\n' + '40\n0\n' * 3 + '40\n1\n' * 3
        rational += f'41\n1\n41\n{math.sqrt(.5)}\n41\n1\n10\n100\n20\n0\n10\n100\n20\n100\n10\n0\n20\n100\n'
        closing = '0\nLINE\n10\n0\n20\n100\n11\n0\n21\n0\n0\nLINE\n10\n0\n20\n0\n11\n100\n21\n0\n'
        p = dxf.loads(file(rational + closing)).pieces[0]
        curved = [editing.edge_curve(p, e) for e in p.outline if e.start_handle is not None]
        pts = np.vstack([samples([c]) for c in curved])
        self.assertLess(np.abs(np.linalg.norm(pts, axis=1) - .1).max(), .0001)
        multi = '0\nSPLINE\n71\n3\n' + '40\n0\n' * 4 + '40\n.5\n' * 3 + '40\n1\n' * 4
        pts = [(0, 0), (0, 100), (50, 100), (50, 50), (50, 0), (100, 0), (100, 100)]
        multi += ''.join(f'10\n{x}\n20\n{y}\n' for x, y in pts)
        multi += '0\nLINE\n10\n100\n20\n100\n11\n150\n21\n100\n0\nLINE\n10\n150\n20\n100\n11\n150\n21\n-50\n0\nLINE\n10\n150\n20\n-50\n11\n0\n21\n-50\n0\nLINE\n10\n0\n20\n-50\n11\n0\n21\n0\n'
        self.assertEqual(len(dxf.loads(file(multi)).pieces), 1)

    def test_periodic_splines_with_implicit_or_repeated_controls(self):
        for repeated in (False, True):
            pts = [(0, 0), (100, 0), (100, 100), (0, 100)]
            if repeated:
                pts += pts[:2]
            spline = '0\nSPLINE\n70\n3\n71\n2\n' + ''.join(f'40\n{k}\n' for k in range(len(pts) + 3))
            spline += ''.join(f'10\n{x}\n20\n{y}\n' for x, y in pts)
            p = dxf.loads(file(spline)).pieces[0]
            from designblender.core import curves, editing
            boxes = [curves.bounds(editing.edge_curve(p, e)) for e in p.outline]
            extent = np.max([b[1] for b in boxes], axis=0) - np.min([b[0] for b in boxes], axis=0)
            np.testing.assert_allclose(extent, [.1, .1], atol=.0001)
            self.assertEqual(len(p.outline), 4)

    def test_units_text_then_insunits_then_dialog(self):
        for header, extra, fallback, expected in [('', '', .01, [1, 2]),
                ('9\n$INSUNITS\n70\n1\n', '', .001, [2.54, 5.08]),
                ('9\n$INSUNITS\n70\n1\n', '0\nTEXT\n1\nUnits: METRIC\n', .01, [.1, .2]),
                ('9\n$INSUNITS\n70\n4\n', '0\nTEXT\n1\nUnits: ENGLISH\n', .01, [2.54, 5.08])]:
            p = dxf.loads(file(lw(_RECT) + extra, header=header), unit=fallback).pieces[0]
            np.testing.assert_allclose(bounds(p), expected)

    def test_position_rotation_scale_mirror_base_and_nested_inserts(self):
        blocks = block('Piece', lw(_RECT), (10, 20))
        p = dxf.loads(file(insert('Piece', 300, 400, -2, .5, 90), blocks)).pieces[0]
        np.testing.assert_allclose(bounds(p), [.1, .2], atol=1e-10)
        points = np.array(list(p.points.values()))
        np.testing.assert_allclose(points.min(axis=0), [.21, .22])
        nested = blocks + block('Outer', insert('Piece', 10, 20))
        p = dxf.loads(file(insert('Outer', angle=90), nested)).pieces[0]
        np.testing.assert_allclose(bounds(p), [.2, .1], atol=1e-10)

    def test_nested_insert_chains_keep_parent_annotations_and_marks(self):
        top = '0\nLINE\n10\n0\n20\n200\n11\n100\n21\n200\n'
        right = '0\nLINE\n10\n100\n20\n200\n11\n100\n21\n0\n'
        rest = '0\nLINE\n10\n100\n20\n0\n11\n0\n21\n0\n0\nLINE\n10\n0\n20\n0\n11\n0\n21\n200\n'
        blocks = block('Top', top) + block('Right', right) + block('Whole', insert('Top') + insert('Right') + rest + '0\nTEXT\n1\nPiece Name: Nested front\n')
        r = dxf.loads(file(insert('Whole', angle=30), blocks))
        self.assertEqual(r.pieces[0].name, 'Nested front')
        self.assertEqual(len(r.pieces[0].outline), 4)

    def test_sew_line_overrides_boundary_and_cutout_notch_grain(self):
        text = lw([(0, 0), (120, 0), (120, 220), (0, 220)], '1') + lw(_RECT, '14')
        text += lw([(20, 20), (40, 20), (40, 40), (20, 40)], '11')
        text += '0\nPOINT\n8\n4\n10\n50\n20\n0\n0\nLINE\n8\n7\n10\n50\n20\n50\n11\n50\n21\n150\n'
        r = dxf.loads(file(text))
        self.assertFalse(r.warnings, r.message())
        self.assertEqual([round(e.seam_allowance, 6) for e in r.pieces[0].outline], [0, .02, .02, 0])
        np.testing.assert_allclose(bounds(r.pieces[0]), [.1, .2])
        self.assertTrue(r.pieces[0].lines[0].hole)
        self.assertEqual(len(r.pieces[0].notches), 1)
        self.assertAlmostEqual(r.pieces[0].grain, 0)

    def test_marks_are_assigned_to_their_piece_in_plain_drawings(self):
        text = lw(_RECT, '1') + lw([(300, 0), (400, 0), (400, 200), (300, 200)], '1')
        text += '0\nPOINT\n8\n4\n10\n50\n20\n0\n0\nLINE\n8\n7\n10\n330\n20\n100\n11\n370\n21\n100\n'
        r = dxf.loads(file(text))
        self.assertEqual(len(r.pieces), 2)
        self.assertEqual([len(p.notches) for p in r.pieces], [1, 0])
        self.assertAlmostEqual(r.pieces[0].grain, 0)
        self.assertAlmostEqual(r.pieces[1].grain, -math.pi/2)

    def test_only_a_mirror_line_unfolds(self):
        fold = '0\nLINE\n8\n6\n10\n0\n20\n0\n11\n0\n21\n200\n'
        r = dxf.loads(file(lw(_RECT, '1') + fold))
        self.assertIn('unfolded', r.message())
        np.testing.assert_allclose(bounds(r.pieces[0]), [.2, .2])
        self.assertIsNone(r.pieces[0].symmetry)
        r = dxf.loads(file(insert('Half', 300, 400, -1, 1, 90), block('Half', lw(_RECT, '1') + fold)))
        np.testing.assert_allclose(bounds(r.pieces[0]), [.2, .2])
        # A sleeve cut twice stays one sleeve.
        r = dxf.loads(file(lw(_RECT, '1') + '0\nTEXT\n1\nQuantity: 2\n'))
        np.testing.assert_allclose(bounds(r.pieces[0]), [.1, .2])
        self.assertIn('asks for 2 of this piece', r.message())

    def test_notches_on_the_cutting_line_move_to_the_sew_line(self):
        cut = lw([(-10, -10), (110, -10), (110, 210), (-10, 210)], '1')
        def tick(x, y, x2, y2):
            return f'0\nLINE\n8\n4\n10\n{x}\n20\n{y}\n11\n{x2}\n21\n{y2}\n'
        r = dxf.loads(file(cut + lw(_RECT, '14') + tick(25, -10, 25, -5) + tick(110, 50, 105, 50)))
        p = r.pieces[0]
        self.assertEqual([round(n.position, 6) for n in p.notches], [.25, .25])
        # Without a sew line, a notch far from every edge is left out, not the piece.
        r = dxf.loads(file(lw(_RECT, '1') + tick(50, 60, 50, 65) + tick(25, 5, 25, 0)))
        self.assertEqual([round(n.position, 6) for n in r.pieces[0].notches], [.25])
        self.assertIn('left out 1 notch ', r.message())

    def test_wrong_huge_truncated_cyclic_and_unsupported(self):
        bad = ['0\nSECTION\n', file(lw(_RECT)).replace('0\nEOF\n', ''),
               file('0\nPOLYLINE\n0\nVERTEX\n10\n0\n20\n0\n'), file(insert('Missing')),
               file(insert('A'), block('A', insert('A'))), file(lw(_RECT).replace('100\n', 'nan\n')),
               file(insert('A', sx=0), block('A', lw(_RECT))), file(lw(_RECT).replace('90\n4', '90\n999999999')),
               file('0\nCIRCLE\n40\n-1\n'), file('0\nSPLINE\n71\n3\n'),
               file(lw([(0, 0), (1e9, 0), (1e9, 1e9), (0, 1e9)]))]
        for text in bad:
            with self.subTest(text=text[:100]):
                with self.assertRaises(PatternError):
                    dxf.loads(text)
        r = dxf.loads(file(lw(_RECT) + '0\nHATCH\n8\n0\n'))
        self.assertEqual(r.skipped, 1)
        chain = ''.join(block(f'B{i}', insert(f'B{i+1}')) for i in range(9)) + block('B9', lw(_RECT))
        with self.assertRaises(PatternError):
            dxf.loads(file(insert('B0'), chain))

    def test_nested_empty_insert_arrays_are_bounded(self):
        array = '0\nINSERT\n2\nEmpty\n70\n1000\n'
        blocks = block('Outer', array) + block('Empty', '')
        with self.assertRaisesRegex(PatternError, 'too many INSERT instances'):
            dxf.loads(file('0\nINSERT\n2\nOuter\n70\n1000\n', blocks))

    def test_oversized_drawing_is_refused_quickly(self):
        circles = ''.join(f'0\nCIRCLE\n10\n0\n20\n0\n40\n{i + 1}\n' for i in range(1000))
        start = time.perf_counter()
        with self.assertRaisesRegex(PatternError, 'too many geometry samples'):
            dxf.loads(file(circles))
        self.assertLess(time.perf_counter() - start, 10)

    def test_named_rejections_keep_the_good_piece(self):
        blocks = block('Tiny', lw([(0, 0), (.001, 0), (.001, .001), (0, .001)])) + block('Crossed', lw([(0, 0), (100, 100), (0, 100), (100, 0)])) + block('Good', lw(_RECT))
        r = dxf.loads(file(insert('Tiny') + insert('Crossed') + insert('Good'), blocks))
        self.assertEqual([p.name for p in r.pieces], ['Good'])
        self.assertIn('Tiny', r.message())
        self.assertIn('Crossed', r.message())
