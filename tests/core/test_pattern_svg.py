# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import editing, pattern_svg as svg
from designblender.core.pattern_files import PatternError


def file(body, attrs='width="100mm" height="100mm" viewBox="0 0 100 100"'):
    return f'<svg xmlns="http://www.w3.org/2000/svg" {attrs}>{body}</svg>'


def box(piece):
    coords = np.array(list(piece.points.values()))
    return np.ptp(coords, axis=0)


class SVGTest(unittest.TestCase):
    def test_all_path_commands_absolute_and_relative(self):
        paths = [
            'M0 0 L20 0 H30 V10 C30 12 28 15 25 15 S20 18 20 20 Q15 25 10 20 T0 20 A10 10 0 0 1 0 0 Z',
            'm0 0 l20 0 h10 v10 c0 2 -2 5 -5 5 s-5 3 -5 5 q-5 5 -10 0 t-10 0 a10 10 0 0 1 0 -20 z',
            'M0 0 100 0 100 100 0 100z',
        ]
        for path in paths:
            with self.subTest(path=path):
                parsed = svg._path(path)
                self.assertTrue(parsed[0].closed)
                self.assertGreater(len(parsed[0].curves), 3)
                self.assertEqual(len(svg.loads(file(f'<path d="{path}"/>')).pieces), 1)
        for command in ('M', 'm', 'L', 'l', 'H', 'h', 'V', 'v', 'C', 'c', 'S', 's', 'Q', 'q', 'T', 't', 'A', 'a'):
            with self.subTest(command=command):
                with self.assertRaises(PatternError):
                    svg._path('M0 0 ' + command)

    def test_shapes_and_nested_transforms(self):
        bodies = ['<rect width="40" height="50"/>',
                  '<rect width="40" height="50" rx="3" ry="5"/>',
                  '<circle cx="20" cy="20" r="10"/>',
                  '<ellipse cx="20" cy="20" rx="10" ry="15"/>',
                  '<polygon points="0,0 40,0 40,50 0,50"/>',
                  '<polyline points="0,0 40,0 40,50 0,50 0,0"/>']
        for body in bodies:
            with self.subTest(body=body):
                r = svg.loads(file('<g transform="translate(10 15)"><g transform="rotate(90) scale(-1 2)">' + body + '</g></g>'))
                self.assertEqual(len(r.pieces), 1)
        r = svg.loads(file('<rect width="90" height="90"/><line x1="10" y1="20" x2="30" y2="40"/>'))
        self.assertEqual(len(r.pieces[0].lines), 1)
        m = svg._matrix('matrix(1 0 0 1 10 20) skewX(45) skewY(0)')
        np.testing.assert_allclose(m @ [1, 2, 1], [13, 22, 1])

    def test_compound_fill_rules_and_containment(self):
        outer = 'M0 0H100V100H0Z'
        same = 'M20 20H40V40H20Z'
        reverse = 'M20 20V40H40V20Z'
        for rule, inner, hole in [('evenodd', same, True), ('nonzero', reverse, True), ('nonzero', same, False)]:
            with self.subTest(rule=rule, hole=hole):
                p = svg.loads(file(f'<path fill-rule="{rule}" d="{outer} {inner}"/>')).pieces[0]
                self.assertEqual(len(p.lines), 1)
                self.assertEqual(p.lines[0].hole, hole)
        p = svg.loads(file('<rect width="100" height="100"/><circle cx="50" cy="50" r="10"/>')).pieces[0]
        self.assertFalse(p.lines[0].hole)

    def test_units_viewbox_and_custom_pixels(self):
        for unit, factor in [('mm', .001), ('cm', .01), ('in', .0254), ('px', .0254/96), ('pt', .0254/72), ('pc', .0254/6), ('', .0254/96)]:
            with self.subTest(unit=unit):
                p = svg.loads(file('<rect width="10" height="20"/>', f'width="10{unit}" height="20{unit}" viewBox="0 0 10 20"')).pieces[0]
                np.testing.assert_allclose(box(p), [10 * factor, 20 * factor])
        p = svg.loads(file('<rect width="10" height="20"/>', ''), pixel_size=.001).pieces[0]
        np.testing.assert_allclose(box(p), [.01, .02])
        p = svg.loads(file('<rect x="5" y="10" width="10" height="20"/>', 'width="40mm" height="20mm" viewBox="5 10 10 20" preserveAspectRatio="none"')).pieces[0]
        np.testing.assert_allclose(box(p), [.04, .02])
        p = svg.loads(file('<rect width="10" height="20"/>', 'width="40mm" height="20mm" viewBox="0 0 10 20"')).pieces[0]
        np.testing.assert_allclose(box(p), [.01, .02])

    def test_compact_arc_flags_nested_svg_and_compound_islands(self):
        compact = svg._path('M0 0 A10 10 0 0110 10 L0 10Z')
        self.assertTrue(compact[0].closed)
        p = svg.loads(file('<svg x="10" y="20" width="40" height="60" viewBox="0 0 20 30"><rect width="20" height="30"/></svg>')).pieces[0]
        np.testing.assert_allclose(box(p), [.04, .06])
        outer = 'M0 0H100V100H0Z'
        hole = 'M20 20H80V80H20Z'
        island = 'M40 40H60V60H40Z'
        r = svg.loads(file(f'<path fill-rule="evenodd" d="{outer} {hole} {island}"/>'))
        self.assertEqual(len(r.pieces), 2)
        self.assertTrue(r.pieces[0].lines[0].hole)
        self.assertFalse(r.pieces[1].lines)
        # Winding two then one stays filled; only winding zero is a hole.
        inside = 'M30 30V70H70V30Z'
        r = svg.loads(file(f'<path d="{outer} {hole} {inside}"/>'))
        self.assertTrue(all(not line.hole for line in r.pieces[0].lines))

    def test_reject_bad_and_hostile_documents(self):
        for text in ['<!DOCTYPE svg [<!ENTITY x "x">]><svg/>', '<!DOCTYPE svg SYSTEM "file:///etc/passwd"><svg/>', '<svg>', '<html/>',
                     file('<path d="M0 0 Lnan 1Z"/>'), file('<path d="M0 0A1 1 0 2 0 20 20Z"/>'),
                     file('<rect width="10" height="10" transform="scale(1e99)"/>'),
                     file('<g>' * 34 + '<rect width="10" height="10"/>' + '</g>' * 34),
                     file('<rect width="-10" height="10"/>'), file('<circle r="0"/>'),
                     file('<rect width="10" height="10"/>', 'viewBox="0 0 0 20"'),
                     file('<g data-pattern-piece="1"><path data-kind="boundary" d="M0 0L10 0L0 10Z"/><path data-kind="notch" data-path="0" data-edge="999" data-position=".5" d="M0 0L1 1"/></g>')]:
            with self.subTest(text=text[:100]):
                with self.assertRaises(PatternError):
                    svg.loads(text)

    def test_ignored_content_is_not_executed_or_followed(self):
        text = file('<script>throw Error()</script><image href="file:///etc/passwd"/><text>Ignore</text><a href="x"><rect width="10" height="10"/></a><use href="#x"/><rect width="20" height="30"/>')
        r = svg.loads(text)
        self.assertEqual(len(r.pieces), 1)
        self.assertEqual(r.skipped, 1)

    def test_bad_outlines_are_named_and_other_pieces_import(self):
        r = svg.loads(file('<path id="Crossed" d="M0 0L10 10L0 10L10 0Z"/><rect id="Tiny" x="20" width=".001" height=".001"/><rect id="Good" x="40" width="30" height="30"/>'))
        self.assertEqual([p.name for p in r.pieces], ['Good'])
        self.assertIn('Crossed', ' '.join(r.warnings))
        self.assertIn('Tiny', ' '.join(r.warnings))
