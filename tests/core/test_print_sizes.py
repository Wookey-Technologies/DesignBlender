# SPDX-License-Identifier: Apache-2.0
import unittest
import copy
from unittest import mock
import xml.etree.ElementTree as ET

import numpy as np

from designblender.core import (buttons, curves, document, editing, fabric_layout, lines, pdf,
                               print_pattern, print_sizes, seam_allowance, shaping, sizes,
                               starters, symmetry)


def panel(count=2, small=False):
    g = document.new_garment('Named sizes')
    p = editing.add_rectangle(g, 'Panel', (0, 0), (.08, .08) if small else (.3, .4))
    sizes.rename(g, g.base_size, 'M')
    for name in ('S', 'L', 'XL', 'XXL')[:count-1]:
        sizes.add(g, name)
    return g, p.id


class PrintSizesTest(unittest.TestCase):
    def test_one_size_is_byte_identical_and_five_styles_have_a_key(self):
        g, _ = panel(1, small=True)
        for page, unit in (('A4', 'CM'), ('LETTER', 'IN'), ('ROLL', 'IN')):
            before, plan = print_pattern.export_pattern_pdf(g, page_size=page, unit=unit)
            after, other = print_pattern.export_pattern_pdf(g, page_size=page, unit=unit, all_sizes=True)
            self.assertEqual(before, after)
            self.assertEqual(plan.page_count, other.page_count)
        g, _ = panel(5)
        before = document.dumps(g)
        data, plan = print_pattern.export_pattern_pdf(g, all_sizes=True, compress=False)
        info = pdf.validate_pdf(data)
        self.assertEqual(info['page_count'], plan.page_count)
        self.assertEqual(len(plan.sheet_pieces), 1)
        self.assertEqual(plan.size_names, ['M', 'S', 'L', 'XL', 'XXL'])
        self.assertEqual(len(set(print_sizes._style(i) for i in range(5))), 5)
        for name in plan.size_names:
            self.assertIn(name, info['streams'][0])
        self.assertIn('Sewing lines', info['streams'][0])
        self.assertIn('omitted', info['streams'][0])
        self.assertIn('M / S / L / XL / XXL', '\n'.join(info['streams'][1:]))
        self.assertEqual(document.dumps(g), before)

    def test_irregular_edits_true_scale_fold_alignment_and_every_tile(self):
        for kind in ('tshirt', 'trousers'):
            g = starters.draft(kind)
            sizes.rename(g, g.base_size, 'M')
            sizes.from_percent(g, {'S': 94, 'L': 109})
            p = g.pieces[0]
            sizes.set_changes(g, [p.outline[0].start], .007, -.013, name='L')
            sizes.switch(g, 'S')
            before = document.dumps(g)
            for page, unit in (('A4', 'CM'), ('LETTER', 'IN'), ('A0', 'CM'), ('ROLL', 'IN')):
                with self.subTest(kind=kind, page=page):
                    data, plan = print_pattern.export_pattern_pdf(g, all_sizes=True, on_fold=True,
                                                                  page_size=page, unit=unit, compress=False)
                    info = pdf.validate_pdf(data)
                    self.assertEqual(info['page_count'], plan.page_count)
                    key_paper = print_pattern.PAGE_SIZES['LETTER' if page == 'LETTER' else 'A4']
                    np.testing.assert_allclose(info['media_boxes'][0][2:], np.array(key_paper)*pdf.PT_PER_METER, atol=.001)
                    test_side = (4*pdf.PT_PER_INCH if unit == 'IN' else .1*pdf.PT_PER_METER)
                    self.assertIn(f'{pdf.fmt(test_side)} {pdf.fmt(test_side)} re', info['streams'][0])
                    for placed in plan.sheet_pieces:
                        for name, mark in placed.markings.nested:
                            independent = print_pattern.prepare_printable_pieces(sizes.at_size(g, name), on_fold=True)
                            expected = next(m for m in independent if m.piece_id == mark.piece_id)
                            for drawn, curve in zip(mark.cut_curves, expected.cut_curves, strict=True):
                                np.testing.assert_array_equal(drawn, curve)
                            fine = [curves.flatten(c, print_sizes.LINE_TOLERANCE)[:-1] for c in expected.cut_curves]
                            np.testing.assert_array_equal(mark.cut_polygon[:-1], np.vstack(fine))
                            if mark.on_fold:
                                self.assertAlmostEqual(mark.fold_bracket[0][0], 0)
                                self.assertAlmostEqual(mark.fold_bracket[1][0], 0)
                            lo, hi = placed.world_box()
                            world = placed.transform_points(mark.cut_polygon)
                            self.assertTrue(np.all(world >= lo-1e-9) and np.all(world <= hi+1e-9))
                    for index, stream in enumerate(info['streams'][plan.key_pages+1:], plan.key_pages+2):
                        self.assertIn(f'Page {index} / {plan.page_count}', stream)
                    self.assertEqual(document.dumps(g), before)

    def test_nested_curves_stay_close_to_the_drawn_outline(self):
        g = starters.draft('tshirt')
        sizes.from_percent(g, {'Large': 110})
        for fold in (False, True):
            for mark in print_sizes._prepare(g, None, fold, None):
                for _, variant in mark.nested:
                    np.testing.assert_array_equal(variant.cut_polygon[0], variant.cut_polygon[-1])
                    a, b = variant.cut_polygon[:-1], variant.cut_polygon[1:]
                    exact = np.vstack([curves.evaluate(c, np.linspace(0, 1, 40)) for c in variant.cut_curves])
                    t = np.einsum('ijk,jk->ij', exact[:, None]-a, b-a) / np.sum((b-a)**2, axis=1)
                    nearest = a + np.clip(t, 0, 1)[..., None]*(b-a)
                    gap = np.linalg.norm(exact[:, None]-nearest, axis=2).min(axis=1)
                    self.assertLess(gap.max(), print_sizes.LINE_TOLERANCE)

    def test_shared_partial_edges_preserve_exact_geometry_and_markings(self):
        g, pid = panel()
        p = g.piece(pid)
        # Only the right side moves; the left and parts of the top and bottom coincide.
        right = [point for point, xy in p.points.items() if xy[0] > 0]
        sizes.set_changes(g, right, .037, 0, name='S')
        marks = print_sizes._prepare(g, None, False, None)[0]
        runs = print_sizes._runs(marks.nested)
        self.assertTrue(any(len(members) == 2 for members, _ in runs))
        self.assertTrue(any(members == (0,) for members, _ in runs))
        self.assertTrue(any(members == (1,) for members, _ in runs))
        for index, (_, variant) in enumerate(marks.nested):
            length = sum(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                         for members, points in runs if index in members)
            self.assertAlmostEqual(length, np.linalg.norm(np.diff(variant.cut_polygon, axis=0), axis=1).sum())
        # Open transfer marks can share their middle without connecting their ends.
        runs = print_sizes._split_runs([np.array([[0., 0], [.2, 0]]), np.array([[.05, 0], [.1, 0]])])
        shared = [points for members, points in runs if len(members) == 2]
        self.assertEqual(len(shared), 1)
        np.testing.assert_allclose(shared[0][[0, -1]], [[.05, 0], [.1, 0]])
        crossings = np.array([[0, -.003], [0, .003], [.006, -.003], [.006, .003], [.012, -.003], [.012, .003]])
        runs = print_sizes._split_runs([np.array([[0., 0], [.012, 0]]), crossings])
        self.assertTrue(all(len(members) == 1 for members, _ in runs))
        g, pid = panel(1)
        p = g.piece(pid)
        shaping.add_dart(g, p.outline[0].id, .5, .03, .07)
        shaping.add_diamond_dart(g, pid, (.05, .22), .02, .07)
        lid = lines.add_rectangle(g, pid, (.21, .25), (.25, .29))
        g.piece(pid).lines[-1].hole = True
        p = g.piece(pid)
        p.notches.append(document.Notch(g.new_id('notch'), p.outline[1].id, .4))
        buttons.add(g, pid, (.1, .15))
        buttons.add(g, pid, (-.08, .02), buttonhole=True)
        p2 = editing.add_rectangle(g, 'Pleats', (.5, 0), (.8, .4))
        line = lines.add_line(g, p2.id, [(p2.outline[0].id, .3), (p2.outline[2].id, .7)])
        shaping.pleat(g, line, depth=.015, kind='knife', count=1, spacing=.03)
        seam_allowance.set_pieces(g, [pid], .01)
        sizes.from_percent(g, {'L': 107})
        before = document.dumps(g)
        plan = print_pattern.plan_print(g, all_sizes=True)
        kinds = {kind for sp in plan.sheet_pieces for _, m in sp.markings.nested
                 for kind, _ in print_sizes._mark_paths(m)}
        self.assertTrue({'Hole', 'Dart', 'Notch', 'Pleat', 'Button', 'Buttonhole'} <= kinds)
        mark = next(sp.markings for sp in plan.sheet_pieces if sp.markings.piece_id == pid)
        page = pdf.PDFDocument().add_page(1000, 1500)
        with mock.patch.object(page, 'draw_polyline', wraps=page.draw_polyline) as drawn:
            print_pattern.draw_piece_markings(page, mark, lambda pts: np.asarray(pts)*pdf.PT_PER_METER)
        self.assertTrue(drawn.called)
        self.assertEqual(document.dumps(g), before)

    def test_common_mark_drawn_once_and_invalid_or_missing_size_names_piece(self):
        g, pid = panel(1)
        p = g.piece(pid)
        p.notches.append(document.Notch(g.new_id('notch'), p.outline[0].id, .5))
        sizes.add(g, 'L')
        mark = print_sizes._prepare(g, None, False, None)[0]
        page = pdf.PDFDocument().add_page(1000, 1500)
        with mock.patch.object(page, 'draw_polyline', wraps=page.draw_polyline) as draw:
            print_pattern.draw_piece_markings(page, mark, lambda pts: np.asarray(pts)*pdf.PT_PER_METER)
        ticks = [call.args[0] for call in draw.call_args_list
                 if len(call.args[0]) == 2 and np.isclose(np.linalg.norm(call.args[0][1]-call.args[0][0]),
                                                         .0025*pdf.PT_PER_METER)]
        self.assertEqual(len(ticks), 1)
        ordinary = sizes.at_size
        def absent(source, name):
            view = ordinary(source, name)
            if name == 'L':
                view.pieces.clear()
            return view
        with mock.patch.object(sizes, 'at_size', side_effect=absent):
            with self.assertRaisesRegex(print_pattern.PrintError, 'Size L.*Panel'):
                print_pattern.export_pattern_pdf(g, all_sizes=True)
            with self.assertRaisesRegex(print_pattern.PrintError, 'Size L.*Panel'):
                fabric_layout.layout_garment(g, all_sizes=True)
        g.sizes[1].changes.points[p.outline[0].start] = (float('nan'), 0)
        with self.assertRaisesRegex(print_pattern.PrintError, 'Size L.*Panel'):
            print_pattern.export_pattern_pdf(g, all_sizes=True)

        g, pid = panel(1)
        symmetry.make_symmetric(g, pid)
        lid = lines.add_rectangle(g, pid, (.14, .18), (.16, .22))
        next(l for l in g.piece(pid).lines if l.id == lid).hole = True
        sizes.add(g, 'L')
        with self.assertRaisesRegex(print_pattern.PrintError, 'Size M.*Panel.*fold'):
            print_pattern.export_pattern_pdf(g, all_sizes=True, on_fold=True)

    def test_long_unicode_names_key_pagination_and_safe_layout_files(self):
        g, _ = panel(5, small=True)
        names = ['../大小\\:?', 'a/b', 'a:b', '大'*80]
        for old, new in zip(('S', 'L', 'XL', 'XXL'), names):
            sizes.rename(g, old, new)
        seen = []
        def outlines(text, size, bold):
            seen.append(text)
            return len(text)*size*.6, []
        data, plan = print_pattern.export_pattern_pdf(g, all_sizes=True, text_outlines=outlines)
        self.assertEqual(pdf.validate_pdf(data)['page_count'], plan.page_count)
        self.assertGreaterEqual(plan.key_pages, 1)
        key = copy.copy(plan)
        key.size_names = [names[-1]]*20
        self.assertGreater(len(print_sizes._key_rows(key, outlines)), 1)
        self.assertTrue(any('大' in text for text in seen))
        layouts = fabric_layout.layout_garment(g, all_sizes=True)
        files = fabric_layout.export_layout_svgs(g.name, layouts)
        self.assertEqual(len(files), 5)
        self.assertEqual(len({name.casefold() for name in files}), 5)
        for suffix, svg in files.items():
            self.assertNotRegex(suffix, r'[/\\:.]')
            self.assertLess(len(suffix.encode()), 120)
            ET.fromstring(svg)

    def test_layout_lengths_each_size_missing_pieces_titles_and_single_size_identity(self):
        g, pid = panel(1, small=True)
        one = fabric_layout.layout_garment(g)
        self.assertEqual(fabric_layout.export_layout_pdf(g.name, one)[0],
                         fabric_layout.export_layout_pdf(g.name, fabric_layout.layout_garment(g, all_sizes=True))[0])
        sizes.from_percent(g, {'S': 90, 'L': 110, 'XL': 120, 'XXL': 130})
        before = document.dumps(g)
        for unit in ('CM', 'IN'):
            layouts = fabric_layout.layout_garment(g, all_sizes=True, unit=unit, fabric_width=.4)
            self.assertEqual([l.size_name for l in layouts], [s.name for s in g.sizes])
            for layout in layouts:
                direct = fabric_layout.layout_garment(sizes.at_size(g, layout.size_name), fabric_width=.4, unit=unit)[0]
                self.assertEqual(layout.buy_length, direct.buy_length)
                np.testing.assert_array_equal(layout.placements[0].cut_polygon, direct.placements[0].cut_polygon)
            for mode in ('SCALED', 'ROLL'):
                data, _ = fabric_layout.export_layout_pdf(g.name, layouts, mode=mode, unit=unit, compress=False)
                info = pdf.validate_pdf(data)
                self.assertEqual(info['page_count'], 5)
                for layout, stream in zip(layouts, info['streams']):
                    self.assertIn(f'Size {layout.size_name}', stream)
            missing = fabric_layout.layout_garment(g, all_sizes=True, fabric_width=.01, unit=unit)
            self.assertTrue(all(l.unplaced[0].name == 'Panel' for l in missing))
            self.assertTrue(all('Incomplete' in fabric_layout.length_summary(l) for l in missing))
        self.assertEqual(document.dumps(g), before)


if __name__ == '__main__':
    unittest.main()
