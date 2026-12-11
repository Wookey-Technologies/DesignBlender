# SPDX-License-Identifier: Apache-2.0
import math
import re
import unittest
from unittest.mock import patch

import numpy as np

from designblender.core import (
    buttons,
    document,
    editing,
    elastic,
    hardware,
    lines,
    mirroring,
    pdf,
    print_pattern,
    seam_allowance,
    sewing,
    shaping,
    sizes,
    starters,
    symmetry,
    trims,
)


def _extract_rects(stream: str) -> list[tuple[float, float, float, float]]:
    return [
        tuple(float(m.group(i)) for i in range(1, 5))
        for m in re.finditer(r"([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s+re", stream)
    ]


class PrintPatternTest(unittest.TestCase):
    def test_hardware_crosses_names_sizes_pairs_and_fold_halves(self):
        g = document.new_garment('Hardware markings')
        p = editing.add_rectangle(g, 'Panel', (-.1, -.15), (.1, .15))
        part = hardware.add(g, p.id, g.new_id('mesh'), (.04, .05), 'Clasp')
        symmetry.make_symmetric(g, p.id)
        hardware.add(g, p.id, part.mesh, (0, -.05), 'Badge')
        before = document.dumps(g)
        for on_fold, expected in ((False, 3), (True, 2)):
            marks = print_pattern.prepare_printable_pieces(g, on_fold=on_fold)[0]
            parts = [m for m in marks.edge_marks if m.kind == 'hardware']
            self.assertEqual(len(parts), expected)
            self.assertTrue(all(m.points.shape == (1, 2) for m in parts))
            if on_fold:
                self.assertTrue(all(m.points[0, 0] >= 0 for m in parts))
            with patch.object(pdf.PDFPage, 'draw_line', autospec=True) as draw:
                data, _ = print_pattern.export_pattern_pdf(g, page_size='A0', on_fold=on_fold, compress=False)
            crosses = [call.args[1:] for call in draw.call_args_list
                       if np.allclose(np.abs(np.subtract(call.args[3:5], call.args[1:3])), .004*pdf.PT_PER_METER)]
            self.assertEqual(len(crosses), expected*2)
            text = '\n'.join(pdf.validate_pdf(data)['streams'])
            self.assertIn('Clasp', text)
            self.assertIn('Badge', text)
        self.assertEqual(document.dumps(g), before)
        sizes.from_percent(g, {'L': 150})
        large = print_pattern.prepare_printable_pieces(sizes.at_size(g, 'L'))[0]
        clasp = next(m for m in large.edge_marks if m.kind == 'hardware' and m.label == 'Clasp')
        np.testing.assert_allclose(clasp.points[0], (.06, .075))
        paired = document.new_garment('Pair')
        p = editing.add_rectangle(paired, 'Left', (-.1, -.15), (.1, .15))
        hardware.add(paired, p.id, paired.new_id('mesh'), (.04, .05), 'Buckle')
        mirroring.mirror_copy(paired, [p.id])
        marks = print_pattern.prepare_printable_pieces(paired)
        self.assertEqual(len(marks), 1)
        self.assertEqual(len([m for m in marks[0].edge_marks if m.kind == 'hardware']), 1)

    def test_exact_scale_on_every_page_size_and_test_square(self):
        g = document.new_garment("Scale Check")
        editing.add_rectangle(g, "Square", (0.0, 0.0), (0.08, 0.08))

        for size_name, (w_m, h_m) in print_pattern.PAGE_SIZES.items():
            with self.subTest(page_size=size_name):
                data, plan = print_pattern.export_pattern_pdf(g, page_size=size_name, unit="CM", compress=False)
                info = pdf.validate_pdf(data)
                self.assertEqual(info["page_count"], 1)
                box = info["media_boxes"][0]
                expected = sorted([w_m * pdf.PT_PER_METER, h_m * pdf.PT_PER_METER])
                actual = sorted([box[2], box[3]])
                self.assertAlmostEqual(actual[0], expected[0], places=2)
                self.assertAlmostEqual(actual[1], expected[1], places=2)
                # 10 cm test square must appear with exact side = 0.10 * PT_PER_METER.
                rects = _extract_rects(info["streams"][0])
                expected_sq = 0.10 * pdf.PT_PER_METER
                self.assertTrue(
                    any(abs(rw - expected_sq) < 0.05 and abs(rh - expected_sq) < 0.05 for _, _, rw, rh in rects),
                    f"Missing exact 10 cm test square on {size_name}",
                )

        # Custom roll width + 4 inch test square when scene uses inches.
        data_roll, plan_roll = print_pattern.export_pattern_pdf(
            g, page_size="ROLL", roll_width=0.60, unit="IN", compress=False
        )
        info_roll = pdf.validate_pdf(data_roll)
        self.assertAlmostEqual(info_roll["media_boxes"][0][2], 0.60 * pdf.PT_PER_METER, places=2)
        rects_in = _extract_rects(info_roll["streams"][0])
        self.assertTrue(
            any(abs(rw - 288.0) < 0.05 and abs(rh - 288.0) < 0.05 for _, _, rw, rh in rects_in),
            "Missing exact 4 in (288 pt) test square",
        )
        self.assertIn("4 in x 4 in", info_roll["streams"][0])

    def test_tiling_joins_orientation_and_blank_pages_skipped(self):
        # Diagonal strip spans multiple rows and columns while leaving empty corners to skip.
        g = document.new_garment("Diagonal Sash")
        p = editing.add_rectangle(g, "Sash", (0.0, 0.0), (0.65, 0.12))
        p.points = {
            pid: (
                x * math.cos(math.radians(40)) - y * math.sin(math.radians(40)),
                x * math.sin(math.radians(40)) + y * math.cos(math.radians(40)),
            )
            for pid, (x, y) in p.points.items()
        }
        data, plan = print_pattern.export_pattern_pdf(g, page_size="A4", compress=False)
        info = pdf.validate_pdf(data)
        self.assertTrue(plan.is_tiled)
        self.assertEqual(info["page_count"], 1 + len(plan.tiles))
        # Diagonal geometry skips empty corner tiles.
        self.assertLess(len(plan.tiles), plan.rows * plan.cols)
        # Page 1 has Sheet Map and test square.
        self.assertIn("Sheet Map", info["streams"][0])
        self.assertIn("10 cm x 10 cm", info["streams"][0])

        # Adjacent tiles must share exact trim boundary coordinates and carry matching join mark labels.
        by_rc = {(t.row, t.col): (idx + 1, t) for idx, t in enumerate(plan.tiles)}
        found_join = False
        for (r, c), (s_idx, tile) in by_rc.items():
            if (r, c + 1) in by_rc:
                nb_idx, nb = by_rc[(r, c + 1)]
                self.assertAlmostEqual(tile.trim_hi[0], nb.trim_lo[0], places=9)
                self.assertAlmostEqual(tile.trim_lo[1], nb.trim_lo[1], places=9)
                tag = f"{tile.label}-{nb.label}"
                self.assertIn(tag, info["streams"][s_idx])
                self.assertIn(tag, info["streams"][nb_idx])
                found_join = True
        self.assertTrue(found_join)

    def test_portrait_vs_landscape_chooses_fewer_sheets(self):
        # Wide short rectangle needs fewer sheets in landscape than portrait on A4.
        g = document.new_garment("Wide Band")
        editing.add_rectangle(g, "Band", (0.0, 0.0), (0.50, 0.16))
        plan = print_pattern.plan_print(g, page_size="A4")
        self.assertEqual(plan.orientation, "landscape")
        self.assertEqual(len(plan.tiles), 2)

    def test_all_markings_allowance_notches_pairs_and_seam_letters(self):
        g = document.new_garment("Full Detail")
        g.fabrics[0].name = "Cotton Twill"
        p1 = editing.add_rectangle(g, "Left Bodice", (0.0, 0.0), (0.34, 0.44))
        editing.bend_edge(g, p1.outline[2].id, 0.5, (0.0, -0.03))
        shaping.add_dart(g, p1.outline[0].id, 0.5, 0.04, 0.10)
        shaping.add_diamond_dart(g, p1.id, (0.08, 0.25), 0.03, 0.09)
        hole_id = lines.add_rectangle(g, p1.id, (0.22, 0.26), (0.28, 0.32))
        next(l for l in p1.lines if l.id == hole_id).hole = True
        p1.notches.append(document.Notch(g.new_id("notch"), p1.outline[1].id, 0.5))
        buttons.add(g, p1.id, (-0.11, -0.04), diameter=0.015)
        buttons.add(g, p1.id, (0.11, -0.08), buttonhole=True, length=0.018)

        # Linked mirror partner -> collapsed to Cut 2 (1 pair).
        p1_mirror = mirroring.mirror_copy(g, [p1.id])[0]

        p2 = editing.add_rectangle(g, "Pleat Panel", (0.8, 0.0), (1.1, 0.44))
        pline = lines.add_line(g, p2.id, [(p2.outline[0].id, 0.3), (p2.outline[2].id, 0.7)])
        shaping.pleat(g, pline, depth=0.018, kind="knife", count=1, spacing=0.03)

        s_zip = sewing.add_seam(g, [document.Span(p1.outline[1].id)], [document.Span(p2.outline[3].id, 1.0, 0.0)])
        s_zip.zipper = document.Zipper(closed=0.8, width=0.006)
        elastic.set_edges(g, [p2.outline[2].id], relaxed=80.0)
        seam_allowance.set_pieces(g, [p1.id, p2.id], 0.010)

        pieces = print_pattern.prepare_printable_pieces(g, seam_letters=True)
        # 3 pieces in garment, 2 linked -> 2 printable pieces.
        self.assertEqual(len(pieces), 2)
        bodice = next(m for m in pieces if m.is_pair)
        pleat_m = next(m for m in pieces if not m.is_pair)

        self.assertEqual(bodice.cut_count, 2)
        self.assertEqual(bodice.cut_text, "Cut 2 (1 pair)")
        self.assertEqual(bodice.fabric_name, "Cotton Twill")
        self.assertTrue(bodice.has_allowance)
        self.assertGreaterEqual(len(bodice.darts), 2)
        self.assertEqual(len(bodice.buttons), 1)
        self.assertEqual(len(bodice.buttonholes), 1)
        self.assertTrue(any(lm.hole for lm in bodice.internal_lines))
        # Notch reaches from sew line to cut line (distance ~= 10 mm).
        self.assertEqual(len(bodice.notches), 1)
        notch_reach = float(np.linalg.norm(bodice.notches[0].cut_point - bodice.notches[0].sew_point))
        self.assertAlmostEqual(notch_reach, 0.010, delta=0.001)
        # Matching seam letter on both sides of the zipper seam.
        bodice_letters = {em.label for em in bodice.edge_marks if em.kind == "seam_letter"}
        pleat_letters = {em.label for em in pleat_m.edge_marks if em.kind == "seam_letter"}
        self.assertTrue(bodice_letters & pleat_letters)
        # Zipper, elastic, pleats all collected.
        self.assertTrue(any(em.kind == "zipper" for em in bodice.edge_marks))
        self.assertTrue(any(em.kind == "elastic" for em in pleat_m.edge_marks))
        self.assertGreaterEqual(len(pleat_m.pleats), 1)

        data, _ = print_pattern.export_pattern_pdf(g, page_size="A4", compress=False)
        info = pdf.validate_pdf(data)
        joined = "\n".join(info["streams"])
        self.assertIn("Cut 2 \\(1 pair\\)", joined)
        self.assertIn("Cotton Twill", joined)
        self.assertIn(" c\n", joined)  # real cubic Bezier curves

    def test_fold_halves_zero_allowance_on_fold(self):
        g = starters.draft("tshirt")
        seam_allowance.set_pieces(g, [p.id for p in g.pieces], 0.010)
        for p in g.pieces:
            try:
                seam_allowance.cutting_line(p)
            except editing.EditError:
                seam_allowance.set_pieces(g, [p.id], 0.0)

        pieces_full = print_pattern.prepare_printable_pieces(g, on_fold=False)
        pieces_fold = print_pattern.prepare_printable_pieces(g, on_fold=True)
        front_full = next(m for m in pieces_full if m.name == "Front")
        front_fold = next(m for m in pieces_fold if m.name == "Front")

        self.assertTrue(front_fold.on_fold)
        self.assertEqual(front_fold.cut_text, "Cut 1 on fold")
        self.assertIsNotNone(front_fold.fold_bracket)
        # Half width should be roughly half of full width (minus one side's seam allowance).
        full_w = float(front_full.cut_polygon[:, 0].max() - front_full.cut_polygon[:, 0].min())
        fold_w = float(front_fold.cut_polygon[:, 0].max() - front_fold.cut_polygon[:, 0].min())
        self.assertAlmostEqual(fold_w, full_w * 0.5, delta=0.015)
        # Fold edge at x = 0 has zero seam allowance (min x of cut polygon is 0.0, not -0.01).
        self.assertAlmostEqual(float(front_fold.cut_polygon[:, 0].min()), 0.0, places=5)

    def test_small_5cm_piece_no_overlapping_labels(self):
        g = document.new_garment("Tiny")
        p1 = editing.add_rectangle(g, "Tab 5cm", (0.0, 0.0), (0.05, 0.05))
        p2 = editing.add_rectangle(g, "Tab 2", (0.10, 0.0), (0.15, 0.05))
        sewing.add_seam(g, [document.Span(p1.outline[0].id)], [document.Span(p2.outline[0].id, 1.0, 0.0)])
        sewing.add_seam(g, [document.Span(p1.outline[1].id)], [document.Span(p2.outline[1].id, 1.0, 0.0)])
        buttons.add(g, p1.id, (0.0, 0.0), diameter=0.012)
        seam_allowance.set_pieces(g, [p1.id, p2.id], 0.010)

        pieces = print_pattern.prepare_printable_pieces(g, seam_letters=True)
        for mk in pieces:
            for i in range(len(mk.labels)):
                for j in range(i + 1, len(mk.labels)):
                    self.assertFalse(
                        print_pattern._boxes_overlap(mk.labels[i].box, mk.labels[j].box, pad=0.0),
                        f"Overlapping labels on {mk.name}: {mk.labels[i].lines} vs {mk.labels[j].lines}",
                    )

    def test_huge_3m_piece_tiled_and_roll(self):
        g = document.new_garment("Huge 3m")
        editing.add_rectangle(g, "Runner", (0.0, 0.0), (3.0, 0.35))
        data_a4, plan_a4 = print_pattern.export_pattern_pdf(g, page_size="A4")
        info_a4 = pdf.validate_pdf(data_a4)
        self.assertTrue(plan_a4.is_tiled)
        self.assertEqual(info_a4["page_count"], plan_a4.page_count)

        data_roll, plan_roll = print_pattern.export_pattern_pdf(g, page_size="ROLL", roll_width=0.9144)
        info_roll = pdf.validate_pdf(data_roll)
        self.assertEqual(info_roll["page_count"], 1)

    def test_trim_spans_lengths_pairs_and_folded_halves(self):
        g = document.new_garment("Trim pattern")
        p = editing.add_rectangle(g, "Left panel", (0, 0), (.3, .4))
        partner = mirroring.mirror_copy(g, [p.id])[0]
        seam = sewing.add_seam(g, [document.Span(p.outline[1].id)],
                               [document.Span(partner.outline[1].id)])
        piping = trims.add_trim(g, spans=seam.a+seam.b, name="Cord <&> (test)")
        binding = trims.add_trim(g, kind="binding", spans=[document.Span(partner.outline[0].id, .8, .2)])
        mk = print_pattern.prepare_printable_pieces(g)[0]
        marks = {em.kind: em for em in mk.edge_marks if em.kind in ("piping", "binding")}
        self.assertEqual(set(marks), {"piping", "binding"})
        self.assertAlmostEqual(marks["piping"].extra["edge_length"], .4)
        self.assertAlmostEqual(marks["binding"].extra["edge_length"], .18)
        self.assertIn(partner.name + " only", marks["binding"].label)
        self.assertAlmostEqual(sum(np.linalg.norm(c[-1]-c[0]) for c in marks["binding"].curves), .18)
        data, _ = print_pattern.export_pattern_pdf(g, compress=False)
        text = " ".join(pdf.validate_pdf(data)["streams"])
        self.assertIn("Piping:", text)
        self.assertIn("Binding:", text)
        self.assertIn("Whole trim: 0.4 m along edges; add for joins", text)

        g = starters.draft("tshirt")
        front = next(p for p in g.pieces if p.name == "Front")
        trim = trims.add_trim(g, [front.outline[0].id], kind="binding")
        full = print_pattern.collect_piece_markings(g, front)
        for sign in (-1, 1):
            half = print_pattern.collect_piece_markings(g, front, on_fold=True, keep_sign=sign)
            for em in half.edge_marks:
                if em.kind == "binding":
                    self.assertTrue(all((c[:, 0]*sign >= -1e-6).all() for c in em.curves))
                    self.assertEqual(em.extra["edge_length"], next(m for m in full.edge_marks if m.kind == "binding").extra["edge_length"])

    def test_printed_cut_is_the_allowance_line_without_refitting(self):
        g = document.new_garment("Allowance")
        p = editing.add_rectangle(g, "Curved", (0, 0), (.4, .5))
        editing.bend_edge(g, p.outline[2].id, .5, (0, -.03))
        seam_allowance.set_pieces(g, [p.id], .01)
        mk = print_pattern.collect_piece_markings(g, p)
        printed = np.vstack([*[c[:-1] for c in mk.cut_curves], mk.cut_curves[-1][-1:]])
        np.testing.assert_array_equal(printed, seam_allowance.cutting_line(p))

    def test_narrow_roll_requires_space_for_the_true_size_test_square(self):
        g = document.new_garment("Narrow")
        editing.add_rectangle(g, "Strip", (0, 0), (.02, .04))
        for unit in ("CM", "IN"):
            with self.assertRaisesRegex(print_pattern.PrintError, "test square"):
                print_pattern.export_pattern_pdf(g, page_size="ROLL", roll_width=.09, unit=unit)

    def test_scale_and_join_positions_in_both_units_all_sheet_sizes(self):
        from unittest import mock
        g = document.new_garment("Joins")
        p = editing.add_rectangle(g, "Panel " + "LongName"*30, (0, 0), (1.3, .4))
        seam_allowance.set_pieces(g, [p.id], .01)
        for size in (*print_pattern.PAGE_SIZES, "ROLL"):
            for unit in ("CM", "IN"):
                circles = {}
                heading_positions = {}
                original_circle = pdf.PDFPage.draw_circle
                original_text = pdf.PDFPage.draw_text
                def circle(page, x, y, radius, **kwargs):
                    if radius == 4.2:
                        circles.setdefault(id(page), []).append(np.array([x, y]))
                    return original_circle(page, x, y, radius, **kwargs)
                def text(page, x, y, value, *args, **kwargs):
                    if "(Row " in value:
                        heading_positions[id(page)] = y
                    return original_text(page, x, y, value, *args, **kwargs)
                # Every mapped cut and sew segment retains its metric length.
                original_markings = print_pattern.draw_piece_markings
                def markings(page, mk, mapper, **kwargs):
                    for c in mk.cut_curves + mk.sew_curves:
                        mapped = mapper(c)
                        np.testing.assert_allclose(np.linalg.norm(np.diff(mapped, axis=0), axis=1),
                                                   np.linalg.norm(np.diff(c, axis=0), axis=1)*pdf.PT_PER_METER,
                                                   rtol=1e-10, atol=1e-10)
                    return original_markings(page, mk, mapper, **kwargs)
                with mock.patch.object(pdf.PDFPage, "draw_circle", circle), \
                        mock.patch.object(pdf.PDFPage, "draw_text", text), \
                        mock.patch.object(print_pattern, "draw_piece_markings", markings):
                    data, plan = print_pattern.export_pattern_pdf(g, page_size=size, roll_width=.3,
                                                                  unit=unit, margin=0, overlap=0, compress=False)
                self.assertTrue(plan.is_tiled)
                info = pdf.validate_pdf(data)
                square = 288 if unit == "IN" else .1*pdf.PT_PER_METER
                self.assertTrue(any(abs(w-square) < .001 and abs(h-square) < .001
                                    for _, _, w, h in _extract_rects(info["streams"][0])))
                page_ids = list(circles)
                tile_pages = {t.label: page_ids[i] for i, t in enumerate(plan.tiles)}
                for tile in plan.tiles:
                    pid = tile_pages[tile.label]
                    trim_top = (plan.page_height - print_pattern.TILE_HEADER)*pdf.PT_PER_METER
                    self.assertGreater(heading_positions[pid], trim_top)
                    def world_marks(t):
                        # With zero margins/overlap, trim origin is page origin.
                        return [pt/pdf.PT_PER_METER + t.trim_lo for pt in circles[tile_pages[t.label]]]
                    ours = world_marks(tile)
                    for neighbor in plan.tiles:
                        if (neighbor.row, neighbor.col) in ((tile.row+1, tile.col), (tile.row, tile.col+1)):
                            theirs = world_marks(neighbor)
                            self.assertEqual(sum(any(np.linalg.norm(a-b) < 1e-9 for b in theirs) for a in ours), 2)


if __name__ == "__main__":
    unittest.main()
