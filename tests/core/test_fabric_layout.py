# SPDX-License-Identifier: Apache-2.0
import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from designblender.core import (
    document,
    editing,
    curves,
    fabric_layout,
    fabrics,
    pdf,
    lines,
    mirroring,
    polylines,
    seam_allowance,
    starters,
    trims,
)


class FabricLayoutTest(unittest.TestCase):
    def _assert_valid_layout(self, lay: fabric_layout.FabricLayout):
        self.assertIsNone(lay.error)
        self.assertGreater(len(lay.placements), 0)
        for i, pl in enumerate(lay.placements):
            lo = pl.cut_polygon.min(axis=0)
            hi = pl.cut_polygon.max(axis=0)
            self.assertGreaterEqual(lo[0], -1e-4, f"{pl.name} extends below x=0")
            self.assertGreaterEqual(lo[1], -1e-4, f"{pl.name} extends below y=0")
            self.assertLessEqual(hi[1], lay.effective_width + 1e-4, f"{pl.name} exceeds cloth width")
            self.assertLessEqual(hi[0], lay.used_length + 1e-4, f"{pl.name} exceeds reported used_length")
            if pl.on_fold:
                self.assertAlmostEqual(float(lo[1]), 0.0, delta=2e-4)
            for j in range(i + 1, len(lay.placements)):
                self.assertFalse(
                    fabric_layout.polygons_overlap(pl.cut_polygon, lay.placements[j].cut_polygon, lay.gap - 5e-4),
                    f"Exact cut-outline overlap between {pl.name} and {lay.placements[j].name}",
                )

    def test_starters_no_overlaps_non_destructive_and_beats_row_packing(self):
        for kind, width in (("tshirt", 1.40), ("trousers", 1.40), ("skirt", 1.40), ("cape", 1.80), ("scarf", 1.40)):
            with self.subTest(kind=kind):
                g = starters.draft(kind)
                seam_allowance.set_pieces(g, [p.id for p in g.pieces], 0.010)
                for p in g.pieces:
                    try:
                        seam_allowance.cutting_line(p)
                    except editing.EditError:
                        seam_allowance.set_pieces(g, [p.id], 0.0)
                before_json = document.dumps(g)

                lays = fabric_layout.layout_garment(g, fabric_width=width, gap=0.005)
                self.assertEqual(document.dumps(g), before_json)  # garment untouched
                self.assertEqual(len(lays), 1)
                lay = lays[0]
                self._assert_valid_layout(lay)
                self.assertEqual(len(lay.unplaced), 0)
                self.assertGreaterEqual(lay.buy_length, lay.used_length - 1e-9)
                self.assertLessEqual(lay.used_length, lay.row_pack_length + 1e-3)
                if kind in ("trousers", "skirt", "cape"):
                    # Curved/flared garments must nest substantially tighter than box row packing.
                    self.assertLess(lay.used_length, lay.row_pack_length * 0.85)

    def test_grain_kept_one_way_and_tilt_tolerance(self):
        g = document.new_garment("Grain Test")
        p1 = editing.add_rectangle(g, "A", (0.0, 0.0), (0.25, 0.50))
        p2 = editing.add_rectangle(g, "B", (0.4, 0.0), (0.65, 0.50))
        p1.grain = math.radians(15.0)
        p2.grain = math.radians(-20.0)

        # Normal grain: warp aligns with +X or -X.
        lay_norm = fabric_layout.layout_garment(g, fabric_width=1.40, one_way=False, tilt_tolerance=0.0)[0]
        self._assert_valid_layout(lay_norm)
        for pl in lay_norm.placements:
            piece = g.piece(pl.piece_id)
            local_warp = np.array([-math.sin(piece.grain), math.cos(piece.grain)])
            ca, sa = math.cos(pl.rotation), math.sin(pl.rotation)
            bolt_warp = np.array([ca * local_warp[0] - sa * local_warp[1], sa * local_warp[0] + ca * local_warp[1]])
            self.assertAlmostEqual(abs(float(bolt_warp[0])), 1.0, places=5)
            self.assertAlmostEqual(float(bolt_warp[1]), 0.0, places=5)

        # One-way / nap: warp MUST point along +X (never -X).
        lay_nap = fabric_layout.layout_garment(g, fabric_width=1.40, one_way=True, tilt_tolerance=0.0)[0]
        self._assert_valid_layout(lay_nap)
        for pl in lay_nap.placements:
            piece = g.piece(pl.piece_id)
            local_warp = np.array([-math.sin(piece.grain), math.cos(piece.grain)])
            ca, sa = math.cos(pl.rotation), math.sin(pl.rotation)
            bolt_warp = np.array([ca * local_warp[0] - sa * local_warp[1], sa * local_warp[0] + ca * local_warp[1]])
            self.assertAlmostEqual(float(bolt_warp[0]), 1.0, places=5)

        # Tilt tolerance: warp stays within +/-5 deg of +X/-X.
        lay_tilt = fabric_layout.layout_garment(g, fabric_width=1.40, one_way=False, tilt_tolerance=5.0)[0]
        self._assert_valid_layout(lay_tilt)
        min_cos = math.cos(math.radians(5.0)) - 1e-5
        for pl in lay_tilt.placements:
            piece = g.piece(pl.piece_id)
            local_warp = np.array([-math.sin(piece.grain), math.cos(piece.grain)])
            ca, sa = math.cos(pl.rotation), math.sin(pl.rotation)
            bolt_warp = np.array([ca * local_warp[0] - sa * local_warp[1], sa * local_warp[0] + ca * local_warp[1]])
            self.assertGreaterEqual(abs(float(bolt_warp[0])), min_cos)

    def test_folded_cloth_pairs_and_symmetric_on_fold(self):
        g = starters.draft("tshirt")
        lay = fabric_layout.layout_garment(g, fabric_width=1.40, folded=True)[0]
        self._assert_valid_layout(lay)
        self.assertTrue(lay.folded)
        self.assertAlmostEqual(lay.effective_width, 0.70, places=6)
        # 2 symmetric pieces on fold + 2 mirror pairs cut together = 4 placements for 6 pieces.
        self.assertEqual(len(lay.placements), 4)
        fold_places = [pl for pl in lay.placements if pl.on_fold]
        pair_places = [pl for pl in lay.placements if pl.partner_id is not None]
        self.assertEqual(len(fold_places), 2)
        self.assertEqual(len(pair_places), 2)
        for pl in pair_places:
            self.assertEqual(pl.layers, 2)
        for pl in fold_places:
            self.assertAlmostEqual(float(pl.cut_polygon[:, 1].min()), 0.0, delta=2e-4)

    def test_too_wide_and_missing_fabric_width_plain_messages(self):
        g = document.new_garment("Wide")
        f2 = fabrics.add_fabric(g, "Cotton Poplin")
        f2.name = "Silk"
        p1 = editing.add_rectangle(g, "Huge Panel", (0.0, 0.0), (1.80, 0.50))
        p2 = editing.add_rectangle(g, "Small Pocket", (2.0, 0.0), (2.15, 0.20))
        p2.fabric = f2.id

        lays = fabric_layout.layout_garment(g, fabric_widths={g.default_fabric: 1.40, f2.id: None})
        self.assertEqual(len(lays), 2)
        lay_default = next(l for l in lays if l.fabric_id == g.default_fabric)
        lay_silk = next(l for l in lays if l.fabric_id == f2.id)

        self.assertEqual(len(lay_default.unplaced), 1)
        self.assertIn("wider than the cloth", lay_default.unplaced[0].reason)
        self.assertIsNotNone(lay_silk.error)
        self.assertIn("no fabric width", lay_silk.error)

    def test_determinism_and_exports(self):
        g = starters.draft("trousers")
        l1 = fabric_layout.layout_garment(g, fabric_width=1.40)[0]
        l2 = fabric_layout.layout_garment(g, fabric_width=1.40)[0]
        self.assertAlmostEqual(l1.used_length, l2.used_length, places=9)
        self.assertEqual([p.piece_id for p in l1.placements], [p.piece_id for p in l2.placements])
        for a, b in zip(l1.placements, l2.placements):
            np.testing.assert_allclose(a.position, b.position, atol=1e-9)
            self.assertAlmostEqual(a.rotation, b.rotation, places=9)

        scaled_pdf, _ = fabric_layout.export_layout_pdf(g.name, [l1], mode="SCALED", compress=False)
        info_s = pdf.validate_pdf(scaled_pdf)
        self.assertEqual(info_s["page_count"], 1)
        self.assertIn("Trousers", info_s["streams"][0])

        roll_pdf, _ = fabric_layout.export_layout_pdf(g.name, [l1], mode="ROLL", compress=False)
        info_r = pdf.validate_pdf(roll_pdf)
        self.assertEqual(info_r["page_count"], 1)
        self.assertIn("10 cm x 10 cm", info_r["streams"][0])

        svg_text = fabric_layout.export_layout_svg(g.name, [l1])
        root = ET.fromstring(svg_text)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("Trousers", svg_text)

    def test_incomplete_lengths_and_every_missing_piece_in_all_exports(self):
        g = starters.draft("cape")
        lay = fabric_layout.layout_garment(g, fabric_width=1.8, folded=True)[0]
        self.assertTrue(lay.placements)
        self.assertTrue(lay.unplaced)
        self.assertIn("Incomplete", fabric_layout.length_summary(lay))
        self.assertIn("placed pieces only", fabric_layout.length_summary(lay))
        for mode in ("SCALED", "ROLL"):
            data, _ = fabric_layout.export_layout_pdf(g.name, [lay], mode=mode, compress=False)
            text = "\n".join(pdf.validate_pdf(data)["streams"])
            self.assertIn("Incomplete layout", text)
            self.assertIn("Left Front", text)
            self.assertIn("Right Front", text)

        g = document.new_garment('Odd <&> "name"\x01')
        g.fabrics[0].name = "Shell <&>"
        for i in range(14):
            editing.add_rectangle(g, f"Missing piece {i:02d} " + "VeryLongName"*12, (0, 0), (2, .1))
        f2 = fabrics.add_fabric(g, "Cotton Poplin")
        f2.name = "Lining & silk"
        p = editing.add_rectangle(g, "No width piece", (0, 0), (.1, .2))
        p.fabric = f2.id
        layouts = fabric_layout.layout_garment(g, fabric_widths={g.default_fabric: 1.4, f2.id: None})
        svg = ET.fromstring(fabric_layout.export_layout_svg(g.name, layouts))
        svg_text = " ".join(svg.itertext())
        for p in g.pieces:
            self.assertIn(p.name[:16], svg_text)
        self.assertIn("no fabric width", svg_text)
        for mode in ("SCALED", "ROLL"):
            data, _ = fabric_layout.export_layout_pdf(g.name, layouts, mode=mode, compress=False)
            info = pdf.validate_pdf(data)
            text = " ".join(info["streams"])
            self.assertGreater(info["page_count"], 2)
            for i in range(14):
                self.assertIn(f"Missing piece {i:02d}", text)
            self.assertIn("No width piece", text)

    def test_open_cloth_hint_uses_no_second_nesting_search(self):
        from unittest import mock
        g = starters.draft("tshirt")
        with mock.patch.object(fabric_layout, "_open_row_length", wraps=fabric_layout._open_row_length) as rows:
            lay = fabric_layout.layout_garment(g, folded=True)[0]
        self.assertEqual(rows.call_count, 1)
        self.assertIsNotNone(lay.open_buy_length)
        self.assertLess(lay.open_buy_length, lay.buy_length * .9)
        open_lay = fabric_layout.layout_garment(g)[0]
        self.assertLessEqual(open_lay.buy_length, lay.open_buy_length)

    def test_concave_hole_tiny_zero_gap_and_tilt_stay_on_cloth(self):
        g = document.new_garment("Shapes")
        p = editing.add_polygon(g, "Concave", [(0, 0), (.2, 0), (.2, .04), (.04, .04), (.04, .23), (0, .23)])
        p.grain = .4
        p = editing.add_rectangle(g, "Hole", (.3, 0), (.5, .2))
        hid = lines.add_rectangle(g, p.id, (.36, .06), (.44, .14))
        next(l for l in p.lines if l.id == hid).hole = True
        editing.add_rectangle(g, "Tiny", (0, .3), (.0006, .3007))
        editing.add_rectangle(g, "Too wide", (0, .4), (.9, .6))
        for gap, tilt, one_way in ((0, 0, True), (.005, 5, False)):
            lay = fabric_layout.layout_garment(g, fabric_width=.3, gap=gap, tilt_tolerance=tilt, one_way=one_way)[0]
            self._assert_valid_layout(lay)
            self.assertEqual([p.name for p in lay.unplaced], ["Too wide"])
            hole = next(pl for pl in lay.placements if pl.name == "Hole")
            self.assertAlmostEqual(hole.cut_area, .2*.2 - .08*.08)
            # Check denser samples of the printed paths, independently of the nesting masks.
            polys = []
            for pl in lay.placements:
                print_polygon = np.vstack([*[curves.flatten(c, .00001)[:-1] for c in pl.markings.cut_curves],
                                                  pl.markings.cut_curves[-1][-1:]])
                poly = pl.transform_points(print_polygon)
                self.assertGreaterEqual(poly.min(), -1e-8)
                self.assertLessEqual(poly[:, 1].max(), lay.effective_width + 1e-8)
                for other in polys:
                    self.assertFalse(polylines.collide(poly, other, margin=max(0, gap-1e-6)))
                    self.assertFalse(polylines.contains(poly, other[:1]).any())
                polys.append(poly)

    def test_mirror_count_handedness_and_reversed_fold_grain(self):
        g = document.new_garment("Hands")
        p = editing.add_polygon(g, "Left", [(0, 0), (.16, 0), (.05, .3), (0, .3)])
        partner = mirroring.mirror_copy(g, [p.id])[0]
        open_lay = fabric_layout.layout_garment(g, fabric_width=.5)[0]
        folded = fabric_layout.layout_garment(g, fabric_width=.5, folded=True)[0]
        self.assertEqual({pl.piece_id for pl in open_lay.placements}, {p.id, partner.id})
        self.assertEqual(len(folded.placements), 1)
        self.assertEqual(folded.placements[0].layers, 2)
        def signed(poly):
            return np.sum(polylines._cross(poly[:-1], poly[1:]))
        self.assertLess(signed(open_lay.placements[0].cut_polygon)*signed(open_lay.placements[1].cut_polygon), 0)
        pl = folded.placements[0]
        unfolded_other = pl.cut_polygon * [1, -1]
        self.assertLess(signed(pl.cut_polygon)*signed(unfolded_other), 0)

        g = starters.draft("tshirt")
        for p in g.pieces:
            if p.symmetry is not None:
                p.grain = math.pi
        lay = fabric_layout.layout_garment(g, folded=True, one_way=True)[0]
        self._assert_valid_layout(lay)
        for pl in lay.placements:
            p = g.piece(pl.piece_id)
            self.assertAlmostEqual(math.cos(p.grain + math.pi/2 + pl.rotation), 1)

    def test_printed_curves_fit_and_do_not_overlap_between_samples(self):
        for kind, width in (("tshirt", 1.4), ("skirt", 1.4), ("cape", 1.8), ("trousers", 1.4)):
            g = starters.draft(kind)
            for folded in (False, True):
                for gap, tilt in ((0, 0), (.005, 5)):
                    with self.subTest(kind=kind, folded=folded, gap=gap):
                        lay = fabric_layout.layout_garment(g, fabric_width=width, folded=folded,
                                                           gap=gap, tilt_tolerance=tilt)[0]
                        polygons = []
                        for pl in lay.placements:
                            # Much finer than the polygons used by nesting, to catch bows between samples.
                            poly = pl.transform_points(np.vstack([
                                *[curves.flatten(c, .000005)[:-1] for c in pl.markings.cut_curves],
                                pl.markings.cut_curves[-1][-1:]]))
                            self.assertGreaterEqual(poly.min(), -1e-8)
                            self.assertLessEqual(poly[:, 1].max(), lay.effective_width + 1e-8)
                            self.assertLessEqual(poly[:, 0].max(), lay.used_length + 1e-8)
                            for other in polygons:
                                self.assertFalse(polylines.collide(poly, other, margin=max(0, gap-1e-6)))
                                self.assertFalse(polylines.contains(poly, other[:1]).any())
                                self.assertFalse(polylines.contains(other, poly[:1]).any())
                            polygons.append(poly)

    def test_svg_keeps_separate_trim_spans_separate(self):
        g = document.new_garment("Separate runs")
        p = editing.add_rectangle(g, "Panel", (0, 0), (.3, .4))
        trims.add_trim(g, kind="binding", spans=[document.Span(p.outline[0].id, 0, .2),
                                                document.Span(p.outline[0].id, .8, 1)])
        lay = fabric_layout.layout_garment(g)[0]
        root = ET.fromstring(fabric_layout.export_layout_svg(g.name, [lay]))
        trim_path = next(node for node in root.iter() if node.get("stroke") == "#97621d")
        self.assertEqual(trim_path.get("d").count("M"), 2)


if __name__ == "__main__":
    unittest.main()
