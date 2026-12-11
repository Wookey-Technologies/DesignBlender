# SPDX-License-Identifier: Apache-2.0
import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from designblender.core import (
    document,
    editing,
    fabric_layout,
    fabrics,
    pdf,
    seam_allowance,
    starters,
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


if __name__ == "__main__":
    unittest.main()
