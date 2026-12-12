# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from designblender.core import (
    checks, curves, document, editing, mirroring, picking, placement, print_pattern, seam_allowance, sewing, sizes,
    starter_jacket, starters, stitches,
)
from designblender.core.starters import StarterError


def _named(garment):
    return {p.name: p for p in garment.pieces}


def _seams(garment):
    """Seams by the names of the pieces on their two sides."""
    owners = garment.edge_owners()
    return {tuple(tuple(owners[s.edge][0].name for s in side) for side in (seam.a, seam.b)): seam
            for seam in garment.seams}


def _edges(garment, name):
    piece = _named(garment)[name]
    return np.concatenate([placement.positions(garment, piece, starters.edge_curve(piece, e)) for e in piece.outline])


class StarterJacketTest(unittest.TestCase):
    def test_gathers_are_distinct_from_a_changed_cuff_hem_or_pocket(self):
        g = starter_jacket.draft_jacket(pockets=True, band_width=float(np.float32(.059476763)),
                                        ease=float(np.float32(.15860471)))
        seams = _seams(g)
        cuff = seams[("Left Sleeve",), ("Left Cuff",)]
        hem = seams[("Hem Band",), ("Left Front", "Back", "Right Front")]
        pocket = next(s for s in g.seams if s.a[0].edge == _named(g)["Left Pocket"].outline[0].id)
        raw = checks.check_seam_lengths(g)
        self.assertEqual(raw.count, 3)
        checked = checks.check_seam_lengths(g, allow_gathers=True)
        self.assertEqual(checked.count, 0)
        self.assertEqual(set(checked.detail["gathers"]), {m[0] for m in raw.detail["seams"]})

        # Keep both bands rectangular but change the amount of gather.
        for name in ("Left Cuff", "Hem Band"):
            band = _named(g)[name]
            band.points = {key: (.85 * x, y) for key, (x, y) in band.points.items()}
        pocket.a[0].start = .5
        checked = checks.check_seam_lengths(g, allow_gathers=True)
        self.assertEqual({m[0] for m in checked.detail["seams"]}, {cuff.id, hem.id, pocket.id})

    def test_rib_strips_with_the_same_ratios_still_warn_without_the_jacket_joins(self):
        g = starter_jacket.draft_jacket(pockets=True)
        seams = _seams(g)
        for side in ("Left Cuff", "Right Cuff"):
            seams[(side,), (side,)].enabled = False
        next(s for s in g.seams if s.zipper).enabled = False
        self.assertEqual(checks.check_seam_lengths(g, allow_gathers=True).count, 3)

    def test_pocket_error_names_the_limiting_measurement(self):
        for args, field in ((dict(length=1.30, hem_girth=1.2), "Chest Girth"),
                            (dict(hem_girth=.24), "Hem Girth"), (dict(length=.39), "Armhole Depth")):
            with self.subTest(field=field), self.assertRaisesRegex(StarterError, field):
                starter_jacket.draft_jacket(pockets=True, **args)
        starter_jacket.draft_jacket(pockets=True, length=1.30, hem_girth=1.2, chest_girth=1.)

    def test_patch_pockets_have_free_topstitched_mouths_and_matching_print_marks(self):
        g = starters.draft("hooded_jacket", pockets=True)
        sizes.from_percent(g, {"Large": 115})
        sizes.switch(g, "Large")
        pieces = _named(g)
        left, right = pieces["Left Pocket"], pieces["Right Pocket"]
        pair = mirroring.find_pair(g, left.id)
        self.assertTrue(pair.shape and pair.placement)
        self.assertEqual(pair.b, right.id)
        seam_allowance.set_pieces(g, [left.id], .01)
        seam_allowance.set_edges(g, [left.outline[-1].id], .025)
        self.assertEqual(right.seam_allowance, .01)
        self.assertEqual(right.outline[-1].seam_allowance, .025)
        document.validate(g)
        printed = {p.piece_id: p for p in print_pattern.prepare_printable_pieces(g)}
        self.assertEqual(printed[left.id].cut_count, 2)
        self.assertTrue(printed[left.id].has_allowance)
        mark, = printed[pieces["Left Front"].id].internal_lines
        self.assertFalse(mark.closed)
        np.testing.assert_allclose(mark.curves, printed[left.id].sew_curves[:-1])
        sewn = {s.edge for seam in g.seams for s in seam.a + seam.b}
        for side in ("Left", "Right"):
            front, pocket = pieces[f"{side} Front"], pieces[f"{side} Pocket"]
            self.assertGreater(pocket.layer, front.layer)
            line, = front.lines
            self.assertEqual(len(line.edges), len(pocket.outline) - 1)
            seam, = [s for s in g.seams if s.a[0].edge == pocket.outline[0].id]
            self.assertEqual([s.edge for s in seam.b], [e.id for e in line.edges])
            self.assertEqual([s.edge for s in seam.a], [e.id for e in pocket.outline[:-1]])
            self.assertAlmostEqual(sewing.side_length(g, seam.a), sewing.side_length(g, seam.b))
            mouth = pocket.outline[-1]
            self.assertNotIn(mouth.id, sewn)
            top = max(y for x, y in pocket.points.values())
            np.testing.assert_allclose(editing.edge_curve(pocket, mouth)[:, 1], top)
            hem, = [s for s in g.stitches if any(span.edge == mouth.id for span in s.spans)]
            self.assertIn(hem.id, stitches.segments(g, pocket.id).ids)

    def test_pockets_shrink_to_fit_above_the_band_or_refuse(self):
        for measurements in (dict(hem_girth=.52), dict(length=.43), dict(band_width=.19)):
            g = starter_jacket.draft_jacket(pockets=True, **measurements)
            front, pocket = (_named(g)[name] for name in ("Left Front", "Left Pocket"))
            self.assertLess(np.ptp(list(pocket.points.values()), axis=0)[0], .12)
            boundary = picking.path_polyline(front, front.outline)
            for point in editing.to_table(front, list(pocket.points.values())):
                self.assertTrue(picking.contains(boundary, point))
        for measurements in (dict(hem_girth=.24), dict(length=.39)):
            with self.assertRaisesRegex(StarterError, "pockets"):
                starter_jacket.draft_jacket(pockets=True, **measurements)

    def test_torso_tape_uses_the_shared_hull_with_duplicate_samples(self):
        points = np.array([[-0.1, -0.08, 0.2], [0.1, -0.08, 0.2],
                           [0.1, 0.08, 0.2], [-0.1, 0.08, 0.2],
                           [0, 0, 0.2], [0.1, -0.08, 0.2]])
        frame = starter_jacket._Frame(starter_jacket.plain_guides(1), 1, None)
        with mock.patch.object(starter_jacket, '_loops', return_value=[points]):
            girth, reach = frame.torso_section(0.2)
        self.assertAlmostEqual(girth, 0.72)
        self.assertAlmostEqual(reach, np.hypot(0.1, 0.08))

    def test_hood_matches_the_neckline(self):
        for scale in (0.2, 1.0, 3.0):
            g = starter_jacket.draft_jacket(**starter_jacket.default_measurements(scale))
            pieces = _named(g)
            edge = lambda name, i: curves.length(starters.edge_curve(pieces[name], pieces[name].outline[i]))
            neckline = edge("Left Front", 4) + edge("Right Front", 4) + edge("Back", 4) + edge("Back", 5)
            hood = edge("Left Hood", 0) + edge("Right Hood", 0) + edge("Center Hood", 0)
            self.assertAlmostEqual(hood / neckline, 1.0, places=4)
            for side, panel_edge in (("Left Hood", 3), ("Right Hood", 1)):
                self.assertAlmostEqual((edge(side, 1) + edge(side, 2)) / edge("Center Hood", panel_edge), 1.0, places=4)

    def test_bands_are_narrower_and_the_zipper_runs_through_the_hem_band(self):
        g = starter_jacket.draft_jacket()
        self.assertEqual((len(g.pieces), len(g.seams)), (11, 21))
        seams = _seams(g)
        ratio = lambda seam: sewing.side_length(g, seam.b) / sewing.side_length(g, seam.a)
        for side in ("Left", "Right"):
            self.assertLess(ratio(seams[(f"{side} Sleeve",), (f"{side} Cuff",)]), 0.75)
            cap = seams[(f"{side} Sleeve",), (f"{side} Front",)]
            self.assertTrue(0.97 < ratio(cap) < 1.0)  # a little ease in the sleeve cap
        self.assertGreater(ratio(seams[("Hem Band",), ("Left Front", "Back", "Right Front")]), 1.1)
        zipped = [s for s in g.seams if s.zipper is not None]
        self.assertEqual(zipped, [seams[("Hem Band", "Right Front"), ("Hem Band", "Left Front")]])
        self.assertEqual(zipped[0].zipper.closed, 1.0)

    def test_placement_follows_the_facing(self):
        for facing in (1, -1):
            g = starter_jacket.draft_jacket()
            starter_jacket.place(g, starter_jacket.plain_guides(1.0), facing)
            middle = {name: _edges(g, name).mean(axis=0) for name in _named(g)}
            self.assertGreater(facing * (middle["Left Front"][1] - middle["Back"][1]), 0.2)
            for name in ("Front", "Sleeve", "Cuff", "Hood"):
                # Facing +Y, the wearer's left is -X.
                self.assertLess(facing * middle[f"Left {name}"][0], -0.03, name)
                self.assertGreater(facing * middle[f"Right {name}"][0], 0.03, name)
            self.assertGreater(middle["Left Hood"][2], middle["Back"][2])
            self.assertLess(middle["Hem Band"][2], middle["Back"][2])

    def test_without_a_body_the_pieces_stand_free(self):
        g = starter_jacket.draft_jacket()
        self.assertEqual(g.guides, [])
        self.assertTrue(all(p.placement.guide is None for p in g.pieces))

    def test_impossible_measurements_are_refused(self):
        for bad in ({"shoulder_width": 0.18}, {"shoulder_width": 0.60}, {"armhole_depth": 0.50},
                    {"sleeve_length": 0.15}, {"hood_height": 0.0}, {"ease": -0.1}):
            with self.assertRaises(StarterError):
                starter_jacket.draft_jacket(**bad)


if __name__ == "__main__":
    unittest.main()
