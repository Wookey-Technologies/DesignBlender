# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from designblender.core import curves, placement, sewing, starter_jacket, starters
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
