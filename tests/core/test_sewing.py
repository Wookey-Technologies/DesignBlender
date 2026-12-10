# SPDX-License-Identifier: Apache-2.0
import unittest

from designblender.core import document as doc, editing, sewing
from designblender.core.document import Span
from designblender.core.editing import EditError


class SewingTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment("g")
        self.left = editing.add_rectangle(self.g, "Left", (0, 0), (0.4, 0.6))
        self.right = editing.add_rectangle(self.g, "Right", (1, 0), (1.3, 0.5))
        self.a = self.left.outline[1].id  # right side, upward
        self.b = self.right.outline[3].id  # left side, downward

    def sew(self):
        return sewing.add_seam(self.g, [sewing.edge_span(self.a, 0.1)], [sewing.edge_span(self.b, 0.9)])

    def test_ends_nearest_the_clicks_meet(self):
        seam = self.sew()
        self.assertEqual(seam.a, [Span(self.a, 0.0, 1.0)])
        self.assertEqual(seam.b, [Span(self.b, 1.0, 0.0)])
        doc.validate(self.g)

    def test_side_carries_on_around_a_corner(self):
        bottom, right, top, left = (e.id for e in self.left.outline)
        self.assertEqual(sewing.continue_side(self.g, [Span(right)], top, 0.9), Span(top))
        self.assertEqual(sewing.continue_side(self.g, [Span(right, 1.0, 0.0)], bottom, 0.1), Span(bottom, 1.0, 0.0))
        # Nothing to carry on from: the nearer end decides.
        self.assertEqual(sewing.continue_side(self.g, [], top, 0.9), Span(top, 1.0, 0.0))
        self.assertEqual(sewing.continue_side(self.g, [Span(right)], left, 0.9), Span(left, 1.0, 0.0))

    def test_lengths(self):
        seam = self.sew()
        self.assertAlmostEqual(sewing.side_length(self.g, seam.a), 0.6)
        self.assertAlmostEqual(sewing.side_length(self.g, [Span(self.b, 0.5, 0.0), Span(self.a)]), 0.85)

    def test_refusals_change_nothing(self):
        self.sew()
        before = doc.dumps(self.g)
        a, b, top = Span(self.a), Span(self.b), Span(self.left.outline[2].id)
        for one, other in (
            ([a], []), ([a], [Span(self.a, 1.0, 0.5)]), ([a, a], [top]),
            ([a], [b]), ([b], [a]),  # sewn already, whichever way around
        ):
            with self.assertRaises(EditError):
                sewing.add_seam(self.g, one, other)
        self.assertEqual(doc.dumps(self.g), before)
        # Two halves of one edge may be sewn together, as in a dart.
        sewing.add_seam(self.g, [Span(top.edge, 0.0, 0.5)], [Span(top.edge, 1.0, 0.5)])
        doc.validate(self.g)

    def test_reverse_twice_restores(self):
        top = self.right.outline[2].id
        seam = sewing.add_seam(self.g, [Span(self.a)], [Span(self.b), Span(top, 0.2, 0.7)])
        before = doc.dumps(self.g)
        sewing.reverse_seam(self.g, seam.id)
        self.assertEqual(seam.b, [Span(top, 0.7, 0.2), Span(self.b, 1.0, 0.0)])
        sewing.reverse_seam(self.g, seam.id)
        self.assertEqual(doc.dumps(self.g), before)

    def test_pick_and_delete(self):
        seam = self.sew()
        part = sewing.add_seam(self.g, [Span(self.a, 0.5, 1.0)], [Span(self.right.outline[1].id)])
        self.assertEqual(sewing.pick_seam(self.g, (0.401, 0.1), 0.01).id, seam.id)
        self.assertEqual(sewing.pick_seam(self.g, (0.401, 0.5), 0.01).id, part.id, "newest wins")
        self.assertIsNone(sewing.pick_seam(self.g, (0.2, 0.3), 0.01))
        editing.move_pieces(self.g, [self.right.id], (1, 0))
        self.assertEqual(sewing.pick_seam(self.g, (2.0, 0.1), 0.01).id, seam.id)
        sewing.delete_seams(self.g, {seam.id})
        self.assertEqual([s.id for s in self.g.seams], [part.id])


if __name__ == "__main__":
    unittest.main()
