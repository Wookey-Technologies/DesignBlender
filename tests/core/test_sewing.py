# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

from designblender.core import document as doc, editing, sewing
from designblender.core.document import Edge, InternalLine, Span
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

    def test_fold_fields_are_independent_and_checked_before_changing_any_seam(self):
        seam = self.sew()
        other = sewing.add_seam(self.g, [Span(self.left.outline[0].id)], [Span(self.right.outline[0].id)])
        sewing.set_fold(self.g, [seam.id, other.id], direction="valley")
        sewing.set_fold(self.g, [seam.id], angle=1.2)
        self.assertEqual((seam.fold.angle, other.fold.angle), (1.2, 0))
        self.assertEqual([s.fold.direction for s in self.g.seams], ["valley", "valley"])
        before = doc.dumps(self.g)
        for ids, values in (([seam.id], {"angle": -1}), ([seam.id], {"angle": float('nan')}),
                            ([seam.id], {"direction": "up"}), ([seam.id], {"unknown": 1}),
                            ([seam.id, "missing"], {"angle": 1})):
            with self.assertRaises(EditError):
                sewing.set_fold(self.g, ids, **values)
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

    def test_pick_seam_handles(self):
        seam = self.sew()
        # Unselected: only the seam body is hit.
        hit = sewing.pick_seam(self.g, (0.4, 0.0), 0.01)
        self.assertEqual(hit.kind, "seam")
        # Selected: ends are hit as handles, middle is still the seam body.
        self.assertEqual(sewing.pick_seam(self.g, (0.4, 0.0), 0.01, {seam.id}).kind, "a_start_handle")
        self.assertEqual(sewing.pick_seam(self.g, (0.4, 0.6), 0.01, {seam.id}).kind, "a_end_handle")
        self.assertEqual(sewing.pick_seam(self.g, (1.0, 0.0), 0.01, {seam.id}).kind, "b_start_handle")
        self.assertEqual(sewing.pick_seam(self.g, (1.0, 0.5), 0.01, {seam.id}).kind, "b_end_handle")
        self.assertEqual(sewing.pick_seam(self.g, (0.4, 0.3), 0.01, {seam.id}).kind, "seam")

    def test_set_seam_side(self):
        seam = self.sew()
        top = self.left.outline[2].id
        sewing.set_seam_side(self.g, seam.id, "a", [Span(self.a, 0.25, 1.0), Span(top, 0.0, 0.5)])
        self.assertEqual(seam.a, [Span(self.a, 0.25, 1.0), Span(top, 0.0, 0.5)])
        self.assertEqual(seam.b, [Span(self.b, 1.0, 0.0)])
        doc.validate(self.g)
        before = doc.dumps(self.g)
        for bad in ([], [Span(self.b, 0.0, 0.5)], [Span(self.a, 0.5, 0.5)]):
            with self.assertRaises(EditError):
                sewing.set_seam_side(self.g, seam.id, "a", bad)
        self.assertEqual(doc.dumps(self.g), before)


class PathTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment("g")
        # Perimeter: bottom=0.4, right=0.6, top=0.4, left=0.6 (total 2.0).
        self.piece = editing.add_rectangle(self.g, "Left", (0, 0), (0.4, 0.6))
        self.other = editing.add_rectangle(self.g, "Right", (1, 0), (1.3, 0.5))
        self.e0, self.e1, self.e2, self.e3 = (e.id for e in self.piece.outline)

    def _add_internal_line(self, points, closed=False):
        ids = [self.g.new_id("point") for _ in points]
        self.piece.points.update(zip(ids, points))
        pairs = list(zip(ids, ids[1:] + ids[:1])) if closed else list(zip(ids, ids[1:]))
        edges = [Edge(self.g.new_id("edge"), a, b) for a, b in pairs]
        line = InternalLine(self.g.new_id("line"), edges, closed=closed)
        self.piece.lines.append(line)
        doc.validate(self.g)
        return [e.id for e in edges]

    def _assert_spans_close(self, got, expected):
        self.assertEqual(len(got), len(expected), (got, expected))
        for a, b in zip(got, expected):
            self.assertEqual(a.edge, b.edge)
            self.assertAlmostEqual(a.start, b.start, places=7)
            self.assertAlmostEqual(a.end, b.end, places=7)

    def test_single_edge_both_directions(self):
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e1, 0.2), (self.e1, 0.7), True),
            [Span(self.e1, 0.2, 0.7)])
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e1, 0.7), (self.e1, 0.2), False),
            [Span(self.e1, 0.7, 0.2)])

    def test_across_corners_and_past_first_edge(self):
        # Forward across a corner.
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e1, 0.5), (self.e2, 0.25), True),
            [Span(self.e1, 0.5, 1.0), Span(self.e2, 0.0, 0.25)])
        # Forward past the outline's first edge (e3 -> e0 -> e1).
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e3, 0.5), (self.e1, 0.25), True),
            [Span(self.e3, 0.5, 1.0), Span(self.e0, 0.0, 1.0), Span(self.e1, 0.0, 0.25)])
        # Backward past the outline's first edge (e0 -> e3 -> e2).
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e0, 0.25), (self.e2, 0.5), False),
            [Span(self.e0, 0.25, 0.0), Span(self.e3, 1.0, 0.0), Span(self.e2, 1.0, 0.5)])
        # Same edge, going the long way around.
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e0, 0.8), (self.e0, 0.2), True),
            [Span(self.e0, 0.8, 1.0), Span(self.e1), Span(self.e2), Span(self.e3), Span(self.e0, 0.0, 0.2)])
        # Corner given as end of previous edge vs start of next edge.
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e3, 1.0), (self.e1, 0.0), True),
            [Span(self.e0, 0.0, 1.0)])
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e0, 0.0), (self.e3, 0.5), False),
            [Span(self.e3, 1.0, 0.5)])

    def test_full_turns(self):
        # Starting at a corner, forward and backward.
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e0, 0.0), (self.e0, 0.0), True),
            [Span(self.e0), Span(self.e1), Span(self.e2), Span(self.e3)])
        self._assert_spans_close(
            sewing.path_spans(self.g, (self.e0, 0.0), (self.e3, 1.0), False),
            [Span(self.e3, 1.0, 0.0), Span(self.e2, 1.0, 0.0), Span(self.e1, 1.0, 0.0), Span(self.e0, 1.0, 0.0)])
        # Starting mid-edge, forward and backward.
        fwd = sewing.path_spans(self.g, (self.e1, 0.3), (self.e1, 0.3), True)
        self._assert_spans_close(fwd, [
            Span(self.e1, 0.3, 1.0), Span(self.e2), Span(self.e3), Span(self.e0), Span(self.e1, 0.0, 0.3)])
        self.assertAlmostEqual(sewing.side_length(self.g, fwd), 2.0)
        bwd = sewing.path_spans(self.g, (self.e1, 0.3), (self.e1, 0.3), False)
        self._assert_spans_close(bwd, [
            Span(self.e1, 0.3, 0.0), Span(self.e0, 1.0, 0.0), Span(self.e3, 1.0, 0.0),
            Span(self.e2, 1.0, 0.0), Span(self.e1, 1.0, 0.3)])
        self.assertAlmostEqual(sewing.side_length(self.g, bwd), 2.0)
        # Valid as a seam side.
        sewing.add_seam(self.g, fwd, [Span(self.other.outline[0].id)])
        doc.validate(self.g)

    def test_walk_path(self):
        # Forward across corner: from (e0, 0.5) (0.2m left on e0) walk 0.5m -> halfway up e1.
        end = sewing.walk_path(self.g, (self.e0, 0.5), 0.5, True)
        self.assertEqual(end[0], self.e1)
        self.assertAlmostEqual(end[1], 0.5)
        # Backward past first edge: from (e0, 0.25) (0.1m) walk 0.4m -> halfway down e3.
        end = sewing.walk_path(self.g, (self.e0, 0.25), 0.4, False)
        self.assertEqual(end[0], self.e3)
        self.assertAlmostEqual(end[1], 0.5)
        # Limited by a full turn.
        self.assertEqual(sewing.walk_path(self.g, (self.e1, 0.3), 2.0, True), (self.e1, 0.3))
        self.assertEqual(sewing.walk_path(self.g, (self.e1, 0.3), 5.0, False), (self.e1, 0.3))
        # Zero distance stays put.
        self.assertEqual(sewing.walk_path(self.g, (self.e2, 0.4), 0.0, True), (self.e2, 0.4))
        # Round-trip length with path_spans on a curved outline.
        editing.bend_edge(self.g, self.e1, 0.5, (0.1, 0.0))
        reached = sewing.walk_path(self.g, (self.e0, 0.25), 0.85, True)
        spans = sewing.path_spans(self.g, (self.e0, 0.25), reached, True)
        self.assertAlmostEqual(sewing.side_length(self.g, spans), 0.85, places=6)

    def test_moving_the_endpoint_reuses_curve_lengths(self):
        editing.bend_edge(self.g, self.e1, .5, (.1, 0))
        start = self.e0, .25
        path = sewing.Path(self.g, start[0])
        with patch.object(sewing.curves, "length", wraps=sewing.curves.length) as measure:
            for forward in (True, False):
                for length in (.5, .8, 1.25):
                    self.assertLess(length, path.limit(start, forward))
                    end = path.walk(start, length, forward)
                    self.assertAlmostEqual(path.distance(start, end, forward), length)
                    spans = sewing.path_spans(self.g, start, end, forward)
                    self.assertAlmostEqual(path.length(spans), length)
            measure.assert_not_called()

    def test_internal_lines(self):
        open_edges = self._add_internal_line([(-0.1, -0.1), (0.0, -0.1), (0.0, 0.1)], closed=False)
        closed_edges = self._add_internal_line([(-0.1, 0.0), (0.1, 0.0), (0.0, 0.1)], closed=True)
        # Open line: forward and backward across corner.
        self._assert_spans_close(
            sewing.path_spans(self.g, (open_edges[0], 0.5), (open_edges[1], 0.5), True),
            [Span(open_edges[0], 0.5, 1.0), Span(open_edges[1], 0.0, 0.5)])
        self._assert_spans_close(
            sewing.path_spans(self.g, (open_edges[1], 0.5), (open_edges[0], 0.5), False),
            [Span(open_edges[1], 0.5, 0.0), Span(open_edges[0], 1.0, 0.5)])
        # Open line: walk_path stops at either end.
        self.assertEqual(sewing.walk_path(self.g, (open_edges[0], 0.5), 10.0, True), (open_edges[1], 1.0))
        self.assertEqual(sewing.walk_path(self.g, (open_edges[1], 0.5), 10.0, False), (open_edges[0], 0.0))
        # Open line does not wrap around or allow zero length.
        with self.assertRaises(EditError):
            sewing.path_spans(self.g, (open_edges[1], 0.5), (open_edges[0], 0.5), True)
        with self.assertRaises(EditError):
            sewing.path_spans(self.g, (open_edges[0], 0.5), (open_edges[1], 0.5), False)
        with self.assertRaises(EditError):
            sewing.path_spans(self.g, (open_edges[0], 0.5), (open_edges[0], 0.5), True)
        # Closed internal line wraps past its first edge and supports full turns.
        self._assert_spans_close(
            sewing.path_spans(self.g, (closed_edges[2], 0.5), (closed_edges[0], 0.5), True),
            [Span(closed_edges[2], 0.5, 1.0), Span(closed_edges[0], 0.0, 0.5)])
        full = sewing.path_spans(self.g, (closed_edges[0], 0.0), (closed_edges[0], 0.0), True)
        self.assertEqual(len(full), 3)

    def test_refusals(self):
        open_edges = self._add_internal_line([(-0.1, -0.1), (0.0, -0.1)], closed=False)
        other_open = self._add_internal_line([(-0.1, 0.1), (0.0, 0.1)], closed=False)
        for bad in (
            # Different pieces.
            ((self.e0, 0.2), (self.other.outline[0].id, 0.2), True),
            # Outline and internal line on the same piece.
            ((self.e0, 0.2), (open_edges[0], 0.5), True),
            # Two different internal lines.
            ((open_edges[0], 0.2), (other_open[0], 0.5), True),
            # Unknown edge.
            (("edge-999", 0.2), (self.e0, 0.5), True),
            # Out-of-range fraction.
            ((self.e0, -0.1), (self.e0, 0.5), True),
            ((self.e0, 0.2), (self.e0, 1.2), True),
        ):
            with self.assertRaises(EditError):
                sewing.path_spans(self.g, *bad)
        for bad_walk in (
            (("edge-999", 0.2), 0.1, True),
            ((self.e0, 1.5), 0.1, True),
            ((self.e0, 0.2), -0.05, True),
            ((self.e0, 0.2), float("nan"), True),
        ):
            with self.assertRaises(EditError):
                sewing.walk_path(self.g, *bad_walk)


if __name__ == "__main__":
    unittest.main()
