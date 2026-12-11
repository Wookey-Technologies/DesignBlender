# SPDX-License-Identifier: Apache-2.0
import math
import unittest
from unittest.mock import patch

import numpy as np

from designblender.core import curves, document as doc, editing, lines, picking
from designblender.core.editing import EditError
from samples import pair_up, two_panels


def mirrored_panels():
    g = two_panels()
    pair_up(g)
    editing._mirror_geometry(g, g.pieces[0])
    return g


class LineTest(unittest.TestCase):
    def assertClose(self, a, b, tolerance=1e-9):
        np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)

    def assertMirrored(self, g):
        doc.validate(g)
        pair = g.pairs[0]
        a, b = g.piece(pair.a), g.piece(pair.b)
        edges_b = {e.id: e for e in doc.piece_edges(b)}
        for edge in doc.piece_edges(a):
            self.assertClose(editing.edge_curve(a, edge) * (-1, 1),
                             editing.edge_curve(b, edges_b[pair.match[edge.id]]))
        lines_b = {line.id: line for line in b.lines}
        for line in a.lines:
            other = lines_b[pair.match[line.id]]
            self.assertEqual((line.closed, line.hole, line.fold), (other.closed, other.hole, other.fold))
        notches_b = {n.id: n for n in b.notches}
        for notch in a.notches:
            other = notches_b[pair.match[notch.id]]
            self.assertEqual((pair.match[notch.edge], notch.position), (other.edge, other.position))

    def test_open_and_closed_lines_on_moved_rotated_piece(self):
        g = doc.new_garment("g")
        piece = editing.add_rectangle(g, "Front", (0.0, 0.0), (0.4, 0.6))
        editing.move_pieces(g, [piece.id], (0.5, 0.2))
        editing.rotate_pieces(g, [piece.id], 0.4, (0.5, 0.2))

        p0 = editing.to_table(piece, (-0.1, -0.1))
        p1 = editing.to_table(piece, (0.1, 0.1))
        line_id = lines.add_line(g, piece.id, [p0, p1])
        doc.validate(g)
        line = piece.lines[0]
        self.assertEqual(line.id, line_id)
        self.assertFalse(line.closed)
        self.assertClose(editing.to_table(piece, piece.points[line.edges[0].start]), p0)
        self.assertClose(editing.to_table(piece, piece.points[line.edges[0].end]), p1)

        tri = [editing.to_table(piece, p) for p in [(-0.15, 0.12), (-0.05, 0.12), (-0.1, 0.22)]]
        closed_id = lines.add_line(g, piece.id, tri, closed=True)
        doc.validate(g)
        self.assertEqual(piece.lines[1].id, closed_id)
        self.assertTrue(piece.lines[1].closed)
        self.assertEqual(len(piece.lines[1].edges), 3)

    def test_attach_to_outline_point_and_edge(self):
        g = two_panels()
        front = g.pieces[0]
        corner = front.outline[0].start
        top_edge = front.outline[2].id

        line_id = lines.add_line(g, front.id, [corner, (0.2, 0.3), (top_edge, 0.4)])
        doc.validate(g)
        line = front.lines[0]
        self.assertEqual(line.id, line_id)
        self.assertEqual(len(front.outline), 5)  # top edge split once
        self.assertEqual(line.edges[0].start, corner)
        end_point = line.edges[-1].end
        self.assertIn(end_point, {e.start for e in front.outline})
        self.assertClose(front.points[end_point], (0.3, 0.6))

        # Moving the attached outline corner moves the line's start with it.
        editing.transform_points(g, [corner], offset=(0.02, 0.01))
        self.assertClose(front.points[line.edges[0].start], (0.02, 0.01))
        doc.validate(g)

    def test_attach_both_ends_to_same_outline_edge(self):
        g = two_panels()
        front = g.pieces[0]
        bottom = front.outline[0].id
        lines.add_line(g, front.id, [(bottom, 0.2), (0.25, 0.25), (bottom, 0.8)])
        doc.validate(g)
        self.assertEqual(len(front.outline), 6)
        line = front.lines[0]
        self.assertClose(front.points[line.edges[0].start], (0.1, 0.0))
        self.assertClose(front.points[line.edges[-1].end], (0.4, 0.0))

    def test_attach_near_edge_end_uses_existing_corner(self):
        g = two_panels()
        front = g.pieces[0]
        bottom = front.outline[0]
        lines.add_line(g, front.id, [(bottom.id, 0.0), (0.2, 0.2), (bottom.id, 1.0)])
        doc.validate(g)
        self.assertEqual(len(front.outline), 4)  # no redundant splits
        line = front.lines[0]
        self.assertEqual(line.edges[0].start, bottom.start)
        self.assertEqual(line.edges[-1].end, bottom.end)

    def test_attach_to_curved_outline(self):
        g = doc.new_garment("g")
        oval = editing.add_ellipse(g, "Oval", (0.0, 0.0), (0.4, 0.3))
        arc = oval.outline[0].id
        lines.add_line(g, oval.id, [(arc, 0.5), (0.2, 0.15)])
        doc.validate(g)
        self.assertEqual(len(oval.outline), 5)

    def test_two_open_lines_sharing_outline_point(self):
        g = two_panels()
        front = g.pieces[0]
        corner = front.outline[0].start
        lines.add_line(g, front.id, [corner, (0.1, 0.3)])
        lines.add_line(g, front.id, [corner, (0.3, 0.1)])
        doc.validate(g)
        self.assertEqual(len(front.lines), 2)

    def test_rectangle_and_ellipse_lines(self):
        g = doc.new_garment("g")
        piece = editing.add_rectangle(g, "Front", (0.0, 0.0), (0.6, 0.6))
        editing.rotate_pieces(g, [piece.id], 0.3, (0.3, 0.3))
        box_id = lines.add_rectangle(g, piece.id, (0.15, 0.15), (0.25, 0.25))
        oval_id = lines.add_ellipse(g, piece.id, (0.35, 0.25), (0.45, 0.4))
        doc.validate(g)
        self.assertEqual([line.id for line in piece.lines], [box_id, oval_id])
        self.assertTrue(all(line.closed for line in piece.lines))
        self.assertTrue(all(e.start_handle is not None for e in piece.lines[1].edges))

    def test_refuses_bad_lines_without_changing_garment(self):
        g = two_panels()
        front = g.pieces[0]
        # Add an existing internal line and a hole to test crossings against.
        lines.add_line(g, front.id, [(0.1, 0.2), (0.4, 0.2)])
        hole_id = lines.add_rectangle(g, front.id, (0.1, 0.35), (0.25, 0.5))
        lines.set_hole(g, [hole_id], True)

        before = doc.dumps(g)
        bad_calls = [
            ("too_few_open", lambda: lines.add_line(g, front.id, [(0.1, 0.1)])),
            ("too_few_closed", lambda: lines.add_line(g, front.id, [(0.1, 0.1), (0.2, 0.1)], closed=True)),
            ("duplicate_point", lambda: lines.add_line(g, front.id, [(0.1, 0.1), (0.1, 0.1)])),
            ("same_start_end_open", lambda: lines.add_line(
                g, front.id, [front.outline[0].start, (0.2, 0.1), front.outline[0].start])),
            ("leaves_piece", lambda: lines.add_line(g, front.id, [(0.2, 0.1), (0.6, 0.1)])),
            ("unattached_touches_outline", lambda: lines.add_line(g, front.id, [(0.0, 0.1), (0.2, 0.1)])),
            ("runs_along_outline", lambda: lines.add_line(
                g, front.id, [(front.outline[0].id, 0.2), (front.outline[0].id, 0.8)])),
            ("middle_attached", lambda: lines.add_line(
                g, front.id, [(0.1, 0.1), front.outline[0].start, (0.3, 0.1)])),
            ("closed_attached", lambda: lines.add_line(
                g, front.id, [front.outline[0].start, (0.2, 0.1), (0.1, 0.15)], closed=True)),
            ("other_piece_point", lambda: lines.add_line(
                g, front.id, [g.pieces[1].outline[0].start, (0.2, 0.1)])),
            ("self_crossing", lambda: lines.add_line(
                g, front.id, [(0.3, 0.3), (0.45, 0.45), (0.45, 0.3), (0.3, 0.45)])),
            ("self_double_back", lambda: lines.add_line(
                g, front.id, [(0.3, 0.3), (0.4, 0.3), (0.35, 0.3)])),
            ("crosses_existing_line", lambda: lines.add_line(g, front.id, [(0.25, 0.1), (0.25, 0.3)])),
            ("inside_hole", lambda: lines.add_line(g, front.id, [(0.13, 0.4), (0.22, 0.45)])),
            ("crosses_hole", lambda: lines.add_line(g, front.id, [(0.05, 0.42), (0.3, 0.42)])),
            ("rect_leaves_piece", lambda: lines.add_rectangle(g, front.id, (0.3, 0.05), (0.6, 0.15))),
            ("ellipse_no_area", lambda: lines.add_ellipse(g, front.id, (0.3, 0.05), (0.3, 0.15))),
            ("bad_fraction", lambda: lines.add_line(g, front.id, [(front.outline[0].id, 1.5), (0.2, 0.1)])),
        ]
        for name, call in bad_calls:
            with self.subTest(name):
                with self.assertRaises(EditError):
                    call()
                self.assertEqual(doc.dumps(g), before)

    def test_holes_and_folds(self):
        g = two_panels()
        front = g.pieces[0]
        open_id = lines.add_line(g, front.id, [(0.1, 0.1), (0.4, 0.1)])
        closed_id = lines.add_rectangle(g, front.id, (0.1, 0.2), (0.3, 0.4))
        outer_id = lines.add_rectangle(g, front.id, (0.05, 0.15), (0.35, 0.45))

        lines.set_fold(g, [open_id, closed_id], math.pi / 2, "valley")
        self.assertEqual(front.lines[0].fold, doc.Fold(math.pi / 2, "valley"))
        self.assertEqual(front.lines[1].fold, doc.Fold(math.pi / 2, "valley"))

        lines.set_hole(g, [closed_id], True)
        self.assertTrue(front.lines[1].hole)
        self.assertEqual(front.lines[1].fold.angle, 0.0)
        doc.validate(g)

        before = doc.dumps(g)
        with self.assertRaises(EditError):
            lines.set_hole(g, [open_id], True)
        with self.assertRaises(EditError):
            lines.set_hole(g, [outer_id], True)  # encloses closed_id
        with self.assertRaises(EditError):
            lines.set_fold(g, [closed_id], 0.5, "mountain")
        with self.assertRaises(EditError):
            lines.set_fold(g, [open_id], -0.1, "mountain")
        with self.assertRaises(EditError):
            lines.set_fold(g, [open_id], 4.0, "mountain")
        with self.assertRaises(EditError):
            lines.set_fold(g, [open_id], 0.5, "sideways")
        self.assertEqual(doc.dumps(g), before)

        lines.set_hole(g, [closed_id], False)
        self.assertFalse(front.lines[1].hole)
        lines.set_fold(g, [closed_id], 1.0, "mountain")
        doc.validate(g)

    def test_line_to_piece_preserves_shape_curves_and_properties(self):
        g = mirrored_panels()
        front = g.pieces[0]
        fabric = doc.Fabric(g.new_id("fabric"), "Silk")
        g.fabrics.append(fabric)
        front.fabric = fabric.id
        front.grain = 0.25
        front.particle_distance = 0.008
        editing.move_pieces(g, [front.id], (0.3, -0.2))
        editing.rotate_pieces(g, [front.id], 0.6, (0.3, -0.2))

        oval_id = lines.add_ellipse(g, front.id, (0.4, -0.05), (0.52, 0.1))
        open_id = lines.add_line(g, front.id, [
            editing.to_table(front, (0.05, 0.05)), editing.to_table(front, (0.1, 0.05))])

        with self.assertRaises(EditError):
            lines.line_to_piece(g, open_id)

        piece_count = len(g.pieces)
        cutout_id = lines.line_to_piece(g, oval_id)
        doc.validate(g)
        self.assertEqual(len(g.pieces), piece_count + 1)  # only one new piece, not mirrored
        self.assertTrue(any(line.id == oval_id for line in front.lines))  # original stays

        cutout = g.piece(cutout_id)
        self.assertEqual(cutout.fabric, fabric.id)
        self.assertEqual(cutout.grain, front.grain)
        self.assertEqual(cutout.particle_distance, front.particle_distance)
        self.assertEqual(cutout.layout.rotation, front.layout.rotation)

        oval = next(line for line in front.lines if line.id == oval_id)
        for old_edge, new_edge in zip(oval.edges, cutout.outline):
            old_curve = editing.to_table(front, editing.edge_curve(front, old_edge))
            new_curve = editing.to_table(cutout, editing.edge_curve(cutout, new_edge))
            self.assertClose(new_curve, old_curve)
            self.assertIsNotNone(new_edge.start_handle)

    def test_notches_on_outline_and_internal_lines(self):
        g = two_panels()
        front = g.pieces[0]
        line_id = lines.add_line(g, front.id, [(0.1, 0.1), (0.4, 0.1)])
        internal_edge = next(line for line in front.lines if line.id == line_id).edges[0].id

        n1 = lines.add_notch(g, front.outline[0].id, 0.25)
        n2 = lines.add_notch(g, internal_edge, 0.6)
        doc.validate(g)
        self.assertEqual([n.id for n in front.notches], [n1, n2])

        lines.move_notch(g, n1, 0.75)
        self.assertAlmostEqual(front.notches[0].position, 0.75)

        before = doc.dumps(g)
        with self.assertRaises(EditError):
            lines.add_notch(g, front.outline[0].id, -0.1)
        with self.assertRaises(EditError):
            lines.add_notch(g, "edge-999", 0.5)
        with self.assertRaises(EditError):
            lines.move_notch(g, n1, 1.2)
        with self.assertRaises(EditError):
            lines.move_notch(g, "notch-999", 0.5)
        self.assertEqual(doc.dumps(g), before)

        lines.delete_notches(g, [n1])
        self.assertEqual([n.id for n in front.notches], [n2])
        doc.validate(g)

    def test_linked_partner_mirrors_lines_holes_folds_and_notches(self):
        g = mirrored_panels()
        front, back = g.pieces

        # Test from both sides of the pair (a and b).
        l1 = lines.add_line(g, front.id, [
            (front.outline[0].id, 0.3), (0.25, 0.3), (front.outline[2].id, 0.7)])
        self.assertMirrored(g)

        l2 = lines.add_ellipse(g, back.id, (-0.4, 0.1), (-0.3, 0.25))
        self.assertMirrored(g)

        lines.set_fold(g, [l1], 1.2, "valley")
        self.assertMirrored(g)

        lines.set_hole(g, [l2], True)
        self.assertMirrored(g)

        n1 = lines.add_notch(g, front.outline[1].id, 0.4)
        n2 = lines.add_notch(g, back.lines[0].edges[0].id, 0.5)
        self.assertMirrored(g)

        lines.move_notch(g, n1, 0.8)
        lines.move_notch(g, n2, 0.2)
        self.assertMirrored(g)

        lines.delete_notches(g, [n1, g.pairs[0].match[n1], n2])
        self.assertEqual((front.notches, back.notches), ([], []))
        self.assertMirrored(g)

    def test_concave_piece_refuses_line_that_leaves_cloth(self):
        g = doc.new_garment("g")
        # U-shaped piece with a notch at the top.
        u = editing.add_polygon(g, "U", [
            (0.0, 0.0), (0.4, 0.0), (0.4, 0.4), (0.3, 0.4),
            (0.3, 0.15), (0.1, 0.15), (0.1, 0.4), (0.0, 0.4),
        ])
        before = doc.dumps(g)
        # Bridging across the top cutout leaves the piece even though both ends attach.
        with self.assertRaises(EditError):
            lines.add_line(g, u.id, [(u.outline[7].id, 0.2), (u.outline[1].id, 0.8)])
        self.assertEqual(doc.dumps(g), before)
        # Staying inside the bottom leg works.
        lines.add_line(g, u.id, [(u.outline[7].id, 0.9), (u.outline[1].id, 0.1)])
        doc.validate(g)

    def test_pick_internal_line(self):
        g = doc.new_garment("g")
        front = editing.add_rectangle(g, "Front", (0.0, 0.0), (0.5, 0.6))
        line_id = lines.add_line(g, front.id, [(0.1, 0.2), (0.4, 0.2)])
        hit = picking.pick(g, (0.25, 0.203), 0.01, kinds=("line", "piece"))
        self.assertEqual((hit.kind, hit.id, hit.piece), ("line", line_id, front.id))
        hit_piece = picking.pick(g, (0.25, 0.4), 0.01, kinds=("line", "piece"))
        self.assertEqual((hit_piece.kind, hit_piece.id), ("piece", front.id))
        # Default kinds still prefers edge over line.
        hit_edge = picking.pick(g, (0.25, 0.203), 0.01)
        self.assertEqual(hit_edge.kind, "edge")

    def test_attachment_at_roundoff_distance_does_not_leave_a_partial_edit(self):
        g = doc.new_garment("g")
        piece = editing.add_rectangle(g, "Panel", (0, 0), (1.3, 1.3))
        before = doc.dumps(g)
        fraction = np.nextafter(1 - editing.MIN_LENGTH / 1.3, 0)
        try:
            lines.add_line(g, piece.id, [
                (piece.outline[0].id, .25), (.65, .65), (piece.outline[1].id, fraction)])
        except EditError:
            self.assertEqual(doc.dumps(g), before)
        doc.validate(g)

    def test_piece_picking_does_not_solve_nearest_points_on_curves(self):
        g = doc.new_garment("g")
        piece = editing.add_ellipse(g, "Oval", (0, 0), (.5, .6))
        for i in range(12):
            x = .12 + i * .02
            lines.add_ellipse(g, piece.id, (x, .25), (x + .01, .27))
        with patch.object(curves, "nearest", side_effect=AssertionError("unneeded curve solve")):
            hit = picking.pick(g, (.25, .3), .01, kinds=("piece",))
        self.assertEqual(hit.id, piece.id)

    def test_line_behind_another_piece_does_not_intercept_its_clicks(self):
        g = doc.new_garment("g")
        bottom = editing.add_rectangle(g, "Bottom", (0, 0), (.5, .6))
        lines.add_line(g, bottom.id, [(.1, .2), (.4, .2)])
        top = editing.add_rectangle(g, "Top", (0, 0), (.5, .6))
        hit = picking.pick(g, (.25, .2), .01, kinds=("line", "piece"))
        self.assertEqual((hit.kind, hit.id), ("piece", top.id))

    def test_preview_reuses_unchanged_curves_and_refreshes_edited_curves(self):
        g = doc.new_garment("g")
        piece = editing.add_ellipse(g, "Oval", (0, 0), (.5, .6))
        for i in range(12):
            x = .12 + i * .02
            lines.add_ellipse(g, piece.id, (x, .25), (x + .01, .27))
        places = [(.15, .15), (.35, .15)]
        lines.check_line(g, piece.id, places)
        with patch.object(curves, "flatten", wraps=curves.flatten) as flatten:
            lines.check_line(g, piece.id, places)
            self.assertEqual(flatten.call_count, 0)
            editing.bend_edge(g, piece.outline[0].id, .5, (.001, .001))
            lines.check_line(g, piece.id, places)
            self.assertGreater(flatten.call_count, 0)

    def test_line_picking_only_solves_curves_within_reach(self):
        g = doc.new_garment("g")
        piece = editing.add_rectangle(g, "Panel", (0, 0), (.5, .6))
        for i in range(12):
            x = .12 + i * .02
            lines.add_ellipse(g, piece.id, (x, .25), (x + .01, .27))
        with patch.object(curves, "nearest", wraps=curves.nearest) as nearest:
            hit = picking.pick(g, (.125, .25), .001, kinds=("line",))
            self.assertEqual(hit.id, piece.lines[0].id)
            self.assertLessEqual(nearest.call_count, 4)

    def test_split_attachments_preserve_seams_and_notches_from_either_partner(self):
        for side in (0, 1):
            with self.subTest(side=side):
                g = mirrored_panels()
                piece = g.pieces[side]
                edge = piece.outline[1]
                lines.add_notch(g, edge.id, .2)
                lines.add_notch(g, edge.id, .8)
                original_notches = {n.id: curves.evaluate(editing.edge_curve(p, g.edge_owners()[n.edge][1]),
                    curves.fraction_to_t(editing.edge_curve(p, g.edge_owners()[n.edge][1]), n.position))
                    for p in g.pieces for n in p.notches}
                lines.add_line(g, piece.id, [(edge.id, .3),
                    editing.to_table(piece, (.25 if side == 0 else -.25, .3)), (edge.id, .7)])
                self.assertMirrored(g)
                self.assertEqual(len(g.seams), 2)
                self.assertEqual([len(s.a) for s in g.seams], [3, 1])
                self.assertEqual([len(s.b) for s in g.seams], [3, 1])
                for p in g.pieces:
                    for notch in p.notches:
                        curve = editing.edge_curve(p, g.edge_owners()[notch.edge][1])
                        self.assertClose(curves.evaluate(curve, curves.fraction_to_t(curve, notch.position)),
                                         original_notches[notch.id])


if __name__ == "__main__":
    unittest.main()
