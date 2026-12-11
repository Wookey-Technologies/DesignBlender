# SPDX-License-Identifier: Apache-2.0
import copy
import itertools
import math
import unittest

import numpy as np

from designblender.core import curves, document as doc, editing, lines, mirroring, placement, polylines, sewing, shaping
from designblender.core.editing import EditError
from samples import add_rectangle, pair_up, two_panels
from small_details import pattern


def mirrored_panels():
    """two_panels() as a shape-linked pair with true mirror geometry."""
    g = two_panels()
    pair_up(g)
    editing._mirror_geometry(g, g.pieces[0])
    return g


def reverse_outline(piece):
    """Flip the winding of a piece's outline in place."""
    piece.outline = [
        doc.Edge(e.id, e.end, e.start, e.end_handle, e.start_handle)
        for e in reversed(piece.outline)
    ]


def add_internal_line(g, piece, coords, closed=False, hole=False, attach_ends=None):
    """Add an internal line. `attach_ends` may map 0 or -1 to existing point IDs."""
    attach_ends = attach_ends or {}
    ids = []
    for idx, coord in enumerate(coords):
        if idx in attach_ends:
            ids.append(attach_ends[idx])
        elif idx == len(coords) - 1 and -1 in attach_ends:
            ids.append(attach_ends[-1])
        else:
            pid = g.new_id("point")
            piece.points[pid] = (float(coord[0]), float(coord[1]))
            ids.append(pid)
    ends = ids[1:] + ids[:1] if closed else ids[1:]
    edges = [doc.Edge(g.new_id("edge"), a, b) for a, b in zip(ids, ends)]
    line = doc.InternalLine(g.new_id("line"), edges, closed=closed, hole=hole)
    piece.lines.append(line)
    return line


def add_linked_line(g, piece, coords, closed=False, hole=False, attach_ends=None):
    """Add an internal line to a shape-linked piece and its partner."""
    attach_ends = attach_ends or {}
    pair, partner = editing.linked_partner(g, piece)
    ids_map = editing._partner_ids(pair, piece)
    line = add_internal_line(g, piece, coords, closed=closed, hole=hole, attach_ends=attach_ends)
    p_attach = {k: ids_map[v] for k, v in attach_ends.items()}
    mirrored = [(-x, y) for x, y in coords]
    p_line = add_internal_line(g, partner, mirrored, closed=closed, hole=hole, attach_ends=p_attach)
    # Match points, edges, and line IDs.
    own_pts = [e.start for e in line.edges] + ([] if closed else [line.edges[-1].end])
    p_pts = [e.start for e in p_line.edges] + ([] if closed else [p_line.edges[-1].end])
    for a, b in zip(own_pts, p_pts):
        editing._match(pair, piece, a, b)
    for a, b in zip(line.edges, p_line.edges):
        editing._match(pair, piece, a.id, b.id)
    editing._match(pair, piece, line.id, p_line.id)
    editing._mirror_geometry(g, piece)
    doc.validate(g)
    return line, p_line


def piece_area(piece):
    return shaping._piece_area(piece)


def edge_position(g, edge_id, fraction):
    piece, edge = g.edge_owners()[edge_id]
    c = editing.edge_curve(piece, edge)
    return curves.evaluate(c, float(curves.fraction_to_t(c, fraction)))


class ShapingTest(unittest.TestCase):
    def assertClose(self, a, b, tol=1e-9):
        np.testing.assert_allclose(a, b, rtol=0, atol=tol)

    def assertAllPairsMirrored(self, g):
        for pair in g.pairs:
            if not pair.shape:
                continue
            a, b = g.piece(pair.a), g.piece(pair.b)
            self.assertEqual(len(a.outline), len(b.outline))
            b_edges = {e.id: e for e in doc.piece_edges(b)}
            for edge in doc.piece_edges(a):
                self.assertClose(
                    editing.edge_curve(a, edge) * (-1, 1),
                    editing.edge_curve(b, b_edges[pair.match[edge.id]]),
                    tol=1e-9,
                )


class DartTest(ShapingTest):
    def test_straight_edge_dart_area_seam_and_notches(self):
        g = two_panels()
        front, back = g.pieces
        # Add seam on bottom edge (reversed) and notches before, inside, and after opening.
        bottom = front.outline[0]
        g.seams.append(
            doc.Seam(g.new_id("seam"), [doc.Span(bottom.id, 0.9, 0.1)], [doc.Span(back.outline[0].id, 0.0, 0.8)])
        )
        n_before = doc.Notch(g.new_id("notch"), bottom.id, 0.2)
        n_inside = doc.Notch(g.new_id("notch"), bottom.id, 0.5)
        n_after = doc.Notch(g.new_id("notch"), bottom.id, 0.8)
        front.notches.extend([n_before, n_inside, n_after])
        pos_before = edge_position(g, n_before.edge, n_before.position)
        pos_after = edge_position(g, n_after.edge, n_after.position)
        area_before = piece_area(front)

        width, depth = 0.06, 0.14
        seam_id = shaping.add_dart(g, bottom.id, 0.5, width, depth)
        doc.validate(g)

        self.assertAlmostEqual(piece_area(front), area_before - width * depth / 2.0, places=9)
        self.assertEqual(len(front.outline), 7)

        # Dart seam sews the two legs from opening to tip.
        dart_seam = next(s for s in g.seams if s.id == seam_id)
        self.assertEqual(len(dart_seam.a), 1)
        self.assertEqual(len(dart_seam.b), 1)
        self.assertClose(edge_position(g, dart_seam.a[0].edge, dart_seam.a[0].start), (0.22, 0.0))
        self.assertClose(edge_position(g, dart_seam.b[0].edge, dart_seam.b[0].start), (0.28, 0.0))
        self.assertClose(edge_position(g, dart_seam.a[0].edge, dart_seam.a[0].end), (0.25, depth))
        self.assertClose(edge_position(g, dart_seam.b[0].edge, dart_seam.b[0].end), (0.25, depth))

        # Reversed seam on bottom edge keeps the two remaining stretches in reversed order.
        bottom_seam = g.seams[2]
        self.assertEqual(len(bottom_seam.a), 2)
        self.assertClose(edge_position(g, bottom_seam.a[0].edge, bottom_seam.a[0].start), (0.45, 0.0))
        self.assertClose(edge_position(g, bottom_seam.a[0].edge, bottom_seam.a[0].end), (0.28, 0.0))
        self.assertClose(edge_position(g, bottom_seam.a[1].edge, bottom_seam.a[1].start), (0.22, 0.0))
        self.assertClose(edge_position(g, bottom_seam.a[1].edge, bottom_seam.a[1].end), (0.05, 0.0))

        # Notch in opening removed; outer notches stay at the exact same cloth positions.
        self.assertEqual([n.id for n in front.notches], [n_before.id, n_after.id])
        self.assertClose(edge_position(g, front.notches[0].edge, front.notches[0].position), pos_before)
        self.assertClose(edge_position(g, front.notches[1].edge, front.notches[1].position), pos_after)

    def test_dart_drops_seam_wholly_inside_opening_and_supports_two_darts(self):
        g = two_panels()
        front, back = g.pieces
        bottom = front.outline[0]
        inside_seam = doc.Seam(g.new_id("seam"), [doc.Span(bottom.id, 0.48, 0.52)], [doc.Span(back.outline[0].id, 0.0, 0.1)])
        g.seams.append(inside_seam)
        shaping.add_dart(g, bottom.id, 0.5, 0.06, 0.10)
        doc.validate(g)
        self.assertNotIn(inside_seam.id, [s.id for s in g.seams])
        # Second dart on the remaining stub of the same edge.
        shaping.add_dart(g, bottom.id, 0.5, 0.04, 0.08)
        doc.validate(g)
        self.assertAlmostEqual(piece_area(front), 0.3 - 0.06 * 0.10 / 2.0 - 0.04 * 0.08 / 2.0, places=9)

    def test_dart_on_clockwise_outline_and_curved_edge(self):
        g = doc.new_garment("CW")
        piece = add_rectangle(g, "Front", 0.4, 0.5)
        reverse_outline(piece)
        editing.set_curved(g, piece.outline[0].id, True)
        # Reversed outline[0] runs (0, 0) -> (0, 0.5); bow gently outward.
        editing.set_handles(g, piece.outline[0].id, (-0.02, 0.15), (-0.02, -0.15))
        area_before = piece_area(piece)

        seam_id = shaping.add_dart(g, piece.outline[0].id, 0.5, 0.04, 0.10)
        doc.validate(g)
        self.assertLess(piece_area(piece), area_before)
        # Dart tip must be inside the piece (x > 0 on left edge or x < 0.4 on right edge).
        dart_seam = next(s for s in g.seams if s.id == seam_id)
        tip = edge_position(g, dart_seam.a[0].edge, dart_seam.a[0].end)
        self.assertGreater(tip[0], 0.0)
        self.assertLess(tip[0], 0.4)

    def test_dart_mirrors_on_linked_pair(self):
        for side_idx in (0, 1):
            g = mirrored_panels()
            piece = g.pieces[side_idx]
            edge_id = piece.outline[1].id
            n_a = doc.Notch(g.new_id("notch"), g.pieces[0].outline[1].id, 0.5)
            n_b = doc.Notch(g.new_id("notch"), g.pieces[1].outline[1].id, 0.5)
            g.pieces[0].notches.append(n_a)
            g.pieces[1].notches.append(n_b)
            g.pairs[0].match[n_a.id] = n_b.id
            doc.validate(g)

            shaping.add_dart(g, edge_id, 0.5, 0.04, 0.12)
            doc.validate(g)
            self.assertAllPairsMirrored(g)
            self.assertEqual(len(g.pieces[0].notches), 0)
            self.assertEqual(len(g.pieces[1].notches), 0)
            # Original 2 side seams + 2 dart seams (one per partner).
            self.assertEqual(len(g.seams), 4)

    def test_dart_errors_leave_garment_unchanged(self):
        g = two_panels()
        front = g.pieces[0]
        edge_id = front.outline[0].id
        line = add_internal_line(g, front, [(0.1, 0.1), (0.4, 0.1)])
        before = doc.dumps(g)

        bad_calls = [
            lambda: shaping.add_dart(g, edge_id, 0.5, 0.6, 0.1),     # wider than edge
            lambda: shaping.add_dart(g, edge_id, 0.05, 0.1, 0.1),    # opening overflows start
            lambda: shaping.add_dart(g, edge_id, 0.5, 0.04, 0.7),    # tip leaves piece
            lambda: shaping.add_dart(g, edge_id, 0.5, 0.04, 0.2),    # crosses internal line at y=0.1
            lambda: shaping.add_dart(g, edge_id, 0.5, -0.04, 0.05),  # negative width
            lambda: shaping.add_dart(g, edge_id, 0.5, 0.04, 0.0),    # zero depth
            lambda: shaping.add_dart(g, edge_id, 0.5, math.nan, 0.05),
            lambda: shaping.add_dart(g, edge_id, 0.0, 0.04, 0.05),   # position at end
            lambda: shaping.add_dart(g, line.edges[0].id, 0.5, 0.04, 0.05),  # internal edge
        ]
        for call in bad_calls:
            with self.assertRaises(EditError):
                call()
            self.assertEqual(doc.dumps(g), before)


class DiamondDartTest(ShapingTest):
    def test_diamond_dart_area_rotation_and_seam(self):
        g = doc.new_garment("Diamond")
        piece = add_rectangle(g, "Front", 0.5, 0.6)
        editing.move_pieces(g, [piece.id], (0.3, 0.2))
        editing.rotate_pieces(g, [piece.id], 0.4, (0.3, 0.2))
        area_before = piece_area(piece)

        table_center = editing.to_table(piece, (0.25, 0.3))
        line_id = shaping.add_diamond_dart(g, piece.id, table_center, 0.04, 0.16, angle=0.2)
        doc.validate(g)

        self.assertAlmostEqual(piece_area(piece), area_before - 0.04 * 0.16 / 2.0, places=9)
        line = next(l for l in piece.lines if l.id == line_id)
        self.assertTrue(line.closed and line.hole)
        self.assertEqual(len(line.edges), 4)
        self.assertEqual(len(g.seams), 1)
        seam = g.seams[0]
        self.assertAlmostEqual(sewing.side_length(g, seam.a), sewing.side_length(g, seam.b), places=9)

    def test_diamond_dart_mirrors_on_linked_pair(self):
        g = mirrored_panels()
        shaping.add_diamond_dart(g, g.pieces[1].id, (-0.25, 0.3), 0.04, 0.15, angle=0.1)
        doc.validate(g)
        self.assertAllPairsMirrored(g)
        self.assertEqual(len(g.pieces[0].lines), 1)
        self.assertEqual(len(g.pieces[1].lines), 1)

    def test_diamond_dart_errors_leave_garment_unchanged(self):
        g = two_panels()
        front = g.pieces[0]
        shaping.add_diamond_dart(g, front.id, (0.25, 0.3), 0.04, 0.14)
        before = doc.dumps(g)
        for call in (
            lambda: shaping.add_diamond_dart(g, front.id, (0.01, 0.3), 0.04, 0.1),  # leaves outline
            lambda: shaping.add_diamond_dart(g, front.id, (0.26, 0.3), 0.04, 0.1),  # overlaps existing hole
            lambda: shaping.add_diamond_dart(g, front.id, (0.25, 0.3), 0.0, 0.1),
            lambda: shaping.add_diamond_dart(g, front.id, (0.25, 0.3), 0.04, -0.1),
            lambda: shaping.add_diamond_dart(g, front.id, (0.25, math.inf), 0.04, 0.1),
            lambda: shaping.add_diamond_dart(g, "piece-999", (0.25, 0.3), 0.04, 0.1),
        ):
            with self.assertRaises(EditError):
                call()
            self.assertEqual(doc.dumps(g), before)

    def test_diamond_dart_on_cw_outline(self):
        g = doc.new_garment("CW")
        piece = add_rectangle(g, "Front", 0.5, 0.6)
        reverse_outline(piece)
        area_before = piece_area(piece)
        shaping.add_diamond_dart(g, piece.id, (0.25, 0.3), 0.05, 0.18, angle=0.3)
        doc.validate(g)
        self.assertAlmostEqual(piece_area(piece), area_before - 0.05 * 0.18 / 2.0, places=9)


class CutTest(ShapingTest):
    def test_cut_uses_an_unused_piece_name(self):
        g = doc.new_garment("Cut names")
        piece = add_rectangle(g, "Front", 0.4, 0.5)
        add_rectangle(g, "Front 2", 0.2, 0.3)
        line = add_internal_line(
            g, piece, [(0, 0), (0, 0)],
            attach_ends={0: piece.outline[0].start, -1: piece.outline[2].start},
        )
        _, new_id = shaping.cut(g, line.id)
        self.assertEqual(g.piece(new_id).name, "Front 3")

    def test_open_cut_preserves_area_ids_seams_lines_and_placement(self):
        g = two_panels()
        front, back = g.pieces
        guide = doc.Guide(g.new_id("guide"), "Torso", (0.0, 0.0, 0.8), (1.0, 0.0, 0.0, 0.0), 0.7, 0.18, 0.14)
        g.guides.append(guide)
        front.grain = 0.2
        front.particle_distance = 0.015
        front.state = "frozen"
        front.layout = doc.Layout((0.4, 0.1), 0.3)
        front.placement = doc.Placement(
            guide=guide.id, around=0.5, height=0.25, tilt=0.1, wrap=0.8,
            location=(0.02, -0.01, 0.03), rotation=(1.0, 0.0, 0.0, 0.0),
        )

        # Split bottom and top edges and connect them with an open cut line.
        p_bot, _ = editing.split_edge(g, front.outline[0].id, 0.4)
        p_top, _ = editing.split_edge(g, front.outline[3].id, 0.6)
        cut_line = add_internal_line(g, front, [(0.0, 0.0), (0.0, 0.0)], attach_ends={0: p_bot, -1: p_top})

        # Add lines on both sides: one sharing p_bot, one hole on the left, notches on both sides.
        right_line = add_internal_line(g, front, [(0.0, 0.0), (0.35, 0.3)], attach_ends={0: p_bot})
        left_hole = add_internal_line(
            g, front, [(0.05, 0.2), (0.15, 0.2), (0.15, 0.3), (0.05, 0.3)], closed=True, hole=True
        )
        front.notches.append(doc.Notch(g.new_id("notch"), front.outline[2].id, 0.5))  # right side
        front.notches.append(doc.Notch(g.new_id("notch"), front.outline[5].id, 0.5))  # left side
        doc.validate(g)

        area_before = piece_area(front)
        table_corners_before = {
            e.id: editing.to_table(front, editing.edge_curve(front, e))
            for e in front.outline
        }
        world_sample_before = placement.positions(g, front, [(0.1, 0.25), (0.35, 0.4)])

        kept_id, new_id = shaping.cut(g, cut_line.id, sew=True)
        doc.validate(g)

        self.assertEqual(kept_id, front.id)
        kept, added = g.piece(kept_id), g.piece(new_id)
        self.assertAlmostEqual(piece_area(kept) + piece_area(added), area_before, places=9)

        # Metadata and 3D placement match identically on both halves.
        for piece in (kept, added):
            self.assertEqual(piece.grain, 0.2)
            self.assertEqual(piece.particle_distance, 0.015)
            self.assertEqual(piece.state, "frozen")
            self.assertEqual(piece.placement, front.placement)
            self.assertClose(placement.positions(g, piece, [(0.1, 0.25), (0.35, 0.4)]), world_sample_before)

        # Every original outline edge kept its ID and table-space geometry.
        owners = g.edge_owners()
        for eid, expected_curve in table_corners_before.items():
            owner_piece, owner_edge = owners[eid]
            self.assertIn(owner_piece.id, (kept_id, new_id))
            self.assertClose(editing.to_table(owner_piece, editing.edge_curve(owner_piece, owner_edge)), expected_curve)

        # Internal lines, holes, and notches moved to their respective sides.
        self.assertEqual([l.id for l in kept.lines], [right_line.id])
        self.assertEqual([l.id for l in added.lines], [left_hole.id])
        self.assertEqual(len(kept.notches), 1)
        self.assertEqual(len(added.notches), 1)

        # Cut edges were sewn back together (2 original seams + 1 cut seam).
        self.assertEqual(len(g.seams), 3)
        cut_seam = g.seams[-1]
        self.assertAlmostEqual(sewing.side_length(g, cut_seam.a), 0.6, places=9)
        self.assertAlmostEqual(sewing.side_length(g, cut_seam.b), 0.6, places=9)

    def test_open_cut_without_sewing_and_cw_winding(self):
        g = doc.new_garment("CW")
        piece = add_rectangle(g, "Front", 0.4, 0.5)
        reverse_outline(piece)
        p0 = piece.outline[0].start
        p2 = piece.outline[2].start
        cut_line = add_internal_line(g, piece, [(0, 0), (0, 0)], attach_ends={0: p0, -1: p2})
        area_before = piece_area(piece)

        kept_id, new_id = shaping.cut(g, cut_line.id, sew=False)
        doc.validate(g)
        self.assertEqual(len(g.seams), 0)
        self.assertAlmostEqual(piece_area(g.piece(kept_id)) + piece_area(g.piece(new_id)), area_before, places=9)

    def test_closed_cut_creates_hole_and_inner_piece(self):
        g = doc.new_garment("ClosedCut")
        piece = add_rectangle(g, "Front", 0.5, 0.6)
        cut_line = add_internal_line(
            g, piece, [(0.1, 0.1), (0.4, 0.1), (0.4, 0.5), (0.1, 0.5)], closed=True, hole=False
        )
        inner_mark = add_internal_line(g, piece, [(0.2, 0.2), (0.3, 0.4)])
        outer_mark = add_internal_line(g, piece, [(0.03, 0.1), (0.03, 0.4)])
        area_before = piece_area(piece)

        kept_id, new_id = shaping.cut(g, cut_line.id, sew=True)
        doc.validate(g)

        kept, inner = g.piece(kept_id), g.piece(new_id)
        self.assertTrue(cut_line.hole)
        self.assertAlmostEqual(piece_area(inner), 0.3 * 0.4, places=9)
        self.assertAlmostEqual(piece_area(kept), area_before - 0.3 * 0.4, places=9)
        self.assertEqual({l.id for l in kept.lines}, {cut_line.id, outer_mark.id})
        self.assertEqual([l.id for l in inner.lines], [inner_mark.id])
        self.assertEqual(len(g.seams), 1)
        self.assertAlmostEqual(sewing.side_length(g, g.seams[0].a), 1.4, places=9)
        self.assertAlmostEqual(sewing.side_length(g, g.seams[0].b), 1.4, places=9)

    def test_cut_links_new_pieces_on_paired_garment(self):
        for closed in (False, True):
            for side_idx in (0, 1):
                g = mirrored_panels()
                piece = g.pieces[side_idx]
                sign = 1.0 if side_idx == 0 else -1.0
                if closed:
                    line, _ = add_linked_line(
                        g, piece,
                        [(sign * 0.1, 0.1), (sign * 0.4, 0.1), (sign * 0.4, 0.5), (sign * 0.1, 0.5)],
                        closed=True,
                    )
                    add_linked_line(g, piece, [(sign * 0.2, 0.2), (sign * 0.3, 0.4)])
                else:
                    p_bot, _ = editing.split_edge(g, piece.outline[0].id, 0.5)
                    p_top, _ = editing.split_edge(g, piece.outline[3].id, 0.5)
                    line, _ = add_linked_line(
                        g, piece, [(0, 0), (sign * 0.22, 0.3), (0, 0)], attach_ends={0: p_bot, -1: p_top}
                    )
                    editing.set_curved(g, line.edges[0].id, True)
                    editing.set_handles(g, line.edges[0].id, (sign * 0.02, 0.1), (-sign * 0.01, -0.1))
                    # Line attached to cut endpoint on the new-piece side.
                    add_linked_line(g, piece, [(0, 0), (sign * 0.1, 0.3)], attach_ends={0: p_bot})

                kept_id, new_id = shaping.cut(g, line.id, sew=True)
                doc.validate(g)
                self.assertEqual(len(g.pieces), 4)
                self.assertEqual(len(g.pairs), 2)
                self.assertIsNotNone(editing.linked_partner(g, g.piece(kept_id)))
                self.assertIsNotNone(editing.linked_partner(g, g.piece(new_id)))
                self.assertAllPairsMirrored(g)

    def test_cut_refuses_touching_in_middle(self):
        g = doc.new_garment("TouchMid")
        piece = add_rectangle(g, "Front", 0.5, 0.6)
        p_bot, _ = editing.split_edge(g, piece.outline[0].id, 0.5)
        p_top, _ = editing.split_edge(g, piece.outline[3].id, 0.5)
        cut_line = add_internal_line(
            g, piece, [(0.25, 0.0), (0.25, 0.3), (0.25, 0.6)], attach_ends={0: p_bot, -1: p_top}
        )
        mid_pt = cut_line.edges[0].end
        add_internal_line(g, piece, [(0.25, 0.3), (0.1, 0.3)], attach_ends={0: mid_pt})
        before = doc.dumps(g)
        with self.assertRaises(EditError):
            shaping.cut(g, cut_line.id)
        self.assertEqual(doc.dumps(g), before)

    def test_cut_errors_leave_garment_unchanged(self):
        g = doc.new_garment("BadCut")
        piece = add_rectangle(g, "Front", 0.5, 0.6)
        p_bot, _ = editing.split_edge(g, piece.outline[0].id, 0.5)
        p_top, _ = editing.split_edge(g, piece.outline[3].id, 0.5)
        unattached = add_internal_line(g, piece, [(0.1, 0.1), (0.4, 0.5)])
        hole = add_internal_line(g, piece, [(0.1, 0.2), (0.4, 0.2), (0.4, 0.4), (0.1, 0.4)], closed=True, hole=True)
        crossing = add_internal_line(g, piece, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})
        before = doc.dumps(g)

        for bad in (unattached.id, hole.id, crossing.id, "line-999"):
            with self.assertRaises(EditError):
                shaping.cut(g, bad)
            self.assertEqual(doc.dumps(g), before)


class CutGapTest(ShapingTest):
    """The Cut tool slides the sides apart on the table, so both new edges can be picked."""

    def outline(self, piece):
        return editing.to_table(piece, lines._path(piece, piece.outline))

    def distance(self, a, b):
        a, b = self.outline(a), self.outline(b)
        if polylines.contains(a, b[:1])[0] or polylines.contains(b, a[:1])[0]:
            return 0.0
        i, j = (m.ravel() for m in np.mgrid[:len(a) - 1, :len(b) - 1])
        return float(polylines.segment_distance(a[i], a[i + 1], b[j], b[j + 1]).min())

    def across(self, g, piece, fraction):
        """A straight line from the bottom edge to the top edge."""
        return lines.add_line(g, piece.id, [(piece.outline[0].id, fraction), (piece.outline[2].id, 1 - fraction)])

    def test_the_smaller_side_moves_straight_away_and_only_on_the_table(self):
        for factor in (.05, 1, 20):  # a doll, a person, an elephant
            for fraction in (.2, .8):
                with self.subTest(factor=factor, fraction=fraction):
                    g = doc.new_garment("Cut gap")
                    piece = add_rectangle(g, "Panel", .4 * factor, .6 * factor)
                    piece.layout = doc.Layout((.3, -.1), .7)
                    piece.placement = doc.Placement(location=(.1, .2, .9))
                    line = self.across(g, piece, fraction)
                    plain = copy.deepcopy(g)
                    ids = shaping.cut(plain, line)
                    self.assertEqual(shaping.cut(g, line, gap=True), ids)
                    moved = [p for p, q in zip(g.pieces, plain.pieces) if p.layout != q.layout]
                    self.assertEqual(moved, [min(g.pieces, key=piece_area)])
                    self.assertAlmostEqual(self.distance(*g.pieces), .02 * np.hypot(.32, .6) * factor)
                    # Straight away from the cut, which runs along the panel's own Y.
                    offset = np.subtract(moved[0].layout.position, (.3, -.1)) @ editing._rotation(.7)
                    self.assertAlmostEqual(offset[1], 0)
                    for p, q in zip(g.pieces, plain.pieces):
                        p.layout = q.layout
                    self.assertEqual(g, plain, "something other than the table layout changed")

    def test_a_piece_cut_out_of_the_middle_moves_past_the_outline(self):
        g = doc.new_garment("Cutout gap")
        piece = add_rectangle(g, "Panel", .4, .6)
        before = copy.deepcopy(piece.layout)
        line = lines.add_ellipse(g, piece.id, (.25, .2), (.35, .3))
        _, new = shaping.cut(g, line, gap=True)
        self.assertEqual(piece.layout, before)
        self.assertGreater(self.distance(piece, g.piece(new)), .005)
        low, high = self.outline(g.piece(new)).min(0), self.outline(g.piece(new)).max(0)
        self.assertGreater(low[0], .4)  # the nearest side
        self.assertAlmostEqual((low[1] + high[1]) / 2, .25)

    def test_a_deep_scoop_moves_until_its_sides_are_apart_too(self):
        g = doc.new_garment("Scoop gap")
        piece = add_rectangle(g, "Panel", .4, .6)
        top = piece.outline[2]
        line = lines.add_line(g, piece.id, [(top.id, .3), (.28, .4), (.12, .4), (top.id, .7)])
        shaping.cut(g, line, gap=True)
        self.assertGreater(self.distance(*g.pieces), .005)

    def test_linked_halves_move_as_mirror_images(self):
        for fraction in (.3, .5, .7):
            with self.subTest(fraction=fraction):
                g = doc.new_garment("Linked gap")
                piece = add_rectangle(g, "Left", .4, .6)
                mirroring.mirror_copy(g, [piece.id])
                shaping.cut(g, self.across(g, piece, fraction), gap=True)
                a, b, c, d = g.pieces
                middle = (.8 + .05) / 2
                for own, other in ((a, b), (c, d)):
                    x, y = own.layout.position
                    np.testing.assert_allclose(other.layout.position, (2 * middle - x, y), atol=1e-12)
                for first, second in itertools.combinations(g.pieces, 2):
                    self.assertGreater(self.distance(first, second), .005)

    def test_repeated_cuts_beside_a_close_neighbor_leave_every_piece_apart(self):
        for order in itertools.permutations((.1, .2, .3)):
            with self.subTest(order=order):
                g = doc.new_garment("Strips")
                piece = add_rectangle(g, "Panel", .4, .6)
                neighbor = add_rectangle(g, "Neighbor", .2, .6)
                neighbor.layout.position = (-.205, 0)
                ids = []
                for x in order:
                    ends = []
                    for y in (0, .6):  # an earlier line may have split these edges
                        for edge in piece.outline:
                            (x0, y0), (x1, y1) = piece.points[edge.start], piece.points[edge.end]
                            if y0 == y1 == y and min(x0, x1) < x < max(x0, x1):
                                ends.append((edge.id, (x - x0) / (x1 - x0)))
                    ids.append(lines.add_line(g, piece.id, ends))
                for line in ids:
                    shaping.cut(g, line, gap=True)
                self.assertEqual(len(g.pieces), 5)
                for first, second in itertools.combinations(g.pieces, 2):
                    self.assertGreater(self.distance(first, second), .0015, (first.name, second.name))

    def test_linked_cut_checks_the_neighbor_only_on_the_mirrored_side(self):
        for factor in (.05, 1, 20):
            for cut_right in (False, True):
                with self.subTest(factor=factor, cut_right=cut_right):
                    g = doc.new_garment("Linked cut beside a neighbor")
                    piece = add_rectangle(g, "Left", .4 * factor, .6 * factor)
                    line = self.across(g, piece, .2)
                    right = mirroring.mirror_copy(g, [piece.id], gap=.05 * factor)[0]
                    neighbor = add_rectangle(g, "Neighbor", .2 * factor, .6 * factor)
                    neighbor.layout.position = (.855 * factor, 0)
                    line = right.lines[0].id if cut_right else line
                    shaping.cut(g, line, gap=True)
                    for first, second in itertools.combinations(g.pieces, 2):
                        self.assertGreater(self.distance(first, second), .001 * factor, (first.name, second.name))


class SpreadTest(ShapingTest):
    def test_parallel_and_wedge_spread_area_smaller_side_and_seams(self):
        g = two_panels()
        front, back = g.pieces
        # Add seam across the entire top edge and bottom edge.
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(front.outline[2].id)], [doc.Span(back.outline[2].id)]))
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(front.outline[0].id, 1.0, 0.0)], [doc.Span(back.outline[0].id)]))

        # Slash at x = 0.15 (left strip width 0.15 is smaller than right strip width 0.35).
        p_bot, _ = editing.split_edge(g, front.outline[0].id, 0.3)
        p_top, _ = editing.split_edge(g, front.outline[3].id, 0.7)
        slash = add_internal_line(g, front, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})
        right_corner = front.outline[1].end
        right_before = front.points[right_corner]
        left_corner = front.outline[0].start
        left_before = front.points[left_corner]
        area_before = piece_area(front)

        # Parallel spread: start=0.05, end=0.05
        shaping.spread(g, slash.id, 0.05, 0.05)
        doc.validate(g)
        self.assertEqual(len(front.lines), 0)
        self.assertAlmostEqual(piece_area(front), area_before + 0.05 * 0.6, places=9)
        # Larger right side stayed still; smaller left side moved left by 0.05.
        self.assertClose(front.points[right_corner], right_before)
        self.assertClose(front.points[left_corner], (left_before[0] - 0.05, left_before[1]))

        # Both top and bottom seams now cover the new gap edges and remain continuous paths.
        top_seam = g.seams[2]
        bot_seam = g.seams[3]
        self.assertEqual(len(top_seam.a), 3)
        self.assertEqual(len(bot_seam.a), 3)
        self.assertIsNotNone(sewing.side_path(g, top_seam.a))
        self.assertIsNotNone(sewing.side_path(g, bot_seam.a))
        self.assertAlmostEqual(sewing.side_length(g, top_seam.a), 0.55, places=9)
        self.assertAlmostEqual(sewing.side_length(g, bot_seam.a), 0.55, places=9)

    def test_wedge_and_unequal_spread(self):
        for start, end in ((0.0, 0.06), (0.04, 0.0), (0.02, 0.08)):
            g = doc.new_garment("Wedge")
            piece = add_rectangle(g, "Front", 0.5, 0.6)
            p_bot, _ = editing.split_edge(g, piece.outline[0].id, 0.3)
            p_top, _ = editing.split_edge(g, piece.outline[3].id, 0.7)
            slash = add_internal_line(g, piece, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})
            area_before = piece_area(piece)

            shaping.spread(g, slash.id, start, end)
            doc.validate(g)
            cos_half = math.sqrt(1.0 - ((end - start) / (2.0 * 0.6)) ** 2)
            expected_added = 0.5 * (start + end) * 0.6 * cos_half
            self.assertAlmostEqual(piece_area(piece) - area_before, expected_added, places=9)
            # Also within 0.2% of the straight-trapezoid approximation (start+end)/2 * L.
            self.assertAlmostEqual(piece_area(piece) - area_before, 0.5 * (start + end) * 0.6, delta=5e-5)

    def test_spread_cw_and_linked_pair(self):
        for side_idx in (0, 1):
            g = mirrored_panels()
            piece = g.pieces[side_idx]
            g.seams.append(
                doc.Seam(g.new_id("seam"), [doc.Span(g.pieces[0].outline[2].id)], [doc.Span(g.pieces[1].outline[2].id)])
            )
            # Curve the left outer edge so wedge spread also tests rotating handles.
            editing.set_curved(g, piece.outline[3].id, True)
            sign = 1.0 if side_idx == 0 else -1.0
            editing.set_handles(g, piece.outline[3].id, (-sign * 0.02, -0.15), (-sign * 0.02, 0.15))
            p_bot, _ = editing.split_edge(g, piece.outline[0].id, 0.3)
            p_top, _ = editing.split_edge(g, piece.outline[3].id, 0.7)
            slash, _ = add_linked_line(g, piece, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})
            # Internal line on the moving side attached to p_bot.
            add_linked_line(g, piece, [(0, 0), (sign * 0.06, 0.3)], attach_ends={0: p_bot})

            shaping.spread(g, slash.id, 0.03, 0.07)
            doc.validate(g)
            self.assertAllPairsMirrored(g)
            self.assertEqual(len(g.seams[-1].a), 3)
            self.assertEqual(len(g.seams[-1].b), 3)
            self.assertAlmostEqual(
                sewing.side_length(g, g.seams[-1].a), sewing.side_length(g, g.seams[-1].b), places=9
            )

    def test_spread_seam_ending_at_slash_not_extended(self):
        g = two_panels()
        front, back = g.pieces
        p_bot, _ = editing.split_edge(g, front.outline[0].id, 0.3)
        p_top, _ = editing.split_edge(g, front.outline[3].id, 0.7)
        # Seam on only one half of the top edge, ending at p_top (does NOT cross).
        seam = doc.Seam(g.new_id("seam"), [doc.Span(front.outline[3].id)], [doc.Span(back.outline[2].id, 0.0, 0.5)])
        g.seams.append(seam)
        slash = add_internal_line(g, front, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})
        shaping.spread(g, slash.id, 0.0, 0.05)
        doc.validate(g)
        self.assertEqual(len(seam.a), 1)

    def test_spread_curved_allowed_vs_overlapping_refused(self):
        # Gentle curve opens cleanly with parallel spread.
        g = doc.new_garment("GentleCurve")
        piece = add_rectangle(g, "Front", 0.5, 0.6)
        p_bot, _ = editing.split_edge(g, piece.outline[0].id, 0.3)
        p_top, _ = editing.split_edge(g, piece.outline[3].id, 0.7)
        slash = add_internal_line(g, piece, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})
        editing.set_curved(g, slash.edges[0].id, True)
        editing.set_handles(g, slash.edges[0].id, (0.03, 0.2), (0.03, -0.2))
        area_before = piece_area(piece)
        shaping.spread(g, slash.id, 0.04, 0.04)
        doc.validate(g)
        self.assertGreater(piece_area(piece), area_before)

        # Hooked/bent line whose moving part swings into the still part is refused.
        g2 = doc.new_garment("BentOverlap")
        p2 = add_rectangle(g2, "Front", 0.5, 0.6)
        pb, _ = editing.split_edge(g2, p2.outline[0].id, 0.3)
        pt, _ = editing.split_edge(g2, p2.outline[3].id, 0.7)
        # Zig-zag with a horizontal shelf protruding into the moving side.
        hook = add_internal_line(
            g2, p2, [(0.15, 0.0), (0.15, 0.3), (0.05, 0.3), (0.05, 0.35), (0.15, 0.35), (0.15, 0.6)],
            attach_ends={0: pb, -1: pt},
        )
        before = doc.dumps(g2)
        with self.assertRaises(EditError):
            shaping.spread(g2, hook.id, 0.04, 0.04)
        self.assertEqual(doc.dumps(g2), before)

    def test_spread_errors_leave_garment_unchanged(self):
        g = doc.new_garment("BadSpread")
        piece = add_rectangle(g, "Front", 0.5, 0.6)
        p_bot, _ = editing.split_edge(g, piece.outline[0].id, 0.3)
        p_top, _ = editing.split_edge(g, piece.outline[3].id, 0.7)
        slash = add_internal_line(g, piece, [(0, 0), (0, 0)], attach_ends={0: p_bot, -1: p_top})
        before = doc.dumps(g)
        for call in (
            lambda: shaping.spread(g, slash.id, 0.0, 0.0),
            lambda: shaping.spread(g, slash.id, -0.02, 0.02),
            lambda: shaping.spread(g, slash.id, 0.0, 1.5),  # > 2 * chord length
            lambda: shaping.spread(g, slash.id, math.nan, 0.02),
        ):
            with self.assertRaises(EditError):
                call()
            self.assertEqual(doc.dumps(g), before)


class OffsetOutlineTest(ShapingTest):
    def test_rectangle_outward_and_inward_keep_ids_seams_notches_and_lines(self):
        for cw in (False, True):
            g = two_panels()
            front = g.pieces[0]
            if cw:
                reverse_outline(front)
            front.notches.append(doc.Notch(g.new_id("notch"), front.outline[0].id, 0.5))
            attached = add_internal_line(
                g, front, [(0.0, 0.0), (0.25, 0.3)], attach_ends={0: front.outline[0].start}
            )
            old_ids = [e.id for e in front.outline]
            old_pts = list(front.points)

            shaping.offset_outline(g, front.id, 0.015)
            doc.validate(g)
            self.assertEqual([e.id for e in front.outline], old_ids)
            self.assertEqual(list(front.points), old_pts)
            self.assertAlmostEqual(piece_area(front), (0.5 + 0.03) * (0.6 + 0.03), places=9)
            # Internal line stays attached to the moved corner.
            self.assertEqual(attached.edges[0].start, front.outline[0].start)

            shaping.offset_outline(g, front.id, -0.025)
            doc.validate(g)
            self.assertAlmostEqual(piece_area(front), (0.5 - 0.02) * (0.6 - 0.02), places=9)

    def test_sharp_corner_is_limited_by_miter_limit(self):
        g = doc.new_garment("Sharp")
        # Very sharp 6-degree apex at (0, 0.5).
        tip_half = 0.5 * math.tan(math.radians(3.0))
        piece = editing.add_polygon(g, "Spike", [(-tip_half, 0.0), (tip_half, 0.0), (0.0, 0.5)])
        apex_id = piece.outline[2].start
        apex_before = np.array(piece.points[apex_id])

        d = 0.01
        shaping.offset_outline(g, piece.id, d)
        doc.validate(g)
        moved = float(np.hypot(*(np.array(piece.points[apex_id]) - apex_before)))
        self.assertAlmostEqual(moved, shaping.MITER_LIMIT * d, places=9)

    def test_armhole_and_neck_curves_offset_accuracy(self):
        for d in (0.01, 0.015, -0.01, -0.015):
            g = pattern("curves", 0.01)
            piece = g.pieces[0]
            orig_curves = [editing.edge_curve(piece, e) for e in piece.outline]
            shaping.offset_outline(g, piece.id, d)
            doc.validate(g)
            for idx in (2, 4, 5):  # armhole, neck side, neck base
                new_c = editing.edge_curve(piece, piece.outline[idx])
                self.assertEqual(len(new_c), 4)  # stays one cubic Bezier
                # Check every point on the fitted curve whose foot lies in the interior of orig.
                pts = curves.evaluate(new_c, np.linspace(0.0, 1.0, 100))
                errs = []
                for pt in pts:
                    t, _, dist = curves.nearest(orig_curves[idx], pt)
                    if 1e-4 < t < 1.0 - 1e-4:
                        errs.append(abs(dist - abs(d)))
                self.assertTrue(errs)
                self.assertLess(max(errs), 1e-3)  # < 1 mm

    def test_offset_mirrors_on_linked_pair(self):
        g = mirrored_panels()
        editing.set_curved(g, g.pieces[0].outline[1].id, True)
        editing.set_handles(g, g.pieces[0].outline[1].id, (0.05, 0.2), (0.05, -0.2))
        shaping.offset_outline(g, g.pieces[1].id, 0.015)
        doc.validate(g)
        self.assertAllPairsMirrored(g)

    def test_offset_errors_leave_garment_unchanged(self):
        g = doc.new_garment("BadOffset")
        piece = add_rectangle(g, "Small", 0.1, 0.2)
        add_internal_line(g, piece, [(0.02, 0.02), (0.08, 0.02), (0.08, 0.18), (0.02, 0.18)], closed=True, hole=True)
        before = doc.dumps(g)
        for d in (-0.02, -0.05, -0.08, math.nan, math.inf):
            with self.assertRaises(EditError):
                shaping.offset_outline(g, piece.id, d)
            self.assertEqual(doc.dumps(g), before)

    def test_offset_zero_and_two_edge_oval(self):
        g = doc.new_garment("Oval2")
        piece = editing.add_ellipse(g, "Oval", (0.0, 0.0), (0.4, 0.2))
        editing.delete_point(g, piece.outline[0].end)
        editing.delete_point(g, piece.outline[1].end)
        self.assertEqual(len(piece.outline), 2)
        before = doc.dumps(g)
        shaping.offset_outline(g, piece.id, 0.0)
        self.assertEqual(doc.dumps(g), before)
        area_before = piece_area(piece)
        shaping.offset_outline(g, piece.id, 0.015)
        doc.validate(g)
        self.assertGreater(piece_area(piece), area_before)
        shaping.offset_outline(g, piece.id, -0.025)
        doc.validate(g)
        self.assertLess(piece_area(piece), area_before)


class CutUnderSewnPiecesTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment("Pocket over a cut")
        self.front = add_rectangle(self.g, "Front", .4, .4)
        self.pocket = add_rectangle(self.g, "Patch pocket", .4, .1)
        self.lining = add_rectangle(self.g, "Lining", .4, .2)
        ends = [editing.split_edge(self.g, self.front.outline[i].id, .5)[0] for i in (3, 1)]
        self.line = lines.add_line(self.g, self.front.id, ends)
        self.edge = self.front.lines[0].edges[0].id

    def sew(self, edge, span=None):
        return sewing.add_seam(self.g, [doc.Span(edge)], [span or doc.Span(self.edge)])

    def refuse(self, sew, message):
        before = doc.dumps(self.g)
        with self.assertRaisesRegex(EditError, message):
            shaping.cut(self.g, self.line, sew)
        self.assertEqual(doc.dumps(self.g), before)

    def test_sewn_cut_names_the_piece_on_the_line_and_changes_nothing(self):
        seam = self.sew(self.pocket.outline[0].id)
        self.refuse(True, "Patch pocket.*Remove.*turn off Sew the cut")
        seam.enabled = False
        shaping.cut(copy.deepcopy(self.g), self.line)
        seam.enabled = True
        shaping.cut(self.g, self.line, sew=False)
        self.assertEqual(self.g.seams, [seam])
        doc.validate(self.g)

    def test_two_pieces_cannot_share_one_cut_edge(self):
        self.sew(self.pocket.outline[0].id, doc.Span(self.edge, 0, .6))
        other = self.sew(self.lining.outline[0].id, doc.Span(self.edge, .5, 1))
        self.refuse(False, "Patch pocket and Lining.*one of these seams")
        with self.assertRaises(EditError) as caught:
            shaping.cut(self.g, self.line)
        self.assertNotIn("turn off", str(caught.exception))
        # Side by side they use different parts of the edge.
        sewing.set_seam_side(self.g, other.id, "b", [doc.Span(self.edge, .6, 1)])
        shaping.cut(self.g, self.line, sew=False)
        self.assertEqual(len(self.g.seams), 2)

    def test_lining_sewn_along_its_own_internal_line_allows_a_sewn_cut(self):
        # The lining keeps its surface, so it never becomes a third cut edge.
        sewn = lines.add_line(self.g, self.lining.id, [(.05, .1), (.35, .1)])
        edge = next(l for l in self.lining.lines if l.id == sewn).edges[0].id
        self.sew(edge)
        shaping.cut(self.g, self.line)
        self.assertEqual(len(self.g.seams), 2)
        doc.validate(self.g)

    def test_pocket_on_the_mirrored_side_also_refuses(self):
        self.g = mirrored_panels()
        front, back = self.g.pieces
        ends = [editing.split_edge(self.g, front.outline[i].id, .5)[0] for i in (0, 2)]
        self.line = lines.add_line(self.g, front.id, ends)
        pocket = add_rectangle(self.g, "Back pocket", .1, .6)
        self.edge = back.lines[0].edges[0].id
        self.sew(pocket.outline[1].id)
        self.refuse(True, "Back pocket")


class ShapingRegressionTest(ShapingTest):
    def test_cut_preserves_notch_and_folded_seam_on_internal_edge(self):
        g = two_panels()
        piece, back = g.pieces
        a, _ = editing.split_edge(g, piece.outline[0].id, .4)
        b, _ = editing.split_edge(g, piece.outline[3].id, .6)
        line_id = lines.add_line(g, piece.id, [a, b])
        line = piece.lines[0]
        notch_id = lines.add_notch(g, line.edges[0].id, .3)
        seam = doc.Seam(g.new_id("seam"), [doc.Span(line.edges[0].id, .1, .8)],
                        [doc.Span(back.outline[1].id)], fold=doc.Fold(.8, "valley"))
        g.seams.append(seam)
        before = edge_position(g, line.edges[0].id, .3)
        shaping.cut(g, line_id, sew=False)
        self.assertIn(seam, g.seams)
        self.assertEqual(seam.fold, doc.Fold(.8, "valley"))
        notch = next(n for p in g.pieces for n in p.notches if n.id == notch_id)
        self.assertClose(edge_position(g, notch.edge, notch.position), before)
        self.assertClose(edge_position(g, seam.a[0].edge, seam.a[0].start), (.2, .06))
        self.assertClose(edge_position(g, seam.a[0].edge, seam.a[0].end), (.2, .48))
        doc.validate(g)

    def test_closed_cut_clears_line_fold_and_retains_seam_fold(self):
        g = doc.new_garment("Folded cut")
        piece = add_rectangle(g, "Front", .5, .6)
        lid = lines.add_rectangle(g, piece.id, (.1, .1), (.4, .5))
        lines.set_fold(g, [lid], 1.2, "valley")
        shaping.cut(g, lid)
        self.assertEqual(piece.lines[0].fold, doc.Fold())
        self.assertEqual(g.seams[-1].fold, doc.Fold(1.2, "valley"))
        doc.validate(g)

    def test_open_cut_moves_line_fold_to_new_seam(self):
        g = doc.new_garment("Cut crease")
        p = add_rectangle(g, "Front", .5, .6)
        lid = lines.add_line(g, p.id, [(p.outline[0].id, .4), (p.outline[2].id, .6)])
        lines.set_fold(g, [lid], .9, "mountain")
        shaping.cut(g, lid)
        self.assertEqual(g.seams[-1].fold, doc.Fold(.9, "mountain"))

    def test_dart_drops_paired_notches_even_when_their_positions_differ(self):
        for side in (0, 1):
            g = mirrored_panels()
            p = g.pieces[side]
            notch = lines.add_notch(g, p.outline[0].id, .5)
            pair, other = editing.linked_partner(g, p)
            other.notches[0].position = .2
            shaping.add_dart(g, p.outline[0].id, .5, .04, .1)
            self.assertFalse(p.notches)
            self.assertFalse(other.notches)
            self.assertAllPairsMirrored(g)
            doc.validate(g)

    def test_particle_distance_refusal_is_atomic(self):
        # A mark inside a bowed edge lies outside its coarse meshing chord.
        g = doc.new_garment("Coarse boundary")
        piece = add_rectangle(g, "Front", .5, .6)
        editing.set_curved(g, piece.outline[1].id, True)
        editing.set_handles(g, piece.outline[1].id, (.1, .2), (.1, -.2))
        mark = add_internal_line(g, piece, [(.52, .2), (.52, .4)])
        piece.particle_distance = 1.0
        before = doc.dumps(g)
        with self.assertRaisesRegex(EditError, "particle distance"):
            shaping.offset_outline(g, piece.id, .001)
        self.assertEqual(doc.dumps(g), before)
        piece.particle_distance = .01
        shaping.offset_outline(g, piece.id, .001)
        self.assertEqual(piece.lines[0].id, mark.id)

    def test_offset_refuses_lines_crossing_after_attached_point_moves(self):
        g = doc.new_garment("Crossing marks")
        piece = add_rectangle(g, "Front", .5, .6)
        # Moving the bottom-left corner down and left sweeps its mark across another.
        lines.add_line(g, piece.id, [piece.outline[0].start, (.3, .15)])
        lines.add_line(g, piece.id, [(.09, .03), (.2, .03)])
        before = doc.dumps(g)
        with self.assertRaisesRegex(EditError, "another internal line"):
            shaping.offset_outline(g, piece.id, .1)
        self.assertEqual(doc.dumps(g), before)


class OffsetLineTest(ShapingTest):
    def test_open_both_sides_and_linked_partner_from_either_piece(self):
        for side in (0, 1):
            for distance in (-.025, .025):
                g = mirrored_panels()
                piece = g.pieces[side]
                sign = 1 if side == 0 else -1
                line, _ = add_linked_line(g, piece, [(sign * .1, .2), (sign * .4, .2)])
                result = shaping.offset_line(g, line.id, distance)
                new = next(l for l in piece.lines if l.id == result)
                self.assertClose(piece.points[new.edges[0].start], (sign * .1, .2 + sign * distance))
                self.assertAllPairsMirrored(g)
                doc.validate(g)

    def test_closed_grow_shrink_and_outline_hem_both_windings(self):
        for cw in (False, True):
            g = doc.new_garment("Offsets")
            p = add_rectangle(g, "Front", .5, .6)
            if cw:
                reverse_outline(p)
            lid = lines.add_rectangle(g, p.id, (.15, .15), (.35, .45))
            if cw:
                line = p.lines[0]
                line.edges = [shaping._reverse_edge(e, e.id) for e in reversed(line.edges)]
            for d in (.02, -.02):
                new_id = shaping.offset_line(g, lid, d)
                new = next(l for l in p.lines if l.id == new_id)
                self.assertAlmostEqual(abs(shaping._path_signed_area(p, new.edges)), (.2 + 2*d) * (.3 + 2*d))
            hem = shaping.offset_line(g, p.outline[0].id, .03)
            new = next(l for l in p.lines if l.id == hem)
            self.assertAlmostEqual(abs(shaping._path_signed_area(p, new.edges)), .44 * .54)
            doc.validate(g)

    def test_attached_open_offset_meets_curved_outline_in_local_frame(self):
        for cw in (False, True):
            g = doc.new_garment("Attached")
            p = add_rectangle(g, "Front", .5, .6)
            editing.set_curved(g, p.outline[2].id, True)
            editing.set_handles(g, p.outline[2].id, (-.15, .08), (.15, .08))
            if cw:
                reverse_outline(p)
            p.layout = doc.Layout((.8, -.4), .7)
            bottom = next(e for e in p.outline if abs(p.points[e.start][1]) < 1e-8 and abs(p.points[e.end][1]) < 1e-8)
            top = next(e for e in p.outline if e.start_handle is not None)
            a, _ = editing.split_edge(g, bottom.id, .5)
            b, _ = editing.split_edge(g, top.id, .5)
            lid = lines.add_line(g, p.id, [a, b])
            new_id = shaping.offset_line(g, lid, .04)
            new = next(l for l in p.lines if l.id == new_id)
            self.assertIn(new.edges[0].start, {e.start for e in p.outline})
            self.assertIn(new.edges[-1].end, {e.start for e in p.outline})
            self.assertAlmostEqual(abs(p.points[new.edges[0].start][0] - .25), .04)
            doc.validate(g)

    def test_curved_line_offset_and_refusals_leave_no_ids_or_splits(self):
        g = doc.new_garment("Curved offset")
        p = add_rectangle(g, "Front", .5, .6)
        lid = lines.add_line(g, p.id, [(.1, .2), (.4, .2)])
        editing.set_curved(g, p.lines[0].edges[0].id, True)
        editing.set_handles(g, p.lines[0].edges[0].id, (.1, .05), (-.1, .05))
        new_id = shaping.offset_line(g, lid, .03)
        new = next(l for l in p.lines if l.id == new_id)
        self.assertIsNotNone(new.edges[0].start_handle)
        source = editing.edge_curve(p, p.lines[0].edges[0])
        for point in curves.sample(editing.edge_curve(p, new.edges[0]), 20)[2:-2]:
            self.assertAlmostEqual(curves.nearest(source, point)[2], .03, delta=.001)
        for source, d in ((lid, 0), (lid, float("nan")), (lid, .8), (p.id, .3), ("line-9999", .02)):
            before = doc.dumps(g)
            with self.assertRaises(EditError):
                shaping.offset_line(g, source, d)
            self.assertEqual(doc.dumps(g), before)


if __name__ == "__main__":
    unittest.main()
