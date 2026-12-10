# SPDX-License-Identifier: Apache-2.0
import copy
import math
import random
import unittest

import numpy as np

from designblender.core import curves, document as doc, editing, mirroring, symmetry
from designblender.core.editing import EditError
from samples import pair_up, two_panels


def mirrored_panels():
    """two_panels() as a shape-linked pair that really is mirrored."""
    g = two_panels()
    pair_up(g)
    editing._mirror_geometry(g, g.pieces[0])
    return g


def add_line(g, piece, points, closed=False, hole=False):
    ids = [g.new_id("point") for _ in points]
    piece.points.update(zip(ids, points))
    ends = ids[1:] + ids[:1] if closed else ids[1:]
    edges = [doc.Edge(g.new_id("edge"), a, b) for a, b in zip(ids, ends)]
    line = doc.InternalLine(g.new_id("line"), edges, closed=closed, hole=hole)
    piece.lines.append(line)
    return line


def position(g, edge_id, fraction):
    piece, edge = g.edge_owners()[edge_id]
    curve = editing.edge_curve(piece, edge)
    return curves.evaluate(curve, curves.fraction_to_t(curve, fraction))


def side_points(g, spans, count=200):
    """Points spread evenly along a seam side."""
    result = []
    for span in spans:
        result += [position(g, span.edge, f) for f in np.linspace(span.start, span.end, count)]
    return np.array(result)


def same_path(a, b, tolerance):
    """Whether two dense point runs cover the same path in the same direction."""
    gaps = np.linalg.norm(a[:, None] - b[None], axis=2)
    return (gaps.min(axis=0).max() < tolerance and gaps.min(axis=1).max() < tolerance
            and np.allclose(a[[0, -1]], b[[0, -1]], atol=1e-9))


class EditingTest(unittest.TestCase):
    def assertClose(self, a, b, tolerance=1e-9):
        np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)

    def assertMirrored(self, g):
        self.assertTrue(g.pairs)
        for pair in g.pairs:
            if not pair.shape:
                continue
            a, b = g.piece(pair.a), g.piece(pair.b)
            self.assertEqual(len(a.outline), len(b.outline))
            edges = {e.id: e for e in doc.piece_edges(b)}
            for edge in doc.piece_edges(a):
                self.assertClose(editing.edge_curve(a, edge) * (-1, 1),
                                 editing.edge_curve(b, edges[pair.match[edge.id]]))


class CreateTest(EditingTest):
    def test_shapes_keep_their_table_position(self):
        g = doc.new_garment("g")
        corners = [(1.0, 1.0), (1.4, 1.0), (1.2, 1.6)]
        piece = editing.add_polygon(g, "Triangle", corners)
        self.assertClose(editing.to_table(piece, [piece.points[e.start] for e in piece.outline]), corners)
        box = editing.add_rectangle(g, "Box", (0.5, 0.2), (0.1, 0.8))
        self.assertClose(box.layout.position, (0.3, 0.5))
        self.assertClose(sorted(box.points.values()), [(-0.2, -0.3), (-0.2, 0.3), (0.2, -0.3), (0.2, 0.3)])
        oval = editing.add_ellipse(g, "Oval", (0.0, 0.0), (0.4, 0.2))
        for edge in oval.outline:
            x, y = editing.edge_curve(oval, edge)[0]
            self.assertAlmostEqual((x / 0.2) ** 2 + (y / 0.1) ** 2, 1.0)
            x, y = position(g, edge.id, 0.5)
            self.assertAlmostEqual((x / 0.2) ** 2 + (y / 0.1) ** 2, 1.0, delta=1e-3)
        doc.validate(g)

    def test_refuses_shapes_without_area(self):
        g = doc.new_garment("g")
        before = doc.dumps(g)
        for corners in ([(0, 0), (1, 0)], [(0, 0), (1, 0), (1, 0)], [(0, 0), (1, 0), (2, 0)]):
            with self.assertRaises(EditError):
                editing.add_polygon(g, "Bad", corners)
        with self.assertRaises(EditError):
            editing.add_ellipse(g, "Bad", (0, 0), (0, 1))
        self.assertEqual(doc.dumps(g), before)

    def test_delete_pieces_removes_seams_and_pairs(self):
        g = mirrored_panels()
        editing.delete_pieces(g, [g.pieces[0].id])
        self.assertEqual((len(g.pieces), g.seams, g.pairs), (1, [], []))
        doc.validate(g)

    def test_duplicate(self):
        g = mirrored_panels()
        front, back = g.pieces
        add_line(g, front, [(0.1, 0.1), (0.2, 0.2)])
        g.pairs[0].shape = False
        front.notches.append(doc.Notch(g.new_id("notch"), front.outline[0].id, 0.5))
        front.placement = doc.Placement()
        one = editing.duplicate_pieces(g, [front.id], (1.0, 0.0))[0]
        doc.validate(g)
        self.assertEqual((len(g.seams), len(g.pairs)), (2, 1))
        self.assertIsNone(one.placement)
        self.assertClose(one.layout.position, (1.0, 0.0))
        self.assertEqual(list(one.points.values()), list(front.points.values()))
        editing.duplicate_pieces(g, [front.id, back.id], (0.0, 1.0))
        doc.validate(g)
        self.assertEqual((len(g.seams), len(g.pairs)), (4, 2))

    def test_duplicated_linked_pair_stays_linked(self):
        g = mirrored_panels()
        copies = editing.duplicate_pieces(g, [p.id for p in g.pieces], (1.0, 0.0))
        doc.validate(g)
        pair, partner = editing.linked_partner(g, copies[0])
        self.assertIs(partner, copies[1])


class TransformTest(EditingTest):
    def test_move_and_rotate_change_only_the_layout(self):
        g = two_panels()
        piece = g.pieces[0]
        points = copy.deepcopy(piece.points)
        corner = list(points)[2]
        before = editing.to_table(piece, points[corner])
        editing.move_pieces(g, [piece.id], (0.2, 0.1))
        editing.rotate_pieces(g, [piece.id], math.pi / 2, (1.0, 1.0))
        x, y = before + (0.2, 0.1) - (1.0, 1.0)
        self.assertClose(editing.to_table(piece, piece.points[corner]), (1.0 - y, 1.0 + x))
        self.assertClose(editing.to_local(piece, editing.to_table(piece, (0.3, 0.4))), (0.3, 0.4))
        self.assertEqual(piece.points, points)

    def test_scale_follows_table_axes(self):
        g = two_panels()
        piece = g.pieces[0]
        editing.rotate_pieces(g, [piece.id], 0.5, (0.1, 0.1))
        before = editing.to_table(piece, list(piece.points.values()))
        editing.scale_pieces(g, [piece.id], (2.0, 0.5), (0.3, 0.2))
        after = editing.to_table(piece, list(piece.points.values()))
        self.assertClose(after, (before - (0.3, 0.2)) * (2.0, 0.5) + (0.3, 0.2))
        with self.assertRaises(EditError):
            editing.scale_pieces(g, [piece.id], (-1.0, 1.0), (0, 0))

    def test_scaling_both_of_a_linked_pair_scales_once(self):
        g = mirrored_panels()
        editing.scale_pieces(g, [p.id for p in g.pieces], (2.0, 1.0), (0, 0))
        for piece in g.pieces:
            self.assertAlmostEqual(np.ptp(list(piece.points.values()), axis=0)[0], 1.0)
        self.assertMirrored(g)

    def test_transform_points_in_table_space(self):
        g = two_panels()
        piece = g.pieces[0]
        editing.rotate_pieces(g, [piece.id], 1.0, (0.0, 0.0))
        a, b = list(piece.points)[:2]
        before = editing.to_table(piece, piece.points[a]), editing.to_table(piece, piece.points[b])
        editing.transform_points(g, [a], offset=(0.05, 0.02))
        self.assertClose(editing.to_table(piece, piece.points[a]), before[0] + (0.05, 0.02))
        self.assertClose(editing.to_table(piece, piece.points[b]), before[1])
        with self.assertRaises(KeyError):
            editing.transform_points(g, ["point-999"])

    def test_handles_turn_only_with_both_ends(self):
        g = two_panels()
        piece = g.pieces[0]
        edge = piece.outline[0]
        editing.set_curved(g, edge.id, True)
        handle = edge.start_handle
        editing.transform_points(g, [edge.start], offset=(0.1, 0.0))
        self.assertEqual(edge.start_handle, handle)
        quarter = ((0, -1), (1, 0))
        editing.transform_points(g, [edge.start, edge.end], matrix=quarter)
        self.assertClose(edge.start_handle, (-handle[1], handle[0]))

    def test_linked_partner_mirrors_edits(self):
        g = mirrored_panels()
        for piece in g.pieces:  # edits work from either side
            editing.transform_points(g, [piece.outline[2].start], offset=(0.03, 0.04))
            editing.set_curved(g, piece.outline[0].id, True)
            editing.set_handles(g, piece.outline[0].id, start_handle=(0.1, 0.05))
            self.assertMirrored(g)
        doc.validate(g)


class CurveSwitchTest(EditingTest):
    def test_curving_keeps_shape_and_seams(self):
        g = two_panels()
        edge = g.pieces[0].outline[1]
        before = position(g, edge.id, 0.3)
        editing.set_curved(g, edge.id, True)
        self.assertClose(position(g, edge.id, 0.3), before)
        editing.set_handles(g, edge.id, end_handle=(0.2, 0.0))
        self.assertEqual(edge.end_handle, (0.2, 0.0))
        editing.set_curved(g, edge.id, False)
        self.assertIsNone(edge.start_handle)
        with self.assertRaises(EditError):
            editing.set_handles(g, edge.id, start_handle=(0, 0))

    def test_two_edge_shape_keeps_a_curve(self):
        g = doc.new_garment("g")
        piece = editing.add_ellipse(g, "Oval", (0, 0), (0.4, 0.2))
        for _ in range(2):
            editing.delete_point(g, piece.outline[0].end)
        editing.set_curved(g, piece.outline[0].id, False)
        with self.assertRaises(EditError):
            editing.set_curved(g, piece.outline[1].id, False)
        with self.assertRaises(EditError):
            editing.delete_point(g, piece.outline[0].end)
        doc.validate(g)


class BendTest(EditingTest):
    def test_bent_place_moves_as_asked_and_partner_mirrors(self):
        g = mirrored_panels()
        piece = g.pieces[0]
        edge = piece.outline[0]
        editing.rotate_pieces(g, [piece.id], 0.7, (0, 0))
        ends = editing.edge_curve(piece, edge)[[0, -1]]
        for offset in ((0.0, -0.05), (0.02, 0.03)):  # from straight, then from curved
            curve = editing.to_table(piece, editing.edge_curve(piece, edge))
            before = curves.evaluate(curve, curves.fraction_to_t(curve, 0.4))
            t = curves.fraction_to_t(curve, 0.4)
            editing.bend_edge(g, edge.id, 0.4, offset)
            after = curves.evaluate(editing.to_table(piece, editing.edge_curve(piece, edge)), t)
            self.assertClose(after - before, offset)
        self.assertClose(editing.edge_curve(piece, edge)[[0, -1]], ends)
        doc.validate(g)
        self.assertMirrored(g)

    def test_bending_by_an_end_stays_tame(self):
        g = two_panels()
        edge = g.pieces[0].outline[0]
        editing.bend_edge(g, edge.id, 0.0, (0.0, 0.01))
        self.assertLess(np.abs(edge.start_handle).max(), 0.25)


class PreviewTest(EditingTest):
    def test_copied_pieces_leave_the_original_alone(self):
        g = mirrored_panels()
        editing.add_rectangle(g, "Other", (0, 0), (1, 1))
        before = doc.dumps(g)
        preview = editing.copy_pieces(g, [g.pieces[0].id])
        editing.transform_points(preview, list(preview.pieces[0].points)[:1], offset=(0.1, 0.2))
        editing.move_pieces(preview, [preview.pieces[0].id], (1, 1))
        self.assertEqual(doc.dumps(g), before)
        self.assertIs(preview.pieces[2], g.pieces[2])
        self.assertMirrored(preview)

    def test_check_edges(self):
        g = two_panels()
        piece = g.pieces[0]
        editing.check_edges(g, [piece.id])
        piece.points[piece.outline[0].start] = piece.points[piece.outline[0].end]
        with self.assertRaises(EditError):
            editing.check_edges(g, [piece.id])
        editing.check_edges(g, [g.pieces[1].id])


class PointTest(EditingTest):
    def curved_garment(self):
        """Seams cover part of a curved edge, in both directions."""
        g = two_panels()
        a, b = g.pieces[0].outline[1], g.pieces[1].outline[1]
        editing.set_curved(g, a.id, True)
        editing.set_handles(g, a.id, (0.15, 0.1), (-0.05, -0.3))
        g.seams[0].a = [doc.Span(a.id, 0.9, 0.2)]
        g.seams[0].b = [doc.Span(b.id, 0.0, 0.5)]
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(b.id, 0.5, 1.0)], [doc.Span(a.id, 0.0, 0.2)]))
        for at in (0.1, 0.5, 0.8):
            g.pieces[0].notches.append(doc.Notch(g.new_id("notch"), a.id, at))
        doc.validate(g)
        return g, a

    def test_split_keeps_seams_and_notches_in_place(self):
        for fraction in (0.15, 0.2, 0.5, 0.6, 0.95):
            g, edge = self.curved_garment()
            sides = [side_points(g, s) for seam in g.seams for s in (seam.a, seam.b)]
            notches = [position(g, n.edge, n.position) for n in g.pieces[0].notches]
            where = position(g, edge.id, fraction)
            point, added = editing.split_edge(g, edge.id, fraction)
            doc.validate(g)
            self.assertClose(g.pieces[0].points[point], where)
            for old, seam_side in zip(sides, [s for seam in g.seams for s in (seam.a, seam.b)]):
                self.assertTrue(same_path(old, side_points(g, seam_side), 3e-3))
            self.assertClose([position(g, n.edge, n.position) for n in g.pieces[0].notches], notches, 1e-8)

    def test_deleting_a_new_point_restores_the_edge(self):
        for fraction in (0.15, 0.5, 0.95):
            g, edge = self.curved_garment()
            before = copy.deepcopy(g)
            point, _ = editing.split_edge(g, edge.id, fraction)
            editing.delete_point(g, point)
            doc.validate(g)
            self.assertClose(editing.edge_curve(g.pieces[0], edge),
                             editing.edge_curve(before.pieces[0], before.pieces[0].outline[1]), 1e-7)
            for seam, old in zip(g.seams, before.seams):
                for side, old_side in ((seam.a, old.a), (seam.b, old.b)):
                    self.assertEqual([s.edge for s in side], [s.edge for s in old_side])
                    self.assertClose([(s.start, s.end) for s in side], [(s.start, s.end) for s in old_side], 1e-7)

    def test_split_refuses_the_ends(self):
        g = two_panels()
        for fraction in (0.0, 1.0, 1e-9, -1.0, 2.0):
            with self.assertRaises(EditError):
                editing.split_edge(g, g.pieces[0].outline[0].id, fraction)

    def test_delete_corner_joins_straight_edges(self):
        g = two_panels()
        piece = g.pieces[0]
        point = piece.outline[1].end
        editing.delete_point(g, point)
        self.assertEqual(len(piece.outline), 3)
        self.assertNotIn(point, piece.points)
        self.assertTrue(all(e.start_handle is None for e in piece.outline))
        doc.validate(g)
        with self.assertRaises(EditError):
            editing.delete_point(g, piece.outline[0].start)

    def test_delete_point_on_internal_lines(self):
        g = two_panels()
        piece = g.pieces[0]
        line = add_line(g, piece, [(0.1, 0.1), (0.2, 0.2), (0.3, 0.1)])
        end = line.edges[1]
        g.seams[0].a.append(doc.Span(end.id))
        editing.delete_point(g, end.end)
        self.assertEqual((len(line.edges), len(g.seams[0].a)), (1, 1))
        doc.validate(g)
        with self.assertRaises(EditError):
            editing.delete_point(g, line.edges[0].end)

    def test_attached_point_cannot_be_deleted(self):
        g = two_panels()
        piece = g.pieces[0]
        line = add_line(g, piece, [(0.1, 0.1), (0.2, 0.2)])
        corner = piece.outline[0].start
        del piece.points[line.edges[0].start]
        line.edges[0].start = corner
        doc.validate(g)
        with self.assertRaisesRegex(EditError, "attached"):
            editing.delete_point(g, corner)
        editing.delete_line(g, line.id)
        self.assertEqual((len(piece.points), piece.lines), (4, []))
        doc.validate(g)

    def test_linked_partner_gets_the_same_points(self):
        g = mirrored_panels()
        for piece in g.pieces:
            point, added = editing.split_edge(g, piece.outline[1].id, 0.4)
            doc.validate(g)
            self.assertMirrored(g)
            self.assertEqual([len(s.a) for s in g.seams], [2, 1])
            editing.delete_point(g, point)
            doc.validate(g)
            self.assertMirrored(g)
            self.assertEqual([len(s.a) for s in g.seams], [1, 1])


class RandomEditsTest(EditingTest):
    def test_any_sequence_of_edits_leaves_a_valid_garment(self):
        done = {}
        for seed in range(30):
            rng = random.Random(seed)
            g = mirrored_panels() if seed % 3 == 1 else two_panels()
            if seed % 3 == 2:
                for piece in g.pieces:
                    symmetry.make_symmetric(g, piece.id)
            for _ in range(60):
                edges = [e for p in g.pieces for e in p.outline]
                points = [i for p in g.pieces for i in p.points]
                near = lambda size: (rng.uniform(-size, size), rng.uniform(-size, size))
                name, edit = rng.choice([
                    ("split", lambda: editing.split_edge(g, rng.choice(edges).id, rng.random())),
                    ("delete point", lambda: editing.delete_point(g, rng.choice(points))),
                    ("curve", lambda: editing.set_curved(g, rng.choice(edges).id, rng.random() < 0.7)),
                    ("handles", lambda: editing.set_handles(g, rng.choice(edges).id, near(0.2), near(0.2))),
                    ("points", lambda: editing.transform_points(g, rng.sample(points, 2), near(0.05))),
                    ("scale", lambda: editing.scale_pieces(g, [g.pieces[0].id], (1.1, 0.9), near(1))),
                    ("rotate", lambda: editing.rotate_pieces(g, [g.pieces[0].id], rng.random(), near(1))),
                    ("pair", lambda: mirroring.pair_pieces(g, g.pieces[0].id, g.pieces[1].id)),
                    ("unpair", lambda: mirroring.unpair(g, [g.pieces[0].id])),
                    ("mirror", lambda: mirroring.mirror_copy(g, [g.pieces[0].id]) if len(g.pieces) < 6 else None),
                    ("link", lambda: mirroring.set_link(g, g.pairs[0].id, shape=not g.pairs[0].shape) if g.pairs else None),
                ])
                before = doc.dumps(g)
                try:
                    edit()
                    done[name] = done.get(name, 0) + 1
                except EditError:
                    self.assertEqual(doc.dumps(g), before)
                doc.validate(g)
                if g.pairs:
                    self.assertMirrored(g)
                from test_symmetry import assert_symmetric
                for piece in g.pieces:
                    if piece.symmetry is not None:
                        assert_symmetric(self, g, piece)
        self.assertEqual(len(done), 11, done)


if __name__ == "__main__":
    unittest.main()
