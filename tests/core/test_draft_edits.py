# SPDX-License-Identifier: Apache-2.0
"""Round Corner, Divide Edge, Extend and Trim Line, Flip, Align and Distribute."""
import copy
import math
import unittest

import numpy as np

from designblender.core import (buttons, curves, document as d, draft_edits as de, editing, lines, mirroring,
                                picking, seam_allowance, sewing, shaping, sizes, starters, steam, symmetry, tacks)
from designblender.core.editing import EditError


def piece(g, name="Piece", corner=(0, 0), size=(.4, .6)):
    return editing.add_rectangle(g, name, corner, np.add(corner, size))


def seam(g, a, b, **values):
    g.seams.append(d.Seam(g.new_id("seam"), a, b, **values))
    return g.seams[-1]


def place(g, edge_id, fraction):
    """Table position of a place along an edge."""
    own, edge = g.edge_owners()[edge_id]
    curve = editing.edge_curve(own, edge)
    return editing.to_table(own, curves.evaluate(curve, float(curves.fraction_to_t(curve, fraction))))


def ends(g, spans):
    return np.array([[place(g, s.edge, s.start), place(g, s.edge, s.end)] for s in spans])


def lengths(g, s):
    return sewing.side_length(g, s.a), sewing.side_length(g, s.b)


def lowest_corner(p):
    """The lowest outline point where the edges turn."""
    def turns(i):
        a, b = (editing.edge_curve(p, p.outline[k]) for k in (i - 1, i))
        return curves.tangent(a, 1) @ curves.tangent(b, 0) < .9
    return min((e.start for i, e in enumerate(p.outline) if turns(i)), key=lambda q: p.points[q][1])


def edge_length(g, edge_id):
    return curves.length(editing.edge_curve(*g.edge_owners()[edge_id]))


class Case(unittest.TestCase):
    def setUp(self):
        self.g = d.new_garment("Drafting")

    def refuse(self, message, call, *args, garment=None):
        garment = garment or self.g
        before = d.dumps(garment)
        with self.assertRaisesRegex(EditError, message):
            call(garment, *args)
        self.assertEqual(d.dumps(garment), before)

    def near(self, a, b, atol=1e-9):
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)

    def graded(self, g=None):
        g = g or self.g
        sizes.rename(g, g.base_size, "M")
        sizes.from_percent(g, {"S": 85, "L": 115})
        return g


class RoundCornerTest(Case):
    def arc_after(self, p, point_id):
        edge = next(e for e in d.piece_edges(p) if e.start == point_id)
        return edge, editing.edge_curve(p, edge)

    def check_arc(self, p, point_id, radius):
        """The new edge is round, and leaves both neighbors smoothly."""
        path = next(path for path, _, _ in editing._paths(p) if any(e.start == point_id for e in path))
        edge, arc = self.arc_after(p, point_id)
        i = path.index(edge)
        before, after = editing.edge_curve(p, path[i - 1]), editing.edge_curve(p, path[(i + 1) % len(path)])
        self.near(curves.tangent(before, 1), curves.tangent(arc, 0), 1e-8)
        self.near(curves.tangent(after, 0), curves.tangent(arc, 1), 1e-8)
        u, v = curves.tangent(arc, 0), curves.tangent(arc, 1)
        side = math.copysign(1, u[0] * v[1] - u[1] * v[0])
        center = arc[0] + side * radius * np.array([-u[1], u[0]])
        self.near(center, arc[-1] + side * radius * np.array([-v[1], v[0]]), 1e-8)
        distance = np.hypot(*(curves.evaluate(arc, np.linspace(0, 1, 50)) - center).T)
        self.near(distance, radius, radius * 6e-3)
        for neighbor in (before, after):
            self.assertGreater(curves.nearest(neighbor, center)[2], radius - 1e-7)

    def test_right_corner_is_a_quarter_circle(self):
        p = piece(self.g)
        corner = p.outline[1].start
        de.round_corners(self.g, [corner], .05)
        self.assertEqual(len(p.outline), 5)
        arc, curve = self.arc_after(p, corner)
        self.near(curve[0], (.15, -.3))
        self.near(curve[-1], (.2, -.25))
        self.near(curves.length(curve), .05 * math.pi / 2, 2e-5)
        self.check_arc(p, corner, .05)
        d.validate(self.g)

    def test_sharp_blunt_and_inward_corners(self):
        shape = [(0, 0), (.5, .05), (.35, .2), (.6, .5), (.2, .45), (-.1, .7)]
        for i in range(len(shape)):
            g = d.new_garment("g")
            p = editing.add_polygon(g, "P", shape)
            corner = p.outline[i].start
            with self.subTest(corner=i):
                radius = min(.02, de.largest_radius(g, [corner]) * .9)
                de.round_corners(g, [corner], radius)
                self.check_arc(p, corner, radius)

    def test_between_straight_and_curved_edges(self):
        rng = np.random.default_rng(3)
        for kind in ("one", "two"):
            for i in range(12):
                with self.subTest(kind=kind, i=i):
                    g = d.new_garment("g")
                    p = piece(g)
                    for edge in p.outline[:1 if kind == "one" else 2]:
                        editing.set_curved(g, edge.id, True)
                        turn = editing._rotation(float(rng.uniform(-.5, .5)))
                        editing.set_handles(g, edge.id, turn @ edge.start_handle, turn.T @ edge.end_handle)
                    corner = p.outline[1].start
                    largest = de.largest_radius(g, [corner])
                    for radius in (.004, .03, largest * .999):
                        own = copy.deepcopy(g)
                        de.round_corners(own, [corner], radius)
                        self.check_arc(own.pieces[0], corner, radius)
                    self.refuse("too large", de.round_corners, [corner], largest * 1.02, garment=g)

    def test_several_corners_share_the_room_on_an_edge(self):
        p = piece(self.g)
        corners = [e.start for e in p.outline]
        self.near(de.largest_radius(self.g, corners[:1]), .4 - de.MIN_EDGE, 1e-6)
        self.near(de.largest_radius(self.g, corners), .2 - de.MIN_EDGE / 2, 1e-6)
        self.refuse(r"Up to 19\.95 cm fits", de.round_corners, corners, .2)
        de.round_corners(self.g, corners, .1995)
        self.assertEqual(len(p.outline), 8)
        for corner in corners:
            self.check_arc(p, corner, .1995)

    def test_plain_refusals(self):
        self.refuse("Select corners", de.largest_radius, [])
        p = piece(self.g)
        point, _ = editing.split_edge(self.g, p.outline[0].id, .5)
        self.refuse("already run smoothly", de.round_corners, [point], .01)
        line = lines.add_line(self.g, p.id, [point, (.2, .2), (.3, .3)])
        edges = shaping._find_line(self.g, line)[1].edges
        self.refuse("internal line ends at this corner", de.round_corners, [point], .01)
        self.refuse("not the end of a line", de.round_corners, [edges[-1].end], .01)
        self.refuse("Select corners", de.round_corners, [], .01)
        for radius in (0, -1, math.nan):
            self.refuse("Radius", de.round_corners, [p.outline[1].start], radius)
        lines.add_line(self.g, p.id, [(.38, .02), (.38, .2)])
        self.refuse("internal line must stay inside", de.round_corners, [p.outline[2].start], .1)

    def test_open_hem_corner_shortens_both_sides_of_its_seam(self):
        p, q = piece(self.g, "Front"), piece(self.g, "Back", (.5, 0))
        side, other = p.outline[1], q.outline[3]
        own = seam(self.g, [d.Span(side.id)], [d.Span(other.id, 1, 0)])
        corner, image = p.outline[1].start, q.outline[0].start
        before = ends(self.g, own.a + own.b)
        one = copy.deepcopy(self.g)
        de.round_corners(one, [corner], .06)
        self.near(*lengths(one, one.seams[0]))
        self.near(lengths(one, one.seams[0])[0], .54)
        after = ends(one, one.seams[0].a + one.seams[0].b)
        self.near(after[:, 1], before[:, 1])  # the other end stays where it was
        self.near(after[:, 0], before[:, 0] + (0, .06))
        # With the matching corner rounded too, both edges are sewn from end to end.
        de.round_corners(self.g, [corner, image], .06)
        self.assertEqual([(s.edge, s.start, s.end) for s in own.a + own.b], [(side.id, 0, 1), (other.id, 1, 0)])
        self.near(*lengths(self.g, own))

    def test_side_of_several_pieces_loses_only_its_end(self):
        wide, left, right = piece(self.g, "Wide", size=(.8, .3)), piece(self.g, "Left", (1, 0)), piece(self.g, "Right", (2, 0))
        own = seam(self.g, [d.Span(wide.outline[0].id)], [d.Span(left.outline[2].id, 1, 0), d.Span(right.outline[2].id, 1, 0)])
        de.round_corners(self.g, [wide.outline[0].start], .08)
        self.near(*lengths(self.g, own))
        self.near(own.b[0].start, 1 - .08 / .4)
        self.assertEqual(own.b[1], d.Span(right.outline[2].id, 1, 0))

    def test_seam_around_the_corner_follows_the_arc(self):
        p, q = piece(self.g, "Pocket"), piece(self.g, "Front", (1, 0))
        for backward in (False, True):
            g = copy.deepcopy(self.g)
            around = [d.Span(e.id) for e in p.outline[:3]]
            if backward:
                around = [d.Span(s.edge, 1, 0) for s in reversed(around)]
            own = seam(g, around, [d.Span(e.id) for e in q.outline[:3]])
            corner = p.outline[1].start
            de.round_corners(g, [corner], .05)
            arc, _ = self.arc_after(g.piece(p.id), corner)
            self.assertEqual(len(own.a), 4)
            self.assertIn(d.Span(arc.id, 1, 0) if backward else d.Span(arc.id), own.a)
            self.assertIsNotNone(sewing.side_path(g, own.a))
            self.assertEqual(len(own.b), 3)

    def test_two_seams_meet_in_the_middle_of_the_arc(self):
        p, q, r = piece(self.g), piece(self.g, "Q", (1, 0)), piece(self.g, "R", (2, 0))
        first = seam(self.g, [d.Span(p.outline[0].id)], [d.Span(q.outline[0].id)])
        second = seam(self.g, [d.Span(p.outline[1].id)], [d.Span(r.outline[1].id)])
        corner = p.outline[1].start
        de.round_corners(self.g, [corner], .05)
        arc, _ = self.arc_after(p, corner)
        self.assertEqual(first.a[-1], d.Span(arc.id, 0, .5))
        self.assertEqual(second.a[0], d.Span(arc.id, .5, 1))
        self.assertEqual((first.b, second.b), ([d.Span(q.outline[0].id)], [d.Span(r.outline[1].id)]))

    def test_marks_away_from_the_corner_stay_put(self):
        p, q = piece(self.g), piece(self.g, "Q", (1, 0))
        bottom, side = p.outline[0], p.outline[1]
        own = seam(self.g, [d.Span(side.id, .9, .25)], [d.Span(q.outline[3].id, .1, .7)])
        self.g.elastics.append(d.Elastic(self.g.new_id("elastic"), [d.Span(bottom.id, .1, .6)]))
        self.g.attachments.append(d.Attachment(self.g.new_id("attachment"), "hips", [d.Span(bottom.id, .5, .2)]))
        self.g.stitches.append(d.Stitch(self.g.new_id("stitch"), "Hem", [d.Span(bottom.id), d.Span(side.id)]))
        self.g.trims.append(d.Trim(self.g.new_id("trim"), "Cord", [d.Span(bottom.id)]))
        kept, moved = lines.add_notch(self.g, side.id, .5), lines.add_notch(self.g, side.id, .05)
        spans = lambda: own.a + own.b + self.g.elastics[0].spans + self.g.attachments[0].spans
        before, notch = ends(self.g, spans()), place(self.g, side.id, .5)
        corner = side.start
        de.round_corners(self.g, [corner], .06)
        arc, _ = self.arc_after(p, corner)
        self.near(ends(self.g, spans()), before)
        notches = {n.id: n for n in p.notches}
        self.near(place(self.g, notches[kept].edge, notches[kept].position), notch)
        self.assertEqual(notches[moved].edge, arc.id)
        self.near(notches[moved].position, .75)  # half way along the side's part of the corner
        self.assertEqual([s.edge for s in self.g.stitches[0].spans], [bottom.id, arc.id, side.id])
        self.assertEqual([s.edge for s in self.g.trims[0].spans], [bottom.id])
        d.validate(self.g)

    def test_arc_takes_the_hem_allowance(self):
        p, q = piece(self.g), piece(self.g, "Q", (1, 0))
        p.seam_allowance = .01
        hem, side = p.outline[0], p.outline[1]
        seam_allowance.set_edges(self.g, [hem.id], .03)
        plain = copy.deepcopy(self.g)
        corner = side.start
        de.round_corners(plain, [corner], .05)
        self.assertEqual(self.arc_after(plain.piece(p.id), corner)[0].seam_allowance, .03)
        # The side's allowance wins where the hem is what is sewn.
        seam(self.g, [d.Span(hem.id)], [d.Span(q.outline[0].id)])
        de.round_corners(self.g, [corner], .05)
        self.assertIsNone(self.arc_after(p, corner)[0].seam_allowance)
        seam_allowance.cutting_line(p)

    def test_dart_tip_and_mouth_stay_sewn(self):
        p = piece(self.g)
        shaping.add_dart(self.g, p.outline[0].id, .5, .04, .15)
        mouth, tip = p.outline[0].end, p.outline[1].end
        for corner, radius in ((tip, .004), (mouth, .01)):
            with self.subTest(corner=corner):
                g = copy.deepcopy(self.g)
                de.round_corners(g, [corner], radius)
                self.near(*lengths(g, g.seams[0]), 1e-7)
                self.assertEqual(len(g.seams), 1)
        g = copy.deepcopy(self.g)
        de.round_corners(g, [tip], .004)
        arc, _ = self.arc_after(g.pieces[0], tip)
        self.assertEqual((g.seams[0].a[-1], g.seams[0].b[-1]), (d.Span(arc.id, 0, .5), d.Span(arc.id, 1, .5)))

    def test_internal_lines_and_holes(self):
        p = piece(self.g)
        open_line = lines.add_line(self.g, p.id, [(.05, .1), (.2, .1), (.2, .3)])
        hole = lines.add_rectangle(self.g, p.id, (.25, .35), (.35, .5))
        lines.set_hole(self.g, [hole], True)
        by_id = {line.id: line for line in p.lines}
        bend, corners = by_id[open_line].edges[0].end, [e.start for e in by_id[hole].edges]
        de.round_corners(self.g, [bend, *corners], .02)
        self.assertEqual((len(by_id[open_line].edges), len(by_id[hole].edges)), (3, 8))
        for corner in (bend, *corners):
            self.check_arc(p, corner, .02)
        self.assertTrue(by_id[hole].hole)

    def test_parts_in_the_corner_are_not_lost(self):
        for kind in ("button", "pin"):
            g = d.new_garment("g")
            p = piece(g)
            spot = (.195, -.295)
            if kind == "button":
                buttons.add(g, p.id, spot)
            else:
                p.pins.append(d.Pin(g.new_id("pin"), spot))
            self.refuse(f"under a {kind} on Piece", de.round_corners, [p.outline[1].start], .1, garment=g)
            de.round_corners(g, [p.outline[1].start], .01)

    def test_symmetric_and_linked_pieces(self):
        p = editing.add_polygon(self.g, "Back", [(-.2, 0), (0, -.1), (.2, 0), (.2, .5), (-.2, .5)])
        symmetry.make_symmetric(self.g, p.id)
        lines.add_notch(self.g, p.outline[2].id, .04)
        for corner in (p.outline[1].start, p.outline[2].start):
            g = copy.deepcopy(self.g)
            own = g.pieces[0]
            de.round_corners(g, [corner], .05)
            self.assertEqual(len(own.outline), 6 if corner == p.outline[1].start else 7)
            self.check_arc(own, corner, .05)
            d.validate(g)
            self.assertEqual(len(own.notches), 2)
        # Both halves share the bottom edge, so each gets half of it.
        q = piece(self.g, "Square", (1, 0))
        symmetry.make_symmetric(self.g, q.id)
        self.near(de.largest_radius(self.g, [q.outline[0].start]), .2 - de.MIN_EDGE / 2, 1e-6)

        g = d.new_garment("Pair")
        left = piece(g, "Left")
        right = mirroring.mirror_copy(g, [left.id])[0]
        own = seam(g, [d.Span(left.outline[1].id)], [d.Span(right.outline[1].id)])
        de.round_corners(g, [left.outline[1].start], .07)
        self.assertEqual((len(left.outline), len(right.outline)), (5, 5))
        self.assertEqual((own.a, own.b), ([d.Span(left.outline[2].id)], [d.Span(right.outline[2].id)]))
        for pid, pos in left.points.items():
            self.near(np.multiply(pos, (-1, 1)), right.points[g.pairs[0].match[pid]], 0)
        d.validate(g)

    def test_every_size(self):
        g = self.graded(starters.draft("skirt"))
        front = g.pieces[0]
        corner = front.outline[1].start
        sizes.switch(g, "L")
        before = {s.name: sizes.at_size(g, s.name) for s in g.sizes}
        largest = de.largest_radius(g, [corner])
        self.near(largest, de.largest_radius(before["S"], [corner]), 1e-6)
        self.refuse(r"Size 'S': This radius is too large", de.round_corners, [corner], largest * 1.01, garment=g)
        de.round_corners(g, [corner], .04)
        for name, old in before.items():
            view = sizes.at_size(g, name)
            self.check_arc(view.pieces[0], corner, .04)
            for a, b in zip(view.seams, old.seams):
                self.assertEqual((len(a.a), len(a.b)), (len(b.a), len(b.b)))
                self.assertLess(abs(np.subtract(*lengths(view, a))), abs(np.subtract(*lengths(old, b))) + 1e-6)


class DivideEdgeTest(Case):
    def test_equal_lengths_on_straight_and_curved_edges(self):
        p = piece(self.g)
        editing.set_curved(self.g, p.outline[0].id, True)
        editing.set_handles(self.g, p.outline[0].id, (.05, -.2), (-.25, .04))
        curve = editing.edge_curve(p, p.outline[0])
        for edge, parts in ((p.outline[0], 7), (p.outline[2], 3)):
            total = curves.length(editing.edge_curve(p, edge))
            points = de.divide_edges(self.g, [edge.id], parts)
            self.assertEqual(len(points), parts - 1)
            i = p.outline.index(edge)
            own = p.outline[i:i + parts]
            self.near([edge_length(self.g, e.id) for e in own], total / parts)
            self.assertEqual({e.end for e in own[:-1]}, set(points))
        for k in range(1, 7):
            self.near(p.points[p.outline[k].start],
                      curves.evaluate(curve, float(curves.fraction_to_t(curve, k / 7))), 1e-10)

    def test_sewing_and_marks_stay_on_the_same_cloth(self):
        p, q = piece(self.g), piece(self.g, "Q", (1, 0))
        edge = p.outline[1]
        own = seam(self.g, [d.Span(edge.id, .95, .1)], [d.Span(q.outline[3].id)], zipper=d.Zipper())
        stitch = d.Stitch(self.g.new_id("stitch"), "Row", [d.Span(edge.id)])
        self.g.stitches.append(stitch)
        notch = lines.add_notch(self.g, edge.id, .4)
        edge.seam_allowance = .02
        before, where = ends(self.g, own.a), place(self.g, edge.id, .4)
        de.divide_edges(self.g, [edge.id], 4)
        after = ends(self.g, own.a)
        self.assertEqual(len(own.a), 4)
        self.near(after[0, 0], before[0, 0])
        self.near(after[-1, 1], before[0, 1])
        self.near(after[1:, 0], after[:-1, 1])
        self.near(sewing.side_length(self.g, own.a), .85 * .6)
        self.assertEqual(own.b, [d.Span(q.outline[3].id)])
        self.assertEqual(len(stitch.spans), 4)
        moved = next(n for n in p.notches if n.id == notch)
        self.near(place(self.g, moved.edge, moved.position), where)
        self.assertEqual([e.seam_allowance for e in p.outline[1:5]], [.02] * 4)

    def test_symmetric_linked_and_sizes(self):
        p = piece(self.g)
        symmetry.make_symmetric(self.g, p.id)
        axis = lines.add_line(self.g, p.id, [(.2, .1), (.2, .5)])
        line = shaping._find_line(self.g, axis)[1]
        self.graded()
        p = self.g.pieces[0]
        self.assertEqual(len(de.divide_edges(self.g, [p.outline[0].id], 3)), 2)  # crosses the axis
        p = self.g.pieces[0]
        self.assertEqual(len(p.outline), 6)
        side = p.outline[3].id
        de.divide_edges(self.g, [side, self.g.pieces[0].symmetry[side]], 2)  # both halves selected
        self.assertEqual(len(self.g.pieces[0].outline), 8)
        de.divide_edges(self.g, [line.edges[0].id], 5)
        self.assertEqual(len(self.g.pieces[0].lines[0].edges), 5)
        for size in self.g.sizes:
            view = sizes.at_size(self.g, size.name)
            self.near(np.ptp([edge_length(view, e.id) for e in view.pieces[0].lines[0].edges]), 0)
        g = d.new_garment("Pair")
        left = piece(g)
        right = mirroring.mirror_copy(g, [left.id])[0]
        de.divide_edges(g, [left.outline[0].id, right.outline[0].id], 4)
        self.assertEqual((len(left.outline), len(right.outline)), (7, 7))
        d.validate(g)

    def test_refusals(self):
        p = piece(self.g)
        for parts in (1, 0, 101, 2.0, True):
            self.refuse("2 to 100", de.divide_edges, [p.outline[0].id], parts)
        self.refuse("Select edges", de.divide_edges, [], 2)
        small = piece(self.g, "Small", (1, 0), (.01, .01))
        self.refuse("Small is too short for 11 parts", de.divide_edges, [small.outline[0].id], 11)


class ExtendTrimTest(Case):
    def line(self, p, *places):
        return shaping._find_line(self.g, lines.add_line(self.g, p.id, places))[1]

    def test_to_the_outline_from_either_end(self):
        p = piece(self.g)
        line = self.line(p, (.1, .1), (.2, .2), (.2, .5))
        edge = line.edges[1]
        self.assertEqual(de.extension(self.g, line.id).edge, p.outline[2].id)
        de.extend_line(self.g, line.id)
        self.near(editing.to_table(p, p.points[edge.end]), (.2, .6))
        self.assertIn(edge.end, {e.start for e in p.outline})
        de.extend_line(self.g, line.id, False)
        self.near(editing.to_table(p, p.points[line.edges[0].start]), (0, 0))
        self.assertEqual(line.edges[0].start, p.outline[0].start)  # joins the corner, not a new point
        self.assertEqual((len(line.edges), len(p.outline)), (2, 5))
        self.refuse("already meets", de.extend_line, line.id)
        self.assertEqual(len(shaping.cut(self.g, line.id)), 2)

    def test_curved_end_continues_straight_and_keeps_its_shape(self):
        p = piece(self.g)
        line = self.line(p, (.1, .1), (.2, .4))
        editing.set_curved(self.g, line.edges[0].id, True)
        editing.set_handles(self.g, line.edges[0].id, (.1, 0), (0, -.1))
        before = editing.edge_curve(p, line.edges[0])
        de.extend_line(self.g, line.id)
        self.near(editing.edge_curve(p, line.edges[0]), before, 0)
        self.assertEqual(len(line.edges), 2)
        self.near(editing.to_table(p, p.points[line.edges[1].end]), (.2, .6))
        de.extend_line(self.g, line.id, False)
        self.near(editing.to_table(p, p.points[line.edges[0].start]), (0, .1))
        self.assertEqual(len(line.edges), 3)

    def test_marks_on_the_line(self):
        for curved in (False, True):
            for at_end in (True, False):
                with self.subTest(curved=curved, at_end=at_end):
                    self.g = d.new_garment("g")
                    p, q = piece(self.g), piece(self.g, "Q", (1, 0))
                    line = self.line(p, (.2, .2), (.2, .4))
                    edge = line.edges[0]
                    if curved:
                        editing.set_curved(self.g, edge.id, True)
                        editing.set_handles(self.g, edge.id, (.03, .05), (.03, -.05))
                    own = seam(self.g, [d.Span(edge.id, 1, 0)], [d.Span(q.outline[0].id)])
                    rows = [d.Stitch(self.g.new_id("stitch"), "Row", [s]) for s in
                            (d.Span(edge.id), d.Span(edge.id, 1, 0), d.Span(edge.id, .2, .6))]
                    self.g.stitches += rows
                    notch = lines.add_notch(self.g, edge.id, .25)
                    before, inner = ends(self.g, own.a), ends(self.g, rows[2].spans)
                    where, cloth = place(self.g, edge.id, .25), sewing.side_length(self.g, own.a)
                    de.extend_line(self.g, line.id, at_end)
                    self.near(ends(self.g, own.a), before)
                    self.near(sewing.side_length(self.g, own.a), cloth)
                    self.near(ends(self.g, rows[2].spans), inner)
                    mark = next(n for n in p.notches if n.id == notch)
                    self.near(place(self.g, mark.edge, mark.position), where)
                    total = sum(edge_length(self.g, e.id) for e in line.edges)
                    self.assertGreater(total, cloth + .05)
                    for row in rows[:2]:
                        self.near(sewing.side_length(self.g, row.spans), total)
                        path = ends(self.g, row.spans)
                        self.near(path[1:, 0], path[:-1, 1])
                    d.validate(self.g)

    def test_to_another_line_then_trim_back_to_it(self):
        p, q = piece(self.g), piece(self.g, "Q", (1, 0))
        wall = self.line(p, (.3, .1), (.3, .5))
        post = self.line(p, (.1, .3), (.2, .3))
        own = seam(self.g, [d.Span(wall.edges[0].id)], [d.Span(q.outline[1].id)])
        self.refuse("nothing to trim it to", de.trim_line, wall.id)
        self.assertTrue(de.extension(self.g, post.id).other)
        de.extend_line(self.g, post.id)
        self.assertEqual(len(wall.edges), 2)
        corner = wall.edges[0].end
        self.assertEqual(post.edges[0].end, corner)
        self.assertEqual(len(own.a), 2)
        self.assertEqual(de.trimming(self.g, wall.id), [wall.edges[1].id])
        gone = wall.edges[1].end
        de.trim_line(self.g, wall.id)
        self.assertEqual((len(wall.edges), wall.edges[-1].end), (1, corner))
        self.assertNotIn(gone, p.points)
        # Only the trimmed half of the seam is gone, on both sides.
        self.near(own.b[0].end, .5)
        self.refuse("already meets", de.extend_line, wall.id)
        d.validate(self.g)

    def test_refusals(self):
        p = piece(self.g)
        hole = lines.add_rectangle(self.g, p.id, (.15, .4), (.25, .5))
        line = self.line(p, (.2, .1), (.2, .3))
        self.refuse("This line is closed", de.extend_line, hole)
        self.refuse("This line is closed", de.trim_line, hole)
        lines.set_hole(self.g, [hole], True)
        self.refuse("A hole is in the way", de.extend_line, line.id)
        hook = self.line(p, (.05, .1), (.05, .3), (.1, .3), (.1, .2), (.07, .2))
        self.refuse("meet itself", de.extend_line, hook.id)

    def test_symmetric_linked_and_sizes(self):
        p = piece(self.g)
        symmetry.make_symmetric(self.g, p.id)
        side = lines.add_line(self.g, p.id, [(.3, .3), (.33, .4)])
        across = lines.add_line(self.g, p.id, [(.1, .1), (.3, .1)])
        toward = lines.add_line(self.g, p.id, [(.35, .2), (.25, .2)])
        self.graded()
        self.refuse("its own mirror image", de.extend_line, toward)
        de.extend_line(self.g, side)
        de.extend_line(self.g, across)
        p = self.g.pieces[0]
        outline = shaping._points(p.outline)
        by_id = {line.id: line for line in p.lines}
        for line_id in (side, p.symmetry[side]):
            own = by_id[line_id]
            self.assertEqual(len({own.edges[0].start, own.edges[-1].end} & outline), 1)
        self.assertLessEqual({by_id[across].edges[0].start, by_id[across].edges[-1].end}, outline)
        self.assertEqual(len(p.outline), 8)
        d.validate(self.g)

        g = self.g = d.new_garment("Pair")
        left = piece(g)
        right = mirroring.mirror_copy(g, [left.id])[0]
        wall = self.line(left, (.3, .1), (.3, .5))
        post = self.line(left, (.1, .3), (.2, .3))
        de.extend_line(g, post.id)
        de.trim_line(g, wall.id, False)
        self.assertEqual([len(line.edges) for line in right.lines], [1, 1])
        d.validate(g)

    def test_trim_refuses_to_erase_sewing_or_a_whole_cloth_detail(self):
        p, q = piece(self.g), piece(self.g, "Other", (1, 0))
        wall = self.line(p, (.3, .1), (.3, .5))
        post = self.line(p, (.1, .3), (.2, .3))
        de.extend_line(self.g, post.id)
        loose = wall.edges[-1].id
        for name, item in (
                ("seams", d.Seam(self.g.new_id("seam"), [d.Span(loose)], [d.Span(q.outline[0].id)])),
                ("stitches", d.Stitch(self.g.new_id("stitch"), "Row", [d.Span(loose)])),
                ("attachments", d.Attachment(self.g.new_id("attachment"), "hips", [d.Span(loose)])),
                ("elastics", d.Elastic(self.g.new_id("elastic"), [d.Span(loose)])),
                ("trims", d.Trim(self.g.new_id("trim"), "Binding", [d.Span(loose)]))):
            with self.subTest(name=name):
                getattr(self.g, name).append(item)
                self.refuse("This end carries sewing or a cloth detail", de.trim_line, wall.id)
                getattr(self.g, name).clear()
        lines.add_notch(self.g, loose, .5)
        self.refuse("This end carries a notch", de.trim_line, wall.id)

    def test_sizes_that_meet_different_edges_are_refused_by_name(self):
        p = piece(self.g)
        line = self.line(p, (.1, .1), (.34, .5))
        self.graded()
        sizes.switch(self.g, "L")
        p = self.g.pieces[0]
        sizes.set_changes(self.g, [p.outline[2].start, p.outline[3].start], 0, .3)
        self.refuse("Size 'M': the line would meet a different edge than in size 'L'", de.extend_line, line.id)


class FlipTest(Case):
    def pictures(self, p):
        return {"points": {i: editing.to_table(p, q) for i, q in p.points.items()},
                "parts": {x.id: editing.to_table(p, x.position) for x in [*p.graphics, *buttons.anchors(p)]},
                "grain": p.grain + p.layout.rotation}

    def full_piece(self, turn=.4):
        g = self.g
        p = editing.add_polygon(g, "Panel", [(0, 0), (.4, .05), (.5, .6), (.1, .5)])
        editing.set_curved(g, p.outline[1].id, True)
        editing.set_handles(g, p.outline[1].id, (.1, .2), (.02, -.2))
        line = lines.add_line(g, p.id, [(.15, .2), (.25, .3)])
        lines.set_fold(g, [line], 1.0, "valley")
        lines.add_notch(g, p.outline[0].id, .3)
        g.stitches.append(d.Stitch(g.new_id("stitch"), "Row", [d.Span(p.lines[0].edges[0].id)], offset=.004))
        p.graphics.append(d.Graphic(g.new_id("graphic"), "Logo", None, (.05, .1), .3, .1, .05))
        p.buttonholes.append(d.Buttonhole(g.new_id("buttonhole"), (.02, -.1), .5))
        p.hardware.append(d.Hardware(g.new_id("hardware"), "Ring", "mesh-1", (-.05, .02), .7))
        p.pins.append(d.Pin(g.new_id("pin"), (.06, .04)))
        p.grain = .2
        editing.rotate_pieces(g, [p.id], turn, (0, 0))
        return p

    def test_mirrors_everything_about_the_middle_on_the_table(self):
        for vertical in (False, True):
            for turn in (0, .4, 2.5):
                with self.subTest(vertical=vertical, turn=turn):
                    self.g = d.new_garment("g")
                    p = self.full_piece(turn)
                    steam.paint(self.g, {p.id: (steam.grid(p), {"0,5": 1.0})}, 10)
                    before, box = self.pictures(p), picking.piece_bounds(p)
                    image = p.graphics[0].rotation + p.layout.rotation
                    placement = copy.deepcopy(p.placement)
                    steamed = editing.to_table(p, steam.nodes(p.steam, [(0, 5)]))[0]
                    de.flip_pieces(self.g, [p.id], vertical)
                    after = self.pictures(p)
                    axis = 1 if vertical else 0
                    middle = (box[0] + box[1]) / 2

                    def mirror(q):
                        q = np.array(q)
                        q[axis] = 2 * middle[axis] - q[axis]
                        return q
                    for kind in ("points", "parts"):
                        for key, q in before[kind].items():
                            self.near(after[kind][key], mirror(q))
                    self.near(picking.piece_bounds(p), box)
                    self.near(steam.sample(p.steam, editing.to_local(p, mirror(steamed))), 10, 1e-6)
                    # Threads run both ways, so only their direction counts.
                    self.near(math.remainder(after["grain"] + before["grain"], math.pi), 0)
                    half_turn = math.pi if vertical else 0
                    self.near(math.remainder(p.graphics[0].rotation + p.layout.rotation + image - half_turn, math.tau), 0)
                    self.assertEqual((p.graphics[0].width, p.graphics[0].height), (.1, .05))
                    self.assertEqual(self.g.stitches[0].offset, -.004)
                    self.assertEqual(p.lines[0].fold, d.Fold(1.0, "valley"))
                    self.assertEqual(p.hardware[0].scale, (1, 1, 1))
                    self.assertEqual(p.placement, placement)
                    d.validate(self.g)

    def test_twice_is_the_original(self):
        p = self.full_piece()
        before = self.pictures(p), p.layout.rotation
        for vertical in (False, False, True, True):
            de.flip_pieces(self.g, [p.id], vertical)
        after = self.pictures(p)
        for kind in ("points", "parts"):
            for key, q in before[0][kind].items():
                self.near(after[kind][key], q)
        self.near(p.layout.rotation, before[1])

    def test_symmetric_piece_keeps_its_sides_sewn(self):
        p, q = piece(self.g, "Front"), piece(self.g, "Back", (1, 0))
        symmetry.make_symmetric(self.g, p.id)
        left, right = p.outline[3].id, p.outline[1].id
        own = seam(self.g, [d.Span(left, .2, .9)], [d.Span(q.outline[1].id)])
        self.g.stitches.append(d.Stitch(self.g.new_id("stitch"), "Row", [d.Span(left)]))
        p.graphics.append(d.Graphic(self.g.new_id("graphic"), "Logo", None, (.1, .1), .2, .1, .05))
        hole = d.Buttonhole(self.g.new_id("buttonhole"), (0, 0))
        q.buttonholes.append(hole)
        button = buttons.add(self.g, p.id, (-.1, .2))
        image = next(b for b in p.buttons if b.id != button.id)
        button.hole, button.fastened = hole.id, True
        before, row = ends(self.g, own.a), ends(self.g, self.g.stitches[0].spans)
        self.assertEqual(de.flip_plan(self.g, [p.id]), de.FlipPlan([p.id], set(), []))
        de.flip_pieces(self.g, [p.id])
        d.validate(self.g)
        self.near(ends(self.g, own.a), before)
        self.assertEqual(own.a[0].edge, right)
        self.near(ends(self.g, self.g.stitches[0].spans)[..., 0], .4 - row[..., 0])
        self.near(p.graphics[0].position, (-.1, .1))
        fastened = next(b for b in p.buttons if b.fastened)
        self.assertEqual((fastened.id, fastened.hole, button.hole), (image.id, hole.id, None))
        self.near(fastened.position, (-.1, .2))

    def test_linked_partner_flips_along(self):
        left = editing.add_polygon(self.g, "Left", [(0, 0), (.3, 0), (.2, .5), (0, .5)])
        right = mirroring.mirror_copy(self.g, [left.id])[0]
        boxes = [picking.piece_bounds(p) for p in (left, right)]
        before = copy.deepcopy(left.points), copy.deepcopy(right.points)
        de.flip_pieces(self.g, [left.id])
        for p, box in zip((left, right), boxes):
            self.near(picking.piece_bounds(p), box)
        for a, b in self.g.pairs[0].match.items():
            if a in left.points:
                self.near(np.multiply(left.points[a], (-1, 1)), right.points[b], 0)
                # About its own middle, so each stays over the same place in 3D.
                self.near(left.points[a][0] + before[0][a][0], 0)
        d.validate(self.g)

    def test_symmetric_tack_to_unflipped_cloth_stays_on_its_side_in_every_size(self):
        p, q = piece(self.g), piece(self.g, 'Other', (1, 0))
        symmetry.make_symmetric(self.g, p.id)
        for a, b in ((p, q), (q, p)):
            tacks.add(self.g, a.id, (.08, .12), b.id, (-.07, .13), length=.015, side='back')
        self.graded()
        for vertical in (False, True):
            before = {s.name: sizes.at_size(self.g, s.name) for s in self.g.sizes}
            de.flip_pieces(self.g, [p.id], vertical)
            for name, old in before.items():
                new = sizes.at_size(self.g, name)
                for tack in new.tacks:
                    was = tacks.ends(old, tacks.find(old, tack.id))
                    now = tacks.ends(new, tack)
                    for (old_piece, old_point), (new_piece, new_point) in zip(was, now):
                        self.near(new_point.position, old_point.position)
                        self.assertEqual(new_piece.id, old_piece.id)
                    self.assertEqual((tack.length, tack.side), (.015, 'back'))
                d.validate(new)

    def test_tacks_between_flipped_ends_and_on_the_same_piece_turn_with_cloth(self):
        p, q = piece(self.g), piece(self.g, 'Other', (1, 0))
        symmetry.make_symmetric(self.g, p.id)
        symmetry.make_symmetric(self.g, q.id)
        tacks.add(self.g, p.id, (.08, .12), q.id, (-.07, .13))
        tacks.add(self.g, p.id, (.09, .12), p.id, (-.08, .13))
        before = {x.id: x.position for own in self.g.pieces for x in own.tack_points}
        de.flip_pieces(self.g, [p.id, q.id])
        for own in self.g.pieces:
            for point in own.tack_points:
                self.near(point.position, np.multiply(before[point.id], (-1, 1)))
        self.assertEqual(len(self.g.tacks), 2)
        d.validate(self.g)

    def test_plan_groups_sewn_pieces_and_names_crossing_seams(self):
        a, b, c = (piece(self.g, n, (i, 0)) for i, n in enumerate("ABC"))
        seam(self.g, [d.Span(a.outline[1].id)], [d.Span(b.outline[3].id)])
        seam(self.g, [d.Span(b.outline[1].id)], [d.Span(c.outline[3].id)])
        self.assertEqual(de.flip_plan(self.g, [a.id]), de.FlipPlan([a.id], set(), [("A", "B")]))
        plan = de.flip_plan(self.g, [a.id, b.id])
        self.assertEqual((plan.together, plan.crossing), ({a.id, b.id}, [("B", "C")]))
        everything = de.flip_plan(self.g, [p.id for p in self.g.pieces])
        self.assertEqual((len(everything.together), everything.crossing), (3, []))

    def test_plan_ignores_disabled_sewing_and_accepts_an_iterator(self):
        p, q = piece(self.g), piece(self.g, "Other", (1, 0))
        own = seam(self.g, [d.Span(p.outline[0].id)], [d.Span(q.outline[0].id)], enabled=False)
        self.assertEqual(de.flip_plan(self.g, [p.id, q.id]).together, set())
        self.assertEqual(de.flip_plan(self.g, [p.id]).crossing, [])
        own.enabled = True
        partner = mirroring.mirror_copy(self.g, [p.id])[0]
        self.assertEqual(set(de.flip_plan(self.g, iter([p.id])).pieces), {p.id, partner.id})

    def test_symmetric_piece_moving_with_sewn_cloth_requires_its_other_sewn_pieces(self):
        front, left, right = (piece(self.g, n, (i, 0)) for i, n in enumerate(('Front', 'Left', 'Right')))
        symmetry.make_symmetric(self.g, front.id)
        seam(self.g, [d.Span(front.outline[3].id)], [d.Span(left.outline[1].id)])
        seam(self.g, [d.Span(front.outline[1].id)], [d.Span(right.outline[3].id)])
        self.assertEqual(de.flip_plan(self.g, [front.id]).crossing, [])
        plan = de.flip_plan(self.g, [front.id, left.id])
        self.assertEqual(plan.together, {front.id, left.id})
        self.assertEqual(plan.crossing, [('Front', 'Right')])
        self.assertEqual(de.flip_plan(self.g, [front.id, left.id, right.id]).crossing, [])

    def test_every_size_flips_about_its_own_middle(self):
        p = editing.add_polygon(self.g, "Panel", [(0, 0), (.4, 0), (.3, .5), (.1, .5)])
        p.points = {i: (x + .1, y) for i, (x, y) in p.points.items()}
        self.graded()
        before = {s.name: sizes.at_size(self.g, s.name).pieces[0] for s in self.g.sizes}
        de.flip_pieces(self.g, [p.id], True)
        for name, old in before.items():
            new = sizes.at_size(self.g, name).pieces[0]
            xs = [q[0] for q in old.points.values()]
            for pid, (x, y) in old.points.items():
                self.near(new.points[pid], (min(xs) + max(xs) - x, y))


class AlignTest(Case):
    def test_align_and_distribute_move_only_the_layout(self):
        places = [((0, 0), (.2, .3)), ((.35, .1), (.1, .5)), ((.5, -.2), (.4, .2)), ((1.2, .4), (.1, .1))]
        own = [piece(self.g, str(i), *box) for i, box in enumerate(places)]
        own[1].layout.rotation = .3
        ids = [p.id for p in own]
        cloth = [(dict(p.points), p.layout.rotation, p.placement) for p in own]

        def boxes(g):
            return np.array([picking.piece_bounds(g.piece(i)) for i in ids])
        start = boxes(self.g)
        low, high = start[:, 0].min(axis=0), start[:, 1].max(axis=0)
        for side, axis, value, target in (
                ("left", 0, lambda b: b[:, 0, 0], low[0]), ("right", 0, lambda b: b[:, 1, 0], high[0]),
                ("center", 0, lambda b: b[:, :, 0].mean(axis=1), (low[0] + high[0]) / 2),
                ("bottom", 1, lambda b: b[:, 0, 1], low[1]), ("top", 1, lambda b: b[:, 1, 1], high[1]),
                ("middle", 1, lambda b: b[:, :, 1].mean(axis=1), (low[1] + high[1]) / 2)):
            with self.subTest(side=side):
                g = copy.deepcopy(self.g)
                de.align_pieces(g, ids, side)
                self.near(value(boxes(g)), target)
                self.near(boxes(g)[:, :, 1 - axis], start[:, :, 1 - axis])
                self.assertEqual([(dict(p.points), p.layout.rotation, p.placement) for p in g.pieces], cloth)
        for axis in (0, 1):
            g = copy.deepcopy(self.g)
            de.distribute_pieces(g, ids, axis)
            after = boxes(g)
            order = np.argsort(start[:, :, axis].sum(axis=1))
            gaps = after[order[1:], 0, axis] - after[order[:-1], 1, axis]
            self.near(gaps, gaps[0])
            self.near(after[order[[0, -1]]], start[order[[0, -1]]])
        self.refuse("at least 2", de.align_pieces, ids[:1], "left")
        self.refuse("at least 3", de.distribute_pieces, ids[:2], 0)
        self.refuse("Align left", de.align_pieces, ids, "side")
        self.refuse("Distribute horizontally", de.distribute_pieces, ids, 2)


class StarterTest(Case):
    """Every operation on the built-in patterns, in three sizes."""

    def test_all_edits_keep_seams_and_sizes(self):
        for kind in ("tshirt", "trousers", "skirt", "sleeveless_top", "cape"):
            with self.subTest(kind=kind):
                g = self.graded(starters.draft(kind))
                limit = {(n, i): abs(v) for n, i, v in sizes.seam_differences(g, 0)}
                count, placements = len(g.seams), copy.deepcopy([p.placement for p in g.pieces])
                for index in range(len(g.pieces)):
                    p = g.pieces[index]
                    hem = min(p.outline, key=lambda e: p.points[e.start][1] + p.points[e.end][1])
                    de.divide_edges(g, [hem.id], 3)
                    p = g.pieces[index]
                    de.round_corners(g, [lowest_corner(p)], .015)
                de.flip_pieces(g, [p.id for p in g.pieces])
                d.validate(g)
                self.assertEqual(len(g.seams), count)
                self.assertEqual([p.placement for p in g.pieces], placements)
                for name, item, value in sizes.seam_differences(g, 0):
                    self.assertLess(abs(value), limit.get((name, item), 0) + .02, (name, item))


if __name__ == "__main__":
    unittest.main()
