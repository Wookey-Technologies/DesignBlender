# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

import numpy as np

from designblender.core import document as doc, curves, editing, lines, mirroring, placement, shaping, symmetry
from designblender.core.editing import EditError


def assert_symmetric(test, garment, piece):
    doc.validate(garment)
    ids = piece.symmetry
    test.assertIsNotNone(ids)
    for pid, pos in piece.points.items():
        test.assertEqual(piece.points[ids[pid]], (-pos[0], pos[1]))
    edges = {e.id: e for e in doc.piece_edges(piece)}
    for edge in edges.values():
        other = edges[ids[edge.id]]
        forward = edge.id == other.id and ids[edge.start] == edge.start
        a, b = editing.edge_curve(piece, edge), editing.edge_curve(piece, other)
        np.testing.assert_allclose(a * (-1, 1), b if forward else b[::-1], atol=1e-14, rtol=0)
        if edge.start_handle is not None:
            test.assertEqual(other.start_handle, ((0., edge.start_handle[1]) if forward else
                                                 (-edge.end_handle[0], edge.end_handle[1])))
    notches = {n.id: n for n in piece.notches}
    for notch in piece.notches:
        other = notches[ids[notch.id]]
        test.assertEqual(other.edge, ids[notch.edge])
        test.assertAlmostEqual(other.position, symmetry.image_fraction(piece, notch.edge, notch.position), places=14)


class SymmetryTest(unittest.TestCase):
    def rectangle(self, symmetric=True):
        g = doc.new_garment("g")
        p = editing.add_rectangle(g, "Back", (-.3, -.4), (.3, .4))
        if symmetric:
            symmetry.make_symmetric(g, p.id)
        return g, p

    def check(self, g, p):
        assert_symmetric(self, g, p)

    def unchanged(self, g, message, call):
        before = doc.dumps(g)
        with self.assertRaisesRegex(EditError, message):
            call()
        self.assertEqual(doc.dumps(g), before)

    def test_axes_through_corners_and_edges_keep_table_and_grain(self):
        shapes = [[(0, -.4), (.3, 0), (0, .4), (-.3, 0)],
                  [(-.3, -.4), (.3, -.4), (0, .4)],
                  [(-.3, -.4), (.3, -.4), (.3, .4), (-.3, .4)]]
        for corners in shapes:
            for angle in (0, .47, 1.2):
                with self.subTest(corners=corners, angle=angle):
                    g = doc.new_garment("g")
                    coords = np.array(corners) @ editing._rotation(angle).T + (.6, -.2)
                    p = editing.add_polygon(g, "Back", coords)
                    p.layout.rotation = .3
                    p.grain = .27
                    table = editing.to_table(p, list(p.points.values()))
                    grain = p.grain + p.layout.rotation
                    symmetry.make_symmetric(g, p.id)
                    self.check(g, p)
                    np.testing.assert_allclose(editing.to_table(p, list(p.points.values())), table, atol=1e-14)
                    self.assertAlmostEqual(math.remainder(p.grain + p.layout.rotation - grain, math.tau), 0)
                    self.assertEqual(len(p.outline), len(corners))

    def test_prefers_local_y_then_table_vertical(self):
        g, p = self.rectangle(False)
        p.layout.rotation = 1.4
        symmetry.make_symmetric(g, p.id)
        self.assertEqual(p.layout.rotation, 1.4)
        self.assertEqual(p.layout.position, (0, 0))
        g, p = self.rectangle(False)
        turn = editing._rotation(.8)
        p.points = {i: editing._vec(turn @ xy) for i, xy in p.points.items()}
        symmetry.make_symmetric(g, p.id)
        self.assertAlmostEqual(p.layout.rotation, .8 - math.pi / 2)
        self.check(g, p)

    def test_tolerance_failure_and_shape_link_refusal(self):
        g, p = self.rectangle(False)
        x, y = p.points[p.outline[0].start]
        p.points[p.outline[0].start] = (x + .0002, y)
        symmetry.make_symmetric(g, p.id)
        self.check(g, p)
        symmetry.clear_symmetry(g, [p.id])
        p.points[p.outline[0].start] = (x + .03, y + .06)
        self.unchanged(g, r"halves.*do not match.*mm", lambda: symmetry.make_symmetric(g, p.id))
        g, p = self.rectangle(False)
        partner = mirroring.mirror_copy(g, [p.id])[0]
        self.unchanged(g, partner.name, lambda: symmetry.make_symmetric(g, p.id))

    def test_points_first_named_axis_and_rotated_transforms(self):
        g, p = self.rectangle()
        a = p.outline[0].start
        b = p.symmetry[a]
        before = np.array(p.points[b])
        editing.transform_points(g, [b, a], (.03, .04))
        np.testing.assert_allclose(p.points[b], before + (.03, .04))
        self.check(g, p)
        axis = editing.split_edge(g, p.outline[0].id, .5)[0]
        editing.transform_points(g, [axis], (.07, .02))
        self.assertEqual(p.points[axis][0], 0)
        for matrix in (editing._rotation(.2), np.diag([1.2, .8])):
            editing.rotate_pieces(g, [p.id], .7, (0, 0))
            editing.transform_points(g, [b], matrix=matrix, pivot=(.01, -.02))
            self.check(g, p)
        editing.move_pieces(g, [p.id], (.2, .1))
        editing.scale_pieces(g, [p.id], (1.2, .8), (.1, 0))
        self.check(g, p)

    def test_curves_crossing_axis_handles_bend_split_delete(self):
        for fraction, extra in ((.5, 1), (.500001, 1), (.27, 2), (.73, 2)):
            g, p = self.rectangle()
            edge = p.outline[0]
            editing.set_curved(g, edge.id, True)
            editing.set_handles(g, edge.id, end_handle=(-.15, -.06))
            self.check(g, p)
            editing.bend_edge(g, edge.id, .38, (.01, -.03))
            self.check(g, p)
            original = editing.edge_curve(p, edge).copy()
            notch = lines.add_notch(g, edge.id, fraction)
            g.attachments.append(doc.Attachment(g.new_id("attachment"), "waist", [doc.Span(edge.id)]))
            g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(edge.id, 0, .5)], [doc.Span(edge.id, .5, 1)]))
            point, _ = editing.split_edge(g, edge.id, fraction)
            self.assertEqual(len(p.outline), 4 + extra)
            self.check(g, p)
            editing.delete_point(g, point)
            self.assertEqual(len(p.outline), 4)
            np.testing.assert_allclose(editing.edge_curve(p, p.outline[0]), original, atol=1e-9)
            self.check(g, p)
            self.assertEqual(len(g.seams), 1)
            self.assertEqual(len(g.attachments[0].spans), 1)

    def test_bending_near_axis_stays_tame(self):
        g, p = self.rectangle()
        edge = p.outline[0]
        editing.bend_edge(g, edge.id, .500001, (.01, .01))
        self.check(g, p)
        self.assertLess(np.linalg.norm(edge.start_handle), 1)

    def test_side_curve_edits_from_either_half(self):
        g, p = self.rectangle()
        for edge_id in (p.outline[1].id, p.outline[3].id):
            editing.set_curved(g, edge_id, True)
            editing.set_handles(g, edge_id, (.02, .03), (-.01, -.04))
            self.check(g, p)
            editing.bend_edge(g, edge_id, .4, (.02, .01))
            self.check(g, p)
            editing.split_edge(g, edge_id, .37)
            self.check(g, p)

    def test_lines_on_across_beside_axis_holes_flags_offset_delete(self):
        g, p = self.rectangle()
        for places, count in (([(0, -.2), (0, .2)], 1),
                              ([(-.2, .25), (.2, .25)], 2),
                              ([(-.2, -.2), (-.1, .05)], 4)):
            line = lines.add_line(g, p.id, places)
            self.assertEqual(len(p.lines), count)
            lines.set_fold(g, [line], .6, "valley")
            self.check(g, p)
        for line in list(p.lines):
            if any(l.id == line.id for l in p.lines):
                editing.delete_line(g, line.id)
                self.check(g, p)
        lid = lines.add_ellipse(g, p.id, (-.08, -.12), (.08, .12))
        lines.set_hole(g, [lid], True)
        self.check(g, p)
        lines.set_hole(g, [lid], False)
        hem = shaping.offset_line(g, p.id, .02)
        self.check(g, p)
        editing.delete_line(g, hem)
        editing.delete_line(g, lid)
        side = lines.add_line(g, p.id, [(-.2, -.2), (-.2, .2)])
        shaping.offset_line(g, side, .03)
        self.check(g, p)
        self.unchanged(g, "crosses another internal line", lambda: lines.add_line(g, p.id, [(-.1, -.1), (.15, .1)]))

    def test_attached_lines_and_axis_internal_edge_split(self):
        g, p = self.rectangle()
        line_id = lines.add_line(g, p.id, [(p.outline[0].id, .2), (-.1, -.1)])
        self.check(g, p)
        editing.delete_line(g, line_id)
        line_id = lines.add_line(g, p.id, [(0, -.2), (0, .2)])
        line = next(l for l in p.lines if l.id == line_id)
        editing.split_edge(g, line.edges[0].id, .3)
        self.check(g, p)
        self.assertEqual(len(line.edges), 2)
        editing.delete_point(g, line.edges[0].end)
        self.check(g, p)

    def test_notches_add_move_delete_and_duplicate(self):
        g, p = self.rectangle()
        for edge in (p.outline[0], p.outline[1]):
            notch = lines.add_notch(g, edge.id, .23)
            self.check(g, p)
            lines.move_notch(g, p.symmetry[notch], .17)
            self.check(g, p)
            lines.delete_notches(g, [notch])
            self.check(g, p)
        notch = lines.add_notch(g, p.outline[0].id, .50001)
        self.assertEqual(p.symmetry[notch], notch)
        self.assertEqual(p.notches[0].position, .5)
        lines.move_notch(g, notch, .3)
        self.assertEqual(p.notches[0].position, .5)
        copied = editing.duplicate_pieces(g, [p.id], (.8, 0))[0]
        self.check(g, copied)
        self.assertTrue(set(p.symmetry).isdisjoint(copied.symmetry))
        for call in (lambda: mirroring.mirror_copy(g, [p.id]),
                     lambda: mirroring.pair_pieces(g, copied.id, p.id)):
            self.unchanged(g, "Turn off symmetric editing of Back", call)

    def test_darts_axis_and_side_diamond_darts_and_offset(self):
        for position in (.5, .2):
            g, p = self.rectangle()
            shaping.add_dart(g, p.outline[0].id, position, .04, .08)
            self.check(g, p)
            self.assertEqual(len(g.seams), 1 if position == .5 else 2)  # each dart is sewn shut
            self.assertEqual(len(p.outline), 7 if position == .5 else 10)
        for center in ((0, 0), (-.17, 0)):
            g, p = self.rectangle()
            shaping.add_diamond_dart(g, p.id, center, .03, .15)
            self.check(g, p)
            self.assertEqual(len(g.seams), 1 if center[0] == 0 else 2)
            self.assertEqual(len(p.lines), 1 if center[0] == 0 else 2)
        g, p = self.rectangle()
        shaping.offset_outline(g, p.id, .03)
        self.check(g, p)
        lid = lines.add_line(g, p.id, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
        self.unchanged(g, "Turn off symmetric editing of Back first", lambda: shaping.cut(g, lid))
        self.unchanged(g, "Turn off symmetric editing of Back first", lambda: shaping.spread(g, lid, .01, .01))

    def test_unfold_keeps_original_ids_joins_lines_and_extends_attachments(self):
        g = doc.new_garment("g")
        p = editing.add_rectangle(g, "Half", (0, -.4), (.3, .4))
        p.layout.rotation = .7
        fold = p.outline[-1]
        # Add in table coordinates, using the fold midpoint as an attachment.
        places = [(fold.id, .5), tuple(editing.to_table(p, (0.05, 0)))]
        lid = lines.add_line(g, p.id, places)
        fold = p.outline[-1]
        nid = lines.add_notch(g, p.outline[0].id, .4)
        lines.add_notch(g, fold.id, .4)
        fold_ids = {e.id for e in p.outline if abs(p.points[e.start][0] + .15) < 1e-9 and abs(p.points[e.end][0] + .15) < 1e-9}
        original = set(p.points) | {e.id for e in p.outline if e.id not in fold_ids} | {lid, nid}
        g.attachments.append(doc.Attachment(g.new_id("attachment"), "waist", [doc.Span(p.outline[0].id, .2, .8)]))
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(p.outline[0].id)], [doc.Span(p.outline[2].id)]))
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(fold.id)], [doc.Span(p.outline[1].id)]))
        p.layout.rotation = .6
        before = {i: editing.to_table(p, pos) for i, pos in p.points.items()}
        symmetry.unfold(g, p.id, fold.id)
        self.check(g, p)
        self.assertTrue(original <= set(p.symmetry))
        for pid, pos in before.items():
            np.testing.assert_allclose(editing.to_table(p, p.points[pid]), pos, atol=1e-14)
        self.assertEqual(len(p.outline), 6)
        self.assertEqual(len(g.seams), 1)
        self.assertEqual(len(p.notches), 2)
        self.assertEqual(len(g.attachments[0].spans), 2)
        joined = next(l for l in p.lines if l.id == lid)
        self.assertEqual(len(joined.edges), 2)
        self.assertEqual(p.symmetry[lid], lid)

    def test_unfold_two_attached_ends_join_a_closed_line(self):
        g = doc.new_garment("g")
        p = editing.add_rectangle(g, "Half", (0, -.3), (.3, .3))
        fold = p.outline[-1]
        lid = lines.add_line(g, p.id, [(fold.id, .2), (.12, 0), (fold.id, .8)])
        symmetry.unfold(g, p.id, fold.id)
        self.check(g, p)
        line, = p.lines
        self.assertEqual(line.id, lid)
        self.assertTrue(line.closed)
        self.assertEqual(len(line.edges), 4)

    def test_moving_both_halves_follows_the_first_named_half(self):
        for curved in (1, 3):
            shapes = []
            for step in (1, -1):
                g, p = self.rectangle()
                editing.set_curved(g, p.outline[1].id, True)
                right = [i for i, (x, _) in p.points.items() if x > 0]
                left = [i for i in p.points if i not in right]
                first, second = (right, left) if curved == 1 else (left, right)
                want = copy.deepcopy(g)
                c, s = math.cos(.3), math.sin(.3)
                turn = {"matrix": ((c, -s), (s, c)), "offset": (.02, .01)}
                editing.transform_points(want, first, **turn)
                editing.transform_points(g, first[::step] + second[::step], **turn)
                self.check(g, p)
                self.assertEqual(p.points, want.pieces[0].points)
                shapes.append([(e.start_handle, e.end_handle) for e in p.outline])
                self.assertEqual(shapes[-1], [(e.start_handle, e.end_handle) for e in want.pieces[0].outline])
            self.assertEqual(*shapes)

    def test_new_frame_keeps_the_piece_in_place_in_3d(self):
        tube = doc.Guide("guide-1", "Tube", (.1, .2, .5), (1, 0, 0, 0), .8, .2, .2)
        places = (doc.Placement(location=(.2, .3, 1), rotation=(.8, .6, 0, 0)),
                  doc.Placement(guide="guide-1", around=.4, height=.3, tilt=.2))
        for place in places:
            for unfolding in (False, True):
                g = doc.new_garment("g")
                g.guides.append(copy.deepcopy(tube))
                coords = np.array([(-.1, -.1), (.1, -.1), (.1, .1), (-.1, .1)])
                p = editing.add_polygon(g, "Back", coords)
                p.points = {i: (x + .05, y - .03) for i, (x, y) in p.points.items()}
                p.placement = copy.deepcopy(place)
                old = copy.deepcopy(p)
                if unfolding:
                    symmetry.unfold(g, p.id, p.outline[1].id)
                else:
                    symmetry.make_symmetric(g, p.id)
                self.check(g, p)
                np.testing.assert_allclose(placement.positions(g, p, [p.points[i] for i in old.points]),
                                           placement.positions(g, old, list(old.points.values())), atol=1e-9)

    def test_unfold_refuses_curved_edge_and_straddling_piece(self):
        g, p = self.rectangle(False)
        editing.set_curved(g, p.outline[0].id, True)
        self.unchanged(g, "straight outline", lambda: symmetry.unfold(g, p.id, p.outline[0].id))
        g = doc.new_garment("g")
        p = editing.add_polygon(g, "Half", [(0, 0), (.3, 0), (.2, .2), (-.1, -.1), (-.1, .2)])
        self.unchanged(g, "one side", lambda: symmetry.unfold(g, p.id, p.outline[0].id))

    def test_structure_rejects_incomplete_noninvolution_wrong_kinds_ends_flags(self):
        g, p = self.rectangle()
        for mutate in (lambda p: p.symmetry.pop(next(iter(p.symmetry))),
                       lambda p: p.symmetry.update({p.outline[0].start: p.outline[0].id}),
                       lambda p: p.symmetry.update({p.outline[0].id: p.outline[1].id}),
                       lambda p: setattr(p.outline[0], "end", p.outline[2].start),
                       lambda p: setattr(p.outline[0], "end", "point-999")):
            work = copy.deepcopy(g)
            mutate(work.pieces[0])
            with self.assertRaises(doc.DocumentError):
                doc.validate(work)
        lid = lines.add_line(g, p.id, [(-.2, -.1), (-.1, .1)])
        p.lines[0].fold.angle = .2
        with self.assertRaisesRegex(doc.DocumentError, "flags"):
            doc.validate(g)
        p.lines[0].fold.angle = 0
        curved, _ = p.outline[1], editing.set_curved(g, p.outline[1].id, True)
        lines.add_notch(g, curved.id, .3)
        doc.validate(g)
        for change, message in ((lambda p: p.points.update({p.outline[0].start: (-.3, -.41)}), "points"),
                                (lambda p: setattr(p.outline[1], "start_handle", (.1, .2)), "curves"),
                                (lambda p: (setattr(p.outline[1], "start_handle", None),
                                            setattr(p.outline[1], "end_handle", None)), "curves"),
                                (lambda p: setattr(p.notches[0], "position", .31), "notches")):
            work = copy.deepcopy(g)
            change(work.pieces[0])
            with self.assertRaisesRegex(doc.DocumentError, f"symmetry {message} do not mirror"):
                doc.validate(work)

    def test_existing_marks_rotated_axis_and_incompatible_marks(self):
        g, p = self.rectangle(False)
        a = lines.add_line(g, p.id, [(-.2, -.15), (-.1, .1)])
        b = lines.add_line(g, p.id, [(.1, .1), (.2, -.15)])
        lid = lines.add_ellipse(g, p.id, (-.06, -.09), (.06, .09))
        lines.set_hole(g, [lid], True)
        lines.add_notch(g, p.outline[1].id, .3)
        lines.add_notch(g, p.outline[3].id, .7)
        turn = editing._rotation(.61)
        p.points = {i: editing._vec(turn @ xy + (.1, -.2)) for i, xy in p.points.items()}
        for edge in doc.piece_edges(p):
            if edge.start_handle is not None:
                edge.start_handle = editing._vec(turn @ edge.start_handle)
                edge.end_handle = editing._vec(turn @ edge.end_handle)
        p.layout.rotation = -.7
        symmetry.make_symmetric(g, p.id)
        self.check(g, p)
        self.assertEqual(p.symmetry[a], b)
        symmetry.clear_symmetry(g, [p.id])
        p.lines[0].fold.angle = .3
        self.unchanged(g, r"halves.*do not match.*mm", lambda: symmetry.make_symmetric(g, p.id))

    def test_enabling_reverses_matching_line_without_moving_marks_or_seams(self):
        g, p = self.rectangle(False)
        a = lines.add_line(g, p.id, [(-.2, -.15), (-.1, .1)])
        b = lines.add_line(g, p.id, [(.2, -.15), (.1, .1)])
        left, right = p.lines
        n0 = lines.add_notch(g, left.edges[0].id, .3)
        n1 = lines.add_notch(g, right.edges[0].id, .3)
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(left.edges[0].id, .2, .8)],
                               [doc.Span(right.edges[0].id, .2, .8)]))
        curve = editing.edge_curve(p, right.edges[0]).copy()
        symmetry.make_symmetric(g, p.id)
        self.check(g, p)
        self.assertEqual(p.symmetry[a], b)
        self.assertEqual(p.symmetry[n0], n1)
        np.testing.assert_array_equal(editing.edge_curve(p, right.edges[0]), curve[::-1])
        self.assertAlmostEqual(g.seams[0].b[0].start, .8)
        self.assertAlmostEqual(g.seams[0].b[0].end, .2)

    def test_new_line_touching_its_image_and_nearly_symmetric_line(self):
        g, p = self.rectangle()
        self.unchanged(g, "crosses another internal line",
                       lambda: lines.add_line(g, p.id, [(-.15, -.1), (0, .1)]))
        self.unchanged(g, "crosses another internal line",
                       lambda: shaping.add_diamond_dart(g, p.id, (-.01, 0), .08, .1))
        lid = lines.add_line(g, p.id, [(-.1, 0), (.10004, 0)])
        self.assertEqual(len(p.lines), 1)
        self.assertEqual(p.symmetry[lid], lid)
        self.check(g, p)

    def test_unfold_fold_marks_removed_and_corner_line_refused(self):
        g, p = self.rectangle(False)
        fold = p.outline[-1]
        # A line along the fold can occur in loaded documents.
        line = doc.InternalLine(g.new_id("line"), [doc.Edge(g.new_id("edge"), fold.start, fold.end)])
        p.lines.append(line)
        lines.add_notch(g, line.edges[0].id, .5)
        symmetry.unfold(g, p.id, fold.id)
        self.assertEqual(p.lines, [])
        self.assertEqual(p.notches, [])
        self.check(g, p)
        g, p = self.rectangle(False)
        fold = p.outline[-1]
        lines.add_line(g, p.id, [fold.start, (0, .1)])
        self.unchanged(g, "fold corner", lambda: symmetry.unfold(g, p.id, fold.id))
        g, p = self.rectangle(False)
        other = mirroring.mirror_copy(g, [p.id])[0]
        self.unchanged(g, other.name, lambda: symmetry.unfold(g, p.id, p.outline[-1].id))

    def test_literal_legacy_documents(self):
        v1 = '''{"schema_version":1,"garment":{"name":"old","default_fabric":"fabric-1","fabrics":[{"id":"fabric-1","name":"Default","density":0.15,"stretch_warp":3000,"stretch_weft":3000,"shear":25,"bend_warp":0.000006,"bend_weft":0.000006,"friction":0.3,"thickness":0.0006,"color":[0.8,0.8,0.8]}],"pieces":[{"id":"piece-9","name":"Back","points":{"point-2":[0,0],"point-3":[1,0],"point-4":[0,1]},"outline":[{"id":"edge-5","start":"point-2","end":"point-3","start_handle":null,"end_handle":null},{"id":"edge-6","start":"point-3","end":"point-4","start_handle":null,"end_handle":null},{"id":"edge-7","start":"point-4","end":"point-2","start_handle":null,"end_handle":null}],"lines":[],"notches":[],"grain":0,"fabric":null,"particle_distance":null,"state":"active","layout":{"position":[0,0],"rotation":0},"placement":null}],"seams":[],"pairs":[],"guides":[],"particle_distance":0.01,"next_id":10}}'''
        v2 = '''{"schema_version":2,"garment":{"name":"old","default_fabric":"fabric-1","fabrics":[{"id":"fabric-1","name":"Default","density":0.15,"stretch_warp":3000,"stretch_weft":3000,"shear":25,"bend_warp":0.000006,"bend_weft":0.000006,"friction":0.3,"thickness":0.0006,"color":[0.8,0.8,0.8]}],"pieces":[{"id":"piece-9","name":"Back","points":{"point-2":[0,0],"point-3":[1,0],"point-4":[0,1]},"outline":[{"id":"edge-5","start":"point-2","end":"point-3","start_handle":null,"end_handle":null},{"id":"edge-6","start":"point-3","end":"point-4","start_handle":null,"end_handle":null},{"id":"edge-7","start":"point-4","end":"point-2","start_handle":null,"end_handle":null}],"lines":[],"notches":[],"grain":0,"fabric":null,"particle_distance":null,"state":"active","layout":{"position":[0,0],"rotation":0},"placement":null}],"seams":[],"pairs":[],"guides":[],"particle_distance":0.01,"next_id":10,"attachments":[]}}'''
        self.assertEqual(doc.loads(v1).attachments, [])
        self.assertIsNone(doc.loads(v1).pieces[0].symmetry)
        self.assertIsNone(doc.loads(v2).pieces[0].symmetry)
        self.assertEqual(doc.loads(v2).stitches, [])
        self.assertEqual(json.loads(doc.dumps(doc.loads(v1)))['schema_version'], doc.SCHEMA_VERSION)
