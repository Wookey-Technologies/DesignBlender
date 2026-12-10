# SPDX-License-Identifier: Apache-2.0
import copy
import time

import numpy as np

from designblender.core import curves, document as doc, editing, lines, mirroring, placement, shaping
from designblender.core.editing import EditError
from test_editing import EditingTest, add_line, position


def detailed_piece(g):
    p = editing.add_polygon(g, "Left Front", [(0, 0), (.6, .03), (.52, .8), (.1, .7)])
    editing.set_curved(g, p.outline[1].id, True)
    editing.set_handles(g, p.outline[1].id, (.13, .15), (.04, -.12))
    fold = add_line(g, p, [(-.17, -.2), (-.12, -.05), (-.15, .08)])
    editing.set_curved(g, fold.edges[0].id, True)
    editing.set_handles(g, fold.edges[0].id, (.02, .03), (-.015, -.03))
    fold.fold = doc.Fold(.7, "valley")
    add_line(g, p, [(.02, -.1), (.15, -.08), (.09, .04)], closed=True)
    add_line(g, p, [(-.1, .18), (.03, .18), (.0, .28)], closed=True, hole=True)
    for e, f in ((p.outline[1], .23), (p.outline[1], .79), (fold.edges[0], .4)):
        lines.add_notch(g, e.id, f)
    p.grain, p.state, p.particle_distance = .4, "frozen", .025
    p.fabric = g.default_fabric
    p.layout = doc.Layout((.15, -.1), .37)
    p.placement = doc.Placement(location=(.2, .1, .8))
    return p


def independent_pair():
    g = doc.new_garment("Independent")
    a = detailed_piece(g)
    b = editing.duplicate_pieces(g, [a.id], (.8, .2))[0]
    b.name = "Right Front"
    rotation = editing._rotation(.83)
    for pid, value in b.points.items():
        b.points[pid] = editing._vec(rotation @ (np.array(value) * (-1, 1)) + (.12, -.08))
    for edge in doc.piece_edges(b):
        for field in ("start_handle", "end_handle"):
            h = getattr(edge, field)
            if h is not None:
                setattr(edge, field, editing._vec(rotation @ (np.array(h) * (-1, 1))))
    # Independently drawn paths may run the other way and start anywhere.
    for edges in [b.outline, *(l.edges for l in b.lines)]:
        ids = {e.id for e in edges}
        edges[:] = [shaping._reverse_edge(e, e.id) for e in reversed(edges)]
        for n in b.notches:
            if n.edge in ids:
                n.position = 1 - n.position
    b.outline[:] = b.outline[2:] + b.outline[:2]
    b.lines.reverse()
    for line in b.lines:
        if line.closed:
            line.edges[:] = line.edges[1:] + line.edges[:1]
    b.layout = doc.Layout((.9, -.2), -.7)
    b.placement = doc.Placement(location=(.7, 0, .9))
    return g, a, b


class MirrorCopyTest(EditingTest):
    def test_complete_copy_and_group_reflection(self):
        g = doc.new_garment("Mirror")
        a = detailed_piece(g)
        b = editing.add_rectangle(g, "CUFF RIGHT", (.7, -.2), (.95, .2))
        b.layout.rotation = -.45
        g.seams.extend([
            doc.Seam(g.new_id("seam"), [doc.Span(a.outline[0].id, .2, .8)], [doc.Span(b.outline[1].id, .9, .1)]),
            doc.Seam(g.new_id("seam"), [doc.Span(a.outline[1].id)], [doc.Span(a.outline[3].id)], fold=doc.Fold(.3)),
        ])
        g.attachments.append(doc.Attachment(g.new_id("attachment"), "waist",
                                            [doc.Span(a.lines[0].edges[0].id, .1, .8), doc.Span(b.outline[0].id)]))
        old = copy.deepcopy(g)
        right = max(curves.bounds(editing.to_table(p, editing.edge_curve(p, e)))[1][0]
                    for p in old.pieces for e in p.outline)
        copies = mirroring.mirror_copy(g, [a.id, b.id], gap=.07)
        self.assertEqual([p.name for p in copies], ["Right Front", "CUFF LEFT"])
        self.assertEqual((len(g.seams), len(g.attachments), len(g.pairs)), (4, 2, 2))
        for source, target, pair in zip(old.pieces, copies, g.pairs):
            self.assertIsNone(target.placement)
            for pid, xy in source.points.items():
                table = editing.to_table(source, xy)
                self.assertClose(editing.to_table(target, target.points[pair.match[pid]]),
                                 (2 * right + .07 - table[0], table[1]))
            for field in ("fabric", "state", "particle_distance"):
                self.assertEqual(getattr(source, field), getattr(target, field))
            self.assertEqual(target.grain, -source.grain)
            self.assertEqual([l.fold for l in source.lines], [l.fold for l in target.lines])
        for original, copied in zip(old.seams, g.seams[2:]):
            self.assertEqual(original.fold, copied.fold)
            self.assertEqual([(s.start, s.end) for s in original.a + original.b],
                             [(s.start, s.end) for s in copied.a + copied.b])
        doc.validate(g)
        self.assertMirrored(g)
        # Reject the whole selection before copying its first, unpaired piece.
        c = editing.add_rectangle(g, "Other", (2, 0), (3, 1))
        before = doc.dumps(g)
        with self.assertRaisesRegex(EditError, "Left Front.*already"):
            mirroring.mirror_copy(g, [c.id, a.id])
        self.assertEqual(doc.dumps(g), before)

    def test_names(self):
        for name, result in (("left sleeve", "right sleeve"), ("SLEEVE RIGHT", "SLEEVE LEFT"),
                             ("Front Left", "Front Right"), ("Leftover", "Leftover Mirrored"),
                             ("Front", "Front Mirrored"), ("Right", "Left")):
            self.assertEqual(mirroring._mirror_name(name), result)


class PairPiecesTest(EditingTest):
    def test_symmetric_outline_uses_lines_and_keeps_an_already_fitting_frame(self):
        g = doc.new_garment("Symmetric")
        a = editing.add_rectangle(g, "Left", (0, 0), (.6, .8))
        add_line(g, a, [(-.2, -.2), (-.1, -.2), (-.15, -.1)], closed=True)
        add_line(g, a, [(.1, .1), (.2, .15), (.1, .25)], closed=True)
        b = mirroring.mirror_copy(g, [a.id])[0]
        mirroring.unpair(g, [a.id])
        b.outline[:] = b.outline[2:] + b.outline[:2]
        b.lines.reverse()
        before = copy.deepcopy(b.layout)
        pair = mirroring.pair_pieces(g, a.id, b.id)
        self.assertEqual(b.layout, before)
        self.assertEqual(pair.match[a.lines[0].id], b.lines[1].id)
        self.assertMirrored(g)
        doc.validate(g)

    def test_independent_paths_keep_ids_table_and_spans(self):
        g, a, b = independent_pair()
        edge = b.outline[0]
        g.seams.append(doc.Seam(g.new_id("seam"), [doc.Span(edge.id, .1, .6)],
                                [doc.Span(b.lines[-1].edges[0].id, .9, .2)]))
        g.attachments.append(doc.Attachment(g.new_id("attachment"), "chest", [doc.Span(edge.id, .8, .3)]))
        old = copy.deepcopy(b)
        spans = [*g.seams[0].a, *g.seams[0].b, *g.attachments[0].spans]
        places = [[editing.to_table(b, position(g, s.edge, f)) for f in (s.start, s.end)] for s in spans]
        pair = mirroring.pair_pieces(g, a.id, b.id)
        self.assertEqual(set(old.points), set(b.points))
        self.assertEqual({e.id for e in doc.piece_edges(old)}, {e.id for e in doc.piece_edges(b)})
        for pid in b.points:
            self.assertClose(editing.to_table(b, b.points[pid]), editing.to_table(old, old.points[pid]))
        for span, expected in zip([*g.seams[0].a, *g.seams[0].b, *g.attachments[0].spans], places):
            self.assertClose([editing.to_table(b, position(g, span.edge, f)) for f in (span.start, span.end)], expected)
        self.assertEqual((b.name, b.fabric, b.state), (old.name, old.fabric, old.state))
        # It also stays where it was placed in 3D, although its own frame changed.
        self.assertClose(placement.positions(g, b, [b.points[i] for i in old.points]),
                         placement.positions(g, old, list(old.points.values())))
        for line in a.lines:
            self.assertEqual(line.fold, next(l.fold for l in b.lines if l.id == pair.match[line.id]))
        for n in a.notches:
            self.assertEqual(n.position, next(m.position for m in b.notches if m.id == pair.match[n.id]))
        doc.validate(g)
        self.assertMirrored(g)

    def test_edits_in_both_directions_after_pairing(self):
        for side in (0, 1):
            for action in ("point", "split", "dart"):
                with self.subTest(side=side, action=action):
                    g, a, b = independent_pair()
                    mirroring.pair_pieces(g, a.id, b.id)
                    p = g.pieces[side]
                    edge = p.outline[0]
                    if action == "point":
                        editing.transform_points(g, [edge.start], (.01, .01))
                    elif action == "split":
                        editing.split_edge(g, edge.id, .4)
                    else:
                        shaping.add_dart(g, edge.id, .5, .03, .1)
                    doc.validate(g)
                    self.assertMirrored(g)

    def test_rematch_from_either_side_and_unlink(self):
        g, a, b = independent_pair()
        pair = mirroring.pair_pieces(g, a.id, b.id)
        mirroring.set_link(g, pair.id, shape=False)
        self.assertEqual(pair.match, {})
        editing.transform_points(g, [b.outline[1].start], (.02, -.01))
        b.grain = .9
        mirroring.set_link(g, pair.id, shape=True, source_id=b.id)
        self.assertEqual(a.grain, -.9)
        self.assertMirrored(g)
        doc.validate(g)
        before = copy.deepcopy(g.pieces)
        mirroring.set_link(g, pair.id, placement=False)
        self.assertTrue(pair.shape)
        mirroring.set_link(g, pair.id, shape=False)
        self.assertEqual((g.pairs, pair.shape, pair.placement), ([pair], False, False))
        self.assertEqual(g.pieces, before)
        mirroring.set_link(g, pair.id, shape=True)
        self.assertMirrored(g)
        mirroring.unpair(g, [b.id])
        self.assertEqual(g.pairs, [])

    def test_counts_kinds_connections_and_conflicts_are_atomic(self):
        for problem in ("outline", "points", "notches", "lines", "kind", "edges", "connections", "pair"):
            with self.subTest(problem=problem):
                g, a, b = independent_pair()
                if problem == "outline":
                    editing.split_edge(g, b.outline[0].id, .5)
                elif problem == "points":
                    editing.split_edge(g, b.lines[0].edges[0].id, .5)
                elif problem == "notches":
                    b.notches.pop()
                elif problem == "lines":
                    editing.delete_line(g, b.lines[0].id)
                elif problem == "kind":
                    b.lines[0].hole = False
                elif problem == "edges":
                    e = b.lines[0].edges.pop()
                    b.lines[0].closed = b.lines[0].hole = False
                elif problem == "connections":
                    # Same counts, but an attached endpoint on only one side.
                    line = b.lines[-1]
                    pid = line.edges[0].start
                    line.edges[0].start = b.outline[0].start
                    del b.points[pid]
                    a.lines[0].edges[0].start = a.outline[1].start
                    del a.points[next(i for i in a.points if not any(i in (e.start, e.end) for e in doc.piece_edges(a)))]
                else:
                    mirroring.mirror_copy(g, [a.id])
                before = doc.dumps(g)
                with self.assertRaises(EditError):
                    mirroring.pair_pieces(g, a.id, b.id)
                self.assertEqual(doc.dumps(g), before)
                if problem == "outline":
                    with self.assertRaisesRegex(EditError, "Left Front has 4 outline points and Right Front has 5"):
                        mirroring.pair_pieces(g, a.id, b.id)

    def test_failed_relink_keeps_flags_and_match(self):
        g, a, b = independent_pair()
        pair = mirroring.pair_pieces(g, a.id, b.id)
        mirroring.set_link(g, pair.id, shape=False)
        editing.split_edge(g, b.outline[0].id, .5)
        before = doc.dumps(g)
        with self.assertRaises(EditError):
            mirroring.set_link(g, pair.id, shape=True, placement=False, source_id=b.id)
        self.assertEqual(doc.dumps(g), before)

    def test_different_shapes_do_not_tilt_the_kept_position(self):
        for turn, expected in ((0, 0), (.6, .6)):
            g = doc.new_garment("Straight")
            a = editing.add_rectangle(g, "A", (0, 0), (.4, .6))
            b = editing.add_rectangle(g, "B", (.6, 0), (1, .6))
            editing.transform_points(g, [a.outline[2].start], (.03, .05))
            b.points = {k: (x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn))
                        for k, (x, y) in b.points.items()}
            mirroring.pair_pieces(g, a.id, b.id)
            self.assertAlmostEqual(b.layout.rotation, expected, delta=0 if turn == 0 else .05)
            middle = np.mean([editing.to_table(b, p) for p in b.points.values()], axis=0)
            np.testing.assert_allclose(middle, (.8, .3), atol=.02)

    def test_many_moved_lines_keep_their_order_and_match_quickly(self):
        g = doc.new_garment("Pleats")
        a = editing.add_rectangle(g, "A", (0, 0), (1, .6))
        b = editing.add_rectangle(g, "B", (1.2, 0), (2.2, .6))
        for i in range(24):
            x = .04 + i * .0375
            lines.add_line(g, a.id, [(x, .1), (x, .5)])
            lines.add_line(g, b.id, [(2.2 - x - .024, .1), (2.2 - x - .024, .5)])  # over halfway to the next
        started = time.perf_counter()
        pair = mirroring.pair_pieces(g, a.id, b.id)
        self.assertLess(time.perf_counter() - started, 2)
        self.assertEqual([pair.match[l.id] for l in a.lines], [l.id for l in b.lines])
        self.assertFalse(pair.placement)
        doc.validate(g)

    def test_attached_internal_line_uses_outline_matches(self):
        g = doc.new_garment("Attached")
        a = editing.add_polygon(g, "Left", [(0, 0), (.4, 0), (.3, .6), (.0, .5)])
        lines.add_line(g, a.id, [(a.outline[0].id, .5), (.2, .2)])
        b = mirroring.mirror_copy(g, [a.id])[0]
        mirroring.unpair(g, [a.id])
        mirroring.pair_pieces(g, a.id, b.id)
        doc.validate(g)
        self.assertMirrored(g)
