# SPDX-License-Identifier: Apache-2.0
"""Joining outline runs, including randomized Cut round trips."""
import copy
import math
import unittest

import numpy as np

from designblender.core import curves, document as d, editing, graphics, layers, lines, mirroring, pins, shaping, symmetry
from designblender.core.editing import EditError


def cut_fixture(seed=0, kind="straight", details=True, baseline=False):
    rng = np.random.default_rng(seed)
    g = d.new_garment("Join")
    g.particle_distance = .035
    p = editing.add_rectangle(g, "Front", (0, 0), (.6, .7))
    p.placement = d.Placement(location=(.1, .2, .3))
    if kind == "curved":
        editing.set_curved(g, p.outline[0].id, True)
        editing.set_handles(g, p.outline[0].id, (.18, -.06), (-.16, -.04))
        editing.set_curved(g, p.outline[2].id, True)
        editing.set_handles(g, p.outline[2].id, (-.12, .05), (.21, .07))
    if details:
        hole = lines.add_rectangle(g, p.id, (.04, .2), (.12, .3))
        lines.set_hole(g, [hole], True)
        lines.add_line(g, p.id, [(.46, .42), (.52, .54)])
        lines.add_line(g, p.id, [(.06, .44), (.12, .52)])
        lines.add_notch(g, p.outline[0].id, .12)
        lines.add_notch(g, p.outline[2].id, .18)
        g.attachments.append(d.Attachment(g.new_id("attachment"), "waist", [d.Span(p.outline[0].id, .15, .85)]))
        q = editing.add_rectangle(g, "Other", (.8, 0), (1.4, .7))
        g.seams.append(d.Seam(g.new_id("seam"), [d.Span(p.outline[2].id, .91, .09)], [d.Span(q.outline[0].id, .12, .88)]))
        for image, pos, width in (("image-1", (0, 0), .55), ("image-2", (-.22, .2), .08), ("image-3", (.22, .2), .08)):
            p.graphics.append(d.Graphic(g.new_id("graphic"), "Print", image, pos, .17, width, .3))
    original = copy.deepcopy(p)
    original_marks = locations(g)
    x = float(rng.uniform(.43, .57))
    bottom, top = p.outline[0], p.outline[2]
    places = [(bottom.id, x)]
    if kind == "multi":
        places += [(.3 + float(rng.uniform(-.03, .03)), .23), (.3 + float(rng.uniform(-.03, .03)), .46)]
    places += [(top.id, 1 - x)]
    lid = lines.add_line(g, p.id, places)
    line = next(l for l in p.lines if l.id == lid)
    if kind == "curved":
        editing.set_curved(g, line.edges[0].id, True)
        editing.set_handles(g, line.edges[0].id, (.07, .23), (-.05, -.27))
    line.fold = d.Fold(.7, "valley")
    return (g, p, lid, original, original_marks) if baseline else (g, p, lid)


def locations(g):
    owners = g.edge_owners()
    def point(edge, fraction):
        p, e = owners[edge]
        c = editing.edge_curve(p, e)
        return tuple(curves.evaluate(c, curves.fraction_to_t(c, fraction)))
    return ({n.id: point(n.edge, n.position) for p in g.pieces for n in p.notches},
            {(item.id, side): [(point(s.edge, s.start), point(s.edge, s.end)) for s in getattr(item, side)]
             for items, side in ((g.attachments, "spans"), (g.seams, "a"), (g.seams, "b")) for item in items})


def two_rectangles(delta=0, reverse=False):
    g = d.new_garment("Two")
    a = editing.add_rectangle(g, "First", (0, 0), (.3, .5))
    b = editing.add_rectangle(g, "Second", (.8, 0), (1.1, .5 + delta))
    if reverse:
        mirroring._reverse_path(g, b, b.outline)
    ae = a.outline[1]
    be = next(e for e in b.outline if b.points[e.start][0] < 0 and b.points[e.end][0] < 0)
    bs = d.Span(be.id, 1, 0) if b.points[be.start][1] > b.points[be.end][1] else d.Span(be.id)
    seam = d.Seam(g.new_id("seam"), [d.Span(ae.id)], [bs])
    g.seams.append(seam)
    return g, a, b, seam


class JoinTest(unittest.TestCase):
    def test_edge_pin_stops_at_the_end_of_the_lining_on_either_piece(self):
        for side in (0, 1):
            g, a, b, seam = two_rectangles()
            panel = (a, b)[side]
            edge = panel.outline[0].id
            pins.add_paths(g, [edge])
            layers.add_layer(g, [panel.id], [edge], outside=False)
            shaping.join(g, seam.id)
            piece = g.piece(a.id)
            pin, = piece.pins
            held, = pins.path_edges(piece, pin.path)
            self.assertEqual(g.seams[0].a, [d.Span(held.id)])
            self.assertAlmostEqual(curves.length(editing.edge_curve(piece, held)), .3)

    def test_pin_on_join_requires_a_matching_kept_edge(self):
        g, a, b, seam = two_rectangles()
        pins.add_paths(g, [seam.b[0].edge])
        self.refuse(g, seam, 'Keep join line')
        shaping.join(g, seam.id, keep_line=True)
        self.assertEqual(a.pins[0].path, a.lines[0].edges[0].id)

    def refuse(self, g, seam, message, keep=False):
        before = d.dumps(g)
        with self.assertRaisesRegex(EditError, message):
            shaping.join(g, seam.id if hasattr(seam, "id") else seam, keep)
        self.assertEqual(d.dumps(g), before)

    def test_random_cut_round_trips_with_details_and_table_moves(self):
        for kind in ("straight", "curved", "multi"):
            for seed in range(12):
                with self.subTest(kind=kind, seed=seed):
                    g, p, lid, original, marks = cut_fixture(seed, kind, baseline=True)
                    shaping.cut(g, lid)
                    seam = g.seams[-1]
                    second = g.edge_owners()[seam.b[0].edge][0]
                    editing.move_pieces(g, [second.id], (3, -4))
                    editing.rotate_pieces(g, [p.id, second.id], .731, (1, 2))
                    kept_layout = copy.deepcopy(p.layout)
                    result = shaping.join(g, seam.id)
                    self.assertEqual(result['pieces'], [p.id])
                    self.assertEqual(p.layout, kept_layout)
                    self.assertEqual(p.placement, original.placement)
                    self.assertEqual(len(p.outline), 4)
                    self.assertEqual(len(p.lines), len(original.lines))
                    for edge in p.outline:
                        old = next(e for e in original.outline if e.id == edge.id)
                        np.testing.assert_allclose(editing.edge_curve(p, edge), editing.edge_curve(original, old), atol=1e-9, rtol=0)
                    for line in p.lines:
                        old_line = next(l for l in original.lines if l.id == line.id)
                        self.assertEqual((line.closed, line.hole, line.fold), (old_line.closed, old_line.hole, old_line.fold))
                        for edge, old_edge in zip(line.edges, old_line.edges):
                            np.testing.assert_allclose(editing.edge_curve(p, edge), editing.edge_curve(original, old_edge), atol=1e-9, rtol=0)
                    after = locations(g)
                    for before_items, after_items in zip(marks, after):
                        for key, value in before_items.items():
                            np.testing.assert_allclose(after_items[key], value, atol=1e-9, rtol=0)
                    self.assertEqual(len(p.graphics), len(original.graphics))
                    self.assertEqual([a.image for a in p.graphics], [a.image for a in original.graphics])
                    for a, b in zip(p.graphics, original.graphics):
                        np.testing.assert_allclose(a.position, b.position, atol=1e-10)
                    d.validate(g)

    def test_keep_line_fold_and_marks_from_both_runs(self):
        g, p, lid = cut_fixture(details=False, kind="multi")
        shaping.cut(g, lid)
        seam = g.seams[-1]
        for spans in (seam.a, seam.b):
            lines.add_notch(g, spans[0].edge, .3)
            g.attachments.append(d.Attachment(g.new_id("attachment"), "waist", [d.Span(spans[0].edge, .2, .7)]))
        result = shaping.join(g, seam.id, True)
        self.assertEqual(result['messages'], [])
        self.assertEqual(p.lines[0].fold, d.Fold(.7, "valley"))
        self.assertEqual(len(p.outline), 4)
        self.assertEqual(len(p.notches), 2)
        self.assertEqual(len(g.attachments), 2)
        self.assertTrue(all(n.edge in {e.id for e in p.lines[0].edges} for n in p.notches))
        d.validate(g)

    def test_drop_join_marks_reports_counts(self):
        g, p, lid = cut_fixture(details=False)
        shaping.cut(g, lid)
        seam = g.seams[-1]
        lines.add_notch(g, seam.a[0].edge, .2)
        lines.add_notch(g, seam.b[0].edge, .8)
        g.attachments.append(d.Attachment(g.new_id("attachment"), "waist", [d.Span(seam.a[0].edge)]))
        result = shaping.join(g, seam.id)
        self.assertEqual(result['messages'], ["Dropped 2 notches and 1 attachment span on the joined edge"])
        self.assertFalse(p.notches or g.attachments)

    def test_different_edge_counts_and_reversed_winding(self):
        for reverse in (False, True):
            g, a, b, seam = two_rectangles(reverse=reverse)
            editing.split_edge(g, seam.b[0].edge, .37)
            shaping.join(g, seam.id, True)
            self.assertEqual(len(a.lines[0].edges), 1)
            self.assertAlmostEqual(shaping._piece_area(a), .3)
            self.assertEqual(len(a.outline), 4)
            d.validate(g)

    def test_curved_runs_with_different_edge_counts(self):
        g, a, lid = cut_fixture(kind="curved", details=False)
        shaping.cut(g, lid)
        seam = g.seams[-1]
        editing.split_edge(g, seam.b[0].edge, .31)
        editing.split_edge(g, seam.b[-1].edge, .57)
        shaping.join(g, seam.id, True)
        d.validate(g)
        self.assertEqual(len(a.outline), 4)
        self.assertEqual(len(a.lines[0].edges), 1)

    def test_tolerance_snaps_without_stretching(self):
        g, a, b, seam = two_rectangles(.00008)
        old = copy.deepcopy(a)
        shaping.join(g, seam.id, True)
        self.assertEqual(a.layout, old.layout)
        self.assertEqual(a.lines[0].edges[0].start, old.outline[1].start)
        d.validate(g)

    def test_kept_settings_and_warnings(self):
        g, a, b, seam = two_rectangles()
        fabric = d.Fabric(g.new_id("fabric"), "Other")
        g.fabrics.append(fabric)
        b.fabric, b.grain, b.particle_distance = fabric.id, .3, .02
        a.name, a.state = "Kept", "frozen"
        old = copy.deepcopy(a)
        result = shaping.join(g, seam.id)
        for key in ('id', 'name', 'grain', 'fabric', 'layout', 'placement', 'state', 'particle_distance'):
            self.assertEqual(getattr(a, key), getattr(old, key))
        self.assertEqual(len(result['messages']), 3)

    def test_graphics_exact_copies_order_size_image_and_position(self):
        for changed in ('width', 'image', 'position', 'rotation', None):
            g, a, lid = cut_fixture(details=False)
            a.graphics = [d.Graphic(g.new_id('graphic'), 'Print', 'image-1', (0, 0), .3, .5, .5)]
            shaping.cut(g, lid)
            b = g.pieces[-1]
            if changed:
                setattr(b.graphics[0], changed, {'width': .500001, 'image': 'image-2', 'position': (.000001, 0), 'rotation': .300001}[changed])
            shaping.join(g, g.seams[-1].id)
            self.assertEqual(len(a.graphics), 2 if changed else 1)
        a = [d.Graphic(str(i), '', 'image-1', (i, 0), 0, 1, 1) for i in range(5)]
        result = shaping._join_graphics(a[:3], a[1:])
        self.assertEqual([g.id for g in result], [str(i) for i in range(5)])

    def test_partial_seam_between_pieces_survives_and_merges_spans(self):
        g, a, lid = cut_fixture()
        shaping.cut(g, lid)
        s = g.seams[0]
        self.assertEqual(len(s.a), 2)
        shaping.join(g, g.seams[-1].id)
        self.assertEqual(len(s.a), 1)
        self.assertEqual(len(s.b), 1)
        d.validate(g)

    def test_refusals_are_atomic(self):
        g, a, b, seam = two_rectangles(.001)
        self.refuse(g, seam, 'lengths differ by 1.000 mm')
        g, a, b, seam = two_rectangles()
        seam.enabled = False
        self.refuse(g, seam, 'Enable the seam')
        seam.enabled = True
        seam.b = [d.Span(a.outline[3].id, 1, 0)]
        self.refuse(g, seam, 'same piece')
        seam.b = [d.Span(b.outline[1].id)]
        self.refuse(g, seam, 'overlap')
        seam.b = [d.Span(b.outline[3].id, 1, 0)]
        seam.a[0].end = .5
        self.refuse(g, seam, 'whole outline edges')
        seam.a = [d.Span(a.outline[0].id), d.Span(a.outline[2].id)]
        self.refuse(g, seam, 'unbroken run')
        seam.a = [d.Span(e.id) for e in a.outline]
        self.refuse(g, seam, 'ring of cloth')
        seam.a = [d.Span(a.outline[1].id)]
        symmetry.make_symmetric(g, a.id)
        self.refuse(g, seam, 'symmetric editing')
        self.refuse(g, 'seam-999999', 'Unknown seam')

    def test_shape_difference_and_internal_edge_refusals(self):
        g, a, b, seam = two_rectangles()
        editing.set_curved(g, seam.a[0].edge, True)
        editing.set_curved(g, seam.b[0].edge, True)
        editing.set_handles(g, seam.a[0].edge, (.03, .16), (.03, -.16))
        editing.set_handles(g, seam.b[0].edge, (-.03, -.16), (-.03, .16))
        self.refuse(g, seam, 'shapes differ by .* mm')
        g, a, b, seam = two_rectangles()
        lid = lines.add_line(g, a.id, [(.1, .1), (.2, .4)])
        seam.a = [d.Span(a.lines[0].edges[0].id)]
        self.refuse(g, seam, 'outline of one piece')

    def test_other_seam_on_join_requires_line(self):
        g, a, b, seam = two_rectangles()
        other = d.Seam(g.new_id('seam'), [d.Span(seam.a[0].edge, .2, .8)], [d.Span(b.outline[0].id)])
        g.seams.append(other)
        self.refuse(g, seam, 'Another seam uses the joined edge')
        shaping.join(g, seam.id, True)
        self.assertIn(other, g.seams)
        self.assertEqual(other.a[0].edge, a.lines[0].edges[0].id)

    def test_lines_ending_at_join_and_corner_survive(self):
        for keep in (False, True):
            g, a, b, seam = two_rectangles()
            lid = lines.add_line(g, b.id, [(seam.b[0].edge, .4), (.95, .3)])
            shaping.join(g, seam.id, keep)
            self.assertEqual(len(a.lines), 2 if keep else 1)
            d.validate(g)

    def test_linked_mirrored_joins_and_missing_partner_refusal(self):
        for keep in (False, True):
            g, a, lid = cut_fixture(kind='curved', details=False)
            partner = mirroring.mirror_copy(g, [a.id])[0]
            shaping.cut(g, lid)
            self.assertEqual(len(g.pairs), 2)
            seam = g.seams[0]
            result = shaping.join(g, seam.id, keep)
            self.assertEqual(result['pieces'], [a.id, partner.id])
            self.assertEqual(len(g.pieces), 2)
            self.assertEqual(len(g.pairs), 1)
            d.validate(g)
        g, a, b, seam = two_rectangles()
        mirroring.mirror_copy(g, [a.id])
        self.refuse(g, seam, 'Both mirrored joins need matching seams')

    def test_closed_cut_already_makes_a_piece(self):
        g = d.new_garment('Closed cut')
        p = editing.add_rectangle(g, 'Panel', (0, 0), (.5, .6))
        lid = lines.add_rectangle(g, p.id, (.1, .1), (.3, .4))
        shaping.cut(g, lid)
        self.assertEqual(len(g.pieces), 2)
        self.assertTrue(p.lines[0].hole)
        self.assertAlmostEqual(shaping._piece_area(g.pieces[1]), .06)
        d.validate(g)


class JoinDetailTest(unittest.TestCase):
    def test_topstitching_on_the_joined_edge_stays_on_its_own_cloth(self):
        from designblender.core import stitches

        def rows(g, moves=()):
            found = []
            for piece in g.pieces:
                data = stitches.segments(g, piece.id).positions
                for _, removed, rotation, offset, _, _ in moves:
                    if piece.id == removed:
                        data = data @ rotation.T + offset
                found.append(data)
            found = np.concatenate(found)
            return found[np.lexsort(np.round(np.sort(found, axis=1).reshape(-1, 4), 6).T)].mean(axis=1)

        for reverse in (False, True):
            for swap in (False, True):
                for offset in (0, .006):
                    with self.subTest(reverse=reverse, swap=swap, offset=offset):
                        g, a, b, seam = two_rectangles(reverse=reverse)
                        if swap:
                            seam.a, seam.b = seam.b, seam.a
                            a, b = b, a
                        for side in (seam.a, seam.b):
                            stitches.add_stitch(g, [side[0].edge], rows=2, offset=offset, length=.01)
                        both = stitches.add_stitch(g, [e.id for e in a.outline[:2]] + [seam.a[0].edge])
                        before = copy.deepcopy(g)
                        result = shaping.join(g, seam.id, keep_line=True)
                        d.validate(g)
                        g.stitches = [s for s in g.stitches if s.length == .01]
                        before.stitches = [s for s in before.stitches if s.length == .01]
                        old, new = rows(before, result['moves']), rows(g)
                        gap = np.linalg.norm(old[:, None] - new, axis=2)
                        self.assertLess(gap.min(axis=1).max(), 2e-4)
                        if offset:  # thread right on an outline shows only once it is inside
                            self.assertEqual(len(old), len(new))
                            self.assertLess(gap.min(axis=0).max(), 2e-4)

    def test_dropped_topstitching_is_reported(self):
        from designblender.core import stitches
        g, a, b, seam = two_rectangles()
        kept = stitches.add_stitch(g, [e.id for e in a.outline])
        stitches.add_stitch(g, [seam.b[0].edge])
        result = shaping.join(g, seam.id)
        d.validate(g)
        self.assertEqual([s.id for s in g.stitches], [kept.id])
        self.assertIn("Dropped the topstitching along the joined edge", result['messages'])

    def test_dart_and_partial_dart_seam_survive(self):
        g, a, lid = cut_fixture(details=False)
        dart_id = shaping.add_dart(g, a.outline[1].id, .4, .05, .08)
        before = copy.deepcopy(next(s for s in g.seams if s.id == dart_id))
        shaping.cut(g, lid)
        shaping.join(g, g.seams[-1].id)
        self.assertEqual(next(s for s in g.seams if s.id == dart_id), before)
        d.validate(g)

    def test_reversed_outline_keeps_joined_notch_and_partial_seam_in_place(self):
        g, a, b, seam = two_rectangles(reverse=True)
        original = seam.b[0]
        lines.add_notch(g, original.edge, .2)
        other = d.Seam(g.new_id('seam'), [d.Span(original.edge, .3, .7)], [d.Span(a.outline[0].id, .1, .8)])
        g.seams.append(other)
        shaping.join(g, seam.id, True)
        n = a.notches[0]
        p, e = g.edge_owners()[n.edge]
        pos = curves.evaluate(editing.edge_curve(p, e), curves.fraction_to_t(editing.edge_curve(p, e), n.position))
        np.testing.assert_allclose(pos, (.15, -.15), atol=1e-10)
        self.assertAlmostEqual(other.a[0].start, .3)
        self.assertAlmostEqual(other.a[0].end, .7)
        d.validate(g)

    def test_curved_straight_parameterization_is_same_shape(self):
        g, a, b, seam = two_rectangles()
        editing.set_curved(g, seam.b[0].edge, True)
        editing.set_handles(g, seam.b[0].edge, (0, -.04), (0, .12))
        shaping.join(g, seam.id)
        d.validate(g)

    def test_missing_disabled_and_reversed_mirror_seams_are_atomic(self):
        g, a, lid = cut_fixture(details=False)
        mirroring.mirror_copy(g, [a.id])
        shaping.cut(g, lid)
        first, second = g.seams
        before = d.dumps(g)
        second.enabled = False
        disabled = d.dumps(g)
        with self.assertRaisesRegex(EditError, 'Enable the seam'):
            shaping.join(g, first.id)
        self.assertEqual(d.dumps(g), disabled)
        second.enabled = True
        g.seams.remove(second)
        missing = d.dumps(g)
        with self.assertRaisesRegex(EditError, 'Both mirrored joins'):
            shaping.join(g, first.id)
        self.assertEqual(d.dumps(g), missing)
        g.seams.append(second)
        second.a = [d.Span(s.edge, s.end, s.start) for s in reversed(second.a)]
        second.b = [d.Span(s.edge, s.end, s.start) for s in reversed(second.b)]
        second.a, second.b = second.b, second.a
        shaping.join(g, first.id, True)
        d.validate(g)

    def test_corner_is_kept_when_edges_cannot_rejoin(self):
        g, a, b, seam = two_rectangles()
        # The upper corner on the moving piece extends out from the kept one.
        b.points[b.outline[2].end] = (-.15, .3)
        b.points[b.outline[1].end] = (.15, .3)
        # Split the left edge so the join still covers exactly half a meter.
        point, _ = editing.split_edge(g, b.outline[3].id, .05 / .55)
        seam.b = [d.Span(b.outline[-1].id, 1, 0)]
        shaping.join(g, seam.id)
        self.assertGreater(len(a.outline), 4)
        d.validate(g)
