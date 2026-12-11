# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

import numpy as np

from designblender.core import attachments, curves, document as doc, editing, lines, picking, sewing, shaping
from designblender.core.editing import EditError
from samples import pair_up, two_panels


class AttachmentTest(unittest.TestCase):
    def rectangle(self):
        g = doc.new_garment("Held")
        p = editing.add_rectangle(g, "Panel", (0, 0), (.5, .6))
        return g, p

    def hold(self, g, spans):
        a = doc.Attachment(g.new_id("attachment"), "waist", spans)
        g.attachments.append(a)
        return a

    def test_literal_version_1_upgrades_and_new_versions_are_refused(self):
        text = '''{"schema_version":1,"garment":{"name":"Old garment","default_fabric":"fabric-1",
        "fabrics":[{"id":"fabric-1","name":"Default","density":0.15,"stretch_warp":3000,
        "stretch_weft":3000,"shear":25,"bend_warp":0.000006,"bend_weft":0.000006,
        "friction":0.3,"thickness":0.0006,"color":[0.8,0.8,0.8]}],"pieces":[],"seams":[],
        "pairs":[],"guides":[],"particle_distance":0.01,"next_id":2}}'''
        g = doc.loads(text)
        self.assertEqual(g.attachments, [])
        data = json.loads(doc.dumps(g))
        self.assertEqual(data["schema_version"], doc.SCHEMA_VERSION)
        self.assertEqual(data["garment"]["attachments"], [])
        for version in (0, doc.SCHEMA_VERSION + 1, 99, True):
            with self.subTest(version=version), self.assertRaisesRegex(doc.DocumentError, "schema version.*not supported"):
                doc.loads(text.replace('"schema_version":1', f'"schema_version":{json.dumps(version)}'))

    def test_validation_and_round_trip(self):
        g, p = self.rectangle()
        a = self.hold(g, [doc.Span(p.outline[0].id, .8, .2)])
        lid = lines.add_line(g, p.id, [(.1, .1), (.4, .1)])
        a.spans.append(doc.Span(p.lines[0].edges[0].id))
        self.assertEqual(doc.loads(doc.dumps(g)), g)
        cases = (("region", "head", "region"), ("width", 0, "width"),
                 ("stiffness", -1, "stiffness"), ("width", math.inf, "finite"),
                 ("stiffness", math.nan, "finite"), ("spans", [], "empty"),
                 ("spans", [doc.Span("edge-999")], "missing edge"),
                 ("spans", [doc.Span(p.outline[0].id, -.1, .5)], "within"),
                 ("spans", [doc.Span(p.outline[0].id, .5, .5)], "no length"),
                 ("id", p.id, "used by both"), ("id", "bad", "malformed"))
        for name, value, message in cases:
            bad = copy.deepcopy(g)
            setattr(bad.attachments[0], name, value)
            with self.subTest(name=name, value=value), self.assertRaisesRegex(doc.DocumentError, message):
                doc.validate(bad)
        self.assertEqual(lid, p.lines[0].id)

    def test_create_orders_connected_edges_and_multiple_pieces(self):
        g = two_panels()
        a, b = g.pieces
        selected = [a.outline[i].id for i in (0, 3, 2)] + [b.outline[0].id]
        held = attachments.add_attachment(g, selected, "waist")
        self.assertEqual([s.edge for s in held.spans[:3]], [a.outline[i].id for i in (0, 3, 2)])
        self.assertTrue(all(s.start > s.end for s in held.spans[:3]))
        self.assertEqual(held.spans[-1], doc.Span(b.outline[0].id))
        self.assertEqual((held.width, held.stiffness, held.enabled), (.03, None, True))
        doc.validate(g)
        for region in doc.ATTACHMENT_REGIONS:
            attachments.set_attachment(g, held.id, region=region)
            self.assertEqual(held.region, region)

    def test_create_internal_and_closed_runs_and_branch_refusal(self):
        g, p = self.rectangle()
        held = attachments.add_attachment(g, [e.id for e in reversed(p.outline)], "hips")
        self.assertIsNotNone(sewing.side_path(g, held.spans))
        self.assertEqual(len(held.spans), 4)
        attachments.delete_attachments(g, [held.id])
        lid = lines.add_line(g, p.id, [(p.outline[0].id, .5), (.25, .2), (.3, .3)])
        line = next(l for l in p.lines if l.id == lid)
        held = attachments.add_attachment(g, [e.id for e in reversed(line.edges)], "other")
        self.assertEqual(held.spans, [doc.Span(e.id) for e in line.edges])
        attachments.delete_attachments(g, [held.id])
        before = doc.dumps(g)
        with self.assertRaisesRegex(EditError, "branch"):
            attachments.add_attachment(g, [e.id for e in p.outline] + [line.edges[0].id], "other")
        self.assertEqual(doc.dumps(g), before)

    def test_refused_commands_are_atomic_and_full_coverage_is_checked(self):
        g, p = self.rectangle()
        eid = p.outline[0].id
        held = self.hold(g, [doc.Span(eid, .5, 0), doc.Span(eid, 1, .5)])
        held.enabled = False
        before = doc.dumps(g)
        calls = [lambda: attachments.add_attachment(g, [eid], "waist"),
                 lambda: attachments.add_attachment(g, [], "waist"),
                 lambda: attachments.add_attachment(g, [eid, "edge-999"], "waist"),
                 lambda: attachments.add_attachment(g, [eid], "bad"),
                 lambda: attachments.set_attachment(g, held.id, region="neck", width=0),
                 lambda: attachments.set_attachment(g, held.id, width=math.nan),
                 lambda: attachments.set_attachment(g, held.id, stiffness=math.inf),
                 lambda: attachments.set_attachment(g, held.id, stiffness=True),
                 lambda: attachments.set_attachment(g, held.id, enabled=1),
                 lambda: attachments.set_attachment(g, "attachment-999", width=.1),
                 lambda: attachments.delete_attachments(g, [held.id, "attachment-999"])]
        for call in calls:
            with self.assertRaises(EditError):
                call()
            self.assertEqual(doc.dumps(g), before)
        held.spans = [doc.Span(eid, .2, .8)]
        another = attachments.add_attachment(g, [eid], "neck")
        attachments.set_attachment(g, another.id, region="chest", width=.02, stiffness=500, enabled=False)
        self.assertEqual((another.region, another.width, another.stiffness, another.enabled), ("chest", .02, 500, False))
        attachments.set_attachment(g, another.id, stiffness=None)
        self.assertIsNone(another.stiffness)
        attachments.delete_attachments(g, [held.id, another.id])
        self.assertEqual(g.attachments, [])

    def test_split_and_merge_curved_reversed_partial_span(self):
        g, p = self.rectangle()
        edge = p.outline[0]
        editing.set_curved(g, edge.id, True)
        editing.set_handles(g, edge.id, (.1, .07), (-.1, .07))
        held = self.hold(g, [doc.Span(edge.id, .8, .2)])
        original = copy.deepcopy(held)
        point, added = editing.split_edge(g, edge.id, .4)
        self.assertEqual([s.edge for s in held.spans], [added, edge.id])
        np.testing.assert_allclose([(s.start, s.end) for s in held.spans], [(2/3, 0), (1, .5)])
        doc.validate(g)
        editing.delete_point(g, point)
        self.assertEqual(len(held.spans), 1)
        self.assertEqual(held.spans[0].edge, edge.id)
        np.testing.assert_allclose((held.spans[0].start, held.spans[0].end), (.8, .2))
        self.assertEqual(held.width, original.width)
        doc.validate(g)

    def test_remove_internal_endpoint_line_and_pieces(self):
        g, p = self.rectangle()
        lid = lines.add_line(g, p.id, [(.1, .1), (.2, .1), (.3, .1)])
        line = p.lines[0]
        held = attachments.add_attachment(g, [e.id for e in line.edges], "other")
        editing.delete_point(g, line.edges[0].start)
        self.assertEqual(len(held.spans), 1)
        editing.delete_line(g, lid)
        self.assertEqual(g.attachments, [])
        g = two_panels()
        a, b = g.pieces
        held = attachments.add_attachment(g, [a.outline[0].id, b.outline[0].id], "waist")
        editing.delete_pieces(g, [a.id])
        self.assertEqual(held.spans, [doc.Span(b.outline[0].id)])
        editing.delete_pieces(g, [b.id])
        self.assertEqual(g.attachments, [])
        doc.validate(g)

    def test_duplicate_only_complete_attachments_and_remap_all_fields(self):
        g = two_panels()
        a, b = g.pieces
        held = attachments.add_attachment(g, [a.outline[0].id], "waist")
        attachments.set_attachment(g, held.id, width=.07, stiffness=234, enabled=False)
        multi = attachments.add_attachment(g, [a.outline[2].id, b.outline[2].id], "hips")
        copied = editing.duplicate_pieces(g, [a.id], (1, 0))[0]
        self.assertEqual(len(g.attachments), 3)
        clone = g.attachments[-1]
        self.assertNotEqual(clone.id, held.id)
        self.assertEqual(clone.spans, [doc.Span(copied.outline[0].id)])
        self.assertEqual((clone.region, clone.width, clone.stiffness, clone.enabled), ("waist", .07, 234, False))
        clone.spans[0].start = .1
        self.assertEqual(held.spans[0].start, 0)
        copies = editing.duplicate_pieces(g, [a.id, b.id], (2, 0))
        self.assertEqual(len(g.attachments), 5)
        copied_multi = g.attachments[-1]
        self.assertEqual([s.edge for s in copied_multi.spans], [p.outline[2].id for p in copies])
        self.assertEqual(multi.spans[0].edge, a.outline[2].id)
        doc.validate(g)

    def test_dart_clips_held_line_and_drops_span_in_opening(self):
        g, p = self.rectangle()
        eid = p.outline[0].id
        held = self.hold(g, [doc.Span(eid, .9, .1)])
        lost = self.hold(g, [doc.Span(eid, .45, .55)])
        shaping.add_dart(g, eid, .5, .1, .1)
        self.assertNotIn(lost, g.attachments)
        self.assertEqual([s.edge for s in held.spans], [p.outline[3].id, eid])
        np.testing.assert_allclose([(s.start, s.end) for s in held.spans], [(.75, 0), (1, .25)])
        doc.validate(g)

    def test_open_cut_remaps_reversed_internal_spans_and_preserves_moved_outline(self):
        g, p = self.rectangle()
        lid = lines.add_line(g, p.id, [(p.outline[0].id, .3), (p.outline[2].id, .7)])
        line = p.lines[0]
        old_curve = editing.edge_curve(p, line.edges[0]).copy()
        held = self.hold(g, [doc.Span(line.edges[0].id, .2, .8)])
        outline = attachments.add_attachment(g, [e.id for e in p.outline], "waist")
        old_edges = [s.edge for s in outline.spans]
        shaping.cut(g, lid)
        self.assertEqual([s.edge for s in outline.spans], old_edges)
        owners = g.edge_owners()
        owner, edge = owners[held.spans[0].edge]
        np.testing.assert_allclose(editing.edge_curve(owner, edge), old_curve[::-1])
        np.testing.assert_allclose((held.spans[0].start, held.spans[0].end), (.8, .2))
        self.assertEqual({owners[s.edge][0].id for s in outline.spans}, {p.id for p in g.pieces})
        doc.validate(g)

    def test_closed_cut_keeps_boundary_attachment_and_moves_inner_line(self):
        g, p = self.rectangle()
        lid = lines.add_rectangle(g, p.id, (.1, .1), (.4, .5))
        loop = p.lines[0]
        held = attachments.add_attachment(g, [e.id for e in loop.edges], "chest")
        inner_lid = lines.add_line(g, p.id, [(.2, .2), (.3, .3)])
        inner = next(l for l in p.lines if l.id == inner_lid)
        other = attachments.add_attachment(g, [inner.edges[0].id], "other")
        old = copy.deepcopy(held)
        shaping.cut(g, lid)
        self.assertEqual(held, old)
        owners = g.edge_owners()
        self.assertEqual(owners[held.spans[0].edge][0].id, p.id)
        self.assertNotEqual(owners[other.spans[0].edge][0].id, p.id)
        doc.validate(g)

    def test_spread_bridges_forward_reverse_and_wraparound_and_removes_slash(self):
        for reverse, wrap in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(reverse=reverse, wrap=wrap):
                g, p = self.rectangle()
                held = attachments.add_attachment(g, [e.id for e in p.outline] if wrap else [p.outline[0].id], "waist")
                if reverse:
                    held.spans = [doc.Span(s.edge, s.end, s.start) for s in reversed(held.spans)]
                lid = lines.add_line(g, p.id, [(p.outline[0].id, .3), (p.outline[2].id, .7)])
                if wrap:
                    # Put the opened bottom corner at the run's closing boundary.
                    index = next(i for i, s in enumerate(held.spans) if s.edge == p.outline[1].id)
                    if reverse:
                        index += 1
                    held.spans = held.spans[index:] + held.spans[:index]
                lost = attachments.add_attachment(g, [p.lines[0].edges[0].id], "other")
                count = len(held.spans)
                shaping.spread(g, lid, .05, .05)
                self.assertNotIn(lost, g.attachments)
                self.assertEqual(len(held.spans), count + (2 if wrap else 1))
                self.assertIsNotNone(sewing.side_path(g, held.spans))
                doc.validate(g)

    def test_spread_does_not_extend_an_attachment_ending_at_slash(self):
        g, p = self.rectangle()
        self.hold(g, [doc.Span(p.outline[0].id, 0, .3)])
        lid = lines.add_line(g, p.id, [(p.outline[0].id, .3), (p.outline[2].id, .7)])
        before = copy.deepcopy(g.attachments)
        shaping.spread(g, lid, .03, .03)
        self.assertEqual(g.attachments, before)

    def test_linked_geometry_edits_remap_existing_partner_attachments_without_copying(self):
        g = two_panels()
        pair = pair_up(g)
        a, b = g.pieces
        editing._mirror_geometry(g, a)
        held = attachments.add_attachment(g, [a.outline[0].id], "waist")
        self.assertEqual(len(g.attachments), 1)
        partner_held = self.hold(g, [doc.Span(b.outline[0].id, .8, .2)])
        point, _ = editing.split_edge(g, a.outline[0].id, .5)
        self.assertEqual((len(held.spans), len(partner_held.spans)), (2, 2))
        editing.delete_point(g, pair.match[point])
        self.assertEqual((len(held.spans), len(partner_held.spans)), (1, 1))
        shaping.add_dart(g, a.outline[0].id, .5, .1, .1)
        self.assertEqual(len(g.attachments), 2)
        self.assertEqual((len(held.spans), len(partner_held.spans)), (2, 2))
        doc.validate(g)

    def test_geometry_only_edits_and_seam_edits_do_not_change_attachment_data(self):
        g = two_panels()
        a = g.pieces[0]
        held = attachments.add_attachment(g, [a.outline[0].id], "waist")
        original = copy.deepcopy(held)
        preview = editing.copy_pieces(g, [a.id])
        editing.transform_points(preview, a.points, offset=(.01, 0))
        editing.move_pieces(g, [a.id], (.1, .2))
        editing.rotate_pieces(g, [a.id], .2, (0, 0))
        editing.scale_pieces(g, [a.id], (1.1, .9), (0, 0))
        editing.transform_points(g, [a.outline[0].start], offset=(.01, .01))
        editing.set_curved(g, a.outline[0].id, True)
        editing.bend_edge(g, a.outline[0].id, .5, (0, -.01))
        shaping.offset_outline(g, a.id, .01)
        sewing.reverse_seam(g, g.seams[0].id)
        sewing.set_seam_side(g, g.seams[0].id, "a", [doc.Span(a.outline[1].id, .2, .8)])
        sewing.delete_seams(g, [s.id for s in g.seams])
        lines.set_fold(g, [], angle=.2)
        self.assertEqual(held, original)
        doc.validate(g)

    def test_pick_clips_band_to_own_cloth_holes_and_width(self):
        g, p = self.rectangle()
        held = attachments.add_attachment(g, [p.outline[0].id], "waist")
        for point, expected in (((.25, .015), held.id), ((.25, .031), None), ((.25, -.01), None)):
            hit = picking.pick_attachment(g, point)
            self.assertEqual(hit.id if hit else None, expected)
        lid = lines.add_line(g, p.id, [(.1, .2), (.4, .2)])
        held = attachments.add_attachment(g, [p.lines[0].edges[0].id], "chest")
        for y in (.18, .22):
            self.assertEqual(picking.pick_attachment(g, (.25, y)).id, held.id)
        held.enabled = False
        self.assertEqual(picking.pick_attachment(g, (.25, .22)).id, held.id)
        hole = lines.add_rectangle(g, p.id, (.2, .21), (.3, .3))
        lines.set_hole(g, [hole], True)
        self.assertIsNone(picking.pick_attachment(g, (.25, .22)))
        self.assertIsNotNone(lid)
        self.assertIsNotNone(hole)

    def test_new_diamond_hem_and_line_copy_do_not_copy_or_change_attachments(self):
        g, p = self.rectangle()
        held = attachments.add_attachment(g, [p.outline[0].id], "waist")
        original = copy.deepcopy(held)
        shaping.add_diamond_dart(g, p.id, (.25, .3), .03, .1)
        shaping.offset_line(g, p.id, .02)
        self.assertEqual(g.attachments, [original])
        hem = p.lines[-1]
        held_line = attachments.add_attachment(g, [e.id for e in hem.edges], "other")
        original_line = copy.deepcopy(held_line)
        lines.set_fold(g, [hem.id], .2)
        lines.line_to_piece(g, hem.id)
        self.assertEqual(g.attachments, [original, original_line])
        doc.validate(g)

    def test_linked_cut_spread_and_line_deletion_preserve_independent_attachments(self):
        for operation in ("cut", "spread", "delete"):
            with self.subTest(operation=operation):
                g = two_panels()
                pair = pair_up(g)
                a, b = g.pieces
                editing._mirror_geometry(g, a)
                held = attachments.add_attachment(g, [a.outline[0].id], "waist")
                other = attachments.add_attachment(g, [b.outline[0].id], "hips")
                lid = lines.add_line(g, a.id, [(a.outline[0].id, .3), (a.outline[2].id, .7)])
                other_lid = pair.match[lid]
                line = next(l for l in b.lines if l.id == other_lid)
                internal = attachments.add_attachment(g, [line.edges[0].id], "other")
                if operation == "cut":
                    shaping.cut(g, lid)
                    self.assertEqual(len(g.attachments), 3)
                    self.assertGreater(internal.spans[0].start, internal.spans[0].end)
                elif operation == "spread":
                    shaping.spread(g, lid, .02, .02)
                    self.assertEqual(len(g.attachments), 2)
                    self.assertEqual((len(held.spans), len(other.spans)), (3, 3))
                else:
                    editing.delete_line(g, lid)
                    self.assertEqual(len(g.attachments), 2)
                doc.validate(g)

    def test_pick_curved_band_rotated_piece_and_neighbor_across_seam(self):
        g, p = self.rectangle()
        e = p.outline[0]
        editing.set_curved(g, e.id, True)
        editing.set_handles(g, e.id, (.15, .1), (-.15, .1))
        held = attachments.add_attachment(g, [e.id], "waist")
        p.layout.rotation = .4
        curve = editing.edge_curve(p, e)
        middle = curves.evaluate(curve, .5)
        tangent = curves.tangent(curve, .5)
        normal = np.array([-tangent[1], tangent[0]])
        inside = editing.to_table(p, middle + .015 * normal)
        outside = editing.to_table(p, middle - .015 * normal)
        self.assertEqual(picking.pick_attachment(g, inside).id, held.id)
        self.assertIsNone(picking.pick_attachment(g, outside))
        # A sewn neighbor is still a different piece, even with cloth just across the line.
        g, p = self.rectangle()
        neighbor = editing.add_rectangle(g, "Neighbor", (0, -.2), (.5, 0))
        attachments.add_attachment(g, [p.outline[0].id], "waist")
        sewing.add_seam(g, [doc.Span(p.outline[0].id)], [doc.Span(neighbor.outline[2].id)])
        self.assertIsNone(picking.pick_attachment(g, (.25, -.015)))
        # Moving the neighbor over the band hides the held piece below it.
        editing.move_pieces(g, [neighbor.id], (0, .05))
        self.assertIsNone(picking.pick_attachment(g, (.25, .015)))


if __name__ == "__main__":
    unittest.main()
