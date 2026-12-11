# SPDX-License-Identifier: Apache-2.0
import copy
import unittest

import numpy as np

from designblender.core import (
    attachments, document as doc, editing, lines, mirror_sewing, mirroring, sewing, sizes, starters, stitches, symmetry,
)
from designblender.core.document import Placement, Seam, Span, Zipper
from designblender.core.editing import EditError


def same(a, b):
    """Whether two seams sew the same cloth together, whichever side or end comes first."""
    def walks(seam):
        sides = [tuple((s.edge, round(s.start, 9), round(s.end, 9)) for s in side) for side in (seam.a, seam.b)]
        backward = [tuple((edge, end, start) for edge, start, end in reversed(side)) for side in sides]
        return min(tuple(sides), tuple(reversed(sides)), tuple(backward), tuple(reversed(backward)))
    return walks(a) == walks(b)


def one_side(garment):
    """Sew a garment again, only adding what its mirror image has not sewn. Returns it and the count."""
    work = copy.deepcopy(garment)
    work.seams.clear()
    sewn = 0
    for seam in garment.seams:
        if not any(same(seam, other) for other in work.seams):
            mirror_sewing.sew(work, seam.a, seam.b)
            sewn += 1
    return work, sewn


class Base(unittest.TestCase):
    """A left front, its linked copy, and a symmetric back. Edges run bottom, right, top, left."""

    def setUp(self):
        self.g = doc.new_garment("g")
        self.fl = editing.add_rectangle(self.g, "Left Front", (0, 0), (0.25, 0.6))
        self.fr = mirroring.mirror_copy(self.g, [self.fl.id])[0]
        self.back = self.symmetric("Back", (2, 0), (2.5, 0.6))

    def symmetric(self, name, corner, opposite):
        piece = editing.add_rectangle(self.g, name, corner, opposite)
        symmetry.make_symmetric(self.g, piece.id)
        return piece

    def edge(self, piece, index, start=0.0, end=1.0):
        return Span(piece.outline[index].id, start, end)

    def sew(self, a, b):
        seam = mirror_sewing.sew(self.g, a if isinstance(a, list) else [a], b if isinstance(b, list) else [b])
        doc.validate(self.g)
        return seam

    def assertSeams(self, *expected):
        seams = [Seam("", a if isinstance(a, list) else [a], b if isinstance(b, list) else [b]) for a, b in expected]
        self.assertEqual(len(self.g.seams), len(seams), self.g.seams)
        for seam in seams:
            self.assertTrue(any(same(seam, s) for s in self.g.seams), seam)

    def line(self, piece, points):
        points = editing.to_table(piece, np.array(points, float))
        line_id = lines.add_line(self.g, piece.id, [tuple(p) for p in points])
        return next(line for line in piece.lines if line.id == line_id)


class SewTest(Base):
    def test_whole_garments_from_one_side_match_the_seams_sewn_by_hand(self):
        for kind, count in (("tshirt", 6), ("trousers", 4), ("sleeveless_top", 2), ("skirt", 4),
                            ("scarf", 2), ("cape", 2), ("poncho", 1), ("tube", 4)):
            with self.subTest(kind):
                by_hand = starters.draft(kind)
                garment, sewn = one_side(by_hand)
                self.assertEqual(sewn, count)
                self.assertEqual(len(garment.seams), len(by_hand.seams))
                for seam in by_hand.seams:
                    self.assertEqual(sum(same(seam, s) for s in garment.seams), 1)
                doc.validate(garment)

    def test_pair_to_symmetric_piece(self):
        first = self.sew(self.edge(self.fl, 3), self.edge(self.back, 1, 1, 0))
        self.assertIs(first, self.g.seams[0])
        self.assertSeams((self.edge(self.fl, 3), self.edge(self.back, 1, 1, 0)),
                         (self.edge(self.fr, 3), self.edge(self.back, 3, 0, 1)))
        # The other side is there now, so sewing it again is refused as usual.
        with self.assertRaises(EditError):
            mirror_sewing.sew(self.g, [self.edge(self.fr, 3)], [self.edge(self.back, 3)])

    def test_pair_to_pair_from_either_member(self):
        left = editing.add_rectangle(self.g, "Front leg", (0, 2), (0.2, 2.4))
        right = mirroring.mirror_copy(self.g, [left.id])[0]
        self.sew(self.edge(self.fr, 0), self.edge(right, 2))
        self.assertSeams((self.edge(self.fr, 0), self.edge(right, 2)), (self.edge(self.fl, 0), self.edge(left, 2)))

    def test_two_symmetric_pieces(self):
        front = self.symmetric("Front", (3, 0), (3.5, 0.6))
        self.sew(self.edge(front, 1), self.edge(self.back, 3, 1, 0))
        self.assertSeams((self.edge(front, 1), self.edge(self.back, 3, 1, 0)),
                         (self.edge(front, 3, 1, 0), self.edge(self.back, 1)))

    def test_seams_that_are_their_own_image_are_sewn_once(self):
        tube = self.symmetric("Tube", (3, 0), (3.5, 0.6))
        for a, b in ((self.edge(self.fl, 1), self.edge(self.fr, 1)),  # center front
                     (self.edge(tube, 1), self.edge(tube, 3, 1, 0)),  # side of a tube
                     (self.edge(tube, 0, 0, .5), self.edge(tube, 0, 1, .5)),  # a dart on the middle
                     (self.edge(tube, 2), self.edge(self.back, 2))):  # collar to neckline
            self.g.seams.clear()
            self.sew(a, b)
            self.assertSeams((a, b))

    def test_dart_beside_the_middle(self):
        self.sew(self.edge(self.back, 0, .1, .2), self.edge(self.back, 0, .3, .2))
        self.assertSeams((self.edge(self.back, 0, .1, .2), self.edge(self.back, 0, .3, .2)),
                         (self.edge(self.back, 0, .9, .8), self.edge(self.back, 0, .7, .8)))

    def test_partial_gathered_and_one_to_several(self):
        self.sew(self.edge(self.fl, 3, .1, .4), self.edge(self.back, 1, .95, .2))
        self.assertSeams((self.edge(self.fl, 3, .1, .4), self.edge(self.back, 1, .95, .2)),
                         (self.edge(self.fr, 3, .1, .4), self.edge(self.back, 3, .05, .8)))
        image = self.g.seams[1]
        for side in "ab":
            self.assertAlmostEqual(sewing.side_length(self.g, getattr(self.g.seams[0], side)),
                                   sewing.side_length(self.g, getattr(image, side)))
        self.g.seams.clear()
        several = [self.edge(self.fl, 2, 1, 0), self.edge(self.fl, 1, 1, 0)]
        self.sew(several, self.edge(self.back, 1))
        self.assertSeams((several, self.edge(self.back, 1)),
                         ([self.edge(self.fr, 2, 1, 0), self.edge(self.fr, 1, 1, 0)], self.edge(self.back, 3, 1, 0)))

    def test_internal_lines_of_pairs(self):
        line = self.line(self.fl, [(-.05, -.1), (.05, -.1)])
        pocket = editing.add_rectangle(self.g, "Pocket", (0, 2), (.1, 2.1))
        other = mirroring.mirror_copy(self.g, [pocket.id])[0]
        match = self.g.pairs[0].match
        self.sew(self.edge(pocket, 0), Span(line.edges[0].id))
        self.assertSeams((self.edge(pocket, 0), Span(line.edges[0].id)),
                         (self.edge(other, 0), Span(match[line.edges[0].id])))

    def test_unrelated_layout_rotation_and_names(self):
        # A four-legged pair drawn apart, turned and paired later: only the match counts.
        fore = editing.add_polygon(self.g, "Hind A", [(5, 5), (5.3, 5), (5.25, 5.5), (5.1, 5.4)])
        twin = editing.add_polygon(self.g, "Saddle", [(7, 1), (7.3, 1), (7.2, 1.4), (7.05, 1.5)])
        editing.rotate_pieces(self.g, [twin.id], 2.1, (7, 1))
        mirroring.pair_pieces(self.g, fore.id, twin.id)
        mirror_sewing.sew(self.g, [self.edge(fore, 1, .2, .9)], [self.edge(self.back, 3, 0, .5)])
        ids = mirroring.find_pair(self.g, fore.id).match
        self.assertSeams((self.edge(fore, 1, .2, .9), self.edge(self.back, 3, 0, .5)),
                         (Span(ids[fore.outline[1].id], .2, .9), self.edge(self.back, 1, 1, .5)))


class NoGuessTest(Base):
    def test_a_neighbor_without_a_mirror_image(self):
        strap = editing.add_rectangle(self.g, "Sash", (3, 0), (3.1, .6))
        self.sew(self.edge(self.fl, 3), self.edge(strap, 1))
        self.assertEqual(len(self.g.seams), 1)
        mirroring.set_link(self.g, self.g.pairs[0].id, shape=False)
        self.sew(self.edge(self.fl, 1), self.edge(self.back, 1))
        self.assertEqual(len(self.g.seams), 2)

    def test_cloth_cannot_be_in_two_places(self):
        # One whole sleeve cap goes to one armhole, not to both.
        sleeve = self.symmetric("Sleeve", (3, 0), (3.4, .4))
        self.sew(self.edge(sleeve, 2), [self.edge(self.back, 3, .6, 1), self.edge(self.fl, 1, 1, .6)])
        self.assertEqual(len(self.g.seams), 1)
        self.g.seams.clear()
        self.sew(self.edge(self.fl, 1, 0, .6), self.edge(self.fr, 1, .1, .7))
        self.assertEqual(len(self.g.seams), 1)

    def test_a_pocket_on_one_side_stays_there(self):
        pocket = self.symmetric("Pocket", (3, 0), (3.1, .1))
        for base, line in ((self.back, self.line(self.back, [(-.16, .05), (-.16, -.05), (-.06, -.05), (-.06, .05)])),
                           (self.fl, self.line(self.fl, [(-.05, .05), (-.05, -.05), (.05, -.05), (.05, .05)]))):
            for edge, part in zip((3, 0, 1), line.edges):
                self.g.seams.clear()
                with self.subTest(base=base.name, edge=edge):
                    self.sew(self.edge(pocket, edge), Span(part.id))
                    self.assertEqual(len(self.g.seams), 1)

    def test_a_pocket_over_the_middle_gets_both_sides(self):
        pocket = self.symmetric("Pocket", (3, 0), (3.2, .1))
        line = self.line(self.back, [(-.1, .05), (-.1, -.05)])
        self.sew(self.edge(pocket, 3), Span(line.edges[0].id))
        self.assertSeams((self.edge(pocket, 3), Span(line.edges[0].id)),
                         (self.edge(pocket, 1, 1, 0), Span(self.back.symmetry[line.edges[0].id], 1, 0)))

    def test_local_symmetry_on_different_panels_is_not_a_mirror_pair(self):
        sleeve = self.symmetric("Sleeve", (3, 0), (3.4, .4))
        turn = np.sqrt(.5)
        for rotation, count in (((turn, 0, turn, 0), 1), ((1, 0, 0, 0), 2), ((0, 0, 1, 0), 2)):
            self.g.seams.clear()
            self.back.placement, sleeve.placement = Placement(), Placement(location=(.4, 0, 0), rotation=rotation)
            self.sew(self.edge(sleeve, 1), self.edge(self.back, 3))
            self.assertEqual(len(self.g.seams), count, rotation)

    def test_pairs_sew_on_an_asymmetric_body_without_a_common_mirror_plane(self):
        fore = editing.add_rectangle(self.g, "Foreleg", (0, 2), (.2, 2.4))
        twin = mirroring.mirror_copy(self.g, [fore.id])[0]
        turn = np.sqrt(.5)
        for piece, location, rotation in ((self.fl, (.4, 0, 0), (1, 0, 0, 0)),
                                          (self.fr, (-.4, 0, 0), (1, 0, 0, 0)),
                                          (fore, (0, .4, 0), (turn, 0, 0, turn)),
                                          (twin, (0, -.4, 0), (turn, 0, 0, turn))):
            piece.placement = Placement(location=location, rotation=rotation)
        self.sew(self.edge(self.fl, 0), self.edge(fore, 2))
        self.assertSeams((self.edge(self.fl, 0), self.edge(fore, 2)),
                         (self.edge(self.fr, 0), self.edge(twin, 2)))

    def test_other_side_already_sewn_differently(self):
        strap = editing.add_rectangle(self.g, "Sash", (3, 0), (3.1, .6))
        sewing.add_seam(self.g, [self.edge(self.fr, 3)], [self.edge(strap, 1)])
        self.sew(self.edge(self.fl, 3), self.edge(self.back, 1))
        self.assertEqual(len(self.g.seams), 2)
        # A facing over cloth that is sewn on both sides is no reason to stop.
        self.g.seams.clear()
        sewing.add_seam(self.g, [self.edge(self.back, 2)], [self.edge(strap, 1)])
        self.sew(self.edge(self.back, 2, 0, .3), self.edge(self.fl, 2))
        self.assertEqual(len(self.g.seams), 3)

    def test_errors_change_nothing(self):
        before = doc.dumps(self.g)
        with self.assertRaises(EditError):
            mirror_sewing.sew(self.g, [self.edge(self.fl, 3)], [self.edge(self.fl, 3)])
        self.assertEqual(doc.dumps(self.g), before)


class EditTest(Base):
    def setUp(self):
        super().setUp()
        self.seam = self.sew(self.edge(self.fl, 3), self.edge(self.back, 1, 1, 0))
        self.image = self.g.seams[1]

    def test_with_images_finds_exact_images_only(self):
        both = {self.seam.id, self.image.id}
        self.assertEqual(set(mirror_sewing.with_images(self.g, [self.seam.id])), both)
        self.assertEqual(set(mirror_sewing.with_images(self.g, [self.image.id])), both)
        # Sewn by hand the other way around, it is still the image.
        self.image.a, self.image.b = mirror_sewing._backward(self.image.b), mirror_sewing._backward(self.image.a)
        self.assertEqual(set(mirror_sewing.with_images(self.g, [self.seam.id])), both)
        sewing.reverse_seam(self.g, self.image.id)
        self.assertEqual(mirror_sewing.with_images(self.g, [self.seam.id]), [self.seam.id])
        center = self.sew(self.edge(self.fl, 1), self.edge(self.fr, 1))
        self.assertEqual(mirror_sewing.with_images(self.g, [center.id]), [center.id])

    def test_reversing_both_keeps_them_images(self):
        for seam_id in mirror_sewing.with_images(self.g, [self.seam.id]):
            sewing.reverse_seam(self.g, seam_id)
        self.assertEqual(len(mirror_sewing.with_images(self.g, [self.seam.id])), 2)

    def test_slide_moves_the_image_however_it_was_sewn(self):
        for turn in (False, True):
            with self.subTest(turn=turn):
                self.seam.a, self.image.b = [self.edge(self.fl, 3)], [self.edge(self.back, 3)]
                self.image.a = [self.edge(self.fr, 3)]
                if turn:
                    self.image.a, self.image.b = [self.edge(self.back, 3, 1, 0)], [self.edge(self.fr, 3, 1, 0)]
                mirror_sewing.slide(self.g, self.seam.id, "a", [self.edge(self.fl, 3), self.edge(self.fl, 0, 0, .5)])
                moved = [self.edge(self.fr, 3), self.edge(self.fr, 0, 0, .5)]
                self.assertEqual(self.image.b if turn else self.image.a, mirror_sewing._backward(moved) if turn else moved)
                self.assertEqual(len(mirror_sewing.with_images(self.g, [self.seam.id])), 2)

    def test_slide_without_an_image_changes_one_seam(self):
        sewing.delete_seams(self.g, [self.image.id])
        mirror_sewing.slide(self.g, self.seam.id, "a", [self.edge(self.fl, 3, 0, .5)])
        self.assertSeams((self.edge(self.fl, 3, 0, .5), self.edge(self.back, 1, 1, 0)))

    def test_slide_refusals_leave_both_seams_unchanged(self):
        before = doc.dumps(self.g)
        for seam_id, side, spans in ((self.seam.id, "a", []), (self.seam.id, "end", self.seam.a),
                                     ("missing", "a", self.seam.a)):
            with self.assertRaises(EditError):
                mirror_sewing.slide(self.g, seam_id, side, spans)
            self.assertEqual(doc.dumps(self.g), before)

    def test_slide_center_seam(self):
        center = self.sew(self.edge(self.fl, 1), self.edge(self.fr, 1))
        mirror_sewing.slide(self.g, center.id, "b", [self.edge(self.fr, 1, .2, 1)])
        self.assertEqual((center.a, center.b), ([self.edge(self.fl, 1, .2, 1)], [self.edge(self.fr, 1, .2, 1)]))

    def test_slide_a_side_that_is_its_own_image(self):
        collar = self.symmetric("Collar", (3, 0), (3.5, .1))
        seam = self.sew(self.edge(collar, 0), self.edge(self.back, 2, 1, 0))
        self.assertTrue(mirror_sewing.mirrors_itself(self.g, seam.id, "a"))
        self.assertFalse(mirror_sewing.mirrors_itself(self.g, self.seam.id, "a"))
        mirror_sewing.slide(self.g, seam.id, "a", [self.edge(collar, 0, 0, .9)])
        self.assertEqual(len(seam.a), 1)
        np.testing.assert_allclose((seam.a[0].start, seam.a[0].end), (.1, .9))
        mirror_sewing.slide(self.g, seam.id, "a", [self.edge(collar, 0, .2, .9)])
        np.testing.assert_allclose((seam.a[0].start, seam.a[0].end), (.2, .8))
        # Out around both corners, then back to the middle and no farther.
        mirror_sewing.slide(self.g, seam.id, "a", [self.edge(collar, 0, .2, 1), self.edge(collar, 1, 0, .5)])
        self.assertTrue(mirror_sewing._same_walk(
            seam.a, [self.edge(collar, 3, .5, 1), self.edge(collar, 0), self.edge(collar, 1, 0, .5)]), seam.a)
        before = doc.dumps(self.g)
        with self.assertRaises(EditError):
            mirror_sewing.slide(self.g, seam.id, "a", [self.edge(collar, 3, .5, 1), self.edge(collar, 0, 0, .4)])
        self.assertEqual(doc.dumps(self.g), before)

    def test_slide_separate_runs_that_are_their_own_image(self):
        skirt = self.symmetric("Skirt", (3, 0), (3.5, .6))
        runs = [self.edge(self.back, 0, 0, .3), self.edge(self.back, 0, .7, 1)]
        seam = self.sew(runs, self.edge(skirt, 2, 1, 0))
        for new in ([runs[0], self.edge(self.back, 0, .7, .9)], [self.edge(self.back, 0, .1, .3), runs[1]]):
            seam.a[:] = copy.deepcopy(runs)
            mirror_sewing.slide(self.g, seam.id, "a", new)
            np.testing.assert_allclose([(s.start, s.end) for s in seam.a], [(.1, .3), (.7, .9)])

    def test_new_zippers_close_from_mirrored_ends(self):
        for turn in (False, True):
            self.image.a, self.image.b = [self.edge(self.fr, 3)], [self.edge(self.back, 3)]
            if turn:
                sewing.set_zipper(self.g, [self.seam.id, self.image.id], enabled=False)
                self.image.a, self.image.b = [self.edge(self.fr, 3, 1, 0)], [self.edge(self.back, 3, 1, 0)]
            ids = mirror_sewing.with_images(self.g, [self.seam.id])
            sewing.set_zipper(self.g, ids, closed=.5)
            mirror_sewing.align_zippers(self.g, ids)
            self.assertEqual((self.seam.a, self.image.a), ([self.edge(self.fl, 3)], [self.edge(self.fr, 3)]))
            self.assertEqual(self.image.b, [self.edge(self.back, 3)])

    def test_adding_the_missing_zipper_keeps_existing_settings_and_closing_end(self):
        self.image.a = mirror_sewing._backward(self.image.a)
        self.image.b = mirror_sewing._backward(self.image.b)
        sewing.set_zipper(self.g, [self.seam.id], closed=.4, width=.008)
        sewing.set_zipper(self.g, [self.image.id])
        mirror_sewing.align_zippers(self.g, [self.image.id])
        self.assertEqual(self.image.zipper, self.seam.zipper)
        self.assertIsNot(self.image.zipper, self.seam.zipper)
        self.assertEqual(self.image.a, [self.edge(self.fr, 3)])

    def test_every_size_gets_both(self):
        sizes.add(self.g, "L")
        sizes.switch(self.g, "L")
        editing.transform_points(self.g, list(self.back.points), matrix=np.eye(2) * 1.2, pivot=(2.25, .3))
        self.g.seams.clear()
        self.g.size_base.spans.clear()
        for size in self.g.sizes:
            size.changes.spans.clear()
        back = self.g.piece(self.back.id)
        mirror_sewing.sew(self.g, [self.edge(self.fl, 3)], [self.edge(back, 1, 1, 0)])
        seam, image = self.g.seams
        mirror_sewing.slide(self.g, seam.id, "a", [self.edge(self.fl, 3, 0, .5)])
        sizes.validate(self.g)
        for name in ("Base", "L"):
            view = sizes.at_size(self.g, name)
            self.assertEqual([s.a for s in view.seams], [[self.edge(self.fl, 3, 0, .5)], [self.edge(self.fr, 3, 0, .5)]])
            self.assertEqual(len(mirror_sewing.with_images(view, [seam.id])), 2)


class MarkTest(Base):
    def edges(self, item):
        return {s.edge for s in item.spans}

    def test_stitching_and_holding_outline_edges_covers_both(self):
        edge, other = self.fl.outline[0].id, self.fr.outline[0].id
        stitch = mirror_sewing.add_stitch(self.g, [edge])
        held = mirror_sewing.add_attachment(self.g, [edge], "waist")
        self.assertEqual((self.edges(stitch), self.edges(held)), ({edge, other}, {edge, other}))
        self.assertEqual((len(self.g.stitches), len(self.g.attachments)), (1, 1))
        middle = self.back.outline[2].id
        self.assertEqual(self.edges(mirror_sewing.add_stitch(self.g, [middle])), {middle})

    def test_a_partner_stitched_by_hand_is_not_stitched_twice(self):
        edge, other = self.fl.outline[0].id, self.fr.outline[0].id
        stitches.add_stitch(self.g, [other])
        attachments.add_attachment(self.g, [other], "waist")
        self.assertEqual(self.edges(mirror_sewing.add_stitch(self.g, [edge])), {edge})
        self.assertEqual(self.edges(mirror_sewing.add_attachment(self.g, [edge], "waist")), {edge})

    def test_separate_attachments_on_internal_lines_are_images_without_an_offset(self):
        line = self.line(self.fl, [(-.05, -.1), (-.05, .1)])
        edge = line.edges[0].id
        other = self.g.pairs[0].match[edge]
        a = attachments.add_attachment(self.g, [edge], "waist")
        b = attachments.add_attachment(self.g, [other], "waist")
        self.assertEqual(set(mirror_sewing.with_images(self.g, iter([a.id]))), {a.id, b.id})

    def test_internal_line_threads_stay_on_mirrored_sides(self):
        line = self.line(self.fl, [(-.05, -.1), (-.05, .1)])
        stitch = mirror_sewing.add_stitch(self.g, [line.edges[0].id])
        self.assertEqual(len(self.g.stitches), 2)

        def check():
            own, other = (stitches.segments(self.g, p.id).positions for p in (self.fl, self.fr))
            self.assertGreater(len(own), 0)
            np.testing.assert_allclose(np.sort(own[..., 0] * -1, axis=None), np.sort(other[..., 0], axis=None), atol=1e-9)
        check()
        mirror_sewing.set_stitch(self.g, stitch.id, offset=-.01, rows=2)
        check()
        self.assertEqual([s.offset for s in self.g.stitches], [-.01, .01])
        self.assertEqual(len(mirror_sewing.with_images(self.g, [stitch.id])), 2)
        # One that was changed by itself no longer follows.
        stitches.set_stitch(self.g, self.g.stitches[1].id, rows=3)
        mirror_sewing.set_stitch(self.g, stitch.id, length=.004)
        self.assertEqual([s.length for s in self.g.stitches], [.004, .003])

    def test_seam_side_spans(self):
        side = [self.edge(self.fl, 3, 0, .5)]
        stitch = mirror_sewing.add_stitch(self.g, [side[0].edge], side)
        self.assertEqual(stitch.spans, [*side, self.edge(self.fr, 3, 0, .5)])


class MirrorCopyTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment("g")
        self.front = editing.add_rectangle(self.g, "Left Front", (0, 0), (0.25, 0.6))
        self.back = editing.add_rectangle(self.g, "Back", (2, 0), (2.5, 0.6))
        symmetry.make_symmetric(self.g, self.back.id)
        self.a, self.b = Span(self.front.outline[3].id, 0, .7), Span(self.back.outline[1].id, 1, 0)

    def test_copies_are_sewn_to_symmetric_neighbors_with_the_same_options(self):
        seam = sewing.add_seam(self.g, [self.a], [self.b])
        seam.enabled, seam.zipper = False, Zipper(closed=.4)
        seam.fold = doc.Fold(.7, "valley")
        held = attachments.add_attachment(self.g, [self.front.outline[0].id, self.back.outline[0].id], "waist")
        (copied,), messages = mirror_sewing.mirror_copy(self.g, [self.front.id])
        self.assertEqual(messages, [])
        _, image = self.g.seams
        self.assertEqual((image.a, image.b), ([Span(copied.outline[3].id, 0, .7)], [Span(self.back.outline[3].id)]))
        self.assertEqual((image.enabled, image.zipper, image.fold), (False, Zipper(closed=.4), seam.fold))
        self.assertIsNot(image.zipper, seam.zipper)
        self.assertEqual({s.edge for s in held.spans}, {p.outline[0].id for p in (self.front, self.back, copied)})
        doc.validate(self.g)

    def test_an_asymmetric_neighbor_is_named(self):
        symmetry.clear_symmetry(self.g, [self.back.id])
        sewing.add_seam(self.g, [self.a], [self.b])
        _, messages = mirror_sewing.mirror_copy(self.g, [self.front.id])
        self.assertEqual(messages, ["Right Front still needs sewing to Back"])
        self.assertEqual(len(self.g.seams), 1)

    def test_an_occupied_neighbor_is_left_alone_and_named(self):
        other = editing.add_rectangle(self.g, "Sash", (3, 0), (3.1, .6))
        sewing.add_seam(self.g, [self.a], [self.b])
        sewing.add_seam(self.g, [Span(self.back.outline[3].id)], [Span(other.outline[1].id)])
        _, messages = mirror_sewing.mirror_copy(self.g, [self.front.id])
        self.assertEqual(messages, ["Right Front still needs sewing to Back"])
        self.assertEqual(len(self.g.seams), 2)

    def test_pieces_copied_together_and_stitched_neighbors(self):
        yoke = editing.add_rectangle(self.g, "Left Yoke", (0, 1), (.25, 1.1))
        sewing.add_seam(self.g, [Span(yoke.outline[0].id)], [Span(self.front.outline[2].id, 1, 0)])
        sewing.add_seam(self.g, [self.a], [self.b])
        lines.add_line(self.g, self.front.id, [(.05, .2), (.05, .4)])
        edge = self.front.lines[0].edges[0].id
        stitches.add_stitch(self.g, [edge, self.back.outline[0].id])
        mirror_sewing.mirror_copy(self.g, [self.front.id, yoke.id])
        self.assertEqual(len(self.g.seams), 4)
        held, own, image = self.g.stitches
        self.assertEqual((len(held.spans), len(own.spans), len(image.spans), image.offset), (1, 1, 1, -own.offset))
        self.assertEqual(set(mirror_sewing.with_images(self.g, [image.id])), {own.id, image.id})
        doc.validate(self.g)

    def test_every_size(self):
        sewing.add_seam(self.g, [self.a], [self.b])
        sizes.add(self.g, "L")
        mirror_sewing.mirror_copy(self.g, [self.front.id])
        sizes.validate(self.g)
        for name in ("Base", "L"):
            self.assertEqual(len(sizes.at_size(self.g, name).seams), 2)


if __name__ == "__main__":
    unittest.main()
