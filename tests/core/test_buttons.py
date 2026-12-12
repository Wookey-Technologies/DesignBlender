# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

import numpy as np

from designblender.core import buttons, document as doc, editing, fabrics, graphics, lines, mirroring, placement, shaping, symmetry
from samples import assert_outward


class ButtonsTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment('Buttons')
        self.a = editing.add_rectangle(self.g, 'Front', (-.2, -.3), (.2, .3))
        self.b = editing.add_rectangle(self.g, 'Facing', (.3, -.3), (.7, .3))
        self.button = buttons.add(self.g, self.a.id, (.05, .05))
        self.hole = buttons.add(self.g, self.b.id, (-.05, .05), buttonhole=True)

    def fasten(self):
        paired, omitted = buttons.fasten(self.g, [self.button.id], [self.hole.id])
        self.assertEqual(paired, [(self.button.id, self.hole.id)])
        self.assertEqual(omitted, [])
        doc.validate(self.g)

    def test_defaults_roundtrip_and_older_files(self):
        self.assertEqual(self.button.diameter, .015)
        self.assertEqual(self.hole.length, .017)
        self.fasten()
        text = doc.dumps(self.g)
        self.assertEqual(json.loads(text)['schema_version'], doc.SCHEMA_VERSION)
        self.assertEqual(doc.loads(text), self.g)
        for version in range(1, 7):
            old = json.loads(text)
            old['schema_version'] = version
            for piece in old['garment']['pieces']:
                del piece['buttons']; del piece['buttonholes']
            loaded = doc.loads(json.dumps(old))
            self.assertFalse(any(buttons.items(p) for p in loaded.pieces))

    def test_resizing_linked_pieces_keeps_each_part_in_its_place(self):
        edge = buttons.add(self.g, self.a.id, (.2 - 2e-9, 0))
        inner = buttons.add(self.g, self.a.id, (.1, .1))
        copy_piece = mirroring.mirror_copy(self.g, [self.a.id])[0]
        editing.scale_garment(self.g, .1)
        doc.validate(self.g)
        self.assertNotIn(edge.id, [b.id for b in self.a.buttons])
        np.testing.assert_allclose(inner.position, (.01, .01))
        self.assertEqual(len(copy_piece.buttons), len(self.a.buttons))

    def test_rejected_fields_are_atomic(self):
        for item, field, value in ((self.button, 'diameter', 0), (self.button, 'diameter', math.inf),
                (self.hole, 'length', -1), (self.hole, 'rotation', math.nan),
                (self.button, 'position', (9, 0)), (self.button, 'position', (0, math.nan)),
                (self.button, 'color', (1, 2, 0)), (self.button, 'fastened', True),
                (self.button, 'hole', 'buttonhole-999'), (self.button, 'fastened', 1)):
            before = doc.dumps(self.g)
            with self.subTest(field=field, value=value), self.assertRaises(editing.EditError):
                buttons.set_parts(self.g, [item.id], **{field: value})
            self.assertEqual(doc.dumps(self.g), before)

    def test_positions_cannot_be_in_cutouts(self):
        line = lines.add_rectangle(self.g, self.a.id, (-.02, -.02), (.02, .02))
        lines.set_hole(self.g, [line], True)
        with self.assertRaisesRegex(editing.EditError, 'outside its holes'):
            buttons.add(self.g, self.a.id, (0, 0))
        self.button.position = (0, 0)
        with self.assertRaisesRegex(doc.DocumentError, 'outside its holes'):
            doc.validate(self.g)

    def test_one_fastened_button_per_hole_and_off_handling(self):
        self.fasten()
        other = buttons.add(self.g, self.a.id, (.08, .05))
        before = doc.dumps(self.g)
        pairs, omitted = buttons.fasten(self.g, [other.id], [self.hole.id])
        self.assertFalse(pairs)
        self.assertEqual(set(omitted), {other.id, self.hole.id})
        self.assertEqual(doc.dumps(self.g), before)
        fabrics.set_piece(self.g, [self.b.id], state='off')
        self.assertFalse(self.button.fastened)
        self.assertEqual(self.button.hole, self.hole.id)
        doc.validate(self.g)
        self.assertEqual(buttons.fastened_pairs(self.g), [])

    def test_delete_hole_and_piece_release_references(self):
        for action in ('hole', 'piece'):
            self.fasten()
            work = copy.deepcopy(self.g)
            if action == 'hole':
                buttons.delete(work, [self.hole.id])
            else:
                editing.delete_pieces(work, [self.b.id])
            b = buttons.find(work, self.button.id)[1]
            self.assertFalse(b.fastened)
            self.assertIsNone(b.hole)
            doc.validate(work)

    def test_ordered_pairing_omits_extras_and_occupied_holes(self):
        bs = [self.button] + [buttons.add(self.g, self.a.id, (.05, y)) for y in (-.1, .2)]
        hs = [self.hole] + [buttons.add(self.g, self.b.id, (-.05, y), buttonhole=True) for y in (-.1,)]
        paired, omitted = buttons.fasten(self.g, [b.id for b in reversed(bs)], [h.id for h in reversed(hs)])
        self.assertEqual(paired, [(bs[1].id, hs[1].id), (bs[0].id, hs[0].id)])
        self.assertEqual(omitted, [bs[2].id])
        buttons.unfasten(self.g, [hs[1].id])
        self.assertFalse(bs[1].fastened)

    def test_copy_together_and_alone(self):
        self.fasten()
        both = editing.duplicate_pieces(self.g, [self.a.id, self.b.id], (1, 0))
        self.assertTrue(both[0].buttons[0].fastened)
        self.assertEqual(both[0].buttons[0].hole, both[1].buttonholes[0].id)
        alone = editing.duplicate_pieces(self.g, [self.a.id], (2, 0))[0]
        self.assertFalse(alone.buttons[0].fastened)
        self.assertIsNone(alone.buttons[0].hole)
        ids = buttons.duplicate(self.g, [self.button.id, self.hole.id])
        b = buttons.find(self.g, ids[0])[1]
        self.assertTrue(b.fastened)
        self.assertEqual(b.hole, ids[1])
        b = buttons.find(self.g, buttons.duplicate(self.g, [self.button.id])[0])[1]
        self.assertFalse(b.fastened)
        doc.validate(self.g)

    def test_garment_and_piece_sizes_keep_real_dimensions(self):
        self.fasten()
        editing.scale_garment(self.g, 2)
        np.testing.assert_allclose(self.button.position, (.1, .1))
        self.assertEqual((self.button.diameter, self.hole.length), (.015, .017))
        editing.scale_pieces(self.g, [self.a.id], (1.5, .5), (0, 0))
        np.testing.assert_allclose(self.button.position, (.15, .05))
        self.assertEqual(self.button.diameter, .015)
        doc.validate(self.g)

    def test_move_rotate_and_reframe(self):
        initial = editing.to_table(self.a, self.button.position)
        editing.move_pieces(self.g, [self.a.id], (.1, .2))
        np.testing.assert_allclose(editing.to_table(self.a, self.button.position), initial+(.1, .2))
        editing.rotate_pieces(self.g, [self.a.id], .3, (0, 0))
        before = editing.to_table(self.a, self.button.position)
        origin, angle = np.array([.01, .02]), .6
        self.a.points = {i: editing._vec((np.array(p)-origin) @ editing._rotation(angle)) for i, p in self.a.points.items()}
        self.a.layout.position = editing._vec(editing.to_table(self.a, origin))
        self.a.layout.rotation += angle
        placement.move_origin(self.g, self.a, origin, angle)
        np.testing.assert_allclose(editing.to_table(self.a, self.button.position), before)
        doc.validate(self.g)

    def test_mirror_copy_and_linked_edits(self):
        self.fasten()
        copies = mirroring.mirror_copy(self.g, [self.a.id, self.b.id])
        cb, ch = copies[0].buttons[0], copies[1].buttonholes[0]
        self.assertTrue(cb.fastened)
        self.assertEqual(cb.hole, ch.id)
        np.testing.assert_allclose(cb.position, (-.05, .05))
        buttons.set_parts(self.g, [self.button.id], diameter=.018, position=(.06, .08))
        self.assertEqual(cb.diameter, .018)
        np.testing.assert_allclose(cb.position, (-.06, .08))
        self.assertEqual(len(buttons.fastened_pairs(self.g)), 2)
        doc.validate(self.g)
        buttons.delete(self.g, [self.hole.id])
        self.assertFalse(self.button.fastened or cb.fastened)
        doc.validate(self.g)

    def test_existing_pair_matches_parts_and_refuses_different_counts(self):
        other = editing.duplicate_pieces(self.g, [self.a.id], (1, 0))[0]
        pair = mirroring.pair_pieces(self.g, self.a.id, other.id)
        self.assertEqual(pair.match[self.button.id], other.buttons[0].id)
        buttons.set_parts(self.g, [self.button.id], diameter=.02)
        self.assertEqual(other.buttons[0].diameter, .02)
        doc.validate(self.g)

    def test_symmetric_parts_add_change_delete_and_pairs(self):
        symmetry.make_symmetric(self.g, self.a.id)
        symmetry.make_symmetric(self.g, self.b.id)
        self.assertEqual(len(self.a.buttons), 2)
        self.assertEqual(len(self.b.buttonholes), 2)
        self.fasten()
        pairs = buttons.fastened_pairs(self.g)
        self.assertEqual(len(pairs), 2)
        self.assertEqual({p[1][0] for p in pairs}, {-.05, .05})
        buttons.set_parts(self.g, [self.button.id], position=(.07, .06))
        self.assertEqual({b.position for b in self.a.buttons}, {(.07, .06), (-.07, .06)})
        axis = buttons.add(self.g, self.a.id, (0, .1), buttonhole=True)
        buttons.set_parts(self.g, [axis.id], rotation=.3)
        self.assertEqual(axis.rotation, 0)
        editing.split_edge(self.g, self.a.outline[0].id, .3)
        doc.validate(self.g)
        buttons.delete(self.g, [self.button.id])
        self.assertEqual(self.a.buttons, [])
        doc.validate(self.g)

    def test_unfold_carries_parts_and_internal_pair(self):
        half = editing.add_rectangle(self.g, 'Half', (.8, 0), (1, .4))
        b = buttons.add(self.g, half.id, (-.05, -.1))
        h = buttons.add(self.g, half.id, (-.05, .1), buttonhole=True)
        buttons.fasten(self.g, [b.id], [h.id])
        edge = half.outline[1]
        table = editing.to_table(half, b.position)
        symmetry.unfold(self.g, half.id, edge.id)
        self.assertEqual(len(half.buttons), 2)
        self.assertEqual(len(half.buttonholes), 2)
        np.testing.assert_allclose(editing.to_table(half, b.position), table)
        self.assertEqual(len([p for p in buttons.fastened_pairs(self.g) if p[0] == half.id]), 2)
        doc.validate(self.g)

    def test_cut_moves_anchor_to_one_half_and_join_keeps_ids(self):
        b0 = buttons.add(self.g, self.a.id, (-.1, -.1))
        cut = lines.add_line(self.g, self.a.id, [(self.a.outline[0].id, .5), (self.a.outline[2].id, .5)])
        pieces = shaping.cut(self.g, cut)
        self.assertEqual({buttons.find(self.g, b.id)[0].id for b in (b0, self.button)}, set(pieces))
        joined = shaping.join(self.g, self.g.seams[-1].id)
        self.assertEqual(buttons.find(self.g, b0.id)[0].id, joined['pieces'][0])
        self.assertEqual(buttons.find(self.g, self.button.id)[0].id, joined['pieces'][0])
        doc.validate(self.g)

    def test_closed_cut_and_hole_creation_drop_or_transfer(self):
        line = lines.add_rectangle(self.g, self.a.id, (.02, .02), (.09, .09))
        pieces = shaping.cut(self.g, line)
        self.assertEqual(buttons.find(self.g, self.button.id)[0].id, pieces[1])
        doc.validate(self.g)
        g = copy.deepcopy(self.g)
        p = g.piece(pieces[1])
        line = lines.add_rectangle(g, p.id, (.03, .03), (.07, .07))
        lines.set_hole(g, [line], True)
        self.assertFalse(p.buttons)
        doc.validate(g)

    def test_spread_and_pleat_move_parts_on_moving_side(self):
        for operation in ('spread', 'pleat'):
            work = copy.deepcopy(self.g)
            p = work.piece(self.a.id)
            item = buttons.find(work, self.button.id)[1]
            item.position = (-.15, .05)
            cut = lines.add_line(work, p.id, [(p.outline[0].id, .25), (p.outline[2].id, .75)])
            before = item.position
            if operation == 'spread':
                shaping.spread(work, cut, .02, .02)
            else:
                shaping.pleat(work, cut, .01, flip=True)
            self.assertNotEqual(item.position, before)
            self.assertEqual(item.diameter, .015)
            doc.validate(work)

    def test_outline_edits_remove_outside_parts_and_release_pair(self):
        self.fasten()
        shaping.offset_outline(self.g, self.b.id, -.18)
        self.assertFalse(self.b.buttonholes)
        self.assertIsNone(self.button.hole)
        self.assertFalse(self.button.fastened)
        doc.validate(self.g)
        self.button.position = (.19, 0)
        edge = self.a.outline[1]
        editing.transform_points(self.g, [edge.start, edge.end], offset=(-.1, 0))
        self.assertFalse(self.a.buttons)
        doc.validate(self.g)

    def test_even_spacing_and_picking(self):
        bs = [self.button] + [buttons.add(self.g, self.a.id, (.05, y)) for y in (-.15, .2)]
        buttons.space_evenly(self.g, [b.id for b in bs])
        self.assertAlmostEqual(self.button.position[1], .025)
        hit = buttons.pick(self.g, editing.to_table(self.a, self.button.position), .001)
        self.assertEqual(hit.id, self.button.id)
        self.assertEqual(buttons.pick(self.g, editing.to_table(self.b, self.hole.position), .001).id, self.hole.id)
        with self.assertRaisesRegex(editing.EditError, 'at least three'):
            buttons.space_evenly(self.g, [self.button.id, self.hole.id])

    def test_darts_remove_anchors_in_new_empty_cloth(self):
        self.fasten()
        # A diamond dart is a hole; its anchor and incoming fastening disappear.
        shaping.add_diamond_dart(self.g, self.b.id, editing.to_table(self.b, self.hole.position), .06, .1)
        self.assertEqual(self.b.buttonholes, [])
        self.assertFalse(self.button.fastened)
        doc.validate(self.g)
        p = self.a
        inside_dart = buttons.add(self.g, p.id, (.16, 0))
        untouched = self.button.position
        shaping.add_dart(self.g, p.outline[1].id, .5, .08, .12)
        self.assertNotIn(inside_dart.id, [b.id for b in p.buttons])
        self.assertEqual(self.button.position, untouched)
        doc.validate(self.g)

    def test_cut_on_anchor_removes_it_and_releases_target(self):
        self.fasten()
        x = self.hole.position[0]
        cut = lines.add_line(self.g, self.b.id, [(self.b.outline[0].id, (x+.2)/.4),
                                                (self.b.outline[2].id, (.2-x)/.4)])
        shaping.cut(self.g, cut)
        self.assertFalse(self.button.fastened)
        self.assertIsNone(self.button.hole)
        doc.validate(self.g)

    def test_linked_cut_preserves_parts_and_mirror_matches(self):
        other = mirroring.mirror_copy(self.g, [self.a.id])[0]
        buttons.add(self.g, self.a.id, (-.1, -.1), buttonhole=True)
        cut = lines.add_line(self.g, self.a.id, [(self.a.outline[0].id, .5), (self.a.outline[2].id, .5)])
        shaping.cut(self.g, cut)
        self.assertEqual(len(self.g.pairs), 2)
        self.assertEqual(sum(len(p.buttons) for p in self.g.pieces), 2)
        self.assertEqual(sum(len(p.buttonholes) for p in self.g.pieces), 3)
        doc.validate(self.g)

    def test_axis_anchor_boundary_and_bad_direct_data(self):
        with self.assertRaisesRegex(editing.EditError, 'inside the piece'):
            buttons.add(self.g, self.a.id, (.2, 0))
        for item, field, value in ((self.hole, 'rotation', math.inf),
                                  (self.button, 'hole', ['bad']),
                                  (self.button, 'color', (True, 0, 0))):
            work = copy.deepcopy(self.g)
            setattr(buttons.find(work, item.id)[1], field, value)
            with self.assertRaises(doc.DocumentError):
                doc.validate(work)
        original = doc.dumps(self.g)
        with self.assertRaises(editing.EditError):
            buttons.add(self.g, self.a.id, (0, 0), fastened=True)
        self.assertEqual(doc.dumps(self.g), original)

    def test_move_outside_stays_put_and_preview_never_changes_source(self):
        self.fasten()
        preview = editing.copy_pieces(self.g, [self.b.id])
        buttons.delete(preview, [self.hole.id])
        self.assertTrue(self.button.fastened)
        before = self.button.position
        omitted = buttons.transform_selected(self.g, [self.button.id], np.eye(2), np.zeros(2), np.array([3, 0]))
        self.assertEqual(omitted, [self.button.id])
        self.assertEqual(self.button.position, before)
        doc.validate(self.g)

    def test_copy_one_linked_button_does_not_reuse_external_hole_image(self):
        self.fasten()
        mirroring.mirror_copy(self.g, [self.b.id])
        copy_button_piece = mirroring.mirror_copy(self.g, [self.a.id])[0]
        self.assertFalse(copy_button_piece.buttons[0].fastened)
        self.assertIsNone(copy_button_piece.buttons[0].hole)
        editing.transform_points(self.g, [self.a.outline[0].start], offset=(.01, 0))
        buttons.set_parts(self.g, [self.button.id], diameter=.018)
        self.assertFalse(copy_button_piece.buttons[0].fastened)
        self.assertIsNone(copy_button_piece.buttons[0].hole)
        doc.validate(self.g)

    def test_surface_hardware_distance_guard_and_orientation(self):
        self.fasten()
        rest = np.array([[[-.2, -.3], [.2, -.3], [.2, .3]], [[-.2, -.3], [.2, .3], [-.2, .3]]])
        flat = np.concatenate((rest, rest))
        cloth = np.column_stack((flat.reshape(-1, 2), np.zeros(12))).reshape(-1, 3, 3)
        surface = ([self.a.id, self.b.id], np.array([0, 0, 1, 1]), flat, cloth)
        # Own and target flat anchors are 10 cm apart: the button stays at its anchor.
        v, f, slots = buttons.hardware(self.g, surface)
        np.testing.assert_allclose(v[0, :2], self.button.position)
        self.hole.position = (.06, .05)
        self.hole.rotation = .7
        v, f, slots = buttons.hardware(self.g, surface)
        np.testing.assert_allclose(v[0, :2], self.hole.position)
        self.assertTrue(np.isfinite(v).all())
        self.assertGreater(len(f), 1000)
        self.assertGreaterEqual(min(slots), 0)
        self.assertLess(max(slots), len(buttons.material_items(self.g)))
        self.b.state = 'off'
        self.assertEqual(buttons.fastened_pairs(self.g), [])

    def test_miniature_playback_keeps_distant_button_on_its_panel(self):
        self.fasten()
        rest = np.array([[[-.2, -.3], [.2, -.3], [.2, .3]], [[-.2, -.3], [.2, .3], [-.2, .3]]])
        flat = np.concatenate((rest, rest))
        cloth = np.column_stack((flat.reshape(-1, 2), np.zeros(12))).reshape(-1, 3, 3)
        pieces, owners = [self.a.id, self.b.id], np.array([0, 0, 1, 1])
        normal = buttons.hardware(self.g, (pieces, owners, flat, cloth), fastened={})[0]
        editing.scale_garment(self.g, 1 / 64)
        self.button.diameter /= 64
        self.hole.length /= 64
        saved = {}
        tiny = buttons.hardware(self.g, (pieces, owners, flat / 64, cloth / 64), fastened=saved)[0]
        self.assertFalse(saved[self.button.id])
        np.testing.assert_allclose(tiny * 64, normal, atol=1e-13)

    def test_faces_look_outward(self):
        rest = np.array([[[-.2, -.3], [.2, -.3], [.2, .3]], [[-.2, -.3], [.2, .3], [-.2, .3]]])
        flat = np.concatenate((rest, rest))
        cloth = np.column_stack((flat.reshape(-1, 2), np.zeros(12))).reshape(-1, 3, 3)
        surface = ([self.a.id, self.b.id], np.array([0, 0, 1, 1]), flat, cloth)
        v, f, slots = buttons.hardware(self.g, surface)
        assert_outward(self, v, f, slots)


if __name__ == '__main__':
    unittest.main()
