# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import random
import unittest

import numpy as np

from designblender.core import buttons, document as doc, editing, fabrics, lines, mirroring, pins, placement, shaping, symmetry


class PinsTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment('Pins')
        self.a = editing.add_rectangle(self.g, 'Front', (-.2, -.3), (.2, .3))
        self.b = editing.add_rectangle(self.g, 'Back', (.3, -.3), (.7, .3))
        self.pin = pins.add(self.g, self.a.id, (.05, .05))

    def find(self, pin_id):
        return next((p, pin) for p in self.g.pieces for pin in p.pins if pin.id == pin_id)

    def test_defaults_and_roundtrip(self):
        self.assertTrue(self.pin.id.startswith('pin-'))
        self.assertEqual((self.pin.radius, self.pin.hold, self.pin.target, self.pin.enabled),
                         (.01, 'space', None, True))
        pins.add(self.g, self.b.id, (-.1, .2), radius=.3, hold='body', target=(1, -2, 3), enabled=False)
        text = doc.dumps(self.g)
        self.assertEqual(json.loads(text)['schema_version'], doc.SCHEMA_VERSION)
        self.assertEqual(doc.loads(text), self.g)
        self.assertEqual(doc.dumps(doc.loads(text)), text)

    def test_all_older_versions_load_without_pins(self):
        buttons.add(self.g, self.b.id, (0, 0))
        for version in range(1, 9):
            data = json.loads(doc.dumps(self.g))
            data['schema_version'] = version
            for piece in data['garment']['pieces']:
                del piece['pins']
                if version < 7:
                    del piece['buttons']
                    del piece['buttonholes']
            loaded = doc.loads(json.dumps(data))
            self.assertTrue(all(p.pins == [] for p in loaded.pieces))
            self.assertEqual(len(loaded.pieces[1].buttons), int(version >= 7))

    def test_bad_fields_leave_add_and_set_unchanged(self):
        bad = [('radius', v) for v in (0, -1, math.inf, math.nan, True, 'small')]
        bad += [('position', v) for v in ((.2, 0), (9, 0), (math.nan, 0), (0,), None, (True, 0))]
        bad += [('target', v) for v in ((0, 1), (0, 1, math.inf), (0, False, 0), 'abc', 1)]
        bad += [('hold', v) for v in ('other', None, True)]
        bad += [('enabled', v) for v in (0, 1, 'yes', None)]
        bad += [('id', 'pin-999'), ('unknown', 1)]
        for field, value in bad:
            before = doc.dumps(self.g)
            with self.subTest(field=field, value=value):
                with self.assertRaises(editing.EditError):
                    pins.set(self.g, [self.pin.id], **{field: value})
                with self.assertRaises(editing.EditError):
                    args = {'position': (0, 0), field: value}
                    pins.add(self.g, self.a.id, **args)
                self.assertEqual(doc.dumps(self.g), before)

    def test_set_is_atomic_across_different_pieces_and_unknown_ids(self):
        small = editing.add_rectangle(self.g, 'Small', (1, 0), (1.04, .04))
        other = pins.add(self.g, small.id, (0, 0))
        before = doc.dumps(self.g)
        for ids in ([self.pin.id, other.id], [self.pin.id, 'pin-999']):
            with self.assertRaises(editing.EditError):
                pins.set(self.g, ids, position=(.1, .1), target=(1, 2, 3))
            self.assertEqual(doc.dumps(self.g), before)
        pins.set(self.g, [self.pin.id, other.id, self.pin.id], target=np.array([1, 2, 3]), enabled=False)
        self.assertEqual(self.pin.target, (1., 2., 3.))
        self.assertEqual(other.target, self.pin.target)
        pins.set(self.g, [self.pin.id, other.id], target=None)
        self.assertIsNone(other.target)
        self.assertIs(self.a.pins[0], self.pin)

    def test_direct_invalid_document_and_json_are_rejected(self):
        for field, value in (('radius', 0), ('radius', math.inf), ('hold', 'elsewhere'),
                             ('enabled', 1), ('target', (1, 2)), ('target', (0, 0, math.nan)),
                             ('position', (.2, 0)), ('position', (True, 0)), ('id', self.a.id),
                             ('id', 'button-2'), ('id', 'pin-999')):
            g = copy.deepcopy(self.g)
            setattr(g.pieces[0].pins[0], field, value)
            with self.subTest(field=field, value=value), self.assertRaises(doc.DocumentError):
                doc.validate(g)
        for field, value in (('radius', 'big'), ('enabled', 1), ('hold', 'elsewhere'),
                             ('target', [1, 2]), ('position', [0, 0, 0]), ('extra', 1)):
            data = json.loads(doc.dumps(self.g))
            data['garment']['pieces'][0]['pins'][0][field] = value
            with self.assertRaises(doc.DocumentError):
                doc.loads(json.dumps(data))
        data = json.loads(doc.dumps(self.g))
        del data['garment']['pieces'][0]['pins']
        with self.assertRaises(doc.DocumentError):
            doc.loads(json.dumps(data))

    def test_patch_can_reach_beyond_the_edge_and_states_keep_pins(self):
        edge = pins.add(self.g, self.a.id, (.199, 0), radius=.5)
        off = pins.add(self.g, self.a.id, (0, 0), enabled=False)
        for state in ('frozen', 'off', 'active'):
            fabrics.set_piece(self.g, [self.a.id], state=state)
            self.assertEqual(self.a.pins, [self.pin, edge, off])
            self.assertEqual(pins.pins(self.g), [(self.a.id, self.pin), (self.a.id, edge)] if state == 'active' else [])
            doc.validate(self.g)

    def test_delete_does_not_affect_other_pins_or_buttons(self):
        button = buttons.add(self.g, self.a.id, (0, 0))
        other = pins.add(self.g, self.b.id, (0, 0))
        pins.delete(self.g, [self.pin.id, self.pin.id, 'pin-999'])
        self.assertEqual(pins.pins(self.g), [(self.b.id, other)])
        self.assertEqual(self.a.buttons, [button])
        editing.delete_pieces(self.g, [self.b.id])
        self.assertEqual(pins.pins(self.g), [])
        doc.validate(self.g)

    def test_copies_get_no_pins_and_pairs_do_not_match_them(self):
        pins.set(self.g, [self.pin.id], target=(1, 2, 3))
        duplicate = editing.duplicate_pieces(self.g, [self.a.id], (1, 0))[0]
        self.assertEqual(duplicate.pins, [])
        pair = mirroring.pair_pieces(self.g, self.a.id, duplicate.id)
        self.assertNotIn(self.pin.id, pair.match)
        other = pins.add(self.g, duplicate.id, (-.1, 0), hold='body')
        self.assertEqual(len(self.a.pins), 1)
        pins.set(self.g, [self.pin.id], radius=.02, target=(3, 2, 1))
        self.assertEqual(other.radius, .01)
        pins.delete(self.g, [self.pin.id])
        self.assertEqual(duplicate.pins, [other])
        mirrored = mirroring.mirror_copy(self.g, [self.b.id])[0]
        self.assertEqual(mirrored.pins, [])
        doc.validate(self.g)

    def test_mirror_copy_retains_original_pin_only(self):
        other = mirroring.mirror_copy(self.g, [self.a.id])[0]
        self.assertEqual(other.pins, [])
        self.assertEqual(self.a.pins, [self.pin])
        self.assertNotIn(self.pin.id, self.g.pairs[0].match)
        doc.validate(self.g)

    def test_symmetry_does_not_repeat_or_match_pins(self):
        symmetry.make_symmetric(self.g, self.a.id)
        self.assertEqual(self.a.pins, [self.pin])
        self.assertNotIn(self.pin.id, self.a.symmetry)
        other = pins.add(self.g, self.a.id, (-.1, 0), target=(1, 2, 3))
        pins.set(self.g, [other.id], position=(-.12, .1))
        self.assertEqual(self.pin.position, (.05, .05))
        editing.scale_pieces(self.g, [self.a.id], (1.2, .8), (0, 0))
        np.testing.assert_allclose(other.position, (-.144, .08))
        self.assertEqual(other.target, (1, 2, 3))
        pins.delete(self.g, [self.pin.id])
        self.assertEqual(self.a.pins, [other])
        doc.validate(self.g)

    def test_unfold_and_enabling_symmetry_keep_table_positions_and_targets(self):
        half = editing.add_rectangle(self.g, 'Half', (.8, 0), (1, .4))
        pin = pins.add(self.g, half.id, (-.05, -.1), target=(3, 2, 1))
        table = editing.to_table(half, pin.position)
        symmetry.unfold(self.g, half.id, half.outline[1].id)
        self.assertEqual(half.pins, [pin])
        self.assertNotIn(pin.id, half.symmetry)
        np.testing.assert_allclose(editing.to_table(half, pin.position), table)
        self.assertEqual(pin.target, (3, 2, 1))
        symmetry.clear_symmetry(self.g, [half.id])
        symmetry.make_symmetric(self.g, half.id)
        self.assertEqual(half.pins, [pin])
        np.testing.assert_allclose(editing.to_table(half, pin.position), table)
        self.assertEqual(pin.target, (3, 2, 1))
        doc.validate(self.g)

    def test_move_turn_resize_and_frame_changes(self):
        pins.set(self.g, [self.pin.id], target=(1, 2, 3))
        before = editing.to_table(self.a, self.pin.position)
        editing.move_pieces(self.g, [self.a.id], (.1, .2))
        np.testing.assert_allclose(editing.to_table(self.a, self.pin.position), before + (.1, .2))
        editing.rotate_pieces(self.g, [self.a.id], .4, (0, 0))
        button = buttons.add(self.g, self.a.id, self.pin.position)
        editing.scale_pieces(self.g, [self.a.id], (1.5, .7), (0, 0))
        np.testing.assert_allclose(self.pin.position, button.position)
        editing.transform_points(self.g, self.a.points, offset=(.02, -.01))
        np.testing.assert_allclose(self.pin.position, button.position)
        before = editing.to_table(self.a, self.pin.position)
        origin, angle = np.array([.01, .02]), .6
        self.a.points = {i: editing._vec((np.array(p) - origin) @ editing._rotation(angle)) for i, p in self.a.points.items()}
        self.a.layout.position = editing._vec(editing.to_table(self.a, origin))
        self.a.layout.rotation += angle
        placement.move_origin(self.g, self.a, origin, angle)
        np.testing.assert_allclose(editing.to_table(self.a, self.pin.position), before)
        self.assertEqual(self.pin.target, (1, 2, 3))
        self.assertEqual(self.pin.radius, .01)
        doc.validate(self.g)

    def test_scale_garment_uses_free_placement_center_and_keeps_radius(self):
        pins.set(self.g, [self.pin.id], target=(1, 2, 3), hold='body')
        self.a.placement = doc.Placement(location=self.pin.target)
        unset = pins.add(self.g, self.a.id, (-.1, 0))
        near = pins.add(self.g, self.a.id, (.2 - 2e-9, 0))
        editing.scale_garment(self.g, .1, center=(.3, -.4, .7))
        self.assertEqual(self.pin.target, self.a.placement.location)
        np.testing.assert_allclose(self.pin.target, (.37, -.16, .93))
        np.testing.assert_allclose(self.pin.position, (.005, .005))
        self.assertEqual(self.pin.radius, .01)
        self.assertIsNone(unset.target)
        self.assertNotIn(near, self.a.pins)
        before = doc.dumps(self.g)
        with self.assertRaises(editing.EditError):
            editing.scale_garment(self.g, math.inf)
        self.assertEqual(doc.dumps(self.g), before)
        doc.validate(self.g)

    def test_holes_remove_pins_and_refuse_adding_in_or_on_them(self):
        hole = lines.add_rectangle(self.g, self.a.id, (.02, .02), (.09, .09))
        lines.set_hole(self.g, [hole], True)
        self.assertEqual(self.a.pins, [])
        for position in ((.05, .05), (.02, .05)):
            with self.assertRaisesRegex(editing.EditError, 'outside its holes'):
                pins.add(self.g, self.a.id, position)
        lines.set_hole(self.g, [hole], False)
        pins.add(self.g, self.a.id, (.05, .05))
        doc.validate(self.g)

    def test_open_cut_removes_pin_on_cut_and_join_preserves_anchors(self):
        pins.set(self.g, [self.pin.id], target=(1, 2, 3))
        left = pins.add(self.g, self.a.id, (-.1, -.1), hold='body', enabled=False)
        axis = pins.add(self.g, self.a.id, (0, .1))
        cut = lines.add_line(self.g, self.a.id, [(self.a.outline[0].id, .5), (self.a.outline[2].id, .5)])
        pieces = shaping.cut(self.g, cut)
        self.assertEqual({self.find(pin.id)[0].id for pin in (left, self.pin)}, set(pieces))
        self.assertFalse(any(pin.id == axis.id for p in self.g.pieces for pin in p.pins))
        doc.validate(self.g)
        joined = shaping.join(self.g, self.g.seams[-1].id)
        self.assertEqual({self.find(pin.id)[0].id for pin in (left, self.pin)}, {joined['pieces'][0]})
        self.assertEqual(self.pin.target, (1, 2, 3))
        self.assertEqual((left.hold, left.enabled), ('body', False))
        doc.validate(self.g)

    def test_closed_cut_moves_pin_once_and_removes_boundary_pin(self):
        outside = pins.add(self.g, self.a.id, (-.1, 0))
        boundary = pins.add(self.g, self.a.id, (.02, .05))
        cut = lines.add_rectangle(self.g, self.a.id, (.02, .02), (.09, .09))
        pieces = shaping.cut(self.g, cut)
        self.assertEqual(self.find(self.pin.id)[0].id, pieces[1])
        self.assertEqual(self.find(outside.id)[0].id, pieces[0])
        self.assertFalse(any(pin.id == boundary.id for p in self.g.pieces for pin in p.pins))
        doc.validate(self.g)

    def test_join_converts_position_to_kept_frame_only(self):
        pins.set(self.g, [self.pin.id], target=(1, 2, 3))
        other = pins.add(self.g, self.b.id, (.1, .1), target=(-1, -2, -3))
        seam = doc.Seam(self.g.new_id('seam'), [doc.Span(self.a.outline[1].id)],
                        [doc.Span(self.b.outline[3].id, 1, 0)])
        self.g.seams.append(seam)
        result = shaping.join(self.g, seam.id)
        _, _, rot, offset, *_ = result['moves'][0]
        np.testing.assert_allclose(other.position, rot @ (.1, .1) + offset)
        self.assertEqual(other.target, (-1, -2, -3))
        self.assertEqual(self.find(other.id)[0].id, self.a.id)
        self.assertEqual(self.pin.target, (1, 2, 3))
        doc.validate(self.g)

    def test_spread_and_pleat_share_button_carrying(self):
        for operation in ('spread', 'pleat'):
            with self.subTest(operation=operation):
                g = copy.deepcopy(self.g)
                p, pin = g.pieces[0], g.pieces[0].pins[0]
                pin.position, pin.target = (-.15, .05), (1, 2, 3)
                button = buttons.add(g, p.id, pin.position)
                still = pins.add(g, p.id, (.1, .1))
                cut = lines.add_line(g, p.id, [(p.outline[0].id, .25), (p.outline[2].id, .75)])
                if operation == 'spread':
                    shaping.spread(g, cut, .02, .04)
                else:
                    shaping.pleat(g, cut, .01, flip=True)
                np.testing.assert_allclose(pin.position, button.position)
                self.assertNotEqual(pin.position, (-.15, .05))
                self.assertEqual(still.position, (.1, .1))
                self.assertEqual(pin.target, (1, 2, 3))
                self.assertEqual(pin.radius, .01)
                doc.validate(g)

    def test_linked_edits_carry_each_partners_own_pins(self):
        partner = mirroring.mirror_copy(self.g, [self.a.id])[0]
        own = pins.add(self.g, partner.id, (.16, -.1), target=(4, 5, 6))
        editing.scale_pieces(self.g, [self.a.id], (1.2, .8), (0, 0))
        np.testing.assert_allclose(own.position, (.192, -.08))
        self.assertEqual(own.target, (4, 5, 6))
        # A partial outline edit removes only the partner's pin when its cloth goes.
        edge = self.a.outline[3]
        editing.transform_points(self.g, [edge.start, edge.end], offset=(.1, 0))
        self.assertEqual(partner.pins, [])
        self.assertEqual(self.a.pins, [self.pin])
        doc.validate(self.g)

    def test_linked_cut_keeps_independent_counts_and_matches(self):
        partner = mirroring.mirror_copy(self.g, [self.a.id])[0]
        own = pins.add(self.g, partner.id, (.1, -.1))
        cut = lines.add_line(self.g, self.a.id, [(self.a.outline[0].id, .5), (self.a.outline[2].id, .5)])
        shaping.cut(self.g, cut)
        self.assertEqual(len(self.g.pairs), 2)
        self.assertEqual({pin.id for p in self.g.pieces for pin in p.pins}, {self.pin.id, own.id})
        self.assertTrue(all(self.pin.id not in pair.match and own.id not in pair.match for pair in self.g.pairs))
        doc.validate(self.g)

    def test_pairing_reframes_each_existing_pin_without_matching_counts(self):
        rotation, shift = editing._rotation(.6), np.array([.03, -.02])
        self.b.points = {i: editing._vec(rotation @ p + shift) for i, p in self.b.points.items()}
        own = pins.add(self.g, self.b.id, rotation @ (-.05, .1) + shift, target=(4, 5, 6))
        pins.add(self.g, self.b.id, rotation @ (.12, -.1) + shift)
        before = editing.to_table(self.b, own.position)
        pair = mirroring.pair_pieces(self.g, self.a.id, self.b.id)
        self.assertNotIn(own.id, pair.match.values())
        self.assertEqual(len(self.b.pins), 2)
        np.testing.assert_allclose(editing.to_table(self.b, own.position), before)
        self.assertEqual(own.target, (4, 5, 6))
        doc.validate(self.g)

    def test_enabling_symmetry_changes_pin_frame_without_repeating_it(self):
        rotation, shift = editing._rotation(.3), np.array([.03, -.02])
        self.a.points = {i: editing._vec(rotation @ p + shift) for i, p in self.a.points.items()}
        self.pin.position = editing._vec(rotation @ self.pin.position + shift)
        self.pin.target = (1, 2, 3)
        before = editing.to_table(self.a, self.pin.position)
        symmetry.make_symmetric(self.g, self.a.id)
        self.assertEqual(self.a.pins, [self.pin])
        np.testing.assert_allclose(editing.to_table(self.a, self.pin.position), before)
        self.assertEqual(self.pin.target, (1, 2, 3))
        doc.validate(self.g)

    def test_linked_spread_and_pleat_keep_partners_own_positions_on_cloth(self):
        for operation in ('spread', 'pleat'):
            g = copy.deepcopy(self.g)
            p = g.pieces[0]
            partner = mirroring.mirror_copy(g, [p.id])[0]
            own = pins.add(g, partner.id, (.15, .05), target=(4, 5, 6))
            button = buttons.add(g, partner.id, own.position)
            cut = lines.add_line(g, p.id, [(p.outline[0].id, .25), (p.outline[2].id, .75)])
            if operation == 'spread':
                shaping.spread(g, cut, .02, .04)
            else:
                shaping.pleat(g, cut, .01, flip=True)
            np.testing.assert_allclose(own.position, button.position)
            self.assertNotEqual(own.position, (.15, .05))
            self.assertEqual(own.target, (4, 5, 6))
            self.assertEqual(len(p.pins), 1)
            self.assertEqual(len(partner.pins), 1)
            doc.validate(g)

    def test_linked_join_keeps_pins_from_each_moving_piece(self):
        a_partner, b_partner = mirroring.mirror_copy(self.g, [self.a.id, self.b.id])
        b_pin = pins.add(self.g, self.b.id, (-.1, 0), target=(1, 2, 3))
        other_pin = pins.add(self.g, b_partner.id, (.1, .1), target=(4, 5, 6))
        from designblender.core import sewing
        seam = sewing.add_seam(self.g, [doc.Span(self.a.outline[1].id)], [doc.Span(self.b.outline[3].id, 1, 0)])
        sewing.add_seam(self.g, [doc.Span(a_partner.outline[1].id)], [doc.Span(b_partner.outline[3].id, 1, 0)])
        result = shaping.join(self.g, seam.id)
        self.assertEqual(len(result['pieces']), 2)
        self.assertEqual(self.find(b_pin.id)[0].id, self.a.id)
        self.assertEqual(self.find(other_pin.id)[0].id, a_partner.id)
        self.assertEqual(b_pin.target, (1, 2, 3))
        self.assertEqual(other_pin.target, (4, 5, 6))
        doc.validate(self.g)

    def test_darts_and_outline_edits_remove_pins_without_blocking(self):
        shaping.add_diamond_dart(self.g, self.a.id, (.05, .05), .04, .06)
        self.assertEqual(self.a.pins, [])
        pin = pins.add(self.g, self.b.id, (.16, 0))
        shaping.add_dart(self.g, self.b.outline[1].id, .5, .08, .12)
        self.assertEqual(self.b.pins, [])
        inner = pins.add(self.g, self.b.id, (0, 0))
        edge = pins.add(self.g, self.b.id, (-.19, 0))
        shaping.offset_outline(self.g, self.b.id, -.02)
        self.assertNotIn(edge, self.b.pins)
        self.assertIn(inner, self.b.pins)
        doc.validate(self.g)

    def test_preview_edits_never_change_original_pins(self):
        before = doc.dumps(self.g)
        work = editing.copy_pieces(self.g, [self.a.id])
        shaping.offset_outline(work, self.a.id, -.18)
        self.assertEqual(work.pieces[0].pins, [])
        self.assertEqual(doc.dumps(self.g), before)


class RandomPinEditsTest(unittest.TestCase):
    def test_seeded_edits_near_boundaries_stay_valid(self):
        rng = random.Random(78)
        g = doc.new_garment('Random edits')
        piece = editing.add_rectangle(g, 'Panel', (-.3, -.4), (.3, .4))
        for x, y in ((-.299, -.2), (.299, .2), (.1, -.399), (-.1, .399)):
            button = buttons.add(g, piece.id, (x, y))
            hole = buttons.add(g, piece.id, (x, -y), buttonhole=True)
            buttons.fasten(g, [button.id], [hole.id])
            pins.add(g, piece.id, (x, y), target=(x, y, .5))
        operations = ['scale', 'move', 'turn', 'point', 'curve', 'offset', 'split', 'dart'] * 5
        rng.shuffle(operations)
        for operation in operations:
            piece = g.pieces[0]
            before = doc.dumps(g)
            try:
                if operation == 'scale':
                    editing.scale_pieces(g, [piece.id], (rng.uniform(.95, 1.05), rng.uniform(.95, 1.05)), piece.layout.position)
                elif operation == 'move':
                    editing.move_pieces(g, [piece.id], (rng.uniform(-.01, .01), rng.uniform(-.01, .01)))
                elif operation == 'turn':
                    editing.rotate_pieces(g, [piece.id], rng.uniform(-.1, .1), piece.layout.position)
                elif operation == 'point':
                    editing.transform_points(g, [rng.choice(piece.outline).start], offset=(rng.uniform(-.004, .004), 0))
                elif operation == 'curve':
                    editing.bend_edge(g, rng.choice(piece.outline).id, .5, (rng.uniform(-.003, .003), .001))
                elif operation == 'offset':
                    shaping.offset_outline(g, piece.id, rng.uniform(-.002, .002))
                elif operation == 'split':
                    editing.split_edge(g, rng.choice(piece.outline).id, .5)
                else:
                    shaping.add_dart(g, rng.choice(piece.outline).id, .5, .006, .008)
            except editing.EditError:
                self.assertEqual(doc.dumps(g), before, operation)
            doc.validate(g)
            for p in g.pieces:
                for anchor in buttons.anchors(p):
                    self.assertTrue(buttons.on_cloth(p, anchor.position), (operation, anchor.id))


if __name__ == '__main__':
    unittest.main()
