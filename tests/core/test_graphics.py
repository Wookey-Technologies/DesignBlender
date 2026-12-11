# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
from pathlib import Path
import unittest

import numpy as np

from designblender.core import document, editing, graphics, lines, mirroring, placement, shaping, symmetry


class GraphicsTest(unittest.TestCase):
    def setUp(self):
        self.g = document.new_garment('Graphics')
        self.p = editing.add_rectangle(self.g, 'Front', (-0.2, -0.15), (0.2, 0.15))
        self.im = self.g.new_id('image')
        self.a = graphics.add_graphic(self.g, self.p.id, self.im, 'Arrow', 2)

    def test_schema_roundtrip_and_all_upgrades(self):
        self.a.position = (3.0, -1.0)
        self.assertEqual(document.loads(document.dumps(self.g)), self.g)
        data = json.loads(document.dumps(self.g))
        self.assertEqual(data['schema_version'], document.SCHEMA_VERSION)
        self.assertNotIn('filepath', document.dumps(self.g))
        for version in (1, 2, 3):
            old = copy.deepcopy(data)
            old['schema_version'] = version
            for p in old['garment']['pieces']:
                del p['graphics']
                if version < 3:
                    del p['symmetry']
            if version == 1:
                del old['garment']['attachments']
            self.assertEqual(document.loads(json.dumps(old)).pieces[0].graphics, [])

    def test_damaged_pieces_in_every_upgrade(self):
        for version in (1, 2, 3, 4):
            for value in (None, 7, True, 'pieces', {}):
                with self.subTest(version=version, value=value):
                    data = json.loads(document.dumps(self.g))
                    data['schema_version'] = version
                    data['garment']['pieces'] = value
                    with self.assertRaisesRegex(document.DocumentError, 'garment.pieces has the wrong type'):
                        document.loads(json.dumps(data))

    def test_validation_and_failed_edits_leave_values(self):
        for field, value in [('width', 0), ('height', -1), ('rotation', math.inf),
                             ('position', (math.nan, 0)), ('image', str(Path('image.png').resolve()))]:
            before = copy.deepcopy(self.a)
            with self.assertRaises(editing.EditError):
                graphics.set_graphic(self.g, self.a.id, **{field: value})
            self.assertEqual(self.a, before)
        self.a.width = 0
        with self.assertRaises(document.DocumentError):
            document.dumps(self.g)

    def test_fit_corners_uv_pick_order_and_delete(self):
        self.assertAlmostEqual(self.a.width, 0.24)
        self.assertAlmostEqual(self.a.height, 0.12)
        self.a.rotation = 0.7
        np.testing.assert_allclose(graphics.uv(self.a, graphics.corners(self.a)), [(0, 0), (1, 0), (1, 1), (0, 1)], atol=1e-12)
        b = graphics.duplicate_graphic(self.g, self.a.id)
        self.assertEqual(b.image, self.im)
        self.assertNotEqual(b.id, self.a.id)
        self.assertEqual(graphics.pick(self.g, (0, 0))[1], b)
        graphics.reorder_graphic(self.g, b.id, 0)
        self.assertEqual(graphics.pick(self.g, (0, 0))[1], self.a)
        graphics.delete_graphic(self.g, self.a.id)
        self.assertEqual(self.p.graphics, [b])

    def test_duplicate_mirror_and_linked_shape_independence(self):
        duplicate = editing.duplicate_pieces(self.g, [self.p.id], (0.5, 0))[0]
        self.assertEqual(duplicate.graphics[0].image, self.im)
        self.assertNotEqual(duplicate.graphics[0].id, self.a.id)
        mirrored = mirroring.mirror_copy(self.g, [self.p.id])[0]
        self.assertEqual(mirrored.graphics, [])
        b = graphics.add_graphic(self.g, mirrored.id)
        graphics.set_graphic(self.g, self.a.id, position=(0.1, 0.1), rotation=0.4)
        self.assertEqual(b.position, (0, 0))
        editing.transform_points(self.g, [next(iter(self.p.points))], offset=(0.02, 0))
        self.assertEqual(b.position, (0, 0))
        document.validate(self.g)

    def test_origin_without_placement_and_symmetry_frame_preserve_table(self):
        self.a.position, self.a.rotation = (0.1, 0.04), 0.3
        expected = editing.to_table(self.p, graphics.corners(self.a))
        origin, angle = np.array([0.04, 0.02]), 0.6
        self.p.points = {i: editing._vec((np.array(p) - origin) @ editing._rotation(angle)) for i, p in self.p.points.items()}
        self.p.layout.position = editing._vec(editing.to_table(self.p, origin))
        self.p.layout.rotation += angle
        placement.move_origin(self.g, self.p, origin, angle)
        np.testing.assert_allclose(editing.to_table(self.p, graphics.corners(self.a)), expected, atol=1e-12)
        symmetry.make_symmetric(self.g, self.p.id)
        current = self.g.piece(self.p.id)
        np.testing.assert_allclose(editing.to_table(current, graphics.corners(current.graphics[0])), expected, atol=1e-9)
        self.assertEqual(len(current.graphics), 1)

    def test_uneven_scale_turned_artwork_and_linked_partner(self):
        self.a.position, self.a.rotation = (0.08, -0.04), 0.6
        mirrored = mirroring.mirror_copy(self.g, [self.p.id])[0]
        b = graphics.add_graphic(self.g, mirrored.id)
        b.rotation = -0.3
        before = copy.deepcopy((self.a, b))
        editing.scale_pieces(self.g, [self.p.id], (2, 3), (0, 0))
        for graphic, old in zip((self.a, b), before):
            np.testing.assert_allclose(graphic.position, np.array(old.position) * (2, 3))
            self.assertAlmostEqual(graphic.width, old.width * math.hypot(2 * math.cos(old.rotation), 3 * math.sin(old.rotation)))
            self.assertAlmostEqual(graphic.height, old.height * math.hypot(2 * math.sin(old.rotation), 3 * math.cos(old.rotation)))
        document.validate(self.g)

    def test_handoff_keeps_table_position_and_turn(self):
        other = editing.add_rectangle(self.g, 'Other', (0.4, 0.1), (0.8, 0.5))
        other.layout.rotation = 0.9
        self.a.rotation = -0.4
        expected = editing.to_table(self.p, graphics.corners(self.a))
        graphics.transfer(self.g, self.a.id, other.id)
        self.assertEqual(self.p.graphics, [])
        np.testing.assert_allclose(editing.to_table(other, graphics.corners(self.a)), expected, atol=1e-12)

    def test_all_points_and_piece_scale_apply_same_linked_transform_once(self):
        partner = mirroring.mirror_copy(self.g, [self.p.id])[0]
        b = graphics.add_graphic(self.g, partner.id)
        self.a.position, b.position = (0.05, -0.02), (-0.07, 0.03)
        self.p.layout.rotation = 0.4
        partner.layout.rotation = -0.4
        before = copy.deepcopy(self.g)
        offset, pivot, matrix = np.array((0.03, 0.02)), np.array((0.01, -0.02)), np.array(((1.5, 0.2), (0.1, 0.8)))
        editing.transform_points(self.g, [*self.p.points, *partner.points], offset, matrix, pivot)
        local = editing._rotation(self.p.layout.rotation)
        m = local.T @ matrix @ local
        anchor = editing.to_local(before.piece(self.p.id), pivot)
        delta = offset @ local
        np.testing.assert_allclose(self.a.position, m @ (before.pieces[0].graphics[0].position - anchor) + anchor + delta)
        flip = np.diag((-1, 1))
        np.testing.assert_allclose(b.position, flip @ m @ flip @ (before.pieces[1].graphics[0].position - flip @ anchor) + flip @ anchor + flip @ delta)
        document.validate(self.g)
        # Whole-point scaling and piece scaling share the same artwork path.
        for piece in before.pieces:
            piece.layout.position = (0, 0)
        by_piece, by_points = copy.deepcopy(before), copy.deepcopy(before)
        editing.scale_pieces(by_piece, [self.p.id, partner.id], (1.3, 0.7), (0, 0))
        editing.transform_points(by_points, [*self.p.points, *partner.points], matrix=np.diag((1.3, 0.7)))
        self.assertEqual([p.graphics for p in by_piece.pieces], [p.graphics for p in by_points.pieces])

    def test_symmetric_artwork_follows_its_half_and_axis(self):
        symmetry.make_symmetric(self.g, self.p.id)
        p = self.g.piece(self.p.id)
        p.graphics.clear()
        for x in (-0.08, 0, 0.08):
            a = graphics.add_graphic(self.g, p.id)
            a.position = (x, 0.02)
        side = next(x for x, y in p.points.values() if x)
        old = copy.deepcopy(p.graphics)
        editing.transform_points(self.g, list(p.points), offset=(0.03, 0.04))
        for a, b in zip(p.graphics, old):
            dx = 0 if b.position[0] == 0 else (0.03 if b.position[0] * side > 0 else -0.03)
            np.testing.assert_allclose(a.position, np.array(b.position) + (dx, 0.04))
        before_scale = [a.position for a in p.graphics]
        editing.scale_pieces(self.g, [p.id], (1.5, 0.8), (0, 0))
        for a, position in zip(p.graphics, before_scale):
            np.testing.assert_allclose(a.position, np.array(position) * (1.5, 0.8))
        document.validate(self.g)

    def test_cut_open_retains_whole_image_and_only_overlapping_graphics(self):
        graphics.set_graphic(self.g, self.a.id, width=0.3, rotation=0.4)
        left = graphics.add_graphic(self.g, self.p.id)
        left.position, left.width, left.height = (-0.15, 0), 0.03, 0.03
        line = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, 0.5), (self.p.outline[2].id, 0.5)])
        ids = shaping.cut(self.g, line)
        pieces = [self.g.piece(i) for i in ids]
        self.assertEqual(sorted(len(p.graphics) for p in pieces), [1, 2])
        for p in pieces:
            arrow = next(g for g in p.graphics if g.image == self.im)
            self.assertEqual((arrow.position, arrow.rotation, arrow.width), (self.a.position, self.a.rotation, self.a.width))
        document.validate(self.g)

    def test_closed_cut_and_holes_and_half_off(self):
        self.a.width, self.a.height = 0.04, 0.04
        line = lines.add_rectangle(self.g, self.p.id, (-0.05, -0.05), (0.05, 0.05))
        ids = shaping.cut(self.g, line)
        self.assertEqual([len(self.g.piece(i).graphics) for i in ids], [0, 1])
        outer, inner = [self.g.piece(i) for i in ids]
        self.assertFalse(graphics.overlaps(outer, self.a))
        self.assertTrue(graphics.overlaps(inner, self.a))
        self.a.position = (0.2, 0)
        self.assertTrue(graphics.overlaps(outer, self.a))
        self.a.position = (0.3, 0)
        self.assertFalse(graphics.overlaps(outer, self.a))
        self.assertIsNone(graphics.pick(self.g, (0.3, 0)))

    def test_missing_image_key_is_valid(self):
        self.a.image = 'image-999'
        self.assertEqual(document.loads(document.dumps(self.g)).pieces[0].graphics[0].image, 'image-999')


    def test_pairing_reframes_existing_artwork_without_mirroring_it(self):
        target = editing.duplicate_pieces(self.g, [self.p.id], (0.5, 0))[0]
        turn, offset = editing._rotation(0.7), np.array([0.03, -0.02])
        target.points = {i: editing._vec(turn @ np.array(p) + offset) for i, p in target.points.items()}
        target.graphics[0].position = (0.05, 0.03)
        target.graphics[0].rotation = -0.2
        expected = editing.to_table(target, graphics.corners(target.graphics[0]))
        mirroring.pair_pieces(self.g, self.p.id, target.id)
        target = self.g.piece(target.id)
        np.testing.assert_allclose(editing.to_table(target, graphics.corners(target.graphics[0])), expected, atol=1e-9)
        self.assertEqual(len(target.graphics), 1)
        self.assertNotEqual(target.graphics[0].id, self.a.id)
