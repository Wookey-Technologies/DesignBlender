# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest

import numpy as np

from designblender.core import buttons, document as d, editing, hardware, lines, mirroring, pattern_dxf, pattern_svg, placement, shaping, sizes, starters, symmetry
from core.test_join import two_rectangles


class HardwareTest(unittest.TestCase):
    def setUp(self):
        self.g = d.new_garment('Hardware')
        self.p = editing.add_rectangle(self.g, 'Front', (-.2, -.3), (.2, .3))
        self.key = self.g.new_id('mesh')
        self.a = hardware.add(self.g, self.p.id, self.key, (.06, .03), 'Buckle')

    def roundtrip(self):
        d.validate(self.g)
        self.assertEqual(d.loads(d.dumps(self.g)), self.g)

    def test_schema_15_and_migration_from_main_and_reserved_steps(self):
        text = d.dumps(self.g)
        self.assertEqual(json.loads(text)['schema_version'], 17)
        self.assertNotIn('object_name', text)
        self.roundtrip()
        for version in range(1, 15):
            data = json.loads(text)
            data['schema_version'] = version
            del data['garment']['pieces'][0]['hardware']
            self.assertEqual(d.loads(json.dumps(data)).pieces[0].hardware, [])
        data['schema_version'] = 15
        with self.assertRaises(d.DocumentError):
            d.loads(json.dumps(data))

    def test_move_turn_scale_flip_lift_and_validation_atomic(self):
        hardware.set_part(self.g, self.a.id, position=(.08, -.04), rotation=2.7, scale=(2, 3, 4), side='back', lift=.012)
        self.assertEqual((self.a.position, self.a.rotation, self.a.scale, self.a.side, self.a.lift),
                         ((.08, -.04), 2.7, (2, 3, 4), 'back', .012))
        for values in ({'position': (.9, 0)}, {'position': (math.nan, 0)}, {'rotation': math.inf},
                       {'scale': (0, 1, 1)}, {'scale': (1, math.inf, 1)}, {'scale': (1, 2)},
                       {'side': 'inside'}, {'lift': -1}, {'mesh': 'Buckle.001'}, {'unknown': 1}):
            before = d.dumps(self.g)
            with self.assertRaises(editing.EditError):
                hardware.set_part(self.g, self.a.id, **values)
            self.assertEqual(d.dumps(self.g), before)
        for field, value in [('rotation', math.nan), ('scale', (1, 0, 1)), ('position', (9, 0)), ('mesh', 'object')]:
            work = copy.deepcopy(self.g)
            setattr(work.pieces[0].hardware[0], field, value)
            with self.assertRaises(d.DocumentError):
                d.dumps(work)
        self.roundtrip()

    def test_sizes_keep_positions_independent_and_part_dimensions_shared(self):
        hardware.set_part(self.g, self.a.id, scale=(2, 3, 4), lift=.004)
        sizes.from_percent(self.g, {'L': 150})
        before = copy.deepcopy(self.g)
        large = sizes.at_size(self.g, 'L').pieces[0].hardware[0]
        np.testing.assert_allclose(large.position, (.09, .045))
        self.assertEqual((large.scale, large.lift), ((2, 3, 4), .004))
        sizes.validate(self.g)
        self.assertEqual(self.g, before)
        sizes.switch(self.g, 'L')
        hardware.set_part(self.g, self.a.id, position=(.14, .07), mesh='mesh-999',
                          name='Clasp', scale=(3, 4, 5), rotation=.8, side='back', lift=.007)
        self.assertEqual(hardware.set_part.size_edit, 'geometry')
        for name, position in (('Base', (.06, .03)), ('L', (.14, .07))):
            item = sizes.at_size(self.g, name).pieces[0].hardware[0]
            np.testing.assert_allclose(item.position, position)
            self.assertEqual((item.mesh, item.name, item.scale, item.rotation, item.side, item.lift),
                             ('mesh-999', 'Clasp', (3, 4, 5), .8, 'back', .007))
        self.roundtrip()

    def test_sized_add_duplicate_row_and_delete_keep_matching_structure(self):
        sizes.from_percent(self.g, {'L': 150})
        sizes.switch(self.g, 'L')
        item = hardware.add(self.g, self.p.id, self.key, (.15, .15), scale=(2, 1, 1))
        other = hardware.duplicate(self.g, item.id, width=.025)
        row = hardware.copy_along(self.g, item.id, 3, (-.15, -.15), (.15, -.15))
        for name, factor in (('Base', 1), ('L', 1.5)):
            view = sizes.at_size(self.g, name)
            part = hardware.find(view, item.id)[1]
            np.testing.assert_allclose(part.position, np.array((.1, .1))*factor)
            np.testing.assert_allclose(np.subtract(hardware.find(view, other.id)[1].position, part.position), (.025, 0), atol=1e-12)
            np.testing.assert_allclose([hardware.find(view, x.id)[1].position for x in row],
                                       np.array([(-.1, -.1), (0, -.1), (.1, -.1)])*factor, atol=1e-12)
        hardware.delete(self.g, [item.id, other.id, *(x.id for x in row)])
        self.assertEqual([len(sizes.at_size(self.g, s.name).pieces[0].hardware) for s in self.g.sizes], [1, 1])
        self.roundtrip()

    def test_schema_13_and_14_keep_named_sizes_without_a_colorways_step(self):
        sizes.from_percent(self.g, {'L': 120})
        hardware.delete(self.g, [self.a.id])
        for version in (13, 14):
            data = json.loads(d.dumps(self.g))
            data['schema_version'] = version
            del data['garment']['pieces'][0]['hardware']
            self.assertEqual(d.loads(json.dumps(data)), self.g)

    def test_duplicate_uses_part_width_and_avoids_holes_edges_and_occupied_positions(self):
        other = hardware.duplicate(self.g, self.a.id, width=.03)
        np.testing.assert_allclose(other.position, (.09, .03), atol=1e-12)
        third = hardware.duplicate(self.g, self.a.id, width=.03)
        self.assertGreater(np.linalg.norm(np.subtract(third.position, other.position)), .026)
        hole = lines.add_rectangle(self.g, self.p.id, (.11, -.02), (.16, .08))
        lines.set_hole(self.g, [hole], True)
        hardware.set_part(self.g, self.a.id, position=(.18, .03))
        edge_copy = hardware.duplicate(self.g, self.a.id, width=.03)
        self.assertTrue(buttons.on_cloth(self.p, edge_copy.position))
        self.assertGreater(np.linalg.norm(np.subtract(edge_copy.position, self.a.position)), .026)
        hardware.set_part(self.g, self.a.id, position=(.13, -.04), rotation=math.pi/2)
        hole_copy = hardware.duplicate(self.g, self.a.id, width=.05)
        self.assertTrue(buttons.on_cloth(self.p, hole_copy.position))
        self.assertGreater(np.linalg.norm(np.subtract(hole_copy.position, self.a.position)), .044)
        self.roundtrip()

    def test_duplicate_larger_than_piece_uses_available_cloth(self):
        other = hardware.duplicate(self.g, self.a.id, width=20)
        self.assertTrue(buttons.on_cloth(self.p, other.position))
        self.assertGreater(np.linalg.norm(np.subtract(other.position, self.a.position)), .01)
        self.roundtrip()

    def test_duplicate_reflects_offset_and_mesh_on_mirror_pairs_and_symmetry(self):
        hardware.set_part(self.g, self.a.id, rotation=.6, scale=(2, 3, 4), side='back')
        for symmetric in (False, True):
            work = copy.deepcopy(self.g)
            if symmetric:
                symmetry.make_symmetric(work, self.p.id)
            else:
                mirroring.mirror_copy(work, [self.p.id])
            image_id = buttons.image_ids(work)[self.a.id]
            other = hardware.duplicate(work, image_id, width=.02)
            image = hardware.find(work, buttons.image_ids(work)[other.id])[1]
            self.assertTrue(hardware.is_image(other, image))
            original = hardware.find(work, image_id)[1]
            np.testing.assert_allclose(np.subtract(other.position, original.position),
                                       (-math.cos(.6)*.02, math.sin(.6)*.02), atol=1e-12)
            d.validate(work)

    def test_duplicate_delete_and_piece_copy_keep_source_key(self):
        other = hardware.duplicate(self.g, self.a.id)
        self.assertNotEqual(other.id, self.a.id)
        self.assertEqual(other.mesh, self.key)
        copied = editing.duplicate_pieces(self.g, [self.p.id], (.6, 0))[0]
        self.assertEqual(copied.hardware[0].mesh, self.key)
        self.assertNotEqual(copied.hardware[0].id, self.a.id)
        hardware.delete(self.g, [other.id])
        self.assertEqual(self.p.hardware, [self.a])
        self.roundtrip()

    def test_rows_two_picks_outline_internal_curve_closed_offset_and_atomic_refusal(self):
        row = hardware.copy_along(self.g, self.a.id, 4, (-.15, -.1), (.15, -.1))
        np.testing.assert_allclose([x.position for x in row], [(-.15, -.1), (-.05, -.1), (.05, -.1), (.15, -.1)])
        row = hardware.copy_along(self.g, self.a.id, 3, path_id=self.p.outline[0].id, offset=.02)
        np.testing.assert_allclose([x.position[1] for x in row], -.28)
        line_id = lines.add_line(self.g, self.p.id, [(-.15, .1), (.15, .1)])
        row = hardware.copy_along(self.g, self.a.id, 3, path_id=line_id, offset=.03)
        np.testing.assert_allclose([x.position for x in row], [(-.1, .13), (0, .13), (.1, .13)], atol=1e-12)
        edge = self.p.lines[-1].edges[0]
        editing.set_curved(self.g, edge.id, True)
        editing.set_handles(self.g, edge.id, (.1, .09), (-.1, .09))
        row = hardware.copy_along(self.g, self.a.id, 3, path_id=line_id)
        self.assertGreater(row[1].position[1], .15)
        loop = lines.add_rectangle(self.g, self.p.id, (-.1, -.06), (.1, .06))
        row = hardware.copy_along(self.g, self.a.id, 4, path_id=loop)
        self.assertEqual(len({x.position for x in row}), 4)
        for args in ({'count': 0}, {'count': True}, {'count': 3, 'start': (0, 0), 'end': (.8, 0)},
                     {'count': 2, 'path_id': self.p.outline[0].id, 'offset': -.1},
                     {'count': 3, 'start': (0, 0), 'end': (0, 0)}):
            before = d.dumps(self.g)
            with self.assertRaises(editing.EditError):
                hardware.copy_along(self.g, self.a.id, **args)
            self.assertEqual(d.dumps(self.g), before)
        self.roundtrip()

    def test_pattern_transform_reframe_and_real_size(self):
        editing.scale_pieces(self.g, [self.p.id], (2, .5), (0, 0))
        np.testing.assert_allclose(self.a.position, (.12, .015))
        self.assertEqual(self.a.scale, (1, 1, 1))
        editing.transform_points(self.g, list(self.p.points), offset=(.02, .03), matrix=editing._rotation(.4))
        self.assertAlmostEqual(self.a.rotation, .4)
        self.roundtrip()

    def test_origin_change_keeps_hardware_on_the_same_cloth(self):
        old_position = editing.to_table(self.p, self.a.position)
        self.a.rotation = 2.8
        origin, angle = np.array((.02, -.03)), .7
        self.p.points = {i: editing._vec((np.array(p)-origin) @ editing._rotation(angle)) for i, p in self.p.points.items()}
        self.p.layout.position = editing._vec(editing.to_table(self.p, origin))
        self.p.layout.rotation += angle
        placement.move_origin(self.g, self.p, origin, angle)
        np.testing.assert_allclose(editing.to_table(self.p, self.a.position), old_position, atol=1e-12)
        self.assertAlmostEqual(self.a.rotation, 2.1)
        self.roundtrip()

    def test_cut_of_mirror_pair_renews_matches_on_both_halves(self):
        self.a.position = (-.1, 0)
        hardware.add(self.g, self.p.id, self.key, (.1, 0))
        mirroring.mirror_copy(self.g, [self.p.id])
        cut = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        shaping.cut(self.g, cut)
        self.assertEqual(len(self.g.pairs), 2)
        self.assertEqual([len(p.hardware) for p in self.g.pieces], [1, 1, 1, 1])
        self.roundtrip()

    def test_doll_and_giraffe_resize_scale_hardware_and_lift(self):
        hardware.set_part(self.g, self.a.id, lift=.003)
        for factor in (.05, 25):
            work = copy.deepcopy(self.g)
            editing.scale_garment(work, factor)
            item = work.pieces[0].hardware[0]
            np.testing.assert_allclose(item.position, np.array(self.a.position)*factor)
            np.testing.assert_allclose(item.scale, [factor]*3)
            self.assertAlmostEqual(item.lift, .003*factor)
            self.assertEqual(d.loads(d.dumps(work)), work)

    def test_mirror_pairs_add_edit_copy_delete_and_match(self):
        mirrored = mirroring.mirror_copy(self.g, [self.p.id])[0]
        image = mirrored.hardware[0]
        self.assertTrue(hardware.is_image(self.a, image))
        hardware.set_part(self.g, self.a.id, position=(.08, .07), rotation=2.6, scale=(2, 1, 3), lift=.01)
        self.assertTrue(hardware.is_image(self.a, image))
        extra = hardware.add(self.g, mirrored.id, self.key, (-.02, .12))
        self.assertEqual(len(self.p.hardware), 2)
        self.roundtrip()
        hardware.delete(self.g, [extra.id])
        self.assertEqual(len(self.p.hardware), 1)
        self.roundtrip()
        hardware.delete(self.g, [self.a.id])
        self.assertEqual((self.p.hardware, mirrored.hardware), ([], []))
        self.roundtrip()

    def test_symmetry_add_transform_duplicate_hole_remove(self):
        symmetry.make_symmetric(self.g, self.p.id)
        self.assertEqual(len(self.p.hardware), 2)
        hardware.set_part(self.g, self.a.id, position=(.09, .08), rotation=.9)
        self.assertTrue(hardware.is_image(*self.p.hardware))
        editing.scale_pieces(self.g, [self.p.id], (1.2, .8), (0, 0))
        self.assertTrue(hardware.is_image(*self.p.hardware))
        axis = hardware.add(self.g, self.p.id, self.key, (0, -.1), rotation=.7)
        self.assertEqual(self.p.symmetry[axis.id], axis.id)
        copy_item = hardware.duplicate(self.g, self.a.id)
        self.assertEqual(len(self.p.hardware), 5)
        hardware.delete(self.g, [copy_item.id])
        self.roundtrip()
        cut = lines.add_rectangle(self.g, self.p.id, (.07, .04), (.13, .09))
        lines.set_hole(self.g, [cut], True)
        self.assertEqual([x.id for x in self.p.hardware], [axis.id])
        self.roundtrip()

    def test_cut_sewn_seam_join_and_hole_under_anchor(self):
        self.a.position = (-.1, 0)
        other = hardware.add(self.g, self.p.id, self.key, (.1, 0), 'Stud')
        cut = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        shaping.cut(self.g, cut)
        self.assertEqual(sorted(len(p.hardware) for p in self.g.pieces), [1, 1])
        self.roundtrip()
        shaping.join(self.g, self.g.seams[0].id)
        self.assertEqual(len(self.g.pieces[0].hardware), 2)
        self.roundtrip()
        piece = self.g.pieces[0]
        anchor = piece.hardware[0]
        table = editing.to_table(piece, anchor.position)
        hole = lines.add_rectangle(self.g, piece.id, table-(.02, .02), table+(.02, .02))
        lines.set_hole(self.g, [hole], True)
        self.assertEqual(len(piece.hardware), 1)
        self.roundtrip()

    def test_join_rotates_hardware_from_other_piece(self):
        self.g, a, b, seam = two_rectangles()
        item = hardware.add(self.g, b.id, self.g.new_id('mesh'), (0, 0), rotation=2.8)
        shaping.join(self.g, seam.id)
        self.assertEqual(self.g.pieces[0].hardware[0].id, item.id)
        self.roundtrip()

    def test_starter_merge_renews_hardware_and_mesh_ids_once(self):
        hardware.duplicate(self.g, self.a.id)
        target = copy.deepcopy(self.g)
        ids, mapping = starters.merge_garment(target, self.g)
        imported = target.piece(ids[0]).hardware
        self.assertEqual(imported[0].mesh, imported[1].mesh)
        self.assertEqual(mapping[self.key], imported[0].mesh)
        self.assertNotEqual(imported[0].mesh, self.key)
        self.assertFalse({x.id for x in imported} & {x.id for x in self.p.hardware})
        self.assertEqual(d.loads(d.dumps(target)), target)

    def test_pattern_formats_deliberately_leave_out_hardware(self):
        for codec in (pattern_svg, pattern_dxf):
            result = codec.loads(codec.dumps(self.g))
            self.assertTrue(result.pieces)
            self.assertFalse(any(p.hardware for p in result.pieces))

    def test_rigid_surface_frame_and_cached_binding_on_stretched_cloth(self):
        flat = np.array([[[-.2, -.3], [.2, -.3], [.2, .3]], [[-.2, -.3], [.2, .3], [-.2, .3]]])
        solid = np.dstack((flat*1.7, flat[:, :, 0]*.6))
        surface = ([self.p.id], np.array([0, 0]), flat, solid)
        cache = {}
        entries, frames, found, weights = hardware.frames(self.g, surface, cache)
        np.testing.assert_allclose(frames[0, 1:] @ frames[0, 1:].T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(frames[0, 0], weights[0] @ solid[found[0]], atol=1e-12)
        binding = cache['found']
        moved = (surface[0], surface[1], flat, solid+(.1, .2, .3))
        _, current, _, _ = hardware.frames(self.g, moved, cache)
        self.assertIs(cache['found'], binding)
        np.testing.assert_allclose(current[0, 0], frames[0, 0]+(.1, .2, .3), atol=1e-12)
        hardware.set_part(self.g, self.a.id, side='back', lift=.02, rotation=.8)
        _, back, _, _ = hardware.frames(self.g, surface, cache)
        np.testing.assert_allclose(back[0, 3], -frames[0, 3])
        self.assertAlmostEqual(np.linalg.norm(back[0, 0]-frames[0, 0]), .02)
        missing = (['piece-999'], surface[1], flat, solid)
        self.assertEqual(hardware.frames(self.g, missing, {})[2][0], -1)

    def test_frame_uses_grain_direction_when_cloth_shears(self):
        self.p.grain = .6
        hardware.set_part(self.g, self.a.id, rotation=.6)
        flat = np.array([[[-.2, -.3], [.2, -.3], [.2, .3]], [[-.2, -.3], [.2, .3], [-.2, .3]]])
        solid = np.dstack((flat @ np.array([[1, .2], [.7, 1.4]]), np.zeros((2, 3))))
        _, frames, _, _ = hardware.frames(self.g, ([self.p.id], np.array([0, 0]), flat, solid), {})
        grain = np.array([-math.sin(.6), math.cos(.6)]) @ np.array([[1, .2], [.7, 1.4]])
        grain /= np.linalg.norm(grain)
        np.testing.assert_allclose(frames[0, 2], [*grain, 0], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
