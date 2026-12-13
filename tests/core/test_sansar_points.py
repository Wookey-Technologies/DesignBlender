# SPDX-License-Identifier: Apache-2.0
"""Point stitches in Version 1 keep the material on either side independent."""

import unittest
from unittest.mock import patch

import numpy as np

from designblender.core import buttons, checks, document, editing, tacks
from designblender.core.meshing import GarmentMesh
from designblender.export import sansar, sansar_points
from designblender.solver import point_holds
from samples import add_rectangle


def panels(names=('Under', 'Over')):
    g = document.new_garment('Placket')
    for name in names:
        add_rectangle(g, name, .08, .16)
    flat = np.array([(x, y) for y in range(9) for x in range(5)]) * .02
    faces = []
    for v in range(40):
        if v % 5 != 4:
            faces.extend([(v, v+1, v+6), (v, v+6, v+5)])
    faces = np.asarray(faces)
    pieces = np.arange(len(names))
    mesh = GarmentMesh([p.id for p in g.pieces], np.tile(flat, (len(names), 1)),
                       np.repeat(pieces, len(flat)), np.vstack([faces + i * len(flat) for i in pieces]),
                       np.repeat(pieces, len(faces)), [], {})
    return g, mesh, np.column_stack((mesh.rest, mesh.vertex_piece * .003))


def fasten(g, point, other=None):
    a, b = g.pieces[:2]
    hole = buttons.add(g, b.id, other or point, buttonhole=True)
    return buttons.add(g, a.id, point, hole=hole.id, fastened=True)


class PointStitchTest(unittest.TestCase):
    def binding(self, garment):
        pattern = garment.texture_mesh
        ids = np.full(len(pattern.rest), -1)
        ids[pattern.triangles] = garment.triangles
        np.testing.assert_array_equal(ids[pattern.triangles], garment.triangles)
        self.assertEqual(set(ids), set(range(len(garment.positions))))
        self.assertEqual(checks.check_cloth_crossings(garment.positions, garment.triangles).count, 0)
        return ids

    def shared(self, garment):
        pattern, ids = garment.texture_mesh, self.binding(garment)
        shared = np.intersect1d(*(ids[pattern.vertex_piece == i] for i in (0, 1)))
        return [pattern.rest[ids == v] for v in shared]

    def test_vertex_edge_and_face_each_join_only_at_the_fastened_marks(self):
        g, mesh, pos = panels()
        marks = [(.04, .02), (.03, .07), (.034, .132)]
        for point in marks:
            fasten(g, point)
        undone = fasten(g, (.04, .1))
        buttons.unfasten(g, [undone.id])
        before = document.dumps(g), mesh.rest.copy(), mesh.triangles.copy(), pos.copy()
        # No preferred direction or position in space.
        result = sansar.prepare(g, mesh, pos[:, [2, 0, 1]] + (.3, -.4, .1))
        joins = self.shared(result)
        self.assertEqual(len(joins), len(marks))
        for mark in marks:
            self.assertTrue(any(np.allclose(pair, mark) for pair in joins))
        self.assertEqual(document.dumps(g), before[0])
        for actual, original in zip((mesh.rest, mesh.triangles, pos), before[1:]):
            np.testing.assert_array_equal(actual, original)

    def test_offset_button_and_hole_keep_both_rest_marks_and_the_outline(self):
        g, mesh, pos = panels()
        a, b = (.04, .08), (.046, .081)
        fasten(g, a, b)
        result = sansar.prepare(g, mesh, pos, facing='+Y')
        pair, = self.shared(result)
        np.testing.assert_allclose(pair, [a, b])
        rim = np.any((mesh.rest == 0) | (mesh.rest == (.08, .16)), axis=1)
        np.testing.assert_array_equal(result.texture_mesh.rest[:len(rim)][rim], mesh.rest[rim])
        flat = result.corner_rest[:, :, :2]
        area = np.abs(np.linalg.det(flat[:, 1:] - flat[:, :1])) / 2
        self.assertAlmostEqual(area.sum(), .08 * .16 * 2)

    def test_close_buttons_do_not_share_an_edge(self):
        g, mesh, pos = panels()
        fasten(g, (.04, .06))
        fasten(g, (.04, .08))
        result = sansar.prepare(g, mesh, pos)
        self.assertEqual(len(self.shared(result)), 2)
        a, b = [result.triangles[result.texture_mesh.triangle_piece == i] for i in (0, 1)]
        shared = np.intersect1d(a, b)
        self.assertFalse(np.any(np.isin(result.triangles, shared).sum(axis=1) > 1))

    def test_larger_size_can_use_an_adjacent_face_without_moving_either_mark(self):
        for scale, a, b, shift in (
            (1.5, (.026, .044), (.009, .043), (.009, .004, .006)),
            (2., (.005, .021), (.004, .036), (.002, -.009, .003)),
        ):
            with self.subTest(scale=scale):
                g, mesh, pos = panels()
                fasten(g, a, b)
                pos[mesh.vertex_piece == 1] += shift
                self.assertEqual(len(self.shared(sansar.prepare(g, mesh, pos))), 1)
                editing.scale_garment(g, scale)
                mesh.rest *= scale
                pair, = self.shared(sansar.prepare(g, mesh, pos * scale))
                np.testing.assert_allclose(pair, np.array([a, b]) * scale)

    def test_folded_tab_can_button_when_grips_touch_but_stitch_faces_are_separate(self):
        g, mesh, pos = panels(('Tab',))
        piece = g.pieces[0].id
        a, b = (.04, .06), (.04, .10)
        hole = buttons.add(g, piece, b, buttonhole=True)
        buttons.add(g, piece, a, hole=hole.id, fastened=True)
        hold, = point_holds.button_holds(g, mesh)
        self.assertTrue(np.intersect1d(hold.a.vertices, hold.b.vertices).size)
        flap = mesh.rest[:, 1] > .08
        pos[flap, 1] = .16 - pos[flap, 1]
        pos[flap, 2] = .003
        result = sansar.prepare(g, mesh, pos)
        ids = self.binding(result)
        shared, = np.flatnonzero(np.bincount(ids) == 2)
        np.testing.assert_allclose(result.texture_mesh.rest[ids == shared], [a, b])

    def test_steam_on_cut_faces_counts_toward_the_stretch_limit(self):
        g, mesh, pos = panels()
        mark = (.034, .127)
        a, b = g.pieces
        tack = tacks.add(g, a.id, mark, b.id, mark)
        pos[mesh.vertex_piece == 1, 2] = .0085
        self.assertEqual(len(self.shared(sansar.prepare(g, mesh, pos))), 1)
        for piece in g.pieces:
            piece.steam = document.Steam(cell=.2, values={f'{x},{y}': 40. for x in range(2) for y in range(2)})
        # The only possible cut in painted cloth would stretch past twice its rest size.
        result = sansar.prepare(g, mesh, pos)
        self.assertTrue(any(tack.id in w and 'left out' in w for w in result.warnings))
        np.testing.assert_array_equal(result.triangles, mesh.triangles)

    def test_do_not_pull_a_button_through_another_layer(self):
        g, mesh, pos = panels(('Under', 'Over', 'Lining'))
        pos[mesh.vertex_piece == 2, 2] = .0015
        fasten(g, (.04, .08))
        with self.assertRaisesRegex(sansar.ExportError, 'cannot close the button safely'):
            sansar.prepare(g, mesh, pos)

    def test_intervening_lining_rules_out_tacks_before_cutting_the_pattern(self):
        g, mesh, pos = panels(('Under', 'Over', 'Lining'))
        pos[mesh.vertex_piece == 2, 2] = .0015
        a, b, _ = g.pieces
        for y in (.04, .07, .10, .13):
            tacks.add(g, a.id, (.035, y), b.id, (.035, y), length=.004)
        with patch.object(sansar_points, '_patch', side_effect=AssertionError('Tried a cut through the lining')):
            result = sansar.prepare(g, mesh, pos)
        for tack in g.tacks:
            self.assertTrue(any(tack.id in w and 'left out' in w for w in result.warnings))

    def test_tack_warns_when_its_other_panel_is_off_or_unplaced(self):
        g, mesh, pos = panels(('Under',))
        missing = add_rectangle(g, 'Over', .08, .16)
        tack = tacks.add(g, g.pieces[0].id, (.04, .08), missing.id, (.04, .08))
        for state in ('off', 'active'):
            missing.state = state
            result = sansar.prepare(g, mesh, pos)
            self.assertTrue(any(tack.id in w and 'Under' in w and 'Over' in w and 'left out' in w
                                for w in result.warnings))

    def test_one_piece_fold_can_be_tacked_but_overlapping_grips_are_skipped(self):
        g, mesh, pos = panels(('Fold',))
        flap = mesh.rest[:, 1] > .08
        pos[flap, 1] = .16 - pos[flap, 1]
        pos[flap, 2] = .003
        piece = g.pieces[0].id
        tacks.add(g, piece, (.04, .04), piece, (.04, .12))
        close = tacks.add(g, piece, (.02, .02), piece, (.02, .03))
        result = sansar.prepare(g, mesh, pos)
        self.assertTrue(any(close.id in w and 'left out' in w for w in result.warnings))
        ids = self.binding(result)
        shared, = np.flatnonzero(np.bincount(ids) == 2)
        np.testing.assert_allclose(result.texture_mesh.rest[ids == shared], [[.04, .04], [.04, .12]])

    def test_tacks_to_cloth_meet_but_body_and_long_tacks_are_reported(self):
        g, mesh, pos = panels()
        a, b = g.pieces
        for y, length in ((.04, 0.), (.12, .004)):
            tacks.add(g, a.id, (.03, y), b.id, (.03, y), length=length)
        long = tacks.add(g, a.id, (.03, .08), b.id, (.03, .08), length=.02)
        body = document.BodyPoint('body', (0, 1, 2), (1., 0., 0.), (0., 0., 0.))
        held = tacks.add(g, a.id, (.04, .1), body=body)
        result = sansar.prepare(g, mesh, pos)
        self.assertEqual(len(self.shared(result)), 2)
        self.assertTrue(any('without thread length' in w for w in result.warnings))
        self.assertTrue(any(long.id in w and 'longer' in w for w in result.warnings))
        self.assertTrue(any(held.id in w and 'body' in w for w in result.warnings))

    def test_miniature_button_and_tack_use_the_scaled_grip(self):
        g, mesh, pos = panels()
        scale = .02
        editing.scale_garment(g, scale)
        mesh.rest *= scale
        fasten(g, (.04 * scale, .04 * scale))
        a, b = g.pieces
        point = (.04 * scale, .12 * scale)
        long = tacks.add(g, a.id, point, b.id, point, length=.02 * scale)
        result = sansar.prepare(g, mesh, pos * scale)
        self.assertEqual(len(self.shared(result)), 1)
        self.assertTrue(any(long.id in w and 'longer' in w for w in result.warnings))

    def test_refuse_a_distant_button_but_ignore_an_open_or_off_one(self):
        g, mesh, pos = panels()
        pos[mesh.vertex_piece == 1, 2] = .08
        button = fasten(g, (.04, .08))
        with self.assertRaisesRegex(sansar.ExportError, 'Under and Over.*unfasten'):
            sansar.prepare(g, mesh, pos)
        for opened in (True, False):
            button.fastened = not opened
            g.pieces[1].state = 'active' if opened else 'off'
            result = sansar.prepare(g, mesh, pos, facing='+Y')
            np.testing.assert_array_equal(result.positions, pos)
            np.testing.assert_array_equal(result.triangles, mesh.triangles)
