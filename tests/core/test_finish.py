# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import document, drape, fabrics, finish, meshing
from samples import add_rectangle


def panels(count=2, columns=3, rows=3):
    g = document.new_garment("Panels")
    rest = np.array([(x / (columns - 1), y / (rows - 1))
                     for y in range(rows) for x in range(columns)])
    faces = []
    for y in range(rows - 1):
        for x in range(columns - 1):
            a = y * columns + x
            faces += [(a, a + 1, a + columns + 1), (a, a + columns + 1, a + columns)]
    n = len(rest)
    for i in range(count):
        add_rectangle(g, str(i), 1, 1)
    shape = drape.Shape([p.id for p in g.pieces], np.repeat(np.arange(count), n),
                        np.tile(rest, (count, 1)),
                        np.concatenate([np.array(faces) + i * n for i in range(count)]),
                        np.concatenate([np.column_stack((rest[:, 0] + i, rest[:, 1], np.zeros(n)))
                                        for i in range(count)]))
    return g, shape


def seam(g, a, b):
    s = document.Seam(g.new_id("seam"), [document.Span(g.pieces[0].outline[1].id)],
                      [document.Span(g.pieces[1].outline[3].id, 1, 0)])
    g.seams.append(s)
    return meshing.SeamChain(s.id, np.array(a), np.array(b))


class FinishTest(unittest.TestCase):
    def test_clearance_field_keeps_zero_and_respects_local_limits(self):
        positions = np.array([[0., 0, 0], [.01, 0, 0], [0, .01, 0], [.02, 0, 0]])
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        limits, edges = finish.clearance_limits(positions, faces, .001)
        np.testing.assert_array_equal(finish.smooth_clearance(np.zeros(4), limits, edges), 0)
        required = np.array([.001, 0, 0, 0])
        limits[3] = 0
        result = finish.smooth_clearance(required, limits, edges)
        self.assertEqual(result[0], required[0])
        self.assertEqual(result[3], 0)
        self.assertTrue((result <= limits).all())
        self.assertTrue((result[1:3] > 0).all())
        bigger, _ = finish.clearance_limits(positions * 3, faces, .003)
        np.testing.assert_allclose(bigger[:3], limits[:3] * 3)

    def test_folded_seam_avoids_long_even_thickness_miters(self):
        p = np.array([[0., 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, .001]])
        faces = np.array([[0, 2, 1], [0, 1, 3]])
        self.assertFalse(finish.even_offset_safe(p, faces))
        p[3] = (-1, 0, 0)
        self.assertTrue(finish.even_offset_safe(p, faces))

    def test_crossing_witness_on_long_body_edge_between_clear_corners(self):
        cloth = np.array([[[-1., -.1, .2], [1, -.1, .2], [0, -.1, .8]]])
        body = np.array([[[0., 0, -2], [0, 0, 2], [2, 0, 2]]])
        points = finish.crossing_witnesses(cloth, body)
        self.assertTrue(((abs(points[:, 0]) < 1e-10) & (points[:, 2] >= .2)
                         & (points[:, 2] <= .8)).any())
        np.testing.assert_allclose(points[:, 1], -.1)

    def assert_surface(self, result):
        self.assertEqual(finish._invalid(result.faces), set())
        self.assertTrue(all(len(set(f)) == 3 for f in result.faces.tolist()))

    def test_two_pieces_average_positions_uv_fabrics_and_thickness(self):
        g, shape = panels()
        denim = fabrics.add_fabric(g, "Denim")
        g.pieces[1].fabric = denim.id
        g.pieces[1].grain = 0.31
        shape.positions[9:, 2] = 0.002
        chain = seam(g, [2, 5, 8], [9, 12, 15])
        before = shape.positions.copy()
        result = finish.build(g, shape, [chain])
        self.assertEqual(len(result.positions), 15)
        self.assert_surface(result)
        np.testing.assert_array_equal(result.vertex_map[chain.a], result.vertex_map[chain.b])
        np.testing.assert_allclose(result.positions[result.vertex_map[chain.a], 2], 0.001)
        np.testing.assert_allclose(result.thickness[result.vertex_map[chain.a]],
                                   (g.fabrics[0].thickness + denim.thickness) / 2)
        for i, tri in enumerate(shape.triangles):
            p = g.pieces[shape.vertex_piece[tri[0]]]
            np.testing.assert_array_equal(result.rest[i], shape.rest[tri])
            self.assertEqual(result.face_piece[i], shape.vertex_piece[tri[0]])
            np.testing.assert_allclose(result.uv[i], fabrics.pattern_uv(shape.rest[tri], p.grain))
            self.assertEqual(result.fabrics[result.face_fabric[i]], p.fabric or g.default_fabric)
        np.testing.assert_array_equal(shape.positions, before)
        # A welded seam has different flat coordinates on its two sides.
        corners = result.rest[result.faces == result.vertex_map[chain.a[1]]]
        self.assertEqual(len(np.unique(corners, axis=0)), 2)

    def test_tube(self):
        g, shape = panels()
        angle = shape.rest[:, 0] * np.pi + shape.vertex_piece * np.pi
        shape.positions = np.column_stack((0.2 * np.cos(angle), 0.2 * np.sin(angle), shape.rest[:, 1]))
        chains = [seam(g, [2, 5, 8], [9, 12, 15]), seam(g, [0, 3, 6], [11, 14, 17])]
        result = finish.build(g, shape, chains)
        self.assertEqual(len(result.positions), 12)
        self.assert_surface(result)
        edges = finish._edges(result.faces)
        self.assertEqual(sum(len(e) == 1 for e in edges.values()), 8)  # two open hems

    def test_four_way_corner_and_order_independence(self):
        g, shape = panels(4)
        for i, offset in enumerate(((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0))):
            shape.positions[i * 9:(i + 1) * 9] = np.column_stack((shape.rest[:9], np.zeros(9))) + offset
        chains = [seam(g, [2, 5, 8], [9, 12, 15]), seam(g, [6, 7, 8], [18, 19, 20]),
                  seam(g, [15, 16, 17], [27, 28, 29]), seam(g, [20, 23, 26], [27, 30, 33])]
        result = finish.build(g, shape, chains)
        self.assertEqual(len(result.positions), 25)
        self.assertEqual(len(set(result.vertex_map[[8, 15, 20, 27]])), 1)
        self.assert_surface(result)
        other = finish.build(g, shape, chains[::-1])
        np.testing.assert_array_equal(other.faces, result.faces)
        np.testing.assert_array_equal(other.positions, result.positions)

    def test_pocket_on_internal_line_stays_separate(self):
        g, shape = panels()
        shape.positions[9:, 0] -= 0.5
        result = finish.build(g, shape, [seam(g, [1, 4, 7], [9, 12, 15])])
        self.assertEqual(len(result.positions), 18)
        self.assert_surface(result)

    def test_three_layers_do_not_choose_an_arbitrary_pair(self):
        g, shape = panels(3)
        shape.positions[18:, 0] -= 1
        chains = [seam(g, [2, 5, 8], [9, 12, 15]), seam(g, [2, 5, 8], [18, 21, 24])]
        result = finish.build(g, shape, chains)
        self.assertEqual(len(result.positions), 27)
        self.assert_surface(result)
        np.testing.assert_array_equal(result.vertex_map, finish.build(g, shape, chains[::-1]).vertex_map)

    def test_opposite_fronts_stay_separate(self):
        g, shape = panels()
        shape.triangles[8:] = shape.triangles[8:, ::-1]
        result = finish.build(g, shape, [seam(g, [2, 5, 8], [9, 12, 15])])
        self.assertEqual(len(result.positions), 18)
        self.assert_surface(result)

    def test_open_seam_and_threshold(self):
        g, shape = panels()
        chain = seam(g, [2, 5, 8], [9, 12, 15])
        shape.positions[9:, 2] = finish.MAX_WELD_GAP + 1e-6
        result = finish.build(g, shape, [chain])
        self.assertEqual((len(result.positions), result.open_seams), (18, 1))
        shape.positions[9:, 2] = finish.MAX_WELD_GAP
        result = finish.build(g, shape, [chain])
        self.assertEqual((len(result.positions), result.open_seams), (15, 0))
        shape.positions[9:, 2] = 0
        shape.positions[15, 2] = finish.MAX_WELD_GAP + 1e-6
        result = finish.build(g, shape, [chain])
        self.assertEqual((len(result.positions), result.open_seams), (16, 1))  # the closed half is welded
        self.assertEqual(len(result.seams), 1)

    def test_partial_seam_only_welds_its_stretch(self):
        g, shape = panels(rows=5)
        result = finish.build(g, shape, [seam(g, [5, 8], [18, 21])])
        self.assertEqual(len(result.positions), 28)
        self.assertNotEqual(result.vertex_map[2], result.vertex_map[15])
        self.assert_surface(result)

    def test_eased_seam_uses_pairs_rather_than_rest_coordinates(self):
        g, shape = panels()
        shape.rest[9:, 1] *= 1.25
        chain = seam(g, [2, 5, 8], [9, 12, 15])
        result = finish.build(g, shape, [chain])
        self.assertEqual(len(result.positions), 15)
        self.assert_surface(result)
        self.assertAlmostEqual(float(result.uv[8:].max()), 1.25)

    def test_disabled_and_off(self):
        g, shape = panels()
        chain = seam(g, [2, 5, 8], [9, 12, 15])
        g.seams[0].enabled = False
        self.assertEqual(len(finish.build(g, shape, [chain]).positions), 18)
        g.seams[0].enabled = True
        g.pieces[1].state = "off"
        result = finish.build(g, shape, [chain])
        self.assertEqual(len(result.positions), 9)
        self.assertEqual(result.open_seams, 0)
        self.assertTrue((result.vertex_map[9:] == -1).all())

    def test_lone_pair_and_missing_vertices_do_not_pin_the_fans(self):
        g, shape = panels()
        for a, b in (([2], [9]), ([2, 5, 8], [9, 12, 900])):
            result = finish.build(g, shape, [seam(g, a, b)])
            self.assert_surface(result)

    def test_invalid_quotients_detect_pinches_collapses_and_orientation(self):
        self.assertTrue(finish._invalid(np.array([[0, 1, 2], [0, 3, 4]])))
        self.assertTrue(finish._invalid(np.array([[0, 0, 2]])))
        self.assertTrue(finish._invalid(np.array([[0, 1, 2], [0, 1, 3]])))
        self.assertTrue(finish._invalid(np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])))

    def test_sewing_a_face_onto_itself_cannot_remove_its_corners(self):
        g, shape = panels(columns=2, rows=2)
        shape.positions[[1, 3]] = shape.positions[[0, 2]]
        result = finish.build(g, shape, [seam(g, [0, 2], [1, 3])])
        self.assertEqual(len(result.positions), 8)
        self.assert_surface(result)
