# SPDX-License-Identifier: Apache-2.0
"""Placed folds, independent of Blender and the cloth solver."""
import math
import unittest

import numpy as np

from designblender.core import checks, document, folding, meshing, sizes, starters
from designblender.core.document import Edge, InternalLine, Seam, Span
from samples import add_rectangle


def coupon(reverse=False, companion=False):
    g = document.new_garment('Fold')
    p = add_rectangle(g, 'Cloth', .10, .06)
    ends = [g.new_id('point') for _ in range(2)]
    p.points.update(zip(ends, [(.06, 0), (.06, .06)]))
    edge = Edge(g.new_id('edge'), *(ends[::-1] if reverse else ends))
    line = InternalLine(g.new_id('line'), [edge])
    p.lines.append(line)
    rest = np.array([(x, y) for y in (0, .03, .06) for x in (0, .03, .06, .08, .10)])
    tris = np.array([(i, i + 1, i + 6) if k == 0 else (i, i + 6, i + 5)
                     for i in range(10) if i % 5 < 4 for k in (0, 1)])
    line_verts = np.array([2, 7, 12])
    if reverse:
        line_verts = line_verts[::-1]
    m = meshing.GarmentMesh([p.id], rest, np.zeros(15, int), tris, np.zeros(len(tris), int), [], {edge.id: line_verts})
    x = np.column_stack([rest, np.zeros(len(rest))])
    if companion:
        q = add_rectangle(g, 'Upper collar', .01, .06)
        s = Seam(g.new_id('seam'), [Span(p.outline[1].id)], [Span(q.outline[3].id, 1, 0)])
        g.seams.append(s)
        r = np.array([(a, b) for b in (0, .03, .06) for a in (0, .01)])
        t = np.array([(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4)])
        m.pieces.append(q.id)
        m.rest = np.concatenate([m.rest, r])
        m.vertex_piece = np.r_[m.vertex_piece, np.ones(len(r), int)]
        m.triangles = np.concatenate([m.triangles, t + 15])
        m.triangle_piece = np.r_[m.triangle_piece, np.ones(len(t), int)]
        m.chains.append(meshing.SeamChain(s.id, np.array([4, 9, 14]), np.array([15, 17, 19])))
        x = np.concatenate([x, np.column_stack([r + [.10, 0], np.zeros(len(r))])])
    return g, m, x, line.id


class FoldingTest(unittest.TestCase):
    def test_zero_flattens_small_authored_folds(self):
        for degrees in (-2, 2):
            with self.subTest(degrees=degrees):
                g, m, x, item = coupon()
                turn = folding.Turn(g, m, x, [item])
                self.assertIsNone(turn.to(math.radians(degrees)))
                self.assertGreater(float(np.ptp(turn.positions[:, 2])), .001)
                folding.set_fold(g, [item], math.radians(abs(degrees)),
                                 'valley' if degrees < 0 else 'mountain')
                back = folding.Turn(g, m, turn.positions, [item])
                self.assertFalse(back.finished(0))
                self.assertIsNone(back.to(0))
                np.testing.assert_allclose(back.positions, x, atol=1e-10)

    def test_replay_reports_blocked_fold_and_keeps_clear_partial_shape(self):
        g, m, x, item = coupon()
        obstacle = np.array([[.02, -.01, .015], [.12, -.01, .015], [.12, .07, .015], [.02, .07, .015]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        folding.set_fold(g, [item], math.pi / 2, 'valley')
        positions, done, stopped = folding.refold(g, m, x, [item], (obstacle, faces))
        self.assertEqual(done, [])
        self.assertEqual(stopped, {item: 'the body'})
        crease = folding.hinges(g, m, [item])[0].creases[0]
        angle = folding.measured(crease, m, positions)
        self.assertGreater(abs(angle), .1)
        self.assertLess(abs(angle), math.pi / 2)
        self.assertEqual(checks.check_surface_crossings(positions, m.triangles, obstacle, faces).count, 0)

    def test_bulk_fold_advances_each_starting_angle(self):
        for starts, target in (((90, 0), 45), ((90, -90), 0)):
            with self.subTest(starts=starts, target=target):
                g, m, x, first = coupon()
                second_g, second_m, second_x, second = coupon()
                _, mapping = starters.merge_garment(g, second_g)
                second = mapping[second]
                n = len(x)
                m.pieces += [mapping[p] for p in second_m.pieces]
                m.rest = np.concatenate([m.rest, second_m.rest])
                m.vertex_piece = np.r_[m.vertex_piece, second_m.vertex_piece + 1]
                m.triangles = np.concatenate([m.triangles, second_m.triangles + n])
                m.triangle_piece = np.r_[m.triangle_piece, second_m.triangle_piece + 1]
                m.edge_vertices.update({mapping[e]: v + n for e, v in second_m.edge_vertices.items()})
                x = np.concatenate([x, second_x + [0, .12, 0]])
                for item, degrees in zip((first, second), starts):
                    turn = folding.Turn(g, m, x, [item])
                    self.assertIsNone(turn.to(math.radians(degrees)))
                    x = turn.positions
                    folding.set_fold(g, [item], abs(math.radians(degrees)),
                                     'valley' if degrees < 0 else 'mountain')
                turn = folding.Turn(g, m, x, [first, second])
                self.assertIsNone(turn.to(math.radians(target)))
                for h in turn.hinges:
                    for c in h.creases:
                        self.assertAlmostEqual(folding.measured(c, m, turn.positions), math.radians(target))

    def test_preview_yields_after_a_bounded_number_of_collision_checks(self):
        g, m, x, item = coupon()
        turn = folding.Turn(g, m, x, [item])
        from unittest.mock import patch
        with patch.object(turn, '_try', wraps=turn._try) as tried:
            self.assertIsNone(turn.to(math.pi / 2, max_steps=2))
            self.assertEqual(tried.call_count, 2)
        self.assertFalse(turn.finished(math.pi / 2))
        while not turn.finished(math.pi / 2):
            self.assertIsNone(turn.to(math.pi / 2, max_steps=2))
        direct = folding.Turn(g, m, x, [item])
        self.assertIsNone(direct.to(math.pi / 2))
        np.testing.assert_allclose(turn.positions, direct.positions)

    def test_angles_both_directions_and_reversed_line(self):
        for reverse in (False, True):
            for angle in (math.pi / 2, -math.pi / 2, math.pi, -math.pi):
                with self.subTest(reverse=reverse, angle=angle):
                    g, m, x, item = coupon(reverse)
                    turn = folding.Turn(g, m, x, [item])
                    self.assertIsNone(turn.to(angle))
                    self.assertAlmostEqual(turn.angle, angle)
                    np.testing.assert_allclose(turn.positions[m.rest[:, 0] <= .06], x[m.rest[:, 0] <= .06], atol=1e-10)
                    far = m.rest[:, 0] > .079
                    self.assertTrue((turn.positions[far, 2] * -np.sign(angle) > 0).all())
                    self.assertEqual(checks.check_cloth_crossings(turn.positions, m.triangles).count, 0)
                    if abs(angle) == math.pi:
                        self.assertGreaterEqual(np.abs(turn.positions[far, 2]).min(), folding.clearance(g, m) - 1e-9)
                    folding.set_fold(g, [item], abs(angle), 'valley' if angle < 0 else 'mountain')
                    back = folding.Turn(g, m, turn.positions, [item])
                    self.assertIsNone(back.to(0))
                    np.testing.assert_allclose(back.positions, x, atol=1e-10)

    def test_sewn_upper_collar_follows_the_fold(self):
        g, m, x, item = coupon(companion=True)
        turn = folding.Turn(g, m, x, [item])
        self.assertEqual(turn.hinges[0].pieces, [0, 1])
        self.assertIsNone(turn.to(-math.pi / 2))
        self.assertGreater(turn.positions[m.vertex_piece == 1, 2].min(), .039)
        chain = m.chains[0]
        np.testing.assert_allclose(turn.positions[chain.a], turn.positions[chain.b], atol=1e-10)

    def test_body_and_cloth_stop_the_fold_on_its_way(self):
        g, m, x, item = coupon()
        obstacle = np.array([[.02, -.01, .015], [.12, -.01, .015], [.12, .07, .015], [.02, .07, .015]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        turn = folding.Turn(g, m, x, [item], body=(obstacle, faces))
        self.assertEqual(turn.to(-math.pi), 'the body')
        self.assertGreater(abs(turn.angle), .1)
        self.assertLess(abs(turn.angle), math.pi / 2)
        self.assertEqual(checks.check_surface_crossings(turn.positions, m.triangles, obstacle, faces).count, 0)
        q = add_rectangle(g, 'Obstacle', .1, .08)
        n = len(x)
        m.pieces.append(q.id)
        m.rest = np.r_[m.rest, obstacle[:, :2]]
        m.vertex_piece = np.r_[m.vertex_piece, np.ones(4, int)]
        m.triangles = np.r_[m.triangles, faces + n]
        m.triangle_piece = np.r_[m.triangle_piece, np.ones(2, int)]
        turn = folding.Turn(g, m, np.r_[x, obstacle], [item])
        self.assertEqual(turn.to(-math.pi), 'Obstacle')
        self.assertLess(abs(turn.angle), math.pi / 2)

    def test_bad_lines_explained_and_fold_setting_shared_by_sizes(self):
        g, m, x, item = coupon()
        line = folding.find(g, item)
        line.hole = True
        with self.assertRaisesRegex(folding.FoldError, 'Holes'):
            folding.Turn(g, m, x, [item])
        line.hole = False
        m.edge_vertices[line.edges[0].id] = np.array([7, 12])
        with self.assertRaisesRegex(folding.FoldError, 'edge to edge'):
            folding.Turn(g, m, x, [item])
        sizes.add(g, 'Large')
        folding.set_fold(g, [item], math.pi / 2, 'valley')
        for name in ('Base', 'Large'):
            self.assertEqual(folding.signed(sizes.at_size(g, name), item), -math.pi / 2)
        with self.assertRaisesRegex(ValueError, '0 to pi'):
            folding.set_fold(g, [item], float('nan'))

    def test_thin_obstacle_between_clear_angles_is_not_skipped(self):
        g, m, x, item = coupon()
        plain = folding.Turn(g, m, x, [item])
        a = plain.step / 2
        center = np.array([.06 + .035 * math.cos(a), .03, .035 * math.sin(a)])
        obstacle = center + np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * .00005
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        turn = folding.Turn(g, m, x, [item], body=(obstacle, faces))
        self.assertIsNone(turn._crossing(turn.shape(-turn.step)))
        self.assertEqual(turn.to(-math.pi), 'the body')
        self.assertLess(abs(turn.angle), turn.step)
