# SPDX-License-Identifier: Apache-2.0
"""Rigid visual parts, including client playback on a moving pattern."""

import copy
from dataclasses import replace
import math
import unittest

import numpy as np

from designblender.core import layers
from designblender.export import sansar_glb as glb, sansar_parts as parts, sansar_v3, sansar_v3_check as check
from core.test_sansar_v3_check import extension, generator
from core.test_sansar_v3_export import garment, render


class PartsTest(unittest.TestCase):
    def test_worked_example_in_gltf_axes(self):
        access = check.read_checked(generator.make(True).encode())
        part, = access.doc['extensions'][glb.EXTENSION]['parts']
        local = access.part_bindings[part['node']]
        np.testing.assert_allclose(local[:3, :3], np.diag([1, -1, -1]), atol=1e-7)
        np.testing.assert_allclose(local[:3, 3], [0, 0, .002], atol=1e-7)
        x = np.array([[.2, .5, 0], [.35, .5, 0], [.35, .5, .08]])
        moved = parts.frame(part['anchor'], x) @ local
        np.testing.assert_allclose(moved, [[1, 0, 0, .3125], [0, 0, 1, .498],
                                           [0, -1, 0, .02], [0, 0, 0, 1]], atol=1e-7)

    def test_exact_and_weighted_rest_gradients(self):
        chart = np.array([[.1, .2], [.3, .2], [.2, .3], [.0, .35], [.4, .5]])
        point = [.2, .25]
        np.testing.assert_allclose(parts.gradients(chart[:3], point), [[-5, 5, 0], [-5, -5, 10]], atol=1e-12)
        for count in (3, 5, 16):
            rest = chart[:count] if count <= 5 else np.random.default_rng(321).random((16, 2))
            gradient = parts.gradients(rest, point)
            np.testing.assert_allclose(gradient.sum(axis=1), 0, atol=1e-12)
            np.testing.assert_allclose(gradient @ rest, np.eye(2), atol=1e-12)
            # Independent fit, including an intercept and a non-affine displacement.
            x = np.column_stack((rest, rest[:, 0]**2 + rest[:, 1]**3))
            r2 = np.sum((rest - point)**2, axis=1)
            w = (r2 + np.mean(r2[:3]))[:, None]**-.5
            design = np.column_stack((np.ones(count), rest))
            expected = np.linalg.lstsq(w * design, w * x, rcond=None)[0][1:]
            np.testing.assert_allclose(gradient @ x, expected, atol=1e-12)

    def test_frame_preserves_lift_and_handedness_through_stretch_shear_bend_and_fold(self):
        for turn, mirror, side in ((False, False, 'front'), (False, True, 'back'), (True, False, 'front')):
            with self.subTest(turn=turn, mirror=mirror):
                g, mesh, pos = garment(.02)
                panel = g.pieces[int(turn)]
                if turn:
                    g.seams[0].id = 'layer-1'
                    mesh = replace(mesh, chains=[])
                    g.pieces[1].layer = -1
                    self.assertIn(panel.id, layers.turned_pieces(g, mesh.pieces))
                if mirror:
                    pos[:, 0] *= -1
                    mesh = replace(mesh, triangles=mesh.triangles[:, ::-1])
                w = sansar_v3.prepare(g, mesh, pos, facing='+X')
                mount = parts.Mount('Stud', panel.id, (.21, .09), .37, .004, (-2, 1, .5), side)
                (_, anchor, center, rotation), = parts.bind(g, mesh, w, [mount])
                self.assertEqual(len(anchor['particles']), 3)
                self.assertEqual(np.count_nonzero(anchor['posWeights']), 3)
                self.assertAlmostEqual(sum(anchor['posWeights']), 1.)
                self.assertGreaterEqual(min(anchor['posWeights']), 0.)
                x = w.positions.astype(np.float32).astype(float)
                a0 = parts.frame(anchor, x)
                collapsed = np.broadcast_to([17.246, .121, -2.5], x.shape)
                self.assertIsNone(parts.frame(anchor, collapsed))
                m0 = np.eye(4)
                m0[:3, 3], m0[:3, :3] = center, rotation * mount.scale
                local = np.linalg.inv(a0) @ m0
                sign = -1 if side == 'back' else 1
                prev = a0
                for angle in np.linspace(0, math.pi, 19):
                    # Rotate the panel through 180 degrees, stretch and shear it, then bend one corner.
                    c, s = math.cos(angle), math.sin(angle)
                    warp = np.array([[1.35*c, .4*c, -s], [0, .7, 0], [1.35*s, .4*s, c]])
                    delta = np.array([.8, 1.3, -.4])
                    moved = x @ (a0[:3, :3] @ warp @ a0[:3, :3].T).T + delta
                    normal = a0[:3, :3] @ [-s, 0, c]
                    moved[anchor['particles'][-1]] += .035 * s * normal
                    a = parts.frame(anchor, moved, prev)
                    m = a @ local
                    point = anchor['posWeights'] @ moved[anchor['particles']]
                    np.testing.assert_allclose(m[:3, 3] - point, sign * .004 * a[:3, 2], atol=1e-9)
                    np.testing.assert_allclose(m[:3, :3].T @ m[:3, :3], np.diag([4, 1, .25]), atol=1e-9)
                    self.assertGreater(a[:3, 2] @ normal, .98)
                    self.assertGreater(a[:3, 2] @ prev[:3, 2], .94)
                    self.assertLess(np.linalg.det(m[:3, :3]), 0)
                    if angle == 0:
                        # The two axes split shear equally.
                        half = math.atan2(.4, .7) / 2
                        expected = a0[:3, :3] @ [math.cos(half), -math.sin(half), 0]
                        np.testing.assert_allclose(a[:3, 0], expected, atol=1e-8)
                    prev = a

    def test_larger_neighbor_folds_over_stationary_fastening_triangle(self):
        g, mesh, pos = garment()
        mesh.rest[:4] = [(0, 0), (.015, -.032), (.03, 0), (.015, .016)]
        pos[:4] = np.column_stack((mesh.rest[:4], np.zeros(4)))
        pos[4:, 0] += 1
        w = sansar_v3.prepare(g, mesh, pos, facing='+Y')
        mount = parts.Mount('Stud', mesh.pieces[0], (.015, .003), 0., .001, (1, 1, 1))
        (_, anchor, center, rotation), = parts.bind(g, mesh, w, [mount])
        initial = np.eye(4)
        initial[:3, :3], initial[:3, 3] = rotation, center
        local = np.linalg.solve(parts.frame(anchor, w.positions), initial)
        for angle in np.deg2rad([0, 90, 145, 160, 179]):
            moved = w.positions.copy()
            moved[1, 1:] = -.032 * np.array([np.cos(angle), np.sin(angle)])
            stud = parts.frame(anchor, moved) @ local
            np.testing.assert_allclose(stud[:3, 3], [.015, .003, .001], atol=1e-9)
            np.testing.assert_allclose(stud[:3, 2], [0, 0, 1], atol=1e-9)

    def test_fold_cuts_off_the_neighbor_and_a_collapsed_frame_keeps_rotation(self):
        g, mesh, pos = garment()
        p = g.pieces[0]
        w = sansar_v3.prepare(g, mesh, pos)
        w.extension['folds'] = [dict(particles=len(w.lists))]
        w.lists.append((np.array([0, 2]), 'SCALAR', 5123))
        mount = parts.Mount('Badge', p.id, (.31, .09), 0., .002, (1, 1, 1))
        (_, anchor, _, _), = parts.bind(g, mesh, w, [mount])
        self.assertEqual(anchor['particles'], [0, 1, 2])
        before = parts.frame(anchor, w.positions)
        turned = w.positions.copy()
        turned[3] += (0., .4, -.6)
        np.testing.assert_allclose(parts.frame(anchor, turned), before)
        for epsilon in (0., 1e-6):
            turned[[0, 1, 2]] = [(1, 2, 3), (2, 2, 3), (1, 2+epsilon, 3)]
            self.assertIsNone(parts.frame(anchor, turned))
            a = parts.frame(anchor, turned, before)
            np.testing.assert_array_equal(a[:3, :3], before[:3, :3])
            np.testing.assert_allclose(a[:3, 3], anchor['posWeights'] @ turned[[0, 1, 2]])

    def test_parts_repacked_once_with_signed_scale_and_a_checked_bind_pose(self):
        g, mesh, pos = garment()
        w = sansar_v3.prepare(g, mesh, pos)
        doc, binary = render(w)
        v = sansar_v3._append(doc, binary, [[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', bounds=True)
        ix = sansar_v3._append(doc, binary, [0, 1, 2], 'SCALAR', 5123)
        doc['meshes'].append(dict(primitives=[dict(attributes=dict(POSITION=v), indices=ix)]))
        doc['buffers'][0]['byteLength'] = len(binary)
        for i in (1, 2):
            doc['nodes'].append(dict(mesh=1, translation=[.4, .1, .3], scale=[(-1)**i, 2, .5]))
            doc['scenes'][0]['nodes'].append(i)
            w.extension.setdefault('parts', []).append(dict(name='Stud', node=i, anchor=dict(
                particles=[0, 1, 2], posWeights=[.5, .3, .2], uWeights=[-2.5, 2.5, 0], vWeights=[0, -2, 2])))
        data = sansar_v3.finish_glb(w, doc, binary)
        access = check.read_checked(data)
        self.assertEqual(len(access.doc['meshes']), 2)
        self.assertEqual(set(access.part_bindings), {1, 2})
        self.assertLess(np.linalg.det(access.part_bindings[1]), 0)
        self.assertGreater(np.linalg.det(access.part_bindings[2]), 0)

    def test_checker_rejects_wrong_gradients_even_when_invertible(self):
        g = generator.make(True)
        anchor = extension(g)['parts'][0]['anchor']
        anchor['uWeights'] = [-10, 0, 10]
        with self.assertRaisesRegex(glb.GlbError, 'gradient'):
            check.check(g.encode())

    def test_checker_rejects_stencil_across_fold_ending_inside_panel(self):
        # Four triangles around a center vertex. Three unblocked edges
        # still lead around the tip of the fourth, folded edge.
        g = generator.make(True)
        ext = extension(g)
        ext['particleCount'] = 7
        ext.pop('triangleRestScale')
        fold = ext.pop('folds')[0]
        prim = g.doc['meshes'][0]['primitives'][0]
        chart = np.array([[0, 0], [.1, 0], [.1, .1], [0, .1], [.05, .05]])
        prim['attributes'] = dict(
            POSITION=g.accessor([(x, 1-y, 0) for x, y in chart], 'VEC3', bounds=True),
            TEXCOORD_0=g.accessor(chart, 'VEC2'),
            _SANSAR_REST=g.accessor(chart, 'VEC2'),
            _SANSAR_PARTICLE=g.accessor([0, 1, 2, 3, 6]),
            _SANSAR_PIECE=g.accessor([0]*5))
        prim['indices'] = g.accessor([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4], component=5123)
        anchor = ext['parts'][0]['anchor']
        points = chart[[0, 1, 4, 2, 3]]
        bary = [.2, .5, .3, 0, 0]
        u, v = parts.gradients(points, bary @ points)
        anchor.update(particles=[0, 1, 6, 2, 3], posWeights=bary, uWeights=u.tolist(), vWeights=v.tolist())
        # Particle order is independent of the order of triangle corners.
        for key, array in anchor.items():
            anchor[key] = array[::-1]
        check.check(g.encode())
        fold['particles'] = g.accessor([0, 6], component=5123)
        ext['folds'] = [fold]
        with self.assertRaisesRegex(glb.GlbError, 'folds'):
            check.check(g.encode())

    def test_rejects_bad_stencils_nodes_and_instance_budgets(self):
        def reject(g, message):
            with self.assertRaisesRegex(glb.GlbError, message):
                check.check(g.encode())

        for key, value in [('particles', [0, 1, 1]), ('particles', [0, 1, 5]), ('particles', [0, True, 2]),
                           ('particles', [0, 1]), ('particles', [0, 1, 6]), ('posWeights', [1, -.1, .1]),
                           ('posWeights', [.5, .4, .2]), ('vWeights', [1, 0, 0]), ('uWeights', [0, 0]),
                           ('vWeights', [0, math.inf, 0]), ('uWeights', [0, -1, 1])]:
            g = generator.make(True)
            extension(g)['parts'][0]['anchor'][key] = value
            with self.subTest(key=key, value=value):
                with self.assertRaises(glb.GlbError):
                    check.check(glb.write_glb(g.doc, g.binary))
        g = generator.make(True)
        a = extension(g)['parts'][0]['anchor']
        for key in a:
            a[key].append(3 if key == 'particles' else 0)
        reject(g, 'folds')
        del extension(g)['folds']
        # The fourth particle has zero derivatives, despite participating in the fit.
        with self.assertRaisesRegex(glb.GlbError, 'gradient'):
            check.check(g.encode())
        points = np.array([[0, 0], [.1, 0], [.1, .1], [0, .1]])
        u, v = parts.gradients(points, a['posWeights'] @ points)
        a.update(uWeights=u.tolist(), vWeights=v.tolist())
        check.check(g.encode())
        a['posWeights'] = [.25] * 4
        reject(g, 'triangle')
        for key, value in [('matrix', [1]*16), ('weights', []), ('children', [0]), ('skin', 0), ('camera', 0),
                           ('scale', [0, 1, 1]), ('rotation', [1, 2, 3, 4]), ('translation', [1, 2]), ('mesh', 2)]:
            g = generator.make(True)
            g.doc['nodes'][1][key] = value
            with self.subTest(key=key):
                reject(g, '.')
        g = generator.make(True)
        g.doc['nodes'][0]['children'] = [1]
        reject(g, 'root')
        del g.doc['nodes'][0]['children']
        g.doc['scenes'][0]['nodes'].remove(1)
        reject(g, 'root')
        g.doc['scenes'][0]['nodes'].append(1)
        records = extension(g)['parts']
        records.append(copy.deepcopy(records[0]))
        reject(g, 'unique')
        records[1]['node'] = 2
        g.doc['nodes'].append(dict(mesh=1))
        g.doc['scenes'][0]['nodes'].append(2)
        g.doc['meshes'][1]['primitives'][0]['indices'] = g.accessor([0, 1, 2]*50001, component=5123)
        reject(g, '100,000 part')
        records *= 129
        reject(g, '256')
