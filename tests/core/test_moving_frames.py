# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import numpy as np

from designblender.core.document import Fabric
from designblender.solver import Body, ClothInput
from designblender.solver.moving import Binding, Motion, PosePath, diagnostics
from designblender.solver.sansar_clothfit import _Simulation


class MovingFrameTest(unittest.TestCase):
    def setUp(self):
        self.body = Body(np.array(((0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3)), float),
                         np.array(((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2))))

    def test_rigid_interpolation_preserves_lengths_at_a_half_turn(self):
        rotation = np.diag((-1, -1, 1))
        after = Body(self.body.positions @ rotation + (20, -3, 1), self.body.triangles)
        path = PosePath(self.body, after)
        np.testing.assert_allclose(path.residual, 0, atol=1e-14)
        for fraction in (0, .25, .5, .75, 1):
            points = path.body(fraction).positions
            np.testing.assert_allclose(np.linalg.norm(points[:, None]-points, axis=2),
                                       np.linalg.norm(self.body.positions[:, None]-self.body.positions, axis=2), atol=1e-14)
        np.testing.assert_array_equal(path.body(1).positions, after.positions)
        translated = Body(self.body.positions+(20, -3, 1), self.body.triangles)
        np.testing.assert_allclose(PosePath(self.body, translated).body(.5).positions,
                                   self.body.positions+(10, -1.5, .5), atol=1e-13, rtol=0)

    def test_substeps_respond_to_deformation_and_ignore_rigid_travel(self):
        sim = _Simulation.__new__(_Simulation)
        sim._bodies, sim._matrix, sim._radius = [self.body], np.eye(4), .01
        sim._motion = SimpleNamespace(data=SimpleNamespace(positions=self.body.positions, locked=np.zeros(4, bool)))
        sim.positions = lambda: self.body.positions
        target = Body(self.body.positions+(100, 0, 0), self.body.triangles)
        self.assertEqual(sim.begin_frame([target], np.eye(4), 1/24), 5)
        target.positions[1, 0] += .1
        self.assertGreater(sim.begin_frame([target], np.eye(4), 1/24), 5)
        target.positions[1, 0] += 100
        self.assertEqual(sim.begin_frame([target], np.eye(4), 1/24), 256)
        before = Body(np.concatenate((self.body.positions, self.body.positions+(4, 0, 0))),
                      np.concatenate((self.body.triangles, self.body.triangles+4)))
        points = before.positions.copy()
        for ids, angle in ((slice(0, 4), .2), (slice(4, 8), -.2)):
            center = points[ids].mean(axis=0)
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
            points[ids] = (points[ids]-center) @ rotation.T + center
        sim._bodies = [before]
        sim.positions = lambda: before.positions
        self.assertGreater(sim.begin_frame([Body(points, before.triangles)], np.eye(4), 1/24), 5)
        points = before.positions.copy()
        points[4:] += (0, .2, 0)
        self.assertGreater(sim.begin_frame([Body(points, before.triangles)], np.eye(4), 1/24), 5)
        separate = Body(self.body.positions+(4, 0, 0), self.body.triangles)
        sim._bodies = [self.body, separate]
        target = Body(separate.positions+(0, .2, 0), separate.triangles)
        self.assertGreater(sim.begin_frame([self.body, target], np.eye(4), 1/24), 5)

    def test_layered_bindings_keep_separate_surface_clearances(self):
        points = np.array(((.2, .2, -.1), (.3, .2, -.1)))
        binding = Binding(points, [self.body], np.array((.01, .02)))
        np.testing.assert_allclose(binding.positions([self.body])[:, 2], (-.01, -.02), atol=1e-14)
        points = np.tile(points[0], (6, 1))
        triangles = np.array(((0, 1, 2), (3, 4, 5)))
        data = ClothInput(points, points[:, :2], triangles, points[triangles, :2], np.zeros(6, bool), [],
                          [Fabric('fabric-1', 'Cotton', thickness=.0006)], np.zeros(2, int),
                          layers=[-1000, 1000], holds=[SimpleNamespace(vertices=np.arange(6), reference=points)])
        targets = Motion(data, [self.body], .01).holds.positions([self.body])
        np.testing.assert_allclose(targets[:3, 2], -.01, atol=1e-14)
        np.testing.assert_allclose(targets[3:, 2], -.0121, atol=1e-14)

    def test_miniature_outer_band_tracks_the_body_at_its_own_clearance(self):
        unit = 1 / 64
        body = Body(self.body.positions * unit, self.body.triangles)
        points = np.array(((.1, .1, -.01), (.8, .1, -.01), (.1, .3, -.01)) * 2) * unit
        triangles = np.arange(6).reshape(2, 3)
        data = ClothInput(points, points[:, :2], triangles, points[triangles, :2], np.zeros(6, bool), [],
                          [Fabric('fabric-1', 'Cotton', thickness=.0006 * unit)], np.zeros(2, int),
                          layers=[2, 3], holds=[SimpleNamespace(vertices=np.arange(6), reference=points)])
        motion = Motion(data, [body], .003 * unit)
        body.positions[:, 2] += .001
        targets = motion.holds.positions([body])
        np.testing.assert_allclose(targets[:, 2], .001 - np.repeat([.003, .0051], 3) * unit)

    def test_batched_bindings_match_exhaustive_search_on_moving_faces(self):
        from designblender.core.measure import nearest_triangle
        rng = np.random.default_rng(183)
        vertices = rng.normal(size=(123, 3))[:, None] + .2*rng.normal(size=(123, 3, 3))
        faces = np.arange(vertices.size//3).reshape(-1, 3)
        points = rng.normal(size=(47, 3))
        nearest = [nearest_triangle(point, vertices) for point in points]
        body = Body(vertices.reshape(-1, 3), faces)
        binding = Binding(points, [body])
        np.testing.assert_array_equal(binding.triangles, faces[[i for i, _, _ in nearest]])
        np.testing.assert_array_equal(binding.weights, [weights for _, _, weights in nearest])
        np.testing.assert_allclose(binding.positions([body]), points, atol=1e-12)
        moved = Body(body.positions + rng.normal(size=body.positions.shape)*.05, faces)
        expected = [weights @ moved.positions[faces[i]] for i, _, weights in nearest]
        np.testing.assert_allclose(Binding(points, [body], 0).positions([moved]), expected, atol=1e-12)

    def test_binding_uses_the_first_normal_when_distances_round_to_a_tie(self):
        # Squared distances differ by one ulp, both distances round to 1.
        gap = 2.0 ** -26
        points = np.array([(1, 0, gap), (1, 1, gap), (1, 0, 1),
                           (1, 0, 0), (2, 0, 0), (1, 1, 0)])
        body = Body(points, np.arange(6).reshape(2, 3))
        binding = Binding(np.zeros((1, 3)), [body], .01)
        np.testing.assert_array_equal(binding.triangles[0], body.triangles[0])
        np.testing.assert_allclose(binding.positions([body])[0], (1.01, 0, gap))

    def test_in_plane_shear_counts_all_three_edges(self):
        before = Body(np.array(((0, 0, 0), (1, 0, 0), (0, 2, 0)), float), np.array(((0, 1, 2),)))
        after = Body(before.positions.copy(), before.triangles)
        after.positions[2] = (np.sqrt(2), np.sqrt(2), 0)
        self.assertGreater(PosePath(before, after).deformation(np.ones(3, bool), .01), .1)

    def test_inside_counts_belong_to_their_own_garment(self):
        points = np.array(((.1, .1, .1), (.2, .1, .1), (.1, .2, .1),
                           (5, 0, 0), (6, 0, 0), (5, 1, 0)))
        data = SimpleNamespace(triangles=np.array(((0, 1, 2), (3, 4, 5))), seams=[],
                               garments=[slice(0, 3), slice(3, 6)])
        report = diagnostics(data, [self.body], points)
        self.assertEqual(report['inside'], 3)
        self.assertEqual(report['garment_inside'], [3, 0])
