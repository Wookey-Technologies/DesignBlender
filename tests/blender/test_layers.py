# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import time
import unittest

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

import designblender
from designblender import solver
from designblender.blender import state, store
from designblender.blender.delaunay import cdt
from designblender.core import checks, document as d, editing, elastic, measure, meshing, pins
from designblender.solver.runner import Runner
from held_bands import cylinder, four_legged_body, rotation, skirt
from tangles import crossings
from test_elastic import flat, panel
import test_fit
import measure_fit

STEP = 1 / 120


class PieceFieldTest(unittest.TestCase):
    def test_excessive_pressure_is_refused_instead_of_clamped(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        g, p = panel()
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        state.selection.clear()
        state.selection.add(p.id)
        before = root[store.PROPERTY]
        for value in (100001, -100001):
            bpy.context.scene.designblender_treatments.pressure = value
            self.assertEqual(root[store.PROPERTY], before)


def cushion(pressure=100, locked=True):
    a = .05
    rest = np.array([[-a, -a], [a, -a], [a, a], [-a, a], [0, 0]] * 2)
    faces = np.array([(i, (i+1) % 4, 4) for i in range(4)] +
                     [((i+1) % 4+5, i+5, 9) for i in range(4)])
    xyz = np.column_stack((rest, np.ones(10)))
    xyz[4, 2] += .002
    xyz[9, 2] -= .002
    metric = rest[faces].copy()
    rest[5:, 0] += 1
    fixed = np.array([locked] * 4 + [False] + [locked] * 4 + [False])
    fabric = d.Fabric('fabric-1', 'Cushion', bend_warp=0, bend_weft=0, friction=0)
    data = solver.ClothInput(xyz, rest, faces, metric, fixed,
        [(np.array([i, (i+1) % 4]), np.array([i+5, (i+1) % 4+5])) for i in range(4)],
        [fabric], np.zeros(8, int),
        pressures=[pressure] * 8)
    expected = (2 * pressure * a**4 / (3 * (3000 / .96))) ** (1/3)
    return data, expected


def clean(test, points, triangles, bodies=()):
    test.assertTrue(np.isfinite(points).all())
    for body in bodies:
        test.assertEqual(checks.check_body_penetration(body.positions, body.triangles, points).count, 0)
    unique, remap = np.unique(points, axis=0, return_inverse=True)
    test.assertEqual(crossings(unique, remap[triangles]), 0)


class LayerSolverTest(unittest.TestCase):
    def test_second_tube_over_draped_tube_inside_crossing_and_outside_on_any_body(self):
        for body_kind in ('upright', 'tilted', 'four-legged'):
            base_body = four_legged_body() if body_kind == 'four-legged' else cylinder()
            height, distance = (.04, .025) if body_kind == 'four-legged' else (.12, .04)
            g, old_mesh, old, body = skirt(distance=distance, body=base_body, height=height,
                                           ease=.06, flare=.06, offset=.02, gap=.001)
            turn = rotation(55) if body_kind != 'upright' else np.eye(3)
            body = solver.Body(body.positions @ turn.T, body.triangles)
            old.positions = old.positions @ turn.T
            for hold in old.holds:
                hold.reference = hold.reference @ turn.T
                hold.across = hold.across @ turn.T
            # Drape the first garment, then dress a new one over its retained shape.
            lower = solver.backend().start(old, [body], gravity=0)
            try:
                clean(self, lower.positions(), old.triangles, [body])
                for step in range(120):
                    lower.step(STEP)
                    if step % 30 == 29:
                        clean(self, lower.positions(), old.triangles, [body])
                draped = lower.positions()
                clean(self, draped, old.triangles, [body])
            finally:
                lower.close()
            originals = list(g.pieces)
            copies = editing.duplicate_pieces(g, [p.id for p in originals], (2, 0))
            for p in copies:
                p.layer = 1
            bands = copy.deepcopy(g.attachments)
            # Continue the saved shape with ordinary body and cloth contact.
            g.attachments.clear()
            mesh = meshing.build(g, cdt)
            xyz = np.zeros((len(mesh.rest), 3))
            for i in range(4):
                own = np.flatnonzero(mesh.vertex_piece == i)
                source = np.flatnonzero(old_mesh.vertex_piece == i % 2)
                match = np.linalg.norm(mesh.rest[own, None] - old_mesh.rest[source], axis=2).argmin(1)
                self.assertLess(np.linalg.norm(mesh.rest[own]-old_mesh.rest[source[match]], axis=1).max(), 1e-10)
                xyz[own] = draped[source[match]]
            clean(self, xyz[mesh.vertex_piece < 2], mesh.triangles[mesh.triangle_piece < 2], [body])
            # A local radial direction is used to construct test starts only.
            local = xyz @ turn
            center = (base_body.positions[:, :2].min(0) + base_body.positions[:, :2].max(0)) / 2
            radial = local[:, :2] - center
            radial /= np.linalg.norm(radial, axis=1)[:, None]
            direction = np.column_stack((radial, np.zeros(len(radial)))) @ turn.T
            high = mesh.vertex_piece >= 2
            for frozen in (False, True):
                for p in originals:
                    p.state = 'frozen' if frozen else 'active'
                starts = ('inside', 'crossing', 'outside')
                if body_kind == 'upright':
                    starts += ('sewing',)
                    if frozen:
                        starts += ('gravity',)
                for start in starts:
                    g.attachments[:] = bands if start == 'gravity' else []
                    positions = xyz.copy()
                    offsets = np.full(len(xyz), -.008 if start in ('inside', 'gravity') else .008)
                    if start == 'crossing':
                        offsets = .009 * np.sin(local[:, 0] * 20 + local[:, 1] * 13)
                    positions[high] += direction[high] * offsets[high, None]
                    if start == 'sewing':
                        for piece in (2, 3):
                            own = mesh.vertex_piece == piece
                            xy = positions[own, :2]
                            positions[own, :2] += .15 * (xy.mean(0)-xy)
                    data, _ = solver.cloth_input(g, mesh, positions)
                    assert set(data.layers) == {0, 1}
                    if start == 'gravity':
                        self.assertTrue(data.holds)
                    with self.subTest(body=body_kind, frozen=frozen, start=start):
                        sim = solver.backend().start(data, [body], gravity=-9.81 if start == 'gravity' else 0)
                        try:
                            clean(self, sim.positions(), mesh.triangles, [body])
                            for step in range(360 if start in ('sewing', 'gravity') else 180):
                                sim.step(STEP)
                                if step % 30 == 29:
                                    clean(self, sim.positions(), mesh.triangles, [body])
                            result = sim.positions()
                            self.assertTrue(sim.sewn())
                            if frozen:
                                np.testing.assert_array_equal(result[~high], data.positions[~high])
                            lower_points, remap = np.unique(result[~high], axis=0, return_inverse=True)
                            lower_faces = remap[mesh.triangles[mesh.triangle_piece < 2]]
                            lower_tree = BVHTree.FromPolygons(lower_points.tolist(), lower_faces.tolist(),
                                                             all_triangles=True)
                            closest = [lower_tree.find_nearest(p) for p in result[high]]
                            face = np.array([c[2] for c in closest])
                            a, b, c = (lower_points[lower_faces[face, k]] for k in range(3))
                            feet, features = measure.tri_closest_features(result[high], a, b, c)
                            face_n, edge_n, vertex_n, edges, edge_b, vertex_b, _ = checks._body_normals(
                                lower_points, lower_faces)
                            normals = face_n[face].copy()
                            vertex, edge = features < 3, (features >= 3) & (features < 6)
                            normals[vertex] = vertex_n[lower_faces[face[vertex], features[vertex]]]
                            normals[edge] = edge_n[edges[face[edge], features[edge]-3]]
                            # Cloth beyond an open hem has no layer beneath it.
                            over = np.ones(len(features), bool)
                            over[vertex] = ~vertex_b[lower_faces[face[vertex], features[vertex]]]
                            over[edge] = ~edge_b[edges[face[edge], features[edge]-3]]
                            body_tree = BVHTree.FromPolygons(body.positions.tolist(), body.triangles.tolist(),
                                                            all_triangles=True)
                            away = feet - np.array([body_tree.find_nearest(p)[0] for p in feet])
                            normals[np.sum(normals * away, axis=1) < 0] *= -1
                            separation = np.sum((result[high]-feet) * normals, axis=1)
                            self.assertTrue(over.any())
                            self.assertGreater(separation[over].min(), -1e-5)
                            print('tube', body_kind, frozen, start, 'gap mm', np.percentile(separation[over], 5)*1000,
                                  flush=True)
                        finally:
                            sim.close()

    def test_pocket_uses_panel_front_without_a_body_and_frozen_panel_stays_still(self):
        for front in (1, -1):
            g, p = panel(.025)
            q = editing.add_rectangle(g, 'Pocket', (.025, .02), (.095, .065))
            q.layer, q.pressure, p.state = 1, -30, 'frozen'
            mesh, data = flat(g)
            high = mesh.vertex_piece == 1
            data.positions[high, 2] -= front * .008
            if front < 0:
                data.triangles = data.triangles[:, ::-1].copy()
                data.metric = data.metric[:, ::-1].copy()
            sim = solver.backend().start(data, gravity=0)
            try:
                for step in range(180):
                    sim.step(STEP)
                    if step % 30 == 29:
                        clean(self, sim.positions(), data.triangles)
                end = sim.positions()
                np.testing.assert_array_equal(end[~high], data.positions[~high])
                self.assertGreater(((end[high, 2] - 1) * front).min(), .0003)
                self.assertLess(((end[high, 2] - 1) * front).mean(), .002)
            finally:
                sim.close()

    def test_higher_cloth_past_the_lower_edge_is_left_alone(self):
        # Like a shirt's chest above a waistband: behind its plane, but not over it.
        g, p = panel(.025)
        q = editing.add_rectangle(g, 'Above', (0, .1), (.12, .2))
        q.layer, p.state = 1, 'frozen'
        mesh, data = flat(g)
        data.positions[mesh.vertex_piece == 1] += (0, .11, -.05)  # 2 cm above the 8 cm panel
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(60):
                sim.step(STEP)
            np.testing.assert_allclose(sim.positions(), data.positions, atol=1e-9)
        finally:
            sim.close()

    @unittest.skipUnless((Path(__file__).resolve().parents[2] / 'build/main_clothfit.py').exists(),
                         'Build the local main reference described in native/LAYERS.md')
    def test_equal_layers_and_zero_pressure_are_bitwise_identical_to_main(self):
        result = measure_fit.unchanged(cylinder())
        self.assertTrue(result['bitwise_identical'])
        self.assertEqual(result['steps'], 600)

    def test_unresolvable_crossing_is_refused_before_a_drape_is_published(self):
        g, p = panel(.025)
        q = editing.add_rectangle(g, 'Crossed panel', (0, 0), (.12, .08))
        p.layer, q.layer = 1, 0
        mesh, data = flat(g)
        # A folded piece can cross itself independently of the other layer.
        own = mesh.vertex_piece == 0
        x = mesh.rest[own, 0]
        data.positions[own, 0] = .05 * np.sin(x * 100)
        data.positions[own, 2] = 1 + .02 * np.sin(x * 70)
        data.positions[~own, 0] += 1
        with self.assertRaisesRegex(solver.SolverError, 'Spread the layered pieces apart'):
            solver.backend().start(data, gravity=0)


class PressureSolverTest(unittest.TestCase):
    def test_frozen_pressure_is_ignored_and_equal_nonzero_layers_keep_the_original_path(self):
        g, p = panel()
        p.pressure, p.state = 500, 'frozen'
        mesh, frozen = flat(g)
        self.assertFalse(frozen.pressures)
        p.pressure, p.state, p.layer = 0, 'active', 7
        _, plain = flat(g)
        self.assertFalse(plain.layers)
        explicit = copy.deepcopy(plain)
        explicit.layers = [7] * len(explicit.triangles)
        explicit.pressures = [0.] * len(explicit.triangles)
        a, b = solver.backend().start(plain), solver.backend().start(explicit)
        try:
            for _ in range(120):
                a.step(STEP)
                b.step(STEP)
                np.testing.assert_array_equal(a.positions(), b.positions())
            clean(self, a.positions(), plain.triangles)
        finally:
            a.close()
            b.close()

    def test_sewn_cushion_height_matches_membrane_equilibrium(self):
        data, expected = cushion()
        sim = solver.backend().start(data, gravity=0)
        try:
            for step in range(1500):
                sim.step(STEP)
                if step % 100 == 99:
                    clean(self, sim.positions(), data.triangles)
            now = sim.positions()
            height = (now[4, 2] - now[9, 2]) / 2
            print('cushion half-height measured/analytic mm', height*1000, expected*1000, flush=True)
            self.assertAlmostEqual(height, expected, delta=expected*.015)
            self.assertTrue(sim.sewn())
        finally:
            sim.close()

    def test_equal_closed_pressure_has_no_translation_and_high_pressure_stays_finite(self):
        for pressure in (100, 100000):
            data, _ = cushion(pressure, locked=False)
            sim = solver.backend().start(data, gravity=0)
            try:
                start = sim.positions()
                for step in range(600):
                    sim.step(STEP)
                    if step % 60 == 59:
                        clean(self, sim.positions(), data.triangles)
                end = sim.positions()
                # Each welded corner and each center has four equal-area faces.
                weights = np.array([1]*5 + [0]*4 + [1], float)
                np.testing.assert_allclose(np.average(end-start, axis=0, weights=weights), 0, atol=2e-8)
                self.assertGreater(np.ptp(end[:, 2]), np.ptp(start[:, 2]) + .005)
                if pressure == 100000:
                    self.assertGreater(sim.stretch(), 1.15)
                    print('100000 Pa cushion maximum stretch', sim.stretch(), flush=True)
            finally:
                sim.close()

    def test_pressure_sign_pins_shrinkage_elastic_and_live_fit(self):
        for pressure in (-30, 30):
            g, p = panel(.02)
            p.pressure, p.shrink_warp = pressure, 2
            pins.add(g, p.id, (0, 0), radius=.015)
            elastic.set_edges(g, [p.outline[0].id], 98, .05)
            mesh, data = flat(g)
            self.assertEqual(set(data.pressures), {pressure})
            sim = solver.backend().start(data, gravity=0)
            try:
                for step in range(480):
                    sim.step(STEP)
                    if step % 60 == 59:
                        clean(self, sim.positions(), data.triangles)
                now = sim.positions()
                patch = data.pins[0].patch.vertices
                self.assertLess(np.max(np.linalg.norm(now[patch]-data.positions[patch], axis=1)), .006)
                self.assertGreater(np.mean(now[:, 2]-1)*np.sign(pressure), .002)
                self.assertAlmostEqual(sim.set_rest_scale(1.02), 1.02)
                for _ in range(120):
                    sim.step(STEP)
                clean(self, sim.positions(), data.triangles)
            finally:
                sim.close()

    def test_pressure_with_held_band_matches_fresh_live_fit(self):
        g, mesh, data, body = skirt(distance=.04, height=.12, ease=.05, flare=.05, gap=.001)
        for p in g.pieces:
            p.pressure = 5
        data, _ = solver.cloth_input(g, mesh, data.positions)
        test_fit.RestSizeTest.compare(self, g, mesh, data, 1.02, [body])
        sim = solver.backend().start(data, [body], gravity=0)
        try:
            for step in range(180):
                sim.step(STEP)
                if step % 30 == 29:
                    clean(self, sim.positions(), mesh.triangles, [body])
        finally:
            sim.close()

    def test_inflation_reaches_the_settling_check_at_the_expected_height(self):
        data, expected = cushion()
        runner = Runner(solver.backend(), data, gravity=0)
        deadline = time.monotonic() + 15
        try:
            while runner.state not in ('settled', 'failed') and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertEqual(runner.state, 'settled', runner.error)
            now = runner.take_positions()
            clean(self, now, data.triangles)
            self.assertAlmostEqual((now[4, 2]-now[9, 2])/2, expected, delta=.0001)
        finally:
            runner.stop()

    def test_unreasonable_pressure_is_refused_at_the_solver_boundary(self):
        for value in (100001, -100001, float('nan'), float('inf')):
            data, _ = cushion()
            data.pressures = [value] * len(data.triangles)
            with self.assertRaisesRegex(solver.SolverError, 'Pressure.*100000.*Pa'):
                solver.backend().start(data, gravity=0)
        for value in (True, .5, 1001, 2**40):
            data, _ = cushion()
            data.layers = [value] * len(data.triangles)
            with self.assertRaisesRegex(solver.SolverError, 'Layer.*whole number'):
                solver.backend().start(data, gravity=0)
