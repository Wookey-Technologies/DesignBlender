# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender import solver
from designblender.solver import sansar_clothfit
from self_impact import STEP, bystander, hand_drag, impact, layers, meeting_folds, sewing
from tangles import crossings


@unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built; run scripts/build_native.sh")
class SelfImpactTest(unittest.TestCase):
    def assert_free_fall(self, history):
        speed = fallen = 0.
        falls = []
        for _ in history:
            speed = speed * .985 + 9.81 * STEP
            fallen += speed * STEP
            falls.append(fallen)
        expected = np.broadcast_to(np.asarray(falls)[:, None] - falls[0], history.shape[:2])
        np.testing.assert_allclose(history[0, :, 2] - history[:, :, 2], expected, rtol=0, atol=1e-9)

    def test_distant_cloth_keeps_falling_during_an_impact(self):
        for distance in (.005, .01):
            for frozen in (True, False):
                with self.subTest(distance=distance, frozen=frozen):
                    clear, _ = bystander(distance, frozen, contact=False)
                    self.assert_free_fall(clear)
                    hit, tangled = bystander(distance, frozen)
                    np.testing.assert_allclose(hit, clear, rtol=0, atol=.0001)
                    self.assertEqual(tangled, 0)

    def test_far_edge_of_a_connected_sheet_keeps_falling(self):
        for distance in (.005, .01):
            with self.subTest(distance=distance):
                clear, _ = bystander(distance, connected=True, contact=False, steps=40)
                self.assert_free_fall(clear)
                hit, tangled = bystander(distance, connected=True, steps=40)
                np.testing.assert_allclose(hit, clear, rtol=0, atol=.0001)
                self.assertEqual(tangled, 0)

    def test_connected_sheet_keeps_clear_while_bending_after_impact(self):
        _, tangled = bystander(.005, connected=True)
        self.assertEqual(tangled, 0)

    def test_released_curved_cloth_falls_freely(self):
        from designblender.blender.delaunay import cdt
        from designblender.core import meshing
        from designblender.core.document import new_garment
        from samples import add_rectangle

        garment = new_garment("Release a hand patch")
        garment.particle_distance = .01
        add_rectangle(garment, "Sheet", .1, .1)
        mesh = meshing.build(garment, cdt)
        start = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
        data, _ = solver.cloth_input(garment, mesh, start)
        held = np.flatnonzero(np.linalg.norm(mesh.rest - (.05, .05), axis=1) <= .02)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(120):
                sim.step(STEP)
            sim.grab(held, start[held] + (0, 0, .06))
            for _ in range(123):
                sim.step(STEP)
            self.assertGreater(sim.positions()[held, 2].min(), 1.04)
            sim.release()
            sim.set_gravity(-9.81)
            for _ in range(60):
                sim.step(STEP)
            end = sim.positions()
            self.assertLess(end[held, 2].max(), .2)
            self.assertEqual(crossings(end, data.triangles), 0)
        finally:
            sim.close()

    def assert_clear(self, result):
        self.assertEqual(result["crossings"], 0, result)
        self.assertFalse(result["passed"], result)
        self.assertGreater(result["peak_m_s"], 0.1, result)
        self.assertLess(result["closest_m"], 0.005, result)

    def test_fall_onto_frozen_cloth(self):
        for distance in (0.02, 0.015, 0.01, 0.005):
            for body in (False, True):
                with self.subTest(distance=distance, body=body):
                    self.assert_clear(impact(distance, 0.4, body=body))

    def test_short_fine_cloth_drop(self):
        self.assert_clear(impact(0.005, 0.01))

    def test_swept_checks_let_skirt_seams_close_without_delay(self):
        steps = sewing()["steps"]
        self.assertIsNotNone(steps)
        self.assertEqual(steps, 181)

    def test_fall_onto_free_cloth(self):
        for distance in (0.02, 0.005):
            for body in (False, True):
                with self.subTest(distance=distance, body=body):
                    self.assert_clear(impact(distance, 0.4, frozen=False, body=body))
        self.assert_clear(impact(0.005, 0.05, frozen=False))
        self.assert_clear(impact(0.005, 0.8, frozen=False))

    def test_folded_layer_lands_without_tangling(self):
        for distance in (0.02, 0.005):
            with self.subTest(distance=distance):
                self.assert_clear(impact(distance, 0.2, folded=True))

    def test_fast_grab_cannot_pull_cloth_through_a_layer(self):
        for distance, speed in ((0.02, 2), (0.01, 1), (0.005, 0.5), (0.01, 10)):
            with self.subTest(distance=distance, target_m_s=speed):
                self.assert_clear(impact(distance, 0.08, drag=speed))
        for distance, speed in ((0.02, 5), (0.015, 10), (0.01, 5), (0.005, 2)):
            with self.subTest(distance=distance, hand_patch=True):
                self.assert_clear(impact(distance, 0.08, drag=speed, patch=True))

    def test_fast_grab_keeps_moving_until_contact(self):
        result = impact(0.01, 0.4, drag=2)
        self.assert_clear(result)
        self.assertGreater(result["peak_m_s"], 1.5, result)

    def test_hand_patch_follows_and_reaches_a_stopped_target_away_from_contact(self):
        for body in (False, True):
            for speed in (.5, 1, 10):
                with self.subTest(body=body, speed=speed):
                    result = hand_drag(speed, body)
                    self.assertGreater(result["peak_m_s"], min(speed * .9, 1), result)
                    if speed <= 1:
                        self.assertLess(result["stop_error_m"], .08, result)
                    self.assertLess(result["final_error_m"], .004, result)

    def test_fast_hand_patch_reaches_the_layer_without_crossing_or_stalling(self):
        for speed in (.5, 1, 5, 10):
            with self.subTest(speed=speed):
                self.assert_clear(impact(.005, .08, drag=speed, patch=True))

    def test_different_fabrics_and_spacings_collide(self):
        for spacing in ((.005, .02), (.02, .005)):
            for frozen in (False, True):
                for body in (False, True):
                    with self.subTest(spacing=spacing, frozen=frozen, body=body):
                        self.assert_clear(impact(spacing, .4, frozen=frozen, body=body, mixed=True))

    def test_release_regrab_and_restart_with_a_changed_body(self):
        from blender.test_solver import ellipsoid

        _, data, upper = layers(.01, .4)
        held = np.flatnonzero(upper)
        sim = solver.backend().start(data, gravity=0)
        try:
            for target in (.36, .44):
                sim.grab(held, data.positions[held] + (0, 0, target - .4))
                for _ in range(90):
                    sim.step(STEP)
                np.testing.assert_allclose(sim.positions()[upper, 2], target, atol=.001)
                sim.release()
            sim.set_gravity(-9.81)
            before = sim.positions()
            for _ in range(30):
                sim.step(STEP)
            self.assertLess(sim.positions()[upper, 2].max(), before[upper, 2].min() - .15)
        finally:
            sim.close()
        # A reset creates a new solver. A moved body must get fresh bounds too.
        radii, center = np.full(3, .1), np.array([0, 0, .2])
        body = ellipsoid(radii, center, around=24, up=16)
        for bodies in ([], [body], []):
            sim = solver.backend().start(data, bodies)
            try:
                np.testing.assert_allclose(sim.positions(), data.positions, atol=1e-9)
                for _ in range(90):
                    sim.step(STEP)
                end = sim.positions()
                np.testing.assert_allclose(end[~upper], data.positions[~upper], atol=1e-9)
                if bodies:
                    self.assertGreater(end[upper, 2].min(), .25)
                    self.assertGreater(np.linalg.norm((end[upper] - center) / radii, axis=1).min(), 1)
                else:
                    self.assertLess(end[upper, 2].max(), .005)
            finally:
                sim.close()

    def test_two_falling_folds_meet(self):
        for distance in (0.02, 0.01, 0.005):
            with self.subTest(distance=distance):
                result = meeting_folds(distance)
                self.assertEqual(result["crossings"], 0, result)
                self.assertGreater(result["peak_m_s"], 0.2, result)
                self.assertLess(result["final_height_m"], 0.07, result)

    def test_exact_free_fall(self):
        speed = fallen = 0.0
        for _ in range(60):
            speed = speed * 0.985 + 9.81 * STEP
            fallen += speed * STEP
        for distance in (0.02, 0.01, 0.004):
            with self.subTest(distance=distance):
                _, data, _ = layers(distance)
                data.locked[:] = False
                # Spread both pieces apart so this is a pure translation.
                data.positions[data.rest[:, 0] > 1, 0] += 1
                sim = solver.backend().start(data)
                try:
                    for _ in range(60):
                        sim.step(STEP)
                    np.testing.assert_allclose(data.positions[:, 2] - sim.positions()[:, 2], fallen, atol=1e-9)
                    self.assertEqual(crossings(sim.positions(), data.triangles), 0)
                finally:
                    sim.close()
