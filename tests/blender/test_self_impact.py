# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender import solver
from designblender.solver import sansar_clothfit
from self_impact import STEP, impact, layers, meeting_folds
from tangles import crossings


@unittest.skipIf(sansar_clothfit.unavailable(), "solver library not built; run scripts/build_native.sh")
class SelfImpactTest(unittest.TestCase):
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
