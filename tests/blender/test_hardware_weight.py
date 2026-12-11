# SPDX-License-Identifier: Apache-2.0
import unittest
from dataclasses import replace

import numpy as np

from designblender import solver
from designblender.core import pins
from designblender.solver.point_holds import pin_holds
from hardware_samples import measure, scene


class WeightedClothTest(unittest.TestCase):
    def test_studs_and_buckles_on_chiffon_static_and_animated_body_and_layers(self):
        for spacing in (.01, .02, .04):
            for grams in (.1, 10, 2000):
                for animated in (False, True):
                    with self.subTest(spacing=spacing, grams=grams, animated=animated):
                        result = measure(spacing, grams, animated)
                        print(result, flush=True)
                        self.assertGreater(result['used_g'], 0)
                        if grams == .1:
                            self.assertAlmostEqual(result['used_g'], grams)
                        if result['used_g'] < grams*(1-1e-12):
                            self.assertTrue(result['warnings'])
                        self.assertGreater(result['clearance_mm'], 0)
                        self.assertEqual(result['crossings'], 0)
                        self.assertLess(result['largest_step_mm'], 30)

    def test_pins_frozen_fit_and_drag_keep_weighted_cloth_supported(self):
        g, mesh, data, body, _ = scene(.02, 10)
        p = g.pieces[1]
        pins.add(g, p.id, (.08, .03), radius=.025)
        held, _ = pin_holds(g, mesh, data.positions)
        data = replace(data, pins=held, locked=mesh.vertex_piece==0)
        sim = solver.backend().start(data, [body])
        try:
            before = sim.positions()
            for _ in range(30):
                sim.step(1/120)
            targets = sim.positions()[held[0].patch.vertices].copy()
            np.testing.assert_allclose(targets, held[0].target+held[0].offsets, atol=.002)
            scale = sim.set_rest_scale(.98)
            self.assertLessEqual(scale, 1)
            grab = np.flatnonzero((mesh.vertex_piece==1) & (mesh.rest[:, 1]>.20))
            sim.grab(grab, sim.positions()[grab]+(0,0,.015))
            for _ in range(30):
                sim.step(1/120)
            sim.release()
            self.assertTrue(np.isfinite(sim.positions()).all())
            np.testing.assert_array_equal(sim.positions()[data.locked], before[data.locked])
            self.assertGreater(sim.positions()[grab, 2].mean(), before[grab, 2].mean()-.01)
        finally:
            sim.close()

    def test_optional_mass_shape_and_values_are_checked(self):
        _, _, data, _, _ = scene(.04, .1, layered=False)
        for masses in ([1], np.full(len(data.positions), -1.), np.full(len(data.positions), np.inf)):
            with self.subTest(masses=np.shape(masses)), self.assertRaises((solver.SolverError, ValueError)):
                solver.backend().start(replace(data, point_masses=masses))
