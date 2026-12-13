# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing
from designblender.solver.point_holds import patch
from samples import add_rectangle
from tangles import crossings
from test_pin_solver import STEP

BREEZE = ((0., 3., 0.), 0., 0)


def panel(distance=.02, density=None, width=.2, height=.3):
    g = document.new_garment('Flag')
    g.particle_distance = distance
    if density:
        g.fabrics[0].density = density
    add_rectangle(g, 'Flag', width, height)
    mesh = meshing.build(g, cdt)
    data, _ = solver.cloth_input(g, mesh, np.column_stack((mesh.rest[:, 0], np.zeros(len(mesh.rest)), mesh.rest[:, 1])))
    return mesh, data


def blow(data, winds, steps, hold=None, gravity=-9.81):
    if hold is not None:
        data.locked = hold
    sim = solver.backend().start(data, gravity=gravity)
    try:
        if winds is not None:
            sim.set_wind(winds)
        for _ in range(steps):
            sim.step(STEP)
        return sim.positions()
    finally:
        sim.close()


class WindTest(unittest.TestCase):
    def steady_breeze(self, distance, seed):
        mesh, data = panel(distance)
        noise = np.random.default_rng(seed).uniform(-1e-7, 1e-7, data.positions.shape)
        data.positions = (data.positions + noise).astype(np.float32).astype(float)
        data.locked = mesh.rest[:, 1] > .3 - 1e-6
        # Follow the same places on the pattern even when a row falls between particles.
        marks = [patch(mesh, mesh.pieces[0], (x, y), .01)
                 for y in np.linspace(0, .28, 8) for x in (.02, .1, .18)]
        samples = []
        sim = solver.backend().start(data, gravity=-9.81)
        try:
            sim.set_wind([BREEZE])
            for step in range(1, 481):
                sim.step(STEP)
                if step >= 240:
                    points = sim.positions()
                    samples.append([mark.center(points) for mark in marks])
        finally:
            sim.close()
        self.assertEqual(crossings(points, mesh.triangles), 0)
        mean = np.mean(samples, axis=0)
        self.assertGreater(mean[:3, 1].min(), .08)  # the free edge is well downwind
        # Largest RMS distance of any mark from its mean position.
        flutter = np.linalg.norm(np.std(samples, axis=0), axis=1).max()
        self.assertLess(flutter, .01)
        return mean, flutter

    def test_the_same_wind_gives_about_the_same_shape_at_two_particle_sizes(self):
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                fine, motion = self.steady_breeze(.01, seed)
                for distance in (.015, .02):
                    with self.subTest(distance=distance):
                        coarse, flutter = self.steady_breeze(distance, seed)
                        self.assertLess(np.linalg.norm(coarse - fine, axis=1).max(), .04)
                        self.assertLess(flutter, motion + .005)

    def test_gusts_repeat_exactly_and_the_seed_changes_them(self):
        mesh, data = panel()
        hold = mesh.rest[:, 1] > .3 - 1e-6
        runs = [blow(data, [((0, 4, 0), 1, seed)], 90, hold) for seed in (3, 3, 4)]
        np.testing.assert_array_equal(runs[0], runs[1])
        self.assertGreater(np.abs(runs[0] - runs[2]).max(), .002)

    def test_no_wind_changes_nothing_at_all(self):
        mesh, data = panel()
        hold = mesh.rest[:, 1] > .3 - 1e-6
        still = blow(data, None, 60, hold)
        for winds in ([], [((0, 0, 0), 0, 0)], [((0, 0, 0), 1, 9)]):
            np.testing.assert_array_equal(still, blow(data, winds, 60, hold))

    def test_it_pushes_cloth_facing_it_and_slips_past_cloth_along_it(self):
        mesh, data = panel()
        facing = blow(data, [((0, 3, 0), 0, 0)], 30, gravity=0) - data.positions
        along = blow(data, [((3, 0, 0), 0, 0)], 30, gravity=0) - data.positions
        self.assertGreater(facing[:, 1].mean(), 8 * along[:, 0].mean())
        self.assertGreater(along[:, 0].mean(), 0)
        np.testing.assert_allclose(facing[:, [0, 2]].mean(axis=0), 0, atol=.003)

        # At an angle, the free panel travels with the air.
        oblique = blow(data, [((2, 2, 0), 0, 0)], 15, gravity=0) - data.positions
        self.assertGreater(oblique[:, 1].mean(), .01)
        self.assertAlmostEqual(oblique[:, 0].mean(), oblique[:, 1].mean(), delta=.001)

    def test_light_cloth_in_a_gale_reaches_its_speed_and_no_more(self):
        mesh, data = panel(density=.02)
        sim = solver.backend().start(data, gravity=0)
        try:
            sim.set_wind([((0, 30, 0), 0, 0)])
            before, fastest = data.positions, 0
            for _ in range(60):
                sim.step(STEP)
                now = sim.positions()
                fastest = max(fastest, (now - before)[:, 1].mean() / STEP)
                before = now
            self.assertGreater(fastest, 15)
            self.assertLessEqual(fastest, 30.5)
        finally:
            sim.close()

    def test_wind_wakes_settled_cloth_and_lets_it_hang_again(self):
        mesh, data = panel()
        data.locked = mesh.rest[:, 1] > .3 - 1e-6
        free = mesh.rest[:, 1] < 1e-6
        sim = solver.backend().start(data)
        try:
            def after(steps):
                for _ in range(steps):
                    sim.step(STEP)
                return sim.positions()[free, 1].mean()
            still = after(240)
            sim.set_wind([BREEZE])
            blown = after(240)
            self.assertGreater(blown - still, .05)
            sim.set_wind([])
            self.assertLess(after(600), blown / 2)
        finally:
            sim.close()

    def test_impossible_wind_is_refused(self):
        mesh, data = panel(.05)
        sim = solver.backend().start(data)
        try:
            for wind in (((0, 101, 0), 0, 0), ((0, 1, 0), 11, 0)):
                with self.assertRaisesRegex(solver.SolverError, '100 m/s or less'):
                    sim.set_wind([wind])
        finally:
            sim.close()


if __name__ == '__main__':
    unittest.main()
