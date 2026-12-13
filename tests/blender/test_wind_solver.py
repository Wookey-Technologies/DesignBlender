# SPDX-License-Identifier: Apache-2.0
import unittest
from dataclasses import replace

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing, pins
from designblender.solver import outfit
from designblender.solver.point_holds import patch
from held_bands import cylinder
from samples import add_rectangle
from tangles import crossings
from test_moving_body import advance
from test_pin_solver import STEP

BREEZE = ((0., 3., 0.), 0., 0)


def panel(distance=.02, density=None, width=.2, height=.3, pinned=False):
    g = document.new_garment('Flag')
    g.particle_distance = distance
    if density:
        g.fabrics[0].density = density
    piece = add_rectangle(g, 'Flag', width, height)
    if pinned:
        for x in (.01, width - .01):
            pins.add(g, piece.id, (x, height - .01), hold='space')
    mesh = meshing.build(g, cdt)
    points = np.column_stack((mesh.rest[:, 0], np.zeros(len(mesh.rest)), mesh.rest[:, 1]))
    if pinned:
        points[:, 2] += 1
    data, _ = solver.cloth_input(g, mesh, points)
    return mesh, data


def blow(data, winds, steps, hold=None, gravity=-9.81, bodies=(), floor=None):
    if hold is not None:
        data.locked = hold
    sim = solver.backend().start(data, bodies, gravity=gravity, floor=floor)
    try:
        if winds is not None:
            sim.set_wind(winds)
        for _ in range(steps):
            sim.step(STEP)
        return sim.positions()
    finally:
        sim.close()


class WindTest(unittest.TestCase):
    def drape(self, mesh, data, breeze, hz=120, iterations=4):
        # Follow the same places on the pattern even when a row falls between particles.
        marks = [patch(mesh, mesh.pieces[0], (x, y), .01)
                 for y in np.linspace(0, .28, 8) for x in (.02, .1, .18)]
        samples = []
        sim = solver.backend().start(data, gravity=-9.81)
        try:
            sim.set_iterations(iterations)
            sim.set_wind([breeze])
            for step in range(1, 4 * hz + 1):
                sim.step(1 / hz)
                if step >= 2 * hz:
                    points = sim.positions()
                    samples.append([mark.center(points) for mark in marks])
        finally:
            sim.close()
        self.assertEqual(crossings(points, mesh.triangles), 0)
        return np.asarray(samples)

    def steady_breeze(self, distance, seed):
        mesh, data = panel(distance)
        if seed is not None:
            noise = np.random.default_rng(seed).uniform(-1e-7, 1e-7, data.positions.shape)
            data.positions = (data.positions + noise).astype(np.float32).astype(float)
        data.locked = mesh.rest[:, 1] > .3 - 1e-6
        samples = self.drape(mesh, data, BREEZE)
        mean = np.mean(samples, axis=0)
        self.assertGreater(mean[:3, 1].min(), .08)  # the free edge is well downwind
        self.assertGreater(samples[-1, 1, 1], .08)
        # Largest RMS distance of any mark from its mean position.
        flutter = np.linalg.norm(np.std(samples, axis=0), axis=1).max()
        self.assertLess(flutter, .01)
        return mean, flutter, samples[-1]

    def test_the_same_wind_gives_about_the_same_shape_at_two_particle_sizes(self):
        for seed in (None, 1, 2, 3):
            with self.subTest(seed=seed):
                fine, motion, end = self.steady_breeze(.01, seed)
                for distance in (.015, .02):
                    with self.subTest(distance=distance):
                        coarse, flutter, last = self.steady_breeze(distance, seed)
                        self.assertLess(np.linalg.norm(coarse - fine, axis=1).max(), .04)
                        self.assertLess(np.linalg.norm(last - end, axis=1).max(), .04)
                        self.assertLess(flutter, motion + .005)

    def test_two_space_pins_give_the_same_drape_across_step_rates_and_quality(self):
        breeze = ((0., 1.5, 0.), 0., 0)
        normal = self.drape(*panel(pinned=True), breeze)
        self.assertGreater(normal[-1, 1, 1], .1)
        for distance, hz, iterations in ((.02, 119, 4), (.022, 110, 3), (.018, 150, 5)):
            with self.subTest(hz=hz):
                other = self.drape(*panel(distance, pinned=True), breeze, hz, iterations)
                for a, b in ((normal.mean(0), other.mean(0)), (normal[-1], other[-1])):
                    self.assertLess(np.linalg.norm(a - b, axis=1).max(), .04)

    def test_free_cloth_reaches_the_floor_in_an_edge_on_wind(self):
        _, data = panel()
        data.positions[:, 2] += 1
        after = blow(data, [((3., 0., 0.), 0., 0)], 120, floor=0)
        self.assertGreaterEqual(after[:, 2].min(), 0)
        self.assertLess(after[:, 2].min(), .005)

    def test_moving_body_cannot_pull_free_cloth_upwind_without_contact(self):
        _, data = panel()
        data.positions += (-.1, -.24, 1.)
        body = cylinder()

        def drape(speed):
            sim = solver.backend().start_animation(data, [body], gravity=0)
            try:
                sim.set_wind([((-3., 0., 0.), 0., 0)])
                for frame in range(1, 7):
                    target = replace(body, positions=body.positions + (speed * frame / 24, 0, 0))
                    points = advance(sim, [target])
                    self.assertLess(points[:, 1].max(), body.positions[:, 1].min() - .1)
                self.assertEqual(sim.animation_refusals(), 0)
                return points - data.positions
            finally:
                sim.close()

        still = drape(0.)
        self.assertLess(still[:, 0].mean(), -.01)
        np.testing.assert_allclose(drape(.5), still, atol=.001)

    def test_distant_cloth_or_body_does_not_steer_a_free_panel(self):
        winds = [((2., 2., 0.), 0., 0)]
        body = cylinder()
        far = replace(body, positions=body.positions - (2., 0., 0.))
        reference = None
        for distance in (.02, .01):
            _, data = panel(distance)
            data.positions[:, 2] += 1
            other = replace(data, positions=data.positions + (1., 0., 0.))
            pair, _ = outfit.combine([('Free', data, False), ('Still', other, True)])
            for cloth, bodies in ((data, []), (pair, []), (data, [far])):
                after = blow(cloth, winds, 30, gravity=0, bodies=bodies)
                travel = (after[:len(data.positions)] - data.positions).mean(0)
                self.assertAlmostEqual(travel[0], travel[1], delta=.001)
                if reference is None:
                    reference = travel
                np.testing.assert_allclose(travel, reference, atol=.001)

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
