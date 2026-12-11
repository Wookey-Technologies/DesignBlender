# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing, tacks
from designblender.core.document import BodyPoint
from measure_held_bands import body_distances
from moving_body import cylinder
from samples import add_rectangle
from tangles import crossings
from test_moving_body import advance
from test_pin_solver import STEP
from test_solver import ellipsoid

NOWHERE = BodyPoint('mesh', (0, 1, 2), (1., 0., 0.), (0., 0., 0.))


def hanging(distance=.01, sheets=(0.,), width=.2, height=.3):
    """Upright sheets held along their top edges, at each Y."""
    garment = document.new_garment('Tacked')
    garment.particle_distance = distance
    pieces = [add_rectangle(garment, f'Sheet {i + 1}', width, height) for i in range(len(sheets))]
    return garment, pieces


def start(garment, sheets=(0.,), bodies=(), body_points=None, hold=True, **options):
    mesh = meshing.build(garment, cdt)
    positions = np.column_stack((mesh.rest[:, 0], np.asarray(sheets)[mesh.vertex_piece], mesh.rest[:, 1] + 1))
    data, warnings = solver.cloth_input(garment, mesh, positions, body_points=body_points)
    top = mesh.rest[:, 1] > mesh.rest[:, 1].max() - 1e-6
    if hold:
        data.locked = data.locked | top
    return mesh, data, warnings, solver.backend().start(data, list(bodies), **options)


def run(sim, mesh, steps, every=10):
    tangled = 0
    for step in range(steps):
        sim.step(STEP)
        if step % every == every - 1:
            tangled = max(tangled, crossings(sim.positions(), mesh.triangles))
    return tangled


def place(patch, points):
    return np.asarray(patch.weights) @ points[np.asarray(patch.triangle)]


class TackSolverTest(unittest.TestCase):
    def test_a_tight_body_tack_releases_when_wind_makes_the_thread_slack(self):
        g, (p,) = hanging(.025, width=.12, height=.12)
        tack = tacks.add(g, p.id, (.06, .06), body=NOWHERE, length=.1)
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest - .06, np.full(len(mesh.rest), 1.1)))
        body = ellipsoid((.2, .2, .2), (0, 0, 1.6), around=16, up=12)
        data, _ = solver.cloth_input(g, mesh, positions, body_points={tack.id: (0, 0, 1.4)})
        sim = solver.backend().start(data, [body], gravity=0)
        try:
            for _ in range(360):
                sim.step(STEP)
            before = place(data.tacks[0].a, sim.positions())
            self.assertLess(np.linalg.norm(before - (0, 0, 1.4)), .11)
            sim.set_wind([((0, 0, 3), 0, 0)])
            for _ in range(240):
                sim.step(STEP)
            after = place(data.tacks[0].a, sim.positions())
            self.assertGreater(after[2] - before[2], .06)
        finally:
            sim.close()

    def test_a_corner_folds_up_to_its_own_piece_and_holds_touching(self):
        for distance in (.02, .01):
            g, (p,) = hanging(distance)
            tacks.add(g, p.id, (.01, .01), p.id, (.1, .12))
            mesh, data, warnings, sim = start(g)
            self.assertEqual(warnings, [])
            try:
                tangled = run(sim, mesh, 360)
                points = sim.positions()
                tack = data.tacks[0]
                gap = np.linalg.norm(place(tack.a, points) - place(tack.b, points))
                self.assertEqual(tangled, 0)
                self.assertLess(gap, .006, distance)
                self.assertGreater(gap, .0005, distance)
            finally:
                sim.close()

    def test_two_pieces_close_smoothly_and_length_leaves_thread(self):
        for length in (0., .03):
            g, (a, b) = hanging(.015, (0., .1))
            tack = tacks.add(g, a.id, (.1, .02), b.id, (.1, .02), length=length)
            mesh, data, _, sim = start(g, (0., .1))
            try:
                hold, fastest, before = data.tacks[0], 0, data.positions
                for step in range(300):
                    sim.step(STEP)
                    now = sim.positions()
                    fastest = max(fastest, np.linalg.norm(now - before, axis=1).max() / STEP)
                    before = now
                gap = np.linalg.norm(place(hold.a, now) - place(hold.b, now))
                self.assertEqual(crossings(now, mesh.triangles), 0)
                self.assertLess(gap, length + .006)
                self.assertGreater(gap, .0005)
                self.assertLess(fastest, 2.5)
                self.assertEqual(tack.length, length)
            finally:
                sim.close()

    def test_both_ends_pull_equally_and_a_kept_still_piece_does_not_move(self):
        g, (a, b) = hanging(.015, (0., .04))
        tacks.add(g, a.id, (.1, .15), b.id, (.1, .15))
        mesh, data, _, sim = start(g, (0., .04), hold=False, gravity=0)
        try:
            sides = [mesh.vertex_piece == i for i in (0, 1)]
            run(sim, mesh, 60)
            moved = sim.positions() - data.positions
            for side, sign in zip(sides, (1, -1)):
                self.assertGreater(sign * moved[side, 1].max() if sign > 0 else -moved[side, 1].min(), .012)
            self.assertLess(abs(moved[:, 1].mean()), .0005)
        finally:
            sim.close()
        b.state = 'frozen'
        mesh, data, _, sim = start(g, (0., .04), hold=False, gravity=0)
        try:
            run(sim, mesh, 60)
            points = sim.positions()
            np.testing.assert_array_equal(points[sides[1]], data.positions[sides[1]])
            hold = data.tacks[0]
            self.assertLess(np.linalg.norm(place(hold.a, points) - place(hold.b, points)), .006)
        finally:
            sim.close()

    def test_a_tack_to_the_body_follows_it_and_stays_outside(self):
        body = cylinder()
        g, (p,) = hanging(.02, width=.3, height=.2)
        ids = [tacks.add(g, p.id, (x, .19), body=NOWHERE).id for x in (.06, .24)]
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest[:, 0] - .15, np.full(len(mesh.rest), -.17), mesh.rest[:, 1] + .8))
        places = {ids[0]: (-.06, -.105, .99), ids[1]: (.06, -.105, .99)}
        data, _ = solver.cloth_input(g, mesh, positions, body_points=places)
        sim = solver.backend().start(data, [body])
        try:
            self.assertEqual(run(sim, mesh, 360), 0)
            points = sim.positions()
            for hold in data.tacks:
                self.assertLess(np.linalg.norm(place(hold.a, points) - hold.target), .012)
            self.assertGreater(body_distances(body)(points).min(), 0)
        finally:
            sim.close()
        data.positions = points
        sim = solver.backend().start_animation(data, [body])
        try:
            for frame in range(1, 49):
                offset = np.array((.004, 0, .002)) * frame
                points = advance(sim, [solver.Body(body.positions + offset, body.triangles)])
            for hold in data.tacks:
                self.assertLess(np.linalg.norm(place(hold.a, points) - hold.target - offset), .015)
            self.assertEqual(crossings(points, mesh.triangles), 0)
            self.assertGreater(body_distances(body)(points - offset).min(), 0)
        finally:
            sim.close()

    def test_left_out_tacks_say_why_and_unplaced_body_tacks_do_nothing(self):
        g, (p,) = hanging(.02)
        tacks.add(g, p.id, (.1, .1), p.id, (.107, .1))
        tacks.add(g, p.id, (.1, .2), body=NOWHERE)
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        data, warnings = solver.cloth_input(g, mesh, positions)
        self.assertEqual(data.tacks, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn('too close', warnings[0])
        p.state = 'frozen'
        self.assertEqual(solver.cloth_input(g, mesh, positions)[1], [])


if __name__ == '__main__':
    unittest.main()
