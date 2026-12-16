# SPDX-License-Identifier: Apache-2.0
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from designblender.solver import Body, SolverError
from designblender.solver.runner import Runner


def wait(predicate):
    deadline = time.monotonic()+5
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError('Animation runner timed out')
        time.sleep(.001)


class Simulation:
    def __init__(self):
        self.positions_now = np.array(((0, 0, 0), (.1, 0, 0), (0, .1, 0)))
        self.steps, self.threads, self.seconds = 0, [], []
        self.entered, self.proceed = threading.Event(), threading.Event()
        self.proceed.set()
        self.closed = False

    def start_animation(self, *args):
        self.threads.append(threading.get_ident())
        return self

    def begin_frame(self, bodies, matrix, seconds):
        self.body = bodies[0].positions.copy() if bodies else None
        self.matrix = matrix
        return 4

    def animation_step(self, fraction, seconds):
        self.threads.append(threading.get_ident())
        self.entered.set()
        self.proceed.wait(5)
        self.steps += 1
        self.seconds.append(seconds)
        self.positions_now[:, 2] += .001

    def positions(self):
        return self.positions_now.copy()

    def animation_refusals(self):
        return 0

    def close(self):
        self.closed = True


class AnimationRunnerTest(unittest.TestCase):
    def data(self, sim):
        return SimpleNamespace(positions=sim.positions(), locked=np.zeros(3, bool),
                               rest=sim.positions()[:, :2], triangles=np.array(((0, 1, 2),)), seams=[])

    def test_animation_uses_forces_only_on_sewn_cloth(self):
        first = [((1., 0., 0.), 0., 5)]
        second = [((2., 0., 0.), 0., 5)]
        for sewn in (False, True):
            sim = Simulation()
            data = self.data(sim)
            data.seams = [(np.array([0]), np.array([1]))]
            gravity, winds = [], []

            def start(data, bodies, force, floor):
                gravity.append(force)
                return sim

            sim.start_animation = start
            sim.sewn = lambda: sewn
            sim.set_gravity = gravity.append
            sim.set_wind = winds.append
            runner = Runner(sim, data, animation=True, winds=first)
            try:
                runner.submit_frame(1, [], np.eye(4), 1/24, winds=second)
                wait(lambda: runner._completed_frame is not None or runner.state == 'failed')
                self.assertEqual(runner.error, '')
                self.assertEqual(sim.steps, 4)
                self.assertEqual(gravity, [0., -9.81] if sewn else [0.])
                if sewn:
                    self.assertEqual(len(winds), 5)
                    self.assertEqual((winds[0], winds[-1]), (first, second))
                else:
                    self.assertEqual(winds, [])
            finally:
                runner.stop()

    def test_wind_moves_smoothly_from_frame_to_frame_and_still_air_is_never_set(self):
        sim = Simulation()
        seen = []
        sim.set_wind = lambda winds: seen.append((sim.steps, winds))
        first, second = [((0., 0., 0.), 0., 5)], [((4., 0., 8.), 1., 5)]
        runner = Runner(sim, self.data(sim), animation=True, winds=first)
        try:
            for frame, seconds, winds in ((1, 0, first), (2, 1/24, second), (3, 1/24, second), (4, 1/24, [])):
                runner.submit_frame(frame, [], np.eye(4), seconds, winds=winds)
                wait(lambda: runner._completed_frame is not None)
                runner.take_frame()
        finally:
            runner.stop()
        self.assertEqual(seen[:6], [(0, first), *((k, [((k + 1., 0., 2. * (k + 1)), (k + 1) / 4, 5)]) for k in range(4)),
                                    (8, [])])
        self.assertTrue(all(winds == [] for _, winds in seen[5:]))
        calm = Simulation()
        runner = Runner(calm, self.data(calm), animation=True)  # it has no set_wind to call
        try:
            runner.submit_frame(1, [], np.eye(4), 1/24)
            wait(lambda: runner._completed_frame is not None)
            self.assertEqual(runner.error, '')
        finally:
            runner.stop()

    def test_pose_requests_are_copied_and_all_work_runs_off_the_calling_thread(self):
        sim = Simulation()
        sim.proceed.clear()
        data = self.data(sim)
        # A closed tetrahedron, away from the cloth.
        body = Body(np.array(((4, 4, 4), (5, 4, 4), (4, 5, 4), (4, 4, 5)), float),
                    np.array(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))))
        before = body.positions.copy()
        matrix = np.eye(4)
        transforms = np.array([np.eye(4)])
        cached = data.positions+(0, 0, .1)
        expected_cache = cached.copy()
        runner = Runner(sim, data, [body], animation=True)
        try:
            runner.submit_frame(8, [body], matrix, 1.25/60, transforms, cached)
            wait(sim.entered.is_set)
            body.positions[:] += 1
            matrix[0, 3] = 99
            transforms[0, 0, 3] = 99
            cached[:] = 99
            with self.assertRaises(SolverError):
                runner.submit_frame(9, [body], matrix, 1/60)
            sim.proceed.set()
            wait(lambda: runner._completed_frame is not None)
            frame, positions, report = runner.take_frame()
            self.assertEqual(frame, 8)
            self.assertEqual(report['inside'], 0)
            np.testing.assert_array_equal(sim.body, before)
            np.testing.assert_array_equal(sim.matrix, np.eye(4))
            np.testing.assert_array_equal(data.frame_after, [np.eye(4)])
            np.testing.assert_array_equal(data.cached_after, expected_cache)
            self.assertAlmostEqual(sum(sim.seconds), 1.25/60)
            self.assertEqual(runner.revision, 1)
            self.assertEqual(set(sim.threads), {runner._thread.ident})
            self.assertNotEqual(runner._thread.ident, threading.get_ident())
        finally:
            sim.proceed.set()
            runner.stop()
        self.assertTrue(sim.closed)

    def test_stop_discards_a_partial_frame_and_wakes_an_idle_worker(self):
        sim = Simulation()
        sim.proceed.clear()
        runner = Runner(sim, self.data(sim), animation=True)
        runner.submit_frame(2, [], np.eye(4), 1/24)
        wait(sim.entered.is_set)
        runner.stop(wait=False)
        sim.proceed.set()
        runner.stop()
        self.assertIsNone(runner.take_frame())
        self.assertEqual(runner.steps, 1)
        self.assertEqual(runner.state, 'stopped')
        with self.assertRaisesRegex(SolverError, 'stopped'):
            runner.submit_frame(3, [], np.eye(4), 1/24)
        idle = Runner(sim, self.data(sim), animation=True)
        idle.stop()
        self.assertFalse(idle.alive())

    def test_only_a_frame_with_inside_points_requests_bounded_relief(self):
        class Relief(Simulation):
            corrections = 0

            def relieve_frame(self):
                self.corrections += 1
                self.positions_now[:, 0] += 3
                return self.positions()

        sim = Relief()
        sim.positions_now += (.2, .2, .2)
        body = Body(np.array(((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)), float),
                    np.array(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))))
        runner = Runner(sim, self.data(sim), [body], animation=True)
        try:
            for frame in (1, 2):
                runner.submit_frame(frame, [body], np.eye(4), 1/24)
                wait(lambda: runner._completed_frame is not None or runner.state == 'failed')
                self.assertNotEqual(runner.state, 'failed', runner.error)
                _, points, report = runner.take_frame()
                self.assertEqual(report['inside'], 0)
                self.assertGreater(points[:, 0].min(), 3)
                self.assertEqual(sim.corrections, 1)
        finally:
            runner.stop()

    def test_changed_connectivity_is_refused_before_it_reaches_the_worker(self):
        sim = Simulation()
        before = Body(sim.positions(), np.array(((0, 1, 2),)))
        after = Body(before.positions.copy(), np.array(((0, 2, 1),)))
        runner = Runner(sim, self.data(sim), [before], animation=True)
        try:
            with self.assertRaisesRegex(SolverError, 'topology'):
                runner.submit_frame(2, [after], np.eye(4), 1/24)
            self.assertEqual(sim.steps, 0)
        finally:
            runner.stop()

    def test_invalid_relief_cannot_publish_a_completed_frame(self):
        sim = Simulation()
        sim.positions_now += (.2, .2, .2)
        sim.relieve_frame = lambda: np.full((3, 3), np.nan)
        body = Body(np.array(((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)), float),
                    np.array(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))))
        runner = Runner(sim, self.data(sim), [body], animation=True)
        try:
            runner.submit_frame(2, [body], np.eye(4), 1/24)
            wait(lambda: runner.state == 'failed')
            self.assertIn('invalid coordinates', runner.error)
            self.assertIsNone(runner.take_frame())
        finally:
            runner.stop()
