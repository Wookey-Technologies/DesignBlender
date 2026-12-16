# SPDX-License-Identifier: Apache-2.0
import time
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix

from designblender.core import checks, meshing, seam_clearance
from designblender.core.document import new_garment
from designblender.blender.delaunay import cdt
from designblender.solver import sansar_clothfit, settle
from core.test_seam_clearance import crossed_fold
from samples import add_rectangle

from designblender import solver
from designblender.blender import body
from designblender.solver.runner import Runner


DATA = SimpleNamespace(locked=np.zeros(3, bool), triangles=np.array([[0, 1, 2]]),
                       rest=np.array([[0, 0], [.02, 0], [0, .02]]))


class FakeSimulation:
    """Lifts a triangle 1 cm a step for 20 steps, and records gravity changes."""

    def __init__(self, fail_at=None):
        self.gravity, self.count, self.fail_at, self.closed = [], 0, fail_at, False
        self.grabs, self.releases, self.threads = [], 0, []
        self.fits = []
        self.pins = []

    def start(self, *arguments):
        return self

    def step(self, seconds):
        self.count += 1
        time.sleep(0.0005)
        if self.count == self.fail_at:
            raise solver.SolverError("it broke")

    def positions(self):
        return np.full((3, 3), 0.01 * min(self.count, 20))

    def sewn(self):
        return True

    def set_gravity(self, gravity):
        self.gravity.append(gravity)

    def grab(self, vertices, targets):
        self.grabs.append((vertices, targets))
        self.threads.append(threading.get_ident())

    def release(self):
        self.releases += 1
        self.threads.append(threading.get_ident())

    def set_rest_scale(self, scale):
        self.fits.append(scale)
        self.threads.append(threading.get_ident())
        return scale

    def set_pins(self, pins):
        self.pins.append(pins)
        self.threads.append(threading.get_ident())

    def close(self):
        self.closed = True


def wait(condition):
    end = time.monotonic() + 10
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.001)


class SewFirstTest(unittest.TestCase):
    def trace(self, joined, *, gravity=-9.81, winds=(), edit=None, steps=200, data=None):
        """Run still cloth for exactly this many steps, with a known join step."""
        if data is None:
            data = SimpleNamespace(**vars(DATA), seams=[(np.array([0, 1]), np.array([1, 2]))],
                                   seam_info=[], layers=[], working_unit=lambda: 1.)
        sim = FakeSimulation()
        ready = threading.Event()
        trace = []

        def start(data, bodies, gravity, floor):
            sim.gravity.append(gravity)
            sim.wind = []
            ready.wait()
            return sim

        def step(seconds):
            trace.append((sim.gravity[-1], sim.wind, runner.sewing, runner.state))
            if edit:
                edit(runner, len(trace))
            if len(trace) == steps:
                runner.stop(wait=False)

        sim.start, sim.step = start, step
        positions = getattr(data, 'positions', np.zeros((len(data.locked), 3)))
        sim.positions = lambda: positions
        sim.sewn = lambda: len(trace) >= joined
        sim.set_wind = lambda wind: setattr(sim, 'wind', wind)
        runner = Runner(sim, data, gravity=gravity, winds=winds)
        ready.set()
        runner._thread.join()
        self.assertEqual(runner.error, '')
        self.assertEqual(len(trace), steps)
        return trace, sim

    def test_late_join_needs_a_whole_rest_window_at_full_weight(self):
        trace, _ = self.trace(180, steps=320)
        gravity, _, sewing, state = zip(*trace)
        self.assertEqual(sewing, (True,) * 180 + (False,) * 140)
        self.assertEqual(gravity[:180], (0.,) * 180)
        self.assertTrue(-9.81 < gravity[180] < 0)
        full = gravity.index(-9.81)
        self.assertTrue(all(a > b for a, b in zip(gravity[180:full], gravity[181:])))
        self.assertGreaterEqual(state.index('settled'), full + 60)

    def test_latest_wind_waits_even_with_gravity_off_and_controls_stay_live(self):
        first, second = [((1., 0., 0.), 0, 1)], [((0., 2., 0.), 0, 2)]

        def edit(runner, step):
            if step == 5:
                runner.set_gravity(0.)
                runner.set_wind(second)
                runner.set_fit(.99)
                runner.grab([0], [[0., 0., .1]])
                runner.set_pins(['pin'])
            if step == 20:
                runner.release()
            if step == 100:
                runner.set_gravity(-9.81)
                runner.set_wind([])
        trace, sim = self.trace(80, winds=first, edit=edit)
        gravity, wind, _, _ = zip(*trace)
        self.assertEqual(gravity, (0.,) * 100 + (-9.81,) * 100)
        self.assertEqual(wind, ([],) * 80 + (second,) * 20 + ([],) * 100)
        self.assertEqual(sim.pins, [['pin']])
        self.assertEqual(len(sim.grabs), 1)
        self.assertEqual(sim.fits[-1], .99)

    def test_only_fixed_seams_do_not_delay_free_cloth(self):
        data = SimpleNamespace(locked=np.arange(6) < 3, triangles=np.array([[0, 1, 2], [3, 4, 5]]),
                               rest=np.tile(DATA.rest, (2, 1)), seams=[(np.array([0, 1]), np.array([1, 2]))])
        trace, _ = self.trace(2000, data=data, steps=1)
        self.assertEqual(trace[0], (-9.81, [], False, 'running'))

    def test_fixed_open_seam_beside_a_closed_or_open_moving_seam(self):
        data = SimpleNamespace(locked=np.arange(6) < 3, triangles=np.array([[0, 1, 2], [3, 4, 5]]),
                               rest=np.tile(DATA.rest, (2, 1)), positions=np.zeros((6, 3)),
                               seams=[(np.array([i]), np.array([i+1])) for i in (0, 3)],
                               seam_info=[], layers=[], working_unit=lambda: 1.)
        data.positions[0, 0] = .042
        wind = [((1., 0., 0.), 0, 1)]
        trace, _ = self.trace(2000, winds=wind, data=data, steps=1)
        self.assertEqual(trace[0], (-9.81, wind, False, 'running'))
        data.positions[3, 0] = .001
        trace, _ = self.trace(2000, winds=wind, data=data, steps=1)
        self.assertEqual(trace[0], (0., [], True, 'running'))

        def join(runner, step):
            if step == 20:
                data.positions[3, 0] = 0.
        trace, _ = self.trace(2000, winds=wind, data=data, steps=160, edit=join)
        self.assertTrue(all(row[:3] == (0., [], True) for row in trace[:20]))
        self.assertLess(trace[20][0], 0.)
        self.assertEqual(trace[-1], (-9.81, wind, False, 'running'))

    def test_already_joined_and_interrupted_gravity_ramp(self):
        wind = [((0., 1., 0.), 0, 1)]
        trace, _ = self.trace(0, winds=wind, steps=1)
        self.assertEqual(trace[0], (-9.81, wind, False, 'running'))

        def edit(runner, step):
            if step == 2:
                runner.set_gravity(-9.81)
            if step == 11:
                runner.set_gravity(0.)
        trace, _ = self.trace(10, gravity=0., edit=edit)
        gravity, _, _, _ = zip(*trace)
        self.assertEqual(gravity[:10], (0.,) * 10)
        self.assertLess(gravity[10], 0.)
        self.assertEqual(set(gravity[11:]), {0.})

    def test_unfinished_sewing_holds_back_both_forces_and_cannot_settle(self):
        wind = [((0., 1., 0.), 0, 1)]
        trace, _ = self.trace(2000, winds=wind, steps=1500)
        self.assertTrue(all(row == (0., [], True, 'running') for row in trace))

    def test_grab_past_the_cutoff_gives_the_seam_a_fresh_wait_on_release(self):
        def edit(runner, step):
            if step == 500:
                runner.grab([0], [[0., 0., 0.]])
            if step == 801:
                runner.release()
        wind = [((1., 0., 0.), 0, 1)]
        trace, _ = self.trace(1000, winds=wind, edit=edit, steps=1100)
        self.assertTrue(all(row[:3] == (0., [], True) for row in trace[:1000]))
        self.assertEqual(trace[-1][:3], (-9.81, wind, False))

    def test_grabbing_during_a_late_join_keeps_weight_and_wind_off_until_sewn(self):
        def edit(runner, step):
            if step == 700:
                runner.grab([0], [[0., 0., .03]])
            if step == 810:
                runner.release()
        wind = [((1., 0., 0.), 0, 1)]
        trace, _ = self.trace(900, winds=wind, edit=edit, steps=1000)
        self.assertTrue(all(row[:3] == (0., [], True) for row in trace[:900]))
        self.assertEqual(trace[-1][:3], (-9.81, wind, False))

    def test_slow_wide_seam_stays_weightless_even_after_release_at_any_scale(self):
        for unit in (1., 1/128):
            data = SimpleNamespace(**vars(DATA), seams=[(np.array([0]), np.array([1]))],
                                   positions=np.zeros((3, 3)), seam_info=[], layers=[], working_unit=lambda: unit)
            data.positions[0, 0] = .025 * unit
            def edit(runner, step):
                if step == 50:
                    runner.grab([0], data.positions[:1])
                if step == 800:
                    runner.release()
            trace, _ = self.trace(2000, data=data, edit=edit, steps=1500, winds=[((1., 0., 0.), 0, 1)])
            self.assertTrue(all(row[:3] == (0., [], True) for row in trace))

    def test_gravity_edit_during_sewing_resets_solver_progress_and_wait(self):
        def edit(runner, step):
            if step == 500:
                runner.set_gravity(0.)
        trace, sim = self.trace(2000, edit=edit, steps=1100)
        self.assertEqual(sim.gravity, [0., 0.])  # start and a fresh solver observation
        self.assertTrue(all(row[2] for row in trace))

    def test_coming_within_welding_distance_alone_never_starts_the_drop(self):
        for unit in (1., 1/128):
            data = SimpleNamespace(**vars(DATA), seams=[(np.array([0]), np.array([1]))],
                                   positions=np.zeros((3, 3)), seam_info=[], layers=[], working_unit=lambda: unit)
            data.positions[0, 0] = .0051 * unit

            def narrow(runner, step):
                if step == 630:
                    data.positions[0, 0] = .0049 * unit
                if step == 700:
                    data.positions[0, 0] = 0.

            trace, _ = self.trace(700, data=data, edit=narrow, steps=800)
            self.assertTrue(all(row[:3] == (0., [], True) for row in trace[:700]))
            self.assertTrue(-9.81 < trace[700][0] < 0.)
            self.assertEqual(trace[-1], (-9.81, [], False, 'running'))

    def pinned_seam(self, stiffness):
        """Opposing grips hold a gap. A small scrap limits ordinary steps."""
        from designblender.solver.point_holds import Patch, PinHold
        rest = np.array([[0, 0], [.06, 0], [0, .06], [.06, .06],
                         [.16, 0], [.22, 0], [.16, .06], [.22, .06],
                         [.4, 0], [.406, 0], [.4, .006]])
        points = np.column_stack((rest, np.ones(len(rest))))
        points[4:8, 0] -= .08
        faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6], [8, 9, 10]])
        a, b = np.array([1, 3]), np.array([4, 6])
        ids = np.r_[a, b]
        patch = Patch(ids, np.full(4, stiffness), faces[0], np.array([0, 1, 0]))
        pin = PinHold('pin', patch, points[1], points[ids] - points[1], False)
        return solver.ClothInput(points, rest, faces, rest[faces], np.zeros(len(rest), bool),
                                 [(a, b)], new_garment('Grip').fabrics, np.zeros(len(faces), int), pins=[pin])

    def run_pinned_seam(self, stiffness):
        data = self.pinned_seam(stiffness)
        a, b = data.seams[0]
        loads, gaps = [], []
        ready = threading.Event()

        def start(data, bodies, gravity, floor):
            sim = solver.backend().start(data, bodies, gravity, floor)
            step = sim.step
            loads.append((gravity, sim.sewn()))
            ready.wait()

            def observe(dt):
                step(dt)
                x = sim.positions()
                gaps.append(np.linalg.norm(x[a] - x[b], axis=1).max())
                if len(gaps) == 800:
                    runner.stop(wait=False)

            def record(setter):
                def apply(value):
                    loads.append((value, sim.sewn()))
                    setter(value)
                return apply

            sim.step = observe
            sim.set_gravity = record(sim.set_gravity)
            sim.set_wind = record(sim.set_wind)
            return sim

        wind = [((1., 0., 0.), 0, 1)]
        runner = Runner(SimpleNamespace(start=start), data, winds=wind)
        ready.set()
        runner._thread.join()
        self.assertEqual([row for row in loads if not row[1]], [(0., False)])
        return runner, gaps, loads

    def mixed_seams(self, spacing, gap=.020, frozen_gap=.004):
        from designblender.core.document import Seam, Span
        g = new_garment('Mixed seams')
        g.particle_distance = spacing
        for state in ('active', 'frozen'):
            left, right = [add_rectangle(g, name, .06, .06) for name in ('Left', 'Right')]
            left.state = right.state = state
            g.seams.append(Seam(g.new_id('seam'), [Span(left.outline[1].id)],
                                [Span(right.outline[3].id, 1., 0.)]))
        mesh = meshing.build(g, cdt)
        points = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        points[:, 0] += np.array([0., .06 + gap, .3, .36 + frozen_gap])[mesh.vertex_piece]
        return solver.cloth_input(g, mesh, points)[0]

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_retry_cannot_move_two_frozen_edges_to_close_their_gap(self):
        data = self.mixed_seams(.014)
        sim = solver.backend().start(data, gravity=0.)
        try:
            for _ in range(600):
                sim.step(1/120)
            self.assertFalse(sim.sewn())
            with self.assertRaisesRegex(solver.SolverError, 'sewing stopped closing.*frozen edges.*Simulate again'):
                for _ in range(120):
                    sim.step(1/120)
            self.assertFalse(sim.sewn())
            np.testing.assert_array_equal(sim.positions()[data.locked], data.positions[data.locked])
        finally:
            sim.close()

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_ordinary_weld_cannot_publish_moved_frozen_edges(self):
        data = self.mixed_seams(.04)
        sim = solver.backend().start(data, gravity=0.)
        self.addCleanup(sim.close)
        with self.assertRaisesRegex(solver.SolverError, 'move frozen cloth'):
            for _ in range(300):
                sim.step(1/120)
                np.testing.assert_array_equal(sim.positions()[data.locked], data.positions[data.locked])

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_initial_weld_refuses_conflicting_frozen_targets(self):
        data = self.mixed_seams(.04, gap=.004)
        for start in (solver.backend().start, solver.backend().start_animation):
            with self.assertRaisesRegex(solver.SolverError, 'move frozen cloth'):
                start(data, gravity=0.).close()

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_clamped_end_stays_open_while_the_free_span_joins(self):
        data = self.mixed_seams(.014, gap=.004)
        a, b = data.seams[1]
        for end in (0, -1):
            data.locked[:] = False
            data.locked[[a[end], b[end]]] = True
            sim = solver.backend().start(data, gravity=0.)
            try:
                sim.step(1/120)
                self.assertFalse(sim.sewn())
                points = sim.positions()
                np.testing.assert_array_equal(points[data.locked], data.positions[data.locked])
                free = ~data.locked[a]
                np.testing.assert_array_equal(points[a[free]], points[b[free]])
            finally:
                sim.close()

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_weld_preserves_frozen_coordinates_despite_storage_roundoff(self):
        data = self.mixed_seams(.04, gap=.004, frozen_gap=9e-9)
        sim = solver.backend().start(data, gravity=0.)
        self.addCleanup(sim.close)
        self.assertTrue(sim.sewn())
        np.testing.assert_array_equal(sim.positions()[data.locked], data.positions[data.locked])
        sim.step(1/120)
        np.testing.assert_array_equal(sim.positions()[data.locked], data.positions[data.locked])

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_grab_queued_during_the_retry_sample_cancels_the_weld(self):
        data = self.pinned_seam(7e7)
        sampled, proceed = threading.Event(), threading.Event()
        joins, loads = [], []

        def start(*args):
            sim = solver.backend().start(*args)
            progress = sim._sewing
            measure = progress.measure.measure
            step = sim.step

            def sample(points):
                gaps = measure(points)
                if progress.seconds >= 5 - 1e-8 and not sampled.is_set():
                    sampled.set()
                    proceed.wait()
                return gaps

            def advance(dt):
                step(dt)
                joins.append(sim.sewn())
                if len(joins) == 610:
                    runner.release()
                if len(joins) == 1220:
                    runner.stop(wait=False)

            def record(setter):
                def apply(value):
                    loads.append((len(joins), value))
                    setter(value)
                return apply

            progress.measure.measure = sample
            sim.step = advance
            sim.set_gravity = record(sim.set_gravity)
            sim.set_wind = record(sim.set_wind)
            return sim

        wind = [((1., 0., 0.), 0., 1)]
        runner = Runner(SimpleNamespace(start=start), data, winds=wind)
        try:
            wait(lambda: sampled.is_set() or not runner.alive())
            self.assertTrue(sampled.is_set(), runner.error)
            runner.grab([1], runner.take_positions()[[1]])
            proceed.set()
            runner._thread.join()
            self.assertEqual(runner.error, '')
            self.assertEqual(joins, [False] * 1210 + [True] * 10)
            self.assertEqual(loads[:2], [(1211, -9.81 / 60), (1211, wind)])
        finally:
            proceed.set()
            runner.stop()

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_motion_includes_the_last_move_of_a_delayed_weld(self):
        sim = solver.backend().start(self.pinned_seam(7e7), gravity=0.)
        try:
            for _ in range(600):
                sim.step(1/120)
            self.assertFalse(sim.sewn())
            before = sim.positions()
            sim.step(1/120)
            self.assertTrue(sim.sewn())
            moved = np.linalg.norm(sim.positions() - before, axis=1).max()
            self.assertGreater(moved, .001)
            self.assertAlmostEqual(sim.motion(), moved, places=9)
        finally:
            sim.close()

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_stalled_join_welds_before_gravity_or_wind(self):
        runner, gaps, loads = self.run_pinned_seam(7e7)
        self.assertEqual(runner.error, '')
        self.assertTrue(.003 < gaps[599] < .005)
        self.assertEqual(gaps[600:], [0.] * 200)
        self.assertIn((-9.81, True), loads)
        self.assertIn(([((1., 0., 0.), 0, 1)], True), loads)

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_stalled_wide_join_stops_without_gravity_or_wind(self):
        runner, gaps, loads = self.run_pinned_seam(1e8)
        self.assertGreater(gaps[-1], .005)
        self.assertIn(f'sewing stopped closing at {gaps[-1] * 1000:.2f} mm', runner.error)
        self.assertEqual(loads, [(0., False)])

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_free_gather_cannot_settle_above_the_floor(self):
        from test_band_zipper import strips
        for spacing in (.018, .020):
            with self.subTest(spacing=spacing):
                g = strips([120], [168], spacing=spacing)
                g.seams[-1].zipper = None
                mesh = meshing.build(g, cdt)
                x = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
                x[:, 0] += np.where(mesh.vertex_piece == 0, -.056, .056)
                data, _ = solver.cloth_input(g, mesh, x)
                runner = Runner(solver.backend(), data, floor=0., stop_when_settled=True)
                try:
                    while runner.state in ('starting', 'running') and runner.steps < 4000:
                        time.sleep(.005)
                    self.assertEqual(runner.state, 'settled', runner.error)
                    points = runner.take_positions()
                    a, b = data.seams[0]
                    np.testing.assert_array_equal(points[a], points[b])
                    self.assertGreaterEqual(points[:, 2].min(), 0.)
                    self.assertLess(points[:, 2].min(), .002)
                finally:
                    runner.stop()

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_half_zipped_strips_join_in_the_air_then_fall_to_the_floor(self):
        from test_band_zipper import strips
        g = strips([120], [120], spacing=.03)
        g.seams[-1].zipper.closed = .5
        mesh = meshing.build(g, cdt)
        x = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        x[:, 0] += np.where(mesh.vertex_piece == 0, -.056, .056)
        data, _ = solver.cloth_input(g, mesh, x)
        joined = []
        ready = threading.Event()

        def start(*args):
            simulation = solver.backend().start(*args)
            step = simulation.step
            ready.wait()

            def observe(seconds):
                step(seconds)
                if not joined and simulation.sewn():
                    joined.append(simulation.positions())
                if runner.steps == 299:
                    runner.stop(wait=False)

            simulation.step = observe
            return simulation

        runner = Runner(SimpleNamespace(start=start), data, floor=0.)
        ready.set()
        runner._thread.join()
        self.assertEqual(runner.error, '')
        self.assertEqual(len(joined), 1)
        self.assertAlmostEqual(joined[0][:, 2].mean(), 1., delta=.005)
        a, b = data.seams[0]
        self.assertLess(len(a), len(mesh.chains[0].a))
        points = runner.take_positions()
        np.testing.assert_array_equal(points[a], points[b])
        self.assertGreaterEqual(points[:, 2].min(), 0.)
        self.assertLess(points[:, 2].min(), .002)


def stored(points):
    return points.astype(np.float32).astype(float)


class RunnerTest(unittest.TestCase):
    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_rounded_layer_keeps_its_side_of_a_fixed_lining(self):
        xy = np.array([[0., 0.], [.06, 0.], [0., .06], [.06, .06]])
        rest = np.vstack([xy, xy + [1., 0.]])
        faces = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6], [6, 5, 7]])
        for side in (1, -1):
            points = np.column_stack([np.vstack([xy, xy]), np.ones(8)])
            points[4:, 2] += side * 1e-8
            data = solver.ClothInput(points, rest, faces, rest[faces], np.arange(8) < 4, [],
                                     new_garment('Layers').fabrics, np.zeros(4, int), layers=[0, 0, side, side],
                                     garments=[slice(0, 4), slice(4, 8)])
            self.assertFalse(checks.check_cloth_crossings(points, faces).count)
            self.assertTrue(checks.check_cloth_crossings(stored(points), faces).count)
            result, problem = settle.clear_crossings(data, points, [], 0., None, stored=stored, dt=1/120)
            self.assertIsNone(problem)
            np.testing.assert_array_equal(result[:4], points[:4])
            self.assertTrue(((stored(result)[4:, 2] - 1.) * side > 0).all())
            nearest = np.nextafter(np.float32(1.), np.float32(1 + side))
            np.testing.assert_array_equal(stored(result)[4:, 2], nearest)

    def test_rounding_cannot_move_a_crossing_to_the_next_lining(self):
        # There is no float32 position between the two fixed linings.
        xy = np.array([[0., 0.], [.06, 0.], [0., .06]])
        points = np.column_stack([np.tile(xy, (3, 1)), np.ones(9)])
        points[3:6, 2] += 1e-8
        points[6:, 2] += np.spacing(np.float32(1.))
        faces = np.arange(9).reshape(3, 3)
        rest = np.vstack([xy, xy + [1, 0], xy + [2, 0]])
        data = solver.ClothInput(points, rest, faces, rest[faces], np.repeat([True, False, True], 3),
                                 [], new_garment('Layers').fabrics, np.zeros(3, int))
        self.assertFalse(checks.check_cloth_crossings(points, faces).count)
        with patch.object(settle, 'backend', side_effect=AssertionError('rounding started a solve')):
            result, problem = settle.clear_crossings(data, points, [], 0., None, stored=stored, dt=1/120)
        self.assertIs(result, points)
        np.testing.assert_array_equal(problem.detail['face_pairs'], [[0, 1]])

    def fold(self):
        points, faces, seam = crossed_fold()
        rest = points[:, :2].copy()
        rest[4:, 1] *= -1
        rest[4:, 0] += .1
        return solver.ClothInput(points, rest, faces, rest[faces], np.zeros(len(rest), bool),
                                 [seam], new_garment('Fold').fabrics, np.zeros(len(faces), int))

    def tilted_fold(self, angle, gap):
        data = self.fold()
        points = data.positions
        points[[3, 6, 7], 2] = [-.002, gap, .010]
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        points[:] = points @ [[1, 0, 0], [0, c, s], [0, -s, c]] + [0, 0, 1]
        return data

    def test_clean_stored_fold_keeps_the_original_solver_bytes(self):
        data = self.tilted_fold(60, -1e-8)
        points, faces = data.positions, data.triangles
        before = points.tobytes()
        self.assertTrue(checks.check_cloth_crossings(points, faces).count)
        self.assertFalse(checks.check_cloth_crossings(stored(points), faces).count)
        result, problem = settle.clear_crossings(data, points, [], 0., None, stored=stored, dt=1/120)
        self.assertIsNone(problem)
        self.assertIs(result, points)
        self.assertEqual(result.tobytes(), before)

    def test_rounding_a_sewn_fold_keeps_the_gap_without_settling_again(self):
        # The tip just clears the other panel. Storing its points puts
        # the tip through the panel beside the seam.
        data = self.tilted_fold(30, 1e-8)
        points, faces = data.positions, data.triangles
        before = points.copy()
        self.assertFalse(checks.check_cloth_crossings(points, faces).count)
        pairs = checks.check_cloth_crossings(stored(points), faces).detail['face_pairs']
        np.testing.assert_array_equal(pairs, [[0, 2], [1, 2], [1, 3]])
        normal, gap, _ = seam_clearance._separation(points[faces[1]], points[faces[2]])
        self.assertTrue(0 < gap < 1e-8)
        with patch.object(settle, 'backend', wraps=settle.backend) as backend:
            result, problem = settle.clear_crossings(data, points, [], 0., None, stored=stored, dt=1/120)
        self.assertIsNone(problem)
        backend.assert_not_called()
        np.testing.assert_array_equal(points, before)
        a, b = data.seams[0]
        np.testing.assert_array_equal(result[a], result[b])
        saved = stored(result)
        self.assertFalse(checks.check_cloth_crossings(result, faces).count)
        self.assertFalse(checks.check_cloth_crossings(saved, faces).count)
        self.assertGreater((saved[faces[1]] @ normal).min(), (saved[faces[2]] @ normal).max())
        self.assertLess(np.linalg.norm(result - points, axis=1).max(), 5e-7)
        self.assertLess(np.linalg.norm(saved - stored(points), axis=1).max(), 5e-7)

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_repair_uses_reached_steam_just_like_a_saved_pattern(self):
        data = self.fold()
        for factor in (.96, .9):
            steam = np.full(len(data.triangles), factor)
            saved = replace(data, metric=data.metric * factor, metric_rest=True)
            args = (data.positions * factor, [], 0., None)
            options = dict(stored=stored, dt=1/120)
            expected, problem = settle.clear_crossings(saved, *args, **options)
            self.assertIsNone(problem)
            result, problem = settle.clear_crossings(data, *args, **options, steam=steam)
            self.assertIsNone(problem)
            np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0.)

    def test_local_steps_get_the_live_wind_and_contact_iterations(self):
        data = self.fold()
        winds = [((0., 0., 8.), .2, 12)]
        main, local = FakeSimulation(), FakeSimulation()
        main.positions = data.positions.copy
        main.set_wind = main.set_iterations = lambda value: None
        local.set_wind = lambda value: setattr(local, 'winds', value)
        local.set_iterations = lambda value: setattr(local, 'iterations', value)
        def start(patch, *args):
            local.positions = patch.positions.copy
            return local

        local.start = start
        with patch.object(settle, 'backend', return_value=local):
            runner = Runner(main, data, gravity=0., winds=winds, iterations=5, stop_when_settled=True)
            try:
                wait(lambda: runner.state in ('settled', 'failed'))
            finally:
                runner.stop()
        self.assertEqual(runner.error, '')
        self.assertEqual(local.count, 4)
        self.assertEqual(local.iterations, 5)
        self.assertEqual(local.winds, winds)

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_final_crossing_settles_locally_and_keeps_the_sewn_edge(self):
        points, faces, seam = crossed_fold()
        # A separate panel must keep even the bits Blender will round away.
        points = np.vstack([points, points[:3] + .123456789])
        faces = np.vstack([faces, [8, 9, 10]])
        rest = points[:, :2].copy()
        rest[4:8, 1] *= -1
        rest[4:8, 0] += .1
        data = solver.ClothInput(points, rest, faces, rest[faces], np.zeros(len(rest), bool),
                                 [seam], new_garment('Fold').fabrics, np.zeros(len(faces), int))

        self.assertEqual(checks.check_cloth_crossings(stored(points), faces).count, 4)
        # Replay the same end pose on automatic and manual Stop. Both
        # paths must publish the result of the real local solve.
        for auto in (True, False):
            fake = FakeSimulation()
            fake.positions = points.copy
            fake.hang = lambda count: points.copy()
            fake.end_hang = lambda keep: None
            runner = Runner(fake, data, gravity=0., stop_when_settled=auto, stored=stored)
            try:
                wait(lambda: runner.state in ('settled', 'failed'))
            finally:
                runner.stop()
            self.assertEqual(runner.error, '')
            result = runner.take_positions()
            self.assertFalse(checks.check_cloth_crossings(stored(result), faces).count)
            np.testing.assert_array_equal(result[seam[0]], result[seam[1]])
            np.testing.assert_array_equal(result[8:], points[8:])
        with patch.object(settle, 'backend', side_effect=AssertionError('clean cloth needed no second solve')):
            clean, problem = settle.clear_crossings(data, result, [], 0., None, stored=stored, dt=1/120)
            self.assertIsNone(problem)
            self.assertIs(clean, result)

    def test_custom_step_rate_iterations_and_rest_threshold(self):
        # The cloth moves 0.2% in half a second. Only the looser limit accepts it.
        size = np.linalg.norm(np.ptp(DATA.rest, axis=0))
        for limit, expected in ((.0015, 'running'), (.0025, 'settled')):
            fake = FakeSimulation()
            fake.set_iterations = lambda count: setattr(fake, 'iterations', count)
            fake.positions = lambda: np.array([[fake.count * size * .002 / 45, 0., 0.]] * 3)
            ready, trace = threading.Event(), []

            def step(seconds):
                ready.wait()
                trace.append((seconds, runner.state))
                fake.count += 1
                if fake.count == 47:
                    runner.stop(wait=False)

            fake.step = step
            with patch('designblender.solver.runner.perf_counter', side_effect=range(94)):
                runner = Runner(fake, DATA, substeps=90, iterations=3, still=limit)
                ready.set()
                runner._thread.join()
            self.assertEqual(runner.error, '')
            self.assertEqual(fake.iterations, 3)
            self.assertEqual(trace, [(1 / 90, 'running')] * 46 + [(1 / 90, expected)])
            self.assertEqual(runner.step_ms, 1000)

    def test_auto_stop_publishes_batches_and_pulling_resumes_stepping(self):
        simulation = FakeSimulation()
        pending, resume = threading.Event(), threading.Event()
        calls, kept = [], []

        def hang(count):
            calls.append(count)
            if len(calls) == 1:
                return simulation.positions() + .01
            pending.set()
            resume.wait()
            return simulation.positions() + .02

        simulation.hang = hang
        simulation.end_hang = kept.append
        data = SimpleNamespace(**vars(DATA), working_unit=lambda: 1.)
        runner = Runner(simulation, data, stop_when_settled=True)
        try:
            wait(pending.is_set)
            self.assertTrue(runner.hanging)
            np.testing.assert_array_equal(runner.take_positions(), simulation.positions() + .01)
            first = runner.steps
            runner.grab([0], [[0, 0, 1]])
            self.assertFalse(runner.hanging)
            resume.set()
            wait(lambda: runner.steps > first)
            self.assertEqual(len(simulation.grabs), 1)
            self.assertEqual(kept, [True])
            runner.release()
            wait(lambda: runner.state == 'settled')
            self.assertEqual(kept, [True, True])
            runner.set_pins(['pin'])
            wait(lambda: simulation.pins == [['pin']])
            runner.set_fit(1.01)
            wait(lambda: runner.rest_scale == 1.01)
        finally:
            resume.set()
            runner.stop()

    def test_auto_stop_scales_the_last_motion_check_and_waits_for_edits(self):
        for unit in (.001, 1., 1000.):
            simulation = FakeSimulation()
            calls = []
            def hang(count):
                calls.append(count)
                distance = .0006 if len(calls) == 1 else .0007
                return simulation.positions() + [0, 0, distance * unit]
            simulation.hang = hang
            simulation.end_hang = lambda keep: calls.append(keep)
            data = SimpleNamespace(**vars(DATA), working_unit=lambda: unit)
            runner = Runner(simulation, data, stop_when_settled=True)
            try:
                wait(lambda: runner.state == 'settled')
                self.assertEqual(calls, [4, 4, True])
                self.assertEqual(runner.steps, 121)
                np.testing.assert_allclose(runner.take_positions(), simulation.positions() + [0, 0, .0007 * unit])
                runner.set_stop_when_settled(False)
                wait(lambda: runner.steps > 121)
            finally:
                runner.stop()

    def test_a_refused_batch_restores_the_whole_drape_and_wind_skips_the_pass(self):
        simulation = FakeSimulation()
        results = []
        def hang(count):
            if results:
                raise solver.SolverError('a seam opened')
            results.append(count)
            return simulation.positions() + .01
        simulation.hang = hang
        simulation.end_hang = results.append
        simulation.set_wind = lambda wind: None
        data = SimpleNamespace(**vars(DATA), working_unit=lambda: 1.)
        runner = Runner(simulation, data, winds=[((0., 1., 0.), 0, 1)], stop_when_settled=True)
        try:
            wait(lambda: runner.state == 'settled')
            self.assertFalse(results)
            runner.set_wind([])
            wait(lambda: runner.state == 'settled')
            self.assertFalse(runner.error)
            self.assertEqual(results, [4, False])
            np.testing.assert_array_equal(runner.take_positions(), simulation.positions())
        finally:
            runner.stop()

    def test_keep_still_points_do_not_reduce_the_moving_cloths_iteration_limit(self):
        for fixed in (0, 2000):
            with self.subTest(fixed=fixed):
                data = SimpleNamespace(locked=np.arange(fixed + 3) >= 3, triangles=DATA.triangles,
                                       rest=np.pad(DATA.rest, ((0, fixed), (0, 0))), working_unit=lambda: 1.)
                simulation = FakeSimulation()
                simulation.positions = lambda: np.zeros((fixed + 3, 3))
                batches = []

                def hang(count):
                    batches.append(count)
                    positions = simulation.positions()
                    positions[:3, 2] += sum(batches) * .001
                    return positions

                simulation.hang = hang
                simulation.end_hang = lambda keep: None
                runner = Runner(simulation, data, stop_when_settled=True)
                try:
                    wait(lambda: runner.state == 'settled')
                    self.assertEqual(sum(batches), 36)
                    np.testing.assert_allclose(runner.take_positions()[:3, 2], .036)
                finally:
                    runner.stop()

    def test_clamped_strip_keeps_settling_in_contact_with_the_floor(self):
        x, y = np.meshgrid(np.arange(13), np.arange(7))
        rest = np.column_stack((x.ravel(), y.ravel())) * .01
        a = (x + 13 * y)[:-1, :-1].ravel()
        triangles = np.vstack([np.column_stack((a, a+1, a+14)), np.column_stack((a, a+14, a+13))])
        positions = np.column_stack((rest, np.full(len(rest), .05)))
        fabric = new_garment('Strip').fabrics[0]
        fabric.bend_warp = fabric.bend_weft = .00018
        data = solver.ClothInput(positions, rest, triangles, rest[triangles], x.ravel() < 2,
                                 [], [fabric], np.zeros(len(triangles), int))
        sim = solver.backend().start(data, gravity=-9.81, floor=0.)
        self.addCleanup(sim.close)
        for _ in range(841):
            sim.step(1/120)
        before = sim.positions()
        self.assertLess(before[:, 2].min(), .001)
        for _ in range(4):
            after = sim.hang(4)
            self.assertGreater(after[:, 2].min(), 0)
        sim.end_hang(True)
        self.assertGreater(np.linalg.norm(after - before, axis=1).max(), .001)
        np.testing.assert_array_equal(sim.positions(), after)

    def test_hang_respects_pressure_locks_and_welds_and_can_roll_back(self):
        from test_layers import cushion
        data, expected = cushion()
        simulation = solver.backend().start(data, gravity=0.)
        self.addCleanup(simulation.close)
        simulation.step(1 / 120)
        self.assertTrue(simulation.sewn())
        start = simulation.positions()
        positions = simulation.hang(4)
        np.testing.assert_array_equal(positions[data.locked], start[data.locked])
        self.assertGreater(positions[4, 2] - positions[9, 2], expected)
        self.assertTrue(simulation.sewn())
        simulation.end_hang(False)
        np.testing.assert_array_equal(simulation.positions(), start)
        positions = simulation.hang(4)
        simulation.end_hang(True)
        np.testing.assert_array_equal(simulation.positions(), positions)
        simulation.step(1 / 120)
        self.assertTrue(simulation.sewn())

    def test_steam_requires_all_triangles_and_locked_cloth_can_still_settle(self):
        fake = FakeSimulation()
        calls = []
        def steam(scales):
            calls.append(scales.copy())
            return np.ones(1)
        fake.set_triangle_rest_scales = steam
        data = SimpleNamespace(locked=np.ones(3, bool), triangles=DATA.triangles, rest=DATA.rest)
        runner = Runner(fake, data)
        try:
            with self.assertRaisesRegex(solver.SolverError, 'each cloth triangle'):
                runner.set_steam([.8, .9])
            request = np.array([.8])
            runner.set_steam(request)
            wait(lambda: calls and runner.state == 'settled')
            np.testing.assert_array_equal(request, [.8])
            self.assertEqual(len(calls), 1)
            np.testing.assert_array_equal(calls[0], [1])
        finally:
            runner.stop()

    def test_displayed_progress_belongs_to_the_positions_and_handles_changes(self):
        fake = FakeSimulation()
        runner = Runner(fake, DATA)
        try:
            wait(lambda: runner.steps > 5)
            positions = runner.take_positions()
            self.assertEqual(positions[0, 0], .01 * min(runner.shown_steps, 20))
            revision = runner.revision
            runner.set_gravity(0)
            runner.set_fit(.99)
            runner.set_pins([])
            runner.grab([0], [[0, 0, 1]])
            self.assertEqual(runner.revision, revision + 4)
            def shown():
                runner.take_positions()
                return runner.shown_revision == runner.revision
            wait(shown)
            self.assertTrue(runner.shown_busy)
            runner.release()
            wait(lambda: shown() and not runner.shown_busy)
            self.assertEqual(runner.shown_scale, .99)
        finally:
            runner.stop()

    def test_live_pins_replace_pending_requests_and_wake_settled_cloth(self):
        fake, ready = FakeSimulation(), threading.Event()
        fake.start = lambda *args: (ready.wait(5), fake)[1]
        runner = Runner(fake, DATA)
        try:
            runner.set_pins(['old'])
            runner.set_pins(['new'])
            ready.set()
            wait(lambda: fake.pins)
            self.assertEqual(fake.pins, [['new']])
            wait(lambda: runner.state == 'settled')
            runner.set_pins([])
            self.assertEqual(runner.state, 'running')
            wait(lambda: len(fake.pins) == 2)
            self.assertEqual(fake.pins[-1], [])
            self.assertEqual(set(fake.threads), {runner._thread.ident})
        finally:
            ready.set()
            runner.stop()

    def test_fit_is_rate_limited_on_solver_thread_and_reactivates_settled_cloth(self):
        fake = FakeSimulation()
        runner = Runner(fake, DATA)
        try:
            wait(lambda: runner.state == 'settled')
            self.assertEqual(fake.fits, [])
            runner.set_fit(.7)
            self.assertEqual(runner.state, 'running')
            wait(lambda: runner.rest_scale <= .7)
            np.testing.assert_array_less(np.abs(np.diff([1] + fake.fits)), .10 / 120 + 1e-12)
            self.assertEqual(set(fake.threads), {runner._thread.ident})
            self.assertFalse(runner.tight)
            runner.take_positions()
            self.assertEqual(runner.shown_scale, .7)
            wait(lambda: runner.state == 'settled')
            runner.set_fit(1.2)
            self.assertEqual(runner.state, 'running')
            wait(lambda: runner.rest_scale == 1.2)
        finally:
            runner.stop()

    def test_tight_fit_can_settle_and_an_increased_fit_releases_the_limit(self):
        fake = FakeSimulation()
        fake.set_rest_scale = lambda scale: max(.91, scale)
        runner = Runner(fake, DATA)
        try:
            runner.set_fit(.3)
            wait(lambda: runner.tight and runner.state == 'settled')
            self.assertAlmostEqual(runner.rest_scale, .91)
            runner.set_fit(1.1)
            wait(lambda: runner.rest_scale == 1.1)
            self.assertFalse(runner.tight)
        finally:
            runner.stop()

    def test_settling_follows_the_garment_size_and_not_its_particle_spacing(self):
        for scale in (.15, 2.5):
            rest = DATA.rest * scale
            size = np.linalg.norm(np.ptp(rest, axis=0))
            # How far the cloth drifts over a rest window, as a part of its size.
            for drift, expected in ((.003, "running"), (.0005, "settled")):
                with self.subTest(scale=scale, drift=drift):
                    fake = FakeSimulation()
                    fake.positions = lambda: np.full((3, 3), fake.count * size * drift / 60 / 3 ** .5)
                    data = SimpleNamespace(locked=DATA.locked, triangles=DATA.triangles, rest=rest)
                    runner = Runner(fake, data)
                    try:
                        wait(lambda: runner.steps > 130)
                        self.assertEqual(runner.state, expected)
                    finally:
                        runner.stop()

    def test_latest_grab_is_copied_and_applied_on_the_solver_thread(self):
        fake, ready = FakeSimulation(), threading.Event()
        fake.start = lambda *args: (ready.wait(5), fake)[1]
        runner = Runner(fake, DATA)
        try:
            runner.grab([0], [[0, 0, 1]])
            vertices, targets = [1, 2], [[0, 0, 2], [0, 1, 2]]
            runner.grab(vertices, targets)
            vertices[0], targets[0][2] = 0, 99
            ready.set()
            wait(lambda: fake.grabs)
            self.assertEqual(len(fake.grabs), 1)
            np.testing.assert_array_equal(fake.grabs[0][0], [1, 2])
            np.testing.assert_array_equal(fake.grabs[0][1], [[0, 0, 2], [0, 1, 2]])
            runner.release()
            wait(lambda: fake.releases)
        finally:
            ready.set()
            runner.stop()
        self.assertEqual(set(fake.threads), {runner._thread.ident})
        self.assertFalse(runner._held)

    def test_release_replaces_a_pending_grab(self):
        fake, ready = FakeSimulation(), threading.Event()
        fake.start = lambda *args: (ready.wait(5), fake)[1]
        runner = Runner(fake, DATA)
        try:
            runner.grab([0], [[0, 0, 1]])
            runner.release()
            ready.set()
            wait(lambda: fake.releases)
            self.assertEqual(fake.grabs, [])
        finally:
            ready.set()
            runner.stop()

    def test_held_cloth_cannot_settle_and_release_starts_a_full_rest_window(self):
        fake = FakeSimulation()
        runner = Runner(fake, DATA)
        try:
            wait(lambda: runner.state == "settled")
            runner.grab([0], [[0, 0, 1]])
            self.assertEqual(runner.state, "running")
            steps = runner.steps
            wait(lambda: runner.steps > steps + 150)
            self.assertEqual(runner.state, "running")
            runner.release()
            wait(lambda: fake.releases)
            self.assertEqual(runner.state, "running")
            wait(lambda: runner.state == "settled")
        finally:
            runner.stop()

    def test_stopping_or_failing_releases_before_closing(self):
        for failure in (None, 5):
            with self.subTest(failure=failure):
                fake = FakeSimulation(fail_at=failure)
                fake.close = lambda: self.assertGreater(fake.releases, 0)
                runner = Runner(fake, DATA)
                runner.grab([0], [[0, 0, 1]])
                wait(lambda: runner.steps > 1)
                if failure:
                    wait(lambda: not runner.alive())
                runner.stop()
                runner.grab([0], [[0, 0, 1]])
                self.assertFalse(runner._held)
                self.assertEqual(fake.releases, 1)

    def test_release_during_a_rest_check_starts_a_new_rest_window(self):
        fake = FakeSimulation()
        runner = Runner(fake, DATA)
        entered, proceed = threading.Event(), threading.Event()
        try:
            wait(lambda: runner.state == "settled")
            runner.grab([0], [[0, 0, 1]])
            def sewn():
                entered.set()
                proceed.wait(5)
                return True
            fake.sewn = sewn
            wait(entered.is_set)
            runner.release()
            proceed.set()
            wait(lambda: fake.releases)
            self.assertEqual(runner.state, "running")
        finally:
            proceed.set()
            runner.stop()

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_real_solver_can_be_dragged_after_settling_then_let_go(self):
        g = new_garment("Sheet")
        g.particle_distance = 0.01
        add_rectangle(g, "Sheet", 0.1, 0.1)
        mesh = meshing.build(g, cdt)
        positions = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
        data = solver.cloth_input(g, mesh, positions)[0]
        runner = Runner(solver.backend(), data, gravity=0.0)
        try:
            wait(lambda: runner.state == "settled")
            patch = np.flatnonzero(np.linalg.norm(mesh.rest - (0.05, 0.05), axis=1) <= 0.02)
            runner.grab(patch, positions[patch] + (0, 0, 0.06))
            self.assertEqual(runner.state, "running")
            steps = runner.steps
            wait(lambda: runner.steps > steps + 120)
            self.assertEqual(runner.state, "running")
            self.assertGreater(runner.take_positions()[patch, 2].mean(), 1.04)
            runner.release()
            runner.set_gravity(-9.81)
            def fallen():
                positions = runner.take_positions()
                return positions is not None and positions[patch, 2].max() < 0.95
            wait(fallen)
        finally:
            runner.stop()

    def test_settles_and_stops(self):
        fake = FakeSimulation()
        runner = Runner(fake, DATA)
        wait(lambda: runner.state == "settled")
        self.assertGreaterEqual(runner.steps, 100)  # a whole window without moving
        first = runner.take_positions()
        self.assertGreater(first[0, 2], 0)
        runner.set_gravity(0.0)
        wait(lambda: fake.gravity)
        runner.stop()
        self.assertEqual((runner.state, runner.alive(), fake.closed), ("stopped", False, True))
        self.assertIsNotNone(runner.take_positions())
        self.assertIsNone(runner.take_positions())

    def test_frozen_cloth_does_not_hide_a_moving_piece(self):
        data = SimpleNamespace(locked=np.arange(103) < 100, triangles=np.array([[0, 1, 2], [100, 101, 102]]),
                               rest=np.arange(206).reshape(-1, 2) * .01)
        fake = FakeSimulation()
        fake.positions = lambda: np.where(np.arange(103)[:, None] < 100, 0.0, -0.01 * fake.count) * np.ones(3)
        runner = Runner(fake, data)
        wait(lambda: runner.steps > 200)
        self.assertEqual(runner.state, "running")
        runner.stop()

    @unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
    def test_gravity_can_be_turned_on_after_settling(self):
        g = new_garment("Sheet")
        add_rectangle(g, "Sheet", 0.1, 0.1)
        mesh = meshing.build(g, cdt)
        data = solver.cloth_input(g, mesh, np.column_stack([mesh.rest, np.ones(len(mesh.rest))]))[0]
        runner = Runner(solver.backend(), data, gravity=0.0)
        wait(lambda: runner.state == "settled")
        runner.set_gravity(-9.81)
        self.assertEqual(runner.state, "running")  # at once, not after a step
        steps = runner.steps
        wait(lambda: runner.steps > steps + 70)
        self.assertEqual(runner.state, "running")
        self.assertLess(runner.take_positions()[:, 2].max(), 0.5)
        runner.stop()

    def test_failure_is_reported(self):
        fake = FakeSimulation(fail_at=5)
        runner = Runner(fake, DATA)
        wait(lambda: not runner.alive())
        self.assertEqual((runner.state, runner.error, fake.closed), ("failed", "it broke", True))


class BodyTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5)
        self.obj = bpy.context.object

    def volume(self, result):
        a, b, c = (result.positions[result.triangles[:, k]] for k in range(3))
        return np.einsum("ij,ij->", a, np.cross(b, c)) / 6

    def test_world_space_modifiers_and_direction(self):
        self.obj.modifiers.new("Bigger", "SUBSURF").levels = 1
        self.obj.matrix_world = Matrix.Translation((1, 0, 0)) @ Matrix.Diagonal((-2, 1, 1, 1))
        result = body.read(bpy.context, self.obj)
        self.assertGreater(len(result.positions), len(self.obj.data.vertices))
        self.assertAlmostEqual(result.positions[:, 0].mean(), 1.0, places=2)
        self.assertGreater(self.volume(result), 0.8)  # outward despite the mirror

    def test_open_mesh_is_a_thin_solid(self):
        bpy.ops.mesh.primitive_grid_add()
        result = body.read(bpy.context, bpy.context.object)
        self.assertGreater(self.volume(result), 0)
        self.assertGreater(np.ptp(result.positions[:, 2]), 0)

    def test_separate_parts_all_face_outward(self):
        bpy.ops.mesh.primitive_cube_add(location=(3, 0, 0), size=1)
        inside_out = bpy.context.object
        inside_out.data.flip_normals()
        self.obj.select_set(True)
        bpy.ops.object.join()
        result = body.read(bpy.context, inside_out)
        part = result.positions[result.triangles[:, 0], 0] > 2
        for chosen in (part, ~part):
            self.assertGreater(self.volume(solver.Body(result.positions, result.triangles[chosen])), 0.4)

    def test_disabled_body_is_refused(self):
        self.obj.hide_set(True)
        body.read(bpy.context, self.obj)  # only hidden: fine
        self.obj.hide_viewport = True
        with self.assertRaisesRegex(body.BodyError, "disabled in viewports"):
            body.read(bpy.context, self.obj)
