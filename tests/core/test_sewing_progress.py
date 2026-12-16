# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import numpy as np

from designblender.solver import SeamInfo, SolverError
from designblender.solver.sewing import MovingSeams, Progress


def cloth(lengths=(.3, .3), gap=0., count=1):
    rest = np.tile([[0., 0.], [.3, 0.], [0., .1]], (2 * count, 1))
    triangles = np.arange(6 * count).reshape(-1, 3)
    seams = [(np.array([i, i + 1]), np.array([i + 3, i + 4])) for i in range(0, 6 * count, 6)]
    info = [SeamInfo(f'seam-{i + 1}', f'Front {i + 1} and Back {i + 1}', lengths, gap) for i in range(count)]
    return SimpleNamespace(rest=rest, triangles=triangles, seams=seams, seam_info=info, layers=[])


class SewingProgressTest(unittest.TestCase):
    def positions(self, *gaps):
        points = np.zeros((6 * len(gaps), 3))
        for i, gap in enumerate(gaps):
            points[i * 6 + 3:i * 6 + 6, 2] = gap
        return points

    def stalled(self, progress, positions, dt=1/120):
        for _ in range(round(8 / dt)):
            progress.update(dt, lambda: positions, lambda: False)
        self.fail('Unfinished sewing kept waiting without a reason')

    def test_display_closed_gaps_still_report_a_blocked_native_join(self):
        progress = Progress(cloth())
        points = self.positions(.00122)
        before = points.copy()
        with self.assertRaisesRegex(SolverError, r'Front 1 and Back 1 \(seam-1\).*1.22 mm.*safely.*Contact'):
            self.stalled(progress, points)
        np.testing.assert_array_equal(points, before)

    def test_a_fixed_seam_does_not_change_the_clearance_of_a_restarted_pocket(self):
        for fixed in (False, True):
            data = cloth(gap=.0021, count=2 if fixed else 1)
            data.locked = np.arange(len(data.rest)) >= 6
            data.working_unit = lambda: 1.
            if fixed:
                data.seam_info[1] = SeamInfo('fixed', 'Fixed edges', (.3, .3))
            points = np.column_stack((data.rest, np.zeros(len(data.rest))))
            sim = SimpleNamespace(sewn=lambda: False, positions=lambda: points)
            moving = MovingSeams(data)
            points[3:6, 2] = .0021 + .00122
            self.assertFalse(moving.pending(sim))
            points[3:6, 2] = .0021 + .0021
            self.assertTrue(moving.pending(sim))

    def test_a_blocked_fold_oscillating_between_two_widths_reports_the_current_gap(self):
        progress = Progress(cloth(count=2))
        attempts = []
        with self.assertRaises(SolverError) as error:
            for step in range(1200):
                width = .004 if step % 480 < 240 else .001
                points = self.positions(width, .005 - width)
                progress.update(1/120, lambda: points, lambda: False, attempts.append)
        self.assertTrue(attempts)
        self.assertIn('Front 1' if width == .004 else 'Front 2', str(error.exception))
        self.assertIn('4.00 mm', str(error.exception))
        self.assertIn('could not safely finish', str(error.exception))

    def test_steady_closure_after_a_rebound_reaches_the_weld_limit(self):
        progress = Progress(cloth())
        attempts = []
        for step in range(1, 721):
            width = np.interp(step, [0, 240, 300, 720], [.020, .006, .018, .004])
            points = self.positions(width)
            progress.update(1/120, lambda: points, lambda: bool(attempts), attempts.append)
        self.assertEqual(attempts, [.005])

    def test_finish_waits_again_after_an_edit_and_uses_the_working_scale(self):
        points = self.positions(.004 / 128)
        for rate in (60, 110, 120, 150, 240):
            progress = Progress(cloth(), unit=1/128)
            attempts = []
            for _ in range(2):
                progress.reset()
                for _ in range(5 * rate - 1):
                    progress.update(1/rate, lambda: points, lambda: bool(attempts), attempts.append)
                self.assertFalse(attempts)
            for _ in range(2):
                progress.update(1/rate, lambda: points, lambda: bool(attempts), attempts.append)
            self.assertEqual(attempts, [.005])

    def test_lengths_are_a_likely_reason_only_after_closure_stops(self):
        progress = Progress(cloth(lengths=(.279, .299)))
        with self.assertRaisesRegex(SolverError, r'different lengths \(27.9 cm and 29.9 cm\).*gathering'):
            self.stalled(progress, self.positions(.05))

    def test_an_open_length_mismatch_is_named_before_a_larger_matching_seam(self):
        data = cloth(count=2)
        data.seam_info[1] = SeamInfo('seam-2', 'Waist and Band', (.279, .299))
        with self.assertRaisesRegex(SolverError, r'Waist and Band \(seam-2\).*different lengths'):
            self.stalled(Progress(data), self.positions(.187, .183))

    def test_one_stuck_seam_does_not_stop_other_seams_that_are_still_closing(self):
        progress = Progress(cloth(count=2))
        for step in range(1200):
            points = self.positions(.05, .2 - step * .0001)
            progress.update(1/120, lambda: points, lambda: False)
        with self.assertRaisesRegex(SolverError, 'Front 2 and Back 2'):
            self.stalled(progress, points)

    def test_a_stuck_corner_does_not_hide_progress_along_the_same_seam(self):
        progress = Progress(cloth())
        for step in range(1200):
            points = self.positions(.2)
            points[4, 2] -= step * .0001
            progress.update(1/120, lambda: points, lambda: False)

    def test_a_large_blocked_seam_does_not_hide_a_smaller_closing_seam(self):
        for samples in (1, 30):
            with self.subTest(blocked_samples=samples):
                data = cloth(count=samples + 1)
                blocked = tuple(np.concatenate([seam[side] for seam in data.seams[:-1]])
                                for side in (0, 1))
                data.seams = [blocked, data.seams[-1]]
                data.seam_info = [data.seam_info[0], data.seam_info[-1]]
                progress = Progress(data)
                for step in range(1200):
                    points = self.positions(*([.2] * samples + [.01 - step * .000005]))
                    progress.update(1/120, lambda: points, lambda: False)
                with self.assertRaisesRegex(SolverError, r'Front 1 and Back 1.*200.00 mm'):
                    self.stalled(progress, points)

    def test_useful_closure_below_the_display_tolerance_keeps_running(self):
        progress = Progress(cloth(count=2))
        for step in range(1200):
            points = self.positions(.2, .0015 - step * .0000005)
            progress.update(1/120, lambda: points, lambda: False)

    def test_a_vanishing_residual_cannot_hide_a_blocked_final_join(self):
        progress = Progress(cloth(count=2))
        with self.assertRaisesRegex(SolverError, r'Front 1 and Back 1.*1.22 mm.*safely'):
            for step in range(1200):
                points = self.positions(.00122, .000001 * np.exp(-.005 * step))
                progress.update(1/120, lambda: points, lambda: False)

    def test_closed_native_sewing_and_held_cloth_do_not_age_the_history(self):
        progress = Progress(cloth())
        points = self.positions(.001)
        for _ in range(1500):
            progress.update(1/120, lambda: points, lambda: True)
        progress.held = True
        for _ in range(1500):
            progress.update(1/120, lambda: points, lambda: False)
        progress.held = False
        for _ in range(240):
            progress.update(1/120, lambda: points, lambda: False)
        self.assertFalse(progress.history.stalled.any())
        with self.assertRaises(SolverError):
            self.stalled(progress, points)

    def test_reset_gives_adjusted_cloth_a_fresh_progress_window(self):
        progress = Progress(cloth())
        points = self.positions(.05)
        for _ in range(550):
            progress.update(1/120, lambda: points, lambda: False)
        progress.reset()
        for _ in range(550):
            progress.update(1/120, lambda: points, lambda: False)
        with self.assertRaises(SolverError):
            self.stalled(progress, points)

    def test_observation_uses_cloth_seconds_with_different_step_sizes(self):
        for dt in (1/240, 1/60):
            with self.subTest(dt=dt):
                progress = Progress(cloth())
                with self.assertRaises(SolverError):
                    self.stalled(progress, self.positions(.05), dt)
                self.assertGreaterEqual(progress.seconds, 5)
                self.assertLess(progress.seconds, 5.5)

    def test_surface_join_measures_its_designed_gap_and_not_the_fabric_thickness(self):
        data = cloth(gap=.0065)
        progress = Progress(data)
        points = np.column_stack((data.rest, np.zeros(len(data.rest))))
        points[3:, 2] = .0065
        with self.assertRaisesRegex(SolverError, '0.00 mm.*safely'):
            self.stalled(progress, points)

    def test_raw_cloth_has_a_seam_number_and_information_must_match_the_runs(self):
        data = cloth()
        data.seam_info = []
        with self.assertRaisesRegex(SolverError, r'Cloth seam \(seam 1\)'):
            self.stalled(Progress(data), self.positions(.05))
        data.seam_info = [SeamInfo('one', 'Front and Back', (.3, .3))] * 2
        with self.assertRaisesRegex(SolverError, 'Each sewing run'):
            Progress(data)
