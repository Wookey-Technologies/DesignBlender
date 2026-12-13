# SPDX-License-Identifier: Apache-2.0
"""A moving box pinches a corner against a thin plate or the floor."""
import unittest

import numpy as np

from designblender import solver
from designblender.core.checks import check_surface_crossings
from designblender.core.document import Fabric
from designblender.solver.moving import diagnostics
from moving_body import combine
from test_fabric_panels import solid_cube
from test_moving_body import advance


def box(low, high):
    cube = solid_cube(1, (0, 0, 0))
    points = low + (cube.positions + .5) * (np.array(high) - low)
    return solver.Body(points * .001, cube.triangles)


def panel(width, depths, folded=False):
    rest = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * width
    points = np.column_stack((rest[:, 0] - width/2, depths, rest[:, 1] - width/2))
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    if folded:
        other = points + (7, 0, -4)
        other[:, 1] = -2
        points = np.vstack((points, other))
        rest = np.vstack((rest, rest + (100, 0)))
        triangles = np.vstack((triangles, triangles + 4))
    rest = rest * .001
    return solver.ClothInput(points * .001, rest, triangles, rest[triangles], np.zeros(len(rest), bool),
                             [], [Fabric('a', 'Panel')], np.zeros(len(triangles), int))


class FrameReliefTest(unittest.TestCase):
    def pinch(self, data, plate, fps, floor=None):
        moving = box((-90, 0, -90), (90, 90, 90))
        end = combine([moving, plate])
        start = solver.Body(end.positions.copy(), end.triangles)
        start.positions[:len(moving.positions), 1] += .84 / fps
        if floor is not None:
            # Turn the pinch downwards. The box stops 3 mm above the floor.
            for points in (data.positions, start.positions, end.positions):
                points[:] = points[:, [0, 2, 1]] * (1, -1, 1) + (0, 0, floor + .003)
        self.assertEqual(check_surface_crossings(data.positions, data.triangles,
                                                 start.positions, start.triangles).count, 0)
        sim = solver.backend().start_animation(data, [start], gravity=0 if floor is None else -9.81, floor=floor)
        self.addCleanup(sim.close)
        for frame in range(1, 13):
            points = advance(sim, [end], seconds=1/fps)
            if diagnostics(data, [end], points)['inside']:
                points = sim.relieve_frame()
            self.assertEqual(check_surface_crossings(points, data.triangles, end.positions, end.triangles).count,
                             0, frame)
            yield points

    def test_corner_can_leave_two_overlapping_shells_in_one_body(self):
        # The corner follows the nearer, stationary side wall. Both moving
        # faces sweep over it, so reaching free space takes two outward hits.
        wall = box((-30, -30, -30), (-12.2, 0, 30))

        def pose(y):
            return combine([box((-50, y, -50), (50, y+50, 50)),
                            box((-40, y-.5, -40), (40, y+40, 40)), wall])

        data = panel(24, [-1, -4, -4, -4])
        sim = solver.backend().start_animation(data, [pose(0)], gravity=0)
        self.addCleanup(sim.close)
        end = pose(-3)
        points = advance(sim, [end], seconds=1/120)
        self.assertLess(points[0, 1], -.0035)
        self.assertEqual(diagnostics(data, [end], points)['inside'], 0)

    def test_corner_stays_in_the_gap_even_when_the_target_is_beyond_the_plate(self):
        plate = box((-44, -3, -44), (-20, -2, -20))
        for fps, far in ((60, 2.1), (120, 6.6)):
            with self.subTest(fps=fps):
                data = panel(64, [2.1, far, far, far])
                for points in self.pinch(data, plate, fps):
                    self.assertGreater(points[0, 1], -.002)
                    self.assertLess(points[0, 1], 0)

    def test_another_fold_cannot_stop_the_correction_inside_the_plate(self):
        body = combine([box((-50, 0, -50), (50, 50, 50)), box((-16, -3, -16), (-8, -2, 2))])
        data = panel(24, [.2, -.8, -.8, -.8], folded=True)
        sim = solver.backend().start_animation(data, [body])
        self.addCleanup(sim.close)
        points = sim.positions()
        self.assertGreater(points[0, 1], -.002)
        self.assertLess(points[0, 1], 0)
        self.assertEqual(diagnostics(data, [body], points)['inside'], 0)

    def test_a_deep_corner_can_reach_a_narrow_gap(self):
        # The corner is 1.5 mm inside the box. Only 1 mm separates the
        # box and plate. Stopping halfway to the plate would leave it buried.
        body = combine([box((-50, 0, -50), (50, 50, 50)), box((-16, -2, -16), (-8, -1, -8))])
        data = panel(24, [1.5, -.5, -.5, -.5])
        sim = solver.backend().start_animation(data, [body])
        self.addCleanup(sim.close)
        self.assertGreater(sim.positions()[0, 1], -.001)
        self.assertLess(sim.positions()[0, 1], 0)

    def test_relief_keeps_a_pinched_panel_above_the_floor_under_gravity(self):
        ledge = box((-50, -3, -44), (-34, -1.5, -20))
        data = panel(64, [1.7, 6.8, 6.8, 6.8])
        for points in self.pinch(data, ledge, 120, floor=0):
            self.assertGreater(points[:, 2].min(), 0)
            self.assertLess(points[0, 2], .003)

    def test_floor_also_limits_smoothing_at_clear_neighbors(self):
        floor = .25
        body = box((-50, -50, 253), (50, 50, 303))
        data = panel(24, [3.2, .1, .1, .1])
        data.positions = data.positions[:, [0, 2, 1]] * (1, -1, 1) + (0, 0, floor)
        sim = solver.backend().start_animation(data, [body], floor=floor)
        self.addCleanup(sim.close)
        points = sim.positions()
        self.assertGreater(points[:, 2].min(), floor)
        self.assertLess(points[0, 2], floor + .003)
