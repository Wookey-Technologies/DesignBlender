# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import curves

LINE = [(0.1, 0.2), (0.4, 0.6)]  # 0.5 m long
NECKLINE = [(0.0, 0.0), (0.02, -0.09), (0.11, -0.12), (0.2, -0.1)]
S_CURVE = [(0.0, 0.0), (0.3, 0.0), (-0.1, 0.4), (0.2, 0.4)]
CUSP = [(0.0, 0.0), (0.3, 0.3), (0.0, 0.3), (0.3, 0.0)]
NO_HANDLES = [(0.0, 0.0), (0.0, 0.0), (0.2, 0.1), (0.2, 0.1)]
POINT = [(0.1, 0.1)] * 4
CUBICS = [NECKLINE, S_CURVE, CUSP, NO_HANDLES]

K = 4.0 / 3.0 * (math.sqrt(2.0) - 1.0)
QUARTER_CIRCLE = [(1.0, 0.0), (1.0, K), (K, 1.0), (0.0, 1.0)]


def polyline_length(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()


class CurvesTest(unittest.TestCase):
    def assertClose(self, a, b, tolerance=1e-9):
        np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)

    def test_rejects_bad_input(self):
        for bad in ([(0, 0)], [(0, 0), (1, 0), (1, 1)], [(0, 0, 0), (1, 1, 1)], [(0, 0), (np.nan, 1)]):
            with self.assertRaises(ValueError):
                curves.as_curve(bad)
        with self.assertRaises(ValueError):
            curves.sample(LINE, 0)
        with self.assertRaises(ValueError):
            curves.flatten(LINE, 0)

    def test_evaluate(self):
        self.assertClose(curves.evaluate(LINE, 0.5), (0.25, 0.4))
        self.assertClose(curves.evaluate(QUARTER_CIRCLE, 0.5), [math.sqrt(0.5)] * 2)
        self.assertEqual(curves.evaluate(NECKLINE, [0.0, 0.3, 1.0]).shape, (3, 2))

    def test_derivative_matches_finite_difference(self):
        t, h = np.linspace(0.1, 0.9, 9), 1e-6
        for c in CUBICS + [LINE]:
            numeric = (curves.evaluate(c, t + h) - curves.evaluate(c, t - h)) / (2 * h)
            self.assertClose(curves.derivative(c, t), numeric, 1e-7)

    def test_line_to_cubic_keeps_parameter(self):
        t = np.linspace(0, 1, 7)
        self.assertClose(curves.evaluate(curves.line_to_cubic(LINE), t), curves.evaluate(LINE, t))

    def test_tangent(self):
        self.assertClose(curves.tangent(LINE, 0.3), (0.6, 0.8))
        self.assertClose(curves.tangent(QUARTER_CIRCLE, 0.0), (0.0, 1.0))
        # Handles on the end points, where the derivative is zero.
        along = np.array((0.2, 0.1)) / math.hypot(0.2, 0.1)
        for t in (0.0, 1.0):
            self.assertClose(curves.tangent(NO_HANDLES, t), along)
        self.assertClose(curves.tangent(POINT, 0.5), (0.0, 0.0))

    def test_split_and_subcurve(self):
        t = np.linspace(0, 1, 11)
        for c in CUBICS + [LINE]:
            a, b = curves.split(c, 0.3)
            self.assertTrue((a[-1] == b[0]).all())
            self.assertClose(curves.evaluate(a, t), curves.evaluate(c, 0.3 * t))
            self.assertClose(curves.evaluate(b, t), curves.evaluate(c, 0.3 + 0.7 * t))
            for t0, t1 in ((0.2, 0.7), (0.7, 0.2), (0.0, 1.0), (1.0, 0.0), (0.0, 0.4), (1.0, 1.0)):
                part = curves.subcurve(c, t0, t1)
                self.assertClose(curves.evaluate(part, t), curves.evaluate(c, t0 + (t1 - t0) * t))

    def test_length(self):
        self.assertAlmostEqual(curves.length(LINE), 0.5)
        self.assertAlmostEqual(curves.length(curves.line_to_cubic(LINE)), 0.5)
        self.assertEqual(curves.length(POINT), 0.0)
        for c in CUBICS:
            fine = polyline_length(curves.evaluate(c, np.linspace(0, 1, 200001)))
            self.assertAlmostEqual(curves.length(c), fine, delta=1e-7)

    def test_fractions_round_trip(self):
        f = np.linspace(0, 1, 41)
        for c in CUBICS + [LINE, POINT]:
            self.assertClose(curves.t_to_fraction(c, curves.fraction_to_t(c, f)), f)
        self.assertEqual(curves.fraction_to_t(NECKLINE, 0.0), 0.0)
        self.assertEqual(curves.fraction_to_t(NECKLINE, 1.0), 1.0)
        self.assertEqual(np.shape(curves.fraction_to_t(NECKLINE, 0.5)), ())

    def test_fraction_measures_length_from_start(self):
        for c in CUBICS:
            t = float(curves.fraction_to_t(c, 0.3))
            self.assertAlmostEqual(curves.length(curves.subcurve(c, 0, t)), 0.3 * curves.length(c), delta=1e-7)

    def test_sample_spaces_points_evenly(self):
        for c in CUBICS + [LINE]:
            points = curves.sample(c, 200)
            self.assertEqual(points.shape, (201, 2))
            self.assertTrue((points[0] == np.array(c[0])).all() and (points[-1] == np.array(c[-1])).all())
        steps = np.linalg.norm(np.diff(curves.sample(NECKLINE, 200), axis=0), axis=1)
        self.assertLess(np.ptp(steps) / steps.mean(), 1e-3)

    def test_sample_range_and_direction(self):
        self.assertClose(curves.sample(LINE, 2, 0.5, 1.0)[0], (0.25, 0.4))
        forward = curves.sample(NECKLINE, 8, 0.2, 0.9)
        self.assertClose(curves.sample(NECKLINE, 8, 0.9, 0.2), forward[::-1])
        self.assertClose(curves.sample(curves.reverse(NECKLINE), 8, 0.1, 0.8), forward[::-1])

    def test_flatten_stays_within_tolerance(self):
        self.assertEqual(len(curves.flatten(LINE, 1e-4)), 2)
        for c in CUBICS:
            polyline = curves.flatten(c, 1e-4)
            for p in curves.evaluate(c, np.linspace(0, 1, 500)):
                distance = min(curves.nearest(polyline[i:i + 2], p)[2] for i in range(len(polyline) - 1))
                self.assertLessEqual(distance, 1e-4)

    def test_nearest_matches_dense_search(self):
        dense_t = np.linspace(0, 1, 20001)
        rng = np.random.default_rng(1)
        for c in CUBICS + [LINE, curves.line_to_cubic(LINE)]:
            dense = curves.evaluate(c, dense_t)
            for p in rng.uniform(-0.3, 0.6, (40, 2)):
                t, position, distance = curves.nearest(c, p)
                self.assertClose(curves.evaluate(c, t), position)
                best = np.linalg.norm(dense - p, axis=1).min()
                self.assertLessEqual(distance, best + 1e-12)
                self.assertGreater(distance, best - 1e-4)
        self.assertAlmostEqual(curves.nearest(POINT, (0.1, 0.4))[2], 0.3)

    def test_bounds(self):
        low, high = curves.bounds(LINE)
        self.assertClose([low, high], LINE)
        for c in CUBICS:
            low, high = curves.bounds(c)
            dense = curves.evaluate(c, np.linspace(0, 1, 20001))
            self.assertClose(low, dense.min(axis=0), 1e-7)
            self.assertClose(high, dense.max(axis=0), 1e-7)


if __name__ == "__main__":
    unittest.main()
