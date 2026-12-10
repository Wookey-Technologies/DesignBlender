# SPDX-License-Identifier: Apache-2.0
import time
import unittest

import numpy as np

from designblender.core import bands


def square(x0, y0, x1, y1):
    return np.array([[(x0, y0), (x1, y0), (x1, y1)], [(x0, y0), (x1, y1), (x0, y1)]], dtype=float)


# A square with a square hole in the middle, as tessellation would give it.
RING = np.concatenate([square(0, 0, 1, .4), square(0, .6, 1, 1), square(0, .4, .4, .6), square(.6, .4, 1, .6)])


def covered(points, triangles):
    """Which points are inside any of the triangles, whatever their winding."""
    result = np.zeros(len(points), bool)
    for a, b, c in triangles:
        sides = [np.cross(np.append(q - p, 0), np.column_stack([points - p, np.zeros(len(points))]))[:, 2]
                 for p, q in ((a, b), (b, c), (c, a))]
        result |= np.all([s >= 0 for s in sides], axis=0) | np.all([s <= 0 for s in sides], axis=0)
    return result


def distance(points, path):
    best = np.full(len(points), np.inf)
    for a, b in zip(path, path[1:]):
        t = np.clip((points - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        best = np.minimum(best, np.linalg.norm(points - a - t[:, None] * (b - a), axis=1))
    return best


class BandsTest(unittest.TestCase):
    def test_clipped_area(self):
        def area(triangles):
            u, v = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            return np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2
        cloth = square(0, 0, 1, 1)
        self.assertAlmostEqual(area(bands.clip_triangles(square(.5, .5, 2, 2), cloth)), .25)
        self.assertAlmostEqual(area(bands.clip_triangles(square(-1, -1, 2, 2), RING)), .96)
        self.assertAlmostEqual(area(bands.clip_triangles(square(.2, .2, .3, .3)[:, ::-1], cloth[:, ::-1])), .01)
        self.assertEqual(len(bands.clip_triangles(square(2, 2, 3, 3), cloth)), 0)
        self.assertEqual(len(bands.clip_triangles(np.empty((0, 3, 2)), cloth)), 0)

    def test_band_covers_the_cloth_within_its_width_and_nothing_else(self):
        angles = np.linspace(0, np.pi, 40)
        paths = {
            "arc": np.column_stack([.5 + .3 * np.cos(angles), .3 + .3 * np.sin(angles)]),
            "corner": np.array([(.2, .2), (.8, .25), (.3, .5)]),
            "turns back": np.array([(.2, .5), (.8, .5), (.5, .5)]),
            "edge": np.array([(0., 0.), (1., 0.)]),
        }
        points = np.random.default_rng(1).uniform(-.1, 1.1, (4000, 2))
        on_cloth = covered(points, RING)
        for name, path in paths.items():
            with self.subTest(name):
                result = covered(points, bands.band(path, .12, RING))
                away = distance(points, path)
                self.assertFalse(result[~on_cloth].any())
                self.assertFalse(result[away > .12 + 1e-9].any())
                # Round ends and bends are drawn with straight sides, so allow 4 mm there.
                self.assertTrue(result[on_cloth & (away < .12 - .004)].all())

    def test_dashes_are_cut_at_the_cloth(self):
        cut = bands.clip_segments([[(-.1, .2), (.9, .2)], [(2, 2), (3, 2)]], [[(0, 0), (1, 0), (0, 1)]])
        np.testing.assert_allclose(cut, [[(0, .2), (.8, .2)]], atol=1e-12)
        cut = bands.clip_segments([[(0, .5), (1, .5)]], RING)
        self.assertAlmostEqual(np.linalg.norm(cut[:, 1] - cut[:, 0], axis=1).sum(), .8)

    def test_rails_and_points_on_cloth(self):
        dashes, middles = bands.rails([(0, 0), (1, 0)], .1, RING)
        np.testing.assert_allclose(dashes[..., 1], .1)
        np.testing.assert_allclose(middles, [(.5, -.1), (.5, .1)])
        self.assertEqual([bands.is_on(m, RING) for m in middles], [False, True])
        self.assertFalse(bands.is_on((.5, .5), RING))

    def test_speed(self):
        angles = np.linspace(0, np.pi, 60)
        path = np.column_stack([.5 + .4 * np.cos(angles), .1 + .4 * np.sin(angles)])
        ring = np.linspace(0, 2 * np.pi, 301)
        rim = np.column_stack([.5 + .5 * np.cos(ring), .5 + .5 * np.sin(ring)])
        cloth = np.stack([np.full((300, 2), .5), rim[:-1], rim[1:]], axis=1)
        started = time.perf_counter()
        bands.band(path, .03, cloth)
        self.assertLess(time.perf_counter() - started, 0.5)


if __name__ == "__main__":
    unittest.main()
