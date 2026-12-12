# SPDX-License-Identifier: Apache-2.0
import time
import unittest

import numpy as np

from designblender.core.fit_map import Stretch, Surface, colors, interpolate
from fit_map_reference import Surface as ReferenceSurface


def cube():
    points = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    triangles = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
                          (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
                          (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    return points, triangles


def grid():
    x, y = np.meshgrid(np.arange(100), np.arange(100))
    rest = np.column_stack((x.ravel(), y.ravel())) * .005
    a = (x[:-1, :-1] + y[:-1, :-1] * 100).ravel()
    triangles = np.concatenate((np.column_stack((a, a + 1, a + 101)),
                                np.column_stack((a, a + 101, a + 100))))
    return rest, triangles


class StretchTest(unittest.TestCase):
    def setUp(self):
        self.rest = np.array(((0, 0), (1, 0), (0, 1)), float)
        self.triangles = np.array(((0, 1, 2),))
        self.map = Stretch(self.rest[self.triangles], self.triangles, [0])

    def check(self, matrix, expected):
        positions = self.rest @ np.asarray(matrix).T
        for mode, value in zip(('STRETCH', 'ALONG', 'ACROSS'), expected):
            np.testing.assert_allclose(self.map.measure(positions, mode), value, atol=1e-12)

    def test_uniform_along_across_and_compression(self):
        self.check(((1.2, 0), (0, 1.2), (0, 0)), (20, 20, 20))
        self.check(((1, 0), (0, 1.3), (0, 0)), (30, 30, 0))
        self.check(((1.1, 0), (0, 1), (0, 0)), (10, 0, 10))
        self.check(((.8, 0), (0, .8), (0, 0)), (-20, -20, -20))

    def test_shear_uses_principal_not_longest_grain_stretch(self):
        largest = (np.sqrt((3 + np.sqrt(5)) / 2) - 1) * 100
        self.check(((1, 1), (0, 1), (0, 0)), (largest, (np.sqrt(2) - 1) * 100, 0))

    def test_rotated_translated_and_3d_triangle(self):
        matrix = np.array(((.6, 0), (0, 1.3), (.8, 0)))
        positions = self.rest @ matrix.T + (300, -200, 50)
        np.testing.assert_allclose(self.map.measure(positions), 30, atol=1e-10)
        self.check(((0, -1.3), (1, 0), (0, 0)), (30, 30, 0))

    def test_rotated_grain_and_shrinkage_use_solver_metric(self):
        angle = .71
        rotation = np.array(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))))
        # The solver's metric is already in across/along coordinates.
        metric = (self.rest @ rotation) * (.9, .8)
        mapping = Stretch(metric[self.triangles], self.triangles, [0])
        positions = np.column_stack((self.rest, np.zeros(3)))
        for mode, expected in (('ALONG', 25), ('ACROSS', 100 / 9), ('STRETCH', 25)):
            np.testing.assert_allclose(mapping.measure(positions, mode), expected, atol=1e-12)

    def test_fit_is_matched_to_the_shown_rest_size(self):
        positions = np.column_stack((self.rest * .9, np.zeros(3)))
        np.testing.assert_allclose(self.map.measure(positions, scale=.75), 20, atol=1e-12)
        np.testing.assert_allclose(self.map.measure(positions), -10, atol=1e-12)
        # Baking Fit on Stop preserves the same result.
        baked = Stretch(self.rest[self.triangles] * .75, self.triangles, [0])
        np.testing.assert_allclose(baked.measure(positions), self.map.measure(positions, scale=.75))

    def test_rest_area_average_and_no_blending_between_pieces(self):
        rest = np.array(((0, 0), (1, 0), (0, 1), (-2, 0), (0, -2)), float)
        tris = np.array(((0, 1, 2), (0, 3, 4)))
        positions = np.column_stack((rest, np.zeros(5)))
        positions[3:] *= 1.5
        together = Stretch(rest[tris], tris, [0, 0])
        self.assertAlmostEqual(together.measure(positions)[0], 40)
        separate = Stretch(rest[tris], tris, [0, 1])
        values = separate.measure(positions)
        self.assertEqual(values[separate.corners[0, 0]], 0)
        self.assertEqual(values[separate.corners[1, 0]], 50)

    def test_degenerate_triangle_and_unused_point_are_neutral(self):
        mapping = Stretch(np.zeros((1, 3, 2)), self.triangles, [0])
        np.testing.assert_array_equal(mapping.measure(np.zeros((4, 3))), 0)

    def test_color_units_compression_limits_and_interpolated_pointer(self):
        palette = colors(np.array((-20, 0, 10, 20, 50)), 20)
        np.testing.assert_array_equal(palette[0], palette[1])
        np.testing.assert_array_equal(palette[3], palette[4])
        self.assertFalse(np.array_equal(palette[1], palette[2]))
        divergent = colors(np.array((-20, 0, 20)), 20, True)
        self.assertTrue(np.all(np.linalg.norm(np.diff(divergent[:, :3], axis=0), axis=1) > .3))
        self.assertEqual(interpolate(self.rest, np.array((.25, .5)), np.array((0, 20, 40))), 25)

    def test_ten_thousand_points_stay_within_five_milliseconds(self):
        rest, triangles = grid()
        mapping = Stretch(rest[triangles], triangles, np.zeros(len(triangles), int))
        positions = np.column_stack((rest * 1.1, np.zeros(len(rest))))
        for _ in range(5):
            mapping.measure(positions)
        samples = []
        for _ in range(20):
            start = time.process_time()
            mapping.measure(positions)
            samples.append(time.process_time() - start)
        seconds = np.median(samples)
        print(f'Fit map stretch: 10,000 points, median {seconds * 1000:.2f} ms', flush=True)
        self.assertLess(seconds, .005)


class DistanceTest(unittest.TestCase):
    def test_vectorized_surface_matches_original_on_body_variants(self):
        vertices, triangles = cube()
        vertices = vertices @ np.array(((1, .2, .1), (0, .8, .3), (.2, 0, 1.2))) + 1000
        multipart = np.concatenate((vertices, vertices + (4, 0, 0), vertices + (8, 0, 0)))
        parts = np.concatenate((triangles, triangles[:, ::-1] + 8, triangles[:-1] + 16))
        variants = ((vertices, triangles), (vertices, triangles[:-1]),
                    (vertices, np.concatenate((triangles[:-1], triangles[-1:, ::-1]))),
                    (vertices, triangles[:, ::-1]), (multipart, parts))
        points = np.random.default_rng(127).uniform(-2, 10, (60, 3)) + 1000
        for positions, faces in variants:
            with self.subTest(triangles=len(faces)):
                old, new = ReferenceSurface(positions, faces), Surface(positions, faces)
                np.testing.assert_array_equal(new.known, old.known)
                np.testing.assert_allclose(new.normals, old.normals, atol=2e-14)
                expected, known = old.measure(points)
                actual, actual_known = new.measure(points)
                np.testing.assert_allclose(actual, expected, atol=1e-12)
                np.testing.assert_array_equal(actual_known, known)

    def test_two_hundred_thousand_body_triangles_prepare_under_point_three_seconds(self):
        n = 320
        u, v = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(n) * 2 * np.pi / n)
        positions = np.column_stack(((2 + np.cos(v.ravel())) * np.cos(u.ravel()),
                                     (2 + np.cos(v.ravel())) * np.sin(u.ravel()), np.sin(v.ravel())))
        a = np.arange(n * n).reshape(n, n)
        b, c, d = np.roll(a, -1, axis=1), np.roll(a, -1, axis=0), np.roll(a, (-1, -1), (0, 1))
        triangles = np.concatenate((np.column_stack((a.ravel(), b.ravel(), d.ravel())),
                                    np.column_stack((a.ravel(), d.ravel(), c.ravel()))))
        samples = []
        for _ in range(3):
            start = time.process_time()
            surface = Surface(positions, triangles)
            samples.append(time.process_time() - start)
            self.assertTrue(surface.known.all())
        seconds = np.median(samples)
        print(f'Fit map body: {len(triangles):,} triangles, median {seconds * 1000:.2f} ms', flush=True)
        self.assertLess(seconds, .3)

    def test_outside_inside_surface_edges_vertices_and_reversed_winding(self):
        vertices, triangles = cube()
        points = np.array(((1.1, 0, 0), (.9, 0, 0), (1, 0, 0), (2, 2, 0),
                           (.9, .9, .9), (2, 2, 2)))
        expected = (.1, -.1, 0, np.sqrt(2), -.1, np.sqrt(3))
        for tri in (triangles, triangles[:, ::-1]):
            mapping = Surface(vertices, tri)
            values, known = mapping.measure(points)
            np.testing.assert_allclose(values, expected, atol=1e-10)
            self.assertTrue(known.all())
            np.testing.assert_array_equal(mapping.measure(points, mapping.nearest(points))[0], values)

    def test_open_body_and_inconsistent_winding_never_claim_inside(self):
        vertices, triangles = cube()
        for tri in (triangles[:-1], np.concatenate((triangles[:-1], triangles[-1:, ::-1]))):
            values, known = Surface(vertices, tri).measure(np.array(((.9, 0, 0), (1.1, 0, 0))))
            np.testing.assert_allclose(values, (.1, .1), atol=1e-10)
            self.assertFalse(known.any())

    def test_separate_meshes_keep_their_own_orientation_and_closedness(self):
        vertices, triangles = cube()
        all_points = np.concatenate((vertices, vertices + (4, 0, 0), vertices + (8, 0, 0)))
        all_tris = np.concatenate((triangles, triangles[:, ::-1] + 8, triangles[:-1] + 16))
        values, known = Surface(all_points, all_tris).measure(np.array(((.9, 0, 0), (4.9, 0, 0), (8.9, 0, 0))))
        np.testing.assert_allclose(values, (-.1, -.1, .1), atol=1e-10)
        np.testing.assert_array_equal(known, (True, True, False))

    def test_distance_is_in_world_meters_on_a_scaled_rotated_nonhuman_shape(self):
        vertices, triangles = cube()
        matrix = np.array(((0, 0, 2), (3, 0, 0), (0, .5, 0)))
        surface = Surface(vertices @ matrix.T + (10, -3, 2), triangles)
        points = np.array(((1.1, 0, 0), (.9, 0, 0))) @ matrix.T + (10, -3, 2)
        values, known = surface.measure(points)
        np.testing.assert_allclose(values, (.3, -.3), atol=1e-10)
        self.assertTrue(known.all())
