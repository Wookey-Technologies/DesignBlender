# SPDX-License-Identifier: Apache-2.0
import math
import struct
import unittest
import zlib
from types import SimpleNamespace

import numpy as np

from designblender.core.document import Graphic
from designblender.core.stitches import Segments
from designblender.export import texture_bake as bake


class TextureBakeTest(unittest.TestCase):
    def thread(self, positions, thickness, color=(1, 1, 1), ids=None, shape=(32, 32)):
        n = len(positions)
        data = Segments(np.array(positions, float), np.broadcast_to(thickness, (n,)),
                        np.broadcast_to(color, (n, 3)), np.array(ids or ['a'] * n))
        at, ink, alpha = bake.thread_layer(data, np.eye(2), np.zeros(2), shape)
        coverage = np.zeros(shape)
        coverage.ravel()[at] = alpha
        return coverage, ink

    def test_thin_diagonal_coverage_is_exact_capsule_area_at_every_pixel_phase(self):
        for width in (0.002, 0.03, 0.4, 2.3):
            for shift in (0, 0.17, 0.51, 0.93):
                a, b = np.array((3.1, 4.2)) + shift, np.array((23.7, 18.6)) + shift
                coverage, _ = self.thread([[a, b]], width)
                area = np.linalg.norm(b - a) * width + math.pi * (width / 2)**2
                self.assertAlmostEqual(coverage.sum(), area, delta=area * 1e-7)
                self.assertGreater(np.count_nonzero(coverage), 20)

    def test_round_cap_has_exact_quarter_circle_coverage(self):
        coverage, _ = self.thread([[(8, 8), (12, 8)]], 1)
        self.assertAlmostEqual(coverage[7, 7], math.pi / 16)
        self.assertAlmostEqual(coverage[8, 7], math.pi / 16)
        self.assertAlmostEqual(coverage[8, 8], .5)
        np.testing.assert_allclose(coverage[7:9, 8:12], .5)

    def test_shared_corner_unions_area_instead_of_blending_twice(self):
        positions = [[(8.1, 8.5), (8.5, 8.5)], [(8.5, 8.5), (8.5, 8.9)]]
        expected = 4 * .4 * .1 + (5 * math.pi / 4 - 1) * .1**2
        coverage, ink = self.thread(positions, .2, (.3, .6, .9))
        self.assertAlmostEqual(coverage[8, 8], expected, places=10)
        self.assertAlmostEqual(coverage.sum(), expected, places=10)
        np.testing.assert_allclose(ink.sum(axis=0), np.array((.3, .6, .9)) * expected)
        reversed_coverage, _ = self.thread([positions[1][::-1], positions[0][::-1]], .2)
        np.testing.assert_allclose(coverage, reversed_coverage, atol=1e-10)

    def test_split_and_duplicate_dashes_preserve_the_whole_round_line(self):
        whole, _ = self.thread([[(3.2, 4.4), (15.2, 10.4)]], 1.2)
        parts = [[(3.2, 4.4), (7.2, 6.4)], [(7.2, 6.4), (7.22, 6.41)],
                 [(7.22, 6.41), (15.2, 10.4)], [(7.2, 6.4), (3.2, 4.4)]]
        split, _ = self.thread(parts, 1.2)
        np.testing.assert_allclose(split, whole, atol=1e-9)

    def test_acute_and_short_corner_parts_match_independent_area_measurements(self):
        xy = (np.arange(1024) + .5) / 1024 + 8
        x, y = np.meshgrid(xy, xy)
        points = np.column_stack((x.ravel(), y.ravel()))
        joint = np.array([8.45, 8.55])
        for angle, length in ((.2, .6), (2.8, .03), (3.2, .6), (-.7, .03)):
            ends = [joint + .6 * np.array([math.cos(.7), math.sin(.7)]),
                    joint + length * np.array([math.cos(angle), math.sin(angle)])]
            positions = [[end, joint] for end in ends]
            coverage, _ = self.thread(positions, .34)
            inside = np.zeros(len(points), bool)
            for end in ends:
                arm = end - joint
                fraction = ((points - joint) @ arm / (arm @ arm)).clip(0, 1)
                distance = np.linalg.norm(points - joint - fraction[:, None] * arm, axis=1)
                inside |= distance < .17
            self.assertAlmostEqual(coverage[8, 8], inside.mean(), delta=.0001)

    def test_overlapping_rows_blend_in_drawing_order_in_linear_light(self):
        positions = [[(8.1, 8.5), (8.9, 8.5)]] * 2
        width = .2
        area = .8 * width + math.pi * (width / 2)**2
        coverage, ink = self.thread(positions, width, [(1, 0, 0), (0, 0, 1)], ['red', 'blue'])
        self.assertAlmostEqual(coverage[8, 8], 1 - (1 - area)**2)
        np.testing.assert_allclose(ink.sum(axis=0), (area * (1 - area), 0, area))
        _, reversed_ink = self.thread(positions, width, [(0, 0, 1), (1, 0, 0)], ['blue', 'red'])
        np.testing.assert_allclose(reversed_ink.sum(axis=0), (area, 0, area * (1 - area)))
        opaque, ink = self.thread(positions + positions[:1], [.2, 3, .2],
                                  [(1, 0, 0), (0, 1, 0), (0, 0, 1)], ['red', 'green', 'blue'])
        self.assertAlmostEqual(opaque[8, 8], 1)
        # The opaque middle row covers the red; the last thin blue row still blends.
        np.testing.assert_allclose(ink[np.flatnonzero(opaque.ravel()) == 8 * 32 + 8][0], (0, 1 - area, area))

    def test_thread_is_flat_above_prints_and_graphics_in_each_pieces_local_frame(self):
        local = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], float)
        uv = np.concatenate((local * .4 + (.05, .1), local * .4 + (.55, .1)))
        pieces = [SimpleNamespace(grain=angle) for angle in (0.2, 1.1)]
        looks = [bake.Look((0.2, .4, .6), self.image((.5, .5, .5, 1))) for _ in pieces]
        for look in looks:
            graphic = Graphic('a', 'a', None, (.5, .5), 0, 2, 2)
            look.graphics = [(graphic, self.image((1, 0, 0, 1), True))]
            look.thread = Segments(np.array([[[.2, .5], [.8, .5]]]), np.array([.02]),
                                   np.array([[.1, .7, .3]]), np.array(['a']))
        atlas = bake.bake(pieces, np.tile(local, (2, 1, 1)), np.array([0, 0, 1, 1]), uv, looks, 1024)
        expected = np.rint(bake.to_srgb(np.array([.1, .7, .3])) * 255)
        for offset in (0, 512):
            np.testing.assert_array_equal(atlas[307, 250 + offset], expected)
            np.testing.assert_array_equal(atlas[290, 250 + offset], (255, 0, 0))
            np.testing.assert_array_equal(atlas[305:310, 245 + offset:255 + offset],
                                          np.broadcast_to(expected, (5, 10, 3)))

    def test_thread_at_cloth_edge_keeps_coverage_when_texel_center_is_outside_cloth(self):
        uv = np.array([[[.1002, .1], [.4, .1], [.4, .4]], [[.1002, .1], [.4, .4], [.1002, .4]]])
        look = bake.Look((0, 0, 0))
        look.thread = Segments(np.array([[[.1003, .2], [.1003, .3]]]), np.array([.0001]),
                               np.ones((1, 3)), np.array(['a']))
        atlas = bake.bake([SimpleNamespace(grain=0)], uv, np.array([0, 0]), uv, [look], 1024)
        expected = round(float(bake.to_srgb(np.array(.0001 * 1024))) * 255)
        np.testing.assert_array_equal(atlas[250, 102], (expected,) * 3)

    def image(self, rgba, artwork=False):
        return bake.Image(np.array(rgba, np.float32).reshape(1, 1, 4).repeat(8, axis=0).repeat(8, axis=1), artwork)

    def test_tint_ignores_fabric_alpha_and_artwork_is_untinted_in_drawing_order(self):
        look = bake.Look((0.2, 0.4, 0.6), self.image((0.5, 0.25, 1, 0)))
        a = Graphic('a', 'a', None, (0, 0), 0.3, 4, 4)
        b = Graphic('b', 'b', None, (0, 0), -0.5, 4, 4)
        look.graphics = [(a, self.image((1, 0, 0, 0.5), True)), (b, self.image((0, 1, 0, 0.25), True))]
        actual = bake.colors(look, SimpleNamespace(grain=0.7), np.array([[0., 0.]]), 0.001)
        expected = ((np.array((0.1, 0.1, 0.6)) * 0.5 + (0.5, 0, 0)) * 0.75 + (0, 0.25, 0))
        np.testing.assert_allclose(actual[0], expected, atol=1e-7)

    def test_odd_sized_mips_preserve_area_average_and_fine_prints_do_not_alias(self):
        pixels = np.ones((64, 64, 4), np.float32)
        pixels[::2, :, :3] = 0
        image = bake.Image(pixels)
        uv = np.array([[0.17, 0.32], [0.9, 0.7]])
        np.testing.assert_allclose(image.sample(uv, np.eye(2) * 4, True)[:, :3], 0.5, atol=1e-7)
        # Odd dimensions must count edge samples rather than repeating their colors.
        pixels = np.zeros((3, 5, 4), np.float32)
        pixels[..., 3] = 1
        pixels[-1, -1, :3] = 1
        image = bake.Image(pixels)
        np.testing.assert_allclose(image.levels[1][0, 0, :3], 0)
        np.testing.assert_allclose(image.levels[-1][0, 0, :3], 1 / 15, atol=1e-7)

    def test_transparent_artwork_mips_do_not_leak_hidden_rgb(self):
        pixels = np.array([[(1, 0, 0, 1), (0, 1, 0, 0)]], np.float32)
        image = bake.Image(pixels, True)
        np.testing.assert_allclose(image.sample(np.array([[0.5, 0.5]]), np.eye(2), True)[0], (0.5, 0, 0, 0.5))

    def test_grain_mapping_offset_rotation_and_graphic_center_outside_piece(self):
        pixels = np.ones((2, 2, 4), np.float32)
        pixels[0, 0, :3] = (1, 0, 0)
        pixels[1, 0, :3] = (0, 1, 0)
        pixels[0, 1, :3] = (0, 0, 1)
        image = bake.Image(pixels)
        angle = 0.43
        c, s = math.cos(angle), math.sin(angle)
        mapping = np.array([[0, -2, 0.4], [2, 0, -0.1], [0, 0, 1]])
        look = bake.Look((0.5, 0.6, 0.7), image, mapping)
        point = np.array([[0.12, 0.18]])
        grain_uv = point @ np.array([[c, -s], [s, c]])
        uv = grain_uv @ mapping[:2, :2].T + mapping[:2, 2]
        expected = image.sample(uv, np.eye(2) * 0.001, True)[0, :3] * look.color
        np.testing.assert_allclose(bake.colors(look, SimpleNamespace(grain=angle), point, 0.001)[0], expected)
        graphic = Graphic('a', 'a', None, (-0.1, 0.18), 0.2, 0.8, 0.8)
        look.graphics = [(graphic, self.image((1, 0, 0, 1), True))]
        np.testing.assert_allclose(bake.colors(look, SimpleNamespace(grain=angle), point, 0.001)[0], (1, 0, 0))

    def test_holes_and_gaps_continue_the_nearest_fabric(self):
        def rectangle(x0, y0, x1, y1):
            return [[[x0, y0], [x1, y0], [x1, y1]], [[x0, y0], [x1, y1], [x0, y1]]]

        uv = np.array(rectangle(0.1, 0.1, 0.4, 0.2) + rectangle(0.1, 0.3, 0.4, 0.4)
                      + rectangle(0.1, 0.2, 0.2, 0.3) + rectangle(0.3, 0.2, 0.4, 0.3))
        look = bake.Look((0.5, 0, 0))
        atlas = bake.bake([SimpleNamespace(grain=0)], uv, np.zeros(len(uv), int), uv, [look], 1024)
        cloth = atlas[150, 150]
        self.assertGreater(cloth[0], 0)
        np.testing.assert_array_equal(atlas, np.broadcast_to(cloth, atlas.shape))

    def test_gaps_do_not_darken_edges_in_distant_views(self):
        def square(x):
            return [[[x, 0.1], [x + 0.2, 0.1], [x + 0.2, 0.9]], [[x, 0.1], [x + 0.2, 0.9], [x, 0.9]]]

        uv = np.array(square(0.1) + square(0.6))
        pieces = [SimpleNamespace(grain=0)] * 2
        red, blue = bake.Look((1, 0, 0)), bake.Look((0, 0, 1))
        atlas = bake.bake(pieces, uv, np.array([0, 0, 1, 1]), uv, [red, blue], 1024).astype(float)
        # Wherever the viewer averages 16 pixels, only the two fabrics may mix.
        small = atlas.reshape(64, 16, 64, 16, 3).mean(axis=(1, 3))
        self.assertGreater(small.sum(axis=2).min(), 253)
        np.testing.assert_array_equal(atlas[500, 90], (255, 0, 0))
        np.testing.assert_array_equal(atlas[500, 950], (0, 0, 255))

    def test_triangle_centers_holes_edge_extension_and_png_orientation(self):
        uv = np.array([[[0.1, 0.1], [0.4, 0.1], [0.1, 0.4]]])
        piece = SimpleNamespace(grain=0)
        atlas = bake.bake([piece], uv * 2, np.array([0]), uv, [bake.Look((0.25, 0.5, 0.75))], 1024)
        expected = np.rint(bake.to_srgb(np.array([0.25, 0.5, 0.75])) * 255)
        np.testing.assert_array_equal(atlas[150, 150], expected)
        np.testing.assert_array_equal(atlas[100, 150], expected)  # margin, below the edge
        np.testing.assert_array_equal(atlas[350, 350], expected)  # gaps continue the fabric
        self.assertAlmostEqual(bake.pixels_per_cm(uv * 2, uv, 1024), 5.12)
        encoded = bake.png(atlas)
        self.assertEqual(struct.unpack_from('>2I', encoded, 16), (1024, 1024))
        length = struct.unpack_from('>I', encoded, 33)[0]
        rows = zlib.decompress(encoded[41:41 + length])
        raw = np.frombuffer(rows, np.uint8).reshape(1024, 1024 * 3 + 1)
        np.testing.assert_array_equal(raw[:, 1:].reshape(1024, 1024, 3), atlas[::-1])
        with self.assertRaisesRegex(ValueError, '1024'):
            bake.bake([], [], [], [], [], 512)
