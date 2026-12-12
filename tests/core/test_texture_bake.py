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

    def test_coverage_matches_the_area_of_a_stitch_at_any_angle(self):
        for width in (0.05, 0.4, 1, 2.3):
            for angle in np.linspace(0, math.pi, 13):
                for shift in (0, 0.17, 0.51):
                    with self.subTest(width=width, angle=angle, shift=shift):
                        arm = 10 * np.array((math.cos(angle), math.sin(angle)))
                        middle = np.array((16, 16)) + shift
                        coverage, _ = self.thread([[middle - arm, middle + arm]], width)
                        area = 20 * width + math.pi * (width / 2)**2
                        self.assertAlmostEqual(coverage.sum(), area, delta=area * .02)

    def test_a_dash_bent_into_short_parts_has_no_gaps_or_dark_joints(self):
        whole, _ = self.thread([[(3.2, 4.4), (15.2, 10.4)]], 1.2)
        points = [np.array((3.2, 4.4)) + t * np.array((12, 6)) for t in (0, .3, .302, .7, 1)]
        split, _ = self.thread(list(zip(points, points[1:])), 1.2)
        np.testing.assert_allclose(split, whole, atol=.03)
        corner, ink = self.thread([[(4, 8.5), (12.5, 8.5)], [(12.5, 8.5), (12.5, 16)]], .6, (.3, .6, .9))
        self.assertAlmostEqual(corner[8, 12], .6 - .3**2, delta=.1)
        np.testing.assert_allclose(ink.sum(axis=0), np.array((.3, .6, .9)) * corner.sum())

    def test_overlapping_rows_blend_in_drawing_order_in_linear_light(self):
        positions = [[(4, 8.5), (28, 8.5)]] * 2
        red, blue = (1, 0, 0), (0, 0, 1)
        for first, last in ((red, blue), (blue, red)):
            coverage, ink = self.thread(positions, .2, [first, last], ['first', 'last'])
            at = np.flatnonzero(coverage) == 8 * 32 + 16
            self.assertAlmostEqual(coverage[8, 16], .36, places=3)
            np.testing.assert_allclose(ink[at][0], .16 * np.array(first) + .2 * np.array(last), atol=1e-3)
        # An opaque middle row hides the one below it; the thin last row still blends.
        coverage, ink = self.thread(positions + positions[:1], [.2, 3, .2], [red, (0, 1, 0), blue], list('abc'))
        self.assertAlmostEqual(coverage[8, 16], 1)
        np.testing.assert_allclose(ink[np.flatnonzero(coverage) == 8 * 32 + 16][0], (0, .8, .2), atol=1e-3)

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

    def test_surface_images_share_print_frame_and_turn_normals_to_atlas_axes(self):
        uv = np.array([[[0., 0.], [1., 0.], [1., 1.]], [[0., 0.], [1., 1.], [0., 1.]]])
        p = SimpleNamespace(grain=.4, print_angle=math.pi / 2 - .4, print_x=.15, print_y=.2)
        pattern = np.ones((4, 4, 4), np.float32)
        pattern[:, :2, :3] = .2
        image = bake.Image(pattern)
        look = bake.Look((1, 1, 1), image, mapping=np.diag([2., 1., 1.]), roughness=.6,
                         normal=self.image((.8, .5, .9, 1)), roughness_image=image, opacity=image,
                         opacity_strength=.75, roughness_strength=.5)
        maps = bake.bake_maps([p], uv, np.zeros(2, int), uv, [look], 1024)
        for y, sample in ((.325, .2), (.575, 1.)):
            at = int(y * 1024), 500
            np.testing.assert_allclose(maps['color'][at][:3], bake.to_srgb(sample) * 255, atol=1)
            self.assertAlmostEqual(maps['color'][at][3], (1 + .75 * (sample - 1)) * 255, delta=1)
            np.testing.assert_allclose(maps['roughness'][at], (0, (.6 + sample) * 127.5, 0), atol=1)
            np.testing.assert_allclose(maps['normal'][at], (127.5, 204, 229.5), atol=1)
        self.assertEqual(bake.png(maps['color'])[25], 6)  # RGBA
        self.assertEqual(bake.png(maps['normal'])[25], 2)  # RGB
