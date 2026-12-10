# SPDX-License-Identifier: Apache-2.0
import math
import struct
import unittest
import zlib
from types import SimpleNamespace

import numpy as np

from designblender.core.document import Graphic
from designblender.export import texture_bake as bake


class TextureBakeTest(unittest.TestCase):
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
