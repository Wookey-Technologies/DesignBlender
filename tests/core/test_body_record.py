# SPDX-License-Identifier: Apache-2.0
import hashlib
import struct
import unittest

import numpy as np

from designblender.export.body_record import mesh_sha256


class BodyHashTest(unittest.TestCase):
    def test_world_positions_in_gltf_axes_then_little_endian_indices(self):
        positions = np.array([[1.123456789, 2, 3], [-4, 5, -6], [7, -8, 9]], dtype=">f8")
        triangles = np.array([[2, 0, 1]], dtype=">u4")
        raw = struct.pack("<9f3I", 1.123456789, 3, -2, -4, -6, -5, 7, 9, 8, 2, 0, 1)
        self.assertEqual(mesh_sha256(positions, triangles), hashlib.sha256(raw).hexdigest())

    def test_repeatable_but_one_vertex_or_triangle_changes_the_hash(self):
        positions = np.array([[1., 2, 3], [4, 5, 6], [7, 8, 9]])
        triangles = np.array([[0, 1, 2]])
        before = mesh_sha256(positions, triangles)
        self.assertEqual(mesh_sha256(positions.copy(), triangles.copy()), before)
        positions[1, 0] += 0.001
        self.assertNotEqual(mesh_sha256(positions, triangles), before)
        positions[1, 0] -= 0.001
        self.assertNotEqual(mesh_sha256(positions, triangles[:, ::-1]), before)

    def test_rounds_only_to_float32_and_preserves_input_order(self):
        positions = np.array([[1., 2, 3], [4, 5, 6], [7, 8, 9]])
        triangles = np.array([[0, 1, 2], [2, 1, 0]])
        before = mesh_sha256(positions, triangles)
        positions[0, 0] += 1e-10
        self.assertEqual(mesh_sha256(positions, triangles), before)
        self.assertNotEqual(mesh_sha256(positions, triangles[::-1]), before)
        self.assertNotEqual(mesh_sha256(positions[::-1], 2 - triangles), before)
