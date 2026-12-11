# SPDX-License-Identifier: Apache-2.0
"""Include the body-free sample pattern test in the normal suite."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

source = Path(__file__).resolve().parents[2] / 'test-garments/test_pattern.py'
spec = importlib.util.spec_from_file_location('test_garment_pattern', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
TestGarmentsPatternTest = module.TestGarmentsPatternTest

spec = importlib.util.spec_from_file_location('garment_hood_pose', source.with_name('hood_pose.py'))
hood_pose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hood_pose)


class HoodMirrorTest(unittest.TestCase):
    def test_different_panel_meshes_interpolate_and_share_welded_targets(self):
        rest = np.array([(0, 0), (1, 0), (1, 1), (0, 1),
                         (0, 0), (-1, 0), (-1, 1), (0, 1), (-.4, .6)])
        mesh = SimpleNamespace(
            pieces=['left', 'right'], rest=rest, vertex_piece=np.array([0]*4 + [1]*5),
            triangles=np.array([(0, 1, 2), (0, 2, 3), (4, 5, 8), (5, 6, 8),
                                (6, 7, 8), (7, 4, 8)]),
            chains=[SimpleNamespace(a=np.array([0, 3]), b=np.array([4, 7]))])
        garment = SimpleNamespace(pieces=[SimpleNamespace(id=p, name='Hood ' + p) for p in mesh.pieces])
        x, y = rest.T
        left = mesh.vertex_piece == 0
        positions = np.column_stack((x + np.where(left, .2, -.4),
                                     np.where(left, 1 + 2*y, 3 + 4*y),
                                     np.where(left, 3*y + .1, 5*y + .3)))
        before = positions.copy()
        welded = np.array([0, 1, 2, 3, 0, 4, 5, 3, 6])
        ids, start, targets = hood_pose.mirror_targets(garment, mesh, positions, welded)
        np.testing.assert_array_equal(ids, [0, 1, 2, 3, 5, 6, 8])
        np.testing.assert_array_equal(start, before[ids])
        expected = np.column_stack((x + np.where(left, .3, -.3), 2 + 3*y, 4*y + .2))
        expected[[0, 3, 4, 7], 0] = 0
        np.testing.assert_allclose(targets, expected[ids], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(positions, before)
