# SPDX-License-Identifier: Apache-2.0
"""Fit a strip to a curved edge without using a body axis."""
import unittest

import numpy as np

from designblender.core import meshing, placement, surface_placement


def strip():
    # A half tube, with a straight band sewn to its top. The middle
    # vertices of the band fall between the two rows of the tube.
    u = np.linspace(0, np.pi * .1, 17)
    flat = np.array([(x, y) for y in (0., .1, 0., .035) for x in u])
    n = len(u)
    faces = np.array([face for start in (0, 2*n) for i in range(start, start+n-1)
                      for face in ((i, i+1, i+n), (i+1, i+n+1, i+n))])
    owners = np.repeat([0, 1], 2*n)
    seam = meshing.SeamChain("join", np.arange(n, 2*n), np.arange(2*n, 3*n))
    mesh = meshing.GarmentMesh(['shell', 'band'], flat, owners, faces, owners[faces[:, 0]], [seam], {})
    angle = flat[:, 0] / .1
    positions = np.column_stack((.1*np.sin(angle), flat[:, 1], .1*np.cos(angle)))
    positions[owners == 1] = 0
    return mesh, positions


class SurfacePlacementTest(unittest.TestCase):
    def test_sewn_edge_folds_back_or_continues_out(self):
        mesh, positions = strip()
        chain, = mesh.chains
        before = positions.copy()
        for side, y, radius in [('OVER', .065, .104), ('UNDER', .065, .096), ('BESIDE', .139, .1)]:
            with self.subTest(side=side):
                fitted = surface_placement.fit(mesh, positions, mesh.chains, 1, side, .004)
                seam, free = np.split(fitted, 2)
                np.testing.assert_allclose(np.linalg.norm(seam - positions[chain.a], axis=1), .004)
                np.testing.assert_allclose(free[:, 1], y, atol=1e-9)
                np.testing.assert_allclose(np.hypot(free[:, 0], free[:, 2]), radius, atol=.00003)
                np.testing.assert_array_equal(positions, before)

    def test_turned_and_reversed_runs_place_the_same_band(self):
        mesh, positions = strip()
        chain, = mesh.chains
        split = [meshing.SeamChain('join', chain.b[8::-1], chain.a[8::-1]),
                 meshing.SeamChain('join', chain.a[8:], chain.b[8:])]
        turn = placement.rotation_matrix((1., -2., 3., .5))
        for side in ('OVER', 'UNDER', 'BESIDE'):
            start = surface_placement.fit(mesh, positions, mesh.chains, 1, side, .002)
            moved = surface_placement.fit(mesh, positions @ turn + 8, split, 1, side, .002)
            np.testing.assert_allclose(moved, start @ turn + 8, atol=1e-9)

    def test_no_partner(self):
        mesh, positions = strip()
        with self.assertRaisesRegex(placement.PlacementError, 'Sew'):
            surface_placement.fit(mesh, positions, [], 1, 'BESIDE', .002)
