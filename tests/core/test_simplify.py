# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import simplify


def finish(generator):
    while True:
        try:
            next(generator)
        except StopIteration as done:
            return done.value


def panels(n=14, scale=1):
    x, y = np.meshgrid(np.linspace(0, 2, 2*n+1), np.linspace(0, 1, n+1))
    flat = np.column_stack((x.ravel(), y.ravel())) * scale
    points = np.column_stack((flat, .08*scale*np.sin(x.ravel()*np.pi)*np.sin(y.ravel()*np.pi)))
    a = (np.arange(n)[:, None]*(2*n+1) + np.arange(2*n)).ravel()
    tris = np.concatenate((np.column_stack((a, a+1, a+2*n+2)), np.column_stack((a, a+2*n+2, a+2*n+1))))
    chart = (points[tris].mean(axis=1)[:, 0] > scale).astype(int)
    index, first = simplify.corners(tris.ravel(), np.repeat(chart, 3), flat[tris].reshape(-1, 2))
    one = np.ones(len(tris))
    return simplify.Surface(index.reshape(-1, 3), tris.ravel()[first], flat[tris].reshape(-1, 2)[first], points,
                            one*2, one*2, one)


class SimplifyTest(unittest.TestCase):
    def test_sewn_charts_keep_area_borders_orientation_and_requested_counts(self):
        original = panels()
        levels = finish(simplify.levels(original, [800, 300, 100]))
        for surface, target in zip(levels, (800, 300, 100)):
            self.assertLessEqual(surface.count(), target)
            tris = surface.triangles
            p = surface.flat[tris]
            area = simplify.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])/2
            self.assertTrue((area > 0).all())
            self.assertAlmostEqual(area.sum(), 2, places=8)
            pairs, _, uses, _ = simplify.edges(surface.vertex[tris])
            self.assertTrue((uses <= 2).all())
            boundary = surface.points[pairs[uses == 1], :2]
            self.assertTrue(((np.isclose(boundary[..., 0], 0) | np.isclose(boundary[..., 0], 2)).all(axis=1)
                             | (np.isclose(boundary[..., 1], 0) | np.isclose(boundary[..., 1], 1)).all(axis=1)).all())
            # Each seam segment is shared by the two charts at exactly the same vertices.
            corners = surface.vertex[tris[:, simplify.SIDES].reshape(-1, 2)]
            seam = np.isclose(surface.points[corners, 0], 1).all(axis=1)
            _, counts = np.unique(np.sort(corners[seam], axis=1), axis=0, return_counts=True)
            self.assertTrue((counts == 2).all())
        np.testing.assert_array_equal(original.triangles, panels().triangles)

    def test_size_and_translation_do_not_change_the_reduction(self):
        base = panels(8)
        other = panels(8, .02)
        other.points += (12, -7, 3)
        a, = finish(simplify.levels(base, [180]))
        b, = finish(simplify.levels(other, [180]))
        self.assertLessEqual(a.count(), 180)
        self.assertLessEqual(b.count(), 180)
        for surface, scale in ((a, 1), (b, .02)):
            p = surface.flat[surface.triangles]
            self.assertAlmostEqual(simplify.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]).sum()/2, 2*scale**2)

    def test_impossible_budget_stops_with_valid_geometry(self):
        surface, = finish(simplify.levels(panels(5), [1]))
        self.assertGreater(surface.count(), 1)
        self.assertTrue(np.isfinite(surface.points).all())
        p = surface.flat[surface.triangles]
        self.assertTrue((simplify.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]) > 0).all())

    def test_contact_vertices_remain_when_other_areas_are_reduced(self):
        source = panels(8)
        locked = np.isclose(source.points[:, 0], .5)
        result, = finish(simplify.levels(source, [120], locked=locked))
        used = np.unique(result.vertex[result.triangles])
        self.assertTrue(np.isin(np.flatnonzero(locked), used).all())
        self.assertLess(result.count(), source.count())
        np.testing.assert_array_equal(result.points[locked], source.points[locked])
