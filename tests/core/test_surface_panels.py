# SPDX-License-Identifier: Apache-2.0
"""Panel shapes matter as much as the flattening error."""

from functools import lru_cache
import math
import unittest

import numpy as np

from designblender.core import curves, document, editing, flatten, sewing, surface_panels, surface_pattern
from surface_samples import grid, organic, tube
from test_checks import make_uv_sphere


@lru_cache(maxsize=None)
def pattern(name):
    vertices, triangles, normals = organic(name)
    result = surface_pattern.build(vertices, triangles, normals=normals)
    garment = document.new_garment(name)
    surface_pattern.add_to_garment(garment, result)
    return result, garment


class PanelShapeTest(unittest.TestCase):
    def assertEditable(self, result, garment):
        self.assertLessEqual(result.worst_stretch, .1)
        for piece in garment.pieces:
            size = float(np.linalg.norm(np.ptp(np.array(list(piece.points.values())), axis=0)))
            self.assertGreaterEqual(len(piece.outline), 4, piece.name)
            self.assertLessEqual(len(piece.outline), 12, piece.name)
            outline = []
            for edge in piece.outline:
                curve = editing.edge_curve(piece, edge)
                self.assertGreaterEqual(curves.length(curve), size * .02, piece.name)
                outline.extend(curves.flatten(curve, size * .001)[:-1])
            self.assertFalse(flatten.outline_crosses(outline), piece.name)
            self.assertTrue(surface_panels.good_shape(outline), piece.name)
        for seam in garment.seams:
            a, b = sewing.side_length(garment, seam.a), sewing.side_length(garment, seam.b)
            self.assertLessEqual(abs(a - b) / min(a, b), .01)

    def test_branch_neck_and_both_torsos_have_few_large_editable_panels(self):
        for name, low, high in (("Y", 4, 6), ("neck", 2, 5), ("torso", 2, 4), ("torso-posed", 2, 4)):
            with self.subTest(name=name):
                result, garment = pattern(name)
                self.assertGreaterEqual(len(result.charts), low)
                self.assertLessEqual(len(result.charts), high)
                self.assertEditable(result, garment)

    def test_sphere_has_matching_gores_and_cap_needs_at_most_four(self):
        vertices, triangles = make_uv_sphere(radius=.25, u_segs=24, v_segs=12)
        result = surface_pattern.build(vertices, triangles)
        self.assertGreaterEqual(len(result.charts), 6)
        self.assertLessEqual(len(result.charts), 8)
        areas = []
        for chart in result.charts:
            points = chart.flat.points[chart.boundary[0]]
            areas.append(abs(np.sum(points[:, 0] * np.roll(points[:, 1], 1)
                                    - points[:, 1] * np.roll(points[:, 0], 1))) / 2)
        self.assertLess(max(areas) / min(areas), 1.01)
        garment = document.new_garment("Sphere")
        surface_pattern.add_to_garment(garment, result)
        self.assertEditable(result, garment)
        cap = triangles[vertices[triangles].mean(axis=1)[:, 2] > .08]
        result = surface_pattern.build(vertices, cap)
        self.assertLessEqual(len(result.charts), 4)
        self.assertTrue(all(surface_pattern._good_panel(c, .1) for c in result.charts))

    def test_bent_tube_has_two_or_three_panels_and_straight_tube_stays_exact(self):
        vertices, triangles = tube(bend=1.2)
        result = surface_pattern.build(vertices, triangles)
        self.assertLessEqual(len(result.charts), 3)
        garment = document.new_garment("Bent tube")
        surface_pattern.add_to_garment(garment, result)
        self.assertEditable(result, garment)
        vertices, triangles = tube()
        result = surface_pattern.build(vertices, triangles)
        self.assertEqual(len(result.charts), 1)
        self.assertLess(result.worst_stretch, 1e-8)

    def test_trouser_panels_follow_source_mirror_symmetry(self):
        result, _ = pattern("Y")
        centers = np.array([result.positions[c.source].mean(axis=0) for c in result.charts])
        for i, chart in enumerate(result.charts):
            cloud = result.positions[chart.source]
            reflected = cloud * (-1, 1, 1)
            center = centers[i] * (-1, 1, 1)
            j = int(np.linalg.norm(centers - center, axis=1).argmin())
            other = result.charts[j]
            other_cloud = result.positions[other.source]
            nearest = np.argmin(np.sum((reflected[:, None] - other_cloud[None])**2, axis=2), axis=1)
            size = float(np.linalg.norm(np.ptp(cloud, axis=0)))
            self.assertLess(np.linalg.norm(reflected - other_cloud[nearest], axis=1).max(), size * .02)
            a, b = chart.flat.points, other.flat.points[nearest]
            a, b = a - a.mean(axis=0), b - b.mean(axis=0)
            u, _, vh = np.linalg.svd(a.T @ b)
            rotation = u @ vh
            self.assertLess(np.linalg.det(rotation), 0)
            self.assertLess(np.linalg.norm(a @ rotation - b, axis=1).max(), size * .02)

    def test_blob_has_simple_panels_without_small_pole_caps(self):
        result, garment = pattern("blob")
        self.assertEqual(len(result.charts), 8)
        self.assertEditable(result, garment)

    def test_shape_rules_reject_hooks_branches_thin_necks_and_slivers(self):
        bad = [
            [(0, 0), (1, 0), (1, .01), (0, .01)],
            [(0, 0), (1, 0), (1, .2), (.2, .2), (.2, .8), (1, .8), (1, 1), (0, 1)],
            [(0, 0), (.4, 0), (.4, .4), (.6, .4), (.6, 0), (1, 0), (1, 1), (.6, 1), (.6, .6), (.4, .6), (.4, 1), (0, 1)],
            [(0, 0), (1, 0), (1, .2), (.6, .2), (.6, .8), (1, .8), (1, 1), (0, 1), (0, .8), (.4, .8), (.4, .2), (0, .2)],
        ]
        x = np.linspace(0, 1, 31)
        zigzag = np.column_stack([x, .8 + .08 * (-1.)**np.arange(len(x))])
        bad.append(np.r_[[(0, 0), (1, 0)], zigzag[::-1]])
        y = np.linspace(-1, 1, 81)
        half_width = 1 - .75 * np.exp(-(y / .15)**2)
        bad.append(np.r_[np.column_stack([half_width, y]), np.column_stack([-half_width[::-1], y[::-1]])])
        for outline in bad:
            with self.subTest(outline=outline):
                self.assertFalse(surface_panels.good_shape(outline))
        self.assertTrue(surface_panels.good_shape([(0, 0), (1, 0), (1, 1), (0, 1)]))

    def test_boundary_smoothing_stays_on_surface_and_keeps_marked_corners(self):
        vertices, triangles = grid(20)
        selected = triangles[vertices[triangles].mean(axis=1)[:, 0] < .3 + vertices[triangles].mean(axis=1)[:, 1] * .4]
        chart = surface_pattern._open(selected, np.arange(len(selected)), set())
        loops = [chart.source[l] for l in chart.boundary]
        seams = {(int(loops[0][0]), int(loops[0][1]))}
        normals = np.tile((0., 0., 1.), (len(vertices), 1))
        result = surface_panels.smooth_boundary(vertices, selected, normals, loops, seams)
        marked = sorted({v for edge in seams for v in edge})
        np.testing.assert_array_equal(result[marked], vertices[marked])
        np.testing.assert_array_equal(result[:, 2], 0)
        self.assertLess(np.linalg.norm(result - vertices, axis=1).max(), .05)
        self.assertGreater(np.linalg.norm(result - vertices), .001)
        before, after = vertices[selected], result[selected]
        self.assertTrue((np.cross(after[:, 1] - after[:, 0], after[:, 2] - after[:, 0])[:, 2] > 0).all())
        np.testing.assert_array_equal(vertices[selected], before)


if __name__ == "__main__":
    unittest.main()
