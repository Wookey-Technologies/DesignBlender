# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import measure


def make_cylinder(radius=0.2, height=1.0, segs=32, rings=16, center=(0.0, 0.0, 0.0), closed=True):
    """Closed or open vertical cylinder mesh with known circumference and geodesics."""
    cx, cy, cz = center
    angles = np.linspace(0.0, math.tau, segs, endpoint=False)
    zs = np.linspace(cz, cz + height, rings + 1)
    verts = [[cx + radius * math.cos(a), cy + radius * math.sin(a), z] for z in zs for a in angles]
    tris = []
    for r in range(rings):
        for s in range(segs):
            s1 = (s + 1) % segs
            v00, v01 = r * segs + s, r * segs + s1
            v10, v11 = (r + 1) * segs + s, (r + 1) * segs + s1
            tris.append([v00, v01, v11])
            tris.append([v00, v11, v10])
    if closed:
        bot = len(verts)
        verts.append([cx, cy, cz])
        top = len(verts)
        verts.append([cx, cy, cz + height])
        for s in range(segs):
            s1 = (s + 1) % segs
            tris.append([bot, s1, s])
            tris.append([top, rings * segs + s, rings * segs + s1])
    return np.array(verts, dtype=float), np.array(tris, dtype=int)


def make_box(sx=0.4, sy=0.3, sz=0.6, center=(0.0, 0.0, 0.5)):
    """Closed axis-aligned box mesh."""
    cx, cy, cz = center
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    verts = np.array([
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
    ], dtype=float)
    tris = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return verts, tris


def make_notched_prism(radius=0.2, notch=0.08, height=1.0, segs=32):
    """Prism with an inward hollow on one side so tape length < surface length."""
    angles = np.linspace(0.0, math.tau, segs, endpoint=False)
    radii = np.full(segs, radius)
    radii[0] = radius - notch
    verts = [[r * math.cos(a), r * math.sin(a), z] for z in (0.0, height) for r, a in zip(radii, angles)]
    tris = []
    for s in range(segs):
        s1 = (s + 1) % segs
        tris.append([s, s1, segs + s1])
        tris.append([s, segs + s1, segs + s])
    return np.array(verts, dtype=float), np.array(tris, dtype=int)


def combine_meshes(*meshes):
    verts, tris, off = [], [], 0
    for v, t in meshes:
        verts.append(v)
        tris.append(t + off)
        off += len(v)
    return np.vstack(verts), np.vstack(tris)


def make_wrapped_cloth(radius, height, theta_start, theta_end, segs=24, rings=8, center=(0.0, 0.0, 0.0)):
    """Single unsewn or sewn strip wrapped around a vertical cylinder."""
    cx, cy, cz = center
    thetas = np.linspace(theta_start, theta_end, segs + 1)
    zs = np.linspace(cz, cz + height, rings + 1)
    verts = [[cx + radius * math.cos(a), cy + radius * math.sin(a), z] for z in zs for a in thetas]
    cols = segs + 1
    tris = []
    for r in range(rings):
        for s in range(segs):
            v00, v01 = r * cols + s, r * cols + s + 1
            v10, v11 = (r + 1) * cols + s, (r + 1) * cols + s + 1
            tris.append([v00, v01, v11])
            tris.append([v00, v11, v10])
    return np.array(verts, dtype=float), np.array(tris, dtype=int)


class NearestTriangleTest(unittest.TestCase):
    def test_surface_edge_and_vertex_weights_on_the_nearest_face(self):
        corners = np.array([[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                            [(0, 0, 3), (2, 0, 3), (0, 2, 3)]], float)
        for point, expected, weights in (
                ((.4, .6, 4), (.4, .6, 3), (.5, .2, .3)),
                ((1, -1, 4), (1, 0, 3), (.5, .5, 0)),
                ((3, -1, 4), (2, 0, 3), (0, 1, 0))):
            with self.subTest(point=point):
                face, foot, found = measure.nearest_triangle(point, corners)
                self.assertEqual(face, 1)
                np.testing.assert_allclose(foot, expected, atol=1e-14)
                np.testing.assert_allclose(found, weights, atol=1e-14)
                np.testing.assert_allclose(found @ corners[face], expected, atol=1e-14)


class BodyGirthTest(unittest.TestCase):
    def test_cylinder_and_box_girths(self):
        r = 0.18
        v, t = make_cylinder(radius=r, height=1.0, segs=64, rings=10)
        # Cut between rings.
        res = measure.body_girth(v, t, (0, 0, 0.53), (0, 0, 1), (r, 0, 0.53))
        expected = 2.0 * math.pi * r
        self.assertAlmostEqual(res.length, expected, delta=0.002)
        self.assertAlmostEqual(res.tape_length, res.length, places=5)

        # Cut directly through an existing ring of vertices (z = 0.50).
        on_ring = measure.body_girth(v, t, (0, 0, 0.5), (0, 0, 1), (r, 0, 0.5))
        self.assertAlmostEqual(on_ring.length, expected, delta=0.002)

        # Cut a box at a known perimeter 2 * (0.4 + 0.3) = 1.4 m.
        bv, bt = make_box(0.4, 0.3, 0.6, center=(0, 0, 0.5))
        box_res = measure.body_girth(bv, bt, (0, 0, 0.5), (0, 0, 1), (0.2, 0, 0.5))
        self.assertAlmostEqual(box_res.length, 1.4, places=5)
        self.assertAlmostEqual(box_res.tape_length, 1.4, places=5)

    def test_concave_hollow_gives_shorter_tape_length(self):
        v, t = make_notched_prism(radius=0.2, notch=0.08, height=1.0, segs=32)
        res = measure.body_girth(v, t, (0, 0, 0.5), (0, 0, 1), (0.12, 0, 0.5))
        self.assertLess(res.tape_length, res.length - 0.05)
        self.assertAlmostEqual(res.tape_length, 2.0 * math.pi * 0.2, delta=0.01)

    def test_two_separate_limbs_pick_nearest_loop(self):
        torso = make_cylinder(radius=0.16, height=1.0, segs=32, rings=8, center=(0.0, 0.0, 0.0))
        arm = make_cylinder(radius=0.05, height=1.0, segs=24, rings=8, center=(0.30, 0.0, 0.0))
        v, t = combine_meshes(torso, arm)
        torso_g = measure.body_girth(v, t, (0, 0, 0.5), (0, 0, 1), (0.16, 0, 0.5))
        arm_g = measure.body_girth(v, t, (0, 0, 0.5), (0, 0, 1), (0.35, 0, 0.5))
        self.assertAlmostEqual(torso_g.tape_length, 2 * math.pi * 0.16, delta=0.005)
        self.assertAlmostEqual(arm_g.tape_length, 2 * math.pi * 0.05, delta=0.005)

    def test_missing_loop_raises(self):
        v, t = make_box(0.4, 0.3, 0.6, center=(0, 0, 0.5))
        with self.assertRaises(measure.MeasureError):
            measure.body_girth(v, t, (0, 0, 5.0), (0, 0, 1), (0, 0, 5.0))
        with self.assertRaises(measure.MeasureError):
            measure.body_girth(v, t, (0, 0, 0.5), (0, 0, 0), (0.2, 0, 0.5))


class BodyLengthTest(unittest.TestCase):
    def test_helical_geodesic_on_cylinder_matches_analytic(self):
        r = 0.2
        v, t = make_cylinder(radius=r, height=1.0, segs=32, rings=16, closed=False)
        dtheta, dz = math.pi / 2.0, 0.6
        start = (r, 0.0, 0.2)
        end = (r * math.cos(dtheta), r * math.sin(dtheta), 0.2 + dz)
        res = measure.body_length(v, t, start, end)
        true_straight = math.hypot(r * math.sqrt(2.0), dz)
        true_surface = math.hypot(r * dtheta, dz)
        self.assertAlmostEqual(res.straight, true_straight, places=4)
        # Geodesic straightening recovers the polyhedral geodesic within 0.5% of the smooth cylinder.
        self.assertAlmostEqual(res.surface, true_surface, delta=0.005 * true_surface)
        self.assertGreater(res.surface, res.straight)

    def test_disconnected_surfaces_raise(self):
        c1 = make_cylinder(radius=0.1, height=0.5, segs=12, rings=4, center=(0, 0, 0))
        c2 = make_cylinder(radius=0.1, height=0.5, segs=12, rings=4, center=(1, 0, 0))
        v, t = combine_meshes(c1, c2)
        with self.assertRaises(measure.MeasureError):
            measure.body_length(v, t, (0.1, 0, 0.25), (1.1, 0, 0.25))


class GarmentGirthTest(unittest.TestCase):
    def test_sewn_panels_with_sleeve_ignore_sleeve_and_compute_ease(self):
        torso = make_cylinder(radius=0.15, height=1.0, segs=40, rings=8, center=(0.0, 0.0, 0.0))
        arm = make_cylinder(radius=0.05, height=1.0, segs=24, rings=8, center=(0.35, 0.0, 0.0))
        bv, bt = combine_meshes(torso, arm)

        # Two cloth panels around torso (separate vertices at seams 0 and pi, 1 mm gap) + sleeve on arm.
        r_cloth = 0.17
        front = make_wrapped_cloth(r_cloth, 0.8, 0.002, math.pi - 0.002, segs=20, rings=6, center=(0, 0, 0.1))
        back = make_wrapped_cloth(r_cloth, 0.8, math.pi + 0.002, math.tau - 0.002, segs=20, rings=6, center=(0, 0, 0.1))
        sleeve = make_wrapped_cloth(0.065, 0.8, 0.0, math.tau, segs=16, rings=6, center=(0.35, 0, 0.1))
        cv, ct = combine_meshes(front, back, sleeve)

        res = measure.garment_girth(bv, bt, cv, ct, (0, 0, 0.5), (0, 0, 1), (0.15, 0, 0.5))
        self.assertTrue(res.complete)
        expected_cloth = 2 * math.pi * r_cloth
        expected_body = 2 * math.pi * 0.15
        self.assertAlmostEqual(res.length, expected_cloth, delta=0.005)
        self.assertAlmostEqual(res.ease, expected_cloth - expected_body, delta=0.005)

    def test_open_front_reports_incomplete(self):
        bv, bt = make_cylinder(radius=0.15, height=1.0, segs=40, rings=8)
        # Open front cardigan leaves a ~40-degree gap at the front.
        cv, ct = make_wrapped_cloth(0.17, 0.8, 0.35, math.tau - 0.35, segs=32, rings=6, center=(0, 0, 0.1))
        res = measure.garment_girth(bv, bt, cv, ct, (0, 0, 0.5), (0, 0, 1), (0.15, 0, 0.5))
        self.assertFalse(res.complete)
        self.assertAlmostEqual(res.length, 0.17 * (math.tau - 0.70), delta=0.005)
        self.assertIsNotNone(res.ease)


class StretchMapTest(unittest.TestCase):
    def test_uniform_stretch_and_rotation_invariance(self):
        rest = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        tris = np.array([[0, 1, 2], [0, 2, 3]])
        # Scale by (1.20, 1.05) then apply a 3D rotation.
        theta = 0.7
        rot = np.array([[math.cos(theta), 0, math.sin(theta)],
                        [0, 1, 0],
                        [-math.sin(theta), 0, math.cos(theta)]])
        pos = np.column_stack([rest[:, 0] * 1.20, rest[:, 1] * 1.05, np.zeros(4)]) @ rot.T
        st = measure.stretch_map(rest, tris, pos)
        np.testing.assert_allclose(st.triangle_stretches, [[1.20, 1.05], [1.20, 1.05]], atol=1e-12)
        np.testing.assert_allclose(st.vertex_stretch, np.full(4, 1.20), atol=1e-12)

    def test_area_weighted_vertex_stretch(self):
        # Two triangles sharing edge (0, 2): tri 0 has area 0.5 (stretch 1.0), tri 1 has area 1.5 (stretch 1.2).
        rest = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-3.0, 0.0]])
        tris = np.array([[0, 1, 2], [0, 2, 3]])
        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-3.6, 0.0, 0.0]])
        st = measure.stretch_map(rest, tris, pos)
        np.testing.assert_allclose(st.triangle_stretches[0], [1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(st.triangle_stretches[1], [1.2, 1.0], atol=1e-12)
        expected_shared = (0.5 * 1.0 + 1.5 * 1.2) / 2.0
        self.assertAlmostEqual(st.vertex_stretch[0], expected_shared, places=12)
        self.assertAlmostEqual(st.vertex_stretch[2], expected_shared, places=12)


if __name__ == "__main__":
    unittest.main()
