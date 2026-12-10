# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import body_guides, document, placement


def _merge_meshes(parts):
    """Combine a list of (vertices, triangles) closed meshes into one pair."""
    verts, tris = [], []
    offset = 0
    for v, t in parts:
        verts.append(np.asarray(v, dtype=float))
        tris.append(np.asarray(t, dtype=int) + offset)
        offset += len(v)
    return np.vstack(verts), np.vstack(tris)


def _ellipsoid(center, radii, n_lat=14, n_lon=20):
    """Closed triangulated ellipsoid."""
    center = np.asarray(center, dtype=float)
    rx, ry, rz = radii
    verts = [[0.0, 0.0, -rz]]
    for i in range(1, n_lat):
        phi = -0.5 * math.pi + math.pi * i / n_lat
        cp, sp = math.cos(phi), math.sin(phi)
        for j in range(n_lon):
            th = math.tau * j / n_lon
            verts.append([rx * cp * math.cos(th), ry * cp * math.sin(th), rz * sp])
    verts.append([0.0, 0.0, rz])
    verts = np.asarray(verts, dtype=float) + center

    tris = []
    # Bottom cap
    for j in range(n_lon):
        tris.append([0, 1 + (j + 1) % n_lon, 1 + j])
    # Middle rings
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([r0 + j, r0 + jn, r1 + jn])
            tris.append([r0 + j, r1 + jn, r1 + j])
    # Top cap
    top = len(verts) - 1
    last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        tris.append([top, last + j, last + (j + 1) % n_lon])
    return verts, np.asarray(tris, dtype=int)


def _capsule(p0, p1, r0, r1=None, ry_scale=1.0, n_seg=10, n_cap=5, n_lon=20):
    """Closed tapered capsule (optionally elliptical in local Y) from p0 to p1."""
    if r1 is None:
        r1 = r0
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    z_ax = vec / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_ax = ref - np.dot(ref, z_ax) * z_ax
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)

    # Build profile rings (z_local, rx, ry) from bottom cap pole to top cap pole.
    rings = []
    for i in range(1, n_cap):
        a = -0.5 * math.pi + 0.5 * math.pi * i / n_cap
        rings.append((r0 * math.sin(a), r0 * math.cos(a), r0 * ry_scale * math.cos(a)))
    for i in range(n_seg + 1):
        t = i / n_seg
        r = (1.0 - t) * r0 + t * r1
        rings.append((t * length, r, r * ry_scale))
    for i in range(1, n_cap):
        a = 0.5 * math.pi * i / n_cap
        rings.append((length + r1 * math.sin(a), r1 * math.cos(a), r1 * ry_scale * math.cos(a)))

    local = [[0.0, 0.0, -r0]]
    for z, rx, ry in rings:
        for j in range(n_lon):
            th = math.tau * j / n_lon
            local.append([rx * math.cos(th), ry * math.sin(th), z])
    local.append([0.0, 0.0, length + r1])
    local = np.asarray(local, dtype=float)
    basis = np.column_stack([x_ax, y_ax, z_ax])
    verts = local @ basis.T + p0

    n_rings = len(rings)
    tris = []
    for j in range(n_lon):
        tris.append([0, 1 + (j + 1) % n_lon, 1 + j])
    for i in range(n_rings - 1):
        a0 = 1 + i * n_lon
        a1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([a0 + j, a0 + jn, a1 + jn])
            tris.append([a0 + j, a1 + jn, a1 + j])
    top = len(verts) - 1
    last = 1 + (n_rings - 1) * n_lon
    for j in range(n_lon):
        tris.append([top, last + j, last + (j + 1) % n_lon])
    return verts, np.asarray(tris, dtype=int)


def _box(lo, hi):
    """Closed triangulated axis-aligned box."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=float)
    tris = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=int)
    return verts, tris


def _synthetic_body(height=1.8, arm_angle_deg=45.0, facing=1.0, offset=(0.0, 0.0, 0.0)):
    """Build a standing human figure from closed capsules and ellipsoids.

    `arm_angle_deg` is downward from horizontal: 0 is T-pose, 45 is A-pose,
    88 is hanging along the sides. `facing` is +1 (+Y) or -1 (-Y).
    """
    H = float(height)
    rad = math.radians(arm_angle_deg)
    parts = []

    # Elliptical torso (wider in X than deep in Y).
    torso_rx = 0.092 * H
    torso_ry_scale = 0.65
    parts.append(_capsule((0.0, 0.0, 0.51 * H), (0.0, 0.0, 0.78 * H),
                          torso_rx, torso_rx * 1.05, ry_scale=torso_ry_scale))

    # Shoulder bridge connecting torso to arm roots.
    x_sh = (0.140 if arm_angle_deg >= 70.0 else 0.115) * H
    z_sh = 0.79 * H
    parts.append(_capsule((-x_sh, 0.0, z_sh), (x_sh, 0.0, z_sh), 0.036 * H))

    # Neck and head.
    parts.append(_capsule((0.0, 0.0, 0.81 * H), (0.0, 0.0, 0.89 * H), 0.033 * H, 0.030 * H))
    parts.append(_ellipsoid((0.0, 0.008 * H * facing, 0.938 * H),
                            (0.050 * H, 0.058 * H, 0.062 * H)))

    # Legs (hip to ankle) and protruding feet.
    for side in (-1.0, 1.0):
        hip = (side * 0.050 * H, 0.0, 0.49 * H)
        ankle = (side * 0.050 * H, -0.008 * H * facing, 0.055 * H)
        parts.append(_capsule(hip, ankle, 0.043 * H, 0.022 * H))
        parts.append(_ellipsoid((side * 0.050 * H, 0.030 * H * facing, 0.024 * H),
                                (0.028 * H, 0.062 * H, 0.024 * H)))

    # Arms (shoulder to wrist) and wider hand bulbs.
    arm_len = 0.30 * H
    for side in (-1.0, 1.0):
        p_sh = np.array([side * x_sh, 0.0, z_sh])
        u = np.array([side * math.cos(rad), 0.0, -math.sin(rad)])
        p_wr = p_sh + arm_len * u
        parts.append(_capsule(p_sh, p_wr, 0.032 * H, 0.017 * H))
        hand_center = p_wr + 0.042 * H * u
        parts.append(_ellipsoid(hand_center, (0.028 * H, 0.026 * H, 0.028 * H)))

    verts, tris = _merge_meshes(parts)
    verts = verts + np.asarray(offset, dtype=float)
    return verts, tris


def _guides_by_name(guides):
    return {item[0]: item for item in guides}


def _axis_of(guide):
    return placement.rotation_matrix(guide[2])[:, 2]


def _local_x_of(guide):
    return placement.rotation_matrix(guide[2])[:, 0]


class BodyGuidesTest(unittest.TestCase):
    def _check_common_invariants(self, guides, height, expected_arm_angle_deg):
        self.assertEqual([g[0] for g in guides], list(body_guides.GUIDE_NAMES))

        # Every returned guide must build a valid document.Guide.
        garment = document.new_garment("Body")
        for item in guides:
            garment.guides.append(document.Guide(garment.new_id("guide"), *item))
        document.validate(garment)

        by_name = _guides_by_name(guides)

        # Torso and Neck: local +Z is world +Z, angle 0 (local +X) is world +X.
        for name in ("Torso", "Neck"):
            g = by_name[name]
            np.testing.assert_allclose(_axis_of(g), [0.0, 0.0, 1.0], atol=1e-12)
            np.testing.assert_allclose(_local_x_of(g), [1.0, 0.0, 0.0], atol=1e-12)
            local_y = placement.rotation_matrix(g[2])[:, 1]
            np.testing.assert_allclose(local_y, [0.0, 1.0, 0.0], atol=1e-12)

        # Limbs: local +X must be as close to world +Y as the axis allows.
        world_y = np.array([0.0, 1.0, 0.0])
        for name in ("Left Arm", "Right Arm", "Left Leg", "Right Leg"):
            g = by_name[name]
            z_ax = _axis_of(g)
            x_ax = _local_x_of(g)
            expected_x = world_y - np.dot(world_y, z_ax) * z_ax
            expected_x /= np.linalg.norm(expected_x)
            np.testing.assert_allclose(x_ax, expected_x, atol=1e-6)

        # Left is +X, Right is -X.
        self.assertGreater(by_name["Left Arm"][1][0], 0.0)
        self.assertLess(by_name["Right Arm"][1][0], 0.0)
        self.assertGreater(by_name["Left Leg"][1][0], 0.0)
        self.assertLess(by_name["Right Leg"][1][0], 0.0)

        # Leg axes run downward from hip to ankle.
        for name in ("Left Leg", "Right Leg"):
            g = by_name[name]
            self.assertLess(_axis_of(g)[2], -0.95)
            self.assertGreater(g[3], 0.30 * height)
            self.assertLess(g[3], 0.55 * height)
            # Thigh wider than ankle.
            self.assertGreater(g[4], g[5])

        # Arm axes match expected pose angle from shoulder to wrist.
        rad = math.radians(expected_arm_angle_deg)
        for name, side in (("Left Arm", 1.0), ("Right Arm", -1.0)):
            g = by_name[name]
            expected_axis = np.array([side * math.cos(rad), 0.0, -math.sin(rad)])
            dot = float(np.dot(_axis_of(g), expected_axis))
            self.assertGreater(dot, math.cos(math.radians(8.0)),
                               f"{name} axis {_axis_of(g)} vs expected {expected_axis}")
            self.assertGreater(g[3], 0.18 * height)
            self.assertLess(g[3], 0.42 * height)

        # Torso clears widest part of torso (~0.097*H + 0.02*H = 0.117*H)
        # and is NOT inflated by arms.
        torso = by_name["Torso"]
        self.assertGreater(torso[4], 0.105 * height)
        self.assertGreater(torso[5], 0.105 * height)
        self.assertLess(torso[4], 0.17 * height)
        self.assertLess(torso[5], 0.17 * height)
        self.assertGreater(torso[3], 0.25 * height)
        self.assertLess(torso[3], 0.45 * height)

        # Neck sits above torso and is narrower than torso.
        neck = by_name["Neck"]
        self.assertAlmostEqual(neck[1][2], torso[1][2] + torso[3], delta=0.02 * height)
        self.assertLess(neck[5], torso[5])

    def test_arms_straight_out_t_pose(self):
        verts, tris = _synthetic_body(height=1.8, arm_angle_deg=0.0)
        guides = body_guides.fit(verts, tris)
        self._check_common_invariants(guides, 1.8, expected_arm_angle_deg=0.0)

    def test_arms_45_degrees(self):
        verts, tris = _synthetic_body(height=1.8, arm_angle_deg=45.0)
        guides = body_guides.fit(verts, tris)
        self._check_common_invariants(guides, 1.8, expected_arm_angle_deg=45.0)

    def test_arms_hanging(self):
        verts, tris = _synthetic_body(height=1.8, arm_angle_deg=88.0)
        guides = body_guides.fit(verts, tris)
        self._check_common_invariants(guides, 1.8, expected_arm_angle_deg=88.0)

    def test_scales_proportionally_across_sizes(self):
        small_v, small_t = _synthetic_body(height=1.1, arm_angle_deg=45.0)
        large_v, large_t = _synthetic_body(height=2.2, arm_angle_deg=45.0)
        small = _guides_by_name(body_guides.fit(small_v, small_t))
        large = _guides_by_name(body_guides.fit(large_v, large_t))

        self._check_common_invariants(list(small.values()), 1.1, expected_arm_angle_deg=45.0)
        self._check_common_invariants(list(large.values()), 2.2, expected_arm_angle_deg=45.0)

        for name in body_guides.GUIDE_NAMES:
            gs, gl = small[name], large[name]
            np.testing.assert_allclose(gl[1], np.array(gs[1]) * 2.0, atol=1e-3)
            np.testing.assert_allclose(_axis_of(gl), _axis_of(gs), atol=1e-3)
            self.assertAlmostEqual(gl[3], gs[3] * 2.0, delta=1e-3)
            self.assertAlmostEqual(gl[4], gs[4] * 2.0, delta=1e-3)
            self.assertAlmostEqual(gl[5], gs[5] * 2.0, delta=1e-3)

    def test_facing_direction_invariance(self):
        fwd_v, fwd_t = _synthetic_body(height=1.7, arm_angle_deg=45.0, facing=1.0)
        back_v, back_t = _synthetic_body(height=1.7, arm_angle_deg=45.0, facing=-1.0)
        fwd = _guides_by_name(body_guides.fit(fwd_v, fwd_t))
        back = _guides_by_name(body_guides.fit(back_v, back_t))

        for name in body_guides.GUIDE_NAMES:
            gf, gb = fwd[name], back[name]
            self.assertAlmostEqual(gf[3], gb[3], delta=0.01)
            self.assertAlmostEqual(gf[4], gb[4], delta=0.01)
            self.assertAlmostEqual(gf[5], gb[5], delta=0.01)
            # X and Z locations match; Y mirrors.
            self.assertAlmostEqual(gf[1][0], gb[1][0], delta=0.01)
            self.assertAlmostEqual(gf[1][1], -gb[1][1], delta=0.01)
            self.assertAlmostEqual(gf[1][2], gb[1][2], delta=0.01)

    def test_torso_surface_clearance_and_no_arm_inflation(self):
        # Test all three poses: every torso vertex must lie inside the Torso guide
        # with clearance, while torso radius stays close to torso half-width + 2% H.
        H = 1.8
        for angle in (0.0, 45.0, 88.0):
            verts, tris = _synthetic_body(height=H, arm_angle_deg=angle)
            torso = _guides_by_name(body_guides.fit(verts, tris))["Torso"]
            loc = np.array(torso[1])
            length, r0, r1 = torso[3], torso[4], torso[5]
            # Vertices belonging to the torso cylinder (|x| <= torso max half-width).
            m = ((verts[:, 2] >= loc[2]) & (verts[:, 2] <= loc[2] + length)
                 & (np.abs(verts[:, 0]) <= 0.10 * H))
            pts = verts[m]
            u = (pts[:, 2] - loc[2]) / length
            r_guide = (1.0 - u) * r0 + u * r1
            r_pts = np.hypot(pts[:, 0] - loc[0], pts[:, 1] - loc[1])
            self.assertTrue(np.all(r_pts < r_guide), f"Torso vertex outside guide for angle={angle}")
            min_clear = float((r_guide - r_pts).min())
            self.assertGreater(min_clear, 0.015 * H)
            self.assertLess(max(r0, r1), 0.145 * H, f"Torso inflated by arms at angle={angle}")

    def test_translated_body(self):
        offset = (0.02, -0.3, 1.5)
        base_v, base_t = _synthetic_body(height=1.75, arm_angle_deg=45.0)
        moved_v, moved_t = _synthetic_body(height=1.75, arm_angle_deg=45.0, offset=offset)
        base = _guides_by_name(body_guides.fit(base_v, base_t))
        moved = _guides_by_name(body_guides.fit(moved_v, moved_t))
        for name in body_guides.GUIDE_NAMES:
            np.testing.assert_allclose(moved[name][1], np.array(base[name][1]) + offset, atol=1e-4)
            self.assertAlmostEqual(moved[name][3], base[name][3], delta=1e-4)

    def test_vertical_hanging_arms_and_unwelded_mesh(self):
        verts, tris = _synthetic_body(height=1.8, arm_angle_deg=90.0)
        guides = body_guides.fit(verts, tris)
        self._check_common_invariants(guides, 1.8, expected_arm_angle_deg=90.0)

        # Unwelded (flat-shaded) triangles with duplicated vertices must also fit.
        v_flat = verts[tris.ravel()]
        t_flat = np.arange(len(v_flat)).reshape(-1, 3)
        guides_flat = body_guides.fit(v_flat, t_flat)
        self._check_common_invariants(guides_flat, 1.8, expected_arm_angle_deg=90.0)

    def test_varied_builds_and_slanted_legs(self):
        H = 1.75
        for rx_hip, rx_chest, expect_taper_up in ((0.115, 0.080, False), (0.080, 0.112, True)):
            parts = [
                _capsule((0.0, 0.0, 0.50 * H), (0.0, 0.0, 0.78 * H),
                         rx_hip * H, rx_chest * H, ry_scale=0.68),
                _capsule((-0.14 * H, 0.0, 0.79 * H), (0.14 * H, 0.0, 0.79 * H), 0.036 * H),
                _capsule((0.0, 0.0, 0.81 * H), (0.0, 0.0, 0.89 * H), 0.032 * H, 0.030 * H),
                _ellipsoid((0.0, 0.0, 0.94 * H), (0.050 * H, 0.058 * H, 0.060 * H)),
            ]
            for s in (-1.0, 1.0):
                parts.append(_capsule((s * 0.055 * H, 0.0, 0.49 * H),
                                      (s * 0.085 * H, 0.0, 0.05 * H), 0.044 * H, 0.022 * H))
                p0 = np.array([s * 0.14 * H, 0.0, 0.79 * H])
                u = np.array([s * math.cos(math.radians(45.0)), 0.0, -math.sin(math.radians(45.0))])
                parts.append(_capsule(p0, p0 + 0.34 * H * u, 0.032 * H, 0.018 * H))
            verts, tris = _merge_meshes(parts)
            by_name = _guides_by_name(body_guides.fit(verts, tris))
            torso = by_name["Torso"]
            if expect_taper_up:
                self.assertGreater(torso[5], torso[4])
            else:
                self.assertGreater(torso[4], torso[5])
            # A-stance leg axis points slightly outward as it descends.
            self.assertGreater(_axis_of(by_name["Left Leg"])[0], 0.03)
            self.assertLess(_axis_of(by_name["Right Leg"])[0], -0.03)

    def test_rejects_non_body_meshes(self):
        # Empty mesh and malformed inputs
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(np.zeros((20, 2)), np.zeros((20, 3), dtype=int))
        bad_v, bad_t = _box((-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))
        bad_v[0, 0] = math.nan
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(bad_v, bad_t)
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(np.zeros((20, 3)), np.full((20, 3), 99, dtype=int))

        # Cube
        cube_v, cube_t = _box((-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(cube_v, cube_t)

        # Sphere
        sph_v, sph_t = _ellipsoid((0.0, 0.0, 1.0), (0.5, 0.5, 0.5))
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(sph_v, sph_t)

        # Single tall cylinder / capsule with human-like bounding box
        cyl_v, cyl_t = _capsule((0.0, 0.0, 0.1), (0.0, 0.0, 1.7), 0.20, 0.20)
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(cyl_v, cyl_t)

        # Two disconnected pillars (legs that never merge into a torso)
        pillars_v, pillars_t = _merge_meshes([
            _capsule((-0.15, 0.0, 0.1), (-0.15, 0.0, 1.7), 0.06, 0.06),
            _capsule((0.15, 0.0, 0.1), (0.15, 0.0, 1.7), 0.06, 0.06),
        ])
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(pillars_v, pillars_t)

        # Lying-down body (rotated 90 degrees about X)
        body_v, body_t = _synthetic_body(height=1.8, arm_angle_deg=45.0)
        lying_v = body_v[:, [0, 2, 1]]
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(lying_v, body_t)

        # Upside-down body
        upside_v = body_v.copy()
        upside_v[:, 2] = -upside_v[:, 2]
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(upside_v, body_t)

        # Armless body (legs + torso + neck + head, no arms)
        H = 1.8
        armless_v, armless_t = _merge_meshes([
            _capsule((0.0, 0.0, 0.51 * H), (0.0, 0.0, 0.78 * H), 0.092 * H, 0.095 * H, ry_scale=0.65),
            _capsule((0.0, 0.0, 0.81 * H), (0.0, 0.0, 0.89 * H), 0.033 * H, 0.030 * H),
            _ellipsoid((0.0, 0.0, 0.938 * H), (0.050 * H, 0.058 * H, 0.062 * H)),
            _capsule((-0.05 * H, 0.0, 0.49 * H), (-0.05 * H, 0.0, 0.05 * H), 0.043 * H, 0.022 * H),
            _capsule((0.05 * H, 0.0, 0.49 * H), (0.05 * H, 0.0, 0.05 * H), 0.043 * H, 0.022 * H),
        ])
        with self.assertRaises(body_guides.GuideError):
            body_guides.fit(armless_v, armless_t)


if __name__ == "__main__":
    unittest.main()
