# SPDX-License-Identifier: Apache-2.0
import math
import time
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


# Marching tetrahedra tables for building single closed connected body meshes.
_TETS = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]]
_TET_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
_TET_TRIS = {
    1: [[0, 1, 2]], 2: [[0, 4, 3]], 3: [[1, 2, 4], [1, 4, 3]], 4: [[1, 3, 5]],
    5: [[0, 3, 5], [0, 5, 2]], 6: [[0, 4, 5], [0, 5, 1]], 7: [[2, 4, 5]],
    8: [[2, 5, 4]], 9: [[0, 5, 4], [0, 1, 5]], 10: [[0, 5, 3], [0, 2, 5]],
    11: [[1, 5, 3]], 12: [[1, 4, 2], [1, 3, 4]], 13: [[0, 3, 4]], 14: [[0, 2, 1]],
}


def _body_primitives(kind="normal", angle=45.0, bend=0.0, leg_space=None,
                     shoulder_x=None, chest_widen=1.0):
    """Return signed-distance primitives, part names, bounding box, and height."""
    H = 1.1 if kind == "child" else 1.8
    hipz, trz, chestz, shz = 0.49, 0.51, 0.78, 0.79
    neck0, neck1, headz, headr = 0.81, 0.89, 0.938, (0.050, 0.058, 0.062)
    armlen, hiprx, chestrx, torsoys = 0.30, 0.092, 0.0966, 0.65
    shx = 0.14 if angle >= 70.0 else 0.115
    thigh, ankle, legx = 0.043, 0.022, 0.050
    armr, wristr, neckr = 0.032, 0.017, 0.033

    if kind == "wide_hips":
        hiprx, chestrx = 0.147, 0.085
        shx = 0.145 if angle >= 70.0 else 0.125
        thigh, legx = 0.054, 0.063
    elif kind == "large_chest":
        chestrx = 0.112
        shx = 0.15 if angle >= 70.0 else 0.125
    elif kind == "long_neck":
        chestz, shz, neck0, neck1, headz = 0.735, 0.75, 0.77, 0.90, 0.945
        headr = (0.046, 0.052, 0.055)
    elif kind == "child":
        hipz, trz, chestz, shz, neck0, neck1, headz = 0.38, 0.40, 0.69, 0.71, 0.74, 0.80, 0.895
        headr = (0.085, 0.090, 0.105)
        hiprx, chestrx = 0.10, 0.108
        shx = 0.155 if angle >= 70.0 else 0.135
        thigh, ankle, legx, armr, wristr, neckr, armlen = 0.049, 0.026, 0.058, 0.035, 0.022, 0.034, 0.25

    if leg_space is not None:
        legx = leg_space
    if shoulder_x is not None:
        shx = shoulder_x

    zs = np.array([trz - 0.07, trz - 0.04, trz, trz + 0.08, chestz - 0.05, chestz, chestz + 0.035, chestz + 0.065])
    rxs = np.array([0.35, 0.80, 1.0, 0.89, 1.0, 1.01, 0.80, 0.30]) * np.array([hiprx] * 4 + [chestrx] * 4)
    rings = []
    for i in range(len(zs) - 1):
        for t in np.linspace(0.0, 1.0, 3, endpoint=False):
            z = (1.0 - t) * zs[i] + t * zs[i + 1]
            rx = (1.0 - t) * rxs[i] + t * rxs[i + 1]
            rings.append((z, rx, rx * torsoys, 0.0))
    rings.append((zs[-1], rxs[-1], rxs[-1] * torsoys, 0.0))
    rings = np.array([
        (z, rx * (1.0 + (chest_widen - 1.0) * np.clip((z - 0.64) / 0.10, 0.0, 1.0)), ry, cy)
        for z, rx, ry, cy in rings
    ])

    prims = [
        ("Torso", ("loft", rings)),
        ("Shoulders", ("cap", np.array([-shx, 0.0, shz]), np.array([shx, 0.0, shz]), 0.036, 0.036, 1.0)),
        ("Neck", ("cap", np.array([0.0, 0.0, neck0]), np.array([0.0, 0.0, neck1]), neckr, neckr * 0.91, 1.0)),
        ("Head", ("ell", np.array([0.0, 0.008, headz]), np.array(headr))),
    ]
    if kind == "large_chest":
        for s in (-1.0, 1.0):
            prims.append(("Torso", ("ell", np.array([s * 0.048, 0.067, chestz - 0.025]),
                                    np.array([0.058, 0.088, 0.058]))))

    rad, bend_rad = math.radians(angle), math.radians(bend)
    for s, side in ((-1.0, "Right"), (1.0, "Left")):
        hip = np.array([s * legx, 0.0, hipz])
        ank = np.array([s * legx, -0.008, 0.055])
        prims.append((f"{side} Leg", ("cap", hip, ank, thigh, ankle, 1.0)))
        prims.append(("Foot", ("ell", np.array([s * legx, 0.030, 0.024]), np.array([0.028, 0.062, 0.024]))))
        p0 = np.array([s * shx, 0.0, shz])
        u = np.array([s * math.cos(rad), 0.0, -math.sin(rad)])
        elbow = p0 + 0.5 * armlen * u
        v = math.cos(bend_rad) * u + np.array([0.0, math.sin(bend_rad), 0.0])
        wrist = elbow + 0.5 * armlen * v
        if bend:
            prims.append((f"{side} Arm", ("cap", p0, elbow, armr, armr * 0.80, 1.0)))
            prims.append((f"{side} Arm", ("cap", elbow, wrist, armr * 0.80, wristr, 1.0)))
        else:
            prims.append((f"{side} Arm", ("cap", p0, wrist, armr, wristr, 1.0)))
        prims.append(("Hand", ("ell", wrist + 0.042 * v, np.array([0.028, 0.026, 0.028]))))

    max_x = max(shx + (armlen + 0.075) * abs(math.cos(rad)), float(rings[:, 1].max()) + 0.05)
    lo = np.array([-max_x, -0.18, 0.0])
    hi = np.array([max_x, 0.22 + (armlen * 0.5 * abs(math.sin(bend_rad))), headz + headr[2]])
    return prims, lo, hi, H


def _eval_primitives(prims, pts):
    """Evaluate signed distance for each primitive on an (N, 3) array of points."""
    out = []
    for _, desc in prims:
        kind = desc[0]
        if kind == "ell":
            _, center, radii = desc
            out.append((np.linalg.norm((pts - center) / radii, axis=1) - 1.0) * float(radii.min()))
        elif kind == "cap":
            _, a, b, r0, r1, ys = desc
            u = b - a
            length = float(np.linalg.norm(u))
            u = u / length
            ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            x_ax = ref - np.dot(ref, u) * u
            x_ax /= np.linalg.norm(x_ax)
            y_ax = np.cross(u, x_ax)
            q = pts - a
            z = q @ u
            zz = np.clip(z, 0.0, length)
            r = r0 + (r1 - r0) * (zz / length)
            out.append(np.sqrt((q @ x_ax) ** 2 + ((q @ y_ax) / ys) ** 2 + (z - zz) ** 2) - r)
        else:
            rings = desc[1]
            z = pts[:, 2]
            rx = np.interp(z, rings[:, 0], rings[:, 1])
            ry = np.interp(z, rings[:, 0], rings[:, 2])
            cy = np.interp(z, rings[:, 0], rings[:, 3])
            radial = (np.sqrt((pts[:, 0] / rx) ** 2 + ((pts[:, 1] - cy) / ry) ** 2) - 1.0) * np.minimum(rx, ry)
            out.append(np.maximum(radial, np.maximum(rings[0, 0] - z, z - rings[-1, 0])))
    return np.asarray(out)


def _fused_body(res=72, **spec):
    """Build a single closed, connected body mesh via marching tetrahedra."""
    prims, lo, hi, H = _body_primitives(**spec)
    step = 1.0 / res
    axes = [np.arange(a - 2.0 * step, b + 3.0 * step, step) for a, b in zip(lo, hi)]
    nx, ny, nz = (len(ax) for ax in axes)
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    grid = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    sdf = np.empty(len(grid))
    for start in range(0, len(grid), 50000):
        sdf[start:start + 50000] = _eval_primitives(prims, grid[start:start + 50000]).min(axis=0)

    idx = np.arange(len(grid)).reshape(nx, ny, nz)
    cubes = np.stack([
        idx[:-1, :-1, :-1], idx[1:, :-1, :-1], idx[:-1, 1:, :-1], idx[1:, 1:, :-1],
        idx[:-1, :-1, 1:], idx[1:, :-1, 1:], idx[:-1, 1:, 1:], idx[1:, 1:, 1:],
    ], axis=-1).reshape(-1, 8)
    vals = sdf[cubes]
    cubes = cubes[(vals.min(axis=1) < 0.0) & (vals.max(axis=1) >= 0.0)]

    tri_edges = []
    weights = np.array([1, 2, 4, 8])
    for tet in _TETS:
        ti = cubes[:, tet]
        cases = ((sdf[ti] < 0.0) * weights).sum(axis=1)
        for case, tris in _TET_TRIS.items():
            loc = ti[cases == case]
            if len(loc):
                for tri in tris:
                    tri_edges.append(np.sort(loc[:, _TET_EDGES[tri]].reshape(-1, 2), axis=1).reshape(-1, 3, 2))

    all_edges = np.concatenate(tri_edges).reshape(-1, 2)
    unique, inverse = np.unique(all_edges, axis=0, return_inverse=True)
    a, b = unique.T
    alpha = sdf[a] / (sdf[a] - sdf[b])
    verts_unit = grid[a] + alpha[:, None] * (grid[b] - grid[a])
    tris = inverse.reshape(-1, 3)

    names = [name for name, _ in prims]
    labels = np.argmin(_eval_primitives(prims, verts_unit), axis=0)
    parts = {name: verts_unit[[names[i] == name for i in labels]] * H for name in set(names)}
    return verts_unit * H, tris, parts, H


def _surface_clearance(guide, pts):
    """Minimum radial clearance (m) and count of vertices outside `guide` within its span."""
    origin = np.array(guide[1])
    axis = _axis_of(guide)
    length = guide[3]
    rel = pts - origin
    s = rel @ axis
    in_span = (s >= 0.0) & (s <= length)
    if not np.any(in_span):
        return None, 0
    s_in = s[in_span]
    rad = np.linalg.norm(rel[in_span] - np.outer(s_in, axis), axis=1)
    clear = (1.0 - s_in / length) * guide[4] + (s_in / length) * guide[5] - rad
    return float(clear.min()), int(np.count_nonzero(clear < -1e-7))


class BodyGuidesTest(unittest.TestCase):
    def test_hands_fit_beyond_wrist_guides_but_extra_branches_still_show(self):
        for angle in (0, 30, 54):
            with self.subTest(angle=angle):
                vertices, triangles = _synthetic_body(height=1., arm_angle_deg=angle)
                guides = body_guides.fit(vertices, triangles)
                for arm in guides[2:4]:
                    axis = _axis_of(arm)
                    hand = (vertices - arm[1]) @ axis > arm[3] + .01
                    vertices[hand] += .025 * axis
                body_guides.check_starter_fit(vertices, triangles, guides)

                # A branch out of the back still needs its own opening.
                branch = _capsule((0., .04, .64), (0., .32, .64), .04)
                with self.assertRaisesRegex(body_guides.GuideError, "opening") as error:
                    body_guides.check_starter_fit(*_merge_meshes([(vertices, triangles), branch]), guides)
                self.assertGreater(error.exception.missed[:, 1].min(), .1)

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

    def _assert_closed_connected(self, verts, tris):
        edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2), "Mesh is not closed manifold")
        adj = [[] for _ in range(len(verts))]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        seen, stack = {0}, [0]
        while stack:
            for nxt in adj[stack.pop()]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        self.assertEqual(len(seen), len(verts), "Mesh is not a single connected component")

    def test_hanging_arm_does_not_jump_to_leg(self):
        verts, tris, parts, H = _fused_body(angle=90.0, shoulder_x=0.125)
        self._assert_closed_connected(verts, tris)
        by_name = _guides_by_name(body_guides.fit(verts, tris))
        for name in ("Left Arm", "Right Arm"):
            g = by_name[name]
            end = np.array(g[1]) + g[3] * _axis_of(g)
            self.assertLess(g[3], 0.65)
            self.assertGreater(end[2], 0.78)
            self.assertLess(g[4], 0.12)
            self.assertLess(_axis_of(g)[2], -0.95)
            min_clear, outside = _surface_clearance(g, parts[name])
            self.assertEqual(outside, 0)
            self.assertGreater(min_clear, 0.015 * H)

    def test_t_pose_arms_do_not_absorb_torso(self):
        cases = [
            (dict(angle=0.0), 0.125),
            (dict(kind="large_chest", angle=0.0), 0.125),
            (dict(kind="long_neck", angle=0.0), 0.125),
            (dict(angle=0.0, bend=20.0), 0.145),
        ]
        for spec, max_r in cases:
            verts, tris, parts, H = _fused_body(**spec)
            self._assert_closed_connected(verts, tris)
            by_name = _guides_by_name(body_guides.fit(verts, tris))
            for name, side in (("Left Arm", 1.0), ("Right Arm", -1.0)):
                g = by_name[name]
                self.assertLess(g[4], max_r, f"{spec} {name} start radius inflated: {g[4]}")
                self.assertGreater(side * g[1][0], 0.15, f"{spec} {name} starts inside chest: {g[1]}")
                min_clear, outside = _surface_clearance(g, parts[name])
                self.assertEqual(outside, 0, f"{spec} {name} had vertices outside guide")
                self.assertGreater(min_clear, 0.015 * H)

    def test_touching_thighs_preserve_crotch_boundary(self):
        for leg_space in (0.034, 0.030):
            verts, tris, parts, H = _fused_body(leg_space=leg_space)
            self._assert_closed_connected(verts, tris)
            by_name = _guides_by_name(body_guides.fit(verts, tris))
            torso = by_name["Torso"]
            self.assertGreater(torso[1][2], 0.75)
            for name in ("Left Leg", "Right Leg"):
                g = by_name[name]
                self.assertGreater(g[1][2], 0.75, f"leg_space={leg_space} crotch dropped to {g[1][2]}")
                self.assertGreater(g[3], 0.65)
                min_clear, outside = _surface_clearance(g, parts[name])
                self.assertEqual(outside, 0)
                self.assertGreater(min_clear, 0.015 * H)

    def test_broad_chest_clears_torso_guide(self):
        verts, tris, parts, H = _fused_body(angle=0.0, shoulder_x=0.18, chest_widen=1.65)
        self._assert_closed_connected(verts, tris)
        torso = _guides_by_name(body_guides.fit(verts, tris))["Torso"]
        min_clear, outside = _surface_clearance(torso, parts["Torso"])
        self.assertEqual(outside, 0)
        self.assertGreater(min_clear, 0.015 * H)
        self.assertLess(max(torso[4], torso[5]), 0.42)

    def test_wide_hips_with_hanging_arms_succeeds(self):
        verts, tris, parts, H = _fused_body(kind="wide_hips", angle=90.0)
        self._assert_closed_connected(verts, tris)
        guides = body_guides.fit(verts, tris)
        self.assertEqual([g[0] for g in guides], list(body_guides.GUIDE_NAMES))
        garment = document.new_garment("WideHips")
        for item in guides:
            garment.guides.append(document.Guide(garment.new_id("guide"), *item))
        document.validate(garment)
        min_clear, outside = _surface_clearance(_guides_by_name(guides)["Torso"], parts["Torso"])
        self.assertEqual(outside, 0)
        self.assertGreater(min_clear, 0.015 * H)

    def test_malformed_inputs_raise_guide_error(self):
        verts, tris = _synthetic_body(height=1.8, arm_angle_deg=45.0)
        bad_inputs = [
            ([[0.0, 0.0, 0.0], [0.0, 0.0]], tris),
            ([["x", 0.0, 0.0]] * 12, tris),
            (None, tris),
            (verts.astype(complex) + 1j, tris),
            (verts, [[0, 1, 2], [0, 1]]),
            (verts, np.full((12, 3), np.nan)),
            (verts, np.full((12, 3), np.inf)),
            (verts, [["x", 0, 0]] * 12),
            (verts, [[10**100, 0, 0]] * 12),
            (verts, tris.astype(float) + 0.1),
        ]
        for bad_v, bad_t in bad_inputs:
            with self.assertRaises(body_guides.GuideError):
                body_guides.fit(bad_v, bad_t)

    def test_unwelded_dense_mesh_matches_welded_and_stays_fast(self):
        verts, tris, _, _ = _fused_body(res=72, angle=45.0)
        self._assert_closed_connected(verts, tris)
        v_flat = verts[tris.ravel()]
        t_flat = np.arange(len(v_flat)).reshape(-1, 3)

        welded = _guides_by_name(body_guides.fit(verts, tris))
        t0 = time.perf_counter()
        unwelded = _guides_by_name(body_guides.fit(v_flat, t_flat))
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 2.0)
        for name in body_guides.GUIDE_NAMES:
            gw, gu = welded[name], unwelded[name]
            np.testing.assert_allclose(gu[1], gw[1], atol=1e-4)
            np.testing.assert_allclose(_axis_of(gu), _axis_of(gw), atol=1e-4)
            self.assertAlmostEqual(gu[3], gw[3], delta=1e-4)
            self.assertAlmostEqual(gu[4], gw[4], delta=1e-4)
            self.assertAlmostEqual(gu[5], gw[5], delta=1e-4)


if __name__ == "__main__":
    unittest.main()
