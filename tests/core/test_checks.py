# SPDX-License-Identifier: Apache-2.0
import math
import time
import unittest

import numpy as np

from designblender.core import checks
from designblender.core.document import Seam, Span, new_garment
from designblender.core.meshing import SeamChain
from samples import add_rectangle
from test_measure import make_cylinder


def make_uv_sphere(radius=0.2, u_segs=24, v_segs=16, center=(0.0, 0.0, 0.0)):
    cx, cy, cz = center
    verts = [[cx, cy, cz - radius]]
    for iv in range(1, v_segs):
        phi = -math.pi / 2 + math.pi * iv / v_segs
        cp, sp = math.cos(phi), math.sin(phi)
        for iu in range(u_segs):
            th = math.tau * iu / u_segs
            verts.append([cx + radius * cp * math.cos(th), cy + radius * cp * math.sin(th), cz + radius * sp])
    verts.append([cx, cy, cz + radius])
    tris = []
    for iu in range(u_segs):
        iu1 = (iu + 1) % u_segs
        tris.append([0, 1 + iu1, 1 + iu])
    for iv in range(v_segs - 2):
        r0, r1 = 1 + iv * u_segs, 1 + (iv + 1) * u_segs
        for iu in range(u_segs):
            iu1 = (iu + 1) % u_segs
            tris.append([r0 + iu, r0 + iu1, r1 + iu1])
            tris.append([r0 + iu, r1 + iu1, r1 + iu])
    top = len(verts) - 1
    last = 1 + (v_segs - 2) * u_segs
    for iu in range(u_segs):
        iu1 = (iu + 1) % u_segs
        tris.append([top, last + iu, last + iu1])
    return np.array(verts, dtype=float), np.array(tris, dtype=int)


def make_grid_sheet(nx, ny, origin=(0.0, 0.0, 0.0), u_vec=(0.2, 0.0, 0.0), v_vec=(0.0, 0.2, 0.0)):
    o, u, v = np.asarray(origin, float), np.asarray(u_vec, float), np.asarray(v_vec, float)
    us = np.linspace(0.0, 1.0, nx + 1)
    vs = np.linspace(0.0, 1.0, ny + 1)
    verts = np.array([o + a * u + b * v for b in vs for a in us], dtype=float)
    cols = nx + 1
    tris = []
    for j in range(ny):
        for i in range(nx):
            v00, v01 = j * cols + i, j * cols + i + 1
            v10, v11 = (j + 1) * cols + i, (j + 1) * cols + i + 1
            tris.append([v00, v01, v11])
            tris.append([v00, v11, v10])
    return verts, np.array(tris, dtype=int)


def make_two_piece_tube(radius=0.22, height=0.5, segs=12, rings=8, flip_back=False, gap=0.0):
    """Two half-cylinder cloth pieces sewn into a tube (front CCW outward)."""
    cols = segs + 1
    zs = np.linspace(0.25, 0.25 + height, rings + 1)
    # Piece A: angle -pi/2 .. +pi/2 (left to right around front)
    a_ang = np.linspace(-math.pi / 2, math.pi / 2, cols)
    a_verts = np.array([[radius * math.cos(th), radius * math.sin(th), z] for z in zs for th in a_ang])
    # Piece B: angle +pi/2 .. 3*pi/2 (around back)
    b_ang = np.linspace(math.pi / 2, 1.5 * math.pi, cols)
    b_verts = np.array([[radius * math.cos(th), radius * math.sin(th) + gap, z] for z in zs for th in b_ang])

    def grid_tris(off, reverse=False):
        out = []
        for r in range(rings):
            for s in range(segs):
                v00, v01 = off + r * cols + s, off + r * cols + s + 1
                v10, v11 = off + (r + 1) * cols + s, off + (r + 1) * cols + s + 1
                if reverse:
                    out.extend(([v00, v11, v01], [v00, v10, v11]))
                else:
                    out.extend(([v00, v01, v11], [v00, v11, v10]))
        return out

    off = len(a_verts)
    pos = np.vstack([a_verts, b_verts])
    tris = np.array(grid_tris(0, False) + grid_tris(off, flip_back), dtype=int)
    # Right seam (theta=+pi/2): A col `segs` <-> B col `0`
    # Left seam (theta=-pi/2): A col `0` <-> B col `segs`
    a_right = np.array([r * cols + segs for r in range(rings + 1)])
    b_right = np.array([off + r * cols + 0 for r in range(rings + 1)])
    a_left = np.array([r * cols + 0 for r in range(rings + 1)])
    b_left = np.array([off + r * cols + segs for r in range(rings + 1)])
    chains = [SeamChain("seam-1", a_right, b_right), SeamChain("seam-2", a_left, b_left)]
    return pos, tris, chains


class BodyPenetrationTest(unittest.TestCase):
    def test_miniature_shell_normals_stay_outward_far_from_the_origin(self):
        points, faces = make_uv_sphere(.015, center=(20.,) * 3)
        points = points.astype(np.float32)
        for triangles in (faces, faces[:, ::-1]):
            normals = checks._body_normals(points, triangles)[0]
            outward = points[triangles].mean(axis=1) - 20.
            self.assertTrue((np.sum(normals * outward, axis=1) > 0).all())

    def test_folded_remesh_sliver_does_not_report_exterior_cloth_inside(self):
        # Opposite normals on a zero-volume fin used to normalize roundoff.
        vertices = np.array([
            [.00029778757016174495, .17401334643363953, 1.1202151775360107],
            [-.0008157692500390112, .1743803471326828, 1.1302424669265747],
            [-.0002977890253532678, .17401334643363953, 1.1202151775360107],
            [.0008157711126841605, .1743803471326828, 1.1302424669265747],
            [-1,-1,0], [1,-1,0], [0,.6,2], [0,.5,2]])
        triangles = np.array([[1,3,0], [3,2,0], [0,2,1], [2,3,1],
                              [4,6,5], [4,5,7], [4,7,6], [5,6,7]])
        points = np.array([[.00331207,.1873844,1.1200315], [0,-.225,1]])
        for perturbation in (0., -1e-15):
            with self.subTest(perturbation=perturbation):
                perturbed = vertices.copy()
                perturbed[0, 1] += perturbation
                finding = checks.check_body_penetration(perturbed, triangles, points)
                np.testing.assert_array_equal(finding.vertices, [1])

    def test_sheet_pushed_into_sphere(self):
        sv, st = make_uv_sphere(radius=0.20, u_segs=32, v_segs=20)
        # Sheet at x = 0.16 (4 cm inside the sphere at center) spanning y, z in [-0.25, 0.25].
        cv, _ = make_grid_sheet(10, 10, origin=(0.16, -0.25, -0.25),
                                u_vec=(0.0, 0.50, 0.0), v_vec=(0.0, 0.0, 0.50))
        res = checks.check_body_penetration(sv, st, cv)
        self.assertGreater(res.count, 0)
        self.assertAlmostEqual(res.detail["deepest"], 0.04, delta=0.003)

        # Sheet just outside (0.2 mm clearance, less than 0.6 mm cloth thickness) is NOT a failure.
        outside = np.array([[0.2002, 0.0, 0.0], [0.2005, 0.0, 0.0], [0.25, 0.0, 0.0]])
        ok = checks.check_body_penetration(sv, st, outside)
        self.assertEqual(ok.count, 0)

    def test_open_body_mesh_ignores_points_past_open_rim(self):
        bv, bt = make_cylinder(radius=0.18, height=0.8, segs=32, rings=8, center=(0, 0, 0), closed=False)
        pts = np.array([
            [0.14, 0.0, 0.40],   # clearly inside the open torso wall (4 cm deep)
            [0.05, 0.0, 0.90],   # 10 cm above the open top rim -> outside!
            [0.185, 0.0, 0.40],  # 5 mm outside the wall -> outside!
        ])
        res = checks.check_body_penetration(bv, bt, pts)
        self.assertEqual(res.count, 1)
        self.assertEqual(res.vertices.tolist(), [0])
        self.assertAlmostEqual(res.detail["deepest"], 0.04, delta=0.003)


class ClothCrossingTest(unittest.TestCase):
    def test_edge_just_outside_a_miniature_face_is_clear(self):
        triangles = np.arange(6).reshape(2, 3)
        for size in (.01, .0001):
            for offset, count in ((-2e-5, 0), (0., 2), (2e-5, 2)):
                with self.subTest(size=size, offset=offset):
                    # One upright edge passes the middle of the horizontal border.
                    points = size * np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0),
                                              (.5, offset, -1), (.5, offset, 1), (.5, -1, 0)])
                    self.assertEqual(checks.check_cloth_crossings(points, triangles).count, count)

    def test_shallow_crossings_survive_float32_and_arbitrary_facing(self):
        a = np.array([(-.3, -.3, 0), (.3, -.3, 0), (0, .3, 0)])
        triangles = np.array([(0, 1, 2), (3, 4, 5)])
        axis = np.array([1., 2., 3.])
        axis /= np.linalg.norm(axis)
        skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                         [-axis[1], axis[0], 0]])
        frame = np.eye(3) + math.sin(.7) * skew + (1 - math.cos(.7)) * (skew @ skew)
        for angle in (.1, .25, 1.):
            for scale in (.01, 1., 8.):
                with self.subTest(angle=angle, scale=scale):
                    radians = math.radians(angle)
                    b = a.copy()
                    b[:, 1] = a[:, 1] * math.cos(radians)
                    b[:, 2] = a[:, 1] * math.sin(radians)
                    positions = ((np.r_[a, b] * scale) @ frame.T + (.2, -.4, 1.))
                    positions = positions.astype(np.float32).astype(float)
                    self.assertEqual(checks.check_cloth_crossings(positions, triangles).count, 2)
        separate = np.r_[a, a + (0, 0, .00001)]
        self.assertEqual(checks.check_cloth_crossings(separate, triangles).count, 0)

    def test_two_crossing_sheets_and_sewn_exemption(self):
        v1, t1 = make_grid_sheet(6, 6, origin=(-0.2, 0.0, -0.2), u_vec=(0.4, 0.0, 0.0), v_vec=(0.0, 0.0, 0.4))
        v2, t2 = make_grid_sheet(6, 6, origin=(0.0, -0.2, -0.2), u_vec=(0.0, 0.4, 0.0), v_vec=(0.0, 0.0, 0.4))
        pos = np.vstack([v1, v2])
        tris = np.vstack([t1, t2 + len(v1)])
        res = checks.check_cloth_crossings(pos, tris)
        self.assertGreater(res.count, 0)
        self.assertGreater(len(res.triangles), 0)
        self.assertGreater(len(res.vertices), 0)

        # Two sheets sewn along a shared edge at x=0 do not count as crossing.
        a_v, a_t = make_grid_sheet(4, 4, origin=(-0.2, 0.0, 0.0), u_vec=(0.2, 0.0, 0.0), v_vec=(0.0, 0.0, 0.4))
        b_v, b_t = make_grid_sheet(4, 4, origin=(0.0, 0.0, 0.0), u_vec=(0.2, 0.0, 0.0), v_vec=(0.0, 0.0, 0.4))
        p_sewn = np.vstack([a_v, b_v])
        t_sewn = np.vstack([a_t, b_t + len(a_v)])
        a_edge = np.array([j * 5 + 4 for j in range(5)])
        b_edge = np.array([len(a_v) + j * 5 + 0 for j in range(5)])
        ok = checks.check_cloth_crossings(p_sewn, t_sewn, [SeamChain("seam-1", a_edge, b_edge)])
        self.assertEqual(ok.count, 0)

    def test_large_mesh_30k_triangles_speed(self):
        # 125 x 120 quad grid = 30,000 triangles draped on a cylinder, no self-intersections.
        v, t = make_cylinder(radius=0.2, height=0.8, segs=125, rings=120, closed=False)
        self.assertEqual(len(t), 30000)
        t0 = time.perf_counter()
        res = checks.check_cloth_crossings(v, t)
        elapsed = time.perf_counter() - t0
        print(f"[30k crossing check: {elapsed:.2f}s] ", end="")
        self.assertEqual(res.count, 0)
        self.assertLess(elapsed, 4.0)


class SeamChecksTest(unittest.TestCase):
    def test_correctly_sewn_tube_has_zero_findings(self):
        g = new_garment("Tube")
        front = add_rectangle(g, "Front", 0.69, 0.50)
        back = add_rectangle(g, "Back", 0.69, 0.50)
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[1].id)], [Span(back.outline[3].id, 1.0, 0.0)]))
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[3].id)], [Span(back.outline[1].id, 1.0, 0.0)]))

        body_v, body_t = make_cylinder(radius=0.18, height=1.0, segs=32, rings=10)
        pos, tris, chains = make_two_piece_tube(radius=0.22, height=0.50, segs=12, rings=8)
        for chain, seam in zip(chains, g.seams):
            chain.seam = seam.id

        class _FakeMesh:
            triangles = tris
        _FakeMesh.chains = chains
        findings = checks.run_all(g, _FakeMesh, pos, body_v, body_t)
        self.assertEqual(len(findings), 5)
        for f in findings:
            self.assertEqual(f.count, 0, f"{f.kind} failed: {f.message}")

    def test_open_seam_and_length_mismatch(self):
        g = new_garment("Mismatch")
        a = add_rectangle(g, "A", 0.30, 0.50)
        b = add_rectangle(g, "B", 0.30, 0.60)  # 20% longer side!
        g.seams.append(Seam(g.new_id("seam"), [Span(a.outline[1].id)], [Span(b.outline[3].id, 1.0, 0.0)]))
        pos, _, chains = make_two_piece_tube(radius=0.22, height=0.50, gap=0.01)

        open_res = checks.check_open_seams(pos, chains)
        self.assertEqual(open_res.count, 2)
        self.assertGreater(open_res.detail["max_gap"], 0.009)
        self.assertGreater(len(open_res.vertices), 0)

        len_res = checks.check_seam_lengths(g, chains)
        self.assertEqual(len_res.count, 1)
        _, la, lb, _ = len_res.detail["seams"][0]
        self.assertAlmostEqual(la, 0.50, places=6)
        self.assertAlmostEqual(lb, 0.60, places=6)

    def test_piece_sewn_inside_out_vs_folded_valid_seam(self):
        pos, tris, chains = make_two_piece_tube(radius=0.22, height=0.50, flip_back=True)
        res = checks.check_flipped_seams(pos, tris, chains)
        self.assertEqual(res.count, 2)
        self.assertGreater(len(res.vertices), 0)

        # A sharp 150-degree fold of a valid front-to-front seam must NOT be flagged.
        ang = math.radians(150.0)
        a_v, a_t = make_grid_sheet(2, 4, origin=(-0.2, 0.0, 0.0), u_vec=(0.2, 0.0, 0.0), v_vec=(0.0, 0.2, 0.0))
        b_dir = (0.2 * math.cos(ang), 0.0, -0.2 * math.sin(ang))
        b_v, b_t = make_grid_sheet(2, 4, origin=(0.0, 0.0, 0.0), u_vec=b_dir, v_vec=(0.0, 0.2, 0.0))
        p_fold = np.vstack([a_v, b_v])
        t_fold = np.vstack([a_t, b_t + len(a_v)])
        a_edge = np.array([j * 3 + 2 for j in range(5)])
        b_edge = np.array([len(a_v) + j * 3 + 0 for j in range(5)])
        ok = checks.check_flipped_seams(p_fold, t_fold, [SeamChain("seam-1", a_edge, b_edge)])
        self.assertEqual(ok.count, 0)


if __name__ == "__main__":
    unittest.main()
