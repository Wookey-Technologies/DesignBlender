# SPDX-License-Identifier: Apache-2.0
import dataclasses
import math
import unittest
from unittest.mock import patch

import numpy as np

from designblender.core import body_guides, checks, curves, document, editing, placement, polylines, sewing, starters
from designblender.core.document import Guide, Graphic, Placement, Span
from designblender.core.starters import StarterError


# --- Procedural 3D test mesh builders (pure numpy) ----------------------------


def _make_cylinder(radius=0.10, length=0.60, n_seg=36, n_rings=12, capped=True, r_top=None, transform=None):
    """Closed or open cylinder/cone along Z in [-length/2, +length/2]."""
    r0 = float(radius)
    r1 = r0 if r_top is None else float(r_top)
    angles = np.linspace(0.0, math.tau, n_seg, endpoint=False)
    zs = np.linspace(-0.5 * length, 0.5 * length, n_rings)
    verts = []
    for k, z in enumerate(zs):
        frac = k / (n_rings - 1)
        r = r0 + (r1 - r0) * frac
        for a in angles:
            verts.append([r * math.cos(a), r * math.sin(a), z])
    tris = []
    for k in range(n_rings - 1):
        base0 = k * n_seg
        base1 = (k + 1) * n_seg
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([base0 + i, base0 + j, base1 + j])
            tris.append([base0 + i, base1 + j, base1 + i])
    if capped:
        bot_c = len(verts)
        verts.append([0.0, 0.0, -0.5 * length])
        top_c = len(verts)
        verts.append([0.0, 0.0, 0.5 * length])
        top_base = (n_rings - 1) * n_seg
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([bot_c, j, i])
            tris.append([top_c, top_base + i, top_base + j])
    verts = np.asarray(verts, dtype=float)
    if transform is not None:
        verts = verts @ transform[:3, :3].T + transform[:3, 3]
    return verts, np.asarray(tris, dtype=int)


def _make_bent_tube(bend_radius=0.35, tube_radius=0.06, sweep=math.pi, n_arc=36, n_seg=28):
    """Capped circular arc tube (e.g. a bent tail or elbow) in the XZ plane."""
    phis = np.linspace(0.0, sweep, n_arc)
    thetas = np.linspace(0.0, math.tau, n_seg, endpoint=False)
    verts = []
    for phi in phis:
        cx, cz = bend_radius * math.cos(phi), bend_radius * math.sin(phi)
        rad = np.array([math.cos(phi), 0.0, math.sin(phi)])
        binorm = np.array([0.0, 1.0, 0.0])
        for th in thetas:
            p = np.array([cx, 0.0, cz]) + tube_radius * (math.cos(th) * rad + math.sin(th) * binorm)
            verts.append(p)
    tris = []
    for k in range(n_arc - 1):
        b0, b1 = k * n_seg, (k + 1) * n_seg
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([b0 + i, b0 + j, b1 + j])
            tris.append([b0 + i, b1 + j, b1 + i])
    # Cap both ends.
    c0 = len(verts)
    verts.append([bend_radius, 0.0, 0.0])
    c1 = len(verts)
    verts.append([bend_radius * math.cos(sweep), 0.0, bend_radius * math.sin(sweep)])
    last = (n_arc - 1) * n_seg
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append([c0, j, i])
        tris.append([c1, last + i, last + j])
    return np.asarray(verts, dtype=float), np.asarray(tris, dtype=int)


def _make_sheet(width=0.40, height=0.40, nx=8, ny=8):
    """Flat open sheet in XY plane (no closed cross-section anywhere)."""
    xs = np.linspace(-0.5 * width, 0.5 * width, nx)
    ys = np.linspace(-0.5 * height, 0.5 * height, ny)
    verts = [[x, y, 0.0] for y in ys for x in xs]
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            tris.append([a, a + 1, a + nx + 1])
            tris.append([a, a + nx + 1, a + nx])
    return np.asarray(verts, dtype=float), np.asarray(tris, dtype=int)


def _make_half_cylinder(radius=0.10, length=0.50, n_seg=20, n_rings=10):
    """Open 180-degree half-cylinder (no closed loop)."""
    angles = np.linspace(0.0, math.pi, n_seg)
    zs = np.linspace(-0.5 * length, 0.5 * length, n_rings)
    verts = [[radius * math.cos(a), radius * math.sin(a), z] for z in zs for a in angles]
    tris = []
    for k in range(n_rings - 1):
        for i in range(n_seg - 1):
            a = k * n_seg + i
            tris.append([a, a + 1, a + n_seg + 1])
            tris.append([a, a + n_seg + 1, a + n_seg])
    return np.asarray(verts, dtype=float), np.asarray(tris, dtype=int)


def _merge_meshes(*meshes):
    vs, ts, off = [], [], 0
    for v, t in meshes:
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    return np.vstack(vs), np.vstack(ts)


def _rot_matrix(axis, angle, translation=(0.0, 0.0, 0.0)):
    ax = np.asarray(axis, dtype=float)
    ax /= np.linalg.norm(ax)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = ax
    r = np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = translation
    return m


def _check_garment_geometry(testcase, garment):
    """Assert structural validity, clean non-crossing outlines, and matching seam lengths."""
    document.validate(garment)
    # Every piece has a non-self-intersecting outline with positive area and a valid placement.
    for piece in garment.pieces:
        outline_curves = [editing.edge_curve(piece, e) for e in piece.outline]
        testcase.assertFalse(starters._outline_self_intersects(outline_curves), f"{piece.name} outline self-intersects")
        testcase.assertIsNotNone(piece.placement, f"{piece.name} has no placement")
    # Every enabled seam has matching flat lengths within 5%, except the jacket's
    # three bands, which are cut narrower on purpose to draw the cloth in.
    finding = checks.check_seam_lengths(garment)
    owners = garment.edge_owners()
    banded = {seam.id: [owners[side[0].edge][0].name.endswith(("Cuff", "Band")) for side in (seam.a, seam.b)]
              for seam in garment.seams if garment.name == "Hooded Jacket"}
    bands = [seam for seam, sides in banded.items() if sides[0] != sides[1]]
    testcase.assertEqual(len(bands), 3 if garment.name == "Hooded Jacket" else 0)
    testcase.assertEqual(sorted(m[0] for m in finding.detail["seams"]), sorted(bands), f"{garment.name}: {finding.message}")
    # JSON round-trip preserves exact validity.
    text = document.dumps(garment)
    loaded = document.loads(text)
    testcase.assertEqual(len(loaded.pieces), len(garment.pieces))
    testcase.assertEqual(len(loaded.seams), len(garment.seams))


# --- Starter drafting tests ---------------------------------------------------


class StarterDraftingTest(unittest.TestCase):
    def test_starters_for_a_three_centimeter_body(self):
        for kind in starters.STARTER_IDS:
            with self.subTest(kind=kind):
                garment = starters.draft(kind, **starters.default_measurements(kind, .03 / 1.70))
                _check_garment_geometry(self, garment)
                self.assertLess(garment.particle_distance, .002)
                self.assertTrue(all(f.thickness < .0001 for f in garment.fabrics))

    def test_one_small_measurement_keeps_the_other_defaults(self):
        garment = starters.draft("tube", length=.01)
        direct = starters.draft_tube(length=.01)
        for piece, expected in zip(garment.pieces, direct.pieces):
            np.testing.assert_allclose(list(piece.points.values()), list(expected.points.values()))

    def test_all_starters_across_scales_from_toy_to_giant(self):
        for scale in (0.18, 0.5, 1.0, 2.0, 3.5):  # 0.3 m toy up to 6 m giant
            for kind in starters.STARTER_IDS:
                kw = starters.default_measurements(kind, scale)
                garment = starters.draft(kind, **kw)
                _check_garment_geometry(self, garment)

    def test_tube_panel_counts_and_tapers(self):
        for panels in range(2, 7):
            for start_g, end_g, length in (
                (0.36, 0.36, 0.30),
                (0.45, 0.25, 0.40),
                (0.22, 0.42, 0.35),
                (0.08, 0.05, 0.10),
                (2.00, 1.40, 1.80),
            ):
                g = starters.draft_tube(panels=panels, start_girth=start_g, end_girth=end_g, length=length, ease=0.02)
                _check_garment_geometry(self, g)
                self.assertEqual(len(g.pieces), panels)
                self.assertEqual(len(g.seams), panels)
                self.assertTrue(all(p.symmetry is not None for p in g.pieces))

    def test_poncho_both_styles_and_proportions(self):
        for style in ("round", "square"):
            for neck, length, width in (
                (0.40, 0.55, None),
                (0.46, 0.70, 1.30),
                (0.12, 0.20, 0.36),
                (1.60, 2.20, 4.40),
            ):
                g = starters.draft_poncho(style=style, neck_girth=neck, length=length, width=width)
                _check_garment_geometry(self, g)
                self.assertEqual(len(g.pieces), 2)
                self.assertEqual(len(g.seams), 2)
                self.assertTrue(all(p.symmetry is not None for p in g.pieces))

    def test_scarf_wide_range(self):
        for neck, width, length, ease in (
            (0.30, 0.10, 0.35, 0.06),
            (0.42, 0.18, 0.65, 0.14),
            (0.10, 0.03, 0.15, 0.02),
            (1.50, 0.45, 1.80, 0.30),
        ):
            g = starters.draft_scarf(neck_girth=neck, width=width, length=length, ease=ease)
            _check_garment_geometry(self, g)
            self.assertEqual(len(g.pieces), 3)
            self.assertEqual(len(g.pairs), 1)
            self.assertIsNotNone(g.pieces[0].symmetry)

    def test_cape_wide_range(self):
        for neck, length, sweep in (
            (0.36, 0.60, 0.9),
            (0.42, 0.90, 1.35),
            (0.44, 1.20, 1.75),
            (0.10, 0.18, 1.2),
            (1.40, 2.80, 1.5),
        ):
            g = starters.draft_cape(neck_girth=neck, length=length, sweep=sweep)
            _check_garment_geometry(self, g)
            self.assertEqual(len(g.pieces), 3)
            self.assertEqual(len(g.seams), 3)
            self.assertEqual(len(g.pairs), 1)

    def test_skirt_wide_range_and_waistband_match(self):
        for waist, length, flare in (
            (0.68, 0.50, 1.0),
            (0.72, 0.55, 2.0),
            (0.75, 0.65, 3.2),
            (0.15, 0.12, 2.2),
            (2.50, 2.00, 2.5),
        ):
            g = starters.draft_skirt(waist_girth=waist, length=length, flare=flare)
            _check_garment_geometry(self, g)
            self.assertEqual(len(g.pieces), 4)
            self.assertEqual(len(g.seams), 6)
            self.assertTrue(all(p.symmetry is not None for p in g.pieces))

    def test_sleeveless_top_and_tshirt_ranges(self):
        for chest, waist, length, sh, neck, arm in (
            (0.84, 0.72, 0.52, 0.34, 0.15, 0.20),
            (1.04, 1.00, 0.68, 0.44, 0.18, 0.25),
            (0.92, 1.02, 0.62, 0.38, 0.16, 0.22),  # flared A-line waist wider than chest
        ):
            top = starters.draft_sleeveless_top(
                chest_girth=chest, waist_girth=waist, length=length,
                shoulder_width=sh, neck_width=neck, armhole_depth=arm,
            )
            _check_garment_geometry(self, top)
            self.assertEqual(len(top.pieces), 2)
            self.assertTrue(all(p.symmetry is not None for p in top.pieces))

            tee = starters.draft_tshirt(
                chest_girth=chest, waist_girth=waist, length=length,
                shoulder_width=sh, neck_width=neck, armhole_depth=arm,
                sleeve_length=0.22, cuff_girth=0.34,
            )
            _check_garment_geometry(self, tee)
            self.assertEqual(len(tee.pieces), 6)
            self.assertEqual(len(tee.seams), 12)
            self.assertEqual(len(tee.pairs), 2)

    def test_free_tshirt_underarms_start_outside_the_bodice(self):
        for hem in (.98, 1.24):
            garment = starters.draft_tshirt(hem_girth=hem)
            panels = [placement.positions(garment, p, list(p.points.values()))[:, 0]
                      for p in garment.pieces]
            width = np.abs(np.concatenate(panels[:2])).max()
            for sleeve in panels[2:]:
                self.assertTrue((sleeve > width).all() or (sleeve < -width).all())

    def test_trousers_ranges_and_linked_pairs(self):
        for waist, hip, outseam, inseam, hem in (
            (0.70, 0.92, 0.96, 0.72, 0.34),
            (0.88, 1.06, 1.05, 0.78, 0.44),
            (0.95, 0.95, 0.90, 0.66, 0.40),
            (0.18, 0.22, 0.22, 0.16, 0.09),
        ):
            g = starters.draft_trousers(
                waist_girth=waist, hip_girth=hip, outseam=outseam, inseam=inseam, hem_girth=hem,
            )
            _check_garment_geometry(self, g)
            self.assertEqual(len(g.pieces), 4)
            self.assertEqual(len(g.seams), 6)
            self.assertEqual(len(g.pairs), 2)
            front, _, back, _ = g.pieces
            f = starters._edge_lengths(front)
            b = starters._edge_lengths(back)
            self.assertAlmostEqual(f[0] + b[0], hem)
            self.assertAlmostEqual(f[1], b[5], delta=2e-6)
            self.assertGreater(b[4], f[2])  # longer seat curve
            # Match at the hip too. Even a small offset here leaves a sliver
            # of cloth when meshing the two halves of the side seam.
            self.assertAlmostEqual(f[4], b[2])
            self.assertAlmostEqual(f[5], b[1])

    def test_trousers_share_the_waist_and_leave_room_for_a_full_thigh(self):
        def widths(thigh):
            g = starters.draft_trousers(waist_girth=.8, thigh_girth=thigh, ease=.05)
            front, _, back, _ = g.pieces
            lengths = [starters._edge_lengths(p) for p in g.pieces]
            self.assertAlmostEqual(sum(edges[3] for edges in lengths), .82)
            self.assertAlmostEqual(lengths[0][1], lengths[2][5], delta=2e-6)
            return sum(np.ptp([point[0] for point in p.points.values()]) for p in (front, back))

        self.assertGreater(widths(.62), widths(.52))

    def test_refusals_for_impossible_values(self):
        cases = [
            lambda: starters.draft_tube(panels=1),
            lambda: starters.draft_tube(panels=7),
            lambda: starters.draft_tube(start_girth=-0.1),
            lambda: starters.draft_tube(start_girth=0.3, end_girth=0.3, length=0.0),
            lambda: starters.draft_tube(start_girth=0.4, end_girth=0.4, ease=-0.02),
            lambda: starters.draft_tube(panels=2, start_girth=2.0, end_girth=0.05, length=0.02),
            lambda: starters.draft_scarf(neck_girth=0.0),
            lambda: starters.draft_scarf(neck_girth=0.36, width=0.50, length=0.05),
            lambda: starters.draft_poncho(style="triangle"),
            lambda: starters.draft_poncho(neck_girth=0.80, length=0.20, width=0.30),
            lambda: starters.draft_cape(sweep=2.5),
            lambda: starters.draft_cape(sweep=0.2),
            lambda: starters.draft_skirt(flare=0.5),
            lambda: starters.draft_skirt(waist_girth=0.80, length=0.10, flare=5.0),
            lambda: starters.draft_sleeveless_top(shoulder_width=0.12, neck_width=0.20),
            lambda: starters.draft_sleeveless_top(length=0.25, armhole_depth=0.24),
            lambda: starters.draft_tshirt(armhole_depth=0.24, sleeve_length=0.05),
            lambda: starters.draft_trousers(outseam=0.80, inseam=0.78),
            lambda: starters.draft_trousers(outseam=1.00, inseam=0.20),
            lambda: starters.draft_trousers(waist_girth=1.20, hip_girth=0.50),
            lambda: starters.draft("not_a_starter"),
        ]
        for fn in cases:
            with self.assertRaises(StarterError):
                fn()

    def test_square_corners_at_seams(self):
        # Verify tangents meet at 90 degrees at neckline/shoulder, underarm/side, and skirt/tube seams.
        top = starters.draft_sleeveless_top()
        front = top.pieces[0]
        # Side seam (edge 1) and armhole (edge 2) meet at 90 deg at underarm.
        t_side = curves.tangent(editing.edge_curve(front, front.outline[1]), 1.0)
        t_arm = curves.tangent(editing.edge_curve(front, front.outline[2]), 0.0)
        self.assertAlmostEqual(abs(float(t_side @ t_arm)), 0.0, places=3)
        # Shoulder (edge 3) and neckline (edge 4) meet at 90 deg.
        t_sh = curves.tangent(editing.edge_curve(front, front.outline[3]), 1.0)
        t_nk = curves.tangent(editing.edge_curve(front, front.outline[4]), 0.0)
        self.assertAlmostEqual(abs(float(t_sh @ t_nk)), 0.0, places=3)
        # Tapered tube end arcs meet radial sides at 90 deg.
        tube = starters.draft_tube(panels=4, start_girth=0.50, end_girth=0.30, length=0.35)
        p0 = tube.pieces[0]
        t_bot = curves.tangent(editing.edge_curve(p0, p0.outline[0]), 1.0)
        t_side = curves.tangent(editing.edge_curve(p0, p0.outline[1]), 0.0)
        self.assertAlmostEqual(abs(float(t_bot @ t_side)), 0.0, places=3)


# --- Cross-section finder tests -----------------------------------------------


class CrossSectionFinderTest(unittest.TestCase):
    def test_cylinder_any_orientation_and_scale(self):
        for radius, length, rot_axis, angle, offset in (
            (0.10, 0.80, (0, 0, 1), 0.0, (0, 0, 0)),
            (0.08, 0.70, (1, 1, 0), 0.9, (1.5, -0.8, 0.4)),
            (0.02, 0.18, (0, 1, 0), 1.2, (0, 0, 0)),   # 0.3 m toy limb
            (0.45, 3.00, (1, 0, 1), 0.6, (2, 3, 1)),   # 6 m giant limb
        ):
            mat = _rot_matrix(rot_axis, angle, offset)
            verts, tris = _make_cylinder(radius=radius, length=length, transform=mat)
            axis_w = mat[:3, 2]
            pt = (mat[:3, :3] @ np.array([radius, 0.0, 0.0])) + mat[:3, 3]
            sec = starters.find_cross_section(verts, tris, pt)
            expected_girth = math.tau * radius
            self.assertAlmostEqual(sec.girth, expected_girth, delta=0.03 * expected_girth)
            self.assertGreater(abs(float(sec.direction @ axis_w)), 0.98)
            self.assertLess(float(np.linalg.norm(sec.center - mat[:3, 3])), 0.05 * radius)

    def test_tapered_cone_and_offset_slice(self):
        verts, tris = _make_cylinder(radius=0.16, r_top=0.09, length=0.70, n_seg=48, n_rings=18)
        # Click at z = 0 (midway radius = 0.125).
        r_mid = 0.125
        sec = starters.find_cross_section(verts, tris, np.array([r_mid, 0.0, 0.0]))
        expected = math.tau * r_mid
        self.assertAlmostEqual(sec.girth, expected, delta=0.04 * expected)
        self.assertGreater(abs(float(sec.direction[2])), 0.95)
        # Offset +0.20 m upward should find a narrower cross-section.
        sampled = starters.cross_section_at_offset(verts, tris, sec, 0.20)
        self.assertIsNotNone(sampled)
        end_girth, _, _, _ = sampled
        self.assertLess(end_girth, sec.girth * 0.90)

    def test_bent_tube_finds_local_cross_section(self):
        # 180-degree bent tube (U-shape): plane through one side also hits the opposite side.
        verts, tris = _make_bent_tube(bend_radius=0.35, tube_radius=0.055, sweep=math.pi)
        phi = math.radians(45.0)
        # Click on outer curve at phi = 45 deg.
        rad = np.array([math.cos(phi), 0.0, math.sin(phi)])
        tang = np.array([-math.sin(phi), 0.0, math.cos(phi)])
        pt = (0.35 + 0.055) * rad
        sec = starters.find_cross_section(verts, tris, pt)
        expected_girth = math.tau * 0.055
        self.assertAlmostEqual(sec.girth, expected_girth, delta=0.05 * expected_girth)
        self.assertGreater(abs(float(sec.direction @ tang)), 0.95)
        self.assertLess(float(np.linalg.norm(sec.center - 0.35 * rad)), 0.01)

    def test_drag_follows_a_long_taper_in_both_directions(self):
        mesh = starters.prepare_cross_section_mesh(*_make_cylinder(.06, .48, r_top=.008))
        for start, end in ((-.19, .21), (.21, -.19)):
            section = mesh.find_cross_section([.034 - start * .052 / .48, 0., start])
            sampled = mesh.cross_section_at_offset(section, (end - start) * section.direction[2])
            self.assertIsNotNone(sampled)
            girth, center, _, _ = sampled
            self.assertAlmostEqual(girth / math.tau, .034 - end * .052 / .48, delta=.001)
            np.testing.assert_allclose(center, [0., 0., end], atol=.001)

    def test_drag_to_a_narrow_tip_uses_the_local_radius(self):
        mesh = starters.prepare_cross_section_mesh(*_make_cylinder(.07, .30, n_seg=48, n_rings=2, r_top=.005))
        for start, end in ((-.095, .14), (.14, -.095)):
            section = mesh.find_cross_section([.0375 - start * .065 / .30, 0., start])
            sampled = mesh.cross_section_at_offset(section, (end - start) * section.direction[2])
            self.assertIsNotNone(sampled)
            self.assertAlmostEqual(sampled[0] / math.tau, .0375 - end * .065 / .30, delta=.0002)
            np.testing.assert_allclose(sampled[1], [0., 0., end], atol=.0002)

    def test_loose_vertex_does_not_change_a_tiny_translated_ring(self):
        vertices, triangles = _make_cylinder(.00067, .006)
        vertices[:, 0] += 10.
        point = [10.00067, 0., 0.]
        clean = starters.find_cross_section(vertices, triangles, point)
        loose = starters.find_cross_section(np.vstack([vertices, np.zeros(3)]), triangles, point)
        self.assertAlmostEqual(loose.girth, clean.girth)
        np.testing.assert_allclose(loose.center, clean.center)

    def test_y_branch_isolates_clicked_limb(self):
        trunk = _make_cylinder(radius=0.09, length=0.60, transform=_rot_matrix((0, 0, 1), 0.0, (0, 0, 0.30)))
        left_arm = _make_cylinder(radius=0.055, length=0.55, transform=_rot_matrix((0, 1, 0), math.radians(38), (0.18, 0, 0.72)))
        right_arm = _make_cylinder(radius=0.055, length=0.55, transform=_rot_matrix((0, 1, 0), math.radians(-38), (-0.18, 0, 0.72)))
        verts, tris = _merge_meshes(trunk, left_arm, right_arm)

        # Click on trunk.
        sec_t = starters.find_cross_section(verts, tris, np.array([0.09, 0.0, 0.25]))
        self.assertAlmostEqual(sec_t.girth, math.tau * 0.09, delta=0.04 * math.tau * 0.09)
        self.assertGreater(abs(float(sec_t.direction[2])), 0.96)

        # Click on left branch (near its midpoint, well clear of the junction).
        mat_l = _rot_matrix((0, 1, 0), math.radians(38), (0.18, 0, 0.72))
        pt_l = mat_l[:3, :3] @ np.array([0.055, 0.0, 0.08]) + mat_l[:3, 3]
        sec_l = starters.find_cross_section(verts, tris, pt_l)
        self.assertAlmostEqual(sec_l.girth, math.tau * 0.055, delta=0.05 * math.tau * 0.055)
        self.assertGreater(abs(float(sec_l.direction @ mat_l[:3, 2])), 0.95)

    def test_open_meshes_pipe_vs_sheet_and_half_cylinder(self):
        # Open-ended cylinder (pipe): closed cross-section DOES exist!
        pipe_v, pipe_t = _make_cylinder(radius=0.09, length=0.60, capped=False)
        sec = starters.find_cross_section(pipe_v, pipe_t, np.array([0.09, 0.0, 0.0]))
        self.assertAlmostEqual(sec.girth, math.tau * 0.09, delta=0.03 * math.tau * 0.09)

        # Flat open sheet: NO closed loop.
        sheet_v, sheet_t = _make_sheet()
        with self.assertRaises(StarterError):
            starters.find_cross_section(sheet_v, sheet_t, np.array([0.0, 0.0, 0.0]))

        # Half-cylinder (open wall): NO closed loop.
        half_v, half_t = _make_half_cylinder()
        with self.assertRaises(StarterError):
            starters.find_cross_section(half_v, half_t, np.array([0.0, 0.10, 0.0]))

        # Point far off the mesh: clear error.
        with self.assertRaises(StarterError):
            starters.find_cross_section(pipe_v, pipe_t, np.array([5.0, 5.0, 5.0]))

    def test_overlapping_meshes_outer_boundary(self):
        # Two overlapping vertical cylinders of radius 0.10 with centers 0.10 apart.
        # Exact outer union perimeter of two circles radius R at distance R is 2 * (4*pi/3) * R = (8*pi/3) * R.
        c1 = _make_cylinder(radius=0.10, length=0.60, n_seg=48, transform=_rot_matrix((0, 0, 1), 0.0, (-0.05, 0.0, 0.0)))
        c2 = _make_cylinder(radius=0.10, length=0.60, n_seg=48, transform=_rot_matrix((0, 0, 1), 0.0, (0.05, 0.0, 0.0)))
        verts, tris = _merge_meshes(c1, c2)
        sec = starters.find_cross_section(verts, tris, np.array([0.15, 0.0, 0.0]))
        expected = (8.0 * math.pi / 3.0) * 0.10
        self.assertAlmostEqual(sec.girth, expected, delta=0.05 * expected)
        self.assertGreater(abs(float(sec.direction[2])), 0.96)

    def test_union_batches_containment_checks_on_overlapping_shells(self):
        angle = np.linspace(0, math.tau, 128, endpoint=False)
        ring = np.column_stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)])
        loops = [ring + [x, 0., 0.] for x in (-1., 0., 1.)]
        x, y, z = np.eye(3)
        with patch.object(polylines, "contains", wraps=polylines.contains) as contains:
            outline = starters._outer_union_loop(loops, x, y, 0, -2 * x, z)
        # The work in the hover handler should scale with shells, not edges.
        self.assertLessEqual(contains.call_count, 3 * len(loops))
        self.assertAlmostEqual(starters._loop_metrics(outline, x, y)[0], 10 * math.pi / 3, delta=.01)
        self.assertAlmostEqual(np.ptp(outline[:, 0]), 4.)

    def test_short_stub_on_a_wider_closed_part(self):
        # The stub is shorter than its radius and overlaps the other part.
        base = _make_cylinder(.15, .32, n_seg=18, n_rings=4)
        stub, faces = _make_cylinder(.04, .025, n_seg=24, n_rings=4)
        center = np.array([0., 0., .166])
        vertices, triangles = _merge_meshes(base, (stub + center, faces))
        for angle in (0., 1.23, 2.7):
            with self.subTest(angle=angle):
                turn = _rot_matrix((.4, .5, .9), angle)[:3, :3]
                mesh = starters.prepare_cross_section_mesh(vertices @ turn.T, triangles)
                section = mesh.find_cross_section(turn @ (center + [.04, 0., 0.]))
                self.assertAlmostEqual(section.radius, .04, delta=.001)
                np.testing.assert_allclose(section.center @ turn, center, atol=.001)
                self.assertGreater(abs(section.direction @ turn[:, 2]), .999)
                # Dragging into the base must not measure the wider part.
                self.assertIsNone(mesh.cross_section_at_offset(section, -.06 * (section.direction @ turn[:, 2])))

    def test_open_wall_cannot_borrow_a_loop_from_a_nearby_closed_part(self):
        wall = _make_half_cylinder(radius=.1, n_seg=21)
        inside = _make_cylinder(radius=.0995)
        vertices, triangles = _merge_meshes(wall, inside)
        with self.assertRaisesRegex(StarterError, "No closed loop"):
            starters.find_cross_section(vertices, triangles, [0., .1, 0.])

    def test_drag_past_a_tip_does_not_jump_to_a_parallel_part(self):
        near = _make_cylinder(.04, .18)
        far, faces = _make_cylinder(.04, .6)
        mesh = starters.prepare_cross_section_mesh(*_merge_meshes(near, (far + [.12, 0., 0.], faces)))
        section = mesh.find_cross_section([.04, 0., 0.])
        self.assertIsNotNone(mesh.cross_section_at_offset(section, .06))
        self.assertIsNone(mesh.cross_section_at_offset(section, .22))

    def test_drag_cannot_skip_a_gap_between_aligned_parts(self):
        for gap in (.015, .0001):
            lower, faces = _make_cylinder(.04, .20)
            turn = _rot_matrix((1., 2., 3.), 1.2)[:3, :3]
            upper = lower + [.01, 0., .2 + gap]
            # Another limb alongside the gap must not count as a bridge.
            side, tris = _make_cylinder(.04, .65)
            mesh = starters.prepare_cross_section_mesh(*_merge_meshes(
                (lower @ turn.T, faces), (upper @ turn.T, faces), ((side + [.066, .06, 0.]) @ turn.T, tris)))
            section = mesh.find_cross_section(turn @ [.04, 0., .035])
            sign = section.direction @ turn[:, 2]
            self.assertIsNotNone(mesh.cross_section_at_offset(section, .06 * sign))
            for distance in (.09, .11, .14, .165, .195):
                self.assertIsNone(mesh.cross_section_at_offset(section, distance * sign))


# --- Human guide integration, ID renewal and merging --------------------------


class StarterHelpersTest(unittest.TestCase):
    def _sample_guides(self):
        q_id = (1.0, 0.0, 0.0, 0.0)
        q_down = body_guides.matrix_to_quat(np.diag([1.0, -1.0, -1.0]))
        q_larm = body_guides._limb_rotation(np.array([0.55, 0.0, -0.83]))
        q_rarm = body_guides._limb_rotation(np.array([-0.55, 0.0, -0.83]))
        return [
            Guide("guide-1", "Torso", (0.0, 0.0, 0.84), q_id, 0.62, 0.19, 0.21),
            Guide("guide-2", "Neck", (0.0, 0.0, 1.46), q_id, 0.12, 0.08, 0.08),
            Guide("guide-3", "Left Arm", (0.21, 0.0, 1.42), q_larm, 0.54, 0.08, 0.06),
            Guide("guide-4", "Right Arm", (-0.21, 0.0, 1.42), q_rarm, 0.54, 0.08, 0.06),
            Guide("guide-5", "Left Leg", (0.09, 0.0, 0.84), q_down, 0.78, 0.10, 0.06),
            Guide("guide-6", "Right Leg", (-0.09, 0.0, 0.84), q_down, 0.78, 0.10, 0.06),
        ]

    def test_measurements_and_placement_on_human_guides(self):
        guides = self._sample_guides()
        for facing in (1, -1):
            for kind in starters.HUMAN_GUIDE_KINDS:
                kw = starters.measurements_from_guides(kind, guides)
                g = starters.draft(kind, **kw)
                starters.place_on_human_guides(g, kind, guides, facing_y=facing)
                _check_garment_geometry(self, g)

    def test_trousers_need_both_legs_and_measure_the_calf_instead_of_the_guide(self):
        guides = self._sample_guides()
        with self.assertRaisesRegex(StarterError, "two leg guides"):
            starters.measurements_from_guides("trousers", guides[:-1])
        for leg in guides[-2:]:
            leg.end_radius = .12
        legs = [_make_cylinder(radius=.066, length=.76, transform=_rot_matrix((0, 0, 1), 0., (x, 0., .44)))
                for x in (-.09, .09)]
        waist = _make_cylinder(radius=.15, length=.58, transform=_rot_matrix((0, 0, 1), 0., (0., 0., 1.13)))
        values = starters.measurements_from_guides("trousers", guides, *_merge_meshes(*legs, waist))
        self.assertGreater(values["hem_girth"], math.tau * .066)
        self.assertLess(values["hem_girth"], .46)
        self.assertAlmostEqual(values["hip_girth"], values["waist_girth"], places=5)

    def test_trouser_tape_follows_the_larger_calf_across_the_torso_center(self):
        guides = self._sample_guides()
        for leg in guides[-2:]:
            leg.rotation = body_guides._limb_rotation(np.array([-.04, 0., -1.]))
        legs = [_make_cylinder(radius=r, length=.76, transform=_rot_matrix((0, 0, 1), 0., (x, 0., .44)))
                for x, r in ((-.115, .055), (.065, .08), (.4, .12))]
        fit = starters.measurements_from_guides("trousers", guides, *_merge_meshes(*legs))
        self.assertAlmostEqual(fit["hem_girth"], math.tau * .08 + .025, delta=.002)
        self.assertAlmostEqual(fit["thigh_girth"], math.tau * .08, delta=.001)

    def test_trouser_tape_does_not_count_joined_thighs_as_one_leg(self):
        guides = self._sample_guides()
        joined = _make_cylinder(radius=.17, length=.76, transform=_rot_matrix((0, 0, 1), 0., (0., 0., .44)))
        fit = starters.measurements_from_guides("trousers", guides, *joined)
        self.assertLess(fit["thigh_girth"], .7)
        self.assertLess(fit["hem_girth"], .4)

    def test_wide_tshirt_hem_stays_open_and_sleeves_clear_the_sides(self):
        guides = self._sample_guides()
        for arm, sign in zip(guides[2:4], (1, -1)):
            arm.rotation = body_guides._limb_rotation(np.array([sign * .4, 0., -math.sqrt(.84)]))
        for facing in (1, -1):
            with self.subTest(facing=facing):
                garment = starters.draft_tshirt(chest_girth=1.1, hem_girth=1.24)
                starters.place_on_human_guides(garment, "tshirt", guides, facing)
                points = {p.name: placement.positions(garment, p, list(p.points.values()))
                          for p in garment.pieces}
                self.assertTrue((facing * points["Front"][:, 1] > 0).all())
                self.assertTrue((facing * points["Back"][:, 1] < 0).all())
                for side, sign in (("Left", facing), ("Right", -facing)):
                    for panel in ("Front", "Back"):
                        sleeve = points[f"{side} Sleeve {panel}"]
                        self.assertGreater((sign * sleeve[:, 0]).min(), (sign * points[panel][:, 0]).max())

    def test_flare_below_a_short_sleeve_does_not_pull_its_cap_down(self):
        guides = self._sample_guides()
        guides[0].start_radius = guides[0].end_radius = .20
        for arm, sign in zip(guides[2:4], (1, -1)):
            arm.location = (.15 * sign, .05, 1.35)
            arm.start_radius, arm.end_radius, arm.length = .11, .075, .44
            arm.rotation = body_guides._limb_rotation(np.array([.67 * sign, -.19, -.72]))

        def sleeve_heights(hem):
            g = starters.draft_tshirt(chest_girth=.76, hem_girth=hem, shoulder_width=.36,
                                      sleeve_length=.20, cuff_girth=.49)
            starters.place_on_human_guides(g, "tshirt", guides)
            self.assertEqual(g.pieces[0].placement.wrap, 1.)
            return [p.placement.height for p in g.pieces[2:]]

        np.testing.assert_allclose(sleeve_heights(1.10), sleeve_heights(.78))

    def test_raised_arms_leave_tshirt_caps_at_shoulders(self):
        guides = self._sample_guides()
        for arm, sign in zip(guides[2:4], (1, -1)):
            arm.rotation = body_guides._limb_rotation(np.array([float(sign), 0., 0.]))
        garment = starters.draft_tshirt()
        starters.place_on_human_guides(garment, "tshirt", guides)
        for piece in garment.pieces[:2]:
            self.assertEqual(piece.placement.wrap, .58)
        for piece in garment.pieces[2:]:
            arm = next(g for g in garment.guides if g.id == piece.placement.guide)
            crown = max(y for x, y in piece.points.values())
            self.assertAlmostEqual(piece.placement.height - crown, .01 * arm.length)

    def test_tshirt_measurements_and_placements_follow_reused_guides(self):
        guides = self._sample_guides()
        turn = _rot_matrix((.3, .2, 1.), 1.4)[:3, :3]
        shift = np.array([.25, -.5, 1.])
        for facing in (-1, 1):
            with self.subTest(facing=facing):
                dims = starters.measurements_from_guides("tshirt", guides)
                expected = starters.draft_tshirt(**dims)
                starters.place_on_human_guides(expected, "tshirt", guides, facing)
                starters.transform_garment_placement(expected, shift, turn)
                turned = starters.measurements_from_guides("tshirt", expected.guides)
                for key in dims:
                    self.assertAlmostEqual(dims[key], turned[key], msg=key)
                actual = starters.draft_tshirt(**turned)
                starters.place_on_human_guides(actual, "tshirt", expected.guides, facing)
                for a, b in zip(expected.pieces, actual.pieces):
                    rest = list(a.points.values())
                    np.testing.assert_allclose(placement.positions(actual, b, rest),
                                               placement.positions(expected, a, rest), atol=1e-8)

    def test_prepare_for_save_renew_and_merge(self):
        guides = self._sample_guides()
        top = starters.draft_sleeveless_top()
        starters.place_on_human_guides(top, "sleeveless_top", guides, facing_y=1)
        top.pieces[0].graphics.append(Graphic(top.new_id("graphic"), "Logo", "image-1", (0.0, 0.0), 0.0, 0.1, 0.1))

        saved = starters.prepare_for_save(top)
        document.validate(saved)
        self.assertEqual(saved.guides, [])
        self.assertTrue(all(p.placement is not None and p.placement.guide is None for p in saved.pieces))
        self.assertEqual(saved.pieces[0].graphics[0].image, "image-1")

        # Renew IDs creates distinct fresh garment.
        fresh = starters.renew_ids(saved)
        document.validate(fresh)
        self.assertEqual(len(fresh.pieces), len(saved.pieces))
        self.assertEqual(len(fresh.seams), len(saved.seams))

        # Merge into an existing garment gives brand-new IDs and preserves both garments.
        target = starters.draft_skirt()
        old_piece_ids = {p.id for p in target.pieces}
        old_seams = len(target.seams)
        new_ids, _ = starters.merge_garment(target, saved)
        document.validate(target)
        self.assertEqual(len(new_ids), len(saved.pieces))
        self.assertTrue(old_piece_ids.isdisjoint(new_ids))
        self.assertEqual(len(target.seams), old_seams + len(saved.seams))

    def test_guided_placement_rotation_follows_rigid_frame_changes(self):
        g = starters.draft_sleeveless_top()
        starters.place_on_human_guides(g, 'sleeveless_top', self._sample_guides(), facing_y=1)
        p = g.pieces[0]
        p.placement.rotation = (.9, .2, .3, .1)
        rest = np.array([[0, 0], [.02, .03], [.05, .04]])
        before = placement.positions(g, p, rest)
        r = placement.rotation_matrix((.8, .1, .2, .3))
        t = np.array([.3, -.2, .4])
        frame = np.eye(4)
        frame[:3, :3], frame[:3, 3] = r, t
        saved = starters.prepare_for_save(g, frame, preserve_guides=True)
        np.testing.assert_allclose(placement.positions(saved, saved.pieces[0], rest), (before - t) @ r, atol=1e-12)
        starters.move_guides(saved, t, r)
        np.testing.assert_allclose(placement.positions(saved, saved.pieces[0], rest), before, atol=1e-12)
        starters.transform_garment_placement(g, t, r)
        np.testing.assert_allclose(placement.positions(g, g.pieces[0], rest), before @ r.T + t, atol=1e-12)

    def test_around_body_properties_shared_for_all_kinds(self):
        v, t = _make_cylinder(radius=0.14, r_top=0.09, length=0.60, n_seg=40, n_rings=16)
        prep = starters.prepare_cross_section_mesh(v, t)
        sec = starters.find_cross_section(prep, None, np.array([0.125, 0.0, -0.12]))
        end_sec = starters.cross_section_at_offset(prep, None, sec, 0.24)
        self.assertIsNotNone(end_sec)

        for kind in ("tube", "skirt", "scarf"):
            props = starters.around_body_properties(
                kind, sec, drag_offset=0.24, end_section=end_sec, body_scale=1.0,
                panels=3 if kind == "tube" else None,
            )
            self.assertEqual(props["kind"], kind)
            self.assertTrue(props["use_frame"])
            self.assertFalse(props["use_guides"])
            self.assertTrue(props["initialized"])
            if kind == "tube":
                self.assertEqual(props["panels"], 3)
                self.assertLess(props["end_girth"], props["start_girth"])
                # Chord direction aligns with the cone Z axis.
                self.assertGreater(abs(props["frame_direction"][2]), 0.99)

        for kind in starters.HUMAN_GUIDE_KINDS:
            with self.assertRaisesRegex(starters.StarterError, "Manual at Cursor.*G/R/S"):
                starters.around_body_properties(kind, sec)

    def test_tiny_drag_measures_a_tube_instead_of_using_the_click_length(self):
        vertices, triangles = _make_cylinder(radius=.0014, length=.006, n_seg=24, n_rings=8)
        section = starters.find_cross_section(vertices, triangles, [.0014, 0, 0])
        props = starters.around_body_properties("tube", section, drag_offset=.002, panels=4)
        self.assertAlmostEqual(props["length"], .002)
        garment = starters.draft("tube", **{k: props[k] for k in
            ("panels", "start_girth", "end_girth", "length", "ease")})
        _check_garment_geometry(self, garment)

    def test_short_wide_skirt_starts_with_a_possible_flare(self):
        vertices, triangles = _make_cylinder(radius=.4, length=.6, n_seg=24, n_rings=8)
        section = starters.find_cross_section(vertices, triangles, [.4, 0, 0])
        props = starters.around_body_properties("skirt", section, drag_offset=-.07)
        self.assertGreater(props["flare"], 1.)
        self.assertLess(props["flare"], 2.)
        garment = starters.draft("skirt", **{k: props[k] for k in ("waist_girth", "length", "flare", "ease")})
        _check_garment_geometry(self, garment)

    def test_cross_section_axis_cone_oval_bent_end_joint_trunk(self):
        def ang_err(a, b):
            a = np.asarray(a, float) / np.linalg.norm(a)
            b = np.asarray(b, float) / np.linalg.norm(b)
            return math.degrees(math.acos(min(1.0, abs(float(a @ b)))))

        mat = _rot_matrix((1, 2, -1), 0.85, (0.3, -0.2, 0.5))
        axis = mat[:3, 2]

        # 1. Tilted cone (middle and near ends).
        v_c, t_c = _make_cylinder(radius=0.17, r_top=0.07, length=0.65, n_seg=48, n_rings=24, transform=mat)
        prep_c = starters.prepare_cross_section_mesh(v_c, t_c)
        for frac in (-0.28, 0.0, 0.40):
            r_z = 0.17 + (0.07 - 0.17) * (frac + 0.5)
            pt = mat[:3, :3] @ np.array([r_z, 0.0, frac * 0.65]) + mat[:3, 3]
            sec = starters.find_cross_section(prep_c, None, pt)
            self.assertLess(ang_err(sec.direction, axis), 2.0, f"Cone frac={frac}")

        # 2. Tapered oval limb (aspect 0.65, tilted) at several click angles.
        v0, t0 = _make_cylinder(radius=0.16, r_top=0.08, length=0.70, n_seg=48, n_rings=24)
        v0[:, 1] *= 0.65
        v_oval = v0 @ mat[:3, :3].T + mat[:3, 3]
        prep_o = starters.prepare_cross_section_mesh(v_oval, t0)
        for ang_p in (0.0, 0.7, 1.57):
            pt = mat[:3, :3] @ np.array([0.12 * math.cos(ang_p), 0.65 * 0.12 * math.sin(ang_p), 0.0]) + mat[:3, 3]
            sec = starters.find_cross_section(prep_o, None, pt)
            self.assertLess(ang_err(sec.direction, axis), 2.0, f"Tapered oval ang={ang_p}")

        # 3. Bent tube (middle and near both ends).
        vb, tb = _make_bent_tube(bend_radius=0.35, tube_radius=0.055, sweep=math.pi, n_arc=48, n_seg=32)
        prep_b = starters.prepare_cross_section_mesh(vb, tb)
        for phi_deg in (15.0, 90.0, 165.0):
            phi = math.radians(phi_deg)
            rad = np.array([math.cos(phi), 0.0, math.sin(phi)])
            tang = np.array([-math.sin(phi), 0.0, math.cos(phi)])
            sec = starters.find_cross_section(prep_b, None, (0.35 + 0.055) * rad)
            self.assertLess(ang_err(sec.direction, tang), 3.0, f"Bent tube phi={phi_deg}")

        # 4. Near a Y-branch joint.
        trunk = _make_cylinder(radius=0.10, length=0.60, n_seg=36, n_rings=16, transform=_rot_matrix((0, 0, 1), 0, (0, 0, 0.30)))
        mat_a = _rot_matrix((0, 1, 0), math.radians(40), (0.19, 0, 0.72))
        arm = _make_cylinder(radius=0.06, r_top=0.035, length=0.55, n_seg=36, n_rings=16, transform=mat_a)
        vy, ty = _merge_meshes(trunk, arm)
        pt_joint = mat_a[:3, :3] @ np.array([0.052, 0.0, -0.10]) + mat_a[:3, 3]
        sec_j = starters.find_cross_section(vy, ty, pt_joint)
        self.assertLess(ang_err(sec_j.direction, mat_a[:3, 2]), 2.5)

        # 5. Thick oval trunk.
        vt, tt = _make_cylinder(radius=0.22, r_top=0.19, length=0.65, n_seg=48, n_rings=24)
        vt[:, 1] *= 0.75
        sec_tr = starters.find_cross_section(vt, tt, np.array([0.205, 0.0, 0.0]))
        self.assertLess(ang_err(sec_tr.direction, np.array([0.0, 0.0, 1.0])), 2.0)

    def test_prepared_cross_section_mesh_matches_raw_and_culls_blocks(self):
        v, t = _make_cylinder(radius=0.15, r_top=0.09, length=0.90, n_seg=48, n_rings=32)
        prep = starters.prepare_cross_section_mesh(v, t)
        self.assertGreater(prep.full_blocks, 10)
        # A single horizontal plane should touch only a small fraction of Morton blocks.
        n = np.array([0.0, 0.0, 1.0])
        proj_r = prep.blk_half @ np.abs(n)
        hit = np.flatnonzero(np.abs(prep.blk_center @ n - 0.0) <= proj_r + 1e-9)
        self.assertLess(len(hit), prep.full_blocks // 2)

        pt = np.array([0.12, 0.0, 0.0])
        sec_raw = starters.find_cross_section(v, t, pt)
        sec_prep = starters.find_cross_section(prep, None, pt)
        self.assertAlmostEqual(sec_raw.girth, sec_prep.girth, places=5)
        self.assertTrue(np.allclose(sec_raw.direction, sec_prep.direction, atol=1e-5))
        self.assertTrue(np.allclose(sec_raw.center, sec_prep.center, atol=1e-5))

    def test_bodice_hem_girth_covers_widest_lower_body(self):
        # Default measurements use hem_girth for both sleeveless_top and tshirt.
        for kind in ("sleeveless_top", "tshirt"):
            dm = starters.default_measurements(kind, 1.0)
            self.assertIn("hem_girth", dm)
            self.assertNotIn("waist_girth", dm)

        # Pear-shaped torso: narrow waist (r=0.11, girth ~0.69), wide hips/belly below (r=0.16, girth ~1.00).
        n_seg, n_rings = 40, 24
        angles = np.linspace(0.0, math.tau, n_seg, endpoint=False)
        zs = np.linspace(0.80, 1.48, n_rings)
        verts = []
        for z in zs:
            if z < 1.00:
                r = 0.16 - 0.05 * ((z - 0.88) / 0.12) ** 2
            else:
                r = 0.11 + 0.05 * ((z - 1.00) / 0.48)
            r = max(r, 0.10)
            for a in angles:
                verts.append([r * math.cos(a), r * math.sin(a), z])
        tris = []
        for k in range(n_rings - 1):
            b0, b1 = k * n_seg, (k + 1) * n_seg
            for i in range(n_seg):
                j = (i + 1) % n_seg
                tris.append([b0 + i, b0 + j, b1 + j])
                tris.append([b0 + i, b1 + j, b1 + i])
        c0 = len(verts); verts.append([0.0, 0.0, 0.80])
        c1 = len(verts); verts.append([0.0, 0.0, 1.48])
        last = (n_rings - 1) * n_seg
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([c0, j, i]); tris.append([c1, last + i, last + j])
        bv, bt = np.asarray(verts, float), np.asarray(tris, int)

        guides = self._sample_guides()
        widest_hip = math.tau * 0.16
        for kind in ("sleeveless_top", "tshirt"):
            kw = starters.measurements_from_guides(kind, guides, bv, bt)
            self.assertIn("hem_girth", kw)
            self.assertGreaterEqual(kw["hem_girth"], widest_hip * 0.98)
            g = starters.draft(kind, **kw)
            front, back = g.pieces[0], g.pieces[1]
            hem_total = (
                curves.length(editing.edge_curve(front, front.outline[0]))
                + curves.length(editing.edge_curve(back, back.outline[0]))
            )
            self.assertAlmostEqual(hem_total, kw["hem_girth"] + kw["ease"], delta=1e-4)
            self.assertGreater(hem_total, widest_hip)

    def test_clear_pieces_from_body_and_merge_guide_dedup(self):
        # 1. Merge matching guides reuses them; differing used guides are kept distinct.
        guides = self._sample_guides()
        top1 = starters.draft_sleeveless_top()
        starters.place_on_human_guides(top1, "sleeveless_top", guides, facing_y=1)
        top2 = starters.draft_sleeveless_top()
        starters.place_on_human_guides(top2, "sleeveless_top", guides, facing_y=1)
        n_guides_before = len(top1.guides)
        starters.merge_garment(top1, top2)
        self.assertEqual(len(top1.guides), n_guides_before)

        # Shifted guides should preserve top1's existing Torso guide and add a new one for top3.
        top3 = starters.draft_sleeveless_top()
        starters.place_on_human_guides(top3, "sleeveless_top", guides, facing_y=1)
        starters.transform_garment_placement(top3, np.array([1.0, 0.0, 0.0]), np.eye(3))
        starters.merge_garment(top1, top3)
        self.assertEqual(len(top1.guides), n_guides_before + 1)

        # 2. Piece-vs-body clearance on a pure-numpy triangulated mesh (wider cylinder & buried box).
        from designblender.core import meshing

        def rect_mesh(garment, nx=4, ny=4):
            rest_all, vp_all, tris_all, tp_all = [], [], [], []
            v_off = 0
            for pi, piece in enumerate(garment.pieces):
                pts = np.array(list(piece.points.values()), dtype=float)
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                xs = np.linspace(lo[0], hi[0], nx + 1)
                ys = np.linspace(lo[1], hi[1], ny + 1)
                gx, gy = np.meshgrid(xs, ys, indexing="xy")
                verts = np.column_stack([gx.ravel(), gy.ravel()])
                tris = []
                w = nx + 1
                for j in range(ny):
                    for i in range(nx):
                        a = v_off + j * w + i
                        b, c, d = a + 1, a + w + 1, a + w
                        tris.append([a, b, c])
                        tris.append([a, c, d])
                rest_all.append(verts)
                vp_all.append(np.full(len(verts), pi, dtype=int))
                tris_all.append(np.array(tris, dtype=int))
                tp_all.append(np.full(len(tris), pi, dtype=int))
                v_off += len(verts)
            return meshing.GarmentMesh(
                pieces=[p.id for p in garment.pieces],
                rest=np.vstack(rest_all),
                vertex_piece=np.concatenate(vp_all),
                triangles=np.vstack(tris_all),
                triangle_piece=np.concatenate(tp_all),
                chains=[],
                edge_vertices={},
            )

        g_tube = starters.draft_tube(panels=4, start_girth=0.60, end_girth=0.60, length=0.30, ease=0.02)
        # Body cylinder wider than tube placement (r=0.14 > r_tube=0.10) forces outward clearance.
        bv, bt = _make_cylinder(radius=0.14, length=0.60, n_seg=32, n_rings=10)
        mesh = rect_mesh(g_tube)
        unclear, moved = starters.clear_pieces_from_body(g_tube, mesh, bv, bt)
        self.assertEqual(unclear, [])
        self.assertEqual(len(moved), 4)
        # Verify zero vertices inside body after clearance.
        from designblender.core import placement as core_placement
        pos = np.empty((len(mesh.rest), 3))
        for i, pid in enumerate(mesh.pieces):
            own = mesh.vertex_piece == i
            pos[own] = core_placement.positions(g_tube, g_tube.piece(pid), mesh.rest[own])
        self.assertEqual(checks.check_body_penetration(bv, bt, pos).count, 0)

        # Buried inside a massive solid cylinder (r=2.0) -> cannot clear, reports piece names without throwing them away.
        big_v, big_t = _make_cylinder(radius=2.0, length=4.0, n_seg=24, n_rings=6)
        g_buried = starters.draft_tube(panels=2, start_girth=0.30, end_girth=0.30, length=0.25)
        m_buried = rect_mesh(g_buried)
        orig_locs = [p.placement.location for p in g_buried.pieces]
        unclear_b, moved_b = starters.clear_pieces_from_body(g_buried, m_buried, big_v, big_t)
        self.assertEqual(len(unclear_b), 2)
        self.assertEqual(moved_b, {})
        self.assertEqual([p.placement.location for p in g_buried.pieces], orig_locs)

    def test_merging_knows_every_kind_of_garment_data(self):
        # A new field must be carried over in merge_garment before it is added here.
        self.assertEqual({f.name for f in dataclasses.fields(document.Garment)}, {
            "name", "default_fabric", "fabrics", "pieces", "seams", "pairs", "guides",
        "particle_distance", "next_id", "attachments", "stitches", "elastics", "trims",
        "sizes", "base_size", "current_size", "size_base", "colorways", "current_colorway", "tacks"})

    def test_trim_starter_round_trip_renewal_and_merge(self):
        from designblender.core import fabrics, trims
        source = starters.draft_sleeveless_top()
        piece = source.pieces[0]
        fabric = fabrics.add_fabric(source)
        trim = trims.add_trim(source, spans=[document.Span(piece.outline[0].id, .2, .8)],
                              kind='binding', width=.006, fabric=fabric.id, color=(.2, .3, .4))
        saved = starters.prepare_for_save(source)
        loaded = document.loads(document.dumps(saved))
        self.assertEqual(loaded.trims, source.trims)
        fresh = starters.renew_ids(loaded)
        self.assertEqual(len(fresh.trims), 1)
        document.validate(fresh)
        target = starters.draft_skirt()
        before = document.dumps(source)
        _, mapping = starters.merge_garment(target, loaded)
        copied, = target.trims
        self.assertEqual(copied.id, mapping[trim.id])
        self.assertNotEqual(copied.id, trim.id)
        self.assertEqual(copied.spans, [document.Span(mapping[piece.outline[0].id], .2, .8)])
        self.assertEqual(copied.fabric, mapping[fabric.id])
        self.assertEqual((copied.kind, copied.width, copied.color), (trim.kind, trim.width, trim.color))
        self.assertEqual(document.dumps(source), before)
        self.assertEqual(document.loads(document.dumps(target)), target)
        document.validate(target)

    def test_merged_pieces_keep_their_own_particle_distance(self):
        target, source = starters.draft("tube"), starters.draft("scarf")
        target.particle_distance, source.particle_distance = .02, .007
        source.pieces[0].particle_distance = .005
        before = [p.particle_distance for p in target.pieces]
        ids, _ = starters.merge_garment(target, source)
        self.assertEqual([target.piece(i).particle_distance for i in ids], [.005, .007, .007])
        self.assertEqual([p.particle_distance for p in target.pieces[:len(before)]], before)


if __name__ == "__main__":
    unittest.main()
