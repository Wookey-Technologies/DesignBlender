# SPDX-License-Identifier: Apache-2.0
import math
import unittest

import numpy as np

from designblender.core import placement
from designblender.core.document import Guide, Placement
from samples import two_panels


def _quat(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(0.5 * angle)
    return (math.cos(0.5 * angle), *(axis * s))


def _add_guide(garment, start_radius, end_radius, length=0.6,
               location=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0), name="Torso"):
    guide = Guide(garment.new_id("guide"), name, location, rotation, length, start_radius, end_radius)
    garment.guides.append(guide)
    return guide


class PlacementTest(unittest.TestCase):
    def test_section_check_finds_same_side_and_wrong_opening(self):
        front = np.array([[-.5, 1., -.2], [.5, 1., .2]])
        back = front * [1, -1, 1]
        for scale in (.003, 1., 10.):
            rot = placement.rotation_matrix(_quat([1, 2, 3], .91))
            center = np.array([24., -18., 3.])
            world = lambda points: points @ rot.T * scale + center
            check = lambda a, b: placement.section_problems(
                [world(a), world(b)], center, rot[:, 2], scale)
            self.assertEqual(check(front, back), [])
            self.assertIn("same side", " ".join(check(front, back + [0, 3, 0])))
            # A waistband at the neck, or a cape neckline around the head.
            self.assertIn("does not reach", " ".join(check(front + [0, 0, 3], back + [0, 0, 3])))

    def test_flat(self):
        g = two_panels()
        piece, half = g.pieces[0], math.sqrt(0.5)
        points = np.array([(0.0, 0.0), (0.1, 0.0), (0.0, 0.2)])
        with self.assertRaisesRegex(placement.PlacementError, "Front is not placed"):
            placement.positions(g, piece, points)
        # A quarter turn about +X stands the piece up, its front toward -Y.
        piece.placement = Placement(location=(1.0, 2.0, 3.0), rotation=(half, half, 0.0, 0.0))
        np.testing.assert_allclose(placement.positions(g, piece, points),
                                   [(1, 2, 3), (1.1, 2, 3), (1, 2, 3.2)], atol=1e-12)

    def test_origin_and_directions_cylinder_and_cone(self):
        g = two_panels()
        piece = g.pieces[0]
        cyl = _add_guide(g, 0.2, 0.2, length=0.5)
        cone = _add_guide(g, 0.25, 0.15, length=0.5, name="Skirt")

        # Cylinder: origin at (around, height), +X along increasing around, +Y along +Z.
        around, height = 0.7, 0.65  # height intentionally outside 0..length
        piece.placement = Placement(guide=cyl.id, around=around, height=height, wrap=1.0)
        eps = 1e-6
        pts = placement.positions(g, piece, np.array([(0.0, 0.0), (eps, 0.0), (0.0, eps)]))
        origin = np.array([0.2 * math.cos(around), 0.2 * math.sin(around), height])
        np.testing.assert_allclose(pts[0], origin, atol=1e-12)
        dx = (pts[1] - pts[0]) / eps
        dy = (pts[2] - pts[0]) / eps
        np.testing.assert_allclose(dx, [-math.sin(around), math.cos(around), 0.0], atol=1e-5)
        np.testing.assert_allclose(dy, [0.0, 0.0, 1.0], atol=1e-5)
        normal = np.cross(dx, dy)
        np.testing.assert_allclose(normal, [math.cos(around), math.sin(around), 0.0], atol=1e-5)

        # Cone: height outside 0..length continues the cone linearly.
        around, height = -1.1, -0.1
        slope = (cone.end_radius - cone.start_radius) / cone.length
        r = cone.start_radius + slope * height
        piece.placement = Placement(guide=cone.id, around=around, height=height, wrap=1.0)
        pts = placement.positions(g, piece, np.array([(0.0, 0.0), (eps, 0.0), (0.0, eps)]))
        origin = np.array([r * math.cos(around), r * math.sin(around), height])
        np.testing.assert_allclose(pts[0], origin, atol=1e-12)
        dx = (pts[1] - pts[0]) / eps
        dy = (pts[2] - pts[0]) / eps
        e_r = np.array([math.cos(around), math.sin(around), 0.0])
        e_theta = np.array([-math.sin(around), math.cos(around), 0.0])
        expected_dy = (slope * e_r + np.array([0.0, 0.0, 1.0])) / math.hypot(1.0, slope)
        expected_n = (e_r - slope * np.array([0.0, 0.0, 1.0])) / math.hypot(1.0, slope)
        np.testing.assert_allclose(dx, e_theta, atol=1e-5)
        np.testing.assert_allclose(dy, expected_dy, atol=1e-5)
        normal = np.cross(dx, dy)
        np.testing.assert_allclose(normal, expected_n, atol=1e-5)
        self.assertGreater(np.dot(normal, e_r), 0.0)

    def test_front_normal_outward_across_surface(self):
        g = two_panels()
        piece = g.pieces[0]
        guides = [
            _add_guide(g, 0.2, 0.2, length=0.5, name="Cyl"),
            _add_guide(g, 0.3, 0.15, length=0.5, name="Narrow"),
            _add_guide(g, 0.15, 0.3, length=0.5, name="Wide"),
        ]
        eps = 1e-6
        samples = [(0.0, 0.0), (0.15, 0.08), (-0.12, -0.07), (0.08, -0.09)]
        for guide in guides:
            slope = (guide.end_radius - guide.start_radius) / guide.length
            for wrap in (0.0, 0.4, 1.0):
                piece.placement = Placement(guide=guide.id, around=0.5, height=0.25, wrap=wrap)
                for u, v in samples:
                    pts = placement.positions(
                        g, piece, np.array([(u, v), (u + eps, v), (u, v + eps)])
                    )
                    normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
                    normal /= np.linalg.norm(normal)
                    radial = np.array([pts[0, 0], pts[0, 1], 0.0])
                    radial /= np.linalg.norm(radial)
                    self.assertGreater(np.dot(normal, radial), 0.5)
                    if wrap == 1.0:
                        expected_n = (radial - slope * np.array([0.0, 0.0, 1.0])) / math.hypot(1.0, slope)
                        np.testing.assert_allclose(normal, expected_n, atol=1e-5)

    def test_no_stretching_and_surface_geometry(self):
        g = two_panels()
        piece = g.pieces[0]
        guides = [
            _add_guide(g, 0.2, 0.2, length=0.6, name="Cyl"),
            _add_guide(g, 0.3, 0.15, length=0.6, name="Narrow"),
            _add_guide(g, 0.15, 0.3, length=0.6, name="Wide"),
        ]
        n = 25
        xs = np.linspace(-0.18, 0.18, n)
        ys = np.linspace(-0.12, 0.12, n)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        dx = xs[1] - xs[0]
        dy = ys[1] - ys[0]
        dd = math.hypot(dx, dy)

        for guide in guides:
            slope = (guide.end_radius - guide.start_radius) / guide.length
            for wrap in (0.0, 0.25, 0.5, 0.75, 1.0):
                piece.placement = Placement(guide=guide.id, around=0.4, height=0.3, wrap=wrap)
                mapped = placement.positions(g, piece, grid).reshape(n, n, 3)

                # Compare short segment lengths along X, Y, and both diagonals.
                seg_x = np.linalg.norm(mapped[1:, :, :] - mapped[:-1, :, :], axis=-1)
                seg_y = np.linalg.norm(mapped[:, 1:, :] - mapped[:, :-1, :], axis=-1)
                seg_d1 = np.linalg.norm(mapped[1:, 1:, :] - mapped[:-1, :-1, :], axis=-1)
                seg_d2 = np.linalg.norm(mapped[1:, :-1, :] - mapped[:-1, 1:, :], axis=-1)
                np.testing.assert_allclose(seg_x, dx, rtol=1e-3)
                np.testing.assert_allclose(seg_y, dy, rtol=1e-3)
                np.testing.assert_allclose(seg_d1, dd, rtol=1e-3)
                np.testing.assert_allclose(seg_d2, dd, rtol=1e-3)

                flat = mapped.reshape(-1, 3)
                if wrap == 1.0:
                    # Every point lies on the guide's cone/cylinder surface.
                    radii = np.hypot(flat[:, 0], flat[:, 1])
                    expected_radii = guide.start_radius + slope * flat[:, 2]
                    np.testing.assert_allclose(radii, expected_radii, atol=1e-12)
                elif wrap > 0.0 and slope == 0.0:
                    # Partial wrap on a cylinder lies on the tangent cylinder of radius r / wrap.
                    r = guide.start_radius
                    r_eff = r / wrap
                    e_r = np.array([math.cos(0.4), math.sin(0.4), 0.0])
                    center_xy = (r - r_eff) * e_r[:2]
                    dist = np.hypot(flat[:, 0] - center_xy[0], flat[:, 1] - center_xy[1])
                    np.testing.assert_allclose(dist, r_eff, atol=1e-12)
                elif wrap > 0.0 and slope != 0.0:
                    # Partial wrap on a cone keeps slant distance from apex and tan(a') = tan(a) / wrap.
                    z_apex = -guide.start_radius / slope
                    apex = np.array([0.0, 0.0, z_apex])
                    origin = placement.positions(g, piece, np.array([(0.0, 0.0)]))[0]
                    # Check half-angle a' with tan(a') = |slope| / wrap.
                    a_prime = math.atan(abs(slope) / wrap)
                    # Build the partial-wrap cone axis from origin's tangent frame.
                    e_r = np.array([math.cos(0.4), math.sin(0.4), 0.0])
                    inv_sec = 1.0 / math.hypot(1.0, slope)
                    sin_b = slope * inv_sec
                    t_y = sin_b * e_r + np.array([0.0, 0.0, inv_sec])
                    n_vec = inv_sec * e_r - np.array([0.0, 0.0, sin_b])
                    s_sign = 1.0 if slope > 0 else -1.0
                    axis = math.cos(a_prime) * t_y - s_sign * math.sin(a_prime) * n_vec
                    from_apex = flat - apex
                    slant = np.linalg.norm(from_apex, axis=-1)
                    cos_ang = np.abs(from_apex @ axis) / slant
                    np.testing.assert_allclose(cos_ang, math.cos(a_prime), atol=1e-12)
                    # Origin slant distance matches the original cone's slant distance.
                    r_h = guide.start_radius + slope * 0.3
                    np.testing.assert_allclose(
                        np.linalg.norm(origin - apex),
                        r_h * math.hypot(1.0, slope) / abs(slope),
                        atol=1e-12,
                    )

    def test_tilt(self):
        g = two_panels()
        piece = g.pieces[0]
        cone = _add_guide(g, 0.3, 0.2, length=0.5)
        eps = 1e-6
        around, height = 0.3, 0.2

        # Quarter turn CCW seen from the front: +X goes along +Y (axis), +Y goes along -X (-around).
        piece.placement = Placement(guide=cone.id, around=around, height=height, tilt=0.0, wrap=1.0)
        p0 = placement.positions(g, piece, np.array([(0.0, 0.0), (eps, 0.0), (0.0, eps)]))
        t_x = (p0[1] - p0[0]) / eps
        t_y = (p0[2] - p0[0]) / eps

        piece.placement = Placement(
            guide=cone.id, around=around, height=height, tilt=math.pi / 2, wrap=1.0
        )
        p90 = placement.positions(g, piece, np.array([(0.0, 0.0), (eps, 0.0), (0.0, eps)]))
        np.testing.assert_allclose(p90[0], p0[0], atol=1e-12)
        np.testing.assert_allclose((p90[1] - p90[0]) / eps, t_y, atol=1e-5)
        np.testing.assert_allclose((p90[2] - p90[0]) / eps, -t_x, atol=1e-5)

        # Arbitrary tilt gives the same result as pre-rotating the 2D points.
        angle = 0.63
        pts = np.array([(0.0, 0.0), (0.08, 0.03), (-0.05, 0.1), (0.04, -0.07)])
        c, s = math.cos(angle), math.sin(angle)
        rotated = pts @ np.array([[c, s], [-s, c]])
        piece.placement = Placement(guide=cone.id, around=around, height=height, tilt=angle, wrap=0.7)
        with_tilt = placement.positions(g, piece, pts)
        piece.placement = Placement(guide=cone.id, around=around, height=height, tilt=0.0, wrap=0.7)
        pre_rotated = placement.positions(g, piece, rotated)
        np.testing.assert_allclose(with_tilt, pre_rotated, atol=1e-12)

    def test_rotated_and_moved_guide_and_placement_transform(self):
        g = two_panels()
        piece = g.pieces[0]
        base = _add_guide(g, 0.25, 0.18, length=0.5, name="Base")
        g_rot = _quat((1.0, 2.0, -0.5), 0.9)
        g_loc = (1.5, -0.7, 2.2)
        moved = _add_guide(g, 0.25, 0.18, length=0.5, location=g_loc, rotation=g_rot, name="Moved")

        pts = np.array([(0.0, 0.0), (0.1, 0.0), (0.0, 0.12), (-0.08, 0.06)])
        piece.placement = Placement(guide=base.id, around=0.8, height=0.2, tilt=0.25, wrap=0.6)
        local_pts = placement.positions(g, piece, pts)

        # First check guide's own rotation and location.
        piece.placement = Placement(guide=moved.id, around=0.8, height=0.2, tilt=0.25, wrap=0.6)
        on_moved = placement.positions(g, piece, pts)
        Rg = placement.rotation_matrix(g_rot)
        expected_moved = local_pts @ Rg.T + g_loc
        np.testing.assert_allclose(on_moved, expected_moved, atol=1e-12)

        # Now add placement.rotation (about piece's local origin, in world axes) and placement.location.
        p_rot = _quat((0.0, 1.0, 1.0), -0.6)
        p_loc = (0.3, -0.4, 0.5)
        piece.placement = Placement(
            guide=moved.id, around=0.8, height=0.2, tilt=0.25, wrap=0.6,
            location=p_loc, rotation=p_rot,
        )
        final = placement.positions(g, piece, pts)
        Rp = placement.rotation_matrix(p_rot)
        world_origin = expected_moved[0]
        expected_final = (expected_moved - world_origin) @ Rp.T + world_origin + p_loc
        np.testing.assert_allclose(final, expected_final, atol=1e-12)
        # Origin only moves by p_loc since placement.rotation is about the piece's local origin.
        np.testing.assert_allclose(final[0], world_origin + p_loc, atol=1e-12)

    def test_wrap_tending_to_zero_matches_flat(self):
        g = two_panels()
        piece = g.pieces[0]
        pts = np.array([(0.0, 0.0), (0.15, 0.05), (-0.12, 0.1), (0.08, -0.11)])
        for start_r, end_r in ((0.2, 0.2), (0.3, 0.15), (0.15, 0.3)):
            guide = _add_guide(g, start_r, end_r, length=0.5)
            piece.placement = Placement(guide=guide.id, around=1.0, height=0.2, tilt=0.3, wrap=0.0)
            flat = placement.positions(g, piece, pts)
            piece.placement = Placement(guide=guide.id, around=1.0, height=0.2, tilt=0.3, wrap=1e-7)
            almost_flat = placement.positions(g, piece, pts)
            np.testing.assert_allclose(almost_flat, flat, atol=1e-6)

    def test_cone_tending_to_cylinder_matches_cylinder(self):
        g = two_panels()
        piece = g.pieces[0]
        cyl = _add_guide(g, 0.2, 0.2, length=0.5)
        pts = np.array([(0.0, 0.0), (0.2, 0.1), (-0.18, -0.12), (0.05, 0.15)])
        for wrap in (0.0, 0.5, 1.0):
            piece.placement = Placement(guide=cyl.id, around=0.6, height=0.2, tilt=0.2, wrap=wrap)
            cyl_pts = placement.positions(g, piece, pts)
            for delta in (1e-6, 1e-9, 1e-12, -1e-9, -1e-12):
                nearly = _add_guide(g, 0.2, 0.2 + delta, length=0.5)
                piece.placement = Placement(guide=nearly.id, around=0.6, height=0.2, tilt=0.2, wrap=wrap)
                cone_pts = placement.positions(g, piece, pts)
                np.testing.assert_allclose(cone_pts, cyl_pts, atol=1e-5)

    def test_apex_and_missing_guide_errors(self):
        g = two_panels()
        piece = g.pieces[0]
        # Cone narrows to apex at z = 1.0 (slope = -0.2).
        cone = _add_guide(g, 0.2, 0.1, length=0.5, name="Sleeve")

        # Missing guide ID.
        piece.placement = Placement(guide="guide-999")
        with self.assertRaisesRegex(placement.PlacementError, "Front.*guide-999"):
            placement.positions(g, piece, np.array([(0.0, 0.0)]))

        # Origin at or past the apex.
        for height in (1.0, 1.2):
            piece.placement = Placement(guide=cone.id, height=height)
            with self.assertRaisesRegex(placement.PlacementError, "Front.*apex"):
                placement.positions(g, piece, np.array([(0.0, 0.0)]))

        # Valid origin, but a point reaches or passes the apex.
        # At height = 0.8, r = 0.04, slant distance to apex = 0.04 * sqrt(1 + 0.04) / 0.2 ~= 0.204.
        piece.placement = Placement(guide=cone.id, height=0.8, wrap=1.0)
        with self.assertRaisesRegex(placement.PlacementError, "Front.*apex"):
            placement.positions(g, piece, np.array([(0.0, 0.0), (0.0, 0.25)]))

        # Widening cone (apex at z = -0.5) fails when extending downward past apex.
        wide = _add_guide(g, 0.1, 0.2, length=0.5, name="Flared")
        piece.placement = Placement(guide=wide.id, height=-0.5)
        with self.assertRaisesRegex(placement.PlacementError, "Front.*apex"):
            placement.positions(g, piece, np.array([(0.0, 0.0)]))
        piece.placement = Placement(guide=wide.id, height=-0.3)
        with self.assertRaisesRegex(placement.PlacementError, "Front.*apex"):
            placement.positions(g, piece, np.array([(0.0, 0.0), (0.0, -0.25)]))

    def test_closest_on_guide_undoes_origin_and_projects_points(self):
        g = two_panels()
        piece = g.pieces[0]
        guides = [
            _add_guide(g, 0.2, 0.2, length=0.5, name="Cyl"),
            _add_guide(
                g, 0.3, 0.12, length=0.6,
                location=(1.2, -0.4, 0.8),
                rotation=_quat((1.0, -1.0, 2.0), 1.1),
                name="MovedCone",
            ),
            _add_guide(
                g, 0.12, 0.3, length=0.6,
                location=(-0.5, 0.9, -0.3),
                rotation=_quat((0.0, 1.0, 0.0), 0.7),
                name="WideningCone",
            ),
        ]
        for guide in guides:
            slope = (guide.end_radius - guide.start_radius) / guide.length
            Rg = placement.rotation_matrix(guide.rotation)
            for around, height in ((0.0, 0.2), (1.3, 0.45), (-2.1, -0.1), (0.5, 0.7)):
                piece.placement = Placement(guide=guide.id, around=around, height=height, tilt=0.4, wrap=0.8)
                world_origin = placement.positions(g, piece, np.array([(0.0, 0.0)]))[0]
                got_around, got_height = placement.closest_on_guide(guide, world_origin)
                self.assertAlmostEqual(got_around, around, places=12)
                self.assertAlmostEqual(got_height, height, places=12)

                # Moving along the outward normal keeps the same closest point on the guide.
                e_r = np.array([math.cos(around), math.sin(around), 0.0])
                normal = (e_r - slope * np.array([0.0, 0.0, 1.0])) / math.hypot(1.0, slope)
                offset_world = world_origin + 0.25 * (Rg @ normal)
                got_around, got_height = placement.closest_on_guide(guide, offset_world)
                self.assertAlmostEqual(got_around, around, places=12)
                self.assertAlmostEqual(got_height, height, places=12)

        # A point beyond the apex projects to the apex height.
        cone = _add_guide(g, 0.2, 0.1, length=0.5, name="ApexCone")  # apex at z = 1.0
        _, h = placement.closest_on_guide(cone, (0.02, 0.0, 1.5))
        self.assertAlmostEqual(h, 1.0, places=12)

    def test_empty_points(self):
        g = two_panels()
        piece = g.pieces[0]
        guide = _add_guide(g, 0.2, 0.15, length=0.5)
        piece.placement = Placement(guide=guide.id, around=0.3, height=0.2)
        result = placement.positions(g, piece, np.empty((0, 2)))
        self.assertEqual(result.shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
