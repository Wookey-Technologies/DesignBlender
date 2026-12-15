# SPDX-License-Identifier: Apache-2.0
import math
import time
import unittest
from unittest import mock

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import Seam, Span, new_garment
from designblender.core.editing import add_polygon
from designblender.solver import sansar_clothfit
from samples import add_rectangle, two_panels
from small_details import pattern

STEP = 1 / 120


def ellipsoid(radii, center, around=48, up=32):
    """A closed body with triangles facing outward."""
    points = [(0, 0, -1)]
    for v in range(1, up):
        t = math.pi * v / up - math.pi / 2
        points += [(math.cos(t) * math.cos(p), math.cos(t) * math.sin(p), math.sin(t))
                   for p in (2 * math.pi * u / around for u in range(around))]
    points.append((0, 0, 1))
    top, faces = len(points) - 1, []
    at = lambda v, u: 1 + (v - 1) * around + u % around
    for u in range(around):
        faces += [(0, at(1, u + 1), at(1, u)), (top, at(up - 1, u), at(up - 1, u + 1))]
        for v in range(1, up - 1):
            faces += [(at(v, u), at(v, u + 1), at(v + 1, u + 1)), (at(v, u), at(v + 1, u + 1), at(v + 1, u))]
    return solver.Body(np.array(points) * radii + center, np.array(faces))


def around_body(mesh, radius, gap, base):
    """Bend two 0.5 m wide panels into half circles, `gap` apart at the sides."""
    opening = gap / 2 / radius
    angle = opening + mesh.rest[:, 0] / 0.5 * (math.pi - 2 * opening)
    angle = np.where(mesh.vertex_piece == 0, -angle, angle)  # front toward -Y
    return np.column_stack([-radius * np.cos(angle), radius * np.sin(angle) * 0.85, base + mesh.rest[:, 1]])


def largest_stretch(mesh, positions):
    pairs = np.concatenate([mesh.triangles[:, [0, 1]], mesh.triangles[:, [1, 2]], mesh.triangles[:, [2, 0]]])
    now = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    rest = np.linalg.norm(mesh.rest[pairs[:, 0]] - mesh.rest[pairs[:, 1]], axis=1)
    return (now / rest).max()


class InputTest(unittest.TestCase):
    def test_seam_information_names_only_the_runs_that_are_sewn(self):
        from designblender.core import sewing
        g = two_panels()
        g.seams[0].zipper = sewing.Zipper(closed=.3)
        g.seams[1].enabled = False
        mesh = meshing.build(g, cdt)
        data, _ = solver.cloth_input(g, mesh, np.zeros((len(mesh.rest), 3)))
        self.assertEqual(len(data.seam_info), len(data.seams))
        self.assertEqual({s.id for s in data.seam_info}, {g.seams[0].id})
        for info in data.seam_info:
            self.assertEqual(info.name, 'Front and Back')
            self.assertEqual(info.lengths, tuple(sewing.side_length(g, side) for side in (g.seams[0].a, g.seams[0].b)))

    def test_collision_search_follows_the_garment_spacing(self):
        rest = np.array([[0, 0], [.1, 0], [0, .1]])
        triangles = np.array([[0, 1, 2]])
        data = solver.ClothInput(positions=np.column_stack((rest, np.zeros(3))), rest=rest,
                                 triangles=triangles, metric=rest[triangles], locked=np.zeros(3, bool),
                                 seams=[], fabrics=[new_garment("Fabric").fabrics[0]], triangle_fabric=np.array([0]))
        coarse = sansar_clothfit._search_radius(data)
        data.rest *= .1
        fine = sansar_clothfit._search_radius(data)
        self.assertAlmostEqual(coarse / fine, 10)

    def test_grain_turns_the_metric(self):
        g = two_panels()
        g.pieces[0].grain = math.pi / 2  # warp along local -X
        mesh = meshing.build(g, cdt)
        data, warnings = solver.cloth_input(g, mesh, np.zeros((len(mesh.rest), 3)))
        self.assertEqual(warnings, [])
        corners = mesh.rest[mesh.triangles]
        front, back = mesh.triangle_piece == 0, mesh.triangle_piece == 1
        np.testing.assert_allclose(data.metric[back], corners[back], atol=1e-12)
        np.testing.assert_allclose(data.metric[front][..., 0], corners[front][..., 1], atol=1e-12)
        np.testing.assert_allclose(data.metric[front][..., 1], -corners[front][..., 0], atol=1e-12)

    def test_each_triangle_keeps_its_pieces_fabric(self):
        g = two_panels()
        other = type(g.fabrics[0])(g.new_id("fabric"), "Rib knit")
        g.fabrics.append(other)
        g.pieces[0].fabric = other.id
        g.pieces[0].points = {k: (x * 2, y) for k, (x, y) in g.pieces[0].points.items()}
        mesh = meshing.build(g, cdt)
        data, warnings = solver.cloth_input(g, mesh, np.zeros((len(mesh.rest), 3)))
        self.assertEqual(warnings, [])
        self.assertIs(data.fabrics[data.triangle_fabric[mesh.triangle_piece == 0][0]], other)
        for i, piece in enumerate(g.pieces):
            expected = piece.fabric or g.default_fabric
            self.assertEqual({data.fabrics[k].id for k in data.triangle_fabric[mesh.triangle_piece == i]}, {expected})

    def test_collision_limits_are_reported(self):
        g = two_panels()
        other = type(g.fabrics[0])(g.new_id("fabric"), "Denim", thickness=.0012, friction=.5)
        g.fabrics.append(other)
        g.pieces[1].fabric = other.id
        mesh = meshing.build(g, cdt)
        _, warnings = solver.cloth_input(g, mesh, np.zeros((len(mesh.rest), 3)))
        self.assertEqual(warnings, ["Collision friction is 0.5 for every piece (the highest assigned value).",
                                    "Collision thickness is 1.2 mm for every piece (the thickest assigned fabric)."])

    def test_missing_library_is_explained(self):
        with mock.patch.object(sansar_clothfit, "LIBRARY", __file__ + ".missing"):
            self.assertTrue(sansar_clothfit.library_missing())
            with self.assertRaisesRegex(solver.SolverError, "not included for this system"):
                solver.backend()

    def test_missing_export_fails_instead_of_skipping_a_built_solver(self):
        library = mock.Mock(spec=["dbs_version"])
        library.dbs_version.return_value = sansar_clothfit._VERSION
        with mock.patch.multiple(sansar_clothfit, LIBRARY=__file__, _library=None), \
                mock.patch.object(sansar_clothfit.ct, "CDLL", return_value=library):
            self.assertFalse(sansar_clothfit.library_missing())
            with self.assertRaisesRegex(solver.SolverError, "test_solver.py did not load: .*dbs_create"):
                solver.backend()
            self.assertIsNone(sansar_clothfit._library)


@unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built; run scripts/build_native.sh")
class SimulationTest(unittest.TestCase):
    def test_layer_crossing_does_not_blame_every_surface_stitch(self):
        from pockets import coupon
        g, mesh, positions = coupon()
        data, _ = solver.cloth_input(g, mesh, positions)
        self.assertTrue(data.surface_names)
        error = solver.SolverError("Spread the layered pieces apart. seed crossing faces 12 / 14")
        with mock.patch.object(sansar_clothfit._Simulation, "_call", side_effect=error):
            with self.assertRaisesRegex(solver.SolverError, "^Spread the layered pieces"):
                solver.backend().start(data, gravity=0)

    def test_display_closed_seams_do_not_certify_an_unfinished_native_join(self):
        from pockets import coupon
        from designblender.core import checks
        g, mesh, positions = coupon()
        positions[mesh.vertex_piece == 1, 2] = 1 + mesh.chains[0].gap + .00122
        data, _ = solver.cloth_input(g, mesh, positions)
        data.locked[:] = True
        sim = solver.backend().start(data, gravity=0)
        try:
            self.assertEqual(checks.check_open_seams(sim.positions(), mesh.chains,
                triangles=mesh.triangles).count, 0)
            self.assertFalse(sim.sewn())
            with self.assertRaisesRegex(solver.SolverError, r'1.22 mm.*could not safely finish'):
                for _ in range(720):
                    sim.step(STEP)
            self.assertFalse(sim.sewn())
            np.testing.assert_array_equal(sim.positions(), data.positions)
        finally:
            sim.close()

    def blocked_seam(self):
        from designblender.core import sewing
        g = new_garment('Blocked sewing')
        g.particle_distance = .03
        a = add_rectangle(g, 'Front', .06, .06)
        b = add_rectangle(g, 'Back', .06, .09)
        add_rectangle(g, 'Loose cloth', .06, .06)
        sewing.add_seam(g, [Span(a.outline[1].id)], [Span(b.outline[3].id, 1., 0.)])
        mesh = meshing.build(g, cdt)
        points = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        points[mesh.vertex_piece == 1, 0] += .12
        points[mesh.vertex_piece == 2, 0] += .4
        data, _ = solver.cloth_input(g, mesh, points)
        data.locked[:] = mesh.vertex_piece != 2
        return data

    def test_stalled_sewing_names_the_seam_and_lengths_without_closing_it(self):
        data = self.blocked_seam()
        sim = solver.backend().start(data, gravity=0)
        try:
            with self.assertRaisesRegex(solver.SolverError, r'Front and Back \(seam-\d+\).*different lengths.*6.0 cm.*9.0 cm'):
                for _ in range(720):
                    sim.step(STEP)
            self.assertFalse(sim.sewn())
            positions = sim.positions()
            np.testing.assert_array_equal(positions[data.locked], data.positions[data.locked])
            a, b = data.seams[0]
            self.assertGreater(np.linalg.norm(positions[a] - positions[b], axis=1).max(), .05)
        finally:
            sim.close()

    def test_handling_blocked_cloth_and_changing_gravity_restart_the_observation(self):
        data = self.blocked_seam()
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(500):
                sim.step(STEP)
            sim.set_gravity(0)
            for _ in range(300):
                sim.step(STEP)
            movable = np.flatnonzero(~data.locked)[:1]
            sim.grab(movable, data.positions[movable])
            for _ in range(650):
                sim.step(STEP)
            sim.release()
            for _ in range(300):
                sim.step(STEP)
            with self.assertRaisesRegex(solver.SolverError, 'Front and Back'):
                for _ in range(720):
                    sim.step(STEP)
        finally:
            sim.close()

    def sheet(self, size=0.3, state="active", distance=0.01):
        g = new_garment("Sheet")
        g.particle_distance = distance
        add_rectangle(g, "Sheet", size, size).state = state
        mesh = meshing.build(g, cdt)
        flat = np.column_stack([mesh.rest - size / 2, np.full(len(mesh.rest), 1.0)])
        return mesh, solver.cloth_input(g, mesh, flat)[0]

    def test_two_panels_are_sewn_around_a_body(self):
        g = two_panels()
        g.particle_distance = 0.015
        mesh = meshing.build(g, cdt)
        # Widest, 1.1 m around, below the 1 m tube, so the tube comes to rest on it.
        radii, center = np.array([0.19, 0.16, 0.6]), np.array([0, 0, 0.75])
        start = around_body(mesh, 0.21, 0.06, 0.75)
        data, _ = solver.cloth_input(g, mesh, start)
        sim = solver.backend().start(data, [ellipsoid(radii, center)])
        np.testing.assert_allclose(sim.positions(), start, atol=1e-9)
        self.assertFalse(sim.sewn())

        began, steps = time.perf_counter(), 900
        for _ in range(steps):
            before = sim.positions()
            sim.step(STEP)
            moved = np.linalg.norm(sim.positions() - before, axis=1).max()
            self.assertAlmostEqual(sim.motion(), moved, places=9)
        self.assertTrue(sim.sewn())
        print(f"{len(mesh.rest)} vertices, {steps} steps, "
              f"{(time.perf_counter() - began) / steps * 1000:.1f} ms each ", end="")
        end = sim.positions()
        for chain in mesh.chains:
            np.testing.assert_allclose(end[chain.a], end[chain.b], atol=1e-9)
        outside = np.linalg.norm((end - center) / radii, axis=1)
        self.assertGreater(outside.min(), 1.0)
        stretch = largest_stretch(mesh, end)
        print(f"stretch {stretch:.3f} ", end="")
        self.assertLess(stretch, 1.25)
        self.assertGreater(end[:, 2].min(), 0.65)  # resting on the wide part
        self.assertLess(end[:, 2].max(), 1.3)  # sank from 1.35
        sim.close()

    def test_seams_ignore_how_pieces_are_laid_out(self):
        g = new_garment("Two")
        g.particle_distance = 0.03
        a, b = (add_rectangle(g, name, 0.2, 0.2) for name in ("A", "B"))
        g.seams.append(Seam(g.new_id("seam"), [Span(a.outline[1].id)], [Span(b.outline[3].id, 1.0, 0.0)]))
        mesh = meshing.build(g, cdt)
        second = mesh.vertex_piece == 1
        # Side by side and folded along the seam.
        start = np.column_stack([np.where(second, 0.2, mesh.rest[:, 0]), np.where(second, mesh.rest[:, 0], 0.0),
                                 mesh.rest[:, 1]])
        ends = []
        for turn in (0, 90, 137, 180):
            data, _ = solver.cloth_input(g, mesh, start)
            cos, sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            data.rest = data.rest.copy()
            data.rest[second] = data.rest[second] @ [[cos, sin], [-sin, cos]]
            sim = solver.backend().start(data, gravity=0.0)
            for _ in range(60):
                sim.step(STEP)
            ends.append(sim.positions())
            sim.close()
        self.assertGreater(np.linalg.norm(ends[0] - start, axis=1).max(), 1e-3)  # it unfolds
        for end in ends[1:]:
            np.testing.assert_allclose(end, ends[0], atol=1e-5)

    def sew(self, garment, place, *seams):
        """Sew the seams, starting where place(piece index, x, y) puts the cloth."""
        for a, b in seams:
            garment.seams.append(Seam(garment.new_id("seam"), [a], [b]))
        garment.particle_distance = 0.02
        mesh = meshing.build(garment, cdt)
        start = np.array([place(i, x, y) for i, (x, y) in zip(mesh.vertex_piece, mesh.rest)], dtype=float)
        sim = solver.backend().start(solver.cloth_input(garment, mesh, start)[0], gravity=0.0)
        for _ in range(400):
            sim.step(STEP)
        self.assertTrue(sim.sewn())
        end = sim.positions()
        sim.close()
        for chain in mesh.chains:
            np.testing.assert_allclose(end[chain.a], end[chain.b], atol=1e-6)
        self.assertLess(largest_stretch(mesh, end), 1.25)

    def test_shoulder_seam(self):
        g = new_garment("Shoulder")
        front, back = (add_rectangle(g, name, 0.3, 0.3) for name in ("Front", "Back"))
        self.sew(g, lambda i, x, y: (0.3 - x if i else x, i * 0.05, y),  # back to back
                 (Span(front.outline[2].id), Span(back.outline[2].id, 1.0, 0.0)))

    def test_seam_that_starts_crossed_does_not_stop_the_simulation(self):
        g = new_garment("Unplaced")
        g.particle_distance = 0.02
        front, back = (add_rectangle(g, name, 0.3, 0.3) for name in ("Front", "Back"))
        g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[2].id)], [Span(back.outline[2].id, 1.0, 0.0)]))
        mesh = meshing.build(g, cdt)
        start = np.column_stack([mesh.rest[:, 0], mesh.vertex_piece * 0.05, mesh.rest[:, 1]])  # both face one way
        sim = solver.backend().start(solver.cloth_input(g, mesh, start)[0], gravity=0.0)
        for _ in range(240):
            sim.step(STEP)
        end, chain = sim.positions(), mesh.chains[0]
        sim.close()
        # It starts 0.3 m open at the ends. Twisted cloth cannot close it fully.
        self.assertLess(np.linalg.norm(end[chain.a] - end[chain.b], axis=1).max(), 0.05)

    def test_three_pieces_meet_at_a_point(self):
        g = new_garment("Corner")
        a, b, c = (add_rectangle(g, name, 0.2, 0.2) for name in "ABC")

        def corner_of_a_box(i, x, y):
            return [(x, y, -0.02), (0.22, y, x), (0.2 - y, 0.22, x)][i]

        self.sew(g, corner_of_a_box,
                 (Span(a.outline[1].id), Span(b.outline[3].id, 1.0, 0.0)),
                 (Span(b.outline[2].id), Span(c.outline[0].id, 1.0, 0.0)),
                 (Span(c.outline[3].id), Span(a.outline[2].id, 1.0, 0.0)))

    def test_dart(self):
        g = new_garment("Dart")
        corners = [(0, 0), (0.12, 0), (0.15, 0.15), (0.18, 0), (0.3, 0), (0.3, 0.3), (0, 0.3)]
        piece = add_polygon(g, "Panel", np.array(corners))
        self.sew(g, lambda i, x, y: (x, 0.0, y),
                 (Span(piece.outline[1].id), Span(piece.outline[2].id, 1.0, 0.0)))

    def test_free_fall(self):
        speed = fallen = 0.0
        for _ in range(60):
            speed = speed * 0.985 + 9.81 * STEP  # the solver's air drag
            fallen += speed * STEP
        for distance in (0.02, 0.01, 0.004):  # fine cloth must not fall slower
            with self.subTest(distance=distance):
                _, data = self.sheet(0.2, distance=distance)
                sim = solver.backend().start(data)
                for _ in range(60):
                    sim.step(STEP)
                np.testing.assert_allclose(1.0 - sim.positions()[:, 2], fallen, rtol=0.01)
                sim.close()

    def test_small_fine_piece_next_to_a_coarse_one(self):
        g = new_garment("Two")
        add_rectangle(g, "Coarse", 0.5, 0.5).particle_distance = 0.02
        add_rectangle(g, "Fine", 0.03, 0.03).particle_distance = 0.004
        mesh = meshing.build(g, cdt)
        start = np.column_stack([mesh.rest[:, 0], mesh.vertex_piece * 0.2, mesh.rest[:, 1]])
        sim = solver.backend().start(solver.cloth_input(g, mesh, start)[0])
        for _ in range(60):
            sim.step(STEP)
        np.testing.assert_allclose(start[:, 2] - sim.positions()[:, 2], 0.947, rtol=0.01)

    def test_curved_bodice_falls_freely(self):
        speed = fallen = 0.0
        for _ in range(60):
            speed = speed * 0.985 + 9.81 * STEP
            fallen += speed * STEP
        for distance in (0.02, 0.01):
            with self.subTest(distance=distance):
                g = pattern("curves", distance)
                mesh = meshing.build(g, cdt)
                start = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
                sim = solver.backend().start(solver.cloth_input(g, mesh, start)[0])
                try:
                    for _ in range(60):
                        sim.step(STEP)
                    np.testing.assert_allclose(1 - sim.positions()[:, 2], fallen, rtol=0.01)
                finally:
                    sim.close()

    def test_three_mm_clipped_corner_falls_freely(self):
        from measure_small_details import free_fall

        # The clipped panel bends. Compare its mean drop with half a second
        # of free fall under the same drag as test_free_fall.
        for distance in (0.02, 0.01):
            with self.subTest(distance=distance):
                fall = free_fall("clipped", distance)
                np.testing.assert_allclose(fall["mean_m"], 0.946937, rtol=0.01)

    def test_fine_spacing_advice_works_with_a_quarter_scale(self):
        g = new_garment("Patch")
        panel = add_rectangle(g, "Patch", .1, .1)
        g.particle_distance = .008

        def start():
            mesh = meshing.build(g, cdt, spacing_scale=.25)
            positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
            return solver.backend().start(solver.cloth_input(g, mesh, positions)[0])

        with self.assertRaisesRegex(solver.SolverError, r"effective spacing.*piece's own Particle Distance to 4 mm"):
            start()
        panel.particle_distance = .004
        start().close()

    def test_cloth_too_fine_for_its_thickness_is_refused(self):
        _, data = self.sheet(0.05, distance=0.002)
        with self.assertRaisesRegex(solver.SolverError, "at least 4 mm"):
            solver.backend().start(data)
        data.triangles = data.triangles[:0]
        with self.assertRaisesRegex(solver.SolverError, "no cloth"):
            solver.backend().start(data)

    def test_fine_cloth_lands_on_a_body(self):
        _, data = self.sheet(0.1, distance=0.004)
        sim = solver.backend().start(data, [ellipsoid(np.full(3, 0.1), np.array([0, 0, 0.85]))])
        for _ in range(60):
            sim.step(STEP)
        away = np.linalg.norm(sim.positions() - (0, 0, 0.85), axis=1)
        self.assertGreater(away.min(), 0.1)
        self.assertLess(away.min(), 0.104)

    def test_no_gravity_means_no_motion(self):
        _, data = self.sheet()
        sim = solver.backend().start(data, gravity=0.0)
        for _ in range(10):
            sim.step(STEP)
        np.testing.assert_allclose(sim.positions(), data.positions, atol=1e-6)

    def test_floor(self):
        _, data = self.sheet()
        sim = solver.backend().start(data, floor=0.95)
        for _ in range(120):
            sim.step(STEP)
        self.assertGreater(sim.positions()[:, 2].min(), 0.95 - 1e-6)
        self.assertLess(sim.positions()[:, 2].max(), 0.97)

    def test_frozen_pieces_stay_put(self):
        _, data = self.sheet(state="frozen")
        sim = solver.backend().start(data)
        for _ in range(20):
            sim.step(STEP)
        np.testing.assert_allclose(sim.positions(), data.positions, atol=1e-9)
        with self.assertRaisesRegex(solver.SolverError, "frozen"):
            sim.grab([0], [(0, 0, 2)])

    def test_grab_and_release(self):
        _, data = self.sheet()
        sim = solver.backend().start(data)
        corner = int(np.argmin(data.positions[:, :2].sum(axis=1)))
        held = data.positions[corner].copy()
        sim.grab([corner], [held])
        for _ in range(60):
            sim.step(STEP)
        z = sim.positions()[:, 2]
        self.assertLess(abs(z[corner] - held[2]), 0.02)
        self.assertLess(z.mean(), 0.95)
        sim.release()
        for _ in range(30):
            sim.step(STEP)
        self.assertLess(sim.positions()[corner, 2], held[2] - 0.05)

    def test_holding_a_patch_does_not_spike_fine_cloth(self):
        g = new_garment("Sheet")
        g.particle_distance = 0.006
        add_rectangle(g, "Sheet", 0.4, 0.4)
        mesh = meshing.build(g, cdt)
        flat = np.column_stack([mesh.rest - 0.2, np.ones(len(mesh.rest))])
        data, _ = solver.cloth_input(g, mesh, flat)
        patch = np.flatnonzero(np.hypot(flat[:, 0], flat[:, 1]) < 0.02)
        sim = solver.backend().start(data, gravity=0.0)
        stretch = 0
        for i in range(60):
            lift = 0.1 * min(1, (i + 1) / 30)
            sim.grab(patch, flat[patch] + (0, 0, lift))
            sim.step(STEP)
            stretch = max(stretch, largest_stretch(mesh, sim.positions()))
        print(f"largest stretch {stretch:.2f} ", end="")
        self.assertLess(stretch, 1.6)
        self.assertGreater(sim.positions()[patch, 2].mean(), 1.08)

    def test_grabbing_again_lets_go_of_the_rest(self):
        _, data = self.sheet()
        sim = solver.backend().start(data)
        left, right = int(np.argmin(data.positions[:, 0])), int(np.argmax(data.positions[:, 0]))
        sim.grab([left, right], data.positions[[left, right]])
        sim.grab([left], data.positions[[left]])
        for _ in range(60):
            sim.step(STEP)
        z = sim.positions()[:, 2]
        self.assertGreater(z[left], 0.97)
        self.assertLess(z[right], 0.9)

    def test_releasing_keeps_frozen_cloth_frozen(self):
        # Hold the free panel while it is sewn to a frozen one, then let go.
        g = new_garment("Strip")
        g.particle_distance = 0.02
        fixed, free = (add_rectangle(g, n, 0.2, 0.2) for n in ("Fixed", "Free"))
        fixed.state = "frozen"
        other = type(g.fabrics[0])(g.new_id("fabric"), "Heavy cloth", density=.4,
                                    stretch_weft=80000, stretch_warp=120000, bend_warp=3e-4, bend_weft=3e-4)
        g.fabrics.append(other)
        free.fabric = other.id
        g.seams.append(Seam(g.new_id("seam"), [Span(fixed.outline[1].id)],
                            [Span(free.outline[3].id, 1.0, 0.0)]))
        mesh = meshing.build(g, cdt)
        start = np.column_stack([mesh.rest[:, 0] + 0.205 * mesh.vertex_piece, mesh.rest[:, 1],
                                 np.ones(len(mesh.rest))])
        data, _ = solver.cloth_input(g, mesh, start)
        sim = solver.backend().start(data, gravity=0.0)
        edge = mesh.chains[0].b
        sim.grab(edge, start[edge])
        for _ in range(600):
            if sim.sewn():
                break
            sim.step(STEP)
        self.assertTrue(sim.sewn())
        sim.release()
        sim.set_gravity(-9.81)
        for _ in range(60):
            sim.step(STEP)
        still = data.locked
        np.testing.assert_allclose(sim.positions()[still], start[still], atol=1e-9)
        self.assertLess(sim.positions()[~still, 2].min(), 0.95)

    def test_bad_input_raises(self):
        _, data = self.sheet()
        data.positions[0, 0] = np.nan
        with self.assertRaises(ValueError):
            solver.backend().start(data)
        _, data = self.sheet()
        sim = solver.backend().start(data)
        with self.assertRaises(solver.SolverError):
            sim.step(-1.0)
        sim.close()
        with self.assertRaisesRegex(solver.SolverError, "closed"):
            sim.step(STEP)
