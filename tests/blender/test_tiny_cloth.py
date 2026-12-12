# SPDX-License-Identifier: Apache-2.0
"""A miniature character should get the same drape on the same triangles."""
from dataclasses import replace
import unittest

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import attachments, cloth_scale, document, editing, elastic, fabrics, meshing, pins, tacks
from designblender.core.document import new_garment
from designblender.solver import outfit
from pockets import coupon
from samples import add_rectangle
from test_solver import ellipsoid

STEP = 1 / 120


def sheet(unit):
    garment = new_garment('Sheet')
    piece = add_rectangle(garment, 'Panel', .625, .4)
    garment.particle_distance = .06
    mesh = meshing.build(garment, cdt)
    editing.scale_garment(garment, unit)
    garment.fabrics[0].thickness *= unit
    pins.add(garment, piece.id, (.3 * unit, .35 * unit))
    tacks.add(garment, piece.id, (.1 * unit, .1 * unit), piece.id, (.35 * unit, .1 * unit),
              length=.24 * unit)
    elastic.set_edges(garment, [piece.outline[2].id], 85, .2)
    mesh = replace(mesh, rest=mesh.rest * unit)
    xyz = np.column_stack((mesh.rest, np.full(len(mesh.rest), .3 * unit)))
    data, warnings = solver.cloth_input(garment, mesh, xyz)
    assert not warnings and data.pins and data.tacks and data.elastics
    data.pressures = [.15] * len(mesh.triangles)
    data.point_masses = np.full(len(xyz), .00001 * unit**2)
    return data


class TinyClothTest(unittest.TestCase):
    def test_hang_and_resume_with_steam_pin_tack_elastic_and_pressure(self):
        def replay(unit):
            data = sheet(unit)
            sim = solver.backend().start(data, gravity=0.)
            self.addCleanup(sim.close)
            sim.set_rest_scale(1.001)
            sim.set_triangle_rest_scales(np.full(len(data.triangles), .999))
            for _ in range(12):
                sim.step(STEP)
            before = sim.positions()
            settled = sim.hang(4)
            self.assertGreater(np.max(np.abs(settled - before)), 0.)
            sim.end_hang(True)
            sim.step(STEP)
            return np.array([settled, sim.positions()]) / unit

        np.testing.assert_array_equal(replay(1.), replay(1 / 64))
        self.assertTrue(np.isfinite(replay(16.)).all())

    def test_pocket_stands_off_by_the_scaled_contact_gap(self):
        garment, _, _ = coupon(frozen=True)
        editing.scale_garment(garment, 1 / 64)
        garment.fabrics[0].thickness /= 64
        mesh = meshing.build(garment, cdt)
        gap = garment.fabrics[0].thickness + .0015 / 128
        self.assertTrue(mesh.chains)
        for chain in mesh.chains:
            self.assertAlmostEqual(chain.gap, gap)
        xyz = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        xyz[mesh.vertex_piece == 1] += [.15 / 64, .1 / 64, gap]
        data, _ = solver.cloth_input(garment, mesh, xyz)
        sim = solver.backend().start(data, gravity=0.)
        self.addCleanup(sim.close)
        sim.step(STEP)
        self.assertLess(sim.motion(), gap / 10)

    def test_same_motion_with_pin_grab_wind_pressure_fit_and_steam(self):
        def replay(unit):
            data = sheet(unit)
            sim = solver.backend().start(data, floor=.25 * unit)
            self.addCleanup(sim.close)
            sim.set_wind([((.1, .2, .3), .2, 10)])
            sim.grab([0], data.positions[:1] + np.array([0, 0, .005]) * unit)
            sim.step(STEP)
            sim.release()
            sim.set_rest_scale(1.001)
            sim.set_triangle_rest_scales(np.full(len(data.triangles), .999))
            samples = []
            for _ in range(12):
                sim.step(STEP)
                samples.append(np.r_[sim.positions().ravel(), sim.motion()] / unit)
            self.assertGreater(sim.motion(), 0.)
            return samples

        np.testing.assert_array_equal(replay(1.), replay(1 / 64))

    def test_animation_returns_scene_positions(self):
        def replay(unit):
            data = sheet(unit)
            data.locked[0] = True
            body = ellipsoid(.1, (.3, .2, .19), around=12, up=8)
            body.positions *= unit
            moved = replace(body, positions=body.positions + np.array([0, 0, .005]) * unit)
            matrix = np.eye(4)
            matrix[0, 3] = .003 * unit
            sim = solver.backend().start_animation(data, [body])
            self.addCleanup(sim.close)
            steps = sim.begin_frame([moved], matrix, 2 * STEP)
            for i in range(steps):
                sim.animation_step((i + 1) / steps, 2 * STEP / steps)
            return sim.relieve_frame() / unit

        np.testing.assert_array_equal(replay(1.), replay(1 / 64))

    def test_cached_layer_moves_to_the_recorded_scene_position(self):
        unit = 1 / 64
        under, over = sheet(unit), sheet(unit)
        under.positions[:, 2] -= .05 * unit
        data, (cached, _) = outfit.combine([('Under', under, True), ('Over', over, False)])
        data.cached_regions = [cached]
        data.cached_before = data.positions.copy()
        data.cached_after = data.positions.copy()
        data.cached_after[cached, 0] += .004 * unit
        sim = solver.backend().start_animation(data)
        self.addCleanup(sim.close)
        steps = sim.begin_frame([], np.eye(4), 2 * STEP)
        for i in range(steps):
            data.frame_fraction = (i + 1) / steps
            sim.animation_step(data.frame_fraction, 2 * STEP / steps)
        np.testing.assert_allclose(sim.positions()[cached], data.cached_after[cached], atol=1e-12)

    def test_undersized_triangles_report_scene_lengths(self):
        data = sheet(1 / 64)
        data.metric_rest = True
        data.metric *= .01
        with self.assertRaisesRegex(solver.SolverError, r'0\.009375 mm thick needs at least 0\.03129 mm'):
            solver.backend().start(data)

    def test_stretched_square_can_turn_without_losing_clearance(self):
        g = new_garment('Square')
        add_rectangle(g, 'Panel', .03, .03)
        g.particle_distance = .001
        fabrics.apply_preset(g, g.default_fabric, 'Cotton Poplin')
        mesh = meshing.build(g, cdt)
        x, y = (1.05 * (mesh.rest - .015)).T
        for angle in (0, np.pi / 4, np.pi / 2):
            c, s = np.cos(angle), np.sin(angle)
            positions = np.column_stack((c*x-s*y, s*x+c*y, np.zeros_like(x)))
            data, _ = solver.cloth_input(g, mesh, positions)
            self.assertEqual(cloth_scale.unit(data.rest, mesh.vertex_piece, positions), 1 / 32)
            sim = solver.backend().start(data, gravity=0.)
            self.addCleanup(sim.close)
            sim.step(STEP)
            self.assertTrue(np.isfinite(sim.positions()).all())

    def test_small_charts_on_a_large_placed_surface_stay_at_scene_scale(self):
        g = new_garment('Stretched')
        add_rectangle(g, 'Panel', .02, .02)
        g.particle_distance = .004
        mesh = meshing.build(g, cdt)
        x, y = mesh.rest.T * 10
        for angle in (0., .8):
            positions = np.column_stack((x * np.cos(angle), y, x * np.sin(angle)))
            data, _ = solver.cloth_input(g, mesh, positions)
            self.assertEqual(data.working_unit(), 1.)

    def test_unplaced_panel_does_not_set_bib_fabric_grip_or_band(self):
        g = new_garment('Bib')
        bib = add_rectangle(g, 'Bib', .01, .01)
        bib.placement = document.Placement()
        add_rectangle(g, 'Unplaced', .04, .04)
        g.particle_distance = .0004
        fabrics.apply_preset(g, g.default_fabric, 'Cotton Poplin')
        pin = pins.add(g, bib.id, (.005, .005))
        band = attachments.add_attachment(g, [bib.outline[0].id], 'other')
        mesh = meshing.build(g, cdt, [bib.id])
        xyz = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        data, _ = solver.cloth_input(g, mesh, xyz)
        self.assertAlmostEqual(data.thickness, .0004 / 64)
        self.assertAlmostEqual(pin.radius, document.Pin.radius / 64)
        self.assertAlmostEqual(band.width, document.Attachment.width / 64)
        self.assertLess(len(data.pins[0].patch.vertices), len(xyz) / 10)
        self.assertLess(len(data.holds[0].vertices), len(xyz) / 5)
        sim = solver.backend().start(data, gravity=0.)
        self.addCleanup(sim.close)
        sim.step(STEP)

    def test_sliver_on_a_wedge_names_the_body_mesh(self):
        body = solver.Body(np.array([(0, 0, .01), (.01, 0, .01), (.005, 4e-9, .01), (.003, .005, .015)]),
                           np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]))
        with self.assertRaisesRegex(solver.SolverError, 'body mesh is too narrow'):
            solver.backend().start(sheet(1 / 64), [body])

    def test_body_import_reports_the_area_in_the_scene(self):
        data = sheet(1 / 64)
        body = ellipsoid(.1 / 64, (0, 0, 0), around=8, up=6)
        body.positions[1] = body.positions[0]
        with self.assertRaisesRegex(solver.SolverError, r'body triangle.*at least 1\.22070313e-08 mm²'):
            solver.backend().start(data, [body])
