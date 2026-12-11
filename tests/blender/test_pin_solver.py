# SPDX-License-Identifier: Apache-2.0
import unittest
from dataclasses import replace

import numpy as np

from designblender import solver
from designblender.blender.delaunay import cdt
from designblender.core import buttons, document, meshing, pins
from designblender.solver.point_holds import STIFFNESS, body_target, pin_holds
from held_bands import cylinder, skirt
from measure_held_bands import body_distances
from samples import add_rectangle
from tangles import crossings
from test_solver import ellipsoid

STEP = 1 / 120


def sheet(distance=.01, density=.3):
    garment = document.new_garment('Pinned cloth')
    garment.particle_distance = distance
    garment.fabrics[0].density = density
    piece = add_rectangle(garment, 'Long panel', .12, .25)
    mesh = meshing.build(garment, cdt)
    positions = np.column_stack((mesh.rest[:, 0], np.zeros(len(mesh.rest)), 1-mesh.rest[:, 1]))
    return garment, piece, mesh, positions


def fit_on_horizontal_body():
    g, mesh, data, body = skirt(distance=.025, ease=.08, height=.18, flare=0)
    g.attachments.clear()
    for piece in g.pieces:
        for x in (-.12, .12):
            pins.add(g, piece.id, (x, .07), hold='body')
    turn = np.array(((0, 0, 1), (0, 1, 0), (-1, 0, 0)))
    body = solver.Body(body.positions @ turn.T, body.triangles)
    data, _ = solver.cloth_input(g, mesh, data.positions @ turn.T)
    distances = body_distances(body)
    sim = solver.backend().start(data, [body])
    scale, clearance, tangled = 1, np.inf, 0
    try:
        for step in range(480):
            if step >= 180:
                scale = sim.set_rest_scale(max(.8, scale-.1*STEP))
            sim.step(STEP)
            if step % 30 == 29:
                now = sim.positions()
                clearance = min(clearance, float(distances(now).min()))
                unique, remap = np.unique(now, axis=0, return_inverse=True)
                tangled = max(tangled, crossings(unique, remap[mesh.triangles]))
        return dict(points=len(mesh.rest), steps=480, fit=scale, clearance_mm=clearance*1000,
                    crossings=int(tangled), samples=16)
    finally:
        sim.close()


class PinInputTest(unittest.TestCase):
    def test_patch_has_area_even_between_coarse_points_and_keeps_starting_place(self):
        for distance in (.005, .01, .02):
            g, p, mesh, positions = sheet(distance)
            pin = pins.add(g, p.id, (.053, .017), radius=.01)
            data, warnings = solver.cloth_input(g, mesh, positions)
            self.assertEqual(warnings, [])
            held = data.pins[0]
            self.assertGreaterEqual(len(held.patch.vertices), 3)
            self.assertAlmostEqual(held.patch.stiffness.sum(), np.pi*.01**2*STIFFNESS)
            np.testing.assert_allclose(held.target + held.offsets, positions[held.patch.vertices])
            self.assertIsNone(pin.target)
            moved = positions + (1, 2, 3)
            after = solver.cloth_input(g, mesh, moved)[0].pins[0]
            np.testing.assert_allclose(after.target, held.target + (1, 2, 3))

    def test_stored_targets_use_empty_frame_and_invalid_pins_name_the_piece(self):
        g, p, mesh, positions = sheet()
        pin = pins.add(g, p.id, (.06, .02), target=(.3, .4, .5))
        matrix = np.array(((0, -1, 0, 2), (1, 0, 0, 3), (0, 0, 1, 4), (0, 0, 0, 1)))
        data, _ = solver.cloth_input(g, mesh, positions, matrix)
        np.testing.assert_allclose(data.pins[0].target, (1.6, 3.3, 4.5))
        pin.position = (4, 5)
        data, warnings = solver.cloth_input(g, mesh, positions)
        self.assertFalse(data.pins)
        self.assertEqual(len(warnings), 1)
        self.assertIn('Long panel', warnings[0])

    def test_frozen_off_and_disabled_pins_have_no_force(self):
        g, p, mesh, positions = sheet()
        pin = pins.add(g, p.id, (.06, .02))
        for state, enabled in (('frozen', True), ('off', True), ('active', False)):
            p.state, pin.enabled = state, enabled
            self.assertEqual(solver.cloth_input(g, mesh, positions)[0].pins, [])

    def test_buttons_apply_equal_forces_to_different_patch_sizes(self):
        g, p, _, _ = sheet()
        small = add_rectangle(g, 'Tab', .012, .012)
        a = buttons.add(g, p.id, (.06, .02))
        b = buttons.add(g, small.id, (.006, .006), buttonhole=True)
        buttons.fasten(g, [a.id], [b.id])
        mesh = meshing.build(g, cdt)
        data, _ = solver.cloth_input(g, mesh, np.column_stack((mesh.rest, np.zeros(len(mesh.rest)))))
        self.assertAlmostEqual(data.buttons[0].a.stiffness.sum(), data.buttons[0].b.stiffness.sum())

    def test_body_target_reselects_surface_for_every_start_in_any_orientation(self):
        body = cylinder()
        turn = np.array(((0, 0, 1), (0, 1, 0), (-1, 0, 0)))
        point = np.array((.2, 0, .7))
        target = body_target(point, [body], .003)
        turned = solver.Body(body.positions @ turn.T, body.triangles)
        np.testing.assert_allclose(body_target(point @ turn.T, [turned], .003), target @ turn.T, atol=1e-12)
        shifted = solver.Body(body.positions + (.01, 0, 0), body.triangles)
        self.assertGreater(np.linalg.norm(body_target(point, [shifted], .003)-target), .005)


class PinForceTest(unittest.TestCase):
    def test_free_buttons_fall_with_the_garment_instead_of_holding_it_in_space(self):
        g, p, _, _ = sheet(.03)
        other = add_rectangle(g, 'Second panel', .12, .25)
        button = buttons.add(g, p.id, (.1199, .125))
        hole = buttons.add(g, other.id, (.0001, .125), buttonhole=True)
        buttons.fasten(g, [button.id], [hole.id])
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        positions[:, 0] += np.where(mesh.vertex_piece == 0, -.12, .0014)
        held, _ = solver.cloth_input(g, mesh, positions)
        flat = mesh.rest[mesh.triangles]
        u, v = flat[:, 1]-flat[:, 0], flat[:, 2]-flat[:, 0]
        thirds = np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0])/6
        area = np.zeros(len(mesh.rest))
        for k in range(3):
            np.add.at(area, mesh.triangles[:, k], thirds)
        plain, _, flat_mesh, start = sheet(.03)
        free, _ = solver.cloth_input(plain, flat_mesh, start)
        center = np.average(positions, axis=0, weights=area)
        sims = [solver.backend().start(data) for data in (held, free)]
        try:
            for _ in range(60):
                for sim in sims:
                    sim.step(STEP)
                joined = np.average(sims[0].positions(), axis=0, weights=area)
                self.assertAlmostEqual(joined[2], sims[1].positions()[:, 2].mean()+.125, delta=.002)
                np.testing.assert_allclose(joined[:2], center[:2], atol=.002)
            self.assertLess(sims[0].positions()[:, 2].mean(), .8)
        finally:
            for sim in sims:
                sim.close()

    def test_space_pin_cannot_pull_cloth_through_a_body(self):
        g, p, mesh, positions = sheet(.02)
        positions[:, 1] = -.11
        body = ellipsoid(np.array((.1, .08, .3)), np.array((.06, 0, .88)), around=16, up=12)
        pins.add(g, p.id, (.06, .12), target=(.06, .12, .88), radius=.02)
        data, _ = solver.cloth_input(g, mesh, positions)
        distances = body_distances(body)
        sim = solver.backend().start(data, [body], gravity=0)
        try:
            for step in range(180):
                sim.step(STEP)
                if step % 30 == 29:
                    self.assertGreaterEqual(distances(sim.positions()).min(), -1e-7)
            self.assertLess(data.pins[0].patch.center(sim.positions())[1], 0)
        finally:
            sim.close()

    def test_opposing_pins_hold_while_fit_reaches_its_stretch_limit(self):
        g, p, mesh, positions = sheet(.01)
        for y in (.03, .22):
            pins.add(g, p.id, (.06, y))
        data, _ = solver.cloth_input(g, mesh, positions)
        sim = solver.backend().start(data, gravity=0)
        scale = 1
        try:
            for _ in range(360):
                scale = sim.set_rest_scale(max(.7, scale-.1*STEP))
                sim.step(STEP)
            self.assertLess(scale, .9)
            self.assertGreater(scale, .7)
            self.assertLess(sim.stretch(), 1.22)
            for pin in data.pins:
                self.assertLess(np.linalg.norm(pin.patch.center(sim.positions())-pin.target), .005)
        finally:
            sim.close()

    def test_one_pin_holds_a_kilogram_at_5_10_and_20_mm(self):
        for distance in (.005, .01, .02):
            with self.subTest(distance=distance):
                g, p, mesh, positions = sheet(distance, density=1/.03)
                pins.add(g, p.id, (.06, .015))
                data, _ = solver.cloth_input(g, mesh, positions)
                hold = data.pins[0]
                sim = solver.backend().start(data)
                try:
                    for _ in range(240):
                        sim.step(STEP)
                    slip = np.linalg.norm(hold.patch.center(sim.positions())-hold.target)
                    self.assertLess(slip, .005)
                    self.assertLess(sim.stretch(), 1.2)
                finally:
                    sim.close()

    def test_add_move_remove_while_running_and_frozen_cloth_wins(self):
        g, p, mesh, positions = sheet(.02)
        data, _ = solver.cloth_input(g, mesh, positions)
        sim = solver.backend().start(data, gravity=0)
        try:
            pin = pins.add(g, p.id, (.06, .03), target=(.06, -.015, .97))
            held = pin_holds(g, mesh, positions)[0]
            sim.set_pins(held)
            for _ in range(120):
                sim.step(STEP)
            self.assertLess(np.linalg.norm(held[0].patch.center(sim.positions())-held[0].target), .003)
            pin.target = (.06, .015, .97)
            held = pin_holds(g, mesh, positions)[0]
            sim.set_pins(held)
            for _ in range(120):
                sim.step(STEP)
            self.assertLess(np.linalg.norm(held[0].patch.center(sim.positions())-held[0].target), .003)
            sim.set_pins([])
            before = sim.positions()
            sim.set_gravity(-9.81)
            for _ in range(60):
                sim.step(STEP)
            self.assertLess(sim.positions()[:, 2].mean(), before[:, 2].mean()-.05)
        finally:
            sim.close()
        frozen = solver.backend().start(replace(data, locked=np.ones(len(positions), bool)), gravity=0)
        try:
            frozen.set_pins(held)
            frozen.step(STEP)
            np.testing.assert_array_equal(frozen.positions(), positions)
        finally:
            frozen.close()

    def test_pins_and_fit_on_horizontal_body_keep_contact_and_no_crossings(self):
        result = fit_on_horizontal_body()
        self.assertGreaterEqual(result['clearance_mm'], -.0001)
        self.assertEqual(result['crossings'], 0)
        self.assertLess(result['fit'], .95)

    def test_fastened_button_holds_a_second_piece_and_unfastening_releases_it(self):
        g, top, _, _ = sheet(.02)
        top.state = 'frozen'
        lower = add_rectangle(g, 'Hanging panel', .12, .25)
        button = buttons.add(g, top.id, (.06, .12))
        hole = buttons.add(g, lower.id, (.06, .02), buttonhole=True)
        buttons.fasten(g, [button.id], [hole.id])
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest[:, 0], np.where(mesh.vertex_piece == 0, 0, .01),
                                     1-mesh.rest[:, 1]-np.where(mesh.vertex_piece == 0, 0, .1)))
        held, _ = solver.cloth_input(g, mesh, positions)
        buttons.unfasten(g, [button.id])
        released, _ = solver.cloth_input(g, mesh, positions)
        self.assertEqual(released.buttons, [])
        results = []
        for data in (held, released):
            sim = solver.backend().start(data)
            try:
                for _ in range(180):
                    sim.step(STEP)
                results.append(sim.positions())
            finally:
                sim.close()
        link = held.buttons[0]
        self.assertLess(np.linalg.norm(link.a.center(results[0])-link.b.center(results[0])), .005)
        self.assertGreater(np.linalg.norm(link.a.center(results[1])-link.b.center(results[1])), .1)
        np.testing.assert_array_equal(results[0][mesh.vertex_piece == 0], positions[mesh.vertex_piece == 0])

    def test_pin_supports_both_buttoned_pieces_during_fit(self):
        g, top, _, _ = sheet(.02)
        lower = add_rectangle(g, 'Hanging panel', .12, .25)
        a = buttons.add(g, top.id, (.06, .12))
        b = buttons.add(g, lower.id, (.06, .02), buttonhole=True)
        buttons.fasten(g, [a.id], [b.id])
        pins.add(g, top.id, (.06, .12), radius=.02)
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest[:, 0], np.where(mesh.vertex_piece == 0, 0, .01),
                                     1-mesh.rest[:, 1]-np.where(mesh.vertex_piece == 0, 0, .1)))
        data, _ = solver.cloth_input(g, mesh, positions)
        sim = solver.backend().start(data)
        try:
            for step in range(180):
                if step == 60:
                    sim.set_rest_scale(.9)
                sim.step(STEP)
            now = sim.positions()
            held, link = data.pins[0], data.buttons[0]
            self.assertLess(np.linalg.norm(held.patch.center(now)-held.target), .005)
            self.assertLess(np.linalg.norm(link.a.center(now)-link.b.center(now)), .005)
        finally:
            sim.close()


if __name__ == '__main__':
    unittest.main()
