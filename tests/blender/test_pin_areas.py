# SPDX-License-Identifier: Apache-2.0
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from designblender import solver
from designblender.blender import pin_view
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing, pins
from designblender.export import sansar_v2
from designblender.solver import moving, point_holds
from designblender.solver.moving import Motion
from held_bands import skirt
from test_moving_body import advance
from test_pin_solver import sheet, STEP


class PinAreasTest(unittest.TestCase):
    def test_subdivision_roundoff_is_merged_on_each_side_of_a_weld(self):
        flat = np.array([[(0., 0.), (.1, 0.), (.1, .1)], [(.4, 0.), (.3, .1), (.3, 0.)]])
        flat = np.concatenate((flat, flat + 1e-8))
        vertices = np.array([[0, 1, 2], [0, 3, 4]] * 2)
        shown = SimpleNamespace(owners=np.zeros(4, int), flat=flat, vertices=vertices,
                                corners=np.zeros((4, 3, 3)), back=(np.empty(0, int), None, None))
        uv, index, points, _ = pin_view._samples(shown, 0)
        self.assertEqual(len(points), 6)
        self.assertNotEqual(index[0], index[3])
        np.testing.assert_array_equal(uv[:6], uv[6:])

    def test_live_spot_edits_and_animation_bind_each_unchanged_area_once(self):
        g, mesh, before, body = skirt(distance=.035, height=.15)
        g.attachments.clear()
        piece = g.pieces[0]
        loop = [(-.1, -.04), (.1, -.04), (.1, .04), (-.1, .04), (-.1, -.04)]
        pin = pins.add_area(g, piece.id, document.PinArea([loop], piece.points), 'body')
        spot = pins.add(g, piece.id, (.14, .02))
        data, warnings = solver.cloth_input(g, mesh, before.positions)
        self.assertFalse(warnings)
        with patch.object(moving, '_closest_faces', wraps=moving._closest_faces) as find:
            sim = solver.backend().start(data, [body])
            try:
                pins.set(g, [spot.id], radius=.025)
                updated, warnings = point_holds.pin_holds(g, mesh, before.positions,
                                                         previous={pin.id: data.pins[0]})
                self.assertFalse(warnings)
                sim.set_pins(updated)
                self.assertEqual(find.call_count, 1)
                changed = replace(updated[0], target=updated[0].target + (.001, 0, 0))
                sim.set_pins([changed])
                self.assertEqual(find.call_count, 2)
            finally:
                sim.close()
            find.reset_mock()
            sim = solver.backend().start_animation(data, [body])
            try:
                self.assertEqual(find.call_count, 1)
            finally:
                sim.close()

    def test_more_than_64_areas_reuse_their_maps_as_the_cloth_moves(self):
        g, piece, mesh, positions = sheet(.025)
        triangles = mesh.triangles
        flat = mesh.rest[triangles]
        def paths(pin, points):
            surface = mesh.pieces, mesh.triangle_piece, flat, points[triangles]
            return pin_view._area_paths(piece, pin, surface, flat, None)[0]
        for i in range(65):
            x, y = .01 + .01*(i % 10), .01 + .02*(i // 10)
            loop = [(x, y), (x+.005, y), (x, y+.01), (x, y)]
            pin = pins.add_area(g, piece.id, document.PinArea([loop], piece.points))
            paths(pin, positions)
        with patch.object(pin_view.cloth_lines, 'on_cloth', side_effect=AssertionError('remapped an area')):
            for pin in piece.pins:
                np.testing.assert_allclose(paths(pin, positions + .03), paths(pin, positions) + .03)

    def test_space_area_stays_in_place_after_edit_and_under_gravity(self):
        g, p, mesh, _ = sheet(.018)
        chosen = mesh.rest[:, 1] < .06
        loops = pins.outline(mesh.rest[mesh.triangles], chosen[mesh.triangles])
        area = document.PinArea(loops, p.points)
        pins.add_area(g, p.id, area)
        editing.transform_points(g, [p.outline[0].start], offset=(.002, -.004))
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        data, warnings = solver.cloth_input(g, mesh, positions)
        self.assertFalse(warnings)
        ids = data.pins[0].patch.vertices
        self.assertLess(mesh.rest[ids, 1].max(), .08)
        self.assertGreater(len(ids), 10)
        sim = solver.backend().start(data)
        try:
            for _ in range(40):
                sim.step(STEP)
            after = sim.positions()
            np.testing.assert_allclose(after[ids], positions[ids], atol=.002)
            self.assertLess(after[:, 2].min(), .94)
        finally:
            sim.close()

    def test_disconnected_area_and_hole_survive_new_spacing(self):
        g, p, mesh, positions = sheet(.01)
        x, y = mesh.rest.T
        chosen = (y < .03) | ((y > .08) & ((x < .04) | (x > .08) | (y < .13) | (y > .2)))
        loops = pins.outline(mesh.rest[mesh.triangles], chosen[mesh.triangles])
        self.assertEqual(len(loops), 3)
        pin = pins.add_area(g, p.id, document.PinArea(loops, p.points))
        np.testing.assert_array_equal(pins.vertices(p, pin, mesh), np.flatnonzero(chosen))
        editing.scale_garment(g, .8)
        g.particle_distance = .014
        mesh = meshing.build(g, cdt)
        x, y = mesh.rest.T / .8
        ids = pins.vertices(p, pin, mesh)
        self.assertTrue(np.isin(np.flatnonzero((y < .02) | (y > .22)), ids).all())
        self.assertFalse(np.any((x[ids] > .05) & (x[ids] < .07) & (y[ids] > .15) & (y[ids] < .19)))

    def test_edge_and_bent_line_use_exact_mesh_samples_and_export(self):
        g, p, _, _ = sheet()
        edge = p.outline[0].id
        line = lines.add_line(g, p.id, [(.02, .1), (.04, .12), (.1, .14)])
        pins.add_paths(g, [edge, line])
        editing.bend_edge(g, edge, .5, (0., -.01))
        for spacing in (.02, .008):
            g.particle_distance = spacing
            mesh = meshing.build(g, cdt)
            positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
            data, warnings = solver.cloth_input(g, mesh, positions)
            self.assertFalse(warnings)
            self.assertEqual(len(data.pins), 2)
            expected = [mesh.edge_vertices[edge], np.concatenate([mesh.edge_vertices[e.id] for e in p.lines[0].edges])]
            export = sansar_v2.prepare(g, mesh, positions)
            for pin, group, item in zip(data.pins, expected, export.extension['attachments'], strict=True):
                ids = np.unique(group)
                np.testing.assert_array_equal(pin.patch.vertices, ids)
                np.testing.assert_allclose(pin.target + pin.offsets, positions[ids], atol=1e-12)
                self.assertEqual(len(export.lists[item['particles']][0]), len(ids))

    def test_whole_waist_binds_to_distinct_faces_and_follows_horizontal_body(self):
        g, mesh, before, body = skirt(distance=.035, ease=.02, height=.15, flare=.05, gap=.003)
        g.attachments.clear()
        pins.add_paths(g, [p.outline[2].id for p in g.pieces], 'body')
        rotate = np.array(((0, 0, 1), (0, 1, 0), (-1, 0, 0)))
        body = solver.Body(body.positions @ rotate.T, body.triangles)
        data, warnings = solver.cloth_input(g, mesh, before.positions @ rotate.T)
        self.assertFalse(warnings)
        movement = Motion(data, [body], .004)
        ids, _, held, _ = movement.targets([body], np.eye(4))
        self.assertGreater(np.ptp(held[:, 1]), .23)
        self.assertGreater(np.ptp(held[:, 2]), .27)
        delta = np.array([.03, 0, 0])
        moved = solver.Body(body.positions + delta, body.triangles)
        np.testing.assert_allclose(movement.targets([moved], np.eye(4))[2], held + delta)
        sim = solver.backend().start_animation(data, [body])
        try:
            for _ in range(45):
                sim.step(STEP)
            for fraction in np.linspace(0, 1, 9):
                positions = advance(sim, [solver.Body(body.positions + fraction*delta, body.triangles)])
            np.testing.assert_allclose(positions[ids, 0], held[:, 0] + delta[0], atol=.006)
        finally:
            sim.close()
