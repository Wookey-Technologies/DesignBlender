# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import fit_map, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import document, drape, editing, fit_map as measure, meshing, pins, steam
from designblender.core.steam_brush import Surface
from designblender.export import sansar_v2
from held_bands import skirt, cuff
from samples import add_rectangle
from steam_samples import fill
from tangles import crossings

STEP = 1 / 120


def sheet():
    g = document.new_garment('Steam')
    g.particle_distance = .02
    add_rectangle(g, 'Sheet', .12, .12)
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
    return g, mesh, positions


class SteamSolverTest(unittest.TestCase):
    def compare(self, g, mesh, positions, percent, bodies=(), fit=1):
        original = solver.cloth_input(g, mesh, positions)[0]
        for piece in g.pieces:
            fill(piece, percent, lambda p: float(np.clip(1-p[1]/.12, 0, 1)))
        fresh = solver.cloth_input(g, mesh, positions)[0]
        target = 1 - steam.triangle_values(g, mesh) / 100
        a, b = solver.backend().start(original, bodies, gravity=0), solver.backend().start(fresh, bodies, gravity=0)
        try:
            used = np.ones(len(mesh.triangles))
            before = a.positions()
            for _ in range(250):
                previous = used
                used = a.set_triangle_rest_scales(target)
                self.assertLessEqual(np.abs(used-previous).max(), .001000000001)
            np.testing.assert_allclose(used, target, atol=0, rtol=0)
            np.testing.assert_array_equal(a.positions(), before)
            if fit != 1:
                self.assertEqual(a.set_rest_scale(fit), fit)
                self.assertEqual(b.set_rest_scale(fit), fit)
            for step in range(120):
                a.step(STEP)
                b.step(STEP)
                np.testing.assert_allclose(a.positions(), b.positions(), atol=2e-7, rtol=0,
                                           err_msg=f'live and saved Steam differ at step {step}')
        finally:
            a.close()
            b.close()

    def test_live_triangle_rest_matches_saved_field_and_multiplies_fit_and_shrinkage(self):
        for percent in (15, -15):
            for fit in (1, 1.1):
                g, mesh, pos = sheet()
                g.pieces[0].grain, g.pieces[0].shrink_weft = .6, 5
                with self.subTest(percent=percent, fit=fit):
                    self.compare(g, mesh, pos*.95, percent, fit=fit)

    def test_uniform_steam_gives_exact_flat_rest_and_settled_size(self):
        g, mesh, pos = sheet()
        fill(g.pieces[0], 20)
        data = solver.cloth_input(g, mesh, pos)[0]
        plain_g = copy.deepcopy(g)
        steam.clear(plain_g)
        plain = solver.cloth_input(plain_g, mesh, pos)[0]
        lengths = np.linalg.norm(data.metric[:, 1]-data.metric[:, 0], axis=1)
        expected = np.linalg.norm(mesh.rest[mesh.triangles[:, 1]]-mesh.rest[mesh.triangles[:, 0]], axis=1)*.8
        np.testing.assert_allclose(lengths, expected, atol=1e-16)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(480):
                sim.step(STEP)
            final = sim.positions()
            lengths = np.linalg.norm(final[data.triangles[:, 1]]-final[data.triangles[:, 0]], axis=1)
            np.testing.assert_allclose(lengths, expected, rtol=.002, atol=1e-5)
        finally:
            sim.close()
        live = solver.backend().start(plain, gravity=0)
        try:
            for _ in range(800):
                live.set_triangle_rest_scales(np.full(len(mesh.triangles), .8))
                live.step(STEP)
            end = live.positions()
            live_lengths = np.linalg.norm(end[data.triangles[:, 1]]-end[data.triangles[:, 0]], axis=1)
            np.testing.assert_allclose(live_lengths, expected, rtol=.002, atol=1e-5)
            np.testing.assert_allclose(live_lengths, lengths, rtol=.003, atol=1e-5)
        finally:
            live.close()

    def test_main_comparison_uses_the_same_round_bend_after_rebuilding(self):
        from held_bands import comparison_skirt
        for distance in (.02, .03):
            garment, mesh, data, _ = comparison_skirt(distance)
            rebuilt, _ = solver.cloth_input(garment, mesh, data.positions)
            for sample in (data, rebuilt):
                denim, = sample.fabrics
                self.assertEqual((denim.bend_warp, denim.bend_weft, denim.buckling),
                                 (37.5e-6, 37.5e-6, 0))

    def test_no_steam_call_is_bitwise_identical_and_bad_scales_leave_session_usable(self):
        g, mesh, pos = sheet()
        data = solver.cloth_input(g, mesh, pos)[0]
        a, b = solver.backend().start(data), solver.backend().start(data)
        try:
            for _ in range(60):
                b.set_triangle_rest_scales(np.ones(len(mesh.triangles)))
                a.step(STEP)
                b.step(STEP)
                np.testing.assert_array_equal(a.positions(), b.positions())
            with self.assertRaises(solver.SolverError):
                b.set_triangle_rest_scales(np.full(len(mesh.triangles), np.nan))
            b.step(STEP)
            self.assertTrue(np.isfinite(b.positions()).all())
        finally:
            a.close()
            b.close()

    def test_clearing_live_steam_restores_the_original_membrane_and_bend_rest(self):
        g, mesh, pos = sheet()
        data = solver.cloth_input(g, mesh, pos)[0]
        a, b = solver.backend().start(data, gravity=0), solver.backend().start(data, gravity=0)
        try:
            for target in (.9, 1):
                for _ in range(110):
                    a.set_triangle_rest_scales(np.full(len(mesh.triangles), target))
            for _ in range(60):
                a.step(STEP)
                b.step(STEP)
                np.testing.assert_allclose(a.positions(), b.positions(), atol=1e-12, rtol=0)
        finally:
            a.close()
            b.close()

    def test_live_steam_keeps_pins_held_bands_and_frozen_points(self):
        g, mesh, data, body = cuff()
        self.compare(g, mesh, data.positions, 10, [body])
        g, mesh, pos = sheet()
        pins.add(g, g.pieces[0].id, (.06, .1), radius=.025)
        self.compare(g, mesh, pos, 10)
        g.pieces[0].state = 'frozen'
        before = pos.copy()
        data = solver.cloth_input(g, mesh, pos)[0]
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(40):
                sim.set_triangle_rest_scales(np.full(len(mesh.triangles), .9))
                sim.step(STEP)
            np.testing.assert_array_equal(sim.positions(), before)
        finally:
            sim.close()

    def test_heavy_live_steam_on_body_stays_clear_without_crossings_or_invalid_points(self):
        from measure_held_bands import body_distances
        g, mesh, data, body = skirt(distance=.035)
        sim = solver.backend().start(data, [body])
        distance = body_distances(body)
        try:
            for step in range(1500):
                if step > 120:
                    sim.set_triangle_rest_scales(np.full(len(mesh.triangles), .6 if step < 800 else 1.2))
                sim.step(STEP)
                if step % 60 == 59:
                    pos = sim.positions()
                    self.assertTrue(np.isfinite(pos).all())
                    self.assertGreaterEqual(distance(pos).min(), 0)
                    unique, remap = np.unique(pos, axis=0, return_inverse=True)
                    self.assertEqual(crossings(unique, remap[mesh.triangles]), 0)
                    self.assertLess(np.abs(pos).max(), 3)
        finally:
            sim.close()

    def test_saved_steam_drives_moving_body_animation(self):
        from test_moving_body import advance
        g, mesh, pos = sheet()
        fill(g.pieces[0], 15)
        data = solver.cloth_input(g, mesh, pos)[0]
        sim = solver.backend().start_animation(data, gravity=0)
        try:
            for _ in range(24):
                end = advance(sim, [])
            lengths = np.linalg.norm(end[data.triangles[:, 1]]-end[data.triangles[:, 0]], axis=1)
            rest = np.linalg.norm(data.metric[:, 1]-data.metric[:, 0], axis=1)
            np.testing.assert_allclose(lengths, rest, rtol=.02, atol=1e-5)
        finally:
            sim.close()
        from dataclasses import replace
        g, mesh, data, body = cuff()
        g.attachments[0].region = 'wrists'
        fill(g.pieces[0], 1)
        data = solver.cloth_input(g, mesh, data.positions)[0]
        sim = solver.backend().start_animation(data, [body], gravity=0)
        before = sim.positions()
        try:
            for frame in range(1, 25):
                pose = replace(body, positions=body.positions+(0, .025*frame/24, 0))
                end = advance(sim, [pose])
            self.assertGreater((end-before)[:, 1].mean(), .015)
            self.assertTrue(np.isfinite(end).all())
        finally:
            sim.close()

    def test_export_uses_triangle_scales_for_steamed_rest_size(self):
        g, mesh, pos = sheet()
        plain = sansar_v2.prepare(g, mesh, pos)
        fill(g.pieces[0], 20)
        steamed = sansar_v2.prepare(g, mesh, pos)
        a = np.linalg.norm(plain.corner_rest[:, 1]-plain.corner_rest[:, 0], axis=1)
        b = np.linalg.norm(steamed.corner_rest[:, 1]-steamed.corner_rest[:, 0], axis=1)
        np.testing.assert_array_equal(b, a)
        np.testing.assert_array_equal(steamed.scales, np.full(len(b), .8, dtype=np.float32))
        np.testing.assert_array_equal(plain.corner_uvs, steamed.corner_uvs)

    def test_flared_hem_curls_in_and_loose_neckline_pulls_in(self):
        from steam_shapes import hem, neckline
        _, _, _, _, _, result = hem()
        self.assertLess(result['after_radius'], result['before_radius']-.015)
        neck = neckline()
        self.assertLess(neck['after_radius'], neck['before_radius']-.005)
        import json
        path = Path(__file__).resolve().parents[2] / 'build/steam-shapes.json'
        path.write_text(json.dumps(dict(**result, neckline=neck), indent=2)+'\n')

    def test_brush_update_cost_at_ten_thousand_points(self):
        from steam_samples import sheet as regular_sheet
        g, mesh, positions = regular_sheet(100, 1)
        surface = Surface(g, mesh)
        costs = []
        for face in range(10000, 10020):
            point = positions[mesh.triangles[face]].mean(axis=0)
            start = time.process_time()
            stamps = surface.stamp(g, positions, face, point, .08, facing=(0, 0, -1))
            steam.paint(g, stamps, 5)
            steam.triangle_values(g, mesh)
            costs.append((time.process_time()-start)*1000)
        report = f'10000 points, 20 stroke updates: median {np.median(costs):.2f} ms, max {max(costs):.2f} ms\n'
        path = Path(__file__).resolve().parents[2] / 'build/steam-response.txt'
        path.write_text(report)
        self.assertLess(np.median(costs), 100, report)


class SteamMapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        designblender.register()

    @classmethod
    def tearDownClass(cls):
        designblender.unregister()

    def test_existing_saved_fit_map_modes_keep_their_numbers(self):
        items = bpy.context.scene.designblender_fit_map.bl_rna.properties['mode'].enum_items
        self.assertEqual({item.identifier: item.value for item in items},
                         dict(OFF=0, STRETCH=1, ALONG=2, ACROSS=3, DISTANCE=4, STEAM=5))

    def test_stopped_steam_uses_the_saved_particle_spacing(self):
        from designblender.blender import steam as brush
        g, _, _ = sheet()
        mesh = meshing.build(g, cdt, spacing_scale=.9)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        shape_object.show(root, mesh, np.column_stack((mesh.rest, np.ones(len(mesh.rest)))))
        displayed = brush.displayed(bpy.context)[1]
        self.assertEqual(displayed.spacing_scale, .9)
        np.testing.assert_array_equal(displayed.triangles, mesh.triangles)

    def test_warning_checks_mapped_triangles_once_per_pattern_without_remeshing(self):
        from designblender.blender import steam as brush
        g = document.new_garment('Steam readiness')
        piece = editing.add_rectangle(g, 'Panel', (0, 0), (.4, .6))
        g.particle_distance = .05
        mesh = meshing.build(g, cdt)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        obj = shape_object.show(root, mesh, np.column_stack((mesh.rest, np.zeros(len(mesh.rest)))))
        shape = shape_object.read(obj)
        corner = next(iter(piece.points))
        for point, ready in (((-.21, -.3), True), ((.05, -.15), False), ((-.2, -.3), True)):
            with self.subTest(point=point):
                editing.set_point_position(g, corner, point)
                document.validate(g)
                generated = meshing.build(g, cdt)  # The edited outline still meshes.
                self.assertEqual(drape.reuse(shape, generated) is not None, ready)
                store.save(root, g)
                with patch.object(drape, 'mapped_rest', wraps=drape.mapped_rest) as mapped:
                    with patch.object(meshing, 'build', side_effect=AssertionError('redraw remeshed cloth')):
                        for _ in range(5):
                            self.assertEqual(brush.edited(bpy.context), not ready)
                    self.assertEqual(mapped.call_count, 1)
                if ready:
                    self.assertIsNotNone(brush.displayed(bpy.context)[1])
                else:
                    with self.assertRaisesRegex(ValueError, 'Simulate the edited pattern before steaming it'):
                        brush.displayed(bpy.context)

    def test_clear_selected_keeps_the_other_piece(self):
        from designblender.blender import state
        g, _, _ = sheet()
        other = add_rectangle(g, 'Other', .12, .12)
        for piece in g.pieces:
            fill(piece, 20)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        state.selection = {g.pieces[0].id}
        try:
            self.assertEqual(bpy.ops.designblender.clear_steam(), {'FINISHED'})
            saved = store.load(root)
            self.assertIsNone(saved.pieces[0].steam)
            self.assertIsNotNone(saved.piece(other.id).steam)
        finally:
            state.selection.clear()

    def test_automatic_radius_follows_object_scale_and_explicit_radius_stays_in_meters(self):
        from designblender.blender import steam as brush
        g, _, _ = sheet()
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        settings = bpy.context.scene.designblender_steam
        settings.radius = 0
        before = brush.radius(bpy.context, g)
        root.scale = (10, 10, 10)
        bpy.context.view_layer.update()
        self.assertAlmostEqual(brush.radius(bpy.context, g), before*10)
        settings.radius = .05
        self.assertAlmostEqual(brush.radius(bpy.context, g), .05)
        settings.radius = 0

    def test_stopping_a_partial_live_stroke_measures_the_saved_field(self):
        from types import SimpleNamespace
        g, mesh, pos = sheet()
        plain = solver.cloth_input(g, mesh, pos)[0]
        fill(g.pieces[0], 20)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        obj = shape_object.show(root, mesh, pos)
        display = fit_map.Display(root, obj, plain, mesh, pos, [])
        display.steaming = True
        display.freeze(root, obj)
        settings = SimpleNamespace(mode='STRETCH')
        self.assertTrue(display.prepare(settings))
        np.testing.assert_allclose(display.values, 25, atol=1e-10)

    def test_steam_colors_and_stretch_use_the_saved_rest_size(self):
        g, mesh, pos = sheet()
        fill(g.pieces[0], 20)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        obj = shape_object.show(root, mesh, pos)
        settings = bpy.context.scene.designblender_fit_map
        settings.mode = 'STEAM'
        display = fit_map.current(bpy.context)
        self.assertTrue(display.prepare(settings))
        np.testing.assert_allclose(display.values, 20)
        settings.mode = 'STRETCH'
        display = fit_map.current(bpy.context)
        self.assertTrue(display.prepare(settings))
        np.testing.assert_allclose(display.values, 25, atol=1e-10)
        fit_map.clear()
