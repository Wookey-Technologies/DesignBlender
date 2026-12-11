# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import Future
from types import SimpleNamespace
import time
from pathlib import Path
import unittest
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender import solver
from designblender.blender import body, fit, fit_map, shape_object, simulate, store
from designblender.blender.delaunay import cdt
from designblender.core import elastic, meshing
from held_bands import cylinder
from samples import two_panels


class FitMapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        designblender.register()

    @classmethod
    def tearDownClass(cls):
        designblender.unregister()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.garment = two_panels()
        self.garment.particle_distance = .05
        self.mesh = meshing.build(self.garment, cdt)
        self.positions = np.column_stack((self.mesh.rest, np.ones(len(self.mesh.rest))))
        self.root = store.create(bpy.context, self.garment)
        bpy.context.scene.designblender.garment = self.root
        self.obj = shape_object.show(self.root, self.mesh, self.positions)
        self.data = solver.cloth_input(self.garment, self.mesh, self.positions)[0]
        self.settings = bpy.context.scene.designblender_fit_map
        self.context = SimpleNamespace(scene=bpy.context.scene)
        fit_map.begin(self.root, self.obj, self.data, self.mesh, self.positions, [cylinder()])
        self.display = fit_map._display

    def tearDown(self):
        fit_map.clear()

    def test_pointer_reuses_a_moving_spot_but_reads_new_values_and_rechecks_on_stop(self):
        self.settings.mode = 'STRETCH'
        context = SimpleNamespace(scene=bpy.context.scene, region_data=None,
                                  region=SimpleNamespace(as_pointer=lambda: 1))
        point = self.positions[self.data.triangles[0]].mean(0)
        with patch.object(fit_map.cloth_drag, 'hit', return_value=(None, point, 0)) as hit:
            with patch.object(fit_map.time, 'perf_counter', return_value=10):
                first = fit_map.at_pointer(context, 50, 50, self.display)
                self.display.update(self.obj, self.positions, .8)
                moving = fit_map.at_pointer(context, 50, 50, self.display)
                self.assertEqual(hit.call_count, 1)
                self.assertAlmostEqual(first[1], 0, places=5)
                self.assertAlmostEqual(moving[1], 25, places=5)
                fit_map.at_pointer(context, 51, 50, self.display)
                self.assertEqual(hit.call_count, 2)
            with patch.object(fit_map.time, 'perf_counter', return_value=10.2):
                fit_map.at_pointer(context, 51, 50, self.display)
                self.assertEqual(hit.call_count, 3)
                self.display.stopped = True
                fit_map.at_pointer(context, 51, 50, self.display)
                self.assertEqual(hit.call_count, 4)
        fit_map.clear()
        self.assertIsNone(fit_map._spot)

    def test_off_does_no_measurement_or_worker_work_and_keeps_user_data(self):
        before = self.root[store.PROPERTY], len(self.obj.data.attributes), len(self.obj.data.materials)
        with patch.object(fit_map.measure, 'Stretch', side_effect=AssertionError('Off computed stretch')):
            for scale in (1, .9, .8):
                self.display.update(self.obj, self.positions, scale)
                self.assertFalse(self.display.prepare(self.settings))
        self.assertIsNone(self.display.worker)
        self.settings.mode = 'STRETCH'
        self.display.prepare(self.settings)
        self.settings.mode = 'OFF'
        self.assertFalse(self.display.prepare(self.settings))
        self.assertIsNone(self.display.values)
        self.assertEqual(before, (self.root[store.PROPERTY], len(self.obj.data.attributes), len(self.obj.data.materials)))

    def test_new_positions_and_map_changes_recompute_once_range_per_map_is_remembered(self):
        self.settings.mode = 'STRETCH'
        self.assertIsNotNone(self.display.measure)
        self.settings.stretch = 17
        self.assertTrue(self.display.prepare(self.settings))
        with patch.object(self.display.measure, 'measure', wraps=self.display.measure.measure) as measured:
            self.assertTrue(self.display.prepare(self.settings))
            self.assertEqual(measured.call_count, 0)
            self.display.update(self.obj, self.positions.copy(), 1)
            self.display.prepare(self.settings)
            self.settings.stretch = 30
            self.display.prepare(self.settings)
            self.assertEqual(measured.call_count, 0)
            self.display.update(self.obj, self.positions, .8)
            self.assertTrue(self.display.prepare(self.settings))
            np.testing.assert_allclose(self.display.values, 25, atol=1e-12)
            self.assertEqual(measured.call_count, 1)
            self.settings.mode = 'ALONG'
            self.settings.along = 12
            self.assertTrue(self.display.prepare(self.settings))
            self.assertEqual(measured.call_count, 2)
        self.settings.mode = 'STRETCH'
        self.assertEqual(self.settings.stretch, 30)
        self.assertEqual(self.settings.along, 12)
        self.assertEqual(self.settings.across, 10)
        self.assertEqual(self.settings.distance, 20)

    def test_rest_setup_happens_before_the_first_shown_frame_only_when_enabled(self):
        self.assertIsNone(self.display.measure)
        self.settings.mode = 'ALONG'
        fit_map.begin(self.root, self.obj, self.data, self.mesh, self.positions, [])
        self.assertIsNotNone(fit_map._display.measure)
        self.settings.mode = 'OFF'
        with patch.object(fit_map.measure, 'Stretch', side_effect=AssertionError('Off prepared a map')):
            fit_map.begin(self.root, self.obj, self.data, self.mesh, self.positions, [])
        self.assertIsNone(fit_map._display.measure)

    def test_distance_keeps_results_during_fast_frames_and_catches_up_on_stop(self):
        self.settings.mode = 'DISTANCE'
        jobs = []

        def submit(run, positions):
            future = Future()
            jobs.append((positions.copy(), future))
            return future

        with patch.object(fit_map, 'ThreadPoolExecutor') as pool:
            pool.return_value.submit.side_effect = submit
            self.assertFalse(self.display.prepare(self.settings))
            first_revision = self.display.revision
            for step in range(1, 5):
                self.display.update(self.obj, self.positions + (0, 0, step * .01), 1)
                self.assertFalse(self.display.prepare(self.settings))
            jobs[0][1].set_result((np.full(len(self.positions), 9), np.ones(len(self.positions), bool), .01))
            self.assertTrue(self.display.prepare(self.settings))
            self.assertEqual(self.display.key, (first_revision, 'DISTANCE'))
            np.testing.assert_array_equal(self.display.values, 9)
            np.testing.assert_array_equal(jobs[1][0], self.display.positions)
            for step in range(5, 9):
                self.display.update(self.obj, self.positions + (0, 0, step * .01), 1)
                self.assertTrue(self.display.prepare(self.settings))
                np.testing.assert_array_equal(self.display.values, 9)
            self.display.freeze(self.root, self.obj)
            jobs[1][1].set_result((np.full(len(self.positions), 4), np.ones(len(self.positions), bool), .01))
            self.assertTrue(self.display.prepare(self.settings))
            np.testing.assert_array_equal(jobs[2][0], self.display.positions)
            jobs[2][1].set_result((np.full(len(self.positions), 8), np.ones(len(self.positions), bool), .01))
            self.assertTrue(self.display.prepare(self.settings))
            self.assertEqual(self.display.key, (self.display.revision, 'DISTANCE'))
            np.testing.assert_array_equal(self.display.values, 8)
            self.assertEqual(len(jobs), 3)

    def test_missing_body_has_a_message_instead_of_a_distance(self):
        self.settings.mode = 'DISTANCE'
        self.display.bodies = []
        self.assertFalse(self.display.prepare(self.settings))
        self.assertIsNone(self.display.worker)

    def test_fit_panel_is_easy_to_find_and_requests_simulation_only_without_a_drape(self):
        panel = fit_map.DESIGNBLENDER_PT_fit_map
        self.assertFalse(getattr(panel, 'bl_parent_id', ''))
        from designblender.blender import MODULES, placement_tools
        self.assertLess(MODULES.index(fit_map), MODULES.index(placement_tools))
        self.assertLess(MODULES.index(fit_map), MODULES.index(simulate))
        for field in ('stretch', 'along', 'across'):
            self.assertEqual(getattr(self.settings, field), 10)
        labels = []
        layout = SimpleNamespace(prop=lambda *a, **kw: None,
                                 label=lambda text: labels.append(text))
        self.settings.mode = 'STRETCH'
        fit_map.clear()
        panel.draw(SimpleNamespace(layout=layout), self.context)
        self.assertEqual(labels, [])
        self.settings.mode = 'DISTANCE'
        display = fit_map.current(self.context)
        display.prepare(self.settings)
        panel.draw(SimpleNamespace(layout=layout), self.context)
        self.assertEqual(labels, ['Choose a body for Distance.'])
        labels.clear()
        bpy.data.objects.remove(self.obj, do_unlink=True)
        panel.draw(SimpleNamespace(layout=layout), self.context)
        self.assertEqual(labels, ['Simulate to see the fit.'])

    def test_off_cancels_distance_work_and_clear_releases_it(self):
        self.settings.mode = 'DISTANCE'
        self.display.prepare(self.settings)
        worker = self.display.distance
        self.settings.mode = 'OFF'
        self.assertTrue(worker.cancelled.is_set())
        self.assertIsNone(self.display.future)
        self.assertIsNone(self.display.worker)
        self.settings.mode = 'DISTANCE'
        self.display.prepare(self.settings)
        worker = self.display.distance
        fit_map.clear()
        self.assertTrue(worker.cancelled.is_set())

    def test_live_mesh_edits_refresh_but_simulates_own_positions_do_not(self):
        self.settings.mode = 'STRETCH'
        positions = self.positions + (0, 0, .02)
        shape_object.move(self.obj, positions)
        self.display.update(self.obj, positions, 1)
        bpy.context.view_layer.update()
        self.assertIs(fit_map.current(self.context), self.display)
        self.obj.data.vertices[0].co.x += .01
        self.obj.data.update()
        bpy.context.view_layer.update()
        self.assertIsNotNone(fit_map.current(self.context))

    def test_stopped_result_survives_fit_bake_and_refreshes_after_edits(self):
        self.settings.mode = 'STRETCH'
        self.display.update(self.obj, self.positions, .8)
        self.display.prepare(self.settings)
        before = self.display.values.copy()
        obj, _, _ = fit.keep(self.root, .8)
        fit_map.freeze(self.root, obj)
        self.assertIs(fit_map.current(self.context), self.display)
        np.testing.assert_array_equal(self.display.values, before)
        self.obj.data.vertices[0].co.x += .01
        self.obj.data.update()
        bpy.context.view_layer.update()
        self.assertIsNotNone(fit_map.current(self.context))

    def test_document_mesh_transform_and_lifecycle_refresh_with_edit_mode_paused(self):
        for change in ('document', 'mesh', 'move', 'rotate', 'scale', 'mode', 'load', 'undo', 'redo'):
            with self.subTest(change=change):
                self.setUp()
                self.settings.mode = 'STRETCH'
                self.display.freeze(self.root, self.obj)
                if change == 'document':
                    g = store.load(self.root)
                    g.pieces[0].grain = .3
                    store.save(self.root, g)
                elif change == 'mesh':
                    self.obj.data = self.obj.data.copy()
                elif change in {'move', 'rotate', 'scale'}:
                    target = {'move': self.root.location, 'rotate': self.root.rotation_euler,
                              'scale': self.root.scale}[change]
                    target.x += .1
                    bpy.context.view_layer.update()
                elif change == 'mode':
                    bpy.context.view_layer.objects.active = self.obj
                    self.obj.select_set(True)
                    bpy.ops.object.mode_set(mode='EDIT')
                else:
                    handlers = {'load': bpy.app.handlers.load_pre, 'undo': bpy.app.handlers.undo_pre,
                                'redo': bpy.app.handlers.redo_pre}[change]
                    self.assertIn(fit_map.clear, handlers)
                    fit_map.clear()
                restored = fit_map.current(self.context)
                if change == 'mode':
                    self.assertIsNone(restored)
                else:
                    self.assertIsNotNone(restored)
                    self.assertIsNot(restored, self.display)

    def test_world_transform_is_baked_once_and_pointer_reads_world_values(self):
        self.root.matrix_world = Matrix.Translation((3, -2, .5)) @ Matrix.Rotation(.73, 4, 'X') @ Matrix.Scale(1.7, 4)
        bpy.context.view_layer.update()
        shape_object.apply_size(self.root)
        garment = store.load(self.root)
        mesh, positions, _ = shape_object.starting_shape(self.root, garment)
        data = solver.cloth_input(garment, mesh, positions)[0]
        obj = shape_object.show(self.root, mesh, positions)
        fit_map.begin(self.root, obj, data, mesh, positions, [])
        display = fit_map._display
        self.settings.mode = 'STRETCH'
        display.prepare(self.settings)
        np.testing.assert_allclose(display.values, 0, atol=2.5e-4)
        point = positions[data.triangles[0]].mean(0)
        self.assertAlmostEqual(display.read(0, point), 0, places=3)

    def test_fit_shrinkage_and_elastic_rest_match_fresh_solver_input(self):
        p = self.garment.pieces[0]
        p.grain, p.shrink_warp, p.shrink_weft = .4, 10, -5
        elastic.set_edges(self.garment, [p.outline[0].id], 75, 2)
        data = solver.cloth_input(self.garment, self.mesh, self.positions)[0]
        self.assertTrue(data.elastics)
        for a, b, relaxed, _ in data.elastics:
            self.assertAlmostEqual(relaxed, np.linalg.norm(self.mesh.rest[a] - self.mesh.rest[b]) * .75)
        # Elastic is a separate spring; it must not replace the fabric rest metric.
        metric = data.metric.copy()
        self.garment.elastics.clear()
        plain = solver.cloth_input(self.garment, self.mesh, self.positions)[0]
        np.testing.assert_array_equal(plain.metric, metric)
        mapping = fit_map.measure.Stretch(metric, data.triangles, self.mesh.triangle_piece)
        baked = fit_map.measure.Stretch(metric * .85, data.triangles, self.mesh.triangle_piece)
        for mode in ('STRETCH', 'ALONG', 'ACROSS'):
            np.testing.assert_allclose(mapping.measure(self.positions, mode, .85),
                                       baked.measure(self.positions, mode), atol=1e-12)

    def test_saved_drape_chosen_later_uses_saved_rest_and_current_settings(self):
        fit_map.clear()
        garment = store.load(self.root)
        piece = garment.pieces[0]
        piece.grain, piece.shrink_warp, piece.shrink_weft = .4, 10, -5
        elastic.set_edges(garment, [piece.outline[0].id], 75, 2)
        store.save(self.root, garment)
        fresh = solver.cloth_input(garment, self.mesh, self.positions)[0]
        # A later pattern edit does not replace the saved drape's flat coordinates.
        piece.points = {key: (x * 1.5, y * 1.5) for key, (x, y) in piece.points.items()}
        store.save(self.root, garment)
        before = shape_object.read(self.obj)
        self.settings.mode = 'ALONG'
        display = fit_map.current(self.context)
        self.assertTrue(display.stopped)
        self.assertTrue(display.prepare(self.settings))
        np.testing.assert_allclose(display.data.metric, fresh.metric, atol=1e-8)
        expected = fit_map.measure.Stretch(fresh.metric, fresh.triangles, self.mesh.triangle_piece)
        np.testing.assert_allclose(display.values, expected.measure(before.positions, 'ALONG'), atol=1e-4)
        garment.elastics.clear()
        store.save(self.root, garment)
        plain = fit_map.current(self.context)
        plain.prepare(self.settings)
        np.testing.assert_array_equal(plain.values, display.values)
        np.testing.assert_array_equal(shape_object.read(self.obj).rest, before.rest)
        np.testing.assert_array_equal(shape_object.read(self.obj).positions, before.positions)

    def test_opened_file_restores_all_maps_without_simulating(self):
        self.settings.mode = 'STRETCH'
        self.display.freeze(self.root, self.obj)
        self.display.prepare(self.settings)
        expected = self.display.values.copy()
        path = str(Path('saved-fit-map.blend').resolve())
        bpy.ops.wm.save_as_mainfile(filepath=path)
        fit_map.clear()
        bpy.ops.wm.open_mainfile(filepath=path)
        settings = bpy.context.scene.designblender_fit_map
        restored = fit_map.current(bpy.context)
        self.assertTrue(restored.stopped)
        self.assertFalse(simulate.running())
        for mode in ('STRETCH', 'ALONG', 'ACROSS'):
            settings.mode = mode
            self.assertTrue(restored.prepare(settings))
            np.testing.assert_allclose(restored.values, expected, atol=1e-4)
        bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, .9))
        bpy.context.scene.designblender.body = bpy.context.object
        settings.mode = 'DISTANCE'
        restored = fit_map.current(bpy.context)
        self.assertFalse(restored.prepare(settings))
        restored.future.result(timeout=10)
        self.assertTrue(restored.prepare(settings))
        prepared = body.read(bpy.context, bpy.context.scene.designblender.body)
        np.testing.assert_array_equal(restored.distance.surface.positions, prepared.positions)

    def test_deleted_pattern_piece_keeps_its_saved_drape_measurable(self):
        garment = store.load(self.root)
        garment.pieces.pop()
        garment.seams.clear()
        store.save(self.root, garment)
        self.settings.mode = 'STRETCH'
        restored = fit_map.current(self.context)
        self.assertTrue(restored.prepare(self.settings))
        np.testing.assert_allclose(restored.values, 0, atol=1e-5)

    def test_maps_leave_simulation_bitwise_identical(self):
        p = self.garment.pieces[0]
        self.garment.pieces[:] = [p]
        self.garment.seams.clear()
        p.shrink_warp, p.grain = 3, .3
        elastic.set_edges(self.garment, [p.outline[0].id], 80, .1)
        mesh = meshing.build(self.garment, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        data = solver.cloth_input(self.garment, mesh, positions)[0]
        collision = cylinder()
        collision.positions += (10, 0, 0)
        baseline = None
        for mode in ('OFF', 'STRETCH', 'ALONG', 'ACROSS', 'DISTANCE'):
            self.settings.mode = mode
            fit_map.begin(self.root, self.obj, data, mesh, positions, [collision])
            display = fit_map._display
            simulation = solver.backend().start(data, [collision], gravity=0)
            frames = []
            try:
                scale = simulation.set_rest_scale(.97)
                for _ in range(30):
                    simulation.step(1 / 120)
                    positions = simulation.positions()
                    frames.append(positions.copy())
                    display.update(self.obj, positions, scale)
                    display.prepare(self.settings)
                if baseline is None:
                    baseline = frames
                else:
                    np.testing.assert_array_equal(frames, baseline)
            finally:
                simulation.close()
                fit_map.clear()

    def test_collision_copy_is_the_same_surface_used_by_simulate(self):
        bpy.ops.mesh.primitive_plane_add(size=.2, location=(0, 0, .8))
        target = bpy.context.object
        bpy.context.scene.designblender.body = target
        prepared = body.read(bpy.context, target)
        fit_map.begin(self.root, self.obj, self.data, self.mesh, self.positions, [prepared])
        display = fit_map._display
        self.settings.mode = 'DISTANCE'
        self.assertFalse(display.prepare(self.settings))
        display.future.result(timeout=10)
        self.assertTrue(display.prepare(self.settings))
        np.testing.assert_array_equal(display.distance.surface.positions, prepared.positions)
        np.testing.assert_array_equal(display.distance.surface.triangles, prepared.triangles)
        display.freeze(self.root, self.obj)
        target.location.x += .1
        bpy.context.view_layer.update()
        restored = fit_map.current(self.context)
        self.assertIsNot(restored, display)
        self.assertFalse(restored.prepare(self.settings))
        restored.future.result(timeout=10)
        self.assertTrue(restored.prepare(self.settings))
        prepared = body.read(bpy.context, target)
        np.testing.assert_array_equal(restored.distance.surface.positions, prepared.positions)

    def test_distance_worker_ten_thousand_points_and_main_thread_cost(self):
        angle = np.arange(10000) * 2 * np.pi / 10000
        positions = np.column_stack((.15 * np.cos(angle), .13 * np.sin(angle), np.full(10000, .8)))
        distance = fit_map.Distance([cylinder()])
        distance.run(positions)
        samples = [distance.run(positions)[2] for _ in range(5)]
        print(f'Fit map distance: 10,000 points, worker median {np.median(samples) * 1000:.2f} ms', flush=True)
        self.settings.mode = 'DISTANCE'
        with patch.object(fit_map.Distance, 'run', side_effect=lambda p: (time.sleep(.1), None)):
            start = time.perf_counter()
            self.display.prepare(self.settings)
            seconds = time.perf_counter() - start
        print(f'Fit map distance: main thread submission {seconds * 1000:.2f} ms', flush=True)
        self.assertLess(seconds, .025)
