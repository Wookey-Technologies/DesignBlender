# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import (check_tools, cloth_drag, drape_record, drape_run, fabric_panels, fit_map,
                                   outfit, pin_tools, seam_view, shape_object, simulate, state, store)
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, drape, meshing, pins, sizes
from designblender.solver import sansar_clothfit
from samples import add_rectangle, two_panels
from test_outfit import Run, wait
from test_seam_view import Layout

TIMER = SimpleNamespace(type='TIMER', value='NOTHING')


class RunFeedbackTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.addCleanup(simulate._stop)
        self.scene = bpy.context.scene
        settings = self.scene.designblender_simulation
        settings.gravity = False
        settings.stop_when_settled = True

    def panels(self, name, x=0., sewn=False):
        garment = two_panels()
        garment.name = name
        garment.particle_distance = .06
        if not sewn:
            garment.seams.clear()
        for piece in garment.pieces:
            piece.state = 'frozen'
        root = store.create(bpy.context, garment)
        mesh = meshing.build(garment, cdt)
        positions = np.column_stack((x + mesh.rest[:, 0], .046 * mesh.vertex_piece, .6 + mesh.rest[:, 1]))
        shape_object.show(root, mesh, positions)
        bpy.context.view_layer.update()
        return root

    def start(self, root):
        self.scene.designblender.garment = root
        run = Run()
        messages = []
        run.report = lambda level, message: messages.append(message)
        # Drive the real operator without installing a modal timer in background Blender.
        manager = SimpleNamespace(event_timer_add=lambda *a, **kw: None, modal_handler_add=lambda op: None)
        context = SimpleNamespace(scene=self.scene, window=bpy.context.window, window_manager=manager,
                                  evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get)
        self.assertEqual(simulate.DESIGNBLENDER_OT_simulate.invoke(run, context, None), {'RUNNING_MODAL'})
        return run, messages

    def simulate(self, root, fit=1.):
        run, messages = self.start(root)
        if fit != 1:
            run.runner.set_fit(fit)
        wait(lambda: run.runner.state == 'failed' or
             (run.runner.state == 'settled' and run.runner.rest_scale == fit))
        event = SimpleNamespace(type='TIMER', value='NOTHING')
        self.assertEqual(run.modal(bpy.context, event), {'FINISHED'})
        bpy.context.view_layer.update()
        return messages

    def recovery(self):
        layout = Layout()
        check_tools.recovery_panel(layout, bpy.context)
        return ' '.join(layout.text)

    def sheet(self, *, sized=False, pinned=False):
        garment = document.new_garment('Sheet')
        garment.particle_distance = .03
        panel = add_rectangle(garment, 'Panel', .3, .3)
        if pinned:
            pins.add(garment, panel.id, (.15, .15))
        if sized:
            sizes.add(garment, 'Large')
        root = store.create(bpy.context, garment)
        mesh = meshing.build(garment, cdt)
        shape_object.show(root, mesh, np.column_stack([mesh.rest, np.full(len(mesh.rest), .5)]))
        bpy.context.view_layer.update()
        return root, self.start(root)[0]

    def show_fit(self, run):
        run.runner.set_fit(1.10)
        wait(lambda: run.runner.state in {'settled', 'failed'})
        self.assertEqual(run.runner.state, 'settled', run.runner.error)
        drape_run.show(run, run.runner.take_positions(), run.runner)
        self.assertEqual(run.runner.shown_scale, 1.10)

    def change_bend(self):
        self.scene.designblender_fabric.fabric_bend_warp += 12
        fabric_panels._forget_field_edit()

    def test_quality_and_custom_values_stay_with_the_scene(self):
        settings = self.scene.designblender_simulation
        self.assertEqual(settings.quality, 'NORMAL')
        self.assertEqual((settings.spacing, settings.substeps, settings.iterations), (100, 120, 4))
        self.assertAlmostEqual(settings.settle, .15)
        for field in ('spacing', 'substeps', 'iterations', 'settle'):
            settings.quality = 'FINAL'
            self.assertEqual(settings.quality, 'FINAL')
            value = getattr(settings, field)
            setattr(settings, field, value / 2 if field == 'settle' else value + 1)
            self.assertEqual(settings.quality, 'CUSTOM')
        changed = settings.settle
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'quality.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            settings.quality = 'NORMAL'
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            settings = bpy.context.scene.designblender_simulation
            self.assertEqual(settings.quality, 'CUSTOM')
            self.assertEqual(settings.settle, changed)
            settings.quality = 'NORMAL'
            self.assertEqual((settings.spacing, settings.substeps, settings.iterations), (100, 120, 4))
            self.assertAlmostEqual(settings.settle, .15)
            settings.spacing += 1
            self.assertEqual(settings.quality, 'CUSTOM')
            settings.spacing -= 1
            self.assertEqual(settings.quality, 'NORMAL')

    def test_preview_changes_the_drape_mesh_until_the_next_simulation(self):
        settings = self.scene.designblender_simulation
        settings.quality = 'PREVIEW'
        root, run = self.sheet()
        original = root[store.PROPERTY]
        normal = meshing.build(store.load(root), cdt)
        self.assertLess(len(run.mesh_data.rest), len(normal.rest))
        self.assertEqual(run.runner.substeps, settings.substeps)
        wait(lambda: run.runner.state in {'settled', 'failed'})
        self.assertEqual(run.runner.state, 'settled', run.runner.error)
        self.assertEqual(run.runner.steps, 1 + settings.substeps // 2)
        self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
        self.assertEqual(root[store.PROPERTY], original)
        settings.quality = 'NORMAL'
        shown, _, _ = shape_object.starting_shape(root, store.load(root))
        np.testing.assert_array_equal(shown.rest, run.mesh_data.rest)
        next_run, _ = self.start(root)
        np.testing.assert_array_equal(next_run.mesh_data.rest, normal.rest)
        np.testing.assert_array_equal(next_run.mesh_data.triangles, normal.triangles)
        wait(lambda: next_run.runner.state in {'settled', 'failed'})
        self.assertEqual(next_run.runner.state, 'settled', next_run.runner.error)
        self.assertEqual(next_run.modal(bpy.context, TIMER), {'FINISHED'})
        self.assertEqual(shape_object.mesh_spacing(shape_object.find(root)), 1.)

    def test_final_keeps_the_mesh_when_new_triangles_cut_through_a_fold(self):
        g = document.new_garment('Folded layers')
        g.particle_distance = .04
        add_rectangle(g, 'Inside', .24, .24).particle_distance = .04
        add_rectangle(g, 'Outside', .24, .24)
        root = store.create(bpy.context, g)
        mesh = meshing.build(g, cdt)
        # Both layers follow the same sharp ridge. Only the outside would
        # resample it, bridging across the ridge on the inside.
        x, y = mesh.rest.T
        positions = np.column_stack((x, y, .5 - abs(x - .12) + .004 * mesh.vertex_piece))
        obj = shape_object.show(root, mesh, positions)
        drape_record.write(obj.data, None, positions, True)
        fine = meshing.build(g, cdt, spacing_scale=.9)
        crossed, _ = drape.transfer(shape_object.read(obj), fine)
        self.assertGreater(checks.check_cloth_crossings(crossed, fine.triangles).count, 0)
        self.scene.designblender_simulation.quality = 'FINAL'
        run, messages = self.start(root)
        self.assertIn('crossing a fold', ' '.join(messages))
        self.assertEqual(run.runner.substeps, 150)
        self.assertEqual(run.mesh_data.spacing_scale, 1.)
        np.testing.assert_array_equal(run.mesh_data.triangles, mesh.triangles)
        wait(lambda: run.runner.steps >= 3 or run.runner.state == 'failed')
        self.assertGreaterEqual(run.runner.steps, 3, run.runner.error)
        run.runner.stop()
        self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
        self.assertEqual(shape_object.mesh_spacing(obj), 1.)
        self.assertFalse(checks.check_cloth_crossings(shape_object.read(obj).positions, mesh.triangles).count)

    def test_fit_map_and_picking_wait_for_the_first_pose_on_the_new_mesh(self):
        self.scene.designblender_fit_map.mode = 'STRETCH'
        self.scene.designblender_simulation.quality = 'FINAL'
        root, run = self.sheet()
        obj = shape_object.find(root)
        self.assertFalse(run.fit_display.prepare(self.scene.designblender_fit_map))
        event = SimpleNamespace(mouse_x=0, mouse_y=0)
        with patch.object(cloth_drag, 'view_at', return_value=None) as view:
            self.assertFalse(run.drag.press(bpy.context, event, obj))
            view.assert_not_called()
        wait(lambda: run.runner.state in {'settled', 'failed'})
        self.assertEqual(run.runner.state, 'settled', run.runner.error)
        drape_run.show(run, run.runner.take_positions(), run.runner)
        bpy.context.view_layer.update()
        self.assertIs(fit_map.current(bpy.context), run.fit_display)
        self.assertIs(seam_view.current(bpy.context), run.sewing)
        self.assertTrue(run.fit_display.prepare(self.scene.designblender_fit_map))
        self.assertEqual(len(run.fit_display.loops), len(obj.data.loops))
        self.assertEqual(len(obj.data.vertices), len(run.mesh_data.rest))
        with patch.object(cloth_drag, 'view_at', return_value=None) as view:
            run.drag.press(bpy.context, event, obj)
            view.assert_called_once()

    def test_final_keeps_sewn_frozen_points_while_another_panel_moves(self):
        g = document.new_garment('Frozen seam')
        g.particle_distance = .03
        left, right, loose = [add_rectangle(g, name, .15, .18) for name in ('Left', 'Right', 'Loose')]
        left.state = right.state = 'frozen'
        g.seams.append(document.Seam(g.new_id('seam'), [document.Span(left.outline[1].id)],
                                     [document.Span(right.outline[3].id, 1, 0)]))
        root = store.create(bpy.context, g)
        mesh = meshing.build(g, cdt, spacing_scale=1.1)
        x, y = mesh.rest.T
        positions = np.column_stack((x + .15 * mesh.vertex_piece, y,
                                     .5 + .02 * np.cos(70 * y) + .2 * (mesh.vertex_piece == 2)))
        obj = shape_object.show(root, mesh, positions)
        drape_record.write(obj.data, None, positions, True)
        before = shape_object.read(obj).positions
        self.scene.designblender_simulation.quality = 'FINAL'
        run, messages = self.start(root)
        self.assertIn('frozen cloth', ' '.join(messages))
        self.assertEqual(run.mesh_data.spacing_scale, 1.1)
        wait(lambda: run.runner.steps >= 3 or run.runner.state == 'failed')
        self.assertGreaterEqual(run.runner.steps, 3, run.runner.error)
        run.runner.stop()
        self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
        after = shape_object.read(obj).positions
        locked = mesh.vertex_piece != mesh.pieces.index(loose.id)
        np.testing.assert_array_equal(before[locked], after[locked])
        chain = mesh.chains[0]
        np.testing.assert_array_equal(after[chain.a], after[chain.b])

    def test_fabric_restart_keeps_live_pin_addition_and_deletion_in_each_size(self):
        for remove in (False, True):
            with self.subTest(remove=remove):
                root, run = self.sheet(sized=True, pinned=remove)
                piece = run.garment.pieces[0]
                if remove:
                    pins.delete(run.garment, [piece.pins[0].id])
                else:
                    pins.add(run.garment, piece.id, (.15, .15))
                pin_tools.save(bpy.context, run.garment, member=run)
                wait(lambda: run.runner.state == 'settled')
                self.change_bend()
                self.assertEqual(run.modal(bpy.context, TIMER), {'PASS_THROUGH'})
                wait(lambda: run.runner.state == 'settled')
                self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
                saved = store.load(root)
                for size in saved.sizes:
                    panel = sizes.at_size(saved, size.name).pieces[0]
                    self.assertEqual([pin.position for pin in panel.pins], [] if remove else [(.15, .15)])
                self.assertFalse(simulate.running())

    def test_save_between_fabric_edit_and_timer_keeps_the_shown_size_pins_and_body(self):
        bpy.ops.mesh.primitive_ico_sphere_add(radius=.08, location=(.15, .3, .1))
        target = bpy.context.object
        target.rotation_euler = (1., .74, 2.68)
        target.scale = (1.7, 1., .9)
        self.scene.designblender.body = target
        root, run = self.sheet()
        pins.add(run.garment, run.garment.pieces[0].id, (.15, .15))
        pin_tools.save(bpy.context, run.garment, member=run)
        self.show_fit(run)
        shown = shape_object.read(shape_object.find(root)).positions
        first = run.runner
        self.change_bend()
        bend = store.load(root).fabrics[0].bend_warp
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'fabric.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            self.assertIs(run.runner, first)
            self.assertEqual(run.modal(bpy.context, TIMER), {'PASS_THROUGH'})
            self.assertIsNot(run.runner, first)
            self.assertEqual(run.data.fabrics[0].bend_warp, bend)
            wait(lambda: run.runner.state == 'settled')
            self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            root = state.root(bpy.context)
            garment = store.load(root)
            obj = shape_object.find(root)
            shape = shape_object.read(obj)
            self.assertAlmostEqual(np.ptp(list(garment.pieces[0].points.values()), axis=0)[0], .33)
            self.assertAlmostEqual(np.ptp(shape.rest[:, 0]), .33)
            self.assertEqual(garment.fabrics[0].bend_warp, bend)
            self.assertEqual(len(garment.pieces[0].pins), 1)
            self.assertFalse(drape_record.read(obj.data)['settled'])
            np.testing.assert_array_equal(shape.positions, shown)

    def test_fit_after_a_fabric_change_still_uses_the_original_pattern(self):
        root, run = self.sheet()
        self.show_fit(run)
        self.change_bend()
        self.assertEqual(run.modal(bpy.context, TIMER), {'PASS_THROUGH'})
        self.assertEqual(bpy.context.window_manager.designblender_fit, 110)
        self.assertEqual(run.fit_display.scale, 1.10)
        run.runner.set_fit(1.05)
        wait(lambda: run.runner.state == 'settled')
        self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
        panel = store.load(root).pieces[0]
        self.assertAlmostEqual(np.ptp(list(panel.points.values()), axis=0)[0], .315)
        self.assertIn('Pattern fitted to 105%', simulate.summary(bpy.context))

    def test_save_while_stop_is_waiting_for_the_timer_keeps_the_shown_fit(self):
        root, run = self.sheet()
        self.show_fit(run)
        self.change_bend()
        bpy.ops.designblender.stop_simulation()
        wait(lambda: not run.runner.alive())
        try:
            simulate._before_save()
            self.assertAlmostEqual(np.ptp(shape_object.read(shape_object.find(root)).rest[:, 0]), .33)
        finally:
            simulate._after_save()
        self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
        self.assertAlmostEqual(np.ptp(shape_object.read(shape_object.find(root)).rest[:, 0]), .33)
        self.assertTrue(simulate.summary(bpy.context).startswith('Stopped'))

    def test_stop_during_a_batch_takes_priority_over_a_fabric_restart(self):
        entered, resume = threading.Event(), threading.Event()
        solve = sansar_clothfit._Simulation.hang

        def hold(simulation, count):
            entered.set()
            resume.wait()
            return solve(simulation, count)

        with patch.object(sansar_clothfit._Simulation, 'hang', hold):
            try:
                root, run = self.sheet()
                first = run.runner
                wait(entered.is_set)
                self.change_bend()
                bend = store.load(root).fabrics[0].bend_warp
                bpy.ops.designblender.stop_simulation()
                # A restart would try to join the worker while it is busy.
                with patch.object(first, 'stop', side_effect=AssertionError('unexpected restart')):
                    self.assertEqual(run.modal(bpy.context, TIMER), {'PASS_THROUGH'})
                    self.assertIs(run.runner, first)
            finally:
                resume.set()
            wait(lambda: not first.alive())
        self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
        self.assertTrue(simulate.summary(bpy.context).startswith('Stopped'))
        self.assertEqual(store.load(root).fabrics[0].bend_warp, bend)

    def test_dense_mesh_refusal_explains_why_the_first_drape_was_kept(self):
        error = solver.SolverError('static row scratch budget exceeded')
        with patch.object(sansar_clothfit._Simulation, 'hang', side_effect=error):
            root, run = self.sheet()
            wait(lambda: run.runner.state == 'settled')
            self.assertEqual(run.modal(bpy.context, TIMER), {'FINISHED'})
        self.assertIn('Mesh too dense', simulate.summary(bpy.context))
        self.assertIn('Kept the first drape', simulate.summary(bpy.context))
        self.assertIsNotNone(shape_object.find(root))

    def test_cancelled_fabric_preview_keeps_the_live_stretch_map_and_fit(self):
        self.scene.designblender_fit_map.mode = 'STRETCH'
        _, run = self.sheet()
        self.show_fit(run)
        slider = self.scene.designblender_fabric
        initial = slider.fabric_bend_warp
        for bend in (initial + 12, initial):
            slider.fabric_bend_warp = bend
            bpy.context.view_layer.update()
            display = fit_map.current(bpy.context)
            self.assertIs(display, run.fit_display)
            self.assertTrue(display.prepare(self.scene.designblender_fit_map))
            self.assertEqual(display.scale, 1.10)
            self.assertLess(np.median(display.values), .1)

    def test_pending_slider_skips_document_comparison_on_every_timer(self):
        _, run = self.sheet()
        wait(lambda: run.runner.state == 'settled')
        slider = self.scene.designblender_fabric
        initial = slider.fabric_bend_warp
        try:
            slider.fabric_bend_warp += 12
            with patch.object(store, 'same_cloth', wraps=store.same_cloth) as compare:
                for _ in range(3):
                    self.assertEqual(run.modal(bpy.context, TIMER), {'PASS_THROUGH'})
                compare.assert_not_called()
        finally:
            slider.fabric_bend_warp = initial

    def test_fabric_edit_restarts_from_the_shown_cloth_before_auto_stop(self):
        from designblender.blender import field_edit
        root = self.panels('Pair')
        garment = store.load(root)
        garment.pieces[0].state = 'active'
        store.save(root, garment)
        run, _ = self.start(root)
        first = run.runner
        wait(lambda: first.state == 'settled')
        shown = shape_object.read(shape_object.find(root)).positions
        garment = store.load(root)
        garment.fabrics[0].bend_warp *= 10
        slider = field_edit.Edit(root)
        store.save(root, garment)
        timer = SimpleNamespace(type='TIMER', value='NOTHING')
        try:
            self.assertEqual(run.modal(bpy.context, timer), {'PASS_THROUGH'})
            self.assertIs(run.runner, first)
        finally:
            slider.commit()
        self.assertEqual(run.modal(bpy.context, timer), {'PASS_THROUGH'})
        self.assertFalse(first.alive())
        self.assertIsNot(run.runner, first)
        self.assertEqual(run.data.fabrics[0].bend_warp, garment.fabrics[0].bend_warp)
        np.testing.assert_allclose(run.positions, shown, atol=1e-6)
        wait(lambda: run.runner.state == 'settled')
        self.assertEqual(run.modal(bpy.context, timer), {'FINISHED'})
        self.assertIn('Settled', simulate.summary(bpy.context))

    def test_settled_summary_expires_when_cloth_changes(self):
        root = self.panels('Pair')
        self.simulate(root)
        self.assertIn('Settled', simulate.summary(bpy.context))
        root.name = 'Renamed'
        bpy.context.view_layer.update()
        self.assertIn('Settled', simulate.summary(bpy.context))
        obj = shape_object.find(root)
        obj.data.vertices[0].co.x += .01
        obj.data.update()
        bpy.context.view_layer.update()
        self.assertFalse(simulate.summary(bpy.context))
        self.simulate(root)
        self.assertIn('Settled', simulate.summary(bpy.context))
        garment = store.load(root)
        garment.particle_distance *= .9
        store.save(root, garment)
        self.assertFalse(simulate.summary(bpy.context))

    def test_cancel_placement_restores_the_stopped_gaps_and_summary(self):
        from designblender.blender import fabric_panels
        root = self.panels('Pair', sewn=True)
        g = store.load(root)
        g.pieces[0].placement = document.Placement()
        store.save(root, g)
        self.simulate(root)
        state.selection.clear()
        state.selection.add(g.pieces[0].id)
        summary = simulate.summary(bpy.context)
        display = seam_view.current(bpy.context)
        self.assertIn('sewing stopped closing', summary)
        self.assertGreater(display.gaps.maxima.max(), .04)
        settings = self.scene.designblender_placement
        start = tuple(settings.location)
        settings.location.x += .1
        bpy.context.view_layer.update()
        self.assertIsNone(seam_view.current(bpy.context))
        settings.location = start
        bpy.context.view_layer.update()
        self.assertIs(seam_view.current(bpy.context), display)
        self.assertEqual(simulate.summary(bpy.context), summary)
        settings.location.x += .1
        fabric_panels._forget_field_edit()
        bpy.context.view_layer.update()
        self.assertIsNone(seam_view.current(bpy.context))
        self.assertFalse(simulate.summary(bpy.context))

    def test_fit_save_keeps_the_summary_until_the_next_edit(self):
        root = self.panels('Pair')
        before = root[store.PROPERTY]
        self.simulate(root, fit=1.01)
        self.assertNotEqual(root[store.PROPERTY], before)
        self.assertIn('Pattern fitted to 101%', simulate.summary(bpy.context))
        garment = store.load(root)
        garment.particle_distance *= .9
        store.save(root, garment)
        self.assertFalse(simulate.summary(bpy.context))

    def test_body_choice_expires_settled_summary(self):
        root = self.panels('Pair')
        self.simulate(root)
        self.assertIn('Settled', simulate.summary(bpy.context))
        bpy.ops.mesh.primitive_cube_add(location=(4., 0., 0.))
        self.scene.designblender.body = bpy.context.object
        self.assertFalse(simulate.summary(bpy.context))
        self.simulate(root)
        self.assertIn('Settled', simulate.summary(bpy.context))
        bpy.data.objects.remove(self.scene.designblender.body, do_unlink=True)
        bpy.context.view_layer.update()
        self.assertFalse(simulate.summary(bpy.context))

    def test_other_garment_edits_only_expire_a_run_that_used_them(self):
        root = self.panels('Pair')
        other = self.panels('Other', x=3.)
        outfit.choose(root, other, 'STILL')
        self.simulate(root)
        self.assertIn('Settled', simulate.summary(bpy.context))
        other.location.x += .2
        bpy.context.view_layer.update()
        self.assertFalse(simulate.summary(bpy.context))
        outfit.choose(root, other, 'IGNORE')
        self.simulate(root)
        other.location.x += .2
        bpy.context.view_layer.update()
        self.assertIn('Settled', simulate.summary(bpy.context))
        outfit.choose(root, other, 'SIMULATE')
        self.assertFalse(simulate.summary(bpy.context))
        outfit.choose(root, other, 'STILL')
        self.simulate(root)
        self.assertIn('Settled', simulate.summary(bpy.context))
        bpy.data.objects.remove(shape_object.find(other), do_unlink=True)
        bpy.context.view_layer.update()
        self.assertFalse(simulate.summary(bpy.context))

    def test_deleting_stalled_seams_clears_recovery_and_summary(self):
        root = self.panels('Pair', sewn=True)
        self.simulate(root)
        self.assertIn('sewing stopped closing', simulate.summary(bpy.context))
        self.assertIn('Undo to restore', self.recovery())
        state.selection.update(s.id for s in store.load(root).seams)
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        with bpy.context.temp_override(area=area, region=next(r for r in area.regions if r.type == 'WINDOW')):
            self.assertEqual(bpy.ops.designblender.delete('EXEC_DEFAULT'), {'FINISHED'})
        self.assertFalse(store.load(root).seams)
        self.assertFalse(simulate.summary(bpy.context))
        self.assertFalse(self.recovery())

    def test_simulate_too_checks_the_stalled_member_and_limits_the_gap_display(self):
        root = self.panels('Pair')
        other = self.panels('Other', x=3., sewn=True)
        outfit.choose(root, other, 'SIMULATE')
        messages = self.simulate(root)
        self.assertEqual(state.root(bpy.context), other)
        summary = simulate.summary(bpy.context)
        for message in (messages[-1], summary):
            self.assertIn('Other: Front and Back', message)
            self.assertTrue(any(f'({s.id})' in message for s in store.load(other).seams), message)
            self.assertIn('46.00 mm', message)
        self.assertTrue(check_tools.current(bpy.context, other))
        self.assertFalse(check_tools.current(bpy.context, root))
        self.assertEqual(next(f.count for f in check_tools._findings if f.kind == 'open_seam'), 2)
        self.assertIn('Undo to restore', self.recovery())
        self.scene.designblender.garment = root
        self.assertFalse(self.recovery())
        layout = Layout()
        seam_view.panel(layout, bpy.context)
        self.assertIn('Other', layout.text)
        self.scene.designblender.garment = store.create(bpy.context, document.new_garment('Unrelated'))
        layout = Layout()
        seam_view.panel(layout, bpy.context)
        self.assertFalse(layout.text)
        self.assertFalse(simulate.summary(bpy.context))
        self.assertFalse(self.recovery())
        self.scene.designblender.garment = other
        self.assertEqual(simulate.summary(bpy.context), summary)
        self.assertIn('Undo to restore', self.recovery())
