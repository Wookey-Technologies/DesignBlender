# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import check_tools, outfit, seam_view, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing
from samples import two_panels
from test_outfit import Run, wait
from test_seam_view import Layout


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
