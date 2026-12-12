# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import check_tools, outfit, shape_object, simulate, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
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

    def simulate(self, root, fit=1.):
        self.scene.designblender.garment = root
        run = Run()
        messages = []
        run.report = lambda level, message: messages.append(message)
        # Drive the real operator without installing a modal timer in background Blender.
        manager = SimpleNamespace(event_timer_add=lambda *a, **kw: None, modal_handler_add=lambda op: None)
        context = SimpleNamespace(scene=self.scene, window=bpy.context.window, window_manager=manager,
                                  evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get)
        self.assertEqual(simulate.DESIGNBLENDER_OT_simulate.invoke(run, context, None), {'RUNNING_MODAL'})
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
