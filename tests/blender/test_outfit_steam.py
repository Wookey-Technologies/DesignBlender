# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import cloth_drag, drape_run, fit_map, outfit, shape_object, simulate, state, steam, store
from designblender.core import steam as field
from designblender.solver import outfit as cloth_scene
from outfit_samples import garments
from steam_samples import fill
from test_layers import clean
from test_outfit import Run, wait
from test_steam import sheet


class OutfitSteamSolverTest(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).resolve().parents[2]/'build/steam-main-source').exists(),
                         'Build the main reference described in native/STEAM.md')
    def test_single_garment_plain_saved_and_live_steam_are_bitwise_identical_to_main(self):
        from measure_steam import main
        result = main()
        self.assertEqual(set(result), {'plain', 'saved', 'live'})
        self.assertTrue(all(row['bitwise_identical_to_main'] for row in result.values()))

    def test_sequential_steam_keeps_each_size_and_leaves_separate_cloth_alone(self):
        for still in (False, True):
            with self.subTest(keep_still=still):
                entries = []
                for index in range(2):
                    garment, mesh, positions = sheet()
                    positions += (index*.4, 0, 1)
                    data = solver.cloth_input(garment, mesh, positions)[0]
                    entries.append((garment.name, data, still and index == 0))
                data, regions = cloth_scene.combine(entries)
                count = len(mesh.triangles)
                sim = solver.backend().start(data, gravity=0)
                controls = [solver.backend().start(data, gravity=0) for _ in range(2)]
                try:
                    target = np.ones(2*count)
                    for index, scale in ((0, .9), (1, .85)):
                        target[index*count:(index+1)*count] = scale
                        for step in range(500):
                            used = sim.set_triangle_rest_scales(target)
                            sim.step(1/120)
                            for own, control in enumerate(controls):
                                sizes = np.ones(2*count)
                                sizes[own*count:(own+1)*count] = target[own*count:(own+1)*count]
                                control.set_triangle_rest_scales(sizes)
                                control.step(1/120)
                        expected = target.copy()
                        if still:
                            expected[:count] = 1
                        np.testing.assert_array_equal(used, expected)
                        end = sim.positions()
                        faces = data.triangles[index*count:(index+1)*count]
                        lengths = np.linalg.norm(end[faces[:, 1]]-end[faces[:, 0]], axis=1)
                        rest = data.metric[index*count:(index+1)*count]
                        rest = np.linalg.norm(rest[:, 1]-rest[:, 0], axis=1)
                        np.testing.assert_allclose(lengths, rest*expected[index*count:(index+1)*count], rtol=.003, atol=1e-5)
                        other = controls[1-index].positions()[regions[1-index]]
                        np.testing.assert_allclose(end[regions[1-index]], other, atol=2e-7, rtol=0)
                        clean(self, end, data.triangles, [])
                finally:
                    sim.close()
                    for control in controls:
                        control.close()


class OutfitSteamTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        settings = bpy.context.scene.designblender_simulation
        settings.gravity = settings.stop_when_settled = False

    def start(self, still=False):
        for root in store.roots(bpy.context.scene):
            for obj in list(root.children_recursive):
                bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.objects.remove(root, do_unlink=True)
        roots, collider = garments()
        outfit.choose(roots[-1], roots[0], 'STILL' if still else 'SIMULATE')
        run = Run()
        run._start(bpy.context)
        simulate._operator = run
        self.addCleanup(simulate._stop)
        wait(lambda: run.runner.steps >= 60 or run.runner.state == 'failed')
        self.assertNotEqual(run.runner.state, 'failed', run.runner.error)
        return roots, collider, run

    def show(self, run):
        positions = run.runner.take_positions()
        for member in run.members:
            drape_run.show(member, positions[member.region], run.runner)
        return positions

    def test_each_member_saves_clears_cancels_and_displays_its_own_steam(self):
        roots, _, run = self.start()
        self.show(run)
        original = [root[store.PROPERTY] for root in roots]
        for index, root in enumerate(roots):
            member = next(m for m in run.members if m.root == root.name)
            garment = copy.deepcopy(member.garment)
            for piece in garment.pieces:
                fill(piece, 2+index)
            steam.publish(bpy.context, garment, save=True, root=root)
            self.assertEqual(member.saved, root[store.PROPERTY])
            self.assertIsNone(run._changed(bpy.context))
            if index == 0:
                self.assertEqual(roots[1][store.PROPERTY], original[1])
        steps = run.runner.steps
        wait(lambda: run.runner.steps > steps+80)
        self.show(run)
        for member in run.members:
            shown = run.runner.shown_steam[member.triangle_region]
            np.testing.assert_allclose(shown, 1-(2+roots.index(bpy.data.objects[member.root]))/100, atol=0, rtol=0)
            np.testing.assert_array_equal(member.data.metric, member.steam_metric*shown[:, None, None])
            self.assertTrue(member.sewing.valid())
            display = member.fit_display
            self.assertTrue(display.prepare(SimpleNamespace(mode='STEAM')))
            np.testing.assert_allclose(display.values, 2+roots.index(bpy.data.objects[member.root]), atol=1e-8)
        other = next(m for m in run.members if m is not run)
        before = copy.deepcopy(other.garment)
        preview = copy.deepcopy(before)
        field.clear(preview)
        steam.publish(bpy.context, preview, root=roots[0])
        steam.DESIGNBLENDER_OT_steam.cancel(SimpleNamespace(before=before, root=other.root), bpy.context)
        np.testing.assert_allclose(field.triangle_values(other.garment, other.drag.mesh), 2)
        # Clear All addresses the active garment, even after steaming its neighbor.
        bpy.ops.designblender.clear_steam(everything=True)
        self.assertTrue(all(p.steam is None for p in run.garment.pieces))
        self.assertTrue(all(p.steam is not None for p in other.garment.pieces))
        bpy.context.scene.designblender.garment = roots[0]
        state.selection = {other.garment.pieces[0].id}
        self.addCleanup(state.selection.clear)
        bpy.ops.designblender.clear_steam()
        self.assertIsNone(other.garment.pieces[0].steam)
        self.assertTrue(any(p.steam is not None for p in other.garment.pieces[1:]))
        bpy.context.scene.designblender.garment = roots[-1]
        self.assertIsNone(run._changed(bpy.context))
        run._finish(bpy.context, 'Stopped')
        for member in run.members:
            self.assertTrue(member.fit_display.stopped)
            self.assertEqual(member.fit_display.document, bpy.data.objects[member.root][store.PROPERTY])
        saved = {root.name: root[store.PROPERTY] for root in roots}
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'steamed-outfit.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        for name, text in saved.items():
            self.assertEqual(bpy.data.objects[name][store.PROPERTY], text)

    def test_live_steam_on_layered_garments_keeps_body_and_cloth_clear_in_both_modes(self):
        for still in (False, True):
            with self.subTest(keep_still=still):
                roots, collider, run = self.start(still)
                before = roots[0][store.PROPERTY]
                for member in reversed(run.members):
                    garment = copy.deepcopy(member.garment)
                    for piece in garment.pieces:
                        fill(piece, 5)
                    steam.publish(bpy.context, garment, save=True, root=bpy.data.objects[member.root])
                    steps = run.runner.steps
                    wait(lambda: run.runner.steps > steps+120 or run.runner.state == 'failed')
                    self.assertNotEqual(run.runner.state, 'failed', run.runner.error)
                    clean(self, self.show(run), run.combined.triangles, [collider])
                if still:
                    self.assertEqual(roots[0][store.PROPERTY], before)
                    np.testing.assert_array_equal(run.runner.shown_steam[:len(run.obstacles[0].data.triangles)], 1)
                self.assertIsNone(run._changed(bpy.context))
                run._finish(bpy.context, 'Stopped')

    def test_undo_key_stops_when_a_nonactive_member_was_steamed(self):
        roots, _, run = self.start()
        other = next(m for m in run.members if m is not run)
        garment = copy.deepcopy(other.garment)
        fill(garment.pieces[0], 2)
        steam.publish(bpy.context, garment, save=True, root=roots[0])
        event = SimpleNamespace(type='Z', value='PRESS', ctrl=True, oskey=False)
        self.assertEqual(run.modal(bpy.context, event), {'CANCELLED', 'PASS_THROUGH'})
        self.assertFalse(simulate.running())

    def test_kept_cloth_blocks_the_brush_and_explains_why(self):
        roots, _, run = self.start(still=True)
        saved = [root[store.PROPERTY] for root in roots]
        obj = shape_object.find(roots[0])
        found = (None, np.zeros(3), 0)
        brush = SimpleNamespace(report=lambda level, message: messages.append(message))
        messages = []
        with patch.object(cloth_drag, 'hit', side_effect=lambda context, event, target: found if target == obj else None):
            result = steam.DESIGNBLENDER_OT_steam.invoke(brush, bpy.context, SimpleNamespace())
        self.assertEqual(result, {'CANCELLED'})
        self.assertTrue(any('kept still' in text.lower() for text in messages), messages)
        self.assertEqual(saved, [root[store.PROPERTY] for root in roots])
