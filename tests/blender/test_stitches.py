# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import edit_tools, fabric_panels, finished_mesh, pattern_editor, shape_object, simulate, state, stitch_mesh, stitch_tools, store
from designblender.core import document, editing, graphics, lines, stitches
from stitch_samples import tank

TEMP = '/private/tmp/claude-501/s/714793932895/scratchpad/stitch-1'


class StitchTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.g = document.new_garment('Stitches')
        self.g.particle_distance = .04
        self.p = editing.add_rectangle(self.g, 'Cloth', (0, 0), (.3, .4))
        self.p.placement = document.Placement()
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root

    def context(self):
        return bpy.context.temp_override(area=self.area, region=next(r for r in self.area.regions if r.type == 'WINDOW'))

    def add(self):
        state.selection.clear()
        state.selection.add(self.p.outline[0].id)
        with self.context():
            self.assertEqual(bpy.ops.designblender.add_stitch(), {'FINISHED'})
        return store.load(self.root).stitches[0]

    def shape(self):
        self.cloth = shape_object.sync(self.root, store.load(self.root))
        bpy.context.view_layer.update()
        stitch_mesh.refresh(self.root)
        return stitch_mesh.find(self.root)

    def test_commands_fields_picking_and_delete(self):
        a = self.add()
        settings = bpy.context.scene.designblender_stitch
        self.assertEqual(state.selection, {a.id})
        settings.name = 'Hem'; settings.offset = 7; settings.rows = 3; settings.spacing = 4
        settings.length = 2.5; settings.gap = 1.2; settings.thickness = .6; settings.color = (.1, .2, .3)
        a = store.load(self.root).stitches[0]
        self.assertEqual((a.name, a.rows), ('Hem', 3))
        np.testing.assert_allclose((a.offset, a.spacing, a.length, a.gap, a.thickness), (.007, .004, .0025, .0012, .0006))
        hit = edit_tools._pick(store.load(self.root), (.15, .007), .003, 'STITCH')
        self.assertEqual(hit.id, a.id)
        self.shape()
        with self.context():
            self.assertEqual(bpy.ops.designblender.delete(), {'FINISHED'})
        self.assertEqual(store.load(self.root).stitches, [])
        self.assertIsNone(stitch_mesh.find(self.root))
        self.assertNotIn(a.id, state.selection)

    def test_all_numeric_and_color_fields_restore_exact_snapshot(self):
        self.add()
        settings = bpy.context.scene.designblender_stitch
        for field, value in [('offset', 8.1234), ('rows', 4), ('spacing', 6.4321),
                ('length', 5.2345), ('gap', 2.3456), ('thickness', .8765), ('color', (.2, .4, .6))]:
            fabric_panels._forget_field_edit()
            original = getattr(settings, field)
            if field == 'color':
                original = tuple(original)
            before = self.root[store.PROPERTY]
            setattr(settings, field, value)
            self.assertNotEqual(self.root[store.PROPERTY], before)
            setattr(settings, field, original)
            self.assertEqual(self.root[store.PROPERTY], before)

    def test_color_popup_release_keeps_precision_and_external_edits(self):
        self.add()
        g = store.load(self.root)
        g.stitches[0].color = (.123456789123, .234567891234, .345678912345)
        original = g.stitches[0].color
        store.save(self.root, g)
        settings = bpy.context.scene.designblender_stitch
        displayed = tuple(settings.color)
        settings.color = (.8, .7, .6)
        fabric_panels._forget_field_edit()
        g = store.load(self.root)
        g.name = 'External edit'
        store.save(self.root, g)
        settings.color = displayed
        restored = store.load(self.root)
        self.assertEqual(restored.stitches[0].color, original)
        self.assertEqual(restored.name, 'External edit')

    def test_seam_partial_both_sides_and_internal_line_selection(self):
        self.g.seams.append(document.Seam(self.g.new_id('seam'), [document.Span(self.p.outline[0].id, .2, .8)],
                                        [document.Span(self.p.outline[2].id, .8, .2)]))
        store.save(self.root, self.g)
        state.selection.add(self.g.seams[0].id)
        with self.context():
            bpy.ops.designblender.add_stitch()
        g = store.load(self.root)
        self.assertEqual([s.spans for s in g.stitches], [g.seams[0].a, g.seams[0].b])
        lid = lines.add_line(g, self.p.id, [(.05, .1), (.2, .1)])
        store.save(self.root, g)
        state.selection.clear(); state.selection.add(lid)
        with self.context():
            bpy.ops.designblender.add_stitch()
        self.assertEqual(len(store.load(self.root).stitches), 3)

    def test_one_child_is_separate_from_cloth_and_half_sunk(self):
        self.add()
        thread = self.shape()
        self.assertEqual(thread.parent, self.root)
        self.assertIs(shape_object.find(self.root), self.cloth)
        self.assertIsNone(finished_mesh.find(self.root))
        self.assertNotIn(shape_object._MARK, thread.data)
        self.assertNotIn(shape_object._REST, thread.data.attributes)
        coords = np.array([v.co[:] for v in thread.data.vertices])
        self.assertGreater(coords[:, 2].max(), .0002)
        self.assertLess(coords[:, 2].min(), -.0002)
        self.assertEqual(len(thread.data.vertices) % 26, 0)
        self.assertEqual(len(self.root.children), 2)

    def test_short_stitches_keep_the_thread_diameter(self):
        a = self.add()
        g = store.load(self.root)
        stitches.set_stitch(g, a.id, length=.0002)
        store.save(self.root, g)
        thread = self.shape()
        coords = np.array([v.co[:] for v in thread.data.vertices])
        self.assertAlmostEqual(coords[:, 2].max(), .00025 * np.sin(np.pi/3), places=8)
        self.assertAlmostEqual(coords[:, 2].min(), -.00025 * np.sin(np.pi/3), places=8)

    def test_deform_move_reset_and_transform_follow_rest_on_any_scale(self):
        self.add(); thread = self.shape()
        positions = shape_object.read(self.cloth).positions
        positions[:, 2] = positions[:, 0] * .2 + .07
        shape_object.move(self.cloth, positions)
        bpy.context.view_layer.update(); stitch_mesh._tick()
        thread = stitch_mesh.find(self.root)
        centers = np.array([v.co[:] for v in thread.data.vertices])[::26]
        np.testing.assert_allclose(centers[:, 2], centers[:, 0]*.2+.07, atol=1e-6)
        self.root.location = (2, -1, 3)
        self.root.scale = (3, 3, 3)
        bpy.context.view_layer.update(); stitch_mesh._tick()
        thread = stitch_mesh.find(self.root)
        self.assertEqual(thread.parent, self.root)
        shape_object.sync(self.root, store.load(self.root), reset=[self.p.id])
        bpy.context.view_layer.update(); stitch_mesh.refresh(self.root)
        self.assertGreater(len(thread.data.vertices), 0)

    def test_finished_evaluated_front_after_subdivision_and_custom_thickness(self):
        self.add(); self.shape()
        obj, _ = finished_mesh.create(self.root, store.load(self.root))
        solid = finished_mesh._modifier(obj, 'SOLIDIFY')
        solid.thickness = .01
        self.root.designblender_finish.density = 2
        bpy.context.view_layer.update(); stitch_mesh.refresh(self.root)
        thread = stitch_mesh.find(self.root)
        coords = np.array([v.co[:] for v in thread.data.vertices])
        self.assertAlmostEqual(np.median(coords[::26, 2]), .005, places=5)
        self.assertGreater(coords[:, 2].max(), .0052)
        self.assertLess(coords[:, 2].min(), .0048)
        finished_mesh.show(self.root, False)
        bpy.context.view_layer.update(); stitch_mesh._tick()
        coords = np.array([v.co[:] for v in thread.data.vertices])
        self.assertAlmostEqual(np.median(coords[::26, 2]), 0, places=6)

    def test_custom_thread_material_is_kept_after_updates(self):
        self.add(); thread = self.shape()
        data = thread.data
        custom = bpy.data.materials.new('My thread')
        custom.diffuse_color = (.8, .1, .2, 1)
        thread.data.materials[0] = custom
        g = store.load(self.root)
        stitches.set_stitch(g, g.stitches[0].id, rows=2)
        store.save(self.root, g)
        self.assertIs(thread.data, data)
        self.assertIs(thread.data.materials[0], custom)
        self.assertEqual(tuple(custom.diffuse_color), tuple(np.float32((.8, .1, .2, 1))))

    def test_duplicate_roots_get_independent_thread_and_materials(self):
        self.add(); thread = self.shape()
        duplicate = self.root.copy()
        bpy.context.collection.objects.link(duplicate)
        cloth = self.cloth.copy(); cloth.data = self.cloth.data.copy()
        bpy.context.collection.objects.link(cloth); cloth.parent = duplicate
        stitch_mesh.refresh(duplicate)
        other = stitch_mesh.find(duplicate)
        self.assertIsNotNone(other)
        self.assertIsNot(other, thread)
        self.assertIsNot(other.data, thread.data)
        self.assertIsNot(other.data.materials[0], thread.data.materials[0])
        original = np.array([v.co[:] for v in thread.data.vertices])
        shape_object.move(cloth, shape_object.read(cloth).positions + (0, 0, .5))
        bpy.context.view_layer.update(); stitch_mesh.refresh(duplicate)
        np.testing.assert_array_equal(np.array([v.co[:] for v in thread.data.vertices]), original)

    def test_load_restores_thread_and_material(self):
        self.add(); thread = self.shape()
        name = self.root.name
        custom = bpy.data.materials.new('Saved thread')
        thread.data.materials[0] = custom
        stitch_mesh.refresh(self.root)
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            path = str(Path(folder, 'thread.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        root = bpy.data.objects[name]
        thread = stitch_mesh.find(root)
        self.assertEqual(thread.data.materials[0].name, 'Saved thread')
        self.assertEqual(len([c for c in root.children if c.get(stitch_mesh.MARK)]), 1)

    def test_restore_waits_until_after_undo_to_evaluate_cloth(self):
        self.add(); self.shape()
        with patch.object(stitch_mesh, '_surface') as surface:
            stitch_mesh._restore()
            surface.assert_not_called()
        self.assertIn(self.root.name, stitch_mesh._dirty)
        stitch_mesh._tick()
        self.assertNotIn(self.root.name, stitch_mesh._dirty)

    def test_simulation_hides_thread_and_restores_it_on_stop(self):
        self.add(); thread = self.shape()
        with patch.object(simulate, 'running', return_value=True), patch.object(stitch_mesh, '_thread') as build:
            shape_object.move(self.cloth, shape_object.read(self.cloth).positions)
            stitch_mesh._tick()
            self.assertTrue(thread.hide_viewport)
            build.assert_not_called()
        stitch_mesh._tick()
        self.assertFalse(thread.hide_viewport)

    def test_no_stitches_no_mesh_no_geometry_or_timer_cost(self):
        with patch.object(stitch_mesh, '_thread') as build, patch.object(stitch_mesh, '_surface') as surface:
            self.shape()
            store.save(self.root, store.load(self.root))
            stitch_mesh.moved(self.root)
            build.assert_not_called(); surface.assert_not_called()
        self.assertIsNone(stitch_mesh.find(self.root))
        self.assertFalse(bpy.app.timers.is_registered(stitch_mesh._tick))

    def test_checks_graphics_and_export_only_use_cloth(self):
        from designblender.blender import check_tools, graphic_look, sansar_export
        from designblender.export import sansar_glb
        self.add(); thread = self.shape()
        before = check_tools._stamp(bpy.context, self.root)
        thread.data.vertices[0].co.z += 100
        self.assertEqual(check_tools._stamp(bpy.context, self.root), before)
        mesh, _, _ = shape_object.starting_shape(self.root, store.load(self.root))
        with tempfile.TemporaryDirectory(dir=TEMP) as folder:
            path = str(Path(folder, 'cloth.glb'))
            sansar_export.export(bpy.context, self.root, path)
            _, payload = sansar_glb.verify_garment_glb(Path(path).read_bytes())
        self.assertEqual(len(payload.rest), len(mesh.rest))
        self.assertEqual(len(payload.triangles), mesh.triangles.size)
        g = store.load(self.root)
        graphics.add_graphic(g, self.p.id)
        store.save(self.root, g)
        self.assertIn(graphic_look.READY, self.cloth.data.attributes)
        self.assertNotIn(graphic_look.READY, thread.data.attributes)

    def test_finished_mirrored_piece_and_visibility(self):
        from designblender.core import mirroring
        self.add()
        g = store.load(self.root)
        other = mirroring.mirror_copy(g, [self.p.id])[0]
        other.placement = document.Placement(location=(.5, 0, 0))
        store.save(self.root, g)
        self.shape()
        finished_mesh.create(self.root, g)
        bpy.context.view_layer.update(); stitch_mesh.refresh(self.root)
        thread = stitch_mesh.find(self.root)
        centers = np.array([v.co[:] for v in thread.data.vertices])[::26]
        self.assertTrue((centers[:, 0] > .5).any())
        self.assertTrue((centers[:, 0] < .3).any())
        self.assertTrue((centers[:, 2] > 0).all())
        finished = finished_mesh.find(self.root)
        finished.hide_set(True)
        stitch_mesh._tick()
        self.assertTrue(thread.hide_get())
        finished.hide_set(False)
        stitch_mesh._tick()
        self.assertFalse(thread.hide_get())

    def test_tank_and_limit_build_cost(self):
        g = tank()
        root = store.create(bpy.context, g)
        shape_object.sync(root, g)
        bpy.context.view_layer.update()
        stitch_mesh.refresh(root)
        self.assertGreater(len(stitch_mesh.find(root).data.vertices), 10000)
        g = document.new_garment('Limit')
        g.particle_distance = .1
        p = editing.add_rectangle(g, 'Large', (0, 0), (1.5, 1.5)); p.placement = document.Placement()
        stitches.add_stitch(g, [e.id for e in p.outline], rows=4)
        root = store.create(bpy.context, g)
        shape_object.sync(root, g)
        bpy.context.view_layer.update()
        start = time.perf_counter(); stitch_mesh.refresh(root); elapsed = time.perf_counter()-start
        count = len(stitch_mesh.find(root).data.vertices)
        start = time.perf_counter()
        with patch.object(simulate, 'running', return_value=True):
            for _ in range(100):
                stitch_mesh.moved(root)
        overhead = (time.perf_counter()-start)/100
        print(f'STITCH 3D: {count} vertices, {elapsed*1000:.2f} ms rebuild; {overhead*1000:.4f} ms hidden simulation hook')
        self.assertGreater(count, 130000)
        self.assertLess(elapsed, 5)


if __name__ == '__main__':
    unittest.main()
