# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import edit_tools, fabric_look, fabric_panels, finished_mesh, pattern_editor, sansar_export, shape_object, simulate, state, store, surface_parts, trim_mesh
from designblender.core import document as d, editing, sewing, trims
from designblender.export import sansar_glb, sansar_v3_check


class TrimBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.g = d.new_garment('Trims')
        self.g.particle_distance = .04
        self.p = editing.add_rectangle(self.g, 'Panel', (0, 0), (.3, .4))
        self.p.placement = d.Placement()
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root

    def context(self):
        return bpy.context.temp_override(area=self.area, region=next(r for r in self.area.regions if r.type == 'WINDOW'))

    def add(self, kind='piping'):
        state.selection.clear(); state.selection.add(self.p.outline[0].id)
        with self.context():
            self.assertEqual(bpy.ops.designblender.add_trim(kind=kind), {'FINISHED'})
        return store.load(self.root).trims[0]

    def shape(self):
        self.cloth = shape_object.sync(self.root, store.load(self.root))
        bpy.context.view_layer.update()
        trim_mesh.refresh(self.root)
        return trim_mesh.find(self.root)

    def test_controls_picking_pattern_width_material_and_delete(self):
        t = self.add('binding')
        settings = bpy.context.scene.designblender_trim
        settings.width = 8; settings.name = 'Hem binding'; settings.start = 10; settings.end = 90
        settings.color = (.1, .2, .3)
        work = store.load(self.root)
        t = work.trims[0]
        self.assertEqual(t.name, 'Hem binding')
        np.testing.assert_allclose((t.width, t.spans[0].start, t.spans[0].end), (.008, .1, .9))
        hit = edit_tools._pick(work, (.1, .004), .001, 'TRIM')
        self.assertEqual(hit.id, t.id)
        drawing = pattern_editor.build(work, state.selection, None)
        self.assertTrue(drawing.fills)
        obj = self.shape()
        self.assertEqual(len(obj.data.materials), 1)
        self.assertTrue(obj.data.uv_layers.get('Pattern'))
        self.assertLess(min(v.co.z for v in obj.data.vertices), 0)
        with self.context():
            self.assertEqual(bpy.ops.designblender.delete(), {'FINISHED'})
        self.assertFalse(store.load(self.root).trims)
        self.assertIsNone(trim_mesh.find(self.root))

    def test_width_can_be_chosen_before_adding_a_small_trim(self):
        state.selection.clear()
        before = self.root[store.PROPERTY]
        bpy.context.scene.designblender_trim.width = .5
        self.assertEqual(self.root[store.PROPERTY], before)
        t = self.add()
        self.assertAlmostEqual(t.width, .0005)

    def test_slider_and_color_cancel_restore_exact_document(self):
        self.add()
        settings = bpy.context.scene.designblender_trim
        for field, value in [('width', 8.1234), ('start', 20), ('end', 80), ('color', (.2, .4, .6))]:
            fabric_panels._forget_field_edit()
            original = getattr(settings, field)
            if field == 'color':
                original = tuple(original)
            before = self.root[store.PROPERTY]
            setattr(settings, field, value)
            self.assertNotEqual(self.root[store.PROPERTY], before)
            setattr(settings, field, original)
            self.assertEqual(self.root[store.PROPERTY], before)

    def test_seam_once_and_binding_refusal(self):
        seam = sewing.add_seam(self.g, [d.Span(self.p.outline[0].id, .2, .8)], [d.Span(self.p.outline[2].id, .8, .2)])
        store.save(self.root, self.g)
        state.selection.clear(); state.selection.add(seam.id)
        with self.context():
            bpy.ops.designblender.add_trim(kind='piping')
        self.assertEqual(store.load(self.root).trims[0].spans, seam.a)
        state.selection.clear(); state.selection.add(seam.id)
        before = self.root[store.PROPERTY]
        with self.context():
            self.assertEqual(bpy.ops.designblender.add_trim(kind='binding'), {'CANCELLED'})
        self.assertEqual(self.root[store.PROPERTY], before)

    def test_live_surface_mapping_moves_during_simulation(self):
        self.add(); obj = self.shape()
        before = np.array([v.co[:] for v in obj.data.vertices])
        pos = shape_object.read(self.cloth).positions
        shape_object.move(self.cloth, pos+(0, 0, .1))
        bpy.context.view_layer.update()
        with patch.object(simulate, 'participates', return_value=True):
            surface_parts.moved(self.root)
            surface_parts._tick()
            self.assertFalse(obj.hide_viewport)
        after = np.array([v.co[:] for v in obj.data.vertices])
        np.testing.assert_allclose(after-before, np.tile((0, 0, .1), (len(before), 1)), atol=1e-6)

    def test_finished_both_faces_custom_thickness_and_standard_glb_export(self):
        self.add('binding'); self.shape()
        obj, _ = finished_mesh.create(self.root, store.load(self.root))
        obj.modifiers['Thickness'].thickness = .01
        bpy.context.view_layer.update(); trim_mesh.refresh(self.root)
        trim = trim_mesh.find(self.root)
        coords = np.array([v.co[:] for v in trim.data.vertices])
        self.assertAlmostEqual(coords[:, 2].max(), .0056, places=5)
        self.assertAlmostEqual(coords[:, 2].min(), -.0056, places=5)
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True); trim.select_set(True)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'trim.glb'))
            bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True)
            gltf, _ = sansar_glb.read_glb(Path(path).read_bytes())
        self.assertTrue(any('Piping' in node.get('name', '') for node in gltf['nodes']))
        self.assertGreaterEqual(len(gltf['materials']), 2)

    def test_fabric_repeat_and_custom_material_survive_rebuild(self):
        self.add(); obj = self.shape()
        source = fabric_look.material(self.root, self.g.default_fabric)
        image = bpy.data.images.new('Stripe', width=8, height=8)
        fabric_look.set_image(source, image); fabric_look.set_width(source, .027)
        trim_mesh.refresh(self.root)
        mat = obj.data.materials[0]
        self.assertEqual(fabric_look.node(mat, fabric_look.TEXTURE).image, image)
        self.assertAlmostEqual(fabric_look.width(mat), .027)
        custom = bpy.data.materials.new('My trim')
        obj.data.materials[0] = custom
        g = store.load(self.root); g.trims[0].width = .006
        store.save(self.root, g)
        self.assertIs(obj.data.materials[0], custom)

    def test_sansar_reports_omission_and_keeps_cloth(self):
        self.add(); self.shape()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'sansar.glb'))
            warnings = sansar_export.export(bpy.context, self.root, path)
            doc = sansar_v3_check.check(Path(path).read_bytes())
        self.assertTrue(any('piping and binding' in w for w in warnings))
        self.assertEqual(doc['extensions']['SANSAR_cloth']['particleCount'], len(self.cloth.data.vertices))

    def test_saved_trim_and_material_restore(self):
        self.add('binding'); obj = self.shape()
        root_name = self.root.name
        material_name = obj.data.materials[0].name
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'trim.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        root = bpy.data.objects[root_name]
        surface_parts._tick()
        obj = trim_mesh.find(root)
        self.assertEqual(len(store.load(root).trims), 1)
        self.assertEqual(obj.data.materials[0].name, material_name)
        self.assertTrue(len(obj.data.uv_layers['Pattern'].data))

    def test_finish_clearance_keeps_binding_outside_body(self):
        from test_finish_clearance import ring, cylinder, create, surface, tree
        from designblender.core import checks
        sample = ring()
        root, cloth, garment, mesh, positions = sample
        p = garment.pieces[0]
        trims.add_trim(garment, [p.outline[0].id, p.outline[2].id], kind='binding', width=.006)
        store.save(root, garment)
        collision = cylinder(closed=True)
        create(sample)
        bpy.context.view_layer.update(); trim_mesh.refresh(root)
        obj = trim_mesh.find(root)
        bp, bt = surface(collision)
        tp, tt = surface(obj)
        self.assertEqual(checks.check_body_penetration(bp, bt, tp).count, 0)
        self.assertEqual(len(tree(bp, bt).overlap(tree(tp, tt))), 0)

    def test_check_names_a_crossing_binding_separately_from_the_finished_cloth(self):
        from blender.test_check_tools import _make_cylinder_object, _make_draped_tube
        from designblender.blender import check_tools, finish_checks
        root, _, _ = _make_draped_tube()
        garment = store.load(root)
        trims.add_trim(garment, [garment.pieces[0].outline[0].id], kind='binding', width=.006)
        store.save(root, garment)
        target = _make_cylinder_object('Form')
        bpy.context.scene.designblender.body = target
        finished_mesh.create(root, garment)
        binding = trim_mesh.find(root)
        binding.location.y += .05
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        finding, = [f for f in check_tools._findings if f.count]
        self.assertIn(binding.name, finding.message)
        self.assertIn(target.name, finding.message)
        self.assertEqual(finish_checks.export_warnings(bpy.context, root), [finding.message])

    def test_trim_does_not_change_solver_input(self):
        from designblender import solver
        self.shape()
        g = store.load(self.root)
        mesh, positions, _ = shape_object.starting_shape(self.root, g)
        before, _ = solver.cloth_input(g, mesh, positions)
        trims.add_trim(g, [e.id for e in g.pieces[0].outline], kind='binding')
        after, _ = solver.cloth_input(g, mesh, positions)
        for field in ('positions', 'rest', 'triangles', 'metric', 'locked', 'triangle_fabric'):
            np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
        self.assertEqual(before.seams, after.seams)

    def test_triangles_and_quads_keep_square_binding_corners_and_uv_fold(self):
        from trim_samples import corner
        for topology in ('TRIANGLES', 'QUADS'):
            g, mesh, positions = corner(True)
            root = store.create(bpy.context, g)
            shape_object.show(root, mesh, positions)
            root.designblender_finish.topology = topology
            root.designblender_finish.density = 1
            obj, _ = finished_mesh.create(root, g)
            surface = surface_parts._surface(obj, bpy.context.evaluated_depsgraph_get(), both=True)
            run, = trims.paths(g, g.trims[0])
            mapped, _, _ = trims._sample(surface[2], surface[3], run.points, run.inward, {},
                                         trims._pattern_corners(g.pieces[0]))
            for point in g.pieces[0].points.values():
                index = np.linalg.norm(run.points-point, axis=1).argmin()
                np.testing.assert_allclose(mapped[index, :2], point, atol=2e-6)
            trim_mesh.refresh(root)
            self.assertTrue(trim_mesh.find(root).data.uv_layers.get('Pattern'))

    def test_both_finishes_attach_trims_and_move_without_a_timer(self):
        from blender.test_finish_armature import rigged_tubes, evaluated
        from designblender.blender import finish_armature
        from trim_samples import sleeve
        for topology, volume in (('TRIANGLES', False), ('QUADS', True)):
            g, mesh, positions = sleeve()
            root = store.create(bpy.context, g)
            shape_object.show(root, mesh, positions)
            root.designblender_finish.topology = topology
            root.designblender_finish.density = 1
            rig, body = rigged_tubes(volume=volume)
            obj, _ = finished_mesh.create(root, g)
            finish_armature.attach(obj, body)
            trim_mesh.refresh(root)
            trim = trim_mesh.find(root)
            before = evaluated(trim)
            self.assertIs(trim.modifiers[0].object, rig)
            self.assertEqual(trim.modifiers[0].use_deform_preserve_volume, volume)
            for vertex in trim.data.vertices:
                self.assertLessEqual(len(vertex.groups), 4)
                self.assertAlmostEqual(sum(g.weight for g in vertex.groups), 1, places=6)
            rig.pose.bones[1].rotation_mode = 'XYZ'
            rig.pose.bones[1].rotation_euler.x = .6
            after = evaluated(trim)
            self.assertGreater(np.linalg.norm(after-before, axis=1).max(), .15)
            trim_mesh.refresh(root)
            rebuilt = evaluated(trim)
            self.assertLess(np.linalg.norm(rebuilt-after, axis=1).max(), .002)
            bpy.ops.object.select_all(action='DESELECT')
            for item in (obj, trim, rig):
                item.select_set(True)
            with tempfile.TemporaryDirectory() as folder:
                path = str(Path(folder, 'posed-trim.glb'))
                bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True)
                gltf, _ = sansar_glb.read_glb(Path(path).read_bytes())
            self.assertTrue(any('skin' in node and 'Piping' in node.get('name', '') for node in gltf['nodes']))
            name = root.name
            with tempfile.TemporaryDirectory() as folder:
                path = str(Path(folder, 'trim-rig.blend'))
                bpy.ops.wm.save_as_mainfile(filepath=path)
                bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            root = bpy.data.objects[name]
            trim = trim_mesh.find(root)
            np.testing.assert_allclose(evaluated(trim), rebuilt, atol=1e-6)
            self.assertTrue(trim.modifiers[0].object)

    def test_10000_point_live_preview_cost(self):
        g = store.load(self.root)
        g.particle_distance = .0037
        trims.add_trim(g, [e.id for e in g.pieces[0].outline])
        store.save(self.root, g)
        cloth = shape_object.sync(self.root, g)
        bpy.context.view_layer.update(); trim_mesh.refresh(self.root)
        start = time.perf_counter()
        for _ in range(5):
            trim_mesh.refresh(self.root, live=True)
        elapsed = (time.perf_counter()-start)/5
        print(f'TRIM LIVE: {len(cloth.data.vertices)} cloth points, {len(trim_mesh.find(self.root).data.vertices)} trim vertices, {elapsed*1000:.2f} ms/update')
        self.assertGreater(len(cloth.data.vertices), 9000)
        self.assertTrue(len(trim_mesh.find(self.root).data.vertices))


if __name__ == '__main__':
    unittest.main()
