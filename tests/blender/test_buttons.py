# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import bpy
import numpy as np

import designblender
from designblender.blender import button_mesh, button_tools, edit_tools, fabric_panels, finished_mesh, pattern_editor, shape_object, simulate, state, store, surface_parts
from designblender.core import buttons, document as doc, editing, mirroring, sewing, starters, stitches



class ButtonMeshTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.g = doc.new_garment('Buttons')
        self.g.particle_distance = .03
        self.a = editing.add_rectangle(self.g, 'Under', (-.1, -.15), (.1, .15))
        self.b = editing.add_rectangle(self.g, 'Over', (.2, -.15), (.4, .15))
        self.a.placement = doc.Placement()
        self.b.placement = doc.Placement(location=(0, 0, .003))
        self.button = buttons.add(self.g, self.a.id, (0, 0))
        self.hole = buttons.add(self.g, self.b.id, (.005, 0), buttonhole=True)
        buttons.fasten(self.g, [self.button.id], [self.hole.id])
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        self.cloth = shape_object.sync(self.root, self.g)
        bpy.context.view_layer.update()
        surface_parts.refresh(self.root, self.g)

    def context(self):
        return bpy.context.temp_override(area=self.area, region=next(r for r in self.area.regions if r.type == 'WINDOW'))

    def test_one_row_advice_on_a_single_symmetric_piece(self):
        g = starters.draft_sleeveless_top()
        front = g.pieces[0]
        scene = bpy.context.scene
        root = scene.designblender.garment = store.create(bpy.context, g)
        scene.designblender_mirror_sewing = False
        for hole, field in ((False, 'buttons'), (True, 'buttonholes')):
            tool = mock.Mock(buttonhole=hole, pointer=editing.to_table(front, (.07, .03)))
            button_tools.DESIGNBLENDER_OT_add_button.release(tool, bpy.context)
            self.assertEqual(len(getattr(store.load(root).pieces[0], field)), 2)
            self.assertIn('Edit Symmetrically', tool.report.call_args.args[1])
            panel = mock.Mock()
            with mock.patch.object(button_tools.seam_view, 'labels') as labels:
                button_tools.DESIGNBLENDER_PT_buttons.draw(panel, bpy.context)
            self.assertIn('Edit Symmetrically', labels.call_args.args[2])
            self.assertNotIn('Mirror Shape', labels.call_args.args[2])
        tool = mock.Mock(buttonhole=False, pointer=editing.to_table(front, (0, .03)))
        button_tools.DESIGNBLENDER_OT_add_button.release(tool, bpy.context)
        tool.report.assert_not_called()
        self.assertEqual(len(store.load(root).pieces[0].buttons), 3)

    def test_parts_of_one_color_share_a_replaced_material(self):
        piece = self.g.pieces[0]
        first = next(b for p in self.g.pieces for b in p.buttons)
        more = [buttons.add(self.g, piece.id, (x, -.04)) for x in (-.03, 0, .03)]
        store.save(self.root, self.g)
        obj = button_mesh.find(self.root)
        count = len(obj.data.materials)
        self.assertEqual([m.name.partition('.')[0] for m in obj.data.materials].count('Button'), 1)
        custom = bpy.data.materials.new('Brass')
        obj.data.materials[0] = custom
        buttons.set_parts(self.g, [more[0].id], color=(1, 0, 0))
        store.save(self.root, self.g)
        self.assertEqual(len(obj.data.materials), count + 3)
        self.assertIn(custom, list(obj.data.materials))
        # Deleting the button the material was kept under leaves it on the others.
        buttons.delete(self.g, [first.id])
        store.save(self.root, self.g)
        self.assertEqual(len(obj.data.materials), count + 3)
        self.assertIn(custom, list(obj.data.materials))

    def test_mesh_materials_follow_front_and_stay_separate(self):
        obj = button_mesh.find(self.root)
        self.assertTrue(obj.hide_select)
        self.assertEqual(obj.parent, self.root)
        self.assertGreater(len(obj.data.vertices), 1000)
        vertices = np.array([v.co[:] for v in obj.data.vertices])
        self.assertAlmostEqual(vertices[0, 0], .005, places=6)
        self.assertGreater(vertices[0, 2], .003)
        self.assertGreater(len(obj.data.materials), 2)
        custom = bpy.data.materials.new('User button')
        obj.data.materials[0] = custom
        surface_parts.refresh(self.root, self.g)
        self.assertIs(obj.data.materials[0], custom)
        data = obj.data
        shape_object.move(self.cloth, shape_object.read(self.cloth).positions + (0, 0, .1))
        bpy.context.view_layer.update()
        surface_parts._tick()
        self.assertIs(obj.data, data)
        np.testing.assert_allclose(np.array([v.co[:] for v in obj.data.vertices]), vertices+(0, 0, .1), atol=1e-6)
        self.assertNotIn(shape_object._REST, obj.data.attributes)

    def test_far_fastening_stays_on_own_cloth_and_target_orientation(self):
        shape = shape_object.read(self.cloth)
        own = shape.vertex_piece == shape.pieces.index(self.b.id)
        shape.positions[own] += (0, 0, .1)
        shape_object.move(self.cloth, shape.positions)
        bpy.context.view_layer.update()
        surface_parts.refresh(self.root)
        obj = button_mesh.find(self.root)
        self.assertAlmostEqual(obj.data.vertices[0].co.x, 0, places=6)
        self.assertLess(obj.data.vertices[0].co.z, .01)
        # Turn just the target: the fastened disk uses its front and its tangent.
        shape.positions[own] = np.column_stack((shape.rest[own, 0], np.full(own.sum(), .005), shape.rest[own, 1]))
        shape_object.move(self.cloth, shape.positions)
        bpy.context.view_layer.update()
        surface_parts.refresh(self.root)
        center = np.array(obj.data.vertices[0].co)
        self.assertAlmostEqual(center[0], .005, places=6)
        self.assertLess(center[1], .005)

    def test_finished_thickness_simulation_hiding_and_restore(self):
        obj = button_mesh.find(self.root)
        finished, _ = finished_mesh.create(self.root, self.g)
        modifier = finished_mesh._modifier(finished, 'SOLIDIFY')
        modifier.thickness = .006
        bpy.context.view_layer.update()
        surface_parts.refresh(self.root)
        self.assertGreater(obj.data.vertices[0].co.z, .006)
        with mock.patch.object(simulate, 'participates', return_value=True), mock.patch.object(buttons, 'hardware') as build:
            shape_object.move(self.cloth, shape_object.read(self.cloth).positions)
            surface_parts._tick()
            self.assertTrue(obj.hide_viewport and obj.hide_render)
            build.assert_not_called()
        surface_parts._tick()
        self.assertFalse(obj.hide_viewport)
        finished_mesh.show(self.root, True)
        surface_parts._tick()
        finished.hide_render = True
        surface_parts._tick()
        self.assertTrue(obj.hide_render)
        finished_mesh.show(self.root, False)
        surface_parts._tick()
        self.assertFalse(obj.hide_render)

    def test_three_kinds_read_surface_once_and_use_one_handler(self):
        stitches.add_stitch(self.g, [self.a.outline[0].id])
        seam = sewing.add_seam(self.g, [doc.Span(self.a.outline[1].id)], [doc.Span(self.b.outline[3].id, 1, 0)])
        sewing.set_zipper(self.g, [seam.id])
        with mock.patch.object(surface_parts, '_surface', wraps=surface_parts._surface) as surface:
            store.save(self.root, self.g)
            self.assertEqual(surface.call_count, 1)
        self.assertEqual(bpy.app.handlers.depsgraph_update_post.count(surface_parts._changed), 1)
        self.assertTrue(bpy.app.timers.is_registered(surface_parts._tick))
        with mock.patch.object(surface_parts, '_surface') as surface:
            surface_parts._restore()
            surface.assert_not_called()
        surface_parts._tick()
        self.assertNotIn(self.root.name, surface_parts._dirty)

    def test_plain_garment_does_no_surface_work(self):
        buttons.delete(self.g, [self.button.id, self.hole.id])
        store.save(self.root, self.g)
        self.assertIsNone(button_mesh.find(self.root))
        surface_parts._tick()
        self.assertFalse(bpy.app.timers.is_registered(surface_parts._tick))
        with mock.patch.object(surface_parts, '_surface') as surface:
            store.save(self.root, self.g)
            surface_parts.moved(self.root)
            surface.assert_not_called()

    def test_fields_multi_selection_exact_color_and_commands(self):
        other = buttons.add(self.g, self.a.id, (.04, .05))
        store.save(self.root, self.g)
        state.selection.clear(); state.selection.update((self.button.id, other.id))
        settings = bpy.context.scene.designblender_buttons
        settings.diameter = 18.1234
        settings.color = (.1, .2, .3)
        result = store.load(self.root)
        self.assertTrue(all(abs(b.diameter-.0181234) < 1e-9 for b in result.pieces[0].buttons))
        for field, value in (('diameter', 20.1234), ('x', 12.5), ('color', (.2, .4, .6))):
            fabric_panels._forget_field_edit()
            original = tuple(getattr(settings, field)) if field == 'color' else getattr(settings, field)
            before = self.root[store.PROPERTY]
            setattr(settings, field, value)
            setattr(settings, field, original)
            self.assertEqual(self.root[store.PROPERTY], before)
        state.selection.clear(); state.selection.update((self.button.id, self.hole.id))
        with self.context():
            self.assertEqual(bpy.ops.designblender.unfasten_buttons(), {'FINISHED'})
            self.assertEqual(bpy.ops.designblender.fasten_buttons(), {'FINISHED'})
            self.assertEqual(bpy.ops.designblender.delete(), {'FINISHED'})
        self.assertEqual(len(store.load(self.root).pieces[0].buttons), 1)
        self.assertFalse(store.load(self.root).pieces[1].buttonholes)

    def test_buttonhole_fields_restore_exact_values_and_color_precision(self):
        state.selection.clear(); state.selection.add(self.hole.id)
        settings = bpy.context.scene.designblender_buttons
        for field, value in (('x', 12.345), ('y', 8.765), ('length', 19.5678),
                             ('rotation', 37.1234), ('color', (.3, .4, .5))):
            fabric_panels._forget_field_edit()
            original = tuple(settings.color) if field == 'color' else getattr(settings, field)
            before = self.root[store.PROPERTY]
            setattr(settings, field, value)
            self.assertNotEqual(self.root[store.PROPERTY], before)
            setattr(settings, field, original)
            self.assertEqual(self.root[store.PROPERTY], before)
        g = store.load(self.root)
        g.pieces[1].buttonholes[0].color = (.123456789123, .234567891234, .345678912345)
        original = g.pieces[1].buttonholes[0].color
        store.save(self.root, g)
        displayed = tuple(settings.color)
        settings.color = (.8, .7, .6)
        fabric_panels._forget_field_edit()
        g = store.load(self.root); g.name = 'External edit'; store.save(self.root, g)
        settings.color = displayed
        self.assertEqual(store.load(self.root).pieces[1].buttonholes[0].color, original)
        self.assertEqual(store.load(self.root).name, 'External edit')

    def test_draw_selection_line_and_picking(self):
        plain = pattern_editor.build(self.g, set(), None)
        chosen = pattern_editor.build(self.g, {self.button.id}, None)
        self.assertGreater(len(chosen.lines), len(plain.lines))
        point = editing.to_table(self.a, self.button.position)
        self.assertEqual(edit_tools._pick(self.g, point, .001, 'BUTTON').id, self.button.id)
        self.assertEqual(edit_tools._pick(self.g, point, .001, 'SHAPE').id, self.button.id)

    def test_save_reload_duplicate_materials_and_old_file(self):
        name = self.root.name
        obj = button_mesh.find(self.root)
        custom = bpy.data.materials.new('Saved button')
        obj.data.materials[0] = custom
        surface_parts.refresh(self.root)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'buttons.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = bpy.data.objects[name]
        self.assertEqual(store.load(root), self.g)
        surface_parts._tick()
        original = button_mesh.find(root)
        self.assertEqual(original.data.materials[0].name, 'Saved button')
        duplicate = root.copy()
        bpy.context.collection.objects.link(duplicate)
        for child in root.children:
            other = child.copy()
            other.parent = duplicate
            bpy.context.collection.objects.link(other)
        surface_parts.refresh(duplicate)
        copied = button_mesh.find(duplicate)
        self.assertIsNot(copied.data, original.data)
        self.assertIsNot(copied.data.materials[0], original.data.materials[0])
        import json
        old = json.loads(root[store.PROPERTY]); old['schema_version'] = 6
        for p in old['garment']['pieces']:
            del p['buttons']; del p['buttonholes']
        root[store.PROPERTY] = json.dumps(old)
        surface_parts._restore(); surface_parts._tick()
        self.assertIsNone(button_mesh.find(root))

    def test_sansar_exports_only_one_light_button_even_when_the_preview_is_selected(self):
        from designblender.blender import sansar_export
        from sansar_file import Cloth
        obj = button_mesh.find(self.root)
        obj.hide_select = False
        obj.select_set(True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'buttons.glb')
            warnings = sansar_export.export(bpy.context, self.root, str(path))
            self.assertTrue(any(self.hole.id in w and 'buttonhole thread' in w for w in warnings))
            cloth = Cloth(path.read_bytes())
            self.assertEqual(len(cloth.doc['meshes']), 2)
            part, = cloth.extension['parts']
            self.assertEqual(part['name'], self.button.id)
            ids = part['anchor']['particles']
            self.assertTrue(set(ids) <= set(cloth.triangles[cloth.triangle_piece == 1].ravel()))
            np.testing.assert_allclose(part['anchor']['posWeights'] @ cloth.positions[ids], (-.005, 0, .003), atol=1e-7)
            seam, = cloth.extension['seams']
            self.assertEqual((seam['kind'], seam['id']), ('stitched', self.button.id))
            a, b = cloth.read(seam['pairs'])[0]
            self.assertNotEqual(a, b)
            self.assertIn(a, cloth.triangles[cloth.triangle_piece == 0])
            self.assertIn(b, cloth.triangles[cloth.triangle_piece == 1])
        self.assertTrue(obj.select_get())

    def test_applying_size_preserves_world_diameter(self):
        self.root.scale = (2, 2, 2)
        bpy.context.view_layer.update()
        shape_object.apply_size(self.root)
        obj = button_mesh.find(self.root)
        matrix = np.array(shape_object.world_matrix(obj))
        vertices = np.array([v.co[:] for v in obj.data.vertices[:1025]])
        world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        self.assertAlmostEqual(float(np.ptp(world[:, 0])), .015, places=6)
        self.assertEqual(store.load(self.root).pieces[0].buttons[0].diameter, .015)


if __name__ == '__main__':
    unittest.main()
