# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import (colorway_look, drape_record, fabric_look, finished_mesh, graphic_look,
    sansar_export, sansar_textures, shape_object, starter_tools, state, store)
from designblender.core import colorways as cw, document as d, editing, fabrics, graphics, meshing, sizes, starters
from designblender.export import sansar, sansar_v2_check
from core.test_colorways import garment


def fixture():
    g = garment()
    g.name = 'Colorway garment'
    g.seams[0].b = [d.Span(g.pieces[1].outline[3].id, 1, 0)]
    g.seams[1].b = [d.Span(g.pieces[1].outline[1].id, 1, 0)]
    g.particle_distance = .05
    g.fabrics[0].color = (.03, .16, .55)
    for index, p in enumerate(g.pieces):
        p.placement = d.Placement(location=(index * .7, 0, .7))
    sizes.from_percent(g, {'Large': 110})
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    image = bpy.data.images.new('Shared print', width=8, height=8)
    pixels = [(shade, shade, shade, 1) for y in range(8) for x in range(8)
              for shade in [1. if (x//2 + y//2) % 2 else .45]]
    image.pixels.foreach_set(np.array(pixels, np.float32).ravel())
    image.update()
    g.pieces[0].graphics[0].image = graphic_look.link_image(root, g, image)
    store.save(root, g)
    obj = shape_object.sync(root, g)
    mesh_shape = shape_object.read(obj)
    angle = mesh_shape.rest[:, 0] / .5 * np.pi
    angle = np.where(mesh_shape.vertex_piece == 0, angle - np.pi, angle)
    shape_object.move(obj, np.column_stack((.21 * np.cos(angle), .21 * np.sin(angle), .7 + mesh_shape.rest[:, 1])))
    mat = fabric_look.material(root, g.default_fabric)
    fabric_look.set_image(mat, image)
    fabric_look.set_width(mat, .21)
    fabric_look.node(mat, fabric_look.SURFACE).inputs['Roughness'].default_value = .23
    for name, color, visible in (('赤い', (.7, .08, .02), False), ('Winter / white', (.8, .9, .95), True)):
        cid = cw.add(g, name).id
        cw.switch(g, cid)
        for _, item in cw.color_items(g):
            item.color = color
        g.pieces[0].graphics[0].visible = visible
        store.save(root, g)
    return root, store.load(root), obj, image


class ColorwaysTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_all_parts_three_looks_two_sizes_save_reopen_duplicate_and_material_edit(self):
        root, g, obj, image = fixture()
        before = shape_object.read(obj).positions.copy()
        drape_record.restore(obj.data, {'look-test': 1})
        ids = [c.id for c in g.colorways]
        material_ids = [colorway_look.material(root, g.default_fabric, cid) for cid in ids]
        self.assertEqual(len(set(material_ids)), 3)
        self.assertEqual(len(root[graphic_look.IMAGES]), 1)
        for cid in ids + ids[::-1]:
            self.assertEqual(bpy.ops.designblender.colorway(action='SWITCH', colorway=cid), {'FINISHED'})
            np.testing.assert_array_equal(shape_object.read(obj).positions, before)
            self.assertEqual(drape_record.read(obj.data), {'look-test': 1})
            self.assertEqual(fabric_look.material(root, g.default_fabric), material_ids[ids.index(cid)])
        # Shader Editor changes survive repeated switches, including arbitrary nodes.
        mat = material_ids[0]
        mat.name = 'Hand material'
        value = mat.node_tree.nodes.new('ShaderNodeValue')
        value.outputs[0].default_value = .47
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'looks.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = state.root(bpy.context)
        g = store.load(root)
        self.assertEqual(len(root[colorway_look.MATERIALS]), 3)
        self.assertAlmostEqual(colorway_look.material(root, g.default_fabric, ids[0]).node_tree.nodes['Value'].outputs[0].default_value, .47)
        copy_root = root.copy()
        bpy.context.collection.objects.link(copy_root)
        child = shape_object.find(root).copy()
        child.data = child.data.copy()
        child.parent = copy_root
        bpy.context.collection.objects.link(child)
        original_mats = [colorway_look.material(root, g.default_fabric, cid) for cid in ids]
        changed = store.load(copy_root)
        changed.fabrics[0].color = (.12, .34, .56)
        store.save(copy_root, changed)
        for cid, original in zip(ids, original_mats):
            self.assertNotEqual(colorway_look.material(copy_root, g.default_fabric, cid), original)
        self.assertEqual(colorway_look.material(root, g.default_fabric, ids[0]).name, 'Hand material')
        np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, before)

    def test_images_pruning_deleted_material_and_shared_material_are_safe(self):
        root, g, obj, image = fixture()
        first, second, third = [c.id for c in g.colorways]
        cw.switch(g, second)
        store.save(root, g)
        state.selection.clear()
        state.selection.add(g.pieces[0].graphics[0].id)
        self.assertFalse(g.pieces[0].graphics[0].visible)
        self.assertEqual(bpy.context.scene.designblender_graphic.image, str(image.session_uid))
        self.assertEqual(sansar_textures.read(root, g, [g.pieces[0].id])[0][0].graphics, [])
        alternate = bpy.data.images.new('Alternate artwork', width=8, height=8)
        g.pieces[0].graphics[0].image = graphic_look.link_image(root, g, alternate)
        g.pieces[0].graphics[0].visible = True
        store.save(root, g)
        self.assertEqual(len(root[graphic_look.IMAGES]), 2)
        self.assertEqual(graphic_look.image_for_graphic(root, g.pieces[0].graphics[0]), alternate)
        self.assertEqual(graphic_look.image_for_graphic(root, cw.at_colorway(g, first).pieces[0].graphics[0]), image)
        self.assertIn(image, root[graphic_look.IMAGES].values())
        old = colorway_look.material(root, g.default_fabric, first)
        bpy.data.materials.remove(old)
        result, _ = finished_mesh.create(root, g, colorway=first)
        recovered = colorway_look.material(root, g.default_fabric, first)
        self.assertEqual(result.data.materials[0], recovered)
        self.assertNotEqual(recovered, fabric_look.material(root, g.default_fabric))
        cw.switch(g, first)
        store.save(root, g)
        self.assertIsNotNone(fabric_look.material(root, g.default_fabric))
        shared = colorway_look.material(root, g.default_fabric, third)
        obj.data.materials[0] = shared
        store.save(root, g)
        self.assertEqual(fabric_look.material(root, g.default_fabric), shared)
        g.fabrics[0].color = (.22, .44, .66)
        store.save(root, g)
        self.assertNotEqual(fabric_look.material(root, g.default_fabric), shared)
        self.assertEqual(colorway_look.material(root, g.default_fabric, third), shared)
        bpy.data.images.remove(image)
        view = cw.at_colorway(g, third)
        looks, warnings, _ = sansar_textures.read(root, view, [g.pieces[0].id])
        self.assertTrue(any('missing' in text for text in warnings))
        self.assertFalse(looks[0].graphics)

    def test_replaced_material_is_local_even_when_original_is_edited_first(self):
        root, g, obj, image = fixture()
        replacement = bpy.data.materials.new('Shared replacement')
        replacement.diffuse_color = (.4, .5, .6, 1)
        replacement['User property'] = 'Keep this'
        obj.data.materials[0] = replacement
        duplicate = root.copy()
        bpy.context.collection.objects.link(duplicate)
        child = obj.copy()
        child.data = obj.data.copy()
        child.parent = duplicate
        bpy.context.collection.objects.link(child)
        g.fabrics[0].color = (.15, .25, .35)
        store.save(root, g)
        changed = fabric_look.material(root, g.default_fabric)
        self.assertNotEqual(changed, replacement)
        self.assertEqual(changed['User property'], 'Keep this')
        self.assertEqual(child.data.materials[0], replacement)
        np.testing.assert_allclose(replacement.diffuse_color, (.4, .5, .6, 1))

    def test_append_purge_and_new_look_keep_complete_hand_edited_materials(self):
        root, g, obj, image = fixture()
        mat = fabric_look.material(root, g.default_fabric)
        surface = fabric_look.node(mat, fabric_look.SURFACE)
        surface.inputs['Base Color'].default_value = (.13, .27, .39, 1)
        mat.diffuse_color = (.6, .4, .2, 1)
        mat.node_tree.nodes.new('ShaderNodeValue').outputs[0].default_value = .19
        self.assertEqual(bpy.ops.designblender.colorway(action='ADD', name='Shader copy'), {'FINISHED'})
        g = store.load(root)
        copied = fabric_look.material(root, g.default_fabric)
        self.assertNotEqual(copied, mat)
        np.testing.assert_allclose(fabric_look.node(copied, fabric_look.SURFACE).inputs['Base Color'].default_value,
                                   (.13, .27, .39, 1))
        np.testing.assert_allclose(copied.diffuse_color, (.6, .4, .2, 1))
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'library.blend').resolve())
            bpy.data.libraries.write(path, {root})
            with bpy.data.libraries.load(path, link=False) as (source, target):
                target.objects = [root.name]
            appended = target.objects[0]
            bpy.context.collection.objects.link(appended)
            bpy.data.orphans_purge(do_recursive=True)
            for look in g.colorways:
                self.assertIsNotNone(colorway_look.material(appended, g.default_fabric, look.id))
            self.assertEqual(len(appended[graphic_look.IMAGES]), 1)
            current = colorway_look.material(appended, g.default_fabric)
            self.assertAlmostEqual(current.node_tree.nodes['Value'].outputs[0].default_value, .19)

    def test_finished_choice_and_export_failure_do_not_switch_or_move_the_source(self):
        root, g, obj, image = fixture()
        first, second, third = [c.id for c in g.colorways]
        result, _ = finished_mesh.create(root, g, colorway=first)
        self.assertEqual(result.data.materials[0], colorway_look.material(root, g.default_fabric, first))
        positions = shape_object.read(obj).positions.copy()
        bpy.context.view_layer.objects.active = obj
        root.select_set(True)
        selected = list(bpy.context.selected_objects)
        text = root[store.PROPERTY]
        counts = tuple(len(data) for data in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images))
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'color.glb'))
            sansar_export.export(bpy.context, root, path, texture_size=1024, colorway=second)
            sansar_v2_check.check(Path(path).read_bytes())
            paths = sansar_export.colorway_paths(g, path)
            self.assertEqual(len({p.name.casefold() for _, p in paths}), 3)
            calls = []
            original = sansar_export._write_atomic
            def fail_halfway(path, data, **options):
                calls.append(path)
                if len(calls) == 2:
                    raise sansar.ExportError('Test disk failure')
                original(path, data, **options)
            with patch.object(sansar_export, '_write_atomic', side_effect=fail_halfway):
                with self.assertRaisesRegex(sansar.ExportError, 'disk failure'):
                    sansar_export.export_colorways(bpy.context, root, path, 'ALL', texture_size=1024)
        self.assertEqual(root[store.PROPERTY], text)
        self.assertEqual(list(bpy.context.selected_objects), selected)
        self.assertEqual(bpy.context.view_layer.objects.active, obj)
        self.assertEqual(tuple(len(data) for data in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images)), counts)
        np.testing.assert_array_equal(shape_object.read(obj).positions, positions)
        g = store.load(root)
        cw.switch(g, second)
        store.save(root, g)
        self.assertEqual(result.data.materials[0], colorway_look.material(root, g.default_fabric, first))
        bpy.context.view_layer.update()
        self.assertFalse(finished_mesh.stale(root))
        result, _ = finished_mesh.create(root, g, colorway=third)
        self.assertEqual(result.data.materials[0], colorway_look.material(root, g.default_fabric, third))

    def test_all_colorways_checks_every_name_first_and_reports_only_written_paths(self):
        root, g, _, _ = fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'batch.glb')
            outputs = [p for _, p in sansar_export.colorway_paths(g, path)]
            outputs[-1].write_bytes(b'previous garment')
            with self.assertRaisesRegex(RuntimeError, 'already exists'):
                bpy.ops.designblender.export_sansar('EXEC_DEFAULT', filepath=str(path), colorway='ALL',
                                                  check_existing=True, texture_size='1024')
            self.assertEqual(list(path.parent.iterdir()), [outputs[-1]])
            self.assertEqual(outputs[-1].read_bytes(), b'previous garment')
            outputs[-1].unlink()
            messages = []
            operator = SimpleNamespace(filepath=str(path), facing='-Y', colorway='ALL', texture_size='1024',
                                       report=lambda level, text: messages.append(text))
            self.assertEqual(sansar_export.DESIGNBLENDER_OT_export_sansar.execute(operator, bpy.context),
                             {'FINISHED'})
            self.assertEqual(set(path.parent.iterdir()), set(outputs))
            self.assertFalse(any(str(path) in message for message in messages))
            for output in outputs:
                self.assertTrue(any(str(output) in message for message in messages))
                sansar_v2_check.check(output.read_bytes())
            with self.assertRaises(sansar.ExportError):
                sansar_export._write_atomic(str(outputs[0]), b'new garment', overwrite=False)
            sansar_v2_check.check(outputs[0].read_bytes())

    def test_export_choice_survives_reorder_and_long_unicode_names_stay_safe(self):
        root, g, obj, image = fixture()
        chosen = g.colorways[1].id
        root.designblender_finish.colorway = chosen
        bpy.context.scene.designblender_sansar.colorway = chosen
        cw.rename(g, chosen, '冬' * 80)
        cw.reorder(g, chosen, 0)
        store.save(root, g)
        self.assertEqual(root.designblender_finish.colorway, chosen)
        self.assertEqual(bpy.context.scene.designblender_sansar.colorway, chosen)
        paths = sansar_export.colorway_paths(g, '衣' * 80 + '.glb')
        self.assertTrue(all(len(path.name.encode('utf-8')) < 255 for _, path in paths))
        self.assertEqual(len({path.name.casefold() for _, path in paths}), 3)

    def test_use_in_all_and_saved_starter_preserve_shader_nodes_for_each_look(self):
        root, g, obj, image = fixture()
        cid = g.current_colorway
        active = fabric_look.material(root, g.default_fabric)
        active.node_tree.nodes.new('ShaderNodeValue').outputs[0].default_value = .63
        self.assertEqual(bpy.ops.designblender.colorway(action='ALL_FABRIC'), {'FINISHED'})
        g = store.load(root)
        mats = [colorway_look.material(root, g.default_fabric, c.id) for c in g.colorways]
        self.assertEqual(len(set(mats)), 3)
        self.assertTrue(all(abs(m.node_tree.nodes['Value'].outputs[0].default_value - .63) < 1e-6 for m in mats))
        with tempfile.TemporaryDirectory(dir='.') as folder:
            with patch.object(starter_tools, '_custom_starters_dir', Path(folder)):
                path = starter_tools.save_starter_file(root, 'Three looks')
                saved, meta, _ = starter_tools.load_starter_file(path)
                installed, missing = starter_tools._install_garment(bpy.context, saved, images_meta=meta)
                self.assertEqual(missing, [])
                loaded = store.load(installed)
                self.assertEqual(len(loaded.sizes), 2)
                self.assertEqual(len(loaded.colorways), 3)
                for look in loaded.colorways:
                    mat = colorway_look.material(installed, loaded.default_fabric, look.id)
                    self.assertAlmostEqual(mat.node_tree.nodes['Value'].outputs[0].default_value, .63)
                    self.assertIsNotNone(fabric_look.node(mat, fabric_look.TEXTURE).image)
                self.assertEqual(len(installed[graphic_look.IMAGES]), 1)

    def test_dense_drape_switch_is_bit_exact_and_measure_restart(self):
        g = d.new_garment('Dense drape')
        p = editing.add_rectangle(g, 'Cloth', (0, 0), (1.44, 1.44))
        p.pins.append(d.Pin(g.new_id('pin'), (0, .70), radius=.03))
        n = 144
        rest = np.array([(x * .01 - .715, y * .01 - .715) for y in range(n) for x in range(n)])
        faces = []
        for y in range(n - 1):
            for x in range(n - 1):
                a = y * n + x
                faces.extend(((a, a + 1, a + n + 1), (a, a + n + 1, a + n)))
        mesh = meshing.GarmentMesh([p.id], rest, np.zeros(n*n, int), np.array(faces), np.zeros(len(faces), int), [], {})
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        positions = np.column_stack((rest, np.ones(n*n)))
        data, _ = solver.cloth_input(g, mesh, positions, pin_matrix=np.eye(4))
        start = time.perf_counter()
        sim = solver.backend().start(data, [], -9.81, None)
        try:
            sim.step(1/60)
            restart = time.perf_counter() - start
            for _ in range(5):
                sim.step(1/60)
            positions = sim.positions()
        finally:
            sim.close()
        obj = shape_object.show(root, mesh, positions)
        before = shape_object.read(obj).positions.copy()
        coordinates = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.vertices.foreach_get('co', coordinates)
        stored_bytes = coordinates.tobytes()
        for name in ('Red', 'Blue'):
            colorway = cw.add(g, name)
            cw.switch(g, colorway.id)
            g.fabrics[0].color = (.8, .1, .1) if name == 'Red' else (.1, .1, .8)
            store.save(root, g)
        samples = []
        for colorway in g.colorways * 3:
            start = time.perf_counter()
            cw.switch(g, colorway.id)
            store.save(root, g)
            samples.append(time.perf_counter() - start)
            np.testing.assert_array_equal(shape_object.read(obj).positions, before)
            obj.data.vertices.foreach_get('co', coordinates)
            self.assertEqual(coordinates.tobytes(), stored_bytes)
        print(f'Colorways: {len(before)} draped vertices; switch median {np.median(samples)*1000:.2f} ms; solver restart plus first step {restart*1000:.2f} ms')
