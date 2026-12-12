# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bpy
import numpy as np

import designblender
from designblender.blender import (fabric_look, fabric_maps, finished_mesh, game_asset, graphic_look,
                                   pucker_look, pucker_tools, sansar_export, sansar_textures, shape_object,
                                   state, stitch_mesh, store, trim_mesh)
from designblender.core import colorways, document as d, editing, graphics, lines, puckering, stitches, trims
from designblender.export import sansar_glb
from blender.test_finished_mesh import flat_panels
from blender.test_game_asset import make, pixels


class PuckeringTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g, self.root, self.cloth = flat_panels(.04)
        self.mat = fabric_look.material(self.root, self.g.default_fabric)
        self.settings = bpy.context.scene.designblender_pucker
        state.selection.clear()
        state.selection.add(self.g.seams[0].id)

    def group(self):
        return fabric_look.node(self.mat, pucker_look.GROUP)

    def relief(self):
        return next(n.image for n in self.group().node_tree.nodes if n.type == 'TEX_IMAGE')

    def test_dirty_paint_survives_removal_and_cannot_be_reused(self):
        self.settings.enabled = True
        image = self.relief()
        name = image.name
        image.pixels[:4] = (1, 0, 0, 1)
        image.update()
        self.assertTrue(image.is_dirty)
        self.settings.enabled = False
        kept = bpy.data.images[name]
        self.assertTrue(kept.use_fake_user and kept.packed_file)
        self.assertNotIn(pucker_look._KEY, kept)
        self.settings.enabled = True
        self.assertNotEqual(self.relief(), kept)
        self.assertEqual(tuple(kept.pixels[:4]), (1, 0, 0, 1))

    def test_packed_paint_survives_reload_and_width_change(self):
        self.settings.enabled = True
        image = self.relief()
        name = image.name
        image.pixels[:4] = (1, 0, 0, 1)
        image.update()
        image.pack()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'paint.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.root = state.root(bpy.context)
            g = store.load(self.root)
            self.mat = fabric_look.material(self.root, g.default_fabric)
            for width in (.02, .018):
                puckering.set_puckering(g, [g.seams[0].id], width=width)
                store.save(self.root, g)
            self.assertNotEqual(self.relief().name, name)
            self.assertNotEqual(tuple(self.relief().pixels[:4]), (1, 0, 0, 1))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        self.assertEqual(tuple(bpy.data.images[name].pixels[:4]), (1, 0, 0, 1))

    def test_identical_garments_have_independent_paint_slots(self):
        self.settings.enabled = True
        first = self.relief()
        g, root, _ = flat_panels(.04)
        puckering.set_puckering(g, [g.seams[0].id])
        store.save(root, g)
        self.mat = fabric_look.material(root, g.default_fabric)
        second = self.relief()
        self.assertNotEqual(first, second)
        first.pixels[:4] = (1, 0, 0, 1)
        first.update()
        self.assertNotEqual(tuple(first.pixels[:4]), tuple(second.pixels[:4]))

    def test_material_edit_on_duplicate_keeps_its_own_wrinkles(self):
        self.settings.enabled = True
        first = self.relief()
        duplicate = self.root.copy()
        bpy.context.collection.objects.link(duplicate)
        child = self.cloth.copy()
        child.data = self.cloth.data.copy()
        child.parent = duplicate
        bpy.context.collection.objects.link(child)
        self.mat = fabric_look.ensure(duplicate, self.g.fabrics[0])
        self.assertNotEqual(self.relief(), first)
        np.testing.assert_array_equal(pixels(self.relief()), pixels(first))

    def test_print_and_grain_turn_the_shader_without_repacking(self):
        fabric_look.set_image(self.mat, bpy.data.images.new('Print', 8, 8))
        self.settings.enabled = True
        original = self.relief()
        state.selection.clear()
        state.selection.add(self.g.pieces[0].id)
        fields = bpy.context.scene.designblender_fabric
        with patch.object(puckering, 'relief', side_effect=AssertionError('rebuilt slopes')):
            fields.piece_print_angle = .23
            fields.piece_print_angle = .26
            fields.piece_grain = .1
            fields.piece_grain = .19
        self.assertEqual(original, self.relief())
        turn = next(n for n in self.group().node_tree.nodes if n.type == 'VECTOR_ROTATE')
        self.assertAlmostEqual(turn.inputs['Angle'].default_value, -.45, places=5)

    def test_custom_material_warns_without_allocating_images(self):
        material = bpy.data.materials.new('Custom')
        material.use_nodes = True
        self.cloth.material_slots[0].material = material
        edge = self.g.pieces[0].outline[0].id
        state.selection.clear()
        state.selection.add(edge)
        for width in (.01, .012, .014):
            puckering.set_puckering(self.g, [edge], width=width)
            store.save(self.root, self.g)
        self.assertEqual(fabric_look.material(self.root, self.g.default_fabric), material)
        self.assertFalse(any(im.get(pucker_look._KEY) for im in bpy.data.images))
        layout = Mock()
        pucker_tools.DESIGNBLENDER_PT_puckering.draw(SimpleNamespace(layout=layout), bpy.context)
        layout.label.assert_any_call(text='Use a Fabric Surface material')

    def test_piping_does_not_hold_a_garment_map(self):
        edge = self.g.pieces[0].outline[0].id
        puckering.set_puckering(self.g, [edge])
        store.save(self.root, self.g)
        self.assertIsNotNone(self.group())
        trims.add_trim(self.g, [edge])
        store.save(self.root, self.g)
        piping = trim_mesh.find(self.root)
        self.assertTrue(piping.data.materials)
        for mat in piping.data.materials:
            self.assertIsNone(fabric_look.node(mat, pucker_look.GROUP))
        puckering.set_puckering(self.g, [edge], False)
        store.save(self.root, self.g)
        self.assertFalse(any(im.get(pucker_look._KEY) for im in bpy.data.images))

    def test_disabled_seam_does_not_request_or_export_a_normal_map(self):
        self.g.seams[0].enabled = False
        puckering.set_puckering(self.g, [self.g.seams[0].id])
        store.save(self.root, self.g)
        shape_object.sync(self.root, self.g)
        self.assertFalse(sansar_textures.matters(self.root, self.g))
        self.assertIsNone(self.group())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'plain.glb')
            sansar_export.export(bpy.context, self.root, str(path), texture_size=1024)
            gltf, _ = sansar_glb.read_glb(path.read_bytes())
        self.assertTrue(all('normalTexture' not in mat for mat in gltf['materials']))

    def test_too_fine_for_one_crop_warns_in_material_and_export(self):
        piece = self.g.pieces[0]
        puckering.set_puckering(self.g, [piece.outline[0].id], width=.00001)
        store.save(self.root, self.g)
        self.assertIn('too fine', self.mat[pucker_look.WARNING])
        _, warnings, _ = sansar_textures.read(self.root, self.g, [piece.id])
        self.assertTrue(any('too fine' in message for message in warnings))

    def test_game_bake_keeps_artwork_on_forty_puckered_panels(self):
        g = d.new_garment('Emblem')
        g.particle_distance = .04
        for i in range(40):
            piece = editing.add_rectangle(g, 'Panel', (i * .065, 0), ((i + 1) * .065, .08))
            piece.placement = d.Placement(location=(.08 * (i % 8), .10 * (i // 8), 0))
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        shape_object.sync(root, g)
        mat = fabric_look.material(root, g.default_fabric)
        image = bpy.data.images.new('Logo', 8, 8, alpha=True)
        image.pixels.foreach_set(np.tile([1., 0., 0., 1.], 64).astype(np.float32))
        image.update()
        image.pack()
        graphics.add_graphic(g, g.pieces[-1].id, graphic_look.link_image(root, g, image))
        store.save(root, g)
        root.designblender_finish.density = 0
        root.designblender_finish.thickness = False
        finished_mesh.create(root, g)
        puckering.set_puckering(g, [p.outline[0].id for p in g.pieces])
        store.save(root, g)
        self.assertTrue(fabric_look.node(mat, graphic_look.GROUP))
        folds = fabric_look.node(mat, pucker_look.GROUP)
        self.assertEqual(len({n.image for n in folds.node_tree.nodes if n.type == 'TEX_IMAGE'}), 1)
        level = make(root, targets=(1000,), size=256)[0]
        nodes = level.data.materials[0].node_tree.nodes
        maps = {n.label: pixels(n.image) for n in nodes if n.type == 'TEX_IMAGE' and n.image}
        rgb = maps['BaseColor']
        self.assertGreater(np.count_nonzero((rgb[..., 0] > .8) & (rgb[..., 1] < .15)), 50)
        self.assertGreater(np.ptp(maps['Normal'][..., :2]), .05)
        with patch.object(graphic_look, 'MAX_IMAGES', 1):
            fabric_look.refresh(root, g)
            self.assertTrue(fabric_look.node(mat, graphic_look.GROUP))
            self.assertIsNone(fabric_look.node(mat, pucker_look.GROUP))
            self.assertIn('Too many images', mat[pucker_look.WARNING])

    def test_fields_on_seam_and_internal_line_reload_and_remove(self):
        self.assertIsNone(self.group())
        self.assertFalse(self.settings.enabled)
        self.settings.enabled = True
        self.settings.width = 24.
        self.settings.density = 10.
        self.settings.variation = .6
        self.settings.strength = .63
        before = self.root[store.PROPERTY]
        self.settings.strength = .9
        self.settings.strength = .63
        self.assertEqual(before, self.root[store.PROPERTY])
        g = store.load(self.root)
        settings = g.seams[0].pucker
        np.testing.assert_allclose([settings.width, settings.density, settings.variation, settings.strength],
                                   [.024, 100., .6, .63])
        self.assertTrue(self.relief().packed_file)
        original = pixels(self.relief())
        with patch.object(puckering, 'relief', side_effect=AssertionError('unchanged')):
            fabric_look.refresh(self.root, g)
            self.assertAlmostEqual(self.settings.width, 24.)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'cloth.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        self.root = state.root(bpy.context)
        self.mat = fabric_look.material(self.root, g.default_fabric)
        np.testing.assert_array_equal(pixels(self.relief()), original)
        g = store.load(self.root)
        puckering.set_puckering(g, [g.seams[0].id], False)
        lid = lines.add_line(g, g.pieces[0].id, [(.04, .04), (.17, .22)])
        store.save(self.root, g)
        self.assertIsNone(self.group())
        self.assertFalse(any(i.get(pucker_look._KEY) for i in bpy.data.images))
        state.selection.clear()
        state.selection.add(lid)
        bpy.context.scene.designblender_pucker.enabled = True
        self.assertIsNotNone(store.load(self.root).pieces[0].lines[0].edges[0].pucker)

    def test_finished_and_live_materials_keep_thread_fabric_normal_and_lining(self):
        stitches.add_stitch(self.g, [self.g.pieces[0].outline[1].id])
        colorways.add(self.g, 'Evening')
        store.save(self.root, self.g)
        finish, _ = finished_mesh.create(self.root, self.g, colorway=self.g.colorways[1].id)
        before = [(obj.data, shape_object.local_positions(obj)) for obj in (self.cloth, finish)]
        normal = bpy.data.images.new('Linen', 8, 8, is_data=True)
        fabric_maps.set_image(self.mat, 'normal', normal)
        self.settings.enabled = True
        self.assertIsNotNone(stitch_mesh.find(self.root))
        self.assertFalse(finished_mesh.stale(self.root))
        for obj, (data, positions) in zip((self.cloth, finish), before):
            self.assertEqual(data, obj.data)
            np.testing.assert_array_equal(positions, shape_object.local_positions(obj))
            self.assertIsNotNone(fabric_look.node(obj.data.materials[0], pucker_look.GROUP))
        self.assertEqual(self.group().inputs[0].links[0].from_node, fabric_maps.strength(self.mat, 'normal').node)
        fabric_maps.set_back(self.mat, True)
        fabric_maps.set_image(self.mat, 'back_normal', normal)
        fabric_maps.set_image(self.mat, 'normal', None)
        self.assertEqual(self.group().inputs[0].links[0].from_node.type, 'MIX')
        fabric_maps.set_image(self.mat, 'normal', normal)
        fabric_maps.set_back(self.mat, False)
        self.settings.enabled = False
        self.assertIsNone(self.group())
        target = fabric_look.node(self.mat, fabric_look.SURFACE).inputs['Normal']
        self.assertEqual(target.links[0].from_node, fabric_maps.strength(self.mat, 'normal').node)

    def test_relief_moves_with_piece_to_another_fabric(self):
        a = self.g.pieces[0]
        puckering.set_puckering(self.g, [a.outline[0].id])
        store.save(self.root, self.g)
        image = self.relief()
        a.fabric = self.g.pieces[1].fabric
        store.save(self.root, self.g)
        self.assertIsNone(self.group())
        self.mat = fabric_look.material(self.root, a.fabric)
        self.assertEqual(self.relief(), image)
        self.assertEqual(image.users, 1)

    def test_game_normal_contains_puckers_and_changes_make_only_the_bake_stale(self):
        self.root.designblender_finish.density = 0
        self.root.designblender_finish.thickness = False
        finished_mesh.create(self.root, self.g)
        self.settings.enabled = True
        self.settings.strength = .95
        level = make(self.root, targets=(600,), size=256)[0]
        image = next(n.image for n in level.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE' and n.label == 'Normal')
        values = pixels(image)[:, :, :2]
        self.assertGreater(np.count_nonzero(abs(values - .5) > .04), 100)
        self.assertFalse(game_asset.stale(self.root))
        self.settings.variation = .35
        self.assertTrue(game_asset.stale(self.root))
        self.assertFalse(finished_mesh.stale(self.root))

    def test_sansar_pucker_on_second_piece_of_shared_fabric(self):
        self.g.pieces[1].fabric = None
        puckering.set_puckering(self.g, [self.g.pieces[1].outline[1].id])
        store.save(self.root, self.g)
        self.assertTrue(sansar_textures.matters(self.root, self.g))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'sewn.glb')
            sansar_export.export(bpy.context, self.root, str(path), texture_size=1024)
            gltf, binary = sansar_glb.read_glb(path.read_bytes())
            self.assertEqual(len(gltf['materials']), 1)
            self.assertIn('normalTexture', gltf['materials'][0])
            self.assertIn('TANGENT', gltf['meshes'][0]['primitives'][0]['attributes'])
            data = sansar_glb.buffer_view_bytes(gltf, binary, gltf['images'][1]['bufferView'])
            png = Path(folder, 'normal.png')
            png.write_bytes(data)
            normal = pixels(bpy.data.images.load(str(png)))
            self.assertGreater(np.ptp(normal[..., :2]), .15)
