# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import (
    fabric_library, fabric_look, fabric_maps as maps, fabric_panels, fabric_solid, fabric_swatch, finished_mesh,
    game_asset, game_job, graphic_look, graphic_tools, sansar_export, sansar_textures, shape_object, state, store, trim_mesh,
)
from designblender.core import fabrics, graphics, stitches, trims
from designblender.export import sansar_glb, texture_bake
from blender.test_finished_mesh import flat_panels
from blender.test_game_asset import make, pixels


class FabricMapsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g, self.root, self.cloth = flat_panels(.04)
        self.settings = bpy.context.scene.designblender_fabric
        self.mat = fabric_look.material(self.root, self.g.default_fabric)
        self.ops = bpy.ops.designblender

    def image(self, color=(.8, .5, .9), data=True):
        image = bpy.data.images.new('Scan', 8, 4, alpha=True, is_data=data)
        image.pixels.foreach_set(np.tile((*color, 1), 32).astype(np.float32))
        image.update()
        return image

    def reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'fabric.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        self.root = state.root(bpy.context)
        self.mat = fabric_look.material(self.root, self.g.default_fabric)

    def test_painted_print_copied_to_opacity_keeps_its_pixels_on_reload(self):
        image = self.image((.83, .7, .5), data=False)
        self.settings.fabric_texture = self.settings.fabric_opacity_image = str(image.session_uid)
        before = pixels(image)
        image.pack()
        bpy.ops.file.pack_all()
        self.reopen()
        for key, space in (('texture', 'sRGB'), ('opacity', 'Non-Color')):
            saved = maps.image(self.mat, key)
            self.assertTrue(saved.packed_file)
            self.assertEqual(saved.colorspace_settings.name, space)
            np.testing.assert_array_equal(pixels(saved), before)

    def test_graphic_opened_after_opacity_uses_the_color_version(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'logo.png')
            path.write_bytes(texture_bake.png(np.full((4, 4, 3), 128, np.uint8)))
            self.ops.open_fabric_texture(slot='opacity', filepath=str(path))
            mask = maps.image(self.mat, 'opacity')
            state.selection.clear()
            state.selection.add(self.g.pieces[0].id)
            command = SimpleNamespace(existing=False, replace=False, filepath=str(path))
            with patch.object(graphic_tools.pattern_editor, 'activate_tool'):
                self.assertEqual(graphic_tools.DESIGNBLENDER_OT_add_graphic.execute(command, bpy.context), {'FINISHED'})
            art = graphic_look.image_for_graphic(self.root, store.load(self.root).pieces[0].graphics[0])
            self.assertNotEqual(art, mask)
            self.assertEqual(art, fabric_look.open_image(str(path)))
            self.assertTrue(mask.colorspace_settings.is_data)
            color = sansar_textures.read_image(art, True).levels[0][0, 0, 0]
            self.assertAlmostEqual(color, texture_bake.to_linear(128 / 255), places=5)

    def test_reopening_a_deleted_image_node_reconnects_its_original_strength(self):
        nodes = self.mat.node_tree.nodes
        for slot, socket in (('opacity', 'Alpha'), ('roughness', 'Roughness'), ('normal', 'Normal')):
            maps.set_image(self.mat, slot, self.image())
            control = maps.strength(self.mat, slot)
            control.default_value = .35
            nodes.remove(nodes[maps._name(slot)])
            self.assertTrue(maps.missing(self.mat, slot))
            replacement = self.image()
            maps.set_image(self.mat, slot, replacement)
            self.assertFalse(maps.missing(self.mat, slot))
            target = nodes[fabric_look.SURFACE].inputs[socket].links[0].from_node
            self.assertEqual(target, control.node)
            self.assertAlmostEqual(maps.strength(self.mat, slot).default_value, .35)
            if slot == 'normal':
                source = target.inputs['Color']
            else:
                source = target.inputs[3].links[0].from_node.inputs[0]
            self.assertEqual(source.links[0].from_node.image, replacement)

    def test_solid_and_disabled_back_leave_all_visible_artwork_in_the_shader(self):
        with patch.object(graphic_look, 'MAX_IMAGES', 4):
            for _ in range(3):
                key = graphic_look.link_image(self.root, self.g, self.image())
                graphics.add_graphic(self.g, self.g.pieces[0].id, key)
            store.save(self.root, self.g)

            def visible():
                group = self.mat.node_tree.nodes[graphic_look.GROUP]
                return sum(n.type == 'TEX_IMAGE' for n in group.node_tree.nodes)

            self.settings.fabric_opacity_image = str(self.image().session_uid)
            self.ops.solid_cutouts()
            store.save(self.root, self.g)
            self.assertEqual(visible(), 3)
            self.settings.fabric_different_back = True
            self.settings.fabric_back_normal_image = str(self.image().session_uid)
            self.assertEqual(visible(), 2)
            self.settings.fabric_different_back = False
            store.save(self.root, self.g)
            self.assertEqual(visible(), 3)
            self.assertIsNotNone(maps.image(self.mat, 'back_normal'))

    def test_optional_channels_share_one_frame_and_leave_artwork_in_place(self):
        self.assertFalse(maps.different_back(self.mat))
        nodes = self.mat.node_tree.nodes
        self.assertFalse(any(node.type == 'NEW_GEOMETRY' for node in nodes))
        image = self.image(data=False)
        key = graphic_look.link_image(self.root, self.g, image)
        graphics.add_graphic(self.g, self.g.pieces[0].id, key)
        store.save(self.root, self.g)
        text = self.root[store.PROPERTY]
        self.settings.fabric_normal_image = str(image.session_uid)
        normal = maps.image(self.mat, 'normal')
        self.assertEqual(normal.colorspace_settings.name, 'Non-Color')
        self.assertEqual(image.colorspace_settings.name, 'sRGB')
        np.testing.assert_allclose(pixels(normal), pixels(image))
        self.settings.fabric_different_back = True
        for slot in maps.SLOTS:
            maps.set_image(self.mat, slot, image)
            tex = next(n for n in nodes if n.name == maps._name(slot))
            self.assertEqual(tex.inputs['Vector'].links[0].from_node, nodes[fabric_look.MAPPING])
            self.assertEqual(tex.extension, 'REPEAT')
            if slot.endswith('normal'):
                self.assertEqual(maps.strength(self.mat, slot).node.uv_map, 'Pattern')
        self.settings.fabric_back_roughness = .62
        self.settings.fabric_back_roughness_strength = .34
        self.assertAlmostEqual(maps.strength(self.mat, 'back_roughness').default_value, .34)
        self.assertAlmostEqual(maps.back_roughness(self.mat).default_value, .62)
        self.settings.fabric_texture_width = 200
        np.testing.assert_allclose(fabric_look.mapping(self.mat), np.diag((5, 10, 1)))
        self.settings.fabric_back_color = (.1, .4, .3)
        self.settings.fabric_different_back = False
        self.assertFalse(any(node.type == 'NEW_GEOMETRY' for node in nodes))
        artwork = nodes[graphic_look.GROUP]
        self.assertEqual(artwork.inputs[0].links[0].from_node, nodes[fabric_look.TINT])
        self.settings.fabric_different_back = True
        np.testing.assert_allclose(self.settings.fabric_back_color, (.1, .4, .3))
        for slot in reversed(maps.SLOTS):
            self.assertEqual(self.ops.clear_fabric_texture(slot=slot), {'FINISHED'})
            self.assertIsNone(maps.image(self.mat, slot))
        self.settings.fabric_different_back = False
        surface = nodes[fabric_look.SURFACE]
        for name in ('Normal', 'Roughness', 'Alpha'):
            self.assertFalse(surface.inputs[name].is_linked)
        self.assertEqual(self.root[store.PROPERTY], text)

    def test_colorway_copy_switch_use_in_all_and_reload(self):
        self.settings.fabric_different_back = True
        self.settings.fabric_back_roughness = .27
        image = self.image()
        image.pack()
        maps.set_image(self.mat, 'back_normal', image)
        self.ops.colorway(action='ADD', name='Lined')
        other = store.load(self.root).current_colorway
        self.settings.fabric_back_normal_strength = .31
        self.settings.fabric_back_roughness = .47
        self.ops.colorway(action='SWITCH', colorway=self.g.current_colorway)
        self.assertAlmostEqual(self.settings.fabric_back_normal_strength, 1)
        self.assertAlmostEqual(self.settings.fabric_back_roughness, .27)
        self.ops.colorway(action='ALL_FABRIC')
        self.ops.colorway(action='SWITCH', colorway=other)
        self.assertAlmostEqual(self.settings.fabric_back_normal_strength, 1)
        self.assertAlmostEqual(self.settings.fabric_back_roughness, .27)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'looks.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = state.root(bpy.context)
        mat = fabric_look.material(root, self.g.default_fabric)
        self.assertTrue(maps.different_back(mat))
        self.assertTrue(maps.image(mat, 'back_normal').packed_file)

    def test_library_carries_both_sides_and_data_without_changing_the_print(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(fabric_library, '_custom_folder', folder), \
                patch.object(fabric_swatch, 'render', lambda f, m, path: path.write_bytes(b'preview')):
            source = Path(folder, 'swatch.png')
            source.write_bytes(texture_bake.png(np.full((6, 8, 3), 108, np.uint8)))
            self.settings.fabric_different_back = True
            for slot in maps.SLOTS:
                self.assertEqual(self.ops.open_fabric_texture(filepath=str(source), slot=slot), {'FINISHED'})
            self.settings.fabric_back_opacity_strength = .65
            saved, warnings = fabric_library.save(self.root, self.g, self.g.fabrics[0], 'Velvet')
            self.assertEqual(warnings, [])
            source.unlink()
            _, _, mat, warnings = fabric_library.load(saved)
            self.assertEqual(warnings, [])
            self.assertTrue(maps.different_back(mat))
            self.assertAlmostEqual(maps.strength(mat, 'back_opacity').default_value, .65)
            for slot in maps.SLOTS:
                image = maps.image(mat, slot)
                self.assertTrue(image.packed_file)
                self.assertEqual(image.colorspace_settings.is_data, not slot.endswith('texture'))
                self.assertAlmostEqual(image.pixels[0], 108 / 255, delta=.005)
            self.assertEqual(self.ops.open_fabric_texture(filepath=str(source), slot='roughness'), {'CANCELLED'})

    def test_solid_preview_uses_print_uv_without_changing_pattern(self):
        opacity = self.image()
        values = pixels(opacity)
        values[:, :4, :3] = 0
        opacity.pixels.foreach_set(values.ravel())
        opacity.update()
        maps.set_image(self.mat, 'opacity', opacity)
        self.settings.fabric_texture_width = 200
        mesh = self.cloth.data
        before = np.array([p.vector[:] for p in mesh.uv_layers['Pattern'].uv])
        fabric_solid.refresh(self.root, True)
        self.assertEqual(mesh.uv_layers.active.name, fabric_solid._UV)
        preview = self.mat.node_tree.nodes.active.image
        np.testing.assert_array_equal(pixels(preview)[0, :, 3], [0] * 4 + [1] * 4)
        np.testing.assert_array_equal(before, [p.vector[:] for p in mesh.uv_layers['Pattern'].uv])
        self.g.pieces[0].print_angle = .7
        store.save(self.root, self.g)
        own = [i for face in mesh.polygons if face.material_index == 0 for i in face.loop_indices]
        uv = np.array([p.vector[:] for p in mesh.uv_layers['Pattern'].uv])
        solid = np.array([p.vector[:] for p in mesh.uv_layers.active.uv])
        np.testing.assert_allclose(solid[own], uv[own] * (5, 10), atol=1e-6)
        finished, _ = finished_mesh.create(self.root, self.g)
        self.assertEqual(finished.data.uv_layers.active.name, fabric_solid._UV)
        self.ops.clear_fabric_texture(slot='opacity')
        self.assertEqual(mesh.uv_layers.active.name, 'Pattern')
        self.assertEqual(finished.data.uv_layers.active.name, 'Pattern')

    def test_solid_preview_leaves_texture_paint_on_the_source(self):
        bpy.context.view_layer.objects.active = self.cloth
        self.cloth.select_set(True)
        mask = self.image()
        maps.set_image(self.mat, 'opacity', mask)
        for key, image in (('opacity', mask), ('texture', self.image(data=False))):
            maps.set_image(self.mat, key, image)
            self.assertEqual(self.ops.solid_cutouts(), {'FINISHED'})
            bpy.ops.object.mode_set(mode='TEXTURE_PAINT')
            try:
                bpy.context.view_layer.update()
                target = self.mat.texture_paint_images[self.mat.paint_active_slot]
                self.assertEqual(target, image)
                target.pixels[0] = .95
                target.update()
            finally:
                bpy.ops.object.mode_set(mode='OBJECT')
            self.ops.solid_cutouts()
            self.assertAlmostEqual(maps.image(self.mat, key).pixels[0], .95, delta=.005)

    def test_paint_on_the_swatch_itself_survives_reopen_and_refresh(self):
        image = self.image()
        image.pack()
        maps.set_image(self.mat, 'opacity', image)
        self.ops.solid_cutouts()
        swatch = self.mat.node_tree.nodes.active.image
        swatch.pixels[0] = .95
        swatch.update()
        swatch.pack()
        name = swatch.name
        self.reopen()
        self.assertAlmostEqual(self.mat.node_tree.nodes[fabric_solid._NODE].image.pixels[0], .95, delta=.005)
        self.ops.solid_cutouts()
        self.reopen()
        saved = bpy.data.images[name]
        self.assertFalse(saved.get(fabric_solid._PREVIEW))
        self.assertAlmostEqual(saved.pixels[0], .95, delta=.005)

    def test_opacity_drag_defers_pixel_work_until_preview(self):
        maps.set_image(self.mat, 'opacity', self.image((.1,) * 3))
        self.ops.solid_cutouts()
        preview = self.mat.node_tree.nodes.active.image
        self.assertEqual(preview.pixels[3], 0)
        with patch.object(sansar_textures, 'read_image', wraps=sansar_textures.read_image) as read:
            for value in (.9, .8, .2):
                self.settings.fabric_opacity_strength = value
            read.assert_not_called()
            self.assertEqual(preview, self.mat.node_tree.nodes.active.image)
        self.ops.solid_cutouts()
        self.assertEqual(self.mat.node_tree.nodes.active.image.pixels[3], 1)

    def test_solid_preview_skips_a_customized_shader_during_edits(self):
        maps.set_image(self.mat, 'opacity', self.image())
        self.ops.solid_cutouts()
        nodes = self.mat.node_tree.nodes
        nodes.remove(nodes[fabric_look.TINT])
        self.g.pieces[0].name = 'Folded cuff'
        store.save(self.root, self.g)
        self.assertEqual(store.load(self.root).pieces[0].name, 'Folded cuff')
        self.assertNotIn(fabric_look.TINT, nodes)

    def test_full_finish_uv_slots_cancel_preview_before_changing_cloth(self):
        maps.set_image(self.mat, 'opacity', self.image())
        finish, _ = finished_mesh.create(self.root, self.g)
        layers = finish.data.uv_layers
        for _ in range(8 - len(layers)):
            layers.new(name='Hand UV')
        self.assertEqual(self.ops.solid_cutouts(), {'CANCELLED'})
        self.assertNotIn(fabric_solid._UV, self.cloth.data.uv_layers)
        self.assertNotIn(fabric_solid._NODE, self.mat.node_tree.nodes)
        self.g.pieces[0].print_angle = .9
        store.save(self.root, self.g)
        self.assertAlmostEqual(store.load(self.root).pieces[0].print_angle, .9)

    def test_game_bake_reuses_last_preview_uv_slot_on_its_copy_only(self):
        maps.set_image(self.mat, 'opacity', self.image())
        self.root.designblender_finish.density = 0
        finish, _ = finished_mesh.create(self.root, self.g)
        layers = finish.data.uv_layers
        for _ in range(7 - len(layers)):
            layers.new(name='Hand UV')
        self.assertEqual(self.ops.solid_cutouts(), {'FINISHED'})
        self.assertEqual(len(layers), 8)
        self.assertEqual(len(make(self.root, targets=(400,))), 1)
        self.assertEqual(len(layers), 8)
        self.assertEqual(layers.active.name, fabric_solid._UV)

    def test_trim_uses_the_visible_colorway_and_its_surface_maps(self):
        trims.add_trim(self.g, [self.g.pieces[0].outline[0].id], kind='binding')
        store.save(self.root, self.g)
        trim_mesh.refresh(self.root)
        self.settings.fabric_roughness = .35
        self.settings.fabric_different_back = True
        self.settings.fabric_back_color = (.2, .3, .4)
        image = self.image()
        self.settings.fabric_normal_image = str(image.session_uid)
        self.settings.fabric_normal_strength = .61
        self.ops.colorway(action='ADD', name='Plain')
        self.ops.clear_fabric_texture(slot='normal')
        self.settings.fabric_different_back = False
        garment = store.load(self.root)
        finished_mesh.create(self.root, garment, colorway=self.g.current_colorway)
        trim_mesh.refresh(self.root)
        mat = trim_mesh.find(self.root).data.materials[0]
        self.assertEqual(maps.image(mat, 'normal'), image)
        self.assertAlmostEqual(maps.strength(mat, 'normal').default_value, .61)
        self.assertAlmostEqual(fabric_look.node(mat, fabric_look.SURFACE).inputs['Roughness'].default_value, .35)
        np.testing.assert_allclose(maps.back_color(mat).default_value[:3], (.2, .3, .4))
        finished_mesh.show(self.root, False)
        trim_mesh.refresh(self.root)
        self.assertIsNone(maps.image(mat, 'normal'))
        self.assertFalse(maps.different_back(mat))

    def test_metallic_reaches_the_trim_and_marks_the_game_asset_old(self):
        trims.add_trim(self.g, [self.g.pieces[0].outline[0].id], kind='binding')
        store.save(self.root, self.g)
        trim_mesh.refresh(self.root)
        mat = trim_mesh.find(self.root).data.materials[0]
        plain = maps.signature(self.mat)
        # Files from before this setting have no note of the copied value.
        # Their fabric may have turned metallic after the trim was made.
        del mat[trim_mesh._METALLIC], mat[trim_mesh._ROUGHNESS]
        fabric_look.set_metallic(self.mat, .3)
        fabric_look.set_roughness(self.mat, .45)
        self.assertEqual(trim_mesh.edited(self.root), {})
        trim_mesh.refresh(self.root)
        self.assertAlmostEqual(fabric_look.metallic(mat), .3)
        self.assertAlmostEqual(fabric_look.roughness(mat), .45)
        self.settings.fabric_roughness = .8
        self.assertAlmostEqual(fabric_look.roughness(mat), .8)
        del mat[trim_mesh._METALLIC]
        self.settings.fabric_metallic = .45
        self.assertAlmostEqual(fabric_look.metallic(mat), .45)
        self.assertNotEqual(maps.signature(self.mat)[2:], plain[2:])
        self.settings.fabric_metallic = 0
        self.assertEqual(fabric_look.metallic(mat), 0)
        self.assertEqual(maps.signature(self.mat)[2:], plain[2:])

    def test_a_trim_made_metal_by_hand_keeps_its_value(self):
        trims.add_trim(self.g, [self.g.pieces[0].outline[0].id], kind='piping')
        store.save(self.root, self.g)
        trim_mesh.refresh(self.root)
        mat = trim_mesh.find(self.root).data.materials[0]
        fabric_look.set_metallic(self.mat, .6)
        fabric_look.set_metallic(mat, .9)
        for older in (True, False):
            with self.subTest(older=older):
                if older:
                    del mat[trim_mesh._METALLIC]
                self.assertEqual(list(trim_mesh.edited(self.root).values()), [(mat, [False, True])])
                trim_mesh.refresh(self.root)
                self.assertAlmostEqual(fabric_look.metallic(mat), .9)
                # A drag passes through other values, even its own, and Esc returns to the first.
                for value in (.3, .9, .4, .6):
                    self.settings.fabric_metallic = value
                    self.assertAlmostEqual(fabric_look.metallic(mat), .9)
                self.assertAlmostEqual(fabric_look.metallic(self.mat), .6)

    def test_a_trim_polished_by_hand_keeps_its_roughness(self):
        trims.add_trim(self.g, [self.g.pieces[0].outline[0].id], kind='piping')
        store.save(self.root, self.g)
        trim_mesh.refresh(self.root)
        mat = trim_mesh.find(self.root).data.materials[0]
        self.assertEqual(trim_mesh.edited(self.root), {})
        fabric_look.set_roughness(mat, .2)
        self.assertEqual(list(trim_mesh.edited(self.root).values()), [(mat, [True, False])])
        trim_mesh.refresh(self.root)
        self.assertAlmostEqual(fabric_look.roughness(mat), .2)
        for value in (.5, .2, .6):
            self.settings.fabric_roughness = self.settings.fabric_metallic = value
            self.assertAlmostEqual(fabric_look.roughness(mat), .2)
            self.assertAlmostEqual(fabric_look.metallic(mat), value)  # still the fabric's

    def test_sansar_clips_only_the_masked_fabric(self):
        self.settings.fabric_different_back = True
        for slot in maps.CHANNELS:
            maps.set_image(self.mat, slot, self.image())
        self.assertTrue(sansar_textures.matters(self.root, self.g))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'garment.glb')
            warnings = sansar_export.export(bpy.context, self.root, str(path), texture_size=1024)
            self.assertTrue(any('front fabric' in item for item in warnings))
            gltf, binary = sansar_glb.read_glb(path.read_bytes())
            self.assertEqual(len(gltf['images']), 3)
            self.assertIn('TANGENT', gltf['meshes'][0]['primitives'][0]['attributes'])
            masked, plain = gltf['materials']
            self.assertEqual(masked['alphaMode'], 'MASK')
            self.assertEqual(plain['alphaMode'], 'OPAQUE')
            self.assertIn('normalTexture', masked)
            self.assertNotIn('normalTexture', plain)
            self.assertIn('metallicRoughnessTexture', masked['pbrMetallicRoughness'])
            self.assertNotIn('metallicRoughnessTexture', plain['pbrMetallicRoughness'])
            data = sansar_glb.buffer_view_bytes(gltf, binary, gltf['images'][0]['bufferView'])
            self.assertEqual(data[25], 6)

    def test_background_bake_skips_orphan_left_by_converting_a_painted_map(self):
        painted = self.image(data=False)
        self.settings.fabric_normal_image = str(painted.session_uid)
        self.assertEqual(painted.users, 0)
        self.assertTrue(painted.is_dirty)
        self.root.designblender_finish.density = 0
        finished_mesh.create(self.root, self.g)
        settings = self.root.designblender_game
        settings.size, settings.levels, settings.occlusion = '1024', 1, False
        job = game_job.Job(self.root)
        try:
            self.assertEqual(job.process.wait(), 0, job.error())
            job.adopt(self.root)
            self.assertFalse(game_asset.stale(self.root))
        finally:
            job.close()

    def test_bake_checks_face_assignments_including_object_overrides(self):
        maps.set_image(self.mat, 'opacity', self.image())
        maps.set_back(self.mat, True)
        self.root.designblender_finish.density = 0
        finished_mesh.create(self.root, self.g)
        self.g.pieces[0].fabric = self.g.pieces[1].fabric
        store.save(self.root, self.g)
        obj, _ = finished_mesh.create(self.root, self.g)
        bpy.data.images.remove(maps.image(self.mat, 'opacity'))
        self.assertIn(self.mat, list(obj.data.materials))
        self.assertNotIn(self.mat, list(game_asset._materials(obj)))
        self.assertEqual(len(make(self.root, targets=(400,))), 1)
        slot = obj.material_slots[obj.data.polygons[0].material_index]
        slot.link = 'OBJECT'
        slot.material = self.mat
        self.assertIn(self.mat, list(game_asset._materials(obj)))
        self.assertTrue(game_asset.stale(self.root))
        with self.assertRaisesRegex(ValueError, 'missing opacity'):
            make(self.root)

    def test_binding_only_fabric_affects_the_game_stamp_and_missing_check(self):
        fabric = fabrics.add_fabric(self.g, 'Denim')
        trims.add_trim(self.g, [self.g.pieces[0].outline[0].id], kind='binding', fabric=fabric.id)
        store.save(self.root, self.g)
        fabric_panels._set_active_fabric(bpy.context, fabric.id)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'binding.png')
            path.write_bytes(texture_bake.png(np.full((8, 8, 3), 160, np.uint8)))
            self.ops.open_fabric_texture(slot='opacity', filepath=str(path))
            self.root.designblender_finish.density = 0
            finished_mesh.create(self.root, self.g)
            trim_mesh.refresh(self.root)
            mat = trim_mesh.find(self.root).material_slots[0].material
            stamp = game_asset._stamp(self.root)
            self.settings.fabric_opacity_strength = .3
            self.assertAlmostEqual(maps.strength(mat, 'opacity').default_value, .3)
            self.assertNotEqual(stamp, game_asset._stamp(self.root))
            path.unlink()
            maps.image(mat, 'opacity').reload()
            with self.assertRaisesRegex(ValueError, 'missing opacity'):
                make(self.root)

    def test_replaced_reloaded_and_repainted_mask_marks_asset_old(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'mask.png')
            path.write_bytes(texture_bake.png(np.full((8, 8, 3), 180, np.uint8)))
            self.ops.open_fabric_texture(slot='opacity', filepath=str(path))
            image = maps.image(self.mat, 'opacity')
            self.root.designblender_finish.density = 0
            finished_mesh.create(self.root, self.g)
            objects = make(self.root, targets=(400,))
            self.assertFalse(game_asset.stale(self.root))
            other = Path(folder, 'new.png')
            other.write_bytes(texture_bake.png(np.full((8, 8, 3), 10, np.uint8)))
            image.filepath = str(other)
            image.reload()
            self.assertTrue(game_asset.stale(self.root, pixels=False))
            image.filepath = str(path)
            image.reload()
            self.assertFalse(game_asset.stale(self.root))
            image.pixels[0] = .42
            image.update()
            self.assertTrue(game_asset.stale(self.root, pixels=False))
            before = game_asset._stamp(self.root)
            image.pixels[1] = .2
            image.update()
            self.assertNotEqual(before, game_asset._stamp(self.root))
            path.write_bytes(other.read_bytes())
            image.reload()
            self.assertTrue(game_asset.stale(self.root))
            with patch.object(game_asset, '_pixels', side_effect=AssertionError('Read pixels while drawing')):
                with patch.object(game_asset.time, 'monotonic', return_value=0):
                    game_asset._panel_stale(self.root)
            game_asset._check_pixels()
            self.assertTrue(game_asset._panel_stale(self.root))
            warnings = game_asset._export_warnings(bpy.context, self.root, objects, 'GLTF')
            self.assertTrue(any('older' in warning for warning in warnings))

    def test_game_bakes_both_sides_and_turns_tangent_normal(self):
        self.g.pieces[0].print_angle = np.pi / 2
        stitches.add_stitch(self.g, [self.g.pieces[0].outline[0].id], color=(.01, 1, .01),
                            thickness=.007, offset=.025, length=.03, gap=.01)
        store.save(self.root, self.g)
        self.settings.fabric_different_back = True
        self.settings.fabric_back_color = (.8, .04, .1)
        self.settings.fabric_roughness = .7
        maps.set_image(self.mat, 'normal', self.image())
        maps.set_image(self.mat, 'roughness', self.image((.4,)*3))
        maps.set_image(self.mat, 'opacity', self.image((.63,)*3))
        maps.set_image(self.mat, 'back_roughness', self.image((.18,)*3))
        self.settings.fabric_roughness_strength = .5
        self.root.designblender_finish.density = 0
        finished_mesh.create(self.root, self.g)
        obj = make(self.root, targets=(600,), size=128)[0]
        baked = {n.label: pixels(n.image) for n in obj.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE'}
        rgb = baked['BaseColor'][..., :3]
        sewn = rgb[..., 1] - rgb[..., 0] > .25
        self.assertTrue(sewn.any())
        self.assertGreater(np.ptp(baked['Normal'][sewn, :2]), .1)
        uv = np.array([u.vector[:] for u in obj.data.uv_layers['UVMap'].uv]).reshape(-1, 3, 2)
        for sign in (1, -1):
            own = [p.index for p in obj.data.polygons if p.center.x < .18 and p.normal.z * sign > .9]
            x, y = (uv[own].mean(axis=1) * 128).astype(int).T
            color = np.median(baked['BaseColor'][y, x], axis=0)
            self.assertAlmostEqual(color[3], .63 if sign > 0 else 1., delta=.01)
            if sign < 0:
                np.testing.assert_allclose(texture_bake.to_linear(color[:3]), (.8, .04, .1), atol=.01)
            self.assertAlmostEqual(np.median(baked['Roughness'][y, x, 0]), .55 if sign > 0 else .18, delta=.01)
            wanted = (.5, .8, .9) if sign > 0 else (.5, .5, 1)
            np.testing.assert_allclose(np.median(baked['Normal'][y, x, :3], axis=0), wanted, atol=.015)
        self.assertFalse(game_asset.stale(self.root))
        self.settings.fabric_normal_strength = .61
        self.assertTrue(game_asset.stale(self.root))

    def test_missing_map_warns_and_can_be_relinked(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'lost.png')
            path.write_bytes(texture_bake.png(np.full((8, 8, 3), 128, np.uint8)))
            self.ops.open_fabric_texture(slot='normal', filepath=str(path))
            image = maps.image(self.mat, 'normal')
            path.unlink()
            image.reload()
            self.assertTrue(maps.missing(self.mat, 'normal'))
            _, warnings, _ = sansar_textures.read(self.root, self.g, [self.g.pieces[0].id])
            self.assertTrue(any('normal' in warning for warning in warnings))
            finished_mesh.create(self.root, self.g)
            with self.assertRaisesRegex(ValueError, 'missing normal'):
                make(self.root)
            found = Path(folder, 'found.png')
            found.write_bytes(texture_bake.png(np.full((8, 8, 3), 64, np.uint8)))
            self.ops.open_fabric_texture(slot='normal', filepath=str(found))
            self.assertFalse(maps.missing(self.mat, 'normal'))
            self.assertEqual(maps.image(self.mat, 'normal').colorspace_settings.name, 'Non-Color')
            # The original path can also be repaired without reopening the scene.
            path.write_bytes(found.read_bytes())
            self.assertEqual(self.ops.open_fabric_texture(slot='normal', filepath=str(path)), {'FINISHED'})
            self.assertFalse(maps.missing(self.mat, 'normal'))

    def test_thin_and_solid_faces_with_a_fold_and_a_cut_edge(self):
        from graphic_samples import aim, camera, render
        front, back = (.18, .24, .45), (.75, .09, .17)
        self.g.fabrics[0].color = front
        store.save(self.root, self.g)
        self.settings.fabric_different_back = True
        self.settings.fabric_back_color = back
        tree = self.mat.node_tree
        light = tree.nodes.new('ShaderNodeEmission')
        base = tree.nodes[fabric_look.SURFACE].inputs['Base Color']
        tree.links.new(base.links[0].from_socket, light.inputs['Color'])
        tree.links.new(light.outputs[0], tree.get_output_node('ALL').inputs['Surface'])
        scene = bpy.context.scene
        cam = camera(scene, .08)
        with tempfile.TemporaryDirectory() as folder:
            def sample(eye, target):
                aim(cam, eye, target)
                return render(scene, folder, width=64, height=64)[32, 32, :3]

            for thick in (False, True):
                if thick:
                    obj, _ = finished_mesh.create(self.root, self.g)
                    solid = next(m for m in obj.modifiers if m.type == 'SOLIDIFY')
                    solid.thickness = .02
                    np.testing.assert_allclose(sample((.1, -1, 0), (.1, 0, 0)), np.mean([front, back], axis=0), atol=.04)
                for z, expected in ((1, front), (-1, back)):
                    np.testing.assert_allclose(sample((.1, .15, z), (.1, .15, 0)), expected, atol=.01)
            # A cuff turned back over itself shows the inside from above.
            finished_mesh.show(self.root, False)
            positions = shape_object.read(self.cloth).positions
            fold = positions[:, 1] > .2
            positions[fold, 1] = .4 - positions[fold, 1]
            positions[fold, 2] += .04
            shape_object.move(self.cloth, positions)
            np.testing.assert_allclose(sample((.1, .14, 1), (.1, .14, 0)), back, atol=.01)
