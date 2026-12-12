# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import (
    fabric_library, fabric_look, fabric_maps as maps, fabric_solid, fabric_swatch, finished_mesh,
    game_asset, graphic_look, sansar_export, sansar_textures, shape_object, state, store, trim_mesh,
)
from designblender.core import graphics, stitches, trims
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

    def test_sansar_both_versions_clip_only_the_masked_fabric(self):
        self.settings.fabric_different_back = True
        for slot in maps.CHANNELS:
            maps.set_image(self.mat, slot, self.image())
        self.assertTrue(sansar_textures.matters(self.root, self.g))
        with tempfile.TemporaryDirectory() as folder:
            for version in ('V1', 'V2'):
                path = Path(folder, version + '.glb')
                warnings = sansar_export.export(bpy.context, self.root, str(path), format=version, texture_size=1024)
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
