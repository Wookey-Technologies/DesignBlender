# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import (fabric_look, fabric_maps, finished_mesh, game_asset, pucker_look,
                                   sansar_export, sansar_textures, shape_object, state, stitch_mesh, store)
from designblender.core import colorways, lines, puckering, stitches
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
