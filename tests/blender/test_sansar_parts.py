# SPDX-License-Identifier: Apache-2.0
"""Mixing a texture bake and instanced mesh fittings in the same GLB."""

from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import (button_mesh, hardware_mesh, sansar_choices, sansar_export,
                                   sansar_textures, state, store)
from designblender.core import buttons, colorways, hardware
from designblender.export import sansar_glb, sansar_v3_check, texture_bake
from blender.test_finished_mesh import flat_panels
from blender.test_hardware import source_mesh
from blender.test_sansar_export import _datablock_counts


class PartExportTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g, self.root, _ = flat_panels()
        self.panel, self.tab = self.g.pieces
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory()), 'parts.glb')

    def export(self, **options):
        before = _datablock_counts()
        self.warnings = sansar_export.export(bpy.context, self.root, str(self.path), texture_size=1024, **options)
        self.assertEqual(before, _datablock_counts())
        access = sansar_v3_check.read_checked(self.path.read_bytes())
        self.doc = access.doc
        self.ext = self.doc['extensions'][sansar_glb.EXTENSION]
        return access

    def test_each_copy_counts_towards_the_part_budget(self):
        source = source_mesh(2000).data
        source.uv_layers.remove(source.uv_layers[0])
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        for i in range(26):
            item = hardware.add(self.g, self.panel.id, key, (.03 + .03 * (i % 5), .04 + .04 * (i // 5)))
        store.save(self.root, self.g)
        self.path.write_bytes(b'existing garment')
        with self.assertRaisesRegex(sansar_export.ExportError, '100,000'):
            self.export()
        self.assertEqual(self.path.read_bytes(), b'existing garment')
        state.selection.clear()
        state.selection.add(item.id)
        bpy.ops.designblender.sansar_parts(group='HARDWARE', mode='BAKED')
        self.export()
        self.assertEqual(len(self.ext['parts']), 25)
        self.assertEqual(len(self.doc['meshes']), 2)
        self.assertNotIn('TEXCOORD_0', self.doc['meshes'][1]['primitives'][0]['attributes'])

    def test_one_texture_bake_two_instances_and_reimport(self):
        source = source_mesh().data
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        hardware.add(self.g, self.panel.id, key, (.05, .07), 'Buckle', lift=.001)
        hardware.add(self.g, self.panel.id, key, (.09, .17), 'Reverse', scale=(-2, 3, 1),
                     side='back', lift=.004, rotation=np.pi/2)
        baked = hardware.add(self.g, self.panel.id, key, (.14, .26), 'Paint')
        store.save(self.root, self.g)
        self.assertFalse(sansar_textures.matters(self.root, self.g))
        state.selection.clear()
        state.selection.add(baked.id)
        bpy.ops.designblender.sansar_parts(group='HARDWARE', mode='BAKED')
        self.assertTrue(sansar_textures.matters(self.root, self.g))
        look, _ = sansar_textures.read(self.root, self.g, [self.panel.id, self.tab.id])[0]
        stamp, = look.details
        self.assertIsInstance(stamp, texture_bake.Instance)
        np.testing.assert_allclose(stamp.offset[:2], baked.position)
        # A part's own image survives adding the cloth atlas.
        mat = source.materials[0]
        tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
        tex.image = bpy.data.images.new('Copper', width=8, height=8)
        tex.image.generated_color = (.7, .24, .05, 1.)
        shader = mat.node_tree.nodes.get('Principled BSDF')
        mat.node_tree.links.new(tex.outputs['Color'], shader.inputs['Base Color'])
        self.export(facing='+X')
        self.assertEqual(len(self.doc['meshes']), 2)
        self.assertEqual([p['name'] for p in self.ext['parts']], ['Buckle', 'Reverse'])
        _, a, b = self.doc['nodes']
        self.assertEqual(a['mesh'], b['mesh'])
        self.assertEqual(b['scale'], [-2, 1, 3])
        prim, = self.doc['meshes'][1]['primitives']
        self.assertIn('TEXCOORD_0', prim['attributes'])
        def image(p):
            material = self.doc['materials'][p['material']]
            index = material['pbrMetallicRoughness']['baseColorTexture']['index']
            return self.doc['textures'][index]['source']
        self.assertNotEqual(image(prim), image(self.doc['meshes'][0]['primitives'][0]))
        before = set(bpy.data.objects)
        self.assertEqual(bpy.ops.import_scene.gltf(filepath=str(self.path)), {'FINISHED'})
        objects = {o.name.partition('.')[0]: o for o in set(bpy.data.objects) - before}
        self.assertEqual(objects['Buckle'].data, objects['Reverse'].data)
        np.testing.assert_allclose(objects['Buckle'].location, (-.07, .05, .001), atol=1e-6)
        np.testing.assert_allclose(objects['Reverse'].location, (-.17, .09, -.004), atol=1e-6)
        np.testing.assert_allclose(np.array(objects['Reverse'].matrix_world)[:3, :3], np.diag([2, 3, -1]), atol=1e-6)

    def test_rigid_button_moves_from_mark_to_hole_and_keeps_colorway_and_thread(self):
        g = self.g
        first = buttons.add(g, self.panel.id, (.1, .12), color=(1, 0, 0))
        other = buttons.add(g, self.panel.id, (.12, .21), color=(1, 0, 0), diameter=.02)
        hole = buttons.add(g, self.tab.id, (.08, .21), buttonhole=True, rotation=np.pi/4)
        buttons.fasten(g, [first.id], [hole.id])
        green = colorways.add(g, 'Green')
        for item in (first, other):
            green.colors[item.id] = (.1, .8, .2)
        store.save(self.root, g)
        button_mesh.refresh(self.root, g)
        mat = button_mesh.find(self.root).material_slots[0].material
        shader = mat.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Metallic'].default_value = .93
        shader.inputs['Coat Weight'].default_value = .7
        looks = sansar_textures.read(self.root, g, [self.panel.id, self.tab.id])[0]
        for look in looks:
            (_, colors), = look.details
            self.assertFalse((colors[:, 0] == 1).any())
            self.assertTrue(np.isclose(colors[:, :3], (.32, .24, .16)).all(axis=1).any())
        self.export(facing='+Y', colorway=green.id)
        self.assertEqual(len(self.doc['meshes']), 2)
        self.assertTrue(any(mat.name in w and 'simplified' in w for w in self.warnings))
        by_name = {node['name']: node for node in self.doc['nodes']}
        a, b = by_name[first.id], by_name[other.id]
        self.assertEqual(a['mesh'], b['mesh'])
        np.testing.assert_allclose(a['translation'][::2], [.28, -.21], atol=1e-6)
        np.testing.assert_allclose(b['translation'][::2], [.12, -.21], atol=1e-6)
        np.testing.assert_allclose(a['rotation'], [0, np.sin(np.pi/8), 0, np.cos(np.pi/8)], atol=1e-6)
        material = self.doc['materials'][self.doc['meshes'][1]['primitives'][0]['material']]
        pbr = material['pbrMetallicRoughness']
        np.testing.assert_allclose(pbr['baseColorFactor'], [.1, .8, .2, 1], atol=1e-6)
        self.assertAlmostEqual(pbr['metallicFactor'], .93)
        np.testing.assert_allclose(shader.inputs['Base Color'].default_value[:3], [1, 0, 0])
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        self.export()
        self.assertNotIn('parts', self.ext)
        self.assertEqual(len(self.doc['meshes']), 1)
        self.assertTrue(self.ext.get('seams'))

    def test_simplified_material_is_named_and_selection_survives_reopen(self):
        source = source_mesh().data
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        item = hardware.add(self.g, self.panel.id, key, (.1, .1), 'Onyx')
        mat = source.materials[0]
        mat.node_tree.nodes.get('Principled BSDF').inputs['Transmission Weight'].default_value = .6
        store.save(self.root, self.g)
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        state.selection.clear()
        state.selection.add(item.id)
        bpy.ops.designblender.sansar_parts(group='HARDWARE', mode='PART')
        path = str(self.path.with_suffix('.blend'))
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        self.root = state.root(bpy.context)
        self.assertFalse(sansar_choices.baked(self.root, item))
        self.export()
        self.assertEqual(len(self.ext['parts']), 1)
        self.assertTrue(any('Stud metal' in w and 'simplified' in w for w in self.warnings))
        self.assertFalse(self.doc.get('images'))
        self.assertEqual(self.doc['extensionsUsed'], [sansar_glb.EXTENSION])
