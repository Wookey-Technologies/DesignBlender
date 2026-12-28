# SPDX-License-Identifier: Apache-2.0
"""A fabric's Metallic value, read back from exported GLB files."""
from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import colorway_look, fabric_look, fabric_maps, sansar_export, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import fabrics, meshing
from designblender.core.document import new_garment
from designblender.export import sansar_glb, sansar_v3_check
from samples import add_rectangle


class SansarMetallicTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g = new_garment('Shiny garment')
        self.g.particle_distance = .1
        self.other = fabrics.add_fabric(self.g, 'Denim')
        self.front = add_rectangle(self.g, 'Front', .4, .5)
        self.back = add_rectangle(self.g, 'Back', .4, .5)
        self.back.fabric = self.other.id
        for fabric in self.g.fabrics:
            fabric.color = (.2, .4, .7)
        mesh = meshing.build(self.g, cdt)
        self.root = store.create(bpy.context, self.g)
        depth = mesh.vertex_piece * .3
        shape_object.show(self.root, mesh, np.column_stack((mesh.rest[:, 0], depth, mesh.rest[:, 1])))
        bpy.context.scene.designblender.garment = self.root
        self.mats = [fabric_look.material(self.root, f.id) for f in self.g.fabrics]

    def metal(self, *values):
        for mat, value in zip(self.mats, values):
            fabric_look.node(mat, fabric_look.SURFACE).inputs['Metallic'].default_value = value

    def map(self, slot, value, mats=None):
        image = bpy.data.images.new(slot, width=8, height=8)
        image.colorspace_settings.name = 'Non-Color'
        image.pixels.foreach_set(np.tile((value, value, value, 1), 64).astype(np.float32))
        image.update()
        for mat in mats or self.mats:
            fabric_maps.set_image(mat, slot, image)

    def export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'garment.glb')
            self.warnings = sansar_export.export(bpy.context, self.root, str(path), texture_size=1024)
            data = path.read_bytes()
        sansar_v3_check.check(data)
        self.gltf, self.binary = sansar_glb.read_glb(data)
        return self.gltf['materials']

    def pixels(self, texture):
        """The stored bytes, without any color conversion."""
        image = self.gltf['images'][self.gltf['textures'][texture['index']]['source']]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'image.png')
            path.write_bytes(sansar_glb.buffer_view_bytes(self.gltf, self.binary, image['bufferView']))
            source = bpy.data.images.load(str(path))
            source.colorspace_settings.name = 'Non-Color'
            values = np.empty(len(source.pixels), np.float32)
            source.pixels.foreach_get(values)
            w, h = source.size
            bpy.data.images.remove(source)
        return np.rint(values.reshape(h, w, -1) * 255).astype(int)

    def on_cloth(self, index):
        """Texels in the middle of each triangle of one fabric."""
        primitive = self.gltf['meshes'][0]['primitives'][index]
        self.assertEqual(primitive['material'], index)
        read = lambda accessor: self.array(accessor)
        uv = read(primitive['attributes']['TEXCOORD_0'])[read(primitive['indices']).reshape(-1, 3)].mean(axis=1)
        info = self.gltf['materials'][index]['pbrMetallicRoughness']['metallicRoughnessTexture']
        pixels = self.pixels(info)
        # glTF counts rows from the top; Blender's buffer starts at the bottom.
        x, y = (uv * (pixels.shape[1], pixels.shape[0])).astype(int).T
        return pixels[pixels.shape[0] - 1 - y, x, :3]

    def array(self, index):
        accessor = self.gltf['accessors'][index]
        kind = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[accessor['componentType']]
        count = accessor['count'] * {'SCALAR': 1, 'VEC2': 2}[accessor['type']]
        view = sansar_glb.buffer_view_bytes(self.gltf, self.binary, accessor['bufferView'])
        values = np.frombuffer(view, kind, count, accessor.get('byteOffset', 0))
        return values.reshape(-1, 2) if accessor['type'] == 'VEC2' else values

    def test_one_metallic_fabric_shares_the_texture_with_a_plain_one(self):
        self.metal(.5, 0)
        self.map('roughness', .4)
        satin, plain = self.export()
        # 128 is plain data. An sRGB curve would store 188.
        np.testing.assert_array_equal(np.unique(self.on_cloth(0), axis=0), [(0, 102, 128)])
        self.assertEqual(satin['pbrMetallicRoughness']['metallicFactor'], 1)
        np.testing.assert_array_equal(np.unique(self.on_cloth(1), axis=0), [(0, 102, 0)])
        self.assertEqual(plain['pbrMetallicRoughness'].get('metallicFactor', 1), 0)

    def test_two_metallic_fabrics_differ_in_one_texture(self):
        self.metal(.6, .25)
        self.map('roughness', .4)
        materials = [mat['pbrMetallicRoughness'] for mat in self.export()]
        self.assertEqual(*(pbr['metallicRoughnessTexture']['index'] for pbr in materials))
        for index, stored in enumerate((153, 64)):
            np.testing.assert_array_equal(np.unique(self.on_cloth(index)[:, 2]), [stored])
            self.assertEqual(materials[index]['metallicFactor'], 1)

    def test_buttons_keep_their_own_metallic(self):
        from designblender.blender import button_mesh
        from designblender.core import buttons, trims

        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        self.metal(.6, 0)
        for piece in (self.front, self.back):
            buttons.add(self.g, piece.id, (.2, .25), diameter=.05, color=(1, 0, 0))
        trims.add_trim(self.g, [self.front.outline[0].id], kind='binding', width=.02, color=(0, 1, 0))
        store.save(self.root, self.g)
        button_mesh.refresh(self.root, self.g)
        shader = button_mesh.find(self.root).material_slots[0].material.node_tree.nodes['Principled BSDF']
        for value in (0, .8):
            with self.subTest(button=value):
                shader.inputs['Metallic'].default_value = value
                materials = self.export()
                pbr = materials[0]['pbrMetallicRoughness']
                self.assertEqual([m['pbrMetallicRoughness']['metallicFactor'] for m in materials], [1, 1])
                color, blue = self.pixels(pbr['baseColorTexture']), self.pixels(pbr['metallicRoughnessTexture'])[..., 2]
                button = (color[..., 0] == 255) & (color[..., 1] == 0)
                self.assertGreater(button.sum(), 200)
                np.testing.assert_array_equal(np.unique(blue[button]), [round(value * 255)])
                # Binding is cut from the fabric.
                binding = (color[..., 1] == 255) & (color[..., 0] == 0)
                self.assertGreater(binding.sum(), 200)
                np.testing.assert_array_equal(np.unique(blue[binding]), [153])
                self.assertGreater((self.on_cloth(0)[:, 2] == 153).mean(), .7)
                self.assertGreater((self.on_cloth(1)[:, 2] == 0).mean(), .7)

    def test_a_trim_edited_by_hand_exports_its_own_finish(self):
        from designblender.blender import trim_mesh
        from designblender.core import trims

        trims.add_trim(self.g, [self.front.outline[0].id], kind='piping', width=.02, color=(0, 1, 0))
        store.save(self.root, self.g)
        trim_mesh.refresh(self.root)
        slot = trim_mesh.find(self.root).material_slots[0]

        def finish():
            pbr = self.export()[0]['pbrMetallicRoughness']
            color, packed = self.pixels(pbr['baseColorTexture']), self.pixels(pbr['metallicRoughnessTexture'])
            piping = (color[..., 1] == 255) & (color[..., 0] == 0)
            self.assertGreater(piping.sum(), 200)
            self.assertEqual(np.median(self.on_cloth(0)[:, 2]), round(fabric_look.metallic(self.mats[0]) * 255))
            return np.unique(packed[piping][:, 1:3], axis=0).tolist()

        self.assertEqual(finish(), [[204, 0]])
        fabric_look.set_roughness(slot.material, .2)  # in the Shader Editor
        self.assertEqual(finish(), [[51, 0]])
        fabric_look.set_metallic(slot.material, .8)
        self.assertEqual(finish(), [[51, 204]])
        self.metal(.4, 0)
        trim_mesh.refresh(self.root)
        self.assertEqual(finish(), [[51, 204]])
        slot.material = gold = bpy.data.materials.new('Gold')
        gold.use_nodes = True
        shader = gold.node_tree.nodes['Principled BSDF']
        shader.inputs['Metallic'].default_value, shader.inputs['Roughness'].default_value = 1, .2
        self.assertEqual(finish(), [[51, 255]])
        # Glossy piping on matte cloth, both with the same Metallic.
        for value in (.4, 0):
            self.metal(value, 0)
            shader.inputs['Metallic'].default_value = value
            self.assertEqual(finish(), [[51, round(value * 255)]])

    def test_a_print_without_a_roughness_map_uses_the_factor(self):
        self.metal(.6, 0)
        self.map('texture', .5)
        satin, plain = (mat['pbrMetallicRoughness'] for mat in self.export())
        self.assertAlmostEqual(satin['metallicFactor'], .6, places=6)
        self.assertEqual(plain['metallicFactor'], 0)
        for pbr in (satin, plain):
            self.assertNotIn('metallicRoughnessTexture', pbr)

    def test_a_garment_without_images_uses_the_factor_and_stays_unbaked(self):
        self.metal(.6, 0)
        fabric_look.set_roughness(self.mats[0], .3)
        # The two fabrics share a color, and still need a material each.
        satin, plain = (mat['pbrMetallicRoughness'] for mat in self.export())
        self.assertAlmostEqual(satin['metallicFactor'], .6, places=6)
        self.assertAlmostEqual(satin['roughnessFactor'], .3, places=6)
        self.assertEqual(plain['metallicFactor'], 0)
        self.assertFalse(self.gltf.get('images'))
        # Metallic back at 0 leaves both finishes alone, also the shine of the other fabric.
        fabric_look.set_roughness(self.mats[1], .5)
        for value in (.6, 0):
            self.metal(value, 0)
            materials = [mat['pbrMetallicRoughness'] for mat in self.export()]
            np.testing.assert_allclose([pbr['roughnessFactor'] for pbr in materials], (.3, .5), atol=1e-6)
            np.testing.assert_allclose([pbr['metallicFactor'] for pbr in materials], (value, 0), atol=1e-6)
            self.assertFalse(self.gltf.get('images'))

    def test_no_metallic_fabric(self):
        plain, = self.export()  # joined by color as before
        self.assertEqual(plain['pbrMetallicRoughness']['metallicFactor'], 0)
        self.assertAlmostEqual(plain['pbrMetallicRoughness']['roughnessFactor'], .8, places=6)
        self.map('roughness', .4)
        materials = self.export()
        self.assertEqual([m['pbrMetallicRoughness']['metallicFactor'] for m in materials], [0, 0])
        self.assertFalse(self.pixels(materials[0]['pbrMetallicRoughness']['metallicRoughnessTexture'])[..., 2].any())

    def test_each_colorway_exports_its_own_metallic(self):
        self.map('roughness', .4)
        store.save(self.root, self.g)
        bpy.ops.designblender.colorway(action='ADD', name='Shiny')
        g = store.load(self.root)
        mat = colorway_look.isolate(self.root, g.default_fabric)
        fabric_look.set_metallic(mat, .6)
        with tempfile.TemporaryDirectory() as folder:
            sansar_export.export_colorways(bpy.context, self.root, str(Path(folder, 'a.glb')), 'ALL', texture_size=1024)
            found = []
            for path in sorted(Path(folder).glob('*.glb')):
                self.gltf, self.binary = sansar_glb.read_glb(path.read_bytes())
                found.append(np.unique(self.on_cloth(0)[:, 2]).tolist())
        self.assertEqual(found, [[0], [153]])

    def piping_in_each_colorway(self, change):
        """Export matte and satin colorways after `change` edits the trim. Return the piping's finishes."""
        from designblender.blender import trim_mesh
        from designblender.core import trims

        trims.add_trim(self.g, [self.front.outline[0].id], kind='piping', width=.02, color=(0, 1, 0))
        store.save(self.root, self.g)
        bpy.ops.designblender.colorway(action='ADD', name='Satin')
        satin = colorway_look.isolate(self.root, self.g.default_fabric)
        fabric_look.set_roughness(satin, .4)
        fabric_look.set_metallic(satin, .6)
        trim_mesh.refresh(self.root)  # the trim on display is satin
        change(trim_mesh.find(self.root).material_slots[0].material)
        found = []
        with tempfile.TemporaryDirectory() as folder:
            sansar_export.export_colorways(bpy.context, self.root, str(Path(folder, 'a.glb')), 'ALL', texture_size=1024)
            for path in sorted(Path(folder).glob('*.glb')):
                self.gltf, self.binary = sansar_glb.read_glb(path.read_bytes())
                pbr = self.gltf['materials'][0]['pbrMetallicRoughness']
                color, packed = self.pixels(pbr['baseColorTexture']), self.pixels(pbr['metallicRoughnessTexture'])
                piping = (color[..., 1] == 255) & (color[..., 0] == 0)
                self.assertGreater(piping.sum(), 200)
                found.append(np.unique(packed[piping][:, 1:3], axis=0).tolist())
        return found

    def test_edited_trim_roughness_keeps_each_colorways_metallic(self):
        found = self.piping_in_each_colorway(lambda mat: fabric_look.set_roughness(mat, .2))
        self.assertEqual(found, [[[51, 0]], [[51, 153]]])

    def test_edited_trim_metallic_keeps_each_colorways_roughness(self):
        found = self.piping_in_each_colorway(lambda mat: fabric_look.set_metallic(mat, .8))
        self.assertEqual(found, [[[204, 204]], [[102, 204]]])

    def test_linked_metallic_is_left_out_with_a_warning(self):
        tree = self.mats[0].node_tree
        value = tree.nodes.new('ShaderNodeValue')
        tree.links.new(value.outputs[0], fabric_look.metallic_input(self.mats[0]))
        self.metal(.6, 0)
        material, = self.export()
        self.assertEqual(material['pbrMetallicRoughness']['metallicFactor'], 0)
        self.assertEqual(sum('Metallic is linked' in w for w in self.warnings), 1)


if __name__ == '__main__':
    unittest.main()
