# SPDX-License-Identifier: Apache-2.0
import copy
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

import bpy
import numpy as np

import designblender
from designblender.blender import fabric_look, graphic_look, sansar_export, sansar_textures, shape_object, stitch_mesh, store
from designblender.blender.delaunay import cdt
from designblender.core import graphics, meshing, stitches
from designblender.core.document import Fabric, new_garment
from designblender.export import sansar, sansar_glb, sansar_v3, sansar_v3_check, texture_bake
from samples import add_rectangle


class SansarTexturesTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g = new_garment('Printed garment')
        self.g.particle_distance = 0.12
        self.p = add_rectangle(self.g, 'Front', 0.5, 0.6)
        self.p.grain = 0.43
        self.g.fabrics[0].color = (0.2, 0.4, 0.7)
        self.mesh = meshing.build(self.g, cdt)
        self.root = store.create(bpy.context, self.g)
        self.obj = shape_object.show(self.root, self.mesh, np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest)))))
        self.obj = shape_object.find(self.root)
        bpy.context.scene.designblender.garment = self.root
        self.mat = fabric_look.material(self.root, self.g.default_fabric)

    def image(self, color, space='Non-Color', floating=False, size=16):
        image = bpy.data.images.new('Image', width=size, height=size, alpha=True, float_buffer=floating)
        image.colorspace_settings.name = space
        image.pixels.foreach_set(np.tile(color, size * size).astype(np.float32))
        image.update()
        return image

    def look(self):
        return sansar_textures.read(self.root, self.g, self.mesh.pieces)[0][0]

    def counts(self):
        return tuple(len(data) for data in (bpy.data.images, bpy.data.materials, bpy.data.meshes, bpy.data.objects))

    def test_fastened_button_bakes_at_its_hole_on_the_outer_piece(self):
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        from designblender.core import buttons

        outer = add_rectangle(self.g, 'Outer', .4, .5)
        button = buttons.add(self.g, self.p.id, (.18, .25), diameter=.022, color=(1, 0, 0))
        hole = buttons.add(self.g, outer.id, (.08, .1), buttonhole=True, length=.025)
        buttons.fasten(self.g, [button.id], [hole.id])
        looks, warnings, textured = sansar_textures.read(self.root, self.g, [self.p.id, outer.id])
        self.assertTrue(textured)
        self.assertEqual(warnings, [])
        self.assertFalse(looks[0].details)
        (triangles, colors), = looks[1].details
        red = triangles[colors[:, 0] == 1]
        self.assertGreater(len(red), 0)
        np.testing.assert_allclose(red[:, :, :2].mean(axis=(0, 1)), hole.position, atol=.002)

    def test_fastened_thread_turns_with_the_buttonhole(self):
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        from designblender.core import buttons

        outer = add_rectangle(self.g, 'Outer', .4, .5)
        button = buttons.add(self.g, self.p.id, (.18, .25), diameter=.04)
        hole = buttons.add(self.g, outer.id, (.08, .1), buttonhole=True, length=.05, rotation=np.pi/4)
        buttons.fasten(self.g, [button.id], [hole.id])
        looks, _, _ = sansar_textures.read(self.root, self.g, [self.p.id, outer.id])
        (triangles, colors), = looks[1].details
        thread = triangles[np.isclose(colors[:, :3], (.32, .24, .16)).all(axis=1)]
        tips = thread.reshape(-1, 3)[:, :2] - hole.position
        # The two diagonal stitches turn onto the axes.
        self.assertGreater(np.ptp(tips, axis=0).min(), .014)
        self.assertLess(abs(tips).min(axis=1).max(), .001)

    def test_named_button_color_keeps_the_active_slots_finish(self):
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        from designblender.blender import button_mesh
        from designblender.core import buttons, colorways

        b = buttons.add(self.g, self.p.id, (.2, .25), diameter=.04, color=(1, 0, 0))
        green = colorways.add(self.g, 'Green')
        green.colors[b.id] = (.1, .8, .2)
        store.save(self.root, self.g)
        button_mesh.refresh(self.root, self.g)
        mat = button_mesh.find(self.root).material_slots[0].material
        shader = mat.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Metallic'].default_value = .97
        shader.inputs['Roughness'].default_value = .19
        g = colorways.at_colorway(self.g, green.id)
        looks, _, _ = sansar_textures.read(self.root, g, self.mesh.pieces)
        (_, named), = looks[0].details
        self.assertTrue(np.any(np.isclose(named, (.1, .8, .2, .19, .97)).all(axis=1)))
        np.testing.assert_allclose(shader.inputs['Base Color'].default_value[:3], (1, 0, 0))
        store.save(self.root, g)
        button_mesh.refresh(self.root, g)
        (_, current), = sansar_textures.read(self.root, g, self.mesh.pieces)[0][0].details
        np.testing.assert_allclose(named, current)

    def test_zipper_piping_stops_at_the_last_sewn_pair(self):
        from designblender.core import document, sewing, trims

        g, a = self.g, self.p
        b = add_rectangle(g, 'Back', .5, .6)
        seam = sewing.add_seam(g, [document.Span(a.outline[1].id)], [document.Span(b.outline[3].id, 1, 0)])
        trims.add_trim(g, [a.outline[1].id], width=.01)
        for closed in (0., .01, .46, 1.):
            sewing.set_zipper(g, [seam.id], closed=closed)
            mesh = meshing.build(g, cdt)
            runs = sewing.sewn_runs(g, mesh)
            looks, _, _ = sansar_textures.read(self.root, g, mesh.pieces, mesh=mesh)
            self.assertTrue(looks[0].details)
            if runs:
                (triangles, _), = looks[1].details
                self.assertAlmostEqual(np.ptp(triangles[:, :, 1]), .6 * runs[0].fractions[-1])
            else:
                self.assertFalse(looks[1].details)

    def test_fittings_bake_on_their_own_cloth_with_metal_and_relief(self):
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        from designblender.blender import hardware_mesh
        from designblender.core import buttons, hardware, trims

        g, p = self.g, self.p
        stud = bpy.data.meshes.new("Stud")
        stud.from_pydata([(0, 0, 0), (.05, 0, .02), (0, .05, 0)], [], [(0, 1, 2)])
        metal = bpy.data.materials.new("Copper")
        metal.diffuse_color, metal.metallic, metal.roughness = (1, 0, 0, 1), .9, .25
        shader = metal.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = metal.diffuse_color
        shader.inputs["Metallic"].default_value = metal.metallic
        shader.inputs["Roughness"].default_value = metal.roughness
        stud.materials.append(metal)
        key = hardware_mesh.link_mesh(self.root, g, stud)
        hardware.add(g, p.id, key, (.2, .2), scale=(-1, 1, 1), side='back')
        self.assertTrue(sansar_textures.matters(self.root, g))
        buttons.add(g, p.id, (.35, .3), diameter=.04, color=(0, 1, 0))
        trims.add_trim(g, [p.outline[0].id], kind='binding', width=.01, color=(1, 1, 0))
        store.save(self.root, g)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'stud.glb')
            sansar_export.export(bpy.context, self.root, str(path), texture_size=1024)
            data = path.read_bytes()
            gltf = sansar_v3_check.check(data)
            _, binary = sansar_glb.read_glb(data)
            material, = gltf['materials']
            pbr = material['pbrMetallicRoughness']
            self.assertEqual(pbr['metallicFactor'], 1.)

            def pixels(texture):
                image = gltf['images'][gltf['textures'][texture['index']]['source']]
                file = path.with_suffix(f".{texture['index']}.png")
                file.write_bytes(sansar_glb.buffer_view_bytes(gltf, binary, image['bufferView']))
                source = bpy.data.images.load(str(file))
                source.colorspace_settings.name = 'Non-Color'
                values = np.empty(len(source.pixels), np.float32)
                source.pixels.foreach_get(values)
                return values.reshape(-1, 4)[:, :3]

            r, green, b = pixels(pbr['baseColorTexture']).T
            copper = (r > .99) & (green < .01) & (b < .01)
            self.assertGreater(copper.sum(), 100)
            self.assertGreater(((green > .99) & (r < .01)).sum(), 100)
            self.assertGreater(((green > .99) & (r > .99)).sum(), 100)
            # Negative X scale turns the slope toward +X.
            normals = pixels(material['normalTexture'])
            self.assertGreater(normals[copper, 0].mean(), .63)
            finish = pixels(pbr['metallicRoughnessTexture'])
            np.testing.assert_allclose(finish[copper].mean(axis=0), (0, .25, .9), atol=.01)
            self.assertGreater((finish[:, 2] == 0).sum(), 10000)

    def test_sewn_piping_covers_both_panels_even_when_added_on_side_b(self):
        from designblender.core import document, sewing, trims

        g, a = self.g, self.p
        b = add_rectangle(g, 'Back', .5, .6)
        sewing.add_seam(g, [document.Span(a.outline[1].id)], [document.Span(b.outline[3].id, 1, 0)])
        trims.add_trim(g, [b.outline[3].id], width=.01, color=(1, 0, 0))
        looks, warnings, textured = sansar_textures.read(self.root, g, [a.id, b.id])
        self.assertTrue(textured)
        self.assertFalse(warnings)
        for index, look in enumerate(looks):
            mask = np.ones((8, 20), bool)
            pixels = np.zeros((*mask.shape, 8), np.uint8)
            offset = (-980 if index == 0 else 0, -600)
            texture_bake._project(look.details, np.eye(2)*2000, offset, mask, pixels, False)
            # At two samples per mm each half covers ten pixels.
            self.assertEqual((pixels[4, :, 0] > 200).sum(), 10)
        a.state = 'off'
        self.assertTrue(sansar_textures.matters(self.root, g))
        self.assertTrue(sansar_textures.read(self.root, g, [b.id])[2])
        a.state, b.state = 'active', 'off'
        self.assertTrue(sansar_textures.matters(self.root, g))
        self.assertTrue(sansar_textures.read(self.root, g, [a.id])[2])
        g.seams[0].enabled = False
        self.assertFalse(sansar_textures.matters(self.root, g))
        self.assertFalse(sansar_textures.read(self.root, g, [a.id])[2])

    def test_buttonhole_on_a_tab_keeps_the_full_garment_thread_width(self):
        from designblender.core import buttons

        tab = add_rectangle(self.g, 'Tab', .03, .025)
        buttons.add(self.g, tab.id, (.015, .012), buttonhole=True, length=.015)
        looks, _, _ = sansar_textures.read(self.root, self.g, [self.p.id, tab.id])
        (triangles, _), = looks[1].details
        self.assertAlmostEqual(np.ptp(triangles[:, :, 1]), .0038, places=6)

    def test_replaced_button_finish_follows_a_shared_color_to_the_receiving_piece(self):
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        from designblender.blender import button_mesh
        from designblender.core import buttons

        g, p = self.g, self.p
        outer = add_rectangle(g, 'Outer', .4, .5)
        buttons.add(g, p.id, (.1, .1), color=(1, 0, 0))
        b = buttons.add(g, p.id, (.2, .2), color=(1, 0, 0))
        h = buttons.add(g, outer.id, (.12, .25), buttonhole=True)
        buttons.fasten(g, [b.id], [h.id])
        store.save(self.root, g)
        button_mesh.refresh(self.root, g)
        gold = bpy.data.materials.new('Gold')
        shader = gold.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = (1., .7, .04, 1)
        shader.inputs['Metallic'].default_value = .94
        shader.inputs['Roughness'].default_value = .23
        button_mesh.find(self.root).material_slots[0].material = gold
        button_mesh.refresh(self.root, g)
        looks, _, _ = sansar_textures.read(self.root, g, [p.id, outer.id])
        for look in looks:
            (_, colors), = look.details
            self.assertTrue(np.any(np.isclose(colors, (1., .7, .04, .23, .94)).all(axis=1)))

    def test_binding_only_fabric_uses_the_requested_colorway_roughness(self):
        from designblender.blender import colorway_look
        from designblender.core import colorways, fabrics, trims

        f = fabrics.add_fabric(self.g)
        trims.add_trim(self.g, [self.p.outline[0].id], kind='binding', width=.012, fabric=f.id)
        other = colorways.add(self.g, 'Glossy')
        store.save(self.root, self.g)
        fabric_look.set_roughness(colorway_look.material(self.root, f.id, other.id), .12)
        g = colorways.at_colorway(self.g, other.id)
        looks, _, _ = sansar_textures.read(self.root, g, [self.p.id])
        (_, colors), = looks[0].details
        np.testing.assert_allclose(colors[:, 3], .12)

    def test_repeated_studs_share_data_and_use_the_connected_shader(self):
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        from designblender.blender import hardware_mesh
        from designblender.core import hardware

        stud = bpy.data.meshes.new('Stud')
        stud.from_pydata([(0, 0, 0), (.02, 0, 0), (0, .02, 0)], [], [(0, 1, 2)])
        metal = bpy.data.materials.new('Red')
        tree = metal.node_tree
        tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value = (0, 1, 0, 1)
        shader = tree.nodes.new('ShaderNodeBsdfPrincipled')
        shader.inputs['Base Color'].default_value = (1, 0, 0, 1)
        shader.inputs['Metallic'].default_value = .7
        tree.links.new(shader.outputs[0], tree.get_output_node('CYCLES').inputs['Surface'])
        stud.materials.append(metal)
        key = hardware_mesh.link_mesh(self.root, self.g, stud)
        item = hardware.add(self.g, self.p.id, key, (.01, .1))
        hardware.copy_along(self.g, item.id, 15, start=(.04, .1), end=(.46, .1))
        details = self.look().details
        self.assertEqual(len(details), 16)
        for part in details:
            self.assertIs(part.vertices, details[0].vertices)
            self.assertIs(part.faces, details[0].faces)
            self.assertIs(part.finishes, details[0].finishes)
        mask = np.ones((70, 500), bool)
        pixels = np.zeros((*mask.shape, 8), np.uint8)
        with patch.object(texture_bake, '_draw', wraps=texture_bake._draw) as draw:
            texture_bake._project(details, np.eye(2)*1000, (0, -40), mask, pixels, False)
        self.assertTrue(all(len(call.args[0]) == 1 for call in draw.call_args_list))
        self.assertEqual(tuple(pixels[65, 13, :3]), (255, 0, 0))
        self.assertAlmostEqual(pixels[65, 463, -1] / 255, .7, delta=.005)
        tree.nodes.remove(shader)
        metal.diffuse_color = (0., 0., 1., 1.)
        np.testing.assert_allclose(self.look().details[0].finishes[0, :3], (0, 0, 1))

    def test_frontmost_detail_wins_across_triangle_batches(self):
        mask = np.ones((4, 4), bool)
        pixels = np.zeros((*mask.shape, 8), np.uint8)
        triangle = np.array([[(0., 0, 0), (8, 0, 0), (0, 8, 0)]])
        triangles = np.repeat(triangle, 16385, axis=0)
        colors = np.zeros((len(triangles), 5))
        colors[-1, 1] = 1
        triangles[0, :, 2] = 1
        colors[0, 0] = 1
        texture_bake._project([(triangles, colors)], np.eye(2), (0, 0), mask, pixels, False)
        self.assertTrue((pixels[:, :, :3] == (255, 0, 0)).all())

    def test_topstitching_alone_exports_a_texture_and_leaves_out_the_selected_thread_child(self):
        stitches.add_stitch(self.g, [self.p.outline[0].id], thickness=.001, color=(.8, .2, .1))
        store.save(self.root, self.g)
        stitch_mesh.refresh(self.root, self.g)
        thread = stitch_mesh.find(self.root)
        self.assertIsNotNone(thread)
        self.assertEqual(thread.parent, self.root)
        self.assertTrue(thread['designblender_thread'])
        self.assertGreater(len(thread.data.vertices), len(self.obj.data.vertices))
        thread.hide_select = False
        thread.select_set(True)
        self.assertTrue(thread.select_get())
        self.root.select_set(True)
        before = self.counts()
        welded = sansar_v3.prepare(self.g, self.mesh, np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest)))))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'thread.glb')
            self.assertEqual(sansar_export.export(bpy.context, self.root, path, texture_size=1024), [])
            gltf = sansar_v3_check.check(Path(path).read_bytes())
            self.assertEqual(len(gltf['images']), 1)
            self.assertEqual(len(gltf['meshes']), 1)
            prim, = gltf['meshes'][0]['primitives']
            self.assertEqual(gltf['accessors'][prim['attributes']['POSITION']]['count'], len(welded.positions))
            self.assertEqual(gltf['accessors'][prim['indices']]['count'], 3 * len(welded.triangles))
        self.assertEqual(self.counts(), before)
        self.assertTrue(thread.select_get())

    def test_stitches_on_two_grains_and_custom_fabric_show_texture_size(self):
        back = add_rectangle(self.g, 'Back', .4, .5)
        back.grain = -1.2
        for piece in (self.p, back):
            stitches.add_stitch(self.g, [piece.outline[0].id], color=(.8, .2, .1))
        self.mesh = meshing.build(self.g, cdt)
        shape_object.show(self.root, self.mesh, np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest)))))
        store.save(self.root, self.g)
        looks, warnings, textured = sansar_textures.read(self.root, self.g, self.mesh.pieces)
        self.assertTrue(textured)
        self.assertEqual(warnings, [])
        for pid, look in zip(self.mesh.pieces, looks):
            expected = stitches.segments(self.g, pid)
            np.testing.assert_array_equal(look.thread.positions, expected.positions)
            np.testing.assert_array_equal(look.thread.thickness, expected.thickness)
            np.testing.assert_array_equal(look.thread.color, expected.color)
        self.assertTrue(sansar_textures.matters(self.root, self.g))
        layout = Mock()
        sansar_export.DESIGNBLENDER_PT_sansar_export.draw(type('Panel', (), dict(layout=layout))(), bpy.context)
        self.assertTrue(any(call.args[1] == 'texture_size' for call in layout.prop.call_args_list))
        self.obj.data.materials[0] = bpy.data.materials.new('Own fabric')
        self.assertTrue(sansar_textures.matters(self.root, self.g))
        looks, warnings, textured = sansar_textures.read(self.root, self.g, self.mesh.pieces)
        self.assertTrue(textured)
        self.assertIn('custom material', warnings[0])
        self.assertTrue(all(len(look.thread.positions) for look in looks))
        for piece in (self.p, back):
            piece.state = 'off'
        self.assertFalse(sansar_textures.matters(self.root, self.g))
        self.p.state = 'active'
        for stitch in self.g.stitches:
            stitch.offset = 10
        self.assertFalse(sansar_textures.matters(self.root, self.g))

    def test_shared_texture_opaque_white_sections_with_independent_roughness_and_cleanup(self):
        second = Fabric(self.g.new_id('fabric'), 'Same color', color=self.g.fabrics[0].color)
        self.g.fabrics.append(second)
        back = add_rectangle(self.g, 'Back', 0.4, 0.5)
        back.fabric = second.id
        self.mesh = meshing.build(self.g, cdt)
        store.save(self.root, self.g)
        shape_object.show(self.root, self.mesh, np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest)))))
        fabric_look.set_image(self.mat, self.image((0.8, 0.2, 0.4, 0.1)))
        fabric_look.node(self.mat, fabric_look.SURFACE).inputs['Roughness'].default_value = 0.23
        mat2 = fabric_look.material(self.root, second.id)
        fabric_look.node(mat2, fabric_look.SURFACE).inputs['Roughness'].default_value = 0.67
        before = self.counts()
        report = []
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'sample.glb')
            sansar_export.export(bpy.context, self.root, path, texture_size=1024, report=report.append)
            data = Path(path).read_bytes()
            gltf = sansar_v3_check.check(data)
            _, binary = sansar_glb.read_glb(data)
            self.assertEqual(len(gltf['images']), 1)
            self.assertEqual(len(gltf['textures']), 1)
            self.assertEqual(len(gltf['meshes'][0]['primitives']), 2)
            self.assertEqual(gltf['extensionsUsed'], ['SANSAR_cloth'])
            self.assertNotIn('uri', gltf['images'][0])
            self.assertEqual(gltf['images'][0]['mimeType'], 'image/png')
            encoded = sansar_glb.buffer_view_bytes(gltf, binary, gltf['images'][0]['bufferView'])
            self.assertEqual(struct.unpack_from('>2I', encoded, 16), (1024, 1024))
            for mat, roughness in zip(gltf['materials'], (0.23, 0.67)):
                pbr = mat['pbrMetallicRoughness']
                self.assertEqual(pbr['baseColorFactor'], [1, 1, 1, 1])
                self.assertEqual(pbr['baseColorTexture'], dict(index=0, texCoord=0))
                self.assertAlmostEqual(pbr['roughnessFactor'], roughness)
                self.assertEqual(mat['alphaMode'], 'OPAQUE')
            # Apply the native importer's texture constraints to this real export.
            for change, message in [
                (lambda g: g['images'][0].update(uri='print.png'), 'remove the URI'),
                (lambda g: g['images'][0].update(mimeType='image/webp'), 'PNG or JPEG'),
                (lambda g: g['images'].extend([g['images'][0]] * 8), '8 embedded images'),
                (lambda g: g['samplers'][0].update(wrapS=33071), 'repeat'),
                (lambda g: g['materials'][0]['pbrMetallicRoughness']['baseColorTexture'].update(texCoord=1), 'second UV'),
                (lambda g: g['materials'][0].update(alphaMode='BLEND'), 'alpha blending'),
                (lambda g: g['extensionsUsed'].append('KHR_texture_transform'), 'extension'),
            ]:
                bad = copy.deepcopy(gltf)
                change(bad)
                with self.assertRaisesRegex(sansar_glb.GlbError, message):
                    sansar_v3_check.check(sansar_glb.write_glb(bad, binary))
            offset = gltf['bufferViews'][gltf['images'][0]['bufferView']]['byteOffset']
            for dimensions, count, message in [((8193, 1), 1, '8192'), ((8192, 8192), 2, '64 million')]:
                bad, raw = copy.deepcopy(gltf), bytearray(binary)
                struct.pack_into('>2I', raw, offset + 16, *dimensions)
                bad['images'] *= count
                with self.assertRaisesRegex(sansar_glb.GlbError, message):
                    sansar_v3_check.check(sansar_glb.write_glb(bad, raw))
            self.assertEqual(os.listdir(folder), ['sample.glb'])
            self.assertEqual(len(report), 1)
            self.assertEqual(gltf['samplers'][0]['wrapS'], sansar_glb.REPEAT)
            self.assertEqual(gltf['samplers'][0]['wrapT'], sansar_glb.REPEAT)
            self.assertIn('pixels per centimeter', report[0])
        self.assertEqual(self.counts(), before)
        with patch.object(sansar_export, '_run_gltf_export', side_effect=sansar.ExportError('failed')):
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(sansar.ExportError, 'failed'):
                    sansar_export.export(bpy.context, self.root, os.path.join(folder, 'fail.glb'), texture_size=1024)
                self.assertEqual(os.listdir(folder), [])
        self.assertEqual(self.counts(), before)

    def test_missing_file_removed_texture_node_and_own_material_fall_back_with_messages(self):
        image = self.image((1, 0, 0, 1))
        image.source = 'FILE'
        image.filepath = '/missing/designblender-print.png'
        fabric_look.set_image(self.mat, image)
        looks, warnings, textured = sansar_textures.read(self.root, self.g, self.mesh.pieces)
        self.assertFalse(textured)
        self.assertTrue(warnings)
        self.assertEqual(looks[0].color, self.g.fabrics[0].color)
        image = self.image((1, 0, 0, 1))
        fabric_look.set_image(self.mat, image)
        bpy.data.images.remove(image)
        self.assertIn('missing', sansar_textures.read(self.root, self.g, self.mesh.pieces)[1][0])
        self.mat.node_tree.nodes.remove(fabric_look.node(self.mat, fabric_look.TEXTURE))
        self.assertFalse(sansar_textures.read(self.root, self.g, self.mesh.pieces)[2])
        own = bpy.data.materials.new('My material')
        self.obj.data.materials[0] = own
        _, warnings, textured = sansar_textures.read(self.root, self.g, self.mesh.pieces)
        self.assertFalse(textured)
        self.assertIn('custom material', warnings[0])
        graphic = graphics.add_graphic(self.g, self.p.id, 'image-99')
        self.obj.data.materials[0] = self.mat
        # A missing graphic is skipped, even when its center lies on the cloth.
        mat = fabric_look._new(self.g.fabrics[0])
        self.obj.data.materials[0] = mat
        _, warnings, textured = sansar_textures.read(self.root, self.g, self.mesh.pieces)
        self.assertFalse(textured)
        self.assertTrue(any('graphic image is missing' in w for w in warnings))

    def test_plain_bytes_match_the_original_export_path_and_texture_settings_do_not_matter(self):
        welded = sansar_v3.prepare(self.g, self.mesh, np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest)))))
        gltf, binary = sansar_export._export_render_glb(bpy.context, welded)
        expected = sansar_v3.finish_glb(welded, gltf, binary, exporter_version=sansar_export._addon_version(),
                                       blender_version=bpy.app.version_string)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'plain.glb')
            for size in (1024, 2048, 4096):
                self.assertEqual(sansar_export.export(bpy.context, self.root, path, texture_size=size), [])
                self.assertEqual(Path(path).read_bytes(), expected)

    def test_texture_settings_are_conditional_and_persist_from_the_operator(self):
        self.assertFalse(sansar_textures.matters(self.root, self.g))
        layout = Mock()
        sansar_export.DESIGNBLENDER_PT_sansar_export.draw(type('Panel', (), dict(layout=layout))(), bpy.context)
        self.assertFalse(any(call.args[1] == 'texture_size' for call in layout.prop.call_args_list))
        fabric_look.set_image(self.mat, self.image((1, 1, 1, 1)))
        self.assertTrue(sansar_textures.matters(self.root, self.g))
        self.p.state = 'off'
        self.assertFalse(sansar_textures.matters(self.root, self.g))
        self.p.state = 'active'
        own = bpy.data.materials.new('Own material')
        self.obj.data.materials[0] = own
        self.assertFalse(sansar_textures.matters(self.root, self.g))
        self.obj.data.materials[0] = self.mat
        layout.reset_mock()
        sansar_export.DESIGNBLENDER_PT_sansar_export.draw(type('Panel', (), dict(layout=layout))(), bpy.context)
        self.assertTrue(any(call.args[1] == 'texture_size' for call in layout.prop.call_args_list))
        self.assertEqual(bpy.context.scene.designblender_sansar.texture_size, '2048')
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(bpy.ops.designblender.export_sansar(filepath=os.path.join(folder, 'op.glb'), texture_size='1024'), {'FINISHED'})
            self.assertEqual(bpy.context.scene.designblender_sansar.texture_size, '1024')
        with self.assertRaisesRegex(sansar.ExportError, '1024'):
            sansar_export.export(bpy.context, self.root, 'unused.glb', texture_size=512)

    def emission_bake(self, mat, uv, size=64):
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        layer = self.obj.data.uv_layers.get('Bake') or self.obj.data.uv_layers.new(name='Bake')
        # The source mesh triangles and export triangles have the same corner order.
        layer.data.foreach_set('uv', uv.ravel().astype(np.float32))
        self.obj.data.uv_layers.active = layer
        layer.active_render = True
        self.obj.select_set(True)
        bpy.context.view_layer.objects.active = self.obj
        tree = mat.node_tree
        surface = fabric_look.node(mat, fabric_look.SURFACE)
        emission = tree.nodes.new('ShaderNodeEmission')
        source = surface.inputs['Base Color'].links[0].from_socket
        tree.links.new(source, emission.inputs['Color'])
        output = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL')
        tree.links.new(emission.outputs[0], output.inputs['Surface'])
        image = bpy.data.images.new('Reference', width=size, height=size, float_buffer=True)
        image.colorspace_settings.name = 'Linear Rec.709'
        target = tree.nodes.new('ShaderNodeTexImage')
        target.image = image
        tree.nodes.active = target
        bpy.ops.object.bake(type='EMIT', margin=0, use_clear=True)
        return np.array(image.pixels[:]).reshape(size, size, 4)

    def test_slanted_tinted_print_and_overlapping_rotated_alpha_graphics_match_blender(self):
        image = self.image((0, 0, 0, 1), floating=True, size=16)
        pixels = np.ones((16, 16, 4), np.float32)
        pixels[..., 0] = np.linspace(0.1, 0.9, 16)[None, :]
        pixels[..., 1] = np.linspace(0.2, 0.7, 16)[:, None]
        pixels[..., 2] = 0.4
        pixels[..., 3] = 0.1  # fabric alpha is ignored
        image.pixels.foreach_set(pixels.ravel())
        fabric_look.set_image(self.mat, image)
        fabric_look.set_width(self.mat, 0.4)
        mapping = fabric_look.node(self.mat, fabric_look.MAPPING)
        mapping.inputs['Location'].default_value = (0.1, -0.2, 0)
        mapping.inputs['Rotation'].default_value = (0, 0, 0.31)
        for color, center, rotation in [((0.8, 0.1, 0.3, 0.4), (0.25, 0.3), 0.3),
                                        ((0.1, 0.9, 0.2, 0.6), (0.29, 0.32), -0.4),
                                        ((0.8, 0.2, 0.9, 0.8), (-0.06, 0.2), 0.2)]:
            image = self.image(color, floating=True)
            key = graphic_look.link_image(self.root, self.g, image)
            graphic = graphics.add_graphic(self.g, self.p.id, key)
            graphic.position, graphic.rotation = center, rotation
            graphic.width, graphic.height = 0.32, 0.35
        store.save(self.root, self.g)
        welded = sansar_v3.prepare(self.g, self.mesh, np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest)))))
        looks, warnings, _ = sansar_textures.read(self.root, self.g, self.mesh.pieces)
        self.assertEqual(warnings, [])
        atlas = texture_bake.bake([self.p], self.mesh.rest[self.mesh.triangles], self.mesh.triangle_piece,
                                  welded.corner_uvs, looks, 1024)
        reference = self.emission_bake(self.mat, welded.corner_uvs)
        # Compare centers well inside the panel and artwork, away from footprint-dependent edges.
        for x, y in [(28, 28), (30, 32), (10, 20), (40, 50), (5, 15)]:
            actual = texture_bake.to_linear(atlas[y * 16 + 8, x * 16 + 8] / 255)
            np.testing.assert_allclose(actual, reference[y, x, :3], atol=0.018, err_msg=f'pixel {x}, {y}')

    def test_placed_nonsquare_repeat_matches_blender(self):
        image = bpy.data.images.new('Check', 32, 16, float_buffer=True)
        y, x = np.mgrid[:16, :32]
        pixels = np.ones((16, 32, 4), np.float32)
        pixels[..., 0] = .5 + .4 * np.sin(x * np.pi / 16)
        pixels[..., 1] = .5 + .4 * np.cos(y * np.pi / 8)
        image.pixels.foreach_set(pixels.ravel())
        image.update()
        fabric_look.set_image(self.mat, image)
        fabric_look.set_width(self.mat, .32)
        self.p.print_x, self.p.print_y, self.p.print_angle = .061, -.017, -.89
        store.save(self.root, self.g)
        welded = sansar_v3.prepare(self.g, self.mesh, np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest)))))
        atlas = texture_bake.bake([self.p], self.mesh.rest[self.mesh.triangles], self.mesh.triangle_piece,
                                  welded.corner_uvs, [self.look()], 1024)
        reference = self.emission_bake(self.mat, welded.corner_uvs)
        for x, y in [(28, 28), (30, 32), (10, 20), (40, 50), (5, 15)]:
            actual = texture_bake.to_linear(atlas[y * 16 + 8, x * 16 + 8] / 255)
            np.testing.assert_allclose(actual, reference[y, x, :3], atol=.018, err_msg=f'pixel {x}, {y}')

    def test_image_encodings_and_alpha_modes_match_blender(self):
        # Exercise actual shader color conversion, rather than assuming how Image.pixels behaves.
        welded = sansar_v3.prepare(self.g, self.mesh, np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest)))))
        with tempfile.TemporaryDirectory() as folder:
            for floating, space, alpha in [(False, 'sRGB', 'STRAIGHT'), (True, 'sRGB', 'STRAIGHT'),
                                            (False, 'Linear Rec.709', 'STRAIGHT'), (True, 'Linear Rec.709', 'STRAIGHT'),
                                            (False, 'Non-Color', 'STRAIGHT'), (True, 'Non-Color', 'STRAIGHT')]:
                with self.subTest(floating=floating, space=space, alpha=alpha):
                    image = self.image((0.32, 0.16, 0.08, 1), space, floating)
                    image.alpha_mode = alpha
                    fabric_look.set_image(self.mat, image)
                    look = self.look()
                    expected = texture_bake.colors(look, self.p, np.array([[0.25, 0.3]]), 0.001)[0]
                    actual = self.emission_bake(self.mat, welded.corner_uvs, 16)[5, 5, :3]
                    np.testing.assert_allclose(expected, actual, atol=0.003)
            for floating, space, alpha in [(False, 'sRGB', 'STRAIGHT'), (True, 'sRGB', 'STRAIGHT'),
                                            (False, 'sRGB', 'PREMUL'), (False, 'Non-Color', 'PREMUL'),
                                            (False, 'Linear Rec.709', 'PREMUL'), (True, 'Linear Rec.709', 'PREMUL'),
                                            (False, 'Non-Color', 'STRAIGHT'), (True, 'Non-Color', 'PREMUL'),
                                            (True, 'Non-Color', 'CHANNEL_PACKED'), (True, 'Non-Color', 'NONE')]:
                with self.subTest(artwork=True, floating=floating, space=space, alpha=alpha):
                    fabric_look.set_image(self.mat, None)
                    image = self.image((0.32, 0.16, 0.08, 0.5), space, floating)
                    image.alpha_mode = alpha
                    key = graphic_look.link_image(self.root, self.g, image)
                    self.p.graphics.clear()
                    graphic = graphics.add_graphic(self.g, self.p.id, key)
                    graphic.position, graphic.width, graphic.height = (0.25, 0.3), 2, 2
                    store.save(self.root, self.g)
                    expected = texture_bake.colors(self.look(), self.p, np.array([[0.25, 0.3]]), 0.001)[0]
                    actual = self.emission_bake(self.mat, welded.corner_uvs, 16)[5, 5, :3]
                    np.testing.assert_allclose(expected, actual, atol=0.003)
            self.p.graphics.clear()
            store.save(self.root, self.g)
            image = self.image((0.32, 0.16, 0.08, 1), 'Linear Rec.709', True)
            image.filepath_raw = os.path.join(folder, 'float.exr')
            image.file_format = 'OPEN_EXR'
            image.save()
            loaded = bpy.data.images.load(image.filepath_raw)
            self.assertTrue(loaded.is_float)
            fabric_look.set_image(self.mat, loaded)
            np.testing.assert_allclose(self.look().image.levels[0][0, 0, :3], (0.32, 0.16, 0.08), atol=0.001)
            # A packed file remains readable after its source file disappears.
            image = self.image((0.32, 0.16, 0.08, 1), 'sRGB')
            image.filepath_raw = os.path.join(folder, 'packed.png')
            image.file_format = 'PNG'
            image.save()
            loaded = bpy.data.images.load(image.filepath_raw)
            loaded.pack()
            os.remove(image.filepath_raw)
            fabric_look.set_image(self.mat, loaded)
            np.testing.assert_allclose(self.look().image.levels[0][0, 0, :3], texture_bake.to_linear(np.array(image.pixels[:4])[:3]), atol=0.003)
