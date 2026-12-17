# SPDX-License-Identifier: Apache-2.0
"""Mixing a texture bake and instanced mesh fittings in the same GLB."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import (button_mesh, finished_mesh, game_bake, hardware_mesh, outfit, sansar_choices, sansar_export,
                                   sansar_light, sansar_meshes, sansar_textures, shape_object, state, store, surface_parts)
from designblender.core import buttons, colorways, document, hardware, layers, stitches
from designblender.export import sansar_glb, sansar_v3_check, texture_bake
from blender.test_finished_mesh import flat_panels
from blender.test_hardware import source_mesh
from blender.test_sansar_export import _datablock_counts
from samples import add_rectangle
from sansar_file import Cloth, client_pose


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

    def stud(self):
        source = source_mesh().data
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        hardware.add(self.g, self.panel.id, key, (.09, .12), 'Pin', lift=.004)
        store.save(self.root, self.g)
        return source

    def textured_stud(self, channel='Color'):
        tree = self.stud().materials[0].node_tree
        tex = tree.nodes.new('ShaderNodeTexImage')
        tex.image = bpy.data.images.new('Engraving', width=4, height=4, alpha=True)
        tex.image.pixels[:] = [1., 0., 0., 1., 1., 0., 0., .25] * 8
        tex.image.update()
        shader = game_bake.principled(tree)
        shader.inputs['Base Color'].default_value = (.6, .2, .1, 1)
        tree.links.new(tex.outputs[channel], shader.inputs['Base Color'])
        return tex, shader

    def part_material(self, node=1):
        mesh = self.doc['meshes'][self.doc['nodes'][node]['mesh']]
        return self.doc['materials'][mesh['primitives'][0]['material']]

    def test_mirrored_root_and_exposed_lining_match_preview_on_reimport(self):
        (lining,), _ = layers.add_layer(self.g, [self.panel.id], [self.panel.outline[0].id], outside=False)
        lining.placement = document.Placement(location=(0, 0, -.001))
        source = self.stud()
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        hardware.add(self.g, lining.id, key, (.09, .12), 'LiningBack', side='back', lift=.0004, rotation=.34)
        store.save(self.root, self.g)
        shape_object.sync(self.root, self.g)
        for scale in (1, -1):
            self.root.scale.x = scale
            bpy.context.view_layer.update()
            surface_parts.refresh(self.root, self.g)
            bpy.context.view_layer.update()
            preview = {o.name: np.array(o.matrix_world) for o in hardware_mesh.instances(self.root)}
            self.assertAlmostEqual(preview['Pin'][2, 3], scale * .004)
            self.assertAlmostEqual(preview['LiningBack'][2, 3], -.001 - scale * .0004)
            self.export(facing='+Y')
            before = set(bpy.data.objects)
            self.assertEqual(bpy.ops.import_scene.gltf(filepath=str(self.path)), {'FINISHED'})
            imported = {o.name.partition('.')[0]: o for o in set(bpy.data.objects) - before}
            for name, matrix in preview.items():
                np.testing.assert_allclose(np.array(imported[name].matrix_world), matrix, atol=1e-6)

    def test_translated_new_material_names_work_for_buttons_and_simplified_hardware(self):
        mat = self.stud().materials[0]
        game_bake.principled(mat.node_tree).inputs['Coat Weight'].default_value = .5
        button = buttons.add(self.g, self.panel.id, (.05, .1), color=(.2, .4, .6))
        store.save(self.root, self.g)
        prefs = bpy.context.preferences.view
        self.addCleanup(setattr, prefs, 'use_translate_new_dataname', prefs.use_translate_new_dataname)
        self.addCleanup(setattr, prefs, 'language', prefs.language)
        prefs.language = 'fr_FR'
        prefs.use_translate_new_dataname = True
        button_mesh.refresh(self.root, self.g)
        self.export()
        by_name = {p['name']: p['node'] for p in self.ext['parts']}
        self.assertEqual(set(by_name), {'Pin', button.id})
        pbr = self.part_material(by_name[button.id])['pbrMetallicRoughness']
        np.testing.assert_allclose(pbr['baseColorFactor'][:3], button.color)
        self.assertAlmostEqual(pbr['roughnessFactor'], button_mesh.ROUGHNESS)
        self.assertTrue(any(mat.name in w and 'simplified' in w for w in self.warnings))

    def test_texture_size_draw_does_not_build_thread(self):
        self.stud()
        stitch = stitches.add_stitch(self.g, [e.id for e in self.panel.outline], rows=4)
        with patch.object(stitches, 'segments', side_effect=AssertionError('built thread on redraw')):
            self.assertTrue(sansar_textures.matters(self.root, self.g))
            stitch.offset = 10
            self.assertFalse(sansar_textures.matters(self.root, self.g))
            stitch.offset = .004
            self.panel.state = 'off'
            self.assertFalse(sansar_textures.matters(self.root, self.g))

    def test_lost_image_after_reopen_warns_and_uses_shader_color(self):
        tex, _ = self.textured_stud()
        tex.image.filepath_raw = str(self.path.with_suffix('.png'))
        tex.image.file_format = 'PNG'
        tex.image.save()
        tex.image.filepath = str(self.path.with_name('missing.png'))
        path = str(self.path.with_suffix('.blend'))
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        self.root = state.root(bpy.context)
        self.assertEqual(tuple(bpy.data.images['Engraving'].size), (0, 0))
        self.export()
        self.assertTrue(any('Stud metal' in w and 'Engraving' in w for w in self.warnings))
        pbr = self.part_material()['pbrMetallicRoughness']
        np.testing.assert_allclose(pbr['baseColorFactor'], [.6, .2, .1, 1])
        self.assertNotIn('baseColorTexture', pbr)

    def test_image_alpha_as_base_color_does_not_turn_into_rgb(self):
        self.textured_stud('Alpha')
        self.export()
        self.assertTrue(any('Stud metal' in w and 'simplified' in w for w in self.warnings))
        self.assertFalse(self.doc.get('images'))

    def test_alpha_threshold_preserves_cutout_and_color(self):
        tex, shader = self.textured_stud()
        tree = tex.id_data
        clip = tree.nodes.new('ShaderNodeMath')
        clip.inputs[1].default_value = .33
        tree.links.new(tex.outputs['Alpha'], clip.inputs[0])
        tree.links.new(clip.outputs[0], shader.inputs['Alpha'])
        for operation, cutoff in [('GREATER_THAN', .33), ('ROUND', .5)]:
            with self.subTest(operation=operation):
                clip.operation = operation
                self.export()
                self.assertFalse(any('simplified' in w for w in self.warnings))
                mat = self.part_material()
                self.assertEqual(mat['alphaMode'], 'MASK')
                self.assertAlmostEqual(mat.get('alphaCutoff', .5), cutoff)
                self.assertIn('baseColorTexture', mat['pbrMetallicRoughness'])
                self.assertEqual(len(self.doc['images']), 1)

    def test_bright_emission_simplifies_without_failing_export(self):
        mat = self.stud().materials[0]
        shader = game_bake.principled(mat.node_tree)
        shader.inputs['Emission Strength'].default_value = 1
        shader.inputs['Emission Color'].default_value = (2.5, .3, 0, 1)
        self.export()
        self.assertTrue(any(mat.name in w and 'simplified' in w for w in self.warnings))
        self.assertEqual(self.doc['extensionsUsed'], [sansar_glb.EXTENSION])

    def test_named_colorway_splits_shared_button_slot_for_parts_and_bake(self):
        first, second = [buttons.add(self.g, self.panel.id, (x, .12), color=(1, 0, 0)) for x in (.07, .12)]
        contrast = colorways.add(self.g, 'Contrast')
        contrast.colors[second.id] = (.1, .75, .1)
        store.save(self.root, self.g)
        button_mesh.refresh(self.root, self.g)
        obj = button_mesh.find(self.root)
        shader = game_bake.principled(obj.material_slots[0].material.node_tree)
        shader.inputs['Metallic'].default_value = .94
        shader.inputs['Roughness'].default_value = .23
        self.export(colorway=contrast.id)
        for part in self.ext['parts']:
            pbr = self.part_material(part['node'])['pbrMetallicRoughness']
            wanted = first.color if part['name'] == first.id else contrast.colors[second.id]
            np.testing.assert_allclose(pbr['baseColorFactor'][:3], wanted)
            self.assertAlmostEqual(pbr['metallicFactor'], .94)
            self.assertAlmostEqual(pbr['roughnessFactor'], .23)
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        named = colorways.at_colorway(self.g, contrast.id)
        looks, _, _ = sansar_textures.read(self.root, named, [self.panel.id])
        (_, colors), = looks[0].details
        self.assertTrue(np.any(np.isclose(colors, (.1, .75, .1, .23, .94)).all(axis=1)))
        self.assertEqual(len(obj.material_slots), 3)

    def test_named_colorway_joins_colors_but_keeps_distinct_finishes(self):
        brass = buttons.add(self.g, self.panel.id, (.07, .12), color=(1, 0, 0))
        plastic = buttons.add(self.g, self.panel.id, (.12, .12), color=(0, 0, 1))
        green = colorways.add(self.g, 'Green')
        green.colors[brass.id] = green.colors[plastic.id] = (.1, .75, .1)
        store.save(self.root, self.g)
        button_mesh.refresh(self.root, self.g)
        obj = button_mesh.find(self.root)
        shader = game_bake.principled(obj.material_slots[0].material.node_tree)
        shader.inputs['Metallic'].default_value = .94
        self.export(colorway=green.id)
        by_name = {p['name']: self.part_material(p['node'])['pbrMetallicRoughness'] for p in self.ext['parts']}
        self.assertAlmostEqual(by_name[brass.id]['metallicFactor'], .94)
        self.assertEqual(by_name[plastic.id]['metallicFactor'], 0)
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        named = colorways.at_colorway(self.g, green.id)
        looks, _, _ = sansar_textures.read(self.root, named, [self.panel.id])
        (triangles, colors), = looks[0].details
        faces = np.isclose(colors[:, :3], green.colors[brass.id]).all(axis=1)
        x = triangles[faces, :, 0].mean(axis=1)
        self.assertTrue((x < .1).any() and (x > .1).any())
        np.testing.assert_allclose(colors[faces, 4], np.where(x < .1, .94, 0))

    def test_unused_custom_byte_color_is_omitted_only_from_part_copy(self):
        source = self.stud()
        source.attributes.new('_detail', 'BYTE_COLOR', 'POINT')
        self.export()
        attrs = self.doc['meshes'][1]['primitives'][0]['attributes']
        self.assertNotIn('_DETAIL', attrs)
        self.assertIn('TEXCOORD_0', attrs)
        self.assertIn('_detail', source.attributes)

    def test_shared_mesh_only_spreads_the_large_copy_and_passes_the_checker(self):
        source = self.stud()
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        hardware.add(self.g, self.panel.id, key, (.09, .12), 'Plate', scale=(-8, 10, 1), rotation=.7)
        buttons.add(self.g, self.panel.id, (.12, .24), diameter=.012)
        store.save(self.root, self.g)
        self.export()
        stud, plate, button = [p['anchor'] for p in self.ext['parts']]
        self.assertEqual(len(stud['particles']), 3)
        self.assertEqual(len(button['particles']), 3)
        self.assertGreater(len(plate['particles']), 3)
        self.assertEqual(plate['particles'][:3], stud['particles'])
        self.assertEqual(plate['posWeights'][:3], stud['posWeights'])
        self.assertFalse(any(plate['posWeights'][3:]))

    def fine_panel(self):
        self.g = document.new_garment('Panel')
        self.g.particle_distance = .01
        self.panel = add_rectangle(self.g, 'Panel', .16, .16)
        self.panel.placement = document.Placement()
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        shape_object.sync(self.root, self.g)

    def test_narrow_bar_reaches_along_staggered_rows_across_a_diagonal_ridge(self):
        self.fine_panel()
        bar = bpy.data.meshes.new('Bar')
        bar.from_pydata([(-.03, -.003, 0), (.03, -.003, 0), (.03, .003, 0), (-.03, .003, 0)], [], [(0, 1, 2, 3)])
        key = hardware_mesh.link_mesh(self.root, self.g, bar)
        for y in (.082, .0815):
            hardware.add(self.g, self.panel.id, key, (.082, y), 'Bar')
        store.save(self.root, self.g)
        self.export(facing='+Y')
        cloth = Cloth(self.path.read_bytes())
        xy = cloth.positions[:, :2]
        # Fold the two rows on either side of the closest particle up by 75 degrees.
        normal = np.array([np.sqrt(3)/2, .5])
        step = .01 * np.sqrt(3)/2
        peak = np.argmin(np.linalg.norm(xy - (.082, .082), axis=1))
        distance = (xy - xy[peak]) @ normal
        angle = np.deg2rad(75)
        moved = cloth.positions.copy()
        moved[:, :2] -= np.outer(np.clip(distance, -step, step) * (1 - np.cos(angle)), normal)
        moved[:, 2] += np.maximum(0, step - abs(distance)) * np.sin(angle)
        self.assertEqual(len(self.ext['parts']), 2)
        for part in self.ext['parts']:
            anchor = part['anchor']
            self.assertGreater(np.ptp(xy[anchor['particles'], 0]), .045)
            node = sansar_v3_check._transform(self.doc['nodes'][part['node']], 'Bar')
            # The node uses glTF Y up.
            pose = client_pose(anchor, cloth.positions[:, [0, 2, 1]] * (1, 1, -1), node,
                               moved[:, [0, 2, 1]] * (1, 1, -1))
            self.assertGreater(pose[1, 1], np.cos(np.deg2rad(10)))

    def test_buttons_the_size_of_a_mesh_edge_all_stay_on_their_own_face(self):
        self.fine_panel()
        for x in (.053, .063, .073, .083, .093):
            buttons.add(self.g, self.panel.id, (x, .079), diameter=.01)
        buttons.add(self.g, self.panel.id, (.113, .079), diameter=.0101)
        store.save(self.root, self.g)
        self.export()
        sizes = [len(p['anchor']['particles']) for p in self.ext['parts']]
        self.assertEqual(sizes[:-1], [3] * 5)
        self.assertGreater(sizes[-1], 3)

    def test_loose_geometry_does_not_enlarge_a_stud_or_its_supplied_light_mesh(self):
        stud = self.stud()
        loose = bpy.data.meshes.new('Stud with construction edge')
        loose.from_pydata([(-.003, -.003, 0), (.003, -.003, 0), (.003, .003, 0), (-.003, .003, 0),
                           (.06, 0, 0), (.07, 0, 0), (-.06, 0, 0)], [(4, 5)], [(0, 1, 2, 3)])
        stud.designblender_light_mesh = loose
        key = hardware_mesh.link_mesh(self.root, self.g, loose)
        hardware.add(self.g, self.panel.id, key, (.09, .12), 'Stud')
        store.save(self.root, self.g)
        access = self.export()
        light, original = self.ext['parts']
        self.assertEqual(light['anchor'], original['anchor'])
        self.assertEqual(len(original['anchor']['particles']), 3)
        prim, = self.doc['meshes'][self.doc['nodes'][original['node']]['mesh']]['primitives']
        self.assertEqual(len(access.read(prim['attributes']['POSITION'])), 4)

    def test_unreduced_copies_share_one_measurement_with_the_automatic_target_and_bake(self):
        bpy.ops.mesh.primitive_circle_add(vertices=128, radius=.008, fill_type='TRIFAN')
        source = bpy.context.object.data
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        for x in (.05, .09, .13):
            item = hardware.add(self.g, self.panel.id, key, (x, .12), 'Disc')
        store.save(self.root, self.g)
        for baked in (False, True):
            if baked:
                self.root[sansar_choices._KEY] = {item.id: 'BAKED'}
            with patch.object(sansar_light, 'face_bounds', wraps=sansar_light.face_bounds) as measure:
                self.export()
            self.assertEqual(len(self.ext['parts']), 2 if baked else 3)
            measure.assert_called_once()

    def test_light_copies_keep_the_outline_texture_and_slots_without_editing_the_stud(self):
        source = source_mesh(2000).data
        source.materials.append(bpy.data.materials.new('Enamel'))
        for face in source.polygons[:800]:
            face.material_index = 1
        before = source.copy()
        self.addCleanup(bpy.data.meshes.remove, before)
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        for i, scale in enumerate([1, 1, 3]):
            hardware.add(self.g, self.panel.id, key, (.05, .06 + .07*i), 'Stud', scale=(scale,)*3)
        store.save(self.root, self.g)
        report = {}
        with patch.object(sansar_light, 'reduce', wraps=sansar_light.reduce) as reduce:
            preview = sansar_meshes.part_totals(bpy.context.scene, self.root)
            self.assertTrue(preview['garments'][0]['estimated'])
            reduce.assert_not_called()
            access = self.export(part_report=report)
        self.assertEqual(reduce.call_count, 2)
        small, copy, large = [node['mesh'] for node in self.doc['nodes'][1:]]
        self.assertEqual(small, copy)
        self.assertNotEqual(small, large)
        self.assertEqual(report['total'], 2*148 + 256)
        for i, target in ((small, 148), (large, 256)):
            prims = self.doc['meshes'][i]['primitives']
            materials = {self.doc['materials'][p['material']]['name'] for p in prims}
            self.assertEqual(materials, {'Stud metal', 'Enamel'})
            self.assertLessEqual(sum(len(access.read(p['indices'])) // 3 for p in prims), target)
            positions = []
            for prim in prims:
                attrs = prim['attributes']
                pos = access.read(attrs['POSITION'])
                positions.extend(pos)
                uv = access.read(attrs['TEXCOORD_0'])
                np.testing.assert_allclose(uv, pos[:, [0, 2]] / .012 + .5, atol=1e-6)
            np.testing.assert_allclose(np.ptp(positions, axis=0), [.012, .004, .012], rtol=.06)
        self.assertTrue(hardware_mesh._same(before, source))
        self.assertEqual(list(before.materials), list(source.materials))

    def test_uv_poles_and_a_tiny_inlay_survive_reduction(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=.006)
        mesh = bpy.context.object.data
        mesh.materials.append(bpy.data.materials.new('Brass'))
        mesh.materials.append(bpy.data.materials.new('Enamel'))
        mesh.polygons[0].material_index = 1
        reduced = sansar_light.reduce(mesh, 148)
        self.assertLessEqual(len(reduced.faces), 148)
        self.assertEqual(set(reduced.slots), {0, 1})
        (_, uv), = reduced.uvs
        self.assertTrue(np.isfinite(uv).all())
        self.assertLess(np.ptp(uv[:, :, 0], axis=1).max(), .5)
        np.testing.assert_allclose(np.ptp(reduced.points, axis=0), .012, rtol=.07)

    def export_fitting(self, source):
        source.materials.append(self.stud_material())
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        hardware.add(self.g, self.panel.id, key, (.09, .12), 'Stud')
        store.save(self.root, self.g)
        access = self.export()
        prim, = self.doc['meshes'][self.doc['nodes'][1]['mesh']]['primitives']
        faces = access.read(prim['indices']).reshape(-1, 3)
        return {name: access.read(index)[faces] for name, index in prim['attributes'].items()}

    def stud_material(self):
        mat = bpy.data.materials.new('Pattern')
        tree = mat.node_tree
        tex = tree.nodes.new('ShaderNodeTexImage')
        tex.image = bpy.data.images.new('Bands', width=8, height=8)
        tex.image.pixels[:] = [1, 0, 0, 1]*32 + [0, 1, 0, 1]*32
        tex.image.update()
        tree.links.new(tex.outputs['Color'], game_bake.principled(tree).inputs['Base Color'])
        return mat

    def test_repeated_uv_islands_keep_the_whole_texture_on_every_face(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=.006)
        mesh = bpy.context.object.data
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.reset()
        bpy.ops.object.mode_set(mode='OBJECT')
        uv = self.export_fitting(mesh)['TEXCOORD_0']
        a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        np.testing.assert_allclose(np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]), 1)
        self.assertIn('baseColorTexture', self.part_material()['pbrMetallicRoughness'])
        self.assertTrue(any('UVs' in w for w in self.warnings))
        row, = sansar_meshes.part_totals(bpy.context.scene, self.root)['garments']
        self.assertFalse(row['estimated'])
        self.assertEqual(row['triangles'], len(uv))
        mesh.uv_layers.remove(mesh.uv_layers.active)
        mesh.update()
        bpy.context.view_layer.update()
        row, = sansar_meshes.part_totals(bpy.context.scene, self.root)['garments']
        self.assertTrue(row['estimated'])
        self.assertEqual(row['triangles'], 148)

    def test_reduced_sharp_rim_keeps_wall_uvs_and_cap_normals_separate(self):
        bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=.006, depth=.002)
        mesh = bpy.context.object.data
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=.7)
        attrs = self.export_fitting(mesh)
        pos, uv, normal = (attrs[key] for key in ('POSITION', 'TEXCOORD_0', 'NORMAL'))
        self.assertLessEqual(len(pos), 148)
        walls = np.ptp(pos[:, :, 1], axis=1) > 0
        self.assertTrue(walls.any() and (~walls).any())
        self.assertLess(np.ptp(uv[walls, :, 0], axis=1).max(), .1)
        self.assertLessEqual(uv[walls, :, 1].max(), .5)
        self.assertGreaterEqual(uv[~walls, :, 1].min(), .5)
        np.testing.assert_allclose(normal[~walls, :, 1], np.sign(pos[~walls, :, 1]), atol=1e-4)
        np.testing.assert_allclose(normal[walls, :, 1], 0, atol=1e-4)

    def test_reduction_carries_custom_normals_into_the_glb(self):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=.006)
        mesh = bpy.context.object.data
        mesh.shade_smooth()
        mesh.normals_split_custom_set([(0.6, 0, 0.8)] * len(mesh.loops))
        normals = self.export_fitting(mesh)['NORMAL']
        self.assertLessEqual(len(normals), 148)
        np.testing.assert_allclose(normals, np.broadcast_to((.6, .8, 0), normals.shape), atol=.001)

    def test_redrawing_after_target_edits_and_baking_never_queues_a_reduction(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=192, ring_count=96, radius=.006)
        mesh = bpy.context.object.data
        key = hardware_mesh.link_mesh(self.root, self.g, mesh)
        hardware.add(self.g, self.panel.id, key, (.09, .12), 'Stud')
        store.save(self.root, self.g)
        with patch.object(sansar_light, 'reduce') as reduce, patch.object(bpy.app.timers, 'register') as queue:
            for target in range(145, 139, -1):
                mesh.designblender_part_target = target
                totals = sansar_meshes.part_totals(bpy.context.scene, self.root)
                self.assertEqual(totals['total'], target)
                self.assertTrue(totals['garments'][0]['estimated'])
            bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
            self.assertEqual(sansar_meshes.part_totals(bpy.context.scene, self.root)['total'], 0)
            reduce.assert_not_called()
            queue.assert_not_called()

    def test_scaled_and_native_sizes_choose_the_same_target_at_each_boundary(self):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=.025)
        scaled = bpy.context.object
        for size, target, below in ((.01, 148, 100), (.02, 256, 148), (.04, 512, 256)):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=size/2)
            native = bpy.context.object
            scaled.scale = (size/.05,)*3
            for obj in (scaled, native):
                self.assertEqual(sansar_light.choice(obj.data, tuple(obj.scale), {})[1], target)
            self.assertEqual(sansar_light.choice(native.data, (.999,)*3, {})[1], below)

    def test_empty_light_mesh_warns_and_uses_the_selected_target(self):
        mesh = source_mesh(2000).data
        mesh.designblender_part_target = 84
        light = source_mesh(12).data
        mesh.designblender_light_mesh = light
        light.clear_geometry()
        key = hardware_mesh.link_mesh(self.root, self.g, mesh)
        hardware.add(self.g, self.panel.id, key, (.07, .07), 'Crest')
        store.save(self.root, self.g)
        report = {}
        self.export(part_report=report)
        self.assertEqual(report['total'], 84)
        self.assertTrue(any(light.name in w and 'no faces' in w and 'Triangle Target' in w for w in self.warnings))

    def test_outfit_budget_follows_visible_finish_and_respects_ignore(self):
        self.stud()
        other, vest, _ = flat_panels()
        buttons.add(other, other.pieces[0].id, (.05, .09))
        store.save(vest, other)
        bpy.context.scene.designblender.garment = self.root
        outfit.choose(self.root, vest, 'STILL')
        finished_mesh.create(vest, other)
        finish = finished_mesh.find(vest)
        for mode, hidden, total in [('STILL', False, 154), ('SIMULATE', False, 154),
                                    ('STILL', True, 6), ('IGNORE', False, 6)]:
            with self.subTest(mode=mode, hidden=hidden):
                outfit.choose(self.root, vest, mode)
                finish.hide_set(hidden)
                self.assertEqual(sansar_meshes.part_totals(bpy.context.scene, self.root)['total'], total)
                report = {}
                self.export(part_report=report)
                self.assertEqual(report['total'], total)

    def test_supplied_mesh_wins_over_target_and_baking_uses_the_original(self):
        source = source_mesh(2000).data
        source.designblender_part_target = 84
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        hardware.add(self.g, self.panel.id, key, (.07, .07), 'Crest')
        store.save(self.root, self.g)
        report = {}
        self.export(part_report=report)
        self.assertEqual(report['total'], 84)
        light = source_mesh(12).data
        light.materials[0] = bpy.data.materials.new('Polished')
        source.designblender_light_mesh = light
        self.export(part_report=report)
        self.assertEqual(report['total'], 10)
        self.assertEqual(self.part_material()['name'], 'Polished')
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        self.export(part_report=report)
        self.assertEqual(report['total'], 0)
        baked = self.path.read_bytes()
        source.designblender_light_mesh = None
        self.root.designblender_part_budget = 0
        self.export()
        self.assertEqual(self.path.read_bytes(), baked)

    def test_budget_warns_by_combined_cost_and_counts_only_worn_garments(self):
        source = source_mesh().data
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        for i, name in enumerate(('Ring', 'Stud', 'Stud', 'Stud', 'Pin', 'Pin', 'Clasp')):
            hardware.add(self.g, self.panel.id, key, (.04, .03 + .035*i), name)
        store.save(self.root, self.g)
        self.assertEqual(self.root.designblender_part_budget, 4000)
        self.root.designblender_part_budget = 30
        other, lining, _ = flat_panels()
        buttons.add(other, other.pieces[0].id, (.05, .09))
        store.save(lining, other)
        lining.designblender_button_sides = 10
        bpy.context.scene.designblender.garment = self.root
        outfit.choose(self.root, lining, 'STILL')
        report = {}
        self.export(part_report=report)
        self.assertEqual(report, sansar_meshes.part_totals(bpy.context.scene, self.root))
        self.assertEqual(report['total'], 42 + 88)
        self.assertEqual(sorted(g['triangles'] for g in report['garments']), [42, 88])
        warning, = [w for w in self.warnings if 'budget' in w]
        self.assertRegex(warning, r'42 part triangles.*30.*Stud .18.*Pin .12.*Simplify.*bake')
        self.assertNotIn('Clasp', warning)
        outfit.choose(self.root, lining, 'IGNORE')
        self.export(part_budget=42, part_report=report)
        self.assertEqual(report['total'], 42)
        self.assertFalse(any('budget' in w for w in self.warnings))
        self.assertEqual(self.root.designblender_part_budget, 30)

    def test_export_without_parts_ignores_all_part_settings(self):
        self.export()
        original = self.path.read_bytes()
        self.root.designblender_button_sides = 8
        self.root.designblender_part_budget = 0
        report = {}
        self.export(part_report=report)
        self.assertEqual(report['total'], 0)
        self.assertEqual(self.path.read_bytes(), original)

    def test_each_copy_counts_towards_the_part_budget(self):
        source = source_mesh(2000).data
        source.uv_layers.remove(source.uv_layers[0])
        key = hardware_mesh.link_mesh(self.root, self.g, source)
        for i in range(3):
            item = hardware.add(self.g, self.panel.id, key, (.03 + .03 * (i % 5), .04 + .04 * (i // 5)))
        store.save(self.root, self.g)
        # The originals exceed the cap but the default light copies fit.
        report = {}
        self.export(part_report=report)
        self.assertEqual(report['total'], 3 * 148)
        self.assertEqual(len(self.ext['parts']), 3)
        # Now keep all 3,996 triangles per copy to exercise the file limit.
        source.designblender_part_target = 4000
        self.path.write_bytes(b'existing garment')
        with self.assertRaisesRegex(sansar_export.ExportError, 'The limit is 10,000'):
            self.export()
        self.assertEqual(self.path.read_bytes(), b'existing garment')
        state.selection.clear()
        state.selection.add(item.id)
        bpy.ops.designblender.sansar_parts(group='HARDWARE', mode='BAKED')
        self.export()
        self.assertEqual(len(self.ext['parts']), 2)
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
