# SPDX-License-Identifier: Apache-2.0
import math
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

import designblender
from designblender.blender import drape_record, fabric_look, graphic_look, pattern_editor, shape_object, state, store
from designblender.core import document, editing, fabrics, graphics
from graphic_samples import arrow_image, fixture


class GraphicsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.root, self.g, self.image = fixture(bpy.context, cut=True)
        self.obj = shape_object.sync(self.root, self.g)

    def material(self):
        return fabric_look.material(self.root, self.g.default_fabric)

    def test_graphic_manipulation_handles_can_be_hidden_under_other_tools(self):
        graphic = self.g.pieces[0].graphics[0]
        shown = pattern_editor.build(self.g, {graphic.id}, None)
        hidden = pattern_editor.build(self.g, {graphic.id}, None, graphic_handles=False)
        self.assertEqual(len(shown.points), len(hidden.points) + 2)
        self.assertEqual(len(shown.lines), len(hidden.lines) + 2)
        self.assertEqual(len(shown.fills), len(hidden.fills))

    def group(self):
        return self.material().node_tree.nodes[graphic_look.GROUP]

    def test_image_users_pruning_missing_deletion_and_json(self):
        image = arrow_image('Only artwork')
        users = image.users
        key = graphic_look.link_image(self.root, self.g, image)
        self.assertEqual(image.users, users + 1)
        graphic = self.g.pieces[0].graphics[0]
        graphic.image = key
        store.save(self.root, self.g)
        self.assertIs(graphic_look.image_for_graphic(self.root, graphic), image)
        self.assertNotIn('filepath', self.root[store.PROPERTY])
        bpy.data.images.remove(image)
        self.assertIsNone(graphic_look.image_for_graphic(self.root, graphic))
        store.save(self.root, self.g)
        graphic.image = None
        store.save(self.root, self.g)
        self.assertNotIn(key, self.root[graphic_look.IMAGES])
        self.assertIsNone(fabric_look.image_for_graphic(self.root, graphic))

    def test_refresh_is_read_only_and_preserves_mesh_drape_and_source(self):
        mesh = self.obj.data
        positions = shape_object.read(self.obj).positions.copy()
        drape_record.restore(mesh, {'graphics-test': 71})
        record = drape_record.read(mesh)
        group = self.group()
        tree = group.node_tree
        source = group.inputs[0].links[0].from_socket
        # Even calling the rebuild function on an unchanged refresh is forbidden.
        with patch.object(graphic_look, '_build', side_effect=AssertionError('Rebuilt unchanged graphics')):
            for _ in range(5):
                fabric_look.refresh(self.root, self.g)
        self.assertIs(group.node_tree, tree)
        self.g.pieces[0].graphics[0].rotation += 0.2
        store.save(self.root, self.g)
        self.assertNotEqual(group.node_tree, tree)
        self.assertEqual(group.inputs[0].links[0].from_socket, source)
        self.assertIs(self.obj.data, mesh)
        self.assertEqual(drape_record.read(mesh), record)
        np.testing.assert_array_equal(shape_object.read(self.obj).positions, positions)
        self.material().node_tree.links.new(source, fabric_look.node(self.material(), fabric_look.SURFACE).inputs['Base Color'])
        self.g.pieces[0].graphics[0].width *= 0.9
        store.save(self.root, self.g)
        self.assertEqual(fabric_look.node(self.material(), fabric_look.SURFACE).inputs['Base Color'].links[0].from_socket, source)
        for piece in self.g.pieces:
            piece.graphics.clear()
        store.save(self.root, self.g)
        self.assertNotIn(graphic_look.GROUP, self.material().node_tree.nodes)
        self.assertEqual(fabric_look.node(self.material(), fabric_look.SURFACE).inputs['Base Color'].links[0].from_socket, source)

    def test_no_surface_and_constant_source_and_edit_mode(self):
        mat = self.material()
        surface = fabric_look.node(mat, fabric_look.SURFACE)
        for p in self.g.pieces:
            p.graphics.clear()
        store.save(self.root, self.g)
        base = surface.inputs['Base Color']
        mat.node_tree.links.remove(base.links[0])
        base.default_value = (0.12, 0.34, 0.56, 1)
        graphics.add_graphic(self.g, self.g.pieces[0].id)
        store.save(self.root, self.g)
        np.testing.assert_allclose(self.group().inputs[0].default_value, (0.12, 0.34, 0.56, 1))
        self.g.pieces[0].graphics.clear()
        store.save(self.root, self.g)
        np.testing.assert_allclose(base.default_value, (0.12, 0.34, 0.56, 1))
        mat.node_tree.nodes.remove(surface)
        graphics.add_graphic(self.g, self.g.pieces[0].id)
        store.save(self.root, self.g)
        self.assertNotIn(graphic_look.GROUP, mat.node_tree.nodes)
        bpy.context.view_layer.objects.active = self.obj
        self.obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        store.save(self.root, self.g)
        self.assertIn(self.root.session_uid, fabric_look._waiting)
        bpy.ops.object.mode_set(mode='OBJECT')
        fabric_look._after_edit_mode()
        self.assertNotIn(self.root.session_uid, fabric_look._waiting)

    def test_duplicate_root_and_fabric_have_separate_groups(self):
        original = self.group().node_tree
        duplicate = self.root.copy()
        bpy.context.collection.objects.link(duplicate)
        child = self.obj.copy()
        child.data = child.data.copy()
        child.parent = duplicate
        bpy.context.collection.objects.link(child)
        work = store.load(duplicate)
        work.pieces[0].graphics[0].position = (0.01, 0.02)
        store.save(duplicate, work)
        mat = fabric_look.material(duplicate, work.default_fabric)
        self.assertNotEqual(mat, self.material())
        self.assertNotEqual(mat.node_tree.nodes[graphic_look.GROUP].node_tree, original)
        self.assertEqual(self.group().node_tree, original)
        other = fabrics.duplicate_fabric(self.g, self.g.default_fabric)
        fabric_look.duplicate(self.root, self.g.fabrics[0], other)
        self.g.pieces[0].fabric = other.id
        store.save(self.root, self.g)
        other_group = fabric_look.material(self.root, other.id).node_tree.nodes[graphic_look.GROUP].node_tree
        self.assertNotEqual(other_group, self.group().node_tree)
        self.assertEqual(len([n for n in other_group.nodes if n.type == 'TEX_IMAGE']), 1)

    def test_shared_material_collects_all_its_fabrics(self):
        other = fabrics.add_fabric(self.g, 'Denim')
        self.g.pieces[1].fabric = other.id
        self.root[fabric_look.MATERIALS][other.id] = self.material()
        store.save(self.root, self.g)
        group = self.group().node_tree
        self.assertEqual(len([n for n in group.nodes if n.type == 'TEX_IMAGE']), 3)
        with patch.object(graphic_look, '_build', side_effect=AssertionError('Rebuilt shared material')):
            fabric_look.refresh(self.root, self.g)

    def test_graphics_only_image_survives_save_without_material_or_mesh(self):
        g = document.new_garment('Graphics only')
        p = editing.add_rectangle(g, 'Piece', (-0.1, -0.1), (0.1, 0.1))
        root = store.create(bpy.context, g)
        image = arrow_image('Only ID property')
        key = graphic_look.link_image(root, g, image)
        graphics.add_graphic(g, p.id, key)
        store.save(root, g)
        self.assertEqual(image.users, 1)
        self.assertNotIn(fabric_look.MATERIALS, root)
        name = root.name
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'graphic-image.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            root = bpy.data.objects[name]
            graphic = store.load(root).pieces[0].graphics[0]
            image = graphic_look.image_for_graphic(root, graphic)
            self.assertEqual(image.name, 'Only ID property')
            self.assertTrue(image.packed_file)
            self.assertEqual(image.users, 1)
            self.assertNotIn(fabric_look.MATERIALS, root)

    def test_pattern_geometry_clips_and_stacks_without_grain(self):
        images = {g.id: graphic_look.image_for_graphic(self.root, g) for p in self.g.pieces for g in p.graphics}
        drawing = pattern_editor.build(self.g, {self.g.pieces[1].graphics[0].id}, None, images=images)
        self.assertEqual(len(drawing.graphics), 3)
        self.assertTrue(any(size == 9 for _, size, _ in drawing.points))
        self.assertTrue(any(size == 10 for _, size, _ in drawing.points))
        for piece, cloth, graphic, _ in drawing.graphics:
            local = graphics.corners(graphic)
            np.testing.assert_allclose(graphics.uv(graphic, local), [(0, 0), (1, 0), (1, 1), (0, 1)], atol=1e-12)
            self.assertEqual(len(cloth) % 3, 0)

    def test_rendered_color_front_back_mirrored_turn_cut_alpha_order_and_clip(self):
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.render.resolution_x, scene.render.resolution_y = 512, 256
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = True
        camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
        bpy.context.collection.objects.link(camera)
        scene.camera = camera
        camera.data.type, camera.data.ortho_scale = 'ORTHO', 1.0
        camera.location = (0, 0, 2)
        mat = self.material()
        tree = mat.node_tree
        # Evaluate the actual graphic group's result without lighting or view transforms.
        emission = tree.nodes.new('ShaderNodeEmission')
        tree.links.new(self.group().outputs[0], emission.inputs['Color'])
        tree.links.new(emission.outputs[0], next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL').inputs['Surface'])
        with tempfile.TemporaryDirectory() as folder:
            def render():
                scene.render.image_settings.file_format = 'OPEN_EXR'
                scene.render.filepath = str(Path(folder, 'colors.exr').resolve())
                bpy.ops.render.render(write_still=True)
                image = bpy.data.images.load(scene.render.filepath, check_existing=False)
                pixels = np.array(image.pixels[:]).reshape(256, 512, 4)
                bpy.data.images.remove(image)
                return pixels

            def sample(pixels, point):
                uv = world_to_camera_view(scene, camera, Vector((*point, 0)))
                return pixels[int(uv.y * 256), int(uv.x * 512)]

            front = render()
            fabric = np.array([0.2, 0.3, 0.4])
            for piece in self.g.pieces[:2]:
                graphic = piece.graphics[0]
                # The first piece was cut: choose image points on its retained half.
                for uv, rgb in [((0.22, 0.22), (1, 0, 0)), ((0.22, 0.78), (0, 0, 1)),
                                ((0.78, 0.22), fabric * 0.5 + (0, 0.5, 0)), ((0.82, 0.78), fabric)]:
                    local = (np.array(uv) - 0.5) * (graphic.width, graphic.height) @ graphics.editing._rotation(graphic.rotation).T + graphic.position
                    if not graphics.on_cloth(piece, local):
                        continue
                    point = editing_table(piece, local)
                    np.testing.assert_allclose(sample(front, point)[:3], rgb, atol=0.025)
            # Both halves of the cut render the same complete image, without restarting it.
            for x in (-0.015, 0.015):
                p = self.g.pieces[0]
                point = editing_table(p, (x, -0.09))
                np.testing.assert_allclose(sample(front, point)[:3], (1, 0, 0), atol=0.025)
            mirrored = self.g.pieces[1]
            for local in [(-0.035, -0.04), (0.225, 0.0)]:
                self.assertLess(sample(front, editing_table(mirrored, local))[3], 0.01)
            np.testing.assert_allclose(sample(front, editing_table(mirrored, (-0.13, 0.105)))[:3], fabric, atol=0.025)
            # A later image covers the earlier one in its own alpha only.
            top = bpy.data.images.new('Top', width=4, height=4, alpha=True)
            top.colorspace_settings.name = 'Non-Color'
            top.pixels.foreach_set(np.tile((1, 0, 1, 0.5), 16).astype(np.float32))
            key = graphic_look.link_image(self.root, self.g, top)
            a = graphics.add_graphic(self.g, mirrored.id, key)
            a.position, a.width, a.height = (0.04, -0.065), 0.04, 0.04
            store.save(self.root, self.g)
            front2 = render()
            np.testing.assert_allclose(sample(front2, editing_table(mirrored, a.position))[:3], (1, 0, 0.5), atol=0.025)
            camera.location.z = -2
            camera.rotation_euler.x = math.pi
            back = render()
            for piece in self.g.pieces:
                local = np.mean([piece.points[e.start] for e in piece.outline], axis=0)
                np.testing.assert_allclose(sample(back, editing_table(piece, local))[:3], fabric, atol=0.025)


def editing_table(piece, local):
    from designblender.core import editing
    return editing.to_table(piece, local)


class GraphicsRegressionTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g = document.new_garment('Graphics regression')
        self.g.particle_distance = 0.1
        self.g.fabrics[0].color = (0.2, 0.3, 0.4)
        self.p = editing.add_rectangle(self.g, 'Cloth', (-0.2, -0.2), (0.2, 0.2))
        self.p.placement = document.Placement()
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        self.image = bpy.data.images.new('Red print', width=4, height=4, alpha=True)
        self.image.colorspace_settings.name = 'Non-Color'
        self.image.pixels.foreach_set(np.tile((1, 0, 0, 1), 16).astype(np.float32))
        key = graphic_look.link_image(self.root, self.g, self.image)
        a = graphics.add_graphic(self.g, self.p.id, key)
        a.width = a.height = 0.8
        store.save(self.root, self.g)
        self.cloth = shape_object.sync(self.root, self.g)
        self.mat = fabric_look.material(self.root, self.g.default_fabric)

    def test_finished_attributes_welded_corners_piece_order_and_old_mesh(self):
        from designblender.blender import finished_mesh
        from test_finished_mesh import flat_panels
        g, root, cloth = flat_panels()
        g.pieces.reverse()  # Material piece order still follows the simulated mesh.
        obj, _ = finished_mesh.create(root, g)
        self.assertIs(shape_object.find(root), cloth)
        self.assertNotIn(shape_object._MARK, obj.data)
        self.assertEqual(obj.data.attributes[shape_object._REST].domain, 'CORNER')
        self.assertEqual(obj.data.attributes[shape_object._PIECE].domain, 'FACE')
        source = shape_object.read(cloth)
        own = np.array([v.value for v in obj.data.attributes[shape_object._PIECE].data])
        rest = np.array([v.vector[:] for v in obj.data.attributes[shape_object._REST].data]).reshape(-1, 3, 2)
        ids = list(cloth.data[shape_object._MARK])
        self.assertEqual(list(obj.data[finished_mesh._PIECES]), ids)
        # The new topology follows the reversed document, but the material follows cloth IDs.
        expected = [ids.index(pid) for pid in [p.id for p in g.pieces]]
        self.assertEqual(set(own), set(expected))
        centers = np.array([np.mean([obj.data.vertices[i].co.x for i in face.vertices]) for face in obj.data.polygons])
        np.testing.assert_array_equal(own, np.where(centers < 0.2, 0, 1))
        np.testing.assert_allclose(rest, source.rest[source.triangles])
        corners = np.array([v.vertex_index for v in obj.data.loops])
        self.assertTrue(any(len(np.unique(rest.reshape(-1, 2)[corners == i], axis=0)) > 1 for i in range(len(obj.data.vertices))))
        # Reordering the simulated mesh's IDs must remap a stale finished mesh too.
        ids = list(cloth.data[shape_object._MARK])
        finished_mesh.refresh_graphics(root, ids[::-1])
        np.testing.assert_array_equal([v.value for v in obj.data.attributes[shape_object._PIECE].data], 1 - own)
        finished_mesh.refresh_graphics(root, ids)
        np.testing.assert_array_equal([v.value for v in obj.data.attributes[shape_object._PIECE].data], own)
        self.assertIs(shape_object.find(root), cloth)

    def test_finished_front_inside_rim_both_engines_zero_and_subdivision(self):
        from designblender.blender import finished_mesh
        from graphic_samples import aim, camera, emission, render
        root = self.root
        obj, _ = finished_mesh.create(root, self.g)
        sub, solid = obj.modifiers
        emission(self.mat)
        scene = bpy.context.scene
        cam = camera(scene, 0.3)
        fabric = self.g.fabrics[0].color
        with tempfile.TemporaryDirectory() as folder:
            for engine in ('CYCLES', 'BLENDER_EEVEE'):
                for density in (0, 1):
                    sub.levels = sub.render_levels = density
                    for thickness in (0.04, 0.001, -0.004, 0.0):
                        solid.thickness = thickness
                        for view, position, target, expected in (
                            ('front', (0, 0, 2), (0, 0, 0), (1, 0, 0)),
                            ('inside', (0, 0, -2), (0, 0, 0), fabric),
                            ('rim', (0, -2, 0), (0, -0.2, 0), fabric),
                        ):
                            if view == 'rim' and thickness == 0:
                                continue
                            with self.subTest(engine=engine, density=density, thickness=thickness, view=view):
                                aim(cam, position, target)
                                cam.data.ortho_scale = abs(thickness) * 4 if view == 'rim' else 0.3
                                pixels = render(scene, folder, engine, 128, 128)
                                np.testing.assert_allclose(pixels[64, 64, :3], expected, atol=0.015)
                                self.assertGreater(pixels[64, 64, 3], 0.99)
                                print('FINISHED COLOR', engine, density, thickness, view, pixels[64, 64].round(5).tolist())
                                shots = os.environ.get('DESIGNBLENDER_SHOTS')
                                if shots and density == 1 and thickness == 0.04:
                                    scene.render.image_settings.file_format = 'PNG'
                                    scene.view_settings.view_transform = 'Standard'
                                    bpy.data.images['Render Result'].save_render(str(Path(shots, f'graphics_render_{engine}_{view}.png')))
                    # Disabling thickness must leave the front artwork too.
                    solid.show_render = False
                    cam.data.ortho_scale = 0.3
                    aim(cam, (0, 0, 2))
                    np.testing.assert_allclose(render(scene, folder, engine)[64, 64, :3], (1, 0, 0), atol=0.015)
                    solid.show_render = True
                # Older finished objects lack all three attributes and must stay plain.
                for name in (shape_object._REST, shape_object._PIECE, graphic_look.READY):
                    attr = obj.data.attributes.get(name)
                    if attr:
                        obj.data.attributes.remove(attr)
                aim(cam, (0, 0, 2))
                solid.thickness = 0.04
                np.testing.assert_allclose(render(scene, folder, engine)[64, 64, :3], fabric, atol=0.015)
                obj, _ = finished_mesh.create(root, self.g)
                sub, solid = obj.modifiers

    def test_image_limit_counts_distinct_images_and_other_nested_nodes(self):
        self.p.graphics.clear()
        images = []
        for i in range(65):
            im = bpy.data.images.new(f'Sampler {i}', width=1, height=1)
            im.colorspace_settings.name = 'Non-Color'
            im.pixels.foreach_set((0, 0, 1, 1))
            images.append(im)
            key = graphic_look.link_image(self.root, self.g, im)
            graphics.add_graphic(self.g, self.p.id, key)
        # Repeated artwork uses the same image slot, even with different coordinates.
        for _ in range(50):
            graphics.add_graphic(self.g, self.p.id, self.p.graphics[0].image)
        tree = self.mat.node_tree
        nested = bpy.data.node_groups.new('Other image nodes', 'ShaderNodeTree')
        group = tree.nodes.new('ShaderNodeGroup')
        group.node_tree = nested
        for image in images[:3]:
            node = nested.nodes.new('ShaderNodeTexImage')
            node.image = image
        for i in range(4):
            node = nested.nodes.new('ShaderNodeTexEnvironment')
            node.image = bpy.data.images.new(f'Other sampler {i}', width=1, height=1)
        store.save(self.root, self.g)
        nodes = tree.nodes[graphic_look.GROUP].node_tree.nodes
        showing = [n.image for n in nodes if n.type == 'TEX_IMAGE']
        self.assertEqual(set(showing), set(images[:36]))
        self.assertEqual(len(showing), 86)
        self.assertEqual(self.mat[graphic_look._LIMIT], 36)
        from designblender.blender import graphic_tools
        state.selection.clear()
        state.selection.add(self.p.id)
        layout = MagicMock()
        for name in ('row', 'column', 'box'):
            getattr(layout, name).return_value = layout
        layout.panel.return_value = layout, layout
        graphic_tools.DESIGNBLENDER_PT_graphics.draw(SimpleNamespace(layout=layout), bpy.context)
        layout.label.assert_any_call(text='Only the first 36 images show in 3D', icon='INFO')
        self.assertEqual(len(graphic_look._images(tree) | set(showing)), 40)
        drawing = pattern_editor.build(self.g, set(), None, images={a.id: graphic_look.image_for_graphic(self.root, a) for a in self.p.graphics})
        self.assertEqual(len(drawing.graphics), 115)
        with patch.object(graphic_look, '_build', side_effect=AssertionError('Rebuilt unchanged limit')):
            fabric_look.refresh(self.root, self.g)
        # Removing other textures admits more of the original images on refresh.
        nested.nodes.clear()
        fabric_look.refresh(self.root, self.g)
        self.assertEqual(self.mat[graphic_look._LIMIT], 40)
        from graphic_samples import camera, emission, render
        emission(self.mat)
        camera(bpy.context.scene, 0.3)
        with tempfile.TemporaryDirectory() as folder:
            np.testing.assert_allclose(render(bpy.context.scene, folder, 'BLENDER_EEVEE')[64, 64, :3], (0, 0, 1), atol=0.02)

    def test_choosing_existing_generated_missing_and_linked_images_does_not_change_them(self):
        from designblender.blender import fabric_panels
        area = bpy.context.screen.areas[0]
        area.ui_type = pattern_editor.TREE_TYPE
        region = next(r for r in area.regions if r.type == 'WINDOW')
        state.selection.clear()
        state.selection.add(self.p.id)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'image.png'))
            self.image.save_render(path)
            file = bpy.data.images.load(path, check_existing=False)
            library = str(Path(folder, 'images.blend'))
            bpy.data.libraries.write(library, {file})
            with bpy.data.libraries.load(library, link=True) as (source, target):
                target.images = source.images
            linked = target.images[0]
            missing = bpy.data.images.new('Missing file', width=1, height=1)
            missing.source = 'FILE'
            missing.filepath = str(Path(folder, 'missing.png'))
            for image in (self.image, file, linked, missing):
                before = (image.source, image.filepath, bool(image.packed_file), image.alpha_mode, image.colorspace_settings.name)
                bpy.context.scene.designblender_graphic.existing_image = str(image.session_uid)
                with bpy.context.temp_override(area=area, region=region):
                    result = bpy.ops.designblender.add_graphic(existing=True)
                    fabric_panels._set_image(None, image.session_uid)
                    self.assertIs(fabric_look.node(self.mat, fabric_look.TEXTURE).image, image)
                self.assertIn(result, ({'FINISHED'}, {'CANCELLED'}))
                if image != missing:
                    self.assertEqual(result, {'FINISHED'})
                self.assertEqual((image.source, image.filepath, bool(image.packed_file), image.alpha_mode, image.colorspace_settings.name), before)
                state.selection.clear()
                state.selection.add(self.p.id)
