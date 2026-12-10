# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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
        self.assertIn(self.root.name, fabric_look._waiting)
        bpy.ops.object.mode_set(mode='OBJECT')
        fabric_look._after_edit_mode()
        self.assertNotIn(self.root.name, fabric_look._waiting)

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
        with tempfile.TemporaryDirectory(dir='.') as folder:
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
        with tempfile.TemporaryDirectory(dir='.') as folder:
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
