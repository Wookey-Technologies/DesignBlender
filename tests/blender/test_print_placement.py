# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile
import unittest

import bmesh
import bpy
import numpy as np

import designblender
from blender.test_finished_mesh import flat_panels
from blender.test_game_asset import make, pixels
from designblender.blender import fabric_look, finish_edits, finished_mesh, fit, shape_object, state, store
from designblender.core import colorways, fabric_metric, fabrics
from designblender.export import texture_bake


def pattern(mesh):
    return np.array([loop.vector[:] for loop in mesh.uv_layers['Pattern'].uv])


class PrintPlacementTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_fields_match_reset_and_both_meshes(self):
        g, root, cloth = flat_panels()
        a, b = g.pieces
        winter = colorways.add(g, 'Winter')
        store.save(root, g)
        fabric_look.set_width(fabric_look.material(root, g.default_fabric), .07)
        state.selection.add(a.id)
        finish, _ = finished_mesh.create(root, g)
        mesh, positions, _ = shape_object.starting_shape(root, g)
        metric = fabric_metric.rest_metric(g, mesh)
        settings = bpy.context.scene.designblender_fabric
        bpy.context.scene.designblender.unit = 'IN'
        settings.piece_print_x = .5
        settings.piece_print_y = 1.
        settings.piece_print_angle = math.pi/2
        g = store.load(root)
        np.testing.assert_allclose(fabrics.print_frame(g.piece(a.id)), [.0127, .0254, math.pi/2], atol=1e-7)
        self.assertEqual(fabrics.print_frame(g.piece(b.id)), (0., 0., 0.))
        with bpy.context.temp_override(area=next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')):
            self.assertEqual(bpy.ops.designblender.match_print(seam_id=g.seams[0].id), {'FINISHED'})
        g = store.load(root)
        self.assertTrue(store.same_cloth(root[store.PROPERTY], finish[finished_mesh._DOCUMENT]))
        self.assertFalse(finished_mesh.stale(root))
        self.assertIsNone(finish_edits.read(finish))
        np.testing.assert_array_equal(fabric_metric.rest_metric(g, mesh), metric)
        np.testing.assert_allclose(shape_object.read(cloth).positions, positions, atol=1e-7)
        # Joined panels run from x = 0 to .4 meters. Both see the same turned print.
        for obj in (cloth, finish):
            xyz = np.array([obj.data.vertices[l.vertex_index].co[:] for l in obj.data.loops])
            np.testing.assert_allclose(pattern(obj.data), np.c_[xyz[:, 1] - .0254, .0127 - xyz[:, 0]], atol=1e-7)
        colorways.switch(g, winter.id)
        store.save(root, g)
        self.assertAlmostEqual(fabric_look.width(fabric_look.material(root, g.default_fabric)), .1)
        self.assertAlmostEqual(fabric_look.width(finish.material_slots[0].material), .07)
        self.assertEqual(fabrics.print_frame(store.load(root).piece(b.id)), fabrics.print_frame(g.piece(b.id)))
        with bpy.context.temp_override(area=next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')):
            self.assertEqual(bpy.ops.designblender.reset_print(), {'FINISHED'})
        self.assertEqual(fabrics.print_frame(store.load(root).piece(a.id)), (0., 0., 0.))
        self.assertEqual(fabrics.print_frame(store.load(root).piece(b.id)), fabrics.print_frame(g.piece(b.id)))

    def test_cancel_turn_restores_exact_hand_edited_uvs_on_both_meshes(self):
        g, root, cloth = flat_panels()
        finish, _ = finished_mesh.create(root, g)
        state.selection.add(g.pieces[0].id)
        before = root[store.PROPERTY]
        meshes = cloth.data, finish.data
        for mesh in meshes:
            mesh.uv_layers['Pattern'].uv[0].vector.x += .007
        uvs = [pattern(mesh) for mesh in meshes]
        settings = bpy.context.scene.designblender_fabric
        angle = settings.piece_print_angle
        settings.piece_print_angle = .45
        for mesh, original in zip(meshes, uvs):
            self.assertFalse(np.array_equal(pattern(mesh), original))
        settings.piece_print_angle = angle
        self.assertEqual(root[store.PROPERTY], before)
        self.assertEqual((cloth.data, finish.data), meshes)
        for mesh, original in zip(meshes, uvs):
            np.testing.assert_array_equal(pattern(mesh), original)

    def test_finish_preserves_hand_adjustment_on_print_change_and_update(self):
        g, root, _ = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        obj.data.uv_layers['Pattern'].uv[0].vector.x += .007
        edited = pattern(obj.data)
        fabrics.set_piece(g, [p.id for p in g.pieces], print_y=.031)
        store.save(root, g)
        np.testing.assert_allclose(pattern(obj.data), edited - (0., .031), atol=1e-7)
        self.assertTrue(finish_edits.read(obj).uv)
        finished_mesh.create(root, g)
        np.testing.assert_allclose(pattern(obj.data), edited - (0., .031), atol=1e-7)

    def test_match_and_undo_keep_hand_edits_on_simulated_cloth(self):
        g, root, cloth = flat_panels()
        context = bpy.context
        context.view_layer.objects.active = cloth
        cloth.select_set(True)
        shape = shape_object.read(cloth)
        left = shape.vertex_piece[[loop.vertex_index for loop in cloth.data.loops]] == 0
        before = pattern(cloth.data)
        bpy.ops.object.mode_set(mode='EDIT')
        mesh = bmesh.from_edit_mesh(cloth.data)
        layer = mesh.loops.layers.uv['Pattern']
        for face in mesh.faces:
            if shape.vertex_piece[face.verts[0].index] == 0:
                for corner in face.loops:
                    corner[layer].uv.x += .017
        bmesh.update_edit_mesh(cloth.data)
        bpy.ops.object.mode_set(mode='OBJECT')
        edited = pattern(cloth.data)
        np.testing.assert_allclose(edited[left, 0] - before[left, 0], .017, atol=1e-7)
        bpy.ops.ed.undo_push(message='Hand UV')
        with context.temp_override(area=next(a for a in context.screen.areas if a.type == 'VIEW_3D')):
            self.assertEqual(bpy.ops.designblender.match_print('EXEC_DEFAULT', True, seam_id=g.seams[0].id),
                             {'FINISHED'})
            matched = pattern(cloth.data)
            np.testing.assert_array_equal(matched[left], edited[left])
            np.testing.assert_allclose(matched[~left, 0] - edited[~left, 0], .2, atol=1e-7)
            self.assertEqual(bpy.ops.ed.undo(), {'FINISHED'})
            np.testing.assert_array_equal(pattern(shape_object.find(state.root(context)).data), edited)
            self.assertEqual(bpy.ops.ed.redo(), {'FINISHED'})
            np.testing.assert_array_equal(pattern(shape_object.find(state.root(context)).data), matched)

    def test_turn_preserves_a_single_adjusted_corner_on_simulated_cloth(self):
        g, root, cloth = flat_panels()
        cloth.data.uv_layers['Pattern'].uv[0].vector.x += .007
        edited = pattern(cloth.data)
        fabrics.set_piece(g, [p.id for p in g.pieces], print_angle=math.pi/2)
        store.save(root, g)
        np.testing.assert_allclose(pattern(cloth.data), np.c_[edited[:, 1], -edited[:, 0]], atol=1e-7)

    def test_fit_updates_pattern_before_hand_edits_and_match(self):
        _, root, _ = flat_panels()
        cloth, g, _ = fit.keep(root, .94)
        shape = shape_object.read(cloth)
        vertices = [loop.vertex_index for loop in cloth.data.loops]
        left = shape.vertex_piece[vertices] == 0
        np.testing.assert_allclose(pattern(cloth.data), shape.rest[vertices], atol=1e-7)
        cloth.data.uv_layers['Pattern'].uv[np.flatnonzero(left)[0]].vector.x += .017
        edited = pattern(cloth.data)
        fabrics.match_print(g, g.seams[0].id)
        store.save(root, g)
        np.testing.assert_array_equal(pattern(cloth.data)[left], edited[left])

    def test_legacy_finish_without_colorway_tracks_print_through_reload_and_update(self):
        g, root, _ = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        before = pattern(obj.data)
        for key in (finished_mesh._COLORWAY, finished_mesh._MATERIALS):
            del obj[key]
        for key in (finish_edits._PRINTS, finish_edits._STAMPS):
            del obj.data[key]
        obj.data.attributes.remove(obj.data.attributes[finish_edits._PIECE])
        fabrics.set_piece(g, [p.id for p in g.pieces], print_y=.028)
        store.save(root, g)
        expected = before - (0., .028)
        np.testing.assert_allclose(pattern(obj.data), expected, atol=1e-7)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'legacy.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = state.root(bpy.context)
        np.testing.assert_allclose(pattern(finished_mesh.find(root).data), expected, atol=1e-7)
        updated, _ = finished_mesh.create(root, store.load(root))
        np.testing.assert_allclose(pattern(updated.data), expected, atol=1e-7)

    def test_rename_during_edit_mode_keeps_the_pending_print(self):
        g, root, _ = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        before = pattern(obj.data)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        fabrics.set_piece(g, [p.id for p in g.pieces], print_y=.018)
        store.save(root, g)
        root.name = 'Renamed in the Outliner'
        bpy.context.view_layer.update()
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.context.view_layer.update()
        np.testing.assert_allclose(pattern(obj.data), before - (0., .018), atol=1e-7)

    def test_game_bake_uses_placed_print_on_existing_finish(self):
        g, root, _ = flat_panels(.035)
        for fabric in g.fabrics:
            fabric.color = (1., 1., 1.)
        store.save(root, g)
        root.designblender_finish.density = 0
        finished_mesh.create(root, g)
        image = bpy.data.images.new('Repeat', 32, 32, float_buffer=True)
        rgba = np.ones((32, 32, 4), np.float32)
        rgba[:, :16, :3], rgba[:, 16:, :3] = (1., 0., 0.), (0., 0., 1.)
        image.pixels.foreach_set(rgba.ravel())
        image.update()
        for fabric in g.fabrics:
            mat = fabric_look.material(root, fabric.id)
            fabric_look.set_image(mat, image)
            fabric_look.set_width(mat, .4)
        fabrics.set_piece(g, [p.id for p in g.pieces], print_angle=math.pi/2, print_y=.05)
        store.save(root, g)
        obj, = make(root, (500,), size=128)
        base = next(n.image for n in obj.data.materials[0].node_tree.nodes
                    if n.type == 'TEX_IMAGE' and n.label == 'BaseColor')
        atlas = texture_bake.to_linear(pixels(base)[..., :3])
        uv = np.array([l.vector[:] for l in obj.data.uv_layers['UVMap'].uv]).reshape(-1, 3, 2).mean(axis=1)
        for y, color in ((.025, [0, 0, 1]), (.12, [1, 0, 0]), (.275, [0, 0, 1])):
            inside = [abs(f.center.y - y) < .01 and f.normal.z > .9 for f in obj.data.polygons]
            self.assertTrue(any(inside))
            x, row = (uv[inside] * 128).astype(int).T
            np.testing.assert_allclose(atlas[row, x].mean(axis=0), color, atol=.05)
