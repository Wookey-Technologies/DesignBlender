# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import button_mesh, finish_armature, finished_mesh, shape_object, state, stitch_mesh, store, surface_parts
from designblender.core import buttons, checks, document as d, stitches, surface_seams
from pockets import coupon


class PocketToolsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_place_unplaced_pocket_on_existing_shape_with_transformed_root(self):
        g, mesh, positions = coupon()
        g.pieces[0].placement = d.Placement(location=(0, 0, 1))
        g.pieces[1].placement = None
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        root.matrix_world = Matrix.Translation((.3, .4, .2)) @ Matrix.Rotation(.3, 4, 'Z')
        state.selection.clear()
        state.selection.add(g.pieces[1].id)
        self.assertEqual(bpy.ops.designblender.place_on_sewn_lines(), {'FINISHED'})
        saved = store.load(root)
        self.assertIsNotNone(saved.pieces[1].placement)
        mesh, positions, left_out = shape_object.starting_shape(root, saved)
        self.assertEqual(left_out, [])
        self.assertEqual(checks.check_open_seams(positions, mesh.chains).count, 0,
                         (saved.pieces[1].placement, [np.linalg.norm(positions[c.a]-positions[c.b], axis=1).tolist() for c in mesh.chains]))
        self.assertEqual(checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count, 0)

    def test_scaled_garment_keeps_physical_sewing_gap(self):
        for scale in ((3, 3, 3), (2, .7, 3)):
            with self.subTest(scale=scale):
                g, _, _ = coupon()
                g.pieces[0].placement = d.Placement(location=(0, 0, 1), rotation=(float(np.cos(.2)), float(np.sin(.2)), 0, 0))
                g.pieces[1].placement = None
                root = store.create(bpy.context, g)
                bpy.context.scene.designblender.garment = root
                root.matrix_world = Matrix.Translation((.3, .4, .2)) @ Matrix.Rotation(.3, 4, 'Z')
                root.scale = scale
                bpy.context.view_layer.update()
                state.selection.clear()
                state.selection.add(g.pieces[1].id)
                self.assertEqual(bpy.ops.designblender.place_on_sewn_lines(), {'FINISHED'})
                mesh, positions, missing = shape_object.starting_shape(root, store.load(root))
                self.assertFalse(missing)
                for chain in mesh.chains:
                    np.testing.assert_allclose(np.linalg.norm(positions[chain.a]-positions[chain.b], axis=1),
                                               chain.gap, atol=1e-6)
                for chain, attached, base, normal in surface_seams.supports(store.load(root), mesh, positions, mesh.chains):
                    np.testing.assert_allclose(positions[attached]-positions[base], normal*chain.gap, atol=1e-6)
                self.assertEqual(checks.check_open_seams(positions, mesh.chains).count, 0)

    def test_finished_thickness_stitches_buttons_and_armature_keep_pocket_surface(self):
        from blender.test_finish_armature import rigged_tubes
        g, mesh, positions = coupon()
        positions[mesh.vertex_piece == 1, 2] = 1+mesh.chains[0].gap
        patch = g.pieces[1]
        stitches.add_stitch(g, [patch.outline[i].id for i in (3, 0, 1)], offset=.002)
        button = buttons.add(g, g.pieces[0].id, (.2, .19))
        hole = buttons.add(g, patch.id, (.05, .09), buttonhole=True)
        buttons.fasten(g, [button.id], [hole.id])
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        shape_object.show(root, mesh, positions)
        obj, _ = finished_mesh.create(root, g)
        self.assertEqual(len(obj.data.vertices), len(positions))
        bpy.context.view_layer.update()
        surface_parts.refresh(root, g)
        self.assertGreater(len(stitch_mesh.find(root).data.vertices), 0)
        self.assertGreater(len(button_mesh.find(root).data.vertices), 0)
        # Put the garment beside the test rig's weighted shell, with its pocket facing out.
        rig, body = rigged_tubes()
        local = np.empty(len(obj.data.vertices)*3, np.float32)
        obj.data.vertices.foreach_get('co', local)
        points = local.reshape(-1, 3)
        theta = (points[:, 0]-.2)*4
        radius = .112+(points[:, 2]-1)
        points[:] = np.column_stack((radius*np.sin(theta), -radius*np.cos(theta), .35+points[:, 1]))
        obj.data.vertices.foreach_set('co', points.ravel())
        bpy.context.view_layer.update()
        finish_armature.attach(obj, body)
        self.assertTrue(all(v.groups for v in obj.data.vertices))
        bones = {group.index for group in obj.vertex_groups if group.name in rig.data.bones}
        self.assertTrue(all(abs(sum(g.weight for g in v.groups if g.group in bones)-1) < 1e-6 for v in obj.data.vertices))
        self.assertTrue(any(m.type == 'ARMATURE' and m.object == rig for m in obj.modifiers))
