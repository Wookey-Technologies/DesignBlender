# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import finish_armature, finished_mesh, shape_object, store
from blender.test_finished_mesh import flat_panels


def rigged_tubes(centers=((0, 0),), volume=False, rings=21, sides=24):
    data = bpy.data.armatures.new('Unfamiliar rig')
    rig = bpy.data.objects.new(data.name, data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for i, (x, y) in enumerate(centers):
        a = data.edit_bones.new(f'axis {i} α')
        a.head, a.tail = (x, y, 0), (x, y, .5)
        b = data.edit_bones.new(f'hinge {i} 37')
        b.head, b.tail, b.parent = (x, y, .5), (x, y, 1), a
    bpy.ops.object.mode_set(mode='OBJECT')
    points, faces, weights = [], [], []
    for i, (x, y) in enumerate(centers):
        offset = len(points)
        for j, z in enumerate(np.linspace(0, 1, rings)):
            for theta in np.arange(sides)*2*np.pi/sides:
                points.append((x+.1*np.cos(theta), y+.1*np.sin(theta), z))
                t = np.clip((z-.35)/.3, 0, 1)
                w = np.zeros(2*len(centers))
                w[2*i:2*i+2] = 1-t, t
                weights.append(w)
        for j in range(rings-1):
            for k in range(sides):
                a, b = offset+j*sides+k, offset+j*sides+(k+1) % sides
                faces.append([a, b, b+sides, a+sides])
    mesh = bpy.data.meshes.new('Weighted shells')
    mesh.from_pydata(points, [], faces)
    body = bpy.data.objects.new('Body shells', mesh)
    bpy.context.scene.collection.objects.link(body)
    names = [b.name for b in data.bones]
    finish_armature._write_weights(body, names, np.array(weights))
    finish_armature._modifier(body, rig, volume)
    bpy.context.scene.designblender.body = body
    bpy.context.view_layer.update()
    return rig, body


def draped_copy(body, offset=.018):
    obj = body.copy()
    obj.data = body.data.copy()
    obj.name = 'Draped cloth'
    bpy.context.scene.collection.objects.link(obj)
    for vertex in obj.data.vertices:
        theta = math.atan2(vertex.co.y, vertex.co.x)
        vertex.co.x += offset*math.cos(theta)
        vertex.co.y += offset*math.sin(theta)
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(graph)
    data = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=graph)
    obj.modifiers.clear()
    old = obj.data
    obj.data = data
    bpy.data.meshes.remove(old)
    obj.vertex_groups.clear()
    return obj


def evaluated(obj):
    bpy.context.view_layer.update()
    value = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = value.to_mesh()
    try:
        return finish_armature._positions(data)
    finally:
        value.to_mesh_clear()


class FinishArmatureTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def check_pose(self, obj, rig, body):
        bpy.context.view_layer.update()
        before = finish_armature._positions(obj.data)
        pose = [b.matrix.copy() for b in rig.pose.bones]
        finish_armature.attach(obj, body)
        error = np.linalg.norm(evaluated(obj)-before, axis=1).max()
        self.assertLess(error, .0001)
        for bone, expected in zip(rig.pose.bones, pose):
            np.testing.assert_array_equal(np.array(bone.matrix), np.array(expected))
        for vertex in obj.data.vertices:
            self.assertLessEqual(len(vertex.groups), 4)
            self.assertAlmostEqual(sum(g.weight for g in vertex.groups), 1, places=6)
        return before, error

    def test_two_bone_tube_drape_pose_and_45_degree_limb_motion(self):
        for volume in (False, True):
            rig, body = rigged_tubes(volume=volume)
            rig.pose.bones[1].rotation_mode = 'XYZ'
            rig.pose.bones[1].rotation_euler.y = math.radians(30)
            obj = draped_copy(body)
            before, error = self.check_pose(obj, rig, body)
            edges = np.array([e.vertices[:] for e in obj.data.edges])
            lengths = np.linalg.norm(before[edges[:, 0]]-before[edges[:, 1]], axis=1)
            rig.pose.bones[1].rotation_euler.y += math.radians(45)
            after = evaluated(obj)
            ratio = np.linalg.norm(after[edges[:, 0]]-after[edges[:, 1]], axis=1)/lengths
            self.assertLess(ratio.max(), 1.65)
            self.assertGreater(ratio.min(), .35)
            self.assertEqual(obj.modifiers[0].use_deform_preserve_volume, volume)
            print(f'Attachment preserve volume={volume}: drape error {error*1000:.4f} mm, stretch {ratio.max():.3f}')
            for item in (obj, body, rig):
                bpy.data.objects.remove(item, do_unlink=True)

    def test_four_legged_rig_several_shells_no_human_bone_names(self):
        rig, body = rigged_tubes(((-.3, -.3), (.3, -.3), (-.3, .3), (.3, .3)))
        for i, bone in enumerate(rig.pose.bones):
            bone.rotation_mode = 'XYZ'
            bone.rotation_euler.x = .15*(i % 2)
        obj = draped_copy(body, offset=0)
        before, _ = self.check_pose(obj, rig, body)
        n = len(obj.data.vertices)//4
        for leg in range(4):
            for vertex in obj.data.vertices[leg*n:(leg+1)*n]:
                self.assertTrue(all(g.group//2 == leg for g in vertex.groups))
        rig.pose.bones[1].rotation_euler.x += math.pi/4
        after = evaluated(obj)
        self.assertGreater(np.linalg.norm(after[:n]-before[:n], axis=1).max(), .2)
        np.testing.assert_allclose(after[n:], before[n:], atol=1e-6)
        edges = np.array([e.vertices[:] for e in obj.data.edges if max(e.vertices) < n])
        lengths = np.linalg.norm(before[edges[:, 0]]-before[edges[:, 1]], axis=1)
        self.assertLess((np.linalg.norm(after[edges[:, 0]]-after[edges[:, 1]], axis=1)/lengths).max(), 1.65)

    def test_shape_keys_other_mesh_shell_and_transformed_objects(self):
        rig, body = rigged_tubes()
        body.shape_key_add(name='Basis')
        key = body.shape_key_add(name='Wide shell')
        for vertex in key.data:
            vertex.co.x *= 1.3
            vertex.co.y *= 1.3
        key.value = .7
        other = body.copy()
        other.data = body.data.copy()
        bpy.context.scene.collection.objects.link(other)
        other.location.x = .5
        rig.matrix_world = Matrix.Translation((.2, .1, .3)) @ Matrix.Rotation(.3, 4, 'Z')
        rig.pose.bones[1].rotation_mode = 'XYZ'
        rig.pose.bones[1].rotation_euler.x = .5
        obj = draped_copy(body)
        obj.matrix_world = body.matrix_world
        self.check_pose(obj, rig, body)
        self.assertAlmostEqual(key.value, .7)
        names = [b.name for b in rig.data.bones]
        points, triangles, _ = finish_armature._surface(body, rig, names)
        self.assertEqual(len(points), 2*len(body.data.vertices))
        self.assertGreater(len(triangles), 0)

    def test_no_armature_singular_bone_and_already_attached_are_clear_atomic_refusals(self):
        rig, body = rigged_tubes()
        obj = draped_copy(body)
        before = finish_armature._positions(obj.data)
        plain = bpy.data.objects.new('Unrigged body', body.data.copy())
        bpy.context.scene.collection.objects.link(plain)
        with self.assertRaisesRegex(ValueError, 'Armature modifier'):
            finish_armature.attach(obj, plain)
        rig.pose.bones[0].scale = (0, 0, 0)
        with self.assertRaisesRegex(ValueError, 'scale|0.1 mm'):
            finish_armature.attach(obj, body)
        np.testing.assert_array_equal(finish_armature._positions(obj.data), before)
        self.assertFalse(obj.modifiers)
        self.assertFalse(obj.vertex_groups)
        rig.pose.bones[0].scale = (1, 1, 1)
        finish_armature.attach(obj, body)
        with self.assertRaisesRegex(ValueError, 'already follows'):
            finish_armature.attach(obj, body)

    def test_near_zero_bone_scale(self):
        rig, body = rigged_tubes()
        rig.pose.bones[1].scale = (1e-5, 1, 1)
        obj = draped_copy(body)
        self.check_pose(obj, rig, body)

    def test_normal_check_rejects_a_nearer_opposing_shell(self):
        rig, body = rigged_tubes()
        data = body.data
        data.clear_geometry()
        data.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
                          (-1, -1, .08), (1, -1, .08), (1, 1, .08), (-1, 1, .08)],
                         [], [[0, 1, 2, 3], [7, 6, 5, 4]])
        names = [b.name for b in rig.data.bones]
        finish_armature._write_weights(body, names, np.array([[1, 0]]*4+[[0, 1]]*4))
        mesh = bpy.data.meshes.new('Cloth over shells')
        mesh.from_pydata([(-.2, -.2, .1), (.2, -.2, .1), (.2, .2, .1), (-.2, .2, .1)], [], [[0, 1, 2, 3]])
        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        weights = finish_armature._weights(obj, body, rig, names)
        np.testing.assert_allclose(weights, [[1, 0]]*4)

    def test_finished_quads_update_settings_save_reopen_and_modifiers(self):
        g, root, cloth = flat_panels(.02)
        root.designblender_finish.topology = 'QUADS'
        self.assertEqual(root.designblender_finish.density, 0)
        self.assertAlmostEqual(root.designblender_finish.quad_size, g.particle_distance)
        root.designblender_finish.quad_size = .018
        rig, body = rigged_tubes()
        rig.pose.bones[1].rotation_mode = 'XYZ'
        rig.pose.bones[1].rotation_euler.x = .35
        obj, _ = finished_mesh.create(root, g)
        self.assertGreater(obj['designblender_quad_share'], .8)
        finish_armature.attach(obj, body)
        self.assertEqual([m.type for m in obj.modifiers], ['ARMATURE', 'SUBSURF', 'SOLIDIFY'])
        root.designblender_finish.density = 2
        root.designblender_finish.thickness = False
        obj, _ = finished_mesh.create(root, g)
        self.assertEqual([m.type for m in obj.modifiers], ['ARMATURE', 'SUBSURF', 'SOLIDIFY'])
        self.assertEqual(root.designblender_finish.topology, 'QUADS')
        self.assertEqual(obj.modifiers[1].levels, 2)
        self.assertFalse(obj.modifiers[2].show_viewport)
        name = root.name
        saved = evaluated(obj)
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'attached.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = bpy.data.objects[name]
        obj = finished_mesh.find(root)
        self.assertEqual(root.designblender_finish.topology, 'QUADS')
        self.assertAlmostEqual(root.designblender_finish.quad_size, .018)
        self.assertIs(obj.modifiers[0].object, obj[finish_armature._RIG])
        np.testing.assert_allclose(evaluated(obj), saved, atol=1e-7)

    def test_switching_to_quads_keeps_an_explicit_subdivision_choice(self):
        g, root, _ = flat_panels()
        root.designblender_finish.density = 2
        root.designblender_finish.topology = 'QUADS'
        obj, _ = finished_mesh.create(root, g)
        self.assertEqual(obj.modifiers[0].levels, 2)

    def test_failed_attached_update_keeps_the_previous_mesh_and_modifiers(self):
        g, root, _ = flat_panels()
        _, body = rigged_tubes()
        obj, _ = finished_mesh.create(root, g)
        finish_armature.attach(obj, body)
        data = obj.data
        before = finish_armature._positions(data)
        from designblender.core import placement
        with patch.object(finish_armature, 'prepare', side_effect=ValueError('Restore bone scale')):
            with self.assertRaisesRegex(placement.PlacementError, 'Restore bone scale'):
                finished_mesh.create(root, g)
        self.assertIs(obj.data, data)
        np.testing.assert_array_equal(finish_armature._positions(data), before)
        self.assertEqual([m.type for m in obj.modifiers], ['ARMATURE', 'SUBSURF', 'SOLIDIFY'])
        self.assertTrue(obj.modifiers[0].show_viewport)
        self.assertIs(obj[finish_armature._RIG], body.modifiers[0].object)

    def test_ten_thousand_points_attachment_timing_and_far_cloth(self):
        rig, body = rigged_tubes(rings=101, sides=100)
        obj = draped_copy(body, offset=.15)
        rig.pose.bones[1].rotation_mode = 'XYZ'
        rig.pose.bones[1].rotation_euler.x = .4
        start = time.perf_counter()
        self.check_pose(obj, rig, body)
        print(f'Attach to avatar: {len(obj.data.vertices)} points in {time.perf_counter()-start:.3f} s')
