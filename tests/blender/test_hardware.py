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
from designblender.blender import finish_armature, finished_mesh, hardware_mesh, hardware_tools, pattern_editor, shape_object, simulate, state, store, surface_parts
from designblender.core import document as d, editing, hardware, lines, meshing
from designblender.export import sansar
from blender.test_finished_mesh import flat_panels
from blender.test_finish_armature import rigged_tubes


def source_mesh(count=8):
    data = bpy.data.meshes.new('Modeled stud')
    angle = np.arange(count)*math.tau/count
    vertices = np.column_stack((.006*np.cos(angle), .004*np.sin(angle), .002+.001*np.cos(angle*2)))
    faces = [list(range(count))]
    if count == 2000:
        rows, sides = 20, 100
        theta = np.arange(sides)*math.tau/sides
        radius = .006*np.sin(np.linspace(.06, math.pi/2, rows))
        xy = radius[:, None, None]*np.column_stack((np.cos(theta), np.sin(theta)))[None]
        height = np.broadcast_to(.004*np.cos(np.linspace(.06, math.pi/2, rows))[:, None], (rows, sides))
        vertices = np.dstack((xy, height)).reshape(-1, 3)
        faces = [[r*sides+k, r*sides+(k+1)%sides, (r+1)*sides+(k+1)%sides, (r+1)*sides+k]
                 for r in range(rows-1) for k in range(sides)]
        faces += [list(reversed(range(sides))), list(range((rows-1)*sides, rows*sides))]
    data.from_pydata(vertices.tolist(), [], faces)
    loop_vertices = np.array([l.vertex_index for l in data.loops])
    data.uv_layers.new(name='Stud UV').uv.foreach_set('vector', (vertices[loop_vertices, :2]/.012+.5).ravel().astype(np.float32))
    data.normals_split_custom_set([(0, 0, 1)]*len(data.loops))
    mat = bpy.data.materials.new('Stud metal')
    data.materials.append(mat)
    obj = bpy.data.objects.new('Original stud', data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (3, 4, 5)
    return obj


def world_vertices(obj):
    world = np.array(obj.matrix_world)
    points = np.empty(len(obj.data.vertices)*3, np.float32)
    obj.data.vertices.foreach_get('co', points)
    return points.reshape(-1, 3) @ world[:3, :3].T+world[:3, 3]


class HardwareBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g, self.root, self.cloth = flat_panels(.035)
        self.p = self.g.pieces[0]
        self.source = source_mesh()
        self.key = hardware_mesh.link_mesh(self.root, self.g, self.source.data)
        self.item = hardware.add(self.g, self.p.id, self.key, (.08, .12), 'Stud', lift=.003)
        store.save(self.root, self.g)
        bpy.context.view_layer.update()
        surface_parts.refresh(self.root)

    def instance(self):
        return next(obj for obj in hardware_mesh.instances(self.root) if obj[hardware_mesh.MARK] == self.item.id)

    def test_instances_preserve_source_uv_material_normals_and_live_mesh_edits(self):
        obj = self.instance()
        self.assertIs(obj.data, self.source.data)
        self.assertEqual(obj.data.uv_layers[0].name, 'Stud UV')
        self.assertTrue(obj.data.has_custom_normals)
        self.assertIs(obj.data.materials[0], self.source.data.materials[0])
        source_matrix = self.source.matrix_world.copy()
        points = world_vertices(obj)
        self.source.data.vertices[0].co.z += .002
        self.source.data.update()
        self.assertGreater(np.linalg.norm(world_vertices(obj)[0]-points[0]), .0019)
        self.assertEqual(self.source.matrix_world, source_matrix)
        self.assertFalse(self.source.parent)

    def test_live_simulation_frame_moves_and_stays_rigid(self):
        obj = self.instance()
        before = world_vertices(obj)
        positions = shape_object.read(self.cloth).positions
        positions[:, 2] += .05+positions[:, 0]*.3
        shape_object.move(self.cloth, positions)
        bpy.context.view_layer.update()
        with patch.object(simulate, 'running', return_value=True):
            surface_parts.refresh(self.root, live=True)
        bpy.context.view_layer.update()
        after = world_vertices(obj)
        self.assertGreater(np.linalg.norm(after.mean(axis=0)-before.mean(axis=0)), .04)
        np.testing.assert_allclose(np.linalg.norm(after-after[:1], axis=1), np.linalg.norm(before-before[:1], axis=1), atol=1e-7)
        self.assertFalse(obj.hide_viewport)

    def test_finished_triangles_quads_subdivision_thickness_front_back_lift(self):
        for topology in ('TRIANGLES', 'QUADS'):
            self.root.designblender_finish.topology = topology
            self.root.designblender_finish.density = 1
            finished_mesh.create(self.root, self.g)
            bpy.context.view_layer.update()
            directions = []
            for side in ('front', 'back'):
                hardware.set_part(self.g, self.item.id, side=side, lift=.004, rotation=.7)
                store.save(self.root, self.g)
                bpy.context.view_layer.update()
                surface_parts.refresh(self.root)
                obj = self.instance()
                center = np.array(obj.matrix_world.translation)
                normal = np.array(obj.matrix_world.to_3x3())[:, 2]
                directions.append(np.array(obj.matrix_world.to_3x3()))
                self.assertEqual(np.sign(normal[2]), 1 if side == 'front' else -1)
                source = finished_mesh.find(self.root)
                surface = surface_parts._surface(source, bpy.context.evaluated_depsgraph_get(), both=True)
                _, frames, found, _ = hardware.frames(self.g, surface, {})
                np.testing.assert_allclose(center, frames[0, 0], atol=1e-7)
                self.assertGreater(found[0], -1)
                self.assertGreater(abs(center[2]), .004)
            np.testing.assert_allclose(directions[1], directions[0] @ np.diag((1, -1, -1)), atol=1e-6)

    def test_save_reopen_renames_original_delete_object_and_delete_datablock(self):
        self.source.name = 'Renamed object'
        self.source.data.name = 'Renamed mesh'
        self.root.name = 'Saved Hardware'
        source_data = self.source.data
        bpy.data.objects.remove(self.source, do_unlink=True)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'hardware.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.root = bpy.data.objects['Saved Hardware']
            self.g = store.load(self.root)
            surface_parts.refresh(self.root)
            self.assertIs(self.instance().data, hardware_mesh.mesh_for(self.root, self.item))
            mesh = hardware_mesh.mesh_for(self.root, self.item)
            self.assertEqual(mesh.name, 'Renamed mesh')
            bpy.data.meshes.remove(mesh, do_unlink=True)
            surface_parts.refresh(self.root)
            self.assertEqual(surface_parts._cache[(self.root.name, hardware_mesh.MARK)]['missing'], ('Stud',))
            self.assertFalse(hardware_mesh.instances(self.root))
            self.assertEqual(len(store.load(self.root).pieces[0].hardware), 1)

    def test_hole_under_anchor_removes_instance_and_empty_parts_clear(self):
        hole = lines.add_rectangle(self.g, self.p.id, (.06, .1), (.1, .14))
        lines.set_hole(self.g, [hole], True)
        store.save(self.root, self.g)
        self.assertFalse(hardware_mesh.instances(self.root))
        self.assertNotIn(hardware_mesh._HAS, self.root)

    def test_deleted_finished_faces_leave_no_floating_hardware(self):
        finished_mesh.create(self.root, self.g)
        source = finished_mesh.find(self.root)
        # Remove the anchor's piece from the evaluated surface without editing the document.
        surface = surface_parts._surface(source, bpy.context.evaluated_depsgraph_get())
        pieces, own, rest, solid = surface
        keep = own != pieces.index(self.p.id)
        missing = surface_parts.Surface((pieces, own[keep], rest[keep], solid[keep]))
        missing.back, missing.mid_surface = None, False
        cache = {}
        hardware_mesh.refresh(self.root, self.g, missing, source, cache)
        self.assertFalse(hardware_mesh.instances(self.root))
        surface_parts._tick()
        self.assertFalse(hardware_mesh.instances(self.root))

    def test_tiny_huge_garments_and_nonuniform_root_transform(self):
        for factor in (.02, 30):
            work = d.loads(d.dumps(self.g))
            editing.scale_garment(work, factor)
            root = store.create(bpy.context, work)
            root[hardware_mesh.MESHES] = {self.key: self.source.data}
            root.matrix_world = Matrix.Translation((1, -2, 3)) @ Matrix.Rotation(.7, 4, 'Y') @ Matrix.Diagonal((2, 3, 4, 1))
            cloth = shape_object.sync(root, work)
            bpy.context.view_layer.update()
            surface_parts.refresh(root)
            obj = hardware_mesh.instances(root)[0]
            expected = shape_object.world_matrix(cloth) @ __import__('mathutils').Vector((*work.pieces[0].hardware[0].position, 0))
            self.assertLess(np.linalg.norm(np.array(obj.matrix_world.translation)-expected), .003*factor+1e-5)
            np.testing.assert_allclose(np.linalg.norm(np.array(obj.matrix_world.to_3x3()), axis=0), factor, atol=1e-5)

    def test_controls_duplicate_delete_and_path_row(self):
        state.selection.clear(); state.selection.add(self.item.id)
        settings = bpy.context.scene.designblender_hardware
        settings.rotation = 35; settings.lift = 4; settings.x = 90
        item = store.load(self.root).pieces[0].hardware[0]
        np.testing.assert_allclose((item.rotation, item.lift, item.position[0]), (math.radians(35), .004, .09))
        for action in ('FLIP', 'GROW', 'SHRINK', 'DUPLICATE'):
            self.assertEqual(bpy.ops.designblender.hardware_command(action=action), {'FINISHED'})
        self.assertEqual(len(store.load(self.root).pieces[0].hardware), 2)
        self.assertEqual(bpy.ops.designblender.hardware_command(action='DELETE'), {'FINISHED'})
        state.selection.clear(); state.selection.update((self.item.id, self.p.outline[0].id))
        settings.copies, settings.offset = 4, 8
        self.assertEqual(bpy.ops.designblender.hardware_command(action='ROW'), {'FINISHED'})
        self.assertEqual(len(hardware_mesh.instances(self.root)), 5)
        replacement = source_mesh(16)
        settings.source = replacement
        self.assertEqual(bpy.ops.designblender.hardware_command(action='REPLACE'), {'FINISHED'})
        self.assertIs(self.instance().data, replacement.data)

    def test_any_source_size_and_turn_remain_rigid(self):
        for size in (1e-5, 1e5):
            hardware.set_part(self.g, self.item.id, scale=(size, size, size), rotation=2.1)
            store.save(self.root, self.g)
            bpy.context.view_layer.update()
            surface_parts.refresh(self.root)
            axes = np.array(self.instance().matrix_world.to_3x3())
            np.testing.assert_allclose(axes.T @ axes, np.eye(3)*size**2, rtol=2e-6, atol=size**2*2e-6)
            self.assertIs(self.instance().data, self.source.data)

    def test_anchor_beside_welded_seam_stays_on_its_own_piece(self):
        hardware.set_part(self.g, self.item.id, position=(.198, .15), side='back')
        store.save(self.root, self.g)
        for topology in ('TRIANGLES', 'QUADS'):
            self.root.designblender_finish.topology = topology
            finished_mesh.create(self.root, self.g)
            bpy.context.view_layer.update()
            surface_parts.refresh(self.root)
            center = np.array(self.instance().matrix_world.translation)
            np.testing.assert_allclose(center[:2], (.198, .15), atol=.001)
            self.assertLess(center[2], -.003)
            self.assertTrue(np.isfinite(world_vertices(self.instance())).all())

    def test_sansar_reports_each_omitted_name(self):
        mesh = shape_object.read(self.cloth)
        source, positions, _ = shape_object.starting_shape(self.root, self.g)
        result = sansar.prepare(self.g, source, positions)
        self.assertTrue(any('Stud' in warning and 'hardware' in warning for warning in result.warnings))

    def test_attached_armature_blends_one_weight_set_and_keeps_rigid_size(self):
        rig, body = rigged_tubes()
        positions = shape_object.read(self.cloth).positions
        positions = np.column_stack((np.full(len(positions), .13), positions[:, 1]-.15, .4+positions[:, 0]))
        shape_object.move(self.cloth, positions)
        bpy.context.view_layer.update()
        self.root.designblender_finish.density = 1
        finished_mesh.create(self.root, self.g)
        cloth = finished_mesh.find(self.root)
        finish_armature.attach(cloth, body)
        bpy.context.view_layer.update()
        surface_parts.refresh(self.root)
        before = world_vertices(self.instance())
        probe = hardware_mesh._probe(self.root)
        self.assertIsNotNone(probe)
        weights = [tuple((g.group, round(g.weight, 6)) for g in v.groups) for v in probe.data.vertices]
        self.assertEqual(len(set(weights[:4])), 1)
        self.assertGreater(len(weights[0]), 1)
        for bone in rig.pose.bones:
            bone.rotation_mode = 'XYZ'
        rig.pose.bones[1].rotation_euler.y = .8
        bpy.context.view_layer.update()
        bpy.context.scene.frame_set(2)
        bpy.context.view_layer.update()
        after = world_vertices(self.instance())
        self.assertGreater(np.linalg.norm(after.mean(axis=0)-before.mean(axis=0)), .001)
        np.testing.assert_allclose(np.linalg.norm(after-after[:1], axis=1), np.linalg.norm(before-before[:1], axis=1), atol=1e-6)
        self.assertIs(self.instance().data, self.source.data)
        with tempfile.TemporaryDirectory() as folder:
            self.root.name = 'Rigged hardware'
            path = str(Path(folder, 'rigged.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.root = bpy.data.objects['Rigged hardware']
            surface_parts.refresh(self.root)
            bpy.context.view_layer.update()
            np.testing.assert_allclose(world_vertices(self.instance()), after, atol=1e-5)

    def test_armature_weights_stay_on_own_piece_beside_another_layer(self):
        rig, body = rigged_tubes()
        shape = shape_object.read(self.cloth)
        positions = shape.positions.copy()
        other = shape.vertex_piece == 1
        positions[other, 0] -= .2
        positions[other, 2] += .002
        shape_object.move(self.cloth, positions)
        names = [b.name for b in rig.data.bones]
        weights = np.column_stack((~other, other)).astype(float)
        finish_armature._write_weights(self.cloth, names, weights)
        finish_armature._modifier(self.cloth, rig, False)
        self.cloth[finish_armature._RIG] = rig
        self.cloth[finish_armature._VOLUME] = False
        bpy.context.view_layer.update()
        surface_parts.refresh(self.root)
        probe = hardware_mesh._probe(self.root)
        for vertex in probe.data.vertices:
            influences = {probe.vertex_groups[g.group].name: g.weight for g in vertex.groups if g.weight > 0}
            self.assertEqual(influences, {names[0]: 1.0})

    def test_100_detailed_instances_live_refresh_under_20_ms(self):
        stud = source_mesh(2000)
        key = hardware_mesh.link_mesh(self.root, self.g, stud.data)
        hardware.delete(self.g, [self.item.id])
        for y in np.linspace(.02, .28, 10):
            hardware.add(self.g, self.p.id, key, (.1, float(y)))
        for item in list(self.p.hardware):
            hardware.copy_along(self.g, item.id, 9, (.02, item.position[1]), (.18, item.position[1]))
        store.save(self.root, self.g)
        positions = shape_object.read(self.cloth).positions
        times = []
        for frame in range(35):
            current = positions.copy()
            current[:, 2] += .001*math.sin(frame*.1)
            shape_object.move(self.cloth, current)
            start = time.perf_counter()
            bpy.context.view_layer.update()
            surface_parts.refresh(self.root, live=True)
            bpy.context.view_layer.update()
            if frame >= 5:
                times.append((time.perf_counter()-start)*1000)
        objects = hardware_mesh.instances(self.root)
        self.assertEqual(len(objects), 100)
        self.assertTrue(all(obj.data == stud.data for obj in objects))
        print(f'HARDWARE 100 x 2000 vertices: median {np.median(times):.3f} ms; max {max(times):.3f} ms (30 shown frames)', flush=True)
        self.assertLess(max(times), 20)


if __name__ == '__main__':
    unittest.main()
