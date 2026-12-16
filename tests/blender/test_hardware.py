# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bpy
import bmesh
import numpy as np
from mathutils import Matrix

import designblender
from designblender import solver
from designblender.blender import finish_armature, finished_mesh, hardware_mesh, hardware_tools, pattern_editor, shape_object, simulate, state, store, surface_parts
from designblender.core import document as d, editing, hardware, lines, meshing
from designblender.export import sansar_v3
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


# Windows counts processor time in whole 15.6 ms ticks, so a 4 ms refresh reads
# as 0 or 15.6 ms, one tick away from failing the 20 ms limit. There the limit
# is checked against the precise wall clock instead.
refresh_clock = time.perf_counter if sys.platform == 'win32' else time.process_time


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

    def test_rendered_mirror_keeps_details_reuses_snapshot_and_refreshes_selected(self):
        for vertex in self.source.data.vertices:
            vertex.co.x += .01
        mirror = self.source.modifiers.new('Buckle mirror', 'MIRROR')
        mirror.show_viewport = False
        before = world_vertices(self.source).copy()
        count = len(bpy.data.objects)
        key = hardware_mesh.link_source(self.root, self.g, self.source)
        mesh = self.root[hardware_mesh.MESHES][key]
        snapshot = np.array([v.co for v in mesh.vertices])
        self.assertIsNot(mesh, self.source.data)
        self.assertEqual(len(mesh.vertices), len(self.source.data.vertices)*2)
        self.assertEqual(mesh.uv_layers[0].name, 'Stud UV')
        np.testing.assert_allclose([uv.vector for uv in mesh.uv_layers[0].uv][:len(self.source.data.loops)],
                                   [uv.vector for uv in self.source.data.uv_layers[0].uv])
        self.assertTrue(mesh.has_custom_normals)
        self.assertIs(mesh.materials[0], self.source.data.materials[0])
        np.testing.assert_allclose([n.vector for n in mesh.corner_normals], (0, 0, 1)*np.ones((len(mesh.loops), 3)), atol=1e-7)
        self.assertEqual(len(bpy.data.objects), count)
        self.assertFalse(mirror.show_viewport)
        np.testing.assert_array_equal(world_vertices(self.source), before)
        mesh_count = len(bpy.data.meshes)
        self.assertEqual(hardware_mesh.link_source(self.root, self.g, self.source), key)
        self.assertEqual(len(bpy.data.meshes), mesh_count)
        hardware.set_part(self.g, self.item.id, mesh=key)
        store.save(self.root, self.g)
        state.selection.clear(); state.selection.add(self.item.id)
        bpy.context.scene.designblender_hardware.source = self.source
        self.source.data.vertices[0].co.z += .003
        self.source.data.update()
        bpy.context.view_layer.update()
        np.testing.assert_array_equal([v.co for v in mesh.vertices], snapshot)
        self.assertEqual(bpy.ops.designblender.hardware_command(action='REPLACE'), {'FINISHED'})
        updated = hardware_mesh.mesh_for(self.root, store.load(self.root).pieces[0].hardware[0])
        self.assertIsNot(updated, mesh)
        self.assertIs(self.instance().data, updated)

    def test_snapshot_keeps_object_materials_and_uv_edits_and_explains_refresh(self):
        self.source.modifiers.new('Mirror', 'MIRROR')
        material = bpy.data.materials.new('Buckle finish')
        self.source.material_slots[0].link = 'OBJECT'
        self.source.material_slots[0].material = material
        reporter = Mock()
        key = hardware_tools._link_source(reporter, bpy.context, self.g, self.source)
        mesh = self.root[hardware_mesh.MESHES][key]
        self.assertIs(mesh.materials[0], material)
        self.assertIn('Use Mesh for Selected', reporter.report.call_args.args[1])
        self.source.data.uv_layers[0].uv[0].vector = (.25, .75)
        self.source.data.update()
        updated = hardware_mesh.link_source(self.root, self.g, self.source)
        self.assertNotEqual(updated, key)
        np.testing.assert_allclose(self.root[hardware_mesh.MESHES][updated].uv_layers[0].uv[0].vector, (.25, .75))

    def test_refresh_keeps_export_settings_of_the_selected_modifier_snapshot(self):
        bpy.ops.mesh.primitive_cube_add(size=.012)
        source = bpy.context.object
        source.modifiers.new('Round', 'SUBSURF').render_levels = 2
        bpy.context.scene.designblender_hardware.source = source

        def replace():
            self.assertEqual(bpy.ops.designblender.hardware_command(action='REPLACE', item_id=self.item.id),
                             {'FINISHED'})
            return hardware_mesh.mesh_for(self.root, store.load(self.root).pieces[0].hardware[0])

        snapshot = replace()
        snapshot.designblender_light_mesh = self.source.data
        snapshot.designblender_part_target = 70
        self.assertEqual(replace(), snapshot)
        source.data.vertices[0].co.z += .0002
        source.data.update()
        bpy.context.view_layer.update()
        changed = replace()
        self.assertNotEqual(changed, snapshot)
        self.assertEqual(changed.designblender_light_mesh, self.source.data)
        self.assertEqual(changed.designblender_part_target, 70)
        self.assertIsNone(source.data.designblender_light_mesh)
        self.assertEqual(source.data.designblender_part_target, 0)

    def test_switching_back_to_a_live_mesh_warns_without_overwriting_other_copies(self):
        self.source.data.designblender_part_target = 50
        modifier = self.source.modifiers.new('Mirror', 'MIRROR')
        reporter = Mock()
        key = hardware_tools._link_source(reporter, bpy.context, self.g, self.source, self.item)
        hardware.set_part(self.g, self.item.id, mesh=key)
        snapshot = hardware_mesh.mesh_for(self.root, self.item)
        self.assertEqual(snapshot.designblender_part_target, 50)
        snapshot.designblender_part_target = 30
        modifier.show_render = False
        linked = hardware_tools._link_source(reporter, bpy.context, self.g, self.source, self.item)
        self.assertEqual(linked, self.key)
        self.assertEqual(self.source.data.designblender_part_target, 50)
        level, message = reporter.report.call_args.args
        self.assertEqual(level, {'WARNING'})
        self.assertIn('Triangle Target', message)

    def test_modifier_snapshot_reuses_mesh_after_save_and_reopen(self):
        self.source.modifiers.new('Mirror', 'MIRROR')
        key = hardware_mesh.link_source(self.root, self.g, self.source)
        hardware.set_part(self.g, self.item.id, mesh=key)
        store.save(self.root, self.g)
        self.root.name = 'Snapshot garment'
        self.source.name = 'Snapshot source'
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, 'snapshot.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.root = bpy.data.objects['Snapshot garment']
            self.source = bpy.data.objects['Snapshot source']
            self.g = store.load(self.root)
            count = len(bpy.data.meshes)
            self.assertEqual(hardware_mesh.link_source(self.root, self.g, self.source), key)
            self.assertEqual(len(bpy.data.meshes), count)

    def test_bevel_and_render_subdivision_are_applied_without_changing_source(self):
        bpy.ops.mesh.primitive_cube_add(size=.012, location=(3, 0, 0))
        source = bpy.context.object
        bevel = source.modifiers.new('Rounded edges', 'BEVEL')
        bevel.width, bevel.segments = .001, 2
        bevel.show_viewport = False
        key = hardware_mesh.link_source(self.root, self.g, source)
        beveled = self.root[hardware_mesh.MESHES][key]
        self.assertGreater(len(beveled.vertices), 8)
        subdiv = source.modifiers.new('Smooth buckle', 'SUBSURF')
        subdiv.levels, subdiv.render_levels = 0, 2
        key = hardware_mesh.link_source(self.root, self.g, source)
        smooth = self.root[hardware_mesh.MESHES][key]
        self.assertGreater(len(smooth.polygons), len(beveled.polygons)*4)
        self.assertEqual((subdiv.levels, subdiv.render_levels, bevel.show_viewport), (0, 2, False))
        self.assertEqual(len(source.data.vertices), 8)
        disabled = source.modifiers.new('Construction copies', 'ARRAY')
        disabled.count, disabled.show_render = 3, False
        self.assertEqual(hardware_mesh.link_source(self.root, self.g, source), key)
        self.assertTrue(disabled.show_viewport)

    def test_unchanged_source_always_reuses_its_mesh_and_small_edits_do_not(self):
        # Blender's subdivided UVs vary in the last digits between evaluations.
        bpy.ops.mesh.primitive_cube_add(size=.012)
        source = bpy.context.object
        bevel = source.modifiers.new('Rounded edges', 'BEVEL')
        bevel.width, bevel.segments = .001, 2
        source.modifiers.new('Smooth buckle', 'SUBSURF').render_levels = 2
        key = hardware_mesh.link_source(self.root, self.g, source)
        for corner in source.data.uv_layers.active.uv:
            corner.vector.x = np.nextafter(np.float32(corner.vector.x), np.float32(2))
        self.assertEqual({hardware_mesh.link_source(self.root, self.g, source) for _ in range(60)}, {key})
        source.data.uv_layers.active.uv[0].vector.x += .001
        moved = hardware_mesh.link_source(self.root, self.g, source)
        self.assertNotEqual(moved, key)
        source.data.vertices[0].co.x += 1e-5
        self.assertNotIn(hardware_mesh.link_source(self.root, self.g, source), (key, moved))

    def test_render_disabled_modifiers_keep_live_mesh_and_edit_mode_is_synced(self):
        mirror = self.source.modifiers.new('Construction mirror', 'MIRROR')
        mirror.use_mirror_merge = False
        mirror.show_render = False
        self.assertEqual(hardware_mesh.link_source(self.root, self.g, self.source), self.key)
        bpy.context.view_layer.objects.active = self.source
        self.source.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            edit = bmesh.from_edit_mesh(self.source.data)
            edit.verts.ensure_lookup_table()
            edit.verts[0].co.z += .008
            # Do not flush the edit mesh: linking must include the latest edit.
            key = hardware_mesh.link_source(self.root, self.g, self.source)
            self.assertEqual(key, self.key)
            self.assertAlmostEqual(self.source.data.vertices[0].co.z, .011, places=6)
            mirror.show_render = True
            mirrored = hardware_mesh.link_source(self.root, self.g, self.source)
            mesh = self.root[hardware_mesh.MESHES][mirrored]
            self.assertEqual(len(mesh.vertices), 16)
            self.assertAlmostEqual(max(v.co.z for v in mesh.vertices), .011, places=6)
            self.assertEqual(self.source.mode, 'EDIT')
            self.assertEqual(hardware_mesh.link_source(self.root, self.g, self.source), mirrored)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')

    def test_duplicate_command_uses_linked_mesh_width_and_scale(self):
        hardware.set_part(self.g, self.item.id, scale=(2, 3, 1), rotation=.4)
        store.save(self.root, self.g)
        state.selection.clear(); state.selection.add(self.item.id)
        self.assertEqual(bpy.ops.designblender.hardware_command(action='DUPLICATE'), {'FINISHED'})
        items = store.load(self.root).pieces[0].hardware
        np.testing.assert_allclose(np.subtract(items[1].position, items[0].position),
                                   np.array((math.cos(.4), math.sin(.4)))*.024, atol=1e-8)

    def test_live_simulation_frame_moves_and_stays_rigid(self):
        obj = self.instance()
        before = world_vertices(obj)
        positions = shape_object.read(self.cloth).positions
        positions[:, 2] += .05+positions[:, 0]*.3
        shape_object.move(self.cloth, positions)
        bpy.context.view_layer.update()
        with patch.object(simulate, 'participates', return_value=True):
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
        result = sansar_v3.prepare(self.g, source, positions)
        self.assertTrue(any('Stud' in warning and 'hardware' in warning for warning in result.warnings))

    def test_panel_weight_is_saved_and_sansar_reports_lost_weight_per_item(self):
        state.selection.clear(); state.selection.add(self.item.id)
        settings = bpy.context.scene.designblender_hardware
        self.assertEqual(settings.weight, 0)
        settings.weight = .1
        saved = store.load(self.root)
        self.assertAlmostEqual(hardware.find(saved, self.item.id)[1].weight, .1, places=6)
        hardware.duplicate(saved, self.item.id)
        source, positions, _ = shape_object.starting_shape(self.root, saved)
        result = sansar_v3.prepare(saved, source, positions)
        self.assertEqual(sum('0.1 g weight' in w for w in result.warnings), 2)
        for item in saved.pieces[0].hardware:
            item.weight = 0
        result = sansar_v3.prepare(saved, source, positions)
        self.assertEqual(sum('0 g weight' in w for w in result.warnings), 2)

    def test_footprint_follows_mesh_edits_scale_turn_and_back_face(self):
        hardware.set_part(self.g, self.item.id, weight=.1, scale=(-2, 3, 1), rotation=.7, side='back')
        item = self.item
        points = np.array([v.co[:2] for v in self.source.data.vertices])
        c, s = math.cos(.7), math.sin(.7)
        expected = (points*(-2, -3)) @ np.array(((c, s), (-s, c)))+item.position
        np.testing.assert_allclose(hardware_mesh.footprints(self.root, self.g)[item.id], expected)
        self.source.data.vertices[0].co.x += .04
        self.assertFalse(np.array_equal(hardware_mesh.footprints(self.root, self.g)[item.id], expected))
        item.weight = 0
        self.assertEqual(hardware_mesh.footprints(self.root, self.g), {})

    def test_weight_limit_report_uses_the_applied_object_size(self):
        hardware.set_part(self.g, self.item.id, weight=2000000)
        editing.add_rectangle(self.g, 'Unplaced sleeve', (.6, 0), (.8, .2))
        store.save(self.root, self.g)
        self.root.scale = (.1,)*3
        bpy.context.view_layer.update()
        bpy.context.scene.designblender_simulation.gravity = False
        report = Mock()
        operator = SimpleNamespace(report=report)
        try:
            simulate.DESIGNBLENDER_OT_simulate._start(operator, bpy.context)
            g = store.load(self.root)
            mesh, positions, _ = shape_object.starting_shape(self.root, g)
            data, warnings = solver.cloth_input(g, mesh, positions,
                hardware_footprints=hardware_mesh.footprints(self.root, g))
            self.assertTrue(any('for stability' in w for w in warnings))
            messages = [call.args[1] for call in report.call_args_list]
            self.assertEqual([w for w in messages if not w.startswith('Left out')], warnings)
            self.assertTrue(any('Unplaced sleeve' in w for w in messages))
            np.testing.assert_array_equal(operator.data.point_masses, data.point_masses)
            self.assertEqual(g.pieces[0].hardware[0].weight, 2000000)
        finally:
            simulate._stop()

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
            start = refresh_clock()
            bpy.context.view_layer.update()
            surface_parts.refresh(self.root, live=True)
            bpy.context.view_layer.update()
            if frame >= 5:
                times.append((refresh_clock()-start)*1000)
        objects = hardware_mesh.instances(self.root)
        self.assertEqual(len(objects), 100)
        self.assertTrue(all(obj.data == stud.data for obj in objects))
        print(f'HARDWARE 100 x 2000 vertices: median {np.median(times):.3f} ms; max {max(times):.3f} ms (30 shown frames)', flush=True)
        self.assertLess(max(times), 20)


if __name__ == '__main__':
    unittest.main()
