# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import (finish_clearance, finish_edits, finished_mesh,
                                  shape_object, store, surface_parts)
from designblender.core import document
from blender.test_finished_mesh import flat_panels


def positions(mesh):
    return finish_clearance.shape(mesh)


def sculpt(obj):
    start = positions(obj.data)
    step = np.zeros_like(start)
    step[:, 2] = .012 * np.exp(-((start[:, 0] - .15) / .09)**2)
    obj.data.vertices.foreach_set('co', (start + step).ravel().astype(np.float32))
    obj.data.update()
    return step


def keys(obj):
    obj.shape_key_add(name='Basis')
    first = obj.shape_key_add(name='Fold')
    first.data.foreach_set('co', (positions(obj.data) + (0, 0, .01)).ravel().astype(np.float32))
    first.value = .35
    first.keyframe_insert('value', frame=1)
    first.value = .65
    first.keyframe_insert('value', frame=10)
    second = obj.shape_key_add(name='Driven cuff')
    second.relative_key = first
    second.slider_min, second.slider_max = -1, 2
    second.data.foreach_set('co', (positions(obj.data) + (.01, 0, 0)).ravel().astype(np.float32))
    driver = second.driver_add('value').driver
    driver.expression = 'control'
    variable = driver.variables.new()
    variable.name = 'control'
    control = bpy.data.objects.new('Cuff Control', None)
    bpy.context.scene.collection.objects.link(control)
    control.location.x = .8
    variable.targets[0].id = control
    variable.targets[0].data_path = 'location.x'
    return obj.data.shape_keys.animation_data.action


class FinishEditsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def fixture(self):
        g, root, cloth = flat_panels(.04)
        root.designblender_finish.density = 0
        obj, _ = finished_mesh.create(root, g)
        return g, root, cloth, obj

    def test_untouched_update_and_automatic_settings_make_no_backup_or_edit_notice(self):
        g, root, cloth, obj = self.fixture()
        self.assertIsNone(finish_edits.read(obj))
        root.designblender_finish.density = 1
        root.designblender_finish.thickness = False
        self.assertIsNone(finish_edits.read(obj))
        before = positions(obj.data)
        finished_mesh.create(root, g)
        np.testing.assert_array_equal(positions(obj.data), before)
        self.assertIsNone(finish_edits.copy(root))
        self.assertNotIn(finish_edits.NOTES, obj)
        self.assertNotIn(finish_edits.KEPT, obj)

    def test_same_layout_turns_sculpt_and_keys_and_keeps_animation_and_one_copy(self):
        g, root, cloth, obj = self.fixture()
        step = sculpt(obj)
        action = keys(obj)
        old, original = obj.data, positions(obj.data).copy()
        bpy.context.scene.frame_set(5)
        value = old.shape_keys.key_blocks['Fold'].value
        rotation = Matrix.Rotation(.6, 4, 'Y')
        r = np.array(rotation)[:3, :3]
        p = shape_object.read(cloth).positions @ r.T + (.2, 0, .1)
        shape_object.move(cloth, p)
        finished_mesh.create(root, g)
        np.testing.assert_allclose(positions(obj.data) - finish_edits.base(obj.data), step @ r.T, atol=2e-7)
        copied = finish_edits.copy(root)
        self.assertIs(copied.data, old)
        self.assertTrue(copied.hide_viewport and copied.hide_render)
        np.testing.assert_array_equal(positions(copied.data), original)
        for _ in range(2):
            self.assertIs(obj.data.shape_keys.animation_data.action, action)
            self.assertAlmostEqual(obj.data.shape_keys.key_blocks['Fold'].value, value)
            self.assertEqual(len(obj.data.shape_keys.animation_data.drivers), 1)
            self.assertEqual(obj.data.shape_keys.key_blocks[2].relative_key.name, 'Fold')
            bpy.data.objects['Cuff Control'].location.x = .3
            bpy.context.view_layer.update()
            self.assertAlmostEqual(obj.data.shape_keys.key_blocks[2].value, .3)
            finished_mesh.create(root, g)
            self.assertIs(finish_edits.copy(root), copied)
        obj.data.shape_keys.key_blocks[1].data[0].co.z += .02
        finished_mesh.create(root, g)
        self.assertIsNot(finish_edits.copy(root), copied)
        self.assertEqual(sum(finish_edits.BEFORE in child for child in root.children), 1)

    def test_new_layout_carries_keys_paint_uv_color_material_and_modifier_order(self):
        g, root, cloth, obj = self.fixture()
        sculpt(obj)
        action = keys(obj)
        weights = obj.vertex_groups.new(name='Painted mask')
        weights.add(list(range(len(obj.data.vertices))), .375, 'REPLACE')
        uv = obj.data.uv_layers.new(name='Dye UV')
        flat = finish_edits._get(obj.data.attributes[shape_object._REST])
        uv.uv.foreach_set('vector', (flat * 2 + .5).ravel().astype(np.float32))
        color = obj.data.color_attributes.new('Dye', 'FLOAT_COLOR', 'CORNER')
        color.data.foreach_set('color', np.tile((.1, .2, .3, 1), len(color.data)).astype(np.float32))
        material = bpy.data.materials.new('Hand replacement')
        obj.data.materials[0] = material
        extra = bpy.data.materials.new('Hand face material')
        obj.data.materials.append(extra)
        for face in obj.data.polygons:
            face.material_index = 2
        modifier = obj.modifiers.new('My smooth', 'SMOOTH')
        obj.modifiers.move(2, 0)
        order = [m.name for m in obj.modifiers]
        obj.data.attributes['crease_edge'].data[0].value = .37
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .03
        finished_mesh.create(root, g)
        self.assertEqual([m.name for m in obj.modifiers], order)
        self.assertEqual(obj.modifiers[0], modifier)
        self.assertIs(obj.data.materials[0], material)
        self.assertTrue(all(face.material_index == 2 for face in obj.data.polygons))
        self.assertIs(obj.data.shape_keys.animation_data.action, action)
        self.assertAlmostEqual(obj.data.shape_keys.key_blocks[2].slider_max, 2)
        for vertex in obj.data.vertices:
            self.assertAlmostEqual(obj.vertex_groups['Painted mask'].weight(vertex.index), .375)
        flat = finish_edits._get(obj.data.attributes[shape_object._REST])
        np.testing.assert_allclose(finish_edits._get(obj.data.attributes['Dye UV']), flat * 2 + .5, atol=2e-6)
        np.testing.assert_allclose(finish_edits._get(obj.data.attributes['Dye']), np.tile((.1, .2, .3, 1), (len(flat), 1)), atol=2e-6)
        self.assertIn('Sharp edges', ';'.join(obj[finish_edits.NOTES]))
        self.assertGreater(np.linalg.norm(positions(obj.data) - finish_edits.base(obj.data), axis=1).max(), .008)

    def test_same_layout_keeps_extra_layers_marks_groups_and_face_choices_exactly(self):
        g, root, cloth, obj = self.fixture()
        obj.data.attributes['sharp_edge'].data[0].value = True
        obj.data.attributes['crease_edge'].data[0].value = .42
        layer = obj.data.uv_layers.new(name='Cut UV')
        values = np.random.default_rng(4).random((len(obj.data.loops), 2)).astype(np.float32)
        layer.uv.foreach_set('vector', values.ravel())
        group = obj.vertex_groups.new(name='Mask')
        group.add([0, 3], .4, 'REPLACE')
        group.lock_weight = True
        obj.data.materials.append(bpy.data.materials.new('Face paint'))
        obj.data.polygons[0].material_index = 2
        finished_mesh.create(root, g)
        np.testing.assert_array_equal(finish_edits._get(obj.data.attributes['Cut UV']), values)
        self.assertAlmostEqual(obj.vertex_groups['Mask'].weight(0), .4)
        self.assertTrue(obj.vertex_groups['Mask'].lock_weight)
        self.assertEqual(obj.data.polygons[0].material_index, 2)
        self.assertAlmostEqual(obj.data.attributes['crease_edge'].data[0].value, .42)
        self.assertIsNotNone(finish_edits.copy(root))
        self.assertNotIn(finish_edits.NOTES, obj)

    def test_old_file_keeps_original_and_explains_untracked_sculpt(self):
        g, root, cloth, obj = self.fixture()
        sculpt(obj)
        old = obj.data
        old.attributes.remove(old.attributes[finish_edits._BASE])
        del old[finish_edits._STAMPS]
        keys(obj)
        finished_mesh.create(root, g)
        self.assertIs(finish_edits.copy(root).data, old)
        self.assertIn('older version', ';'.join(obj[finish_edits.NOTES]))
        self.assertEqual(len(obj.data.shape_keys.key_blocks), 3)

    def test_deleted_faces_are_saved_and_reported_without_tearing_the_rebuilt_mesh(self):
        g, root, cloth, obj = self.fixture()
        sculpt(obj)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES')
        bm.to_mesh(obj.data)
        bm.free()
        old = obj.data
        finished_mesh.create(root, g)
        self.assertIs(finish_edits.copy(root).data, old)
        self.assertIn('Faces you added or deleted', obj[finish_edits.NOTES])
        self.assertGreater(len(obj.data.polygons), len(old.polygons))
        lengths = np.linalg.norm(np.diff(positions(obj.data)[finish_edits._edges(obj.data)], axis=1), axis=2)
        self.assertLess(lengths.max(), .09)

    def test_deleting_all_finished_geometry_keeps_the_empty_original_and_rebuilds(self):
        g, root, cloth, obj = self.fixture()
        old = obj.data
        old.clear_geometry()
        finished_mesh.create(root, g)
        self.assertIs(finish_edits.copy(root).data, old)
        self.assertGreater(len(obj.data.vertices), 0)
        self.assertIn('Faces you added or deleted', obj[finish_edits.NOTES])

    def test_failed_transfer_restores_mesh_modifiers_groups_and_ids(self):
        g, root, cloth, obj = self.fixture()
        sculpt(obj)
        keys(obj)
        old = obj.data
        before = {kind: set(getattr(bpy.data, kind)) for kind in ('objects', 'meshes', 'materials', 'node_groups', 'shape_keys')}
        settings = [m.thickness for m in obj.modifiers if m.type == 'SOLIDIFY']
        with patch.object(finish_edits, 'carry', side_effect=ValueError('Transfer failed')):
            with self.assertRaisesRegex(Exception, 'Transfer failed'):
                finished_mesh.create(root, g)
        self.assertIs(obj.data, old)
        self.assertEqual([m.thickness for m in obj.modifiers if m.type == 'SOLIDIFY'], settings)
        self.assertIsNone(finish_edits.copy(root))
        for kind, ids in before.items():
            self.assertEqual(set(getattr(bpy.data, kind)), ids, kind)

    def test_failure_after_details_refresh_restores_existing_details_and_materials(self):
        g, root, cloth, obj = self.fixture()
        stitch = document.Stitch(g.new_id('stitch'), 'Hem', [document.Span(g.pieces[0].outline[0].id)])
        g.stitches.append(stitch)
        store.save(root, g)
        finished_mesh.create(root, g)
        sculpt(obj)
        original_details = [child for child in root.children if child not in {obj, cloth}]
        meshes = {child: child.data for child in original_details}
        before = {kind: set(getattr(bpy.data, kind)) for kind in ('objects', 'meshes', 'materials', 'node_groups')}
        old = obj.data
        refresh = surface_parts.refresh
        def fail(*args, **kwargs):
            refresh(*args, **kwargs)
            raise RuntimeError('Details failed after refresh')
        with patch.object(surface_parts, 'refresh', side_effect=fail):
            with self.assertRaisesRegex(Exception, 'Details failed after refresh'):
                finished_mesh.create(root, g)
        self.assertIs(obj.data, old)
        for child, mesh in meshes.items():
            self.assertIs(child.data, mesh)
            self.assertIs(child.parent, root)
            self.assertFalse(child.hide_render)
        for kind, ids in before.items():
            self.assertEqual(set(getattr(bpy.data, kind)), ids, kind)

    def test_renamed_or_edited_backup_is_never_deleted(self):
        for change in ('name', 'modifier'):
            g, root, cloth, obj = self.fixture()
            sculpt(obj)
            finished_mesh.create(root, g)
            copy = finish_edits.copy(root)
            if change == 'name':
                copy.name = 'Keep my old work'
            else:
                copy.modifiers[0].levels = 3
            obj.data.vertices[0].co.z += .007
            finished_mesh.create(root, g)
            self.assertNotEqual(finish_edits.copy(root), copy)
            self.assertIn(copy, set(bpy.data.objects))
            self.assertNotIn(finish_edits.BEFORE, copy)

    def test_moving_rotating_or_scaling_backup_keeps_it_as_a_separate_object(self):
        for change in ('location', 'rotation_euler', 'scale'):
            with self.subTest(change=change):
                g, root, cloth, obj = self.fixture()
                sculpt(obj)
                finished_mesh.create(root, g)
                copy = finish_edits.copy(root)
                copy.hide_viewport = False
                getattr(copy, change).x += 1
                transform = copy.matrix_basis.copy()
                mesh = copy.data
                obj.data.vertices[0].co.z += .007
                finished_mesh.create(root, g)
                self.assertIn(copy, set(bpy.data.objects))
                self.assertIs(copy.data, mesh)
                self.assertEqual(copy.matrix_basis, transform)
                self.assertIsNot(finish_edits.copy(root), copy)
                self.assertNotIn(finish_edits.BEFORE, copy)

    def test_sculpt_far_from_origin_survives_repeated_updates(self):
        g, root, cloth, obj = self.fixture()
        shape_object.move(cloth, shape_object.read(cloth).positions + (1000, 0, 0))
        finished_mesh.create(root, g)
        self.assertIsNone(finish_edits.read(obj))
        obj.data.vertices[0].co.z += .001
        before = positions(obj.data).copy()
        for _ in range(2):
            finished_mesh.create(root, g)
            np.testing.assert_allclose(positions(obj.data), before, atol=1e-8, rtol=0)
            self.assertIsNotNone(finish_edits.copy(root))
            np.testing.assert_array_equal(positions(finish_edits.copy(root).data), before)

    def test_transfer_between_mesh_densities_and_pattern_growth_keeps_a_welded_seam(self):
        g, root, cloth, obj = self.fixture()
        sculpt(obj)
        keys(obj)
        for density, growth in ((.025, 0), (.035, .025)):
            g.particle_distance = density
            for piece in g.pieces:
                for key, (x, y) in list(piece.points.items()):
                    piece.points[key] = x, y + growth * (y / .3)
            store.save(root, g)
            shape_object.sync(root, g)
            finished_mesh.create(root, g)
            self.assertGreater(np.linalg.norm(positions(obj.data) - finish_edits.base(obj.data), axis=1).max(), .007)
            self.assertEqual(len(obj.data.shape_keys.key_blocks), 3)
            # A welded seam remains an interior edge shared by two pattern pieces.
            pieces = finish_edits._pieces(obj.data)
            owners = {}
            for face, piece in zip(obj.data.polygons, pieces):
                for edge in face.edge_keys:
                    owners.setdefault(tuple(sorted(edge)), set()).add(piece)
            self.assertTrue(any(len(part) == 2 for part in owners.values()))
            self.assertLess(np.linalg.norm(np.diff(positions(obj.data)[finish_edits._edges(obj.data)], axis=1), axis=2).max(), .08)

    def test_painted_bones_and_keys_survive_attached_redrape_and_quads(self):
        from blender.test_finish_rebuild import fixture
        from designblender.blender import finish_armature
        root, cloth, obj, rig, body = fixture()
        g = store.load(root)
        self.assertIsNone(finish_edits.read(obj))
        names = [bone.name for bone in rig.data.bones if bone.use_deform]
        obj.vertex_groups[names[0]].add([0], .2, 'REPLACE')
        obj.vertex_groups[names[1]].add([0], .8, 'REPLACE')
        for name in names:
            obj.vertex_groups[name].remove([1])
        sculpt(obj)
        keys(obj)
        shape_object.move(cloth, shape_object.read(cloth).positions + (.003, 0, 0))
        finished_mesh.create(root, g)
        self.assertAlmostEqual(obj.vertex_groups[names[0]].weight(0), .2)
        self.assertAlmostEqual(obj.vertex_groups[names[1]].weight(0), .8)
        table = finish_edits._weight_table(finish_edits._members(obj.data), len(obj.data.vertices),
                                         finish_edits._bone_groups(obj, names))
        np.testing.assert_array_equal(table[1], 0)
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .04
        finished_mesh.create(root, g)
        self.assertEqual(len(obj.data.shape_keys.key_blocks), 3)
        self.assertEqual(len(obj.data.shape_keys.animation_data.drivers), 1)
        self.assertIs(obj[finish_armature._RIG], rig)
        table = finish_edits._weight_table(finish_edits._members(obj.data), len(obj.data.vertices),
                                         finish_edits._bone_groups(obj, names))
        total = table.sum(axis=1)
        self.assertTrue((np.isclose(total, 0, atol=2e-6) | np.isclose(total, 1, atol=2e-6)).all())
        self.assertGreater(np.count_nonzero(total > .99), .9 * len(total))
        self.assertGreater(np.linalg.norm(positions(obj.data) - finish_edits.base(obj.data), axis=1).max(), .006)

    def test_painted_and_unweighted_vertices_survive_repeated_attached_updates(self):
        from blender.test_finish_rebuild import fixture
        root, cloth, obj, rig, body = fixture()
        g = store.load(root)
        names = [bone.name for bone in rig.data.bones if bone.use_deform]
        obj.vertex_groups[names[0]].add([0], .2, 'REPLACE')
        obj.vertex_groups[names[1]].add([0], .8, 'REPLACE')
        for name in names:
            obj.vertex_groups[name].remove([1])
        for _ in range(3):
            shape_object.move(cloth, shape_object.read(cloth).positions + (.001, 0, 0))
            finished_mesh.create(root, g)
            table = finish_edits._weight_table(finish_edits._members(obj.data), len(obj.data.vertices),
                                             finish_edits._bone_groups(obj, names))
            np.testing.assert_allclose(table[0, :2], (.2, .8), atol=1e-7)
            np.testing.assert_array_equal(table[1], 0)
            self.assertIsNotNone(finish_edits.read(obj).bones)
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .04
        finished_mesh.create(root, g)
        before = finish_edits._weight_table(finish_edits._members(obj.data), len(obj.data.vertices),
                                          finish_edits._bone_groups(obj, names))
        self.assertIsNotNone(finish_edits.read(obj).bones)
        for _ in range(2):
            finished_mesh.create(root, g)
            after = finish_edits._weight_table(finish_edits._members(obj.data), len(obj.data.vertices),
                                             finish_edits._bone_groups(obj, names))
            np.testing.assert_allclose(after, before, atol=1e-7)

    def test_key_property_driver_and_control_metadata_survive_layout_change(self):
        g, root, cloth, obj = self.fixture()
        obj.shape_key_add(name='Basis')
        key = obj.shape_key_add(name='Fold')
        for point in key.data:
            point.co.z += .02
        old = obj.data.shape_keys
        old['strength'] = .75
        old['labels'] = {'fold': 'Hem', 'gains': [.2, .4]}
        old.id_properties_ui('strength').update(min=-1, max=2, description='Fold strength')
        old.property_overridable_library_set('["strength"]', True)
        driver = key.driver_add('value').driver
        driver.type = 'SUM'
        target = driver.variables.new().targets[0]
        target.id_type, target.id, target.data_path = 'KEY', old, '["strength"]'
        bpy.context.view_layer.update()
        self.assertAlmostEqual(key.value, .75)
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .03
        finished_mesh.create(root, g)
        new = obj.data.shape_keys
        bpy.context.view_layer.update()
        self.assertAlmostEqual(new['strength'], .75)
        self.assertEqual(new['labels'].to_dict(), old['labels'].to_dict())
        self.assertEqual(new.id_properties_ui('strength').as_dict(), old.id_properties_ui('strength').as_dict())
        self.assertTrue(new.is_property_overridable_library('["strength"]'))
        self.assertTrue(new.animation_data.drivers[0].driver.is_valid)
        self.assertIs(new.animation_data.drivers[0].driver.variables[0].targets[0].id, new)
        self.assertAlmostEqual(new.key_blocks['Fold'].value, .75)
        new['strength'] = .4
        new.update_tag()
        bpy.context.view_layer.update()
        self.assertAlmostEqual(new.key_blocks['Fold'].value, .4)
        self.assertAlmostEqual(old['strength'], .75)

    def test_absolute_keys_keep_times_and_evaluated_shapes_after_layout_change(self):
        g, root, cloth, obj = self.fixture()
        root.designblender_finish.thickness = False
        obj.shape_key_add(name='Basis')
        old = obj.data.shape_keys
        old.use_relative = False
        for name, time, height in (('First', 37, .01), ('Second', 93, .03)):
            old.eval_time = time
            key = obj.shape_key_add(name=name, from_mix=False)
            for point in key.data:
                point.co.z += height
        old.eval_time = 37
        old.keyframe_insert('eval_time', frame=1)
        old.eval_time = 93
        old.keyframe_insert('eval_time', frame=30)

        def heights():
            result = []
            for frame in (1, 15, 30):
                bpy.context.scene.frame_set(frame)
                bpy.context.view_layer.update()
                evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                mesh = evaluated.to_mesh()
                try:
                    result.append(float(positions(mesh)[:, 2].mean()))
                finally:
                    evaluated.to_mesh_clear()
            return result

        before = heights()
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .03
        finished_mesh.create(root, g)
        new = obj.data.shape_keys
        self.assertFalse(new.use_relative)
        self.assertEqual([key.frame for key in new.key_blocks], [0, 37, 93])
        self.assertIs(new.animation_data.action, old.animation_data.action)
        np.testing.assert_allclose(heights(), before, atol=1e-7, rtol=0)

    def test_nla_influence_and_time_curves_and_modifiers_survive_layout_change(self):
        for path, sampled in (('influence', False), ('strip_time', False), ('influence', True)):
            with self.subTest(path=path, sampled=sampled):
                g, root, cloth, obj = self.fixture()
                obj.shape_key_add(name='Basis')
                key = obj.shape_key_add(name='Fold')
                for point in key.data:
                    point.co.z += .02
                for frame, value in ((1, .25), (30, 1)):
                    key.value = value
                    key.keyframe_insert('value', frame=frame)
                animation = obj.data.shape_keys.animation_data
                action = animation.action
                animation.action = None
                strip = animation.nla_tracks.new().strips.new('Animated fold', 1, action)
                setattr(strip, 'use_animated_influence' if path == 'influence' else 'use_animated_time', True)
                for frame, value in ((1, .2 if path == 'influence' else 5),
                                     (30, .8 if path == 'influence' else 25)):
                    setattr(strip, path, value)
                    strip.keyframe_insert(path, frame=frame)
                curve = strip.fcurves.find(path)
                if sampled:
                    curve.convert_to_samples(start=1, end=30)
                modifier = curve.modifiers.new('GENERATOR')
                modifier.use_additive = True
                modifier.coefficients = (.01, .001)
                envelope = curve.modifiers.new('ENVELOPE')
                for frame in (1, 30):
                    point = envelope.control_points.add(frame)
                    point.min, point.max = 0, 1

                def values():
                    result = []
                    for frame in (1, 10, 20, 30):
                        bpy.context.scene.frame_set(frame)
                        bpy.context.view_layer.update()
                        result.append(obj.data.shape_keys.key_blocks['Fold'].value)
                    return result

                before = values()
                root.designblender_finish.topology = 'QUADS'
                root.designblender_finish.quad_size = .03
                finished_mesh.create(root, g)
                copy = obj.data.shape_keys.animation_data.nla_tracks[0].strips[0]
                copied_curve = copy.fcurves.find(path)
                self.assertEqual(len(copied_curve.keyframe_points), len(curve.keyframe_points))
                self.assertEqual(len(copied_curve.sampled_points), len(curve.sampled_points))
                self.assertEqual(len(copied_curve.modifiers), 2)
                self.assertEqual(tuple(copied_curve.modifiers[0].coefficients), tuple(modifier.coefficients))
                self.assertEqual([(point.frame, point.min, point.max) for point in copied_curve.modifiers[1].control_points],
                                 [(point.frame, point.min, point.max) for point in envelope.control_points])
                for frame in (1, 10, 20, 30):
                    self.assertAlmostEqual(copied_curve.evaluate(frame), curve.evaluate(frame))
                np.testing.assert_allclose(values(), before, atol=1e-6, rtol=0)

    def test_nla_self_drivers_and_other_objects_follow_new_keys(self):
        g, root, cloth, obj = self.fixture()
        action = keys(obj)
        old = obj.data.shape_keys
        animation = old.animation_data
        track = animation.nla_tracks.new()
        strip = track.strips.new('Fold animation', 20, action)
        strip.repeat = 2
        curve = animation.drivers[0]
        variable = curve.driver.variables.new()
        variable.name = 'fold'
        variable.targets[0].id_type = 'KEY'
        variable.targets[0].id = old
        variable.targets[0].data_path = 'key_blocks["Fold"].value'
        curve.driver.expression = 'control + fold'
        observer = bpy.data.objects.new('Key observer', None)
        bpy.context.scene.collection.objects.link(observer)
        target = observer.driver_add('location', 2).driver.variables.new().targets[0]
        target.id_type = 'KEY'
        target.id = old
        target.data_path = 'key_blocks["Fold"].value'
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .03
        finished_mesh.create(root, g)
        new = obj.data.shape_keys
        self.assertIs(target.id, new)
        self.assertIs(new.animation_data.drivers[0].driver.variables['fold'].targets[0].id, new)
        self.assertIs(old.animation_data.drivers[0].driver.variables['fold'].targets[0].id, old)
        self.assertEqual(len(new.animation_data.nla_tracks), 1)
        self.assertIs(new.animation_data.nla_tracks[0].strips[0].action, action)
        self.assertEqual(new.animation_data.nla_tracks[0].strips[0].repeat, 2)

    def test_removed_pattern_piece_reports_its_sculpt_keys_and_layers_in_the_copy(self):
        g, root, cloth, obj = self.fixture()
        sculpt(obj)
        keys(obj)
        obj.data.uv_layers.new(name='Paint UV')
        old = obj.data
        g.seams.clear()
        g.pieces.pop()
        store.save(root, g)
        shape_object.sync(root, g)
        finished_mesh.create(root, g)
        self.assertIs(finish_edits.copy(root).data, old)
        self.assertIn('pattern no longer has', ';'.join(obj[finish_edits.NOTES]))

    def test_changed_drape_and_colorway_keep_hand_replaced_materials(self):
        from designblender.core import colorways
        g, root, cloth, obj = self.fixture()
        replacement = bpy.data.materials.new('Hand replacement')
        obj.data.materials[0] = replacement
        chosen = colorways.add(g, 'Second look')
        store.save(root, g)
        root.designblender_finish.colorway = chosen.id
        shape_object.move(cloth, shape_object.read(cloth).positions + (0, 0, .01))
        finished_mesh.create(root, g)
        self.assertIs(obj.data.materials[0], replacement)
