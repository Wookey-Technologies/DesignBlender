# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import (animation_cache, colorway_look, finish_armature, finish_rebuild,
    finished_mesh, shape_object, store, surface_parts)
from designblender.core import colorways, document, placement
from blender.test_check_tools import _make_draped_tube
from blender.test_finish_armature import rigged_tubes


def fixture():
    root, cloth, _ = _make_draped_tube()
    rig, body = rigged_tubes(rings=5, sides=12)
    obj, _ = finished_mesh.create(root, store.load(root))
    finish_armature.attach(obj, body)
    return root, cloth, obj, rig, body


def coordinates(obj):
    return finish_armature._positions(obj.data)


def evaluated(obj):
    bpy.context.view_layer.update()
    value = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = value.to_mesh()
    try:
        return finish_armature._positions(mesh)
    finally:
        value.to_mesh_clear()


class FinishRebuildTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_other_rig_keeps_work_settings_and_old_avatar_with_several_garments(self):
        root, cloth, old, rig, body = fixture()
        # Another garment follows the first rig and must keep all of its data.
        other_root, _, other, _, _ = fixture()
        finish_armature.apply(other, finish_armature.prepare(other, body))
        other_data = other.data
        other_before = coordinates(other)
        bpy.context.scene.designblender.garment = root
        bpy.context.scene.designblender.body = body
        garment = store.load(root)
        look = colorways.add(garment, 'Copper')
        colorways.switch(garment, look.id)
        garment.fabrics[0].color = (.6, .15, .03)
        store.save(root, garment)
        old, _ = finished_mesh.create(root, garment, colorway=look.id)
        # Keep the chosen finished look when the pattern returns to Base.
        colorways.switch(garment, garment.colorways[0].id)
        store.save(root, garment)
        root.designblender_finish.colorway = 'CURRENT'
        mat = bpy.data.materials.new('Hand edited cloth')
        mat.use_nodes = True
        mat.node_tree.nodes.new('ShaderNodeValue').outputs[0].default_value = .37
        old.data.materials[0] = mat
        old.name = 'My finished garment'
        collection = bpy.data.collections.new('My garments')
        bpy.context.scene.collection.children.link(collection)
        for item in list(old.users_collection):
            item.objects.unlink(old)
        collection.objects.link(old)
        root.designblender_finish.density = 0
        root.designblender_finish.thickness = False
        old.modifiers[-1].thickness = .006
        finished_mesh.show(root, False)
        old.hide_set(True)
        old.data.vertices[0].co.x += .007
        old.shape_key_add(name='Basis')
        old.shape_key_add(name='Hand sculpt').data[0].co.y += .02
        old.vertex_groups.new(name='My painted mask').add([0], .4, 'REPLACE')
        old_data, old_pos = old.data, coordinates(old)
        cloth_before = coordinates(cloth)
        body_before = coordinates(body)
        pose_before = [np.array(b.matrix) for b in rig.pose.bones]
        next_rig, target = rigged_tubes(rings=5, sides=12)
        for bone in next_rig.data.bones:
            bone.name = 'Different ' + bone.name
        next_rig.pose.bones[1].rotation_mode = 'XYZ'
        next_rig.pose.bones[1].rotation_euler.y = .3
        replacement, _ = finish_rebuild.rebuild(root, target)
        self.assertEqual(replacement.name, 'My finished garment')
        self.assertEqual(list(replacement.users_collection), [collection])
        self.assertEqual(finish_rebuild._visibility(replacement), (True, True, True))
        self.assertFalse(root.get(finished_mesh._SHOW))
        self.assertIs(replacement.data.materials[0], mat)
        self.assertAlmostEqual(mat.node_tree.nodes['Value'].outputs[0].default_value, .37)
        self.assertEqual(replacement[finished_mesh._COLORWAY], look.id)
        self.assertEqual(root.designblender_finish.density, 0)
        self.assertFalse(root.designblender_finish.thickness)
        self.assertAlmostEqual(replacement.modifiers[-1].thickness, .006)
        self.assertIs(replacement[finish_armature._RIG], next_rig)
        self.assertIs(replacement[finished_mesh._BODY], target)
        self.assertIs(old.data, old_data)
        np.testing.assert_array_equal(coordinates(old), old_pos)
        self.assertIn('Hand sculpt', old.data.shape_keys.key_blocks)
        self.assertTrue(old[finish_rebuild.BACKUP])
        self.assertTrue(old.hide_viewport and old.hide_render)
        self.assertFalse(old.get(finished_mesh.MARK))
        self.assertIs(other.data, other_data)
        np.testing.assert_array_equal(coordinates(other), other_before)
        np.testing.assert_array_equal(coordinates(cloth), cloth_before)
        np.testing.assert_array_equal(coordinates(body), body_before)
        for bone, matrix in zip(rig.pose.bones, pose_before):
            np.testing.assert_array_equal(np.array(bone.matrix), matrix)
        self.assertIs(finished_mesh.find(other_root), other)
        self.assertFalse(finish_rebuild.needed(root, target))

    def test_nonhuman_turned_small_body_quads_and_new_rig_motion(self):
        root, cloth, old, rig, body = fixture()
        root.designblender_finish.topology = 'QUADS'
        root.designblender_finish.quad_size = .045
        next_rig, target = rigged_tubes(((-.3, -.3), (.3, -.3), (-.3, .3), (.3, .3)), rings=4, sides=8)
        target.matrix_world = Matrix.Rotation(.7, 4, 'X') @ Matrix.Scale(.4, 4)
        next_rig.pose.bones[1].rotation_mode = 'XYZ'
        next_rig.pose.bones[1].rotation_euler.x = .2
        replacement, _ = finish_rebuild.rebuild(root, target)
        self.assertEqual(root.designblender_finish.topology, 'QUADS')
        self.assertAlmostEqual(root.designblender_finish.quad_size, .045)
        self.assertGreater(replacement['designblender_quad_share'], .7)
        before = evaluated(replacement)
        for bone in next_rig.pose.bones:
            bone.location.x += .05
        after = evaluated(replacement)
        self.assertGreater(np.max(abs(after-before)), .01)
        old.hide_viewport = False
        old_before = evaluated(old)
        rig.pose.bones[0].location.y = .1
        np.testing.assert_allclose(evaluated(replacement), after, atol=1e-7)
        self.assertGreater(np.max(abs(evaluated(old)-old_before)), .01)
        name = root.name
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'rebuilt.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = bpy.data.objects[name]
        replacement = finished_mesh.find(root)
        self.assertIs(replacement.modifiers[0].object, replacement[finish_armature._RIG])
        np.testing.assert_allclose(evaluated(replacement), after, atol=1e-7)
        self.assertEqual(sum(bool(obj.get(finish_rebuild.BACKUP)) for obj in root.children), 1)

    def test_unrigged_body_and_deleted_old_body_and_rig(self):
        root, cloth, old, rig, body = fixture()
        old.name = '服' * 100
        name = old.name
        bpy.data.objects.remove(body, do_unlink=True)
        bpy.data.objects.remove(rig, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=.1, location=(3, 0, 0))
        target = bpy.context.object
        bpy.context.scene.designblender.body = target
        self.assertTrue(finish_rebuild.needed(root, target))
        replacement, _ = finish_rebuild.rebuild(root, target)
        self.assertEqual(replacement.name, name)
        self.assertFalse(replacement.get(finish_armature._RIG))
        self.assertFalse(any(m.type == 'ARMATURE' for m in replacement.modifiers))
        self.assertIs(replacement[finished_mesh._BODY], target)
        self.assertTrue(old[finish_rebuild.BACKUP])
        # A second body sharing a rig is still a different body.
        next_rig, target = rigged_tubes(rings=4, sides=8)
        replacement, _ = finish_rebuild.rebuild(root, target)
        other = target.copy()
        bpy.context.collection.objects.link(other)
        self.assertTrue(finish_rebuild.needed(root, other))

    def test_failures_during_build_clearance_binding_details_and_publication_are_atomic(self):
        root, cloth, old, rig, body = fixture()
        next_rig, target = rigged_tubes(rings=4, sides=8)
        # Exercise actual detail generation too.
        garment = store.load(root)
        garment.stitches.append(document.Stitch(garment.new_id('stitch'), 'Hem',
            [document.Span(garment.pieces[0].outline[0].id)]))
        store.save(root, garment)
        from designblender.blender import finish_clearance
        for module, function in ((finished_mesh.finish, 'build'), (finish_clearance, 'correct'),
                                 (finish_armature, 'prepare'), (finish_armature, 'apply'),
                                 (surface_parts, 'refresh'), (surface_parts, 'moved')):
            counts = {kind: set(getattr(bpy.data, kind)) for kind in ('objects', 'meshes', 'materials', 'node_groups')}
            old_name, old_data, old_position = old.name, old.data, coordinates(old)
            props = root[store.PROPERTY]
            original = getattr(module, function)
            def fail(*args, **kwargs):
                if function == 'moved' and (args[0] != root or finished_mesh.find(root) == old):
                    return original(*args, **kwargs)
                raise RuntimeError('Injected failure')
            with self.subTest(function=function), patch.object(module, function, side_effect=fail):
                with self.assertRaisesRegex(placement.PlacementError, 'Injected failure'):
                    finish_rebuild.rebuild(root, target)
            self.assertIs(finished_mesh.find(root), old)
            self.assertIs(old.data, old_data)
            self.assertEqual(old.name, old_name)
            self.assertEqual(root[store.PROPERTY], props)
            self.assertIs(old[finish_armature._RIG], rig)
            np.testing.assert_array_equal(coordinates(old), old_position)
            for kind, ids in counts.items():
                self.assertEqual(set(getattr(bpy.data, kind)), ids, kind)

    def test_recorded_animation_allows_only_look_changes_at_any_frame(self):
        root, cloth, obj, rig, body = fixture()
        garment = store.load(root)
        garment.stitches.append(document.Stitch(garment.new_id('stitch'), 'Hem',
            [document.Span(garment.pieces[0].outline[0].id)]))
        chosen = colorways.add(garment, 'Copper')
        colorways.switch(garment, chosen.id)
        garment.fabrics[0].color = (.7, .2, .05)
        store.save(root, garment)
        root.designblender_finish.colorway = garment.colorways[0].id
        obj, _ = finished_mesh.create(root, garment)
        manual = bpy.data.materials.new('Hand material')
        obj.data.materials.append(manual)
        obj.data.polygons[0].material_index = len(obj.data.materials)-1
        obj.data.vertices[0].co.x += .003
        data, before = obj.data, coordinates(obj)
        positions = coordinates(cloth)
        with tempfile.TemporaryDirectory(dir='.') as folder, patch.object(animation_cache, 'folder', return_value=Path(folder)):
            cache = animation_cache.writer(len(positions))
            cache.append(positions)
            cache.append(positions + (0, .03, 0))
            animation_cache.attach(root, cloth, cache, 1, [])
            cache.close()
            record = cloth[animation_cache.PROPERTY]
            cache_bytes = Path(cache.path).read_bytes()
            for frame, cid in ((1, chosen.id), (2, garment.colorways[0].id), (2, chosen.id), (2, chosen.id)):
                bpy.context.scene.frame_set(frame)
                expected = evaluated(cloth)
                details = {child: coordinates(child) for child in root.children
                           if child.type == 'MESH' and child not in {obj, cloth}}
                root.designblender_finish.colorway = cid
                result, _ = finished_mesh.create(root, store.load(root))
                self.assertIs(result.data, data)
                np.testing.assert_array_equal(coordinates(result), before)
                np.testing.assert_array_equal(coordinates(cloth), positions)
                np.testing.assert_array_equal(evaluated(cloth), expected)
                self.assertEqual(cloth[animation_cache.PROPERTY], record)
                self.assertEqual(Path(cache.path).read_bytes(), cache_bytes)
                self.assertIs(result.data.materials[0], colorway_look.material(root, garment.default_fabric, cid))
                self.assertEqual(result.data.polygons[0].material_index, len(result.data.materials)-1)
                self.assertIs(result[finish_armature._RIG], rig)
                for child, previous in details.items():
                    np.testing.assert_array_equal(coordinates(child), previous)
            obj.data.materials[0] = manual
            manual.diffuse_color = (.1, .2, .3, 1)
            root.designblender_finish.colorway = garment.colorways[0].id
            finished_mesh.create(root, store.load(root))
            self.assertIs(obj.data.materials[0], manual)
            np.testing.assert_array_equal(coordinates(obj), before)
            self.assertEqual(cloth[animation_cache.PROPERTY], record)
            root.designblender_finish.topology = 'QUADS'
            with self.assertRaisesRegex(placement.PlacementError, 'Use Frame as Drape'):
                finished_mesh.create(root, store.load(root))
            np.testing.assert_array_equal(coordinates(obj), before)
            self.assertEqual(cloth[animation_cache.PROPERTY], record)

    def test_recorded_legacy_quads_change_look_but_refuse_a_new_quad_size(self):
        root, cloth, obj, rig, body = fixture()
        root.designblender_finish.topology = 'QUADS'
        garment = store.load(root)
        chosen = colorways.add(garment, 'Second look')
        store.save(root, garment)
        obj, _ = finished_mesh.create(root, garment)
        # Older blend files have the saved panel settings but no finish settings tags.
        del obj[finished_mesh._TOPOLOGY]
        del obj[finished_mesh._QUAD_SIZE]
        before, data = coordinates(obj), obj.data
        with tempfile.TemporaryDirectory(dir='.') as folder, patch.object(animation_cache, 'folder', return_value=Path(folder)):
            cache = animation_cache.writer(len(cloth.data.vertices))
            cache.append(coordinates(cloth))
            animation_cache.attach(root, cloth, cache, 1, [])
            cache.close()
            root.designblender_finish.colorway = chosen.id
            result, _ = finished_mesh.create(root, garment)
            self.assertIs(result.data, data)
            np.testing.assert_array_equal(coordinates(result), before)
            self.assertEqual(result[finished_mesh._COLORWAY], chosen.id)
            root.designblender_finish.quad_size *= .8
            with self.assertRaisesRegex(placement.PlacementError, 'Use Frame as Drape'):
                finished_mesh.create(root, garment)
            np.testing.assert_array_equal(coordinates(result), before)

