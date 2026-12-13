# SPDX-License-Identifier: Apache-2.0
"""A finish uses native playback on the garment and every detail, even during Play."""
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Euler, Matrix

import designblender
from animation_samples import garment, playback, points, transform
from blender.test_finish_armature import rigged_tubes
from blender.test_finished_mesh import flat_panels
from blender.test_finish_clearance import cylinder, ring, surface, tree
from designblender.blender import (animation_cache, body, button_mesh, check_tools, fabric_panels, finish_animation,
                                   finish_armature, finish_clearance, finished_mesh, fold_tools, game_asset,
                                   hardware_mesh, outfit, pin_tools, placement_tools, shape_object, state, store, surface_parts, trim_mesh)
from designblender.core import buttons, checks, colorways, document, editing, hardware, pins
from designblender.export import point_cache


def visible(root):
    graph = bpy.context.evaluated_depsgraph_get()
    return {obj.name: points(obj, graph) for obj in root.children if obj.type == 'MESH' and not obj.hide_render}


def record(root, obj, poses, start=1):
    writer = animation_cache.writer(len(obj.data.vertices))
    try:
        for pose in poses:
            writer.append(pose)
        animation_cache.attach(root, obj, writer, start, [])
    finally:
        writer.close()


def panel(name, height):
    g = document.new_garment(name)
    g.particle_distance = .04
    piece = editing.add_rectangle(g, 'Panel', (-.2, -.3), (.2, .3))
    piece.placement = document.Placement(location=(0, 0, height))
    root = store.create(bpy.context, g)
    return root, shape_object.sync(root, g)


class FollowTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.scene = bpy.context.scene

    def details(self):
        root, cloth = garment()
        bpy.context.view_layer.update()
        surface_parts.refresh(root)
        playback(root, cloth)
        self.scene.frame_set(2, subframe=.5)
        self.assertEqual(bpy.ops.designblender.follow_animation(), {'FINISHED'})
        self.assertEqual(self.scene.frame_current_final, 2.5)
        self.assertTrue(finish_animation.showing(root))
        return root, cloth

    def test_miniature_quad_recording_keeps_an_open_seam_and_follows_both_panels(self):
        g = document.new_garment('Small cape')
        g.particle_distance = .002
        g.fabrics[0].thickness /= 32
        a, b = [editing.add_rectangle(g, name, (0, 0), (.01, .02)) for name in ('Left', 'Right')]
        a.placement = document.Placement()
        b.placement = document.Placement(location=(.0105, 0, 0))
        g.seams.append(document.Seam(g.new_id('seam'), [document.Span(a.outline[1].id)],
                                     [document.Span(b.outline[3].id, 1, 0)]))
        root = store.create(bpy.context, g)
        self.scene.designblender.garment = root
        cloth = shape_object.sync(root, g)
        shape = shape_object.read(cloth)
        moved = shape.positions.copy()
        moved[shape.vertex_piece == 1, 2] += .001
        record(root, cloth, [shape.positions, moved])
        settings = root.designblender_finish
        settings.topology, settings.quad_size = 'QUADS', .001
        settings.density, settings.thickness = 0, False
        obj, opened = finish_animation.follow(root)
        self.assertEqual(opened, 1)
        for frame in (2, 1, 2):
            self.scene.frame_set(frame)
            x, _, z = visible(root)[obj.name].T
            right = x > .00525
            self.assertAlmostEqual(x[right].min() - x[~right].max(), .0005, places=8)
            np.testing.assert_allclose(z, right * (frame - 1) * .001, atol=1e-9)

    def test_miniature_finish_does_not_lift_a_buried_panel_out_of_the_body(self):
        bpy.ops.mesh.primitive_cube_add(size=.03, location=(0, 0, -.015))
        target = self.scene.designblender.body = bpy.context.object
        g = document.new_garment('Lining')
        g.particle_distance = .002
        g.fabrics[0].thickness /= 32
        p = editing.add_rectangle(g, 'Inside', (0, 0), (.01, .02))
        p.placement = document.Placement(location=(0, 0, -.0000005))
        root = store.create(bpy.context, g)
        self.scene.designblender.garment = root
        cloth = shape_object.sync(root, g)
        start = shape_object.read(cloth).positions
        record(root, cloth, [start, start + (0, 0, .001)])
        settings = root.designblender_finish
        settings.density, settings.thickness = 0, False
        obj, _ = finish_animation.follow(root)
        self.scene.frame_set(1)
        np.testing.assert_allclose(visible(root)[obj.name][:, 2], -.0000005, atol=1e-10)
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        found, = [f for f in check_tools._findings if f.kind == 'finished_crossing']
        self.assertIn(target.name, found.message)
        self.assertIn('is inside', found.message)
        np.testing.assert_allclose(found.detail['marks'][:, :, 2], -.0000005, atol=1e-10)
        self.scene.frame_set(2)
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertFalse(any(f.count for f in check_tools._findings if f.kind == 'finished_crossing'))

    def test_scrub_play_switch_and_return_with_all_details_and_moving_parent(self):
        root, cloth = self.details()
        self.scene.frame_set(1)
        before = visible(root)
        self.assertEqual(len(before), 6)
        root.keyframe_insert('location', frame=1)
        root.location = (.1, -.15, .05)
        root.keyframe_insert('location', frame=3)
        with patch.object(surface_parts, 'playing', return_value=True):
            for frame in (3, 2, 1, 3):
                self.scene.frame_set(frame)
                surface_parts._tick()
                matrix = transform(frame)
                current = visible(root)
                self.assertEqual(current.keys(), before.keys())
                for name, positions in current.items():
                    expected = before[name] @ matrix[:3, :3].T + matrix[:3, 3] + np.array(root.location)
                    np.testing.assert_allclose(positions, expected, atol=2e-6, err_msg=name)
        finished_mesh.show(root, False)
        self.scene.frame_set(2)
        self.assertIn(cloth.name, visible(root))
        finished_mesh.show(root, True)
        self.scene.frame_set(3)
        for name, positions in visible(root).items():
            np.testing.assert_allclose(positions, current[name], atol=2e-6)
        self.assertEqual(bpy.ops.designblender.clear_animation(), {'FINISHED'})
        self.assertFalse(finish_animation.active(root))
        self.assertIn(cloth.name, visible(root))
        self.assertFalse(any(animation_cache.record(o) for o in root.children))

    def test_sculpt_and_animated_shape_keys_turn_with_a_welded_quad_finish(self):
        g, root, cloth = flat_panels(.04)
        settings = root.designblender_finish
        settings.topology, settings.quad_size = 'QUADS', .03
        settings.thickness, settings.density = False, 0
        obj, opened = finished_mesh.create(root, g)
        self.assertFalse(opened)
        before = finish_clearance.shape(obj.data)
        obj.data.vertices[0].co.z += .007
        obj.data.update()
        obj.shape_key_add(name='Basis')
        key = obj.shape_key_add(name='Fold')
        key.data[1].co.z += .012
        key.value = 0
        key.keyframe_insert('value', frame=1)
        key.value = 1
        key.keyframe_insert('value', frame=3)
        playback(root, cloth)
        finish_animation.follow(root)
        self.assertFalse(obj[finished_mesh._OPEN_SEAMS])
        for frame in (3, 1, 2):
            self.scene.frame_set(frame)
            expected = before.copy()
            expected[0, 2] += .007
            expected[1, 2] += .006 * (frame - 1)
            matrix = transform(frame)
            np.testing.assert_allclose(visible(root)[obj.name],
                                       expected @ matrix[:3, :3].T + matrix[:3, 3], atol=2e-6)
        self.assertEqual(len(obj.data.shape_keys.key_blocks), 2)

    def test_bent_recording_matches_finishing_the_captured_frame(self):
        root, cloth = garment()
        original = shape_object.read(cloth).positions
        bent = original.copy()
        bent[:, 2] += .5 * original[:, 1]**2 + .15 * original[:, 0]
        record(root, cloth, [original, bent])
        obj, _ = finish_animation.follow(root)
        self.scene.frame_set(2)
        expected = visible(root)
        self.assertEqual(len(expected), 6)
        np.testing.assert_array_equal(shape_object.read(cloth).positions, original)
        self.assertEqual(bpy.ops.designblender.animation_drape(), {'FINISHED'})
        self.assertFalse(finish_animation.active(root))
        self.assertIs(finished_mesh.create(root, store.load(root))[0], obj)
        captured = visible(root)
        self.assertEqual(captured.keys(), expected.keys())
        for name, positions in expected.items():
            np.testing.assert_allclose(captured[name], positions, atol=2e-6, err_msg=name)

    def test_recording_replaces_avatar_motion_until_cleared(self):
        rig, target = rigged_tubes()
        g, root, cloth = flat_panels(.04)
        shape_object.move(cloth, shape_object.read(cloth).positions + (0, 0, 1.4))
        obj, _ = finished_mesh.create(root, g)
        finish_armature.attach(obj, target)
        bone = rig.pose.bones[0]
        bone.keyframe_insert('location', frame=1)
        bone.location.x = .08
        bone.keyframe_insert('location', frame=3)
        self.scene.frame_set(1)
        before = visible(root)[obj.name]
        playback(root, cloth)
        for _ in range(2):
            finish_animation.follow(root)
            self.scene.frame_set(3)
            matrix = transform(3)
            np.testing.assert_allclose(visible(root)[obj.name],
                                       before @ matrix[:3, :3].T + matrix[:3, 3], atol=2e-6)
        self.assertEqual(bpy.ops.designblender.clear_animation(), {'FINISHED'})
        finished_mesh.show(root, True)
        self.scene.frame_set(3)
        np.testing.assert_allclose(visible(root)[obj.name], before + (.08, 0, 0), atol=2e-6)

    def test_rebake_from_simulated_keeps_every_detail(self):
        root, _ = self.details()
        self.scene.frame_set(3)
        before = visible(root)
        finished_mesh.show(root, False)
        self.scene.frame_set(1)
        surface_parts.refresh(root)
        finish_animation.follow(root)
        self.scene.frame_set(3)
        after = visible(root)
        self.assertEqual(after.keys(), before.keys())
        for name, p in after.items():
            np.testing.assert_allclose(p, before[name], atol=2e-6, err_msg=name)

    def test_evaluated_shell_clears_moving_body_in_both_directions(self):
        target = cylinder(closed=True)
        root, cloth, _, mesh, positions = ring()
        poses = [positions + (0, 0, 0), positions + (.001, 0, 0), positions + (.002, 0, 0)]
        for i in range(3):
            target.location.x = i * .001
            target.keyframe_insert('location', frame=5+i)
        record(root, cloth, poses, start=5)
        with patch.object(shape_object, 'starting_shape', return_value=(mesh, positions, False)):
            obj, opened = finish_animation.follow(root)
        self.assertEqual(opened, 0)
        saved = {}
        for frame in (5, 7, 6, 7, 5):
            self.scene.frame_set(frame)
            p, t = surface(obj)
            collision = body.read(bpy.context, target)
            self.assertFalse(tree(p, t).overlap(tree(collision.positions, collision.triangles)))
            np.testing.assert_allclose(p, saved.setdefault(frame, p), atol=1e-7)
            # Nearest-face ties on the round body can move a contact by a few microns.
            np.testing.assert_allclose(p, saved[5] + ((frame - 5)*.001, 0, 0), atol=1e-5)
        self.scene.frame_set(7)
        with patch.object(check_tools, '_check_shape', return_value=(mesh, positions)), \
             patch.object(check_tools.checks, 'run_all', return_value=[]) as check:
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        np.testing.assert_allclose(check.call_args.args[2], poses[-1], atol=1e-7)

    def test_new_recording_and_finish_edits_cannot_leave_old_playback_visible(self):
        _, root, cloth = flat_panels(.04)
        playback(root, cloth)
        obj, _ = finish_animation.follow(root)
        playback(root, cloth)
        self.assertFalse(finish_animation.active(root))
        self.assertTrue(obj.hide_render)
        self.assertTrue(animation_cache.enabled(cloth))
        finish_animation.follow(root)
        obj.data.vertices[0].co.z += .003
        obj.data.update()
        bpy.context.view_layer.update()
        self.assertFalse(finish_animation.active(root))
        self.assertTrue(obj.hide_render)
        finish_animation.follow(root)
        self.assertTrue(finish_animation.showing(root))
        root.designblender_finish.thickness = False
        self.assertFalse(finish_animation.active(root))
        self.assertTrue(animation_cache.enabled(cloth))

    def test_editing_a_finish_leaves_it_available_for_sculpting_and_rebake(self):
        _, root, cloth = flat_panels(.04)
        playback(root, cloth)
        obj, _ = finish_animation.follow(root)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.context.view_layer.update()
        self.assertFalse(finish_animation.active(root))
        self.assertFalse(obj.hide_viewport)
        self.assertEqual(obj.mode, 'EDIT')
        bpy.ops.object.mode_set(mode='OBJECT')
        obj.shape_key_add(name='Basis')
        obj.shape_key_add(name='Fold').data[0].co.z += .01
        finish_animation.follow(root)
        self.assertTrue(finish_animation.showing(root))
        obj.data.shape_keys.key_blocks['Fold'].value = .25
        bpy.context.view_layer.update()
        self.assertFalse(finish_animation.active(root))
        self.assertTrue(animation_cache.enabled(cloth))

    def test_cache_for_another_mesh_and_missing_source_during_playback(self):
        _, root, cloth = flat_panels(.04)
        record(root, cloth, [np.zeros((len(cloth.data.vertices), 3))])
        writer = animation_cache.writer(3)
        writer.append(np.eye(3))
        writer.close()
        cloth.modifiers[animation_cache.MODIFIER].filepath = writer.path
        with self.assertRaisesRegex(ValueError, 'another mesh'):
            finish_animation.follow(root)
        playback(root, cloth)
        obj, _ = finish_animation.follow(root)
        Path(animation_cache.record(cloth)['path']).unlink()
        self.scene.frame_set(3)
        self.assertTrue(obj.hide_render)
        self.assertFalse(animation_cache.enabled(cloth))
        self.assertIn('missing', root[finish_animation._WARNING])

    def test_missing_wrong_and_outdated_recordings_and_lost_finish_file(self):
        g, root, cloth = flat_panels(.04)
        with self.assertRaisesRegex(ValueError, 'No cloth recording'):
            finish_animation.follow(root)
        playback(root, cloth)
        modifier = cloth.modifiers[animation_cache.MODIFIER]
        source = Path(modifier.filepath)
        modifier.filepath = str(self.folder / 'missing.pc2')
        with self.assertRaisesRegex(ValueError, 'missing'):
            finish_animation.follow(root)
        modifier.filepath = str(source)
        original = source.read_bytes()
        source.write_bytes(original[:-4] + b'bad!')
        with self.assertRaisesRegex(ValueError, 'replaced'):
            finish_animation.follow(root)
        source.write_bytes(original)
        obj, _ = finish_animation.follow(root)
        Path(animation_cache.record(obj)['path']).unlink()
        self.scene.frame_set(3)
        self.assertFalse(finish_animation.active(root))
        self.assertTrue(obj.hide_render)
        self.assertIn('missing', root[finish_animation._WARNING])
        finish_animation.follow(root)
        g.pieces[0].name = 'New cloth'
        store.save(root, g)
        self.assertFalse(finish_animation.active(root))
        self.assertTrue(obj.hide_render)
        with self.assertRaisesRegex(ValueError, 'out of date'):
            finish_animation.follow(root)

    def test_failed_rebake_restores_the_previous_playback(self):
        root, cloth = self.details()
        before = visible(root)
        old = {o.name: o.get(animation_cache.PROPERTY) for o in root.children}
        with patch.object(finish_animation.Recording, '_write', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(ValueError, 'disk full'):
                finish_animation.follow(root)
        self.assertEqual(self.scene.frame_current_final, 2.5)
        self.assertEqual(old, {o.name: o.get(animation_cache.PROPERTY) for o in root.children})
        for name, expected in before.items():
            np.testing.assert_allclose(visible(root)[name], expected, atol=1e-6)

    def test_save_after_bad_relink_preserves_project_and_backup_recording(self):
        root, cloth = self.details()
        path = self.folder / 'dress.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        modifier = animation_cache.modifier_for(cloth)
        original = animation_cache._cache_path(modifier)
        contents = original.read_bytes()
        damaged = self.folder / original.name
        damaged.write_bytes(contents[:-4] + b'bad!')
        modifier.filepath = str(damaged)
        self.scene.frame_set(2)
        self.assertIn('damaged', root[finish_animation._WARNING])
        bpy.ops.wm.save_mainfile()
        self.assertEqual(original.read_bytes(), contents)
        bpy.ops.wm.open_mainfile(filepath=str(path) + '1')
        root = bpy.context.scene.designblender.garment
        bpy.context.scene.frame_set(3)
        self.assertTrue(finish_animation.showing(root))
        self.assertEqual(animation_cache._cache_path(animation_cache.modifier_for(shape_object.find(root))), original)

    def test_damaged_middle_frame_is_rejected_by_follow_drape_and_keep_still(self):
        root, cloth = garment()
        playback(root, cloth)
        self.scene.frame_set(2)
        before = shape_object.read(cloth).positions
        path = Path(animation_cache.record(cloth)['path'])
        with path.open('r+b') as stream:
            stream.seek(32 + 12 * len(before))
            stream.write(struct.pack('<f', 11.))
        with self.assertRaisesRegex(ValueError, 'damaged'):
            finish_animation.follow(root)
        self.assertFalse(animation_cache.enabled(cloth))
        with self.assertRaisesRegex(ValueError, 'Simulate Too'):
            animation_cache.require_range(root, 1, 3)
        with self.assertRaisesRegex(RuntimeError, 'damaged'):
            bpy.ops.designblender.animation_drape()
        np.testing.assert_array_equal(shape_object.read(cloth).positions, before)
        # First Save must not publish the rejected file into a new project either.
        bpy.ops.wm.save_as_mainfile(filepath=str(self.folder / 'new.blend'))
        self.assertFalse((self.folder / 'new_cache' / path.name).exists())
        self.assertEqual(animation_cache._cache_path(animation_cache.modifier_for(cloth)), path)

    def test_restoring_a_missing_recording_allows_a_new_bake(self):
        root, cloth = self.details()
        path = Path(animation_cache.record(cloth)['path'])
        moved = path.rename(path.with_suffix('.moved'))
        self.scene.frame_set(1)
        self.assertFalse(animation_cache.enabled(cloth))
        moved.rename(path)
        finish_animation.follow(root)
        self.scene.frame_set(3)
        self.assertTrue(finish_animation.showing(root))
        self.assertTrue(animation_cache.modifier_for(cloth).show_viewport)
        self.assertEqual(bpy.ops.designblender.animation_drape(), {'FINISHED'})

    def test_first_bake_leaves_a_custom_detail_cache_alone(self):
        root, cloth = garment()
        playback(root, cloth)
        trim = trim_mesh.find(root)
        writer = animation_cache.writer(len(trim.data.vertices))
        writer.append(points(trim))
        writer.close()
        custom = trim.modifiers.new(animation_cache.MODIFIER, 'MESH_CACHE')
        custom.cache_format, custom.filepath = 'PC2', writer.path
        with self.assertRaisesRegex(ValueError, 'Rename'):
            finish_animation.follow(root)
        self.assertEqual(bpy.ops.designblender.clear_animation(), {'FINISHED'})
        self.assertEqual(trim.modifiers[animation_cache.MODIFIER].filepath, writer.path)

    def test_renamed_caches_rebake_once_and_clear_even_after_reopen(self):
        root, cloth = self.details()
        for item in root.children:
            animation_cache.modifier_for(item).name = 'My playback'
        self.scene.frame_set(1)
        self.assertTrue(finish_animation.active(root))
        finish_animation.follow(root)
        path = self.folder / 'renamed.blend'
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        bpy.ops.wm.open_mainfile(filepath=str(path))
        root = bpy.context.scene.designblender.garment
        self.assertTrue(finish_animation.active(root))
        for item in root.children:
            self.assertEqual([m.name for m in item.modifiers if m.type == 'MESH_CACHE'], ['My playback'])
        self.assertEqual(bpy.ops.designblender.clear_animation(), {'FINISHED'})
        self.assertFalse(any(m.type == 'MESH_CACHE' for o in root.children for m in o.modifiers))
        finished_mesh.show(root, True)
        bpy.context.scene.frame_set(1)
        obj = finished_mesh.find(root)
        before = visible(root)[obj.name]
        bpy.context.scene.frame_set(3)
        np.testing.assert_array_equal(visible(root)[obj.name], before)

    def test_button_faces_keep_their_slots_and_can_split_into_two_colors(self):
        root, cloth = garment()
        g = store.load(root)
        piece = g.pieces[0]
        buttons.add(g, piece.id, (0, .19), color=tuple(piece.buttons[0].color))
        contrast = colorways.add(g, 'Contrast')
        contrast.colors[piece.buttons[-1].id] = (1., 0., 0.)
        store.save(root, g)
        playback(root, cloth)
        finish_animation.follow(root)
        obj = button_mesh.find(root)
        saved = animation_cache.record(obj)

        def slots():
            return np.array([p.material_index for p in obj.data.polygons])

        original = slots()
        self.assertEqual(set(original), {0, 1, 2})
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {'FINISHED'})
        np.testing.assert_array_equal(slots(), original)
        root.designblender_finish.colorway = contrast.id
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {'FINISHED'})
        self.scene.frame_set(3)
        surface_parts._tick()
        self.assertEqual(animation_cache.record(obj), saved)
        expected = original.copy()
        expected[len(expected)//2:] += 3
        np.testing.assert_array_equal(slots(), expected)
        np.testing.assert_allclose(obj.data.materials[3].diffuse_color[:3], (1, 0, 0))

    def test_rigged_hardware_keeps_its_weights_for_game_asset_after_switch(self):
        rig, target = rigged_tubes()
        root, cloth = garment()
        shape_object.move(cloth, shape_object.read(cloth).positions + (0, 0, 1.25))
        obj, _ = finished_mesh.create(root, store.load(root))
        finish_armature.attach(obj, target)
        surface_parts.refresh(root)
        playback(root, cloth)
        finish_animation.follow(root)
        buckle = hardware_mesh.instances(root)[0][hardware_mesh.MARK]
        names = [bone.name for bone in rig.data.bones]
        weights = hardware_mesh.anchor_weights(root, buckle, names)
        finished_mesh.show(root, False)
        self.scene.frame_set(3)
        finished_mesh.show(root, True)
        self.scene.frame_set(2)
        np.testing.assert_array_equal(hardware_mesh.anchor_weights(root, buckle, names), weights)
        job = game_asset.make(root, 256, [1000], False)
        try:
            next(job)
            self.assertGreater(next(job)[0], 0)  # includes reading the rigged hardware
        finally:
            job.close()

    def test_keyed_modifier_lifts_details_on_the_same_frame_as_the_shell(self):
        root, cloth = garment()
        obj, _ = finished_mesh.create(root, store.load(root))
        lift = obj.modifiers.new('Lift', 'DISPLACE')
        lift.direction, lift.mid_level = 'Z', 0.
        for frame, strength in ((1, 0.), (3, .1)):
            lift.strength = strength
            lift.keyframe_insert('strength', frame=frame)
        record(root, cloth, [shape_object.read(cloth).positions] * 3)
        finish_animation.follow(root)
        self.scene.frame_set(1)
        before = visible(root)
        self.assertEqual(len(before), 6)
        for frame in (2, 3, 1):
            self.scene.frame_set(frame)
            for name, p in visible(root).items():
                np.testing.assert_allclose(p, before[name] + (0, 0, .05*(frame-1)), atol=2e-6, err_msg=name)

    def test_check_uses_both_recordings_with_simulated_and_finished_neighbour(self):
        root, cloth = panel('Inner', 1.)
        other, outer = panel('Outer', 1.15)
        self.scene.designblender.garment = root
        a, b = shape_object.read(cloth), shape_object.read(outer)
        lifted = a.positions + (0, 0, .5)
        crossing = (b.positions - (0, 0, 1.15)) @ np.array(Matrix.Rotation(1.2, 3, 'X')).T + (.013, .005, 1.5)
        record(root, cloth, [a.positions, lifted])
        record(other, outer, [b.positions, crossing])
        expected = checks.check_surface_crossings(lifted, a.triangles, crossing, b.triangles)
        self.assertGreater(expected.count, 0)
        finish_animation.follow(root)
        for finished in (False, True):
            if finished:
                finish_animation.follow(other)
            self.scene.frame_set(2)
            for mode in ('STILL', 'SIMULATE', 'IGNORE'):
                outfit.choose(root, other, mode)
                self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
                found = next(f for f in check_tools._findings if f.kind == 'garment_crossing')
                self.assertEqual(found.count, 0 if mode == 'IGNORE' else expected.count)

    def test_check_keeps_first_pose_sheet_thickness_and_restores_subframe(self):
        bpy.ops.mesh.primitive_plane_add(size=1)
        target = bpy.context.object
        self.scene.designblender.body = target
        for frame, scale in ((1, 1), (2, 10)):
            target.scale = (scale, scale, 1)
            target.keyframe_insert('scale', frame=frame)
        root, cloth = panel('Cover', .003)
        self.scene.designblender.garment = root
        record(root, cloth, [shape_object.read(cloth).positions] * 3)
        finish_animation.follow(root)
        self.scene.frame_set(2, subframe=.25)
        with patch.object(checks, 'run_all', wraps=checks.run_all) as check:
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertEqual(self.scene.frame_current_final, 2.25)
        self.assertAlmostEqual(np.abs(check.call_args.args[3][:, 2]).max(), .0005)
        self.assertFalse(any(f.count for f in check_tools._findings if f.kind == 'finished_crossing'))

    def test_cancel_placement_uses_displayed_angles_and_local_mesh(self):
        root, cloth = panel('Panel', .3)
        self.scene.designblender.garment = root
        g = store.load(root)
        g.pieces[0].placement.rotation = tuple(Euler((.2, .4, .7)).to_quaternion())
        store.save(root, g)
        root.keyframe_insert(data_path='location', frame=1)
        root.location.x = .1
        root.keyframe_insert(data_path='location', frame=2)
        playback(root, cloth)
        finish_animation.follow(root)
        settings = self.scene.designblender_placement
        mesh, text = cloth.data, root[store.PROPERTY]
        count = len(bpy.data.meshes)
        for field in ('rotation', 'location'):
            original = tuple(getattr(settings, field))
            setattr(settings, field, (original[0] + .02, *original[1:]))
            self.scene.frame_set(2)
            setattr(settings, field, original)
            placement_tools._forget_field_edit()
            self.scene.frame_set(1)
            self.assertEqual((cloth.data, root[store.PROPERTY]), (mesh, text))
            self.assertEqual(len(bpy.data.meshes), count)
            self.assertTrue(animation_cache.enabled(cloth) and finish_animation.showing(root))

    def test_cancel_one_rotation_axis_keeps_the_drape_and_recordings_after_reopen(self):
        root, cloth = panel('Panel', .3)
        self.scene.designblender.garment = root
        g = store.load(root)
        g.pieces[0].placement.rotation = tuple(Euler((.3, .45, .65)).to_quaternion())
        store.save(root, g)
        shape_object.sync(root, g, [g.pieces[0].id])
        shape_object.move(cloth, shape_object.read(cloth).positions - (0, 0, .035))
        playback(root, cloth)
        finish_animation.follow(root)
        text, local = root[store.PROPERTY], shape_object.local_positions(cloth)
        settings = self.scene.designblender_placement
        for axis in range(3):
            start = settings.rotation[axis]
            settings.rotation[axis] += .3
            self.assertNotEqual(root[store.PROPERTY], text)
            settings.rotation[axis] = start
            fabric_panels._forget_field_edit()
            self.assertEqual(root[store.PROPERTY], text)
            np.testing.assert_array_equal(shape_object.local_positions(cloth), local)
            self.assertTrue(animation_cache.enabled(cloth) and finish_animation.showing(root))
        path = str(self.folder / 'Rotation.blend')
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        root = state.root(bpy.context)
        cloth = shape_object.find(root)
        self.assertEqual(root[store.PROPERTY], text)
        np.testing.assert_array_equal(shape_object.local_positions(cloth), local)
        self.assertTrue(animation_cache.enabled(cloth) and finish_animation.showing(root))

    def test_pattern_preview_reports_a_lost_button_only_on_commit(self):
        root, _ = panel('Panel', .3)
        self.scene.designblender.garment = root
        g = store.load(root)
        piece = g.pieces[0]
        button = buttons.add(g, piece.id, (.17, -.25))
        store.save(root, g)
        state.selection.add(piece.outline[0].end)
        settings = self.scene.designblender_fabric
        original = settings.point_x
        with patch.object(store, 'bpy') as blender:
            report = blender.ops.designblender._fabric_report
            settings.point_x = original * .1
            self.assertFalse(store.load(root).pieces[0].buttons)
            settings.point_x = original
            fabric_panels._forget_field_edit()
            report.assert_not_called()
            settings.point_x = original * .1
            report.assert_not_called()
            fabric_panels._forget_field_edit()
            report.assert_called_once_with('EXEC_DEFAULT', message=f'Removed buttons and buttonholes: {button.id}')

    def test_pattern_preview_keeps_button_and_only_discards_bake_on_commit(self):
        root, cloth = panel('Panel', .3)
        self.scene.designblender.garment = root
        g = store.load(root)
        piece = g.pieces[0]
        buttons.add(g, piece.id, (.17, -.25))
        store.save(root, g)
        playback(root, cloth)
        finish_animation.follow(root)
        button = button_mesh.find(root)
        button.modifiers.new('Hand bevel', 'BEVEL')
        data = button.data
        meshes = len(bpy.data.meshes)
        state.selection.add(piece.outline[0].end)
        settings = self.scene.designblender_fabric
        original = settings.point_x
        settings.point_x = original * .1
        self.assertFalse(store.load(root).pieces[0].buttons)
        settings.point_x = original
        fabric_panels._forget_field_edit()
        self.scene.frame_set(2)
        self.assertTrue(finish_animation.showing(root))
        self.assertEqual(button_mesh.find(root), button)
        self.assertEqual(button.data, data)
        self.assertIn('Hand bevel', button.modifiers)
        self.assertEqual(len(bpy.data.meshes), meshes)
        settings.point_x = original * .1
        fabric_panels._forget_field_edit()
        self.assertFalse(finish_animation.active(root) or animation_cache.enabled(cloth))
        self.assertIsNone(button_mesh.find(root))
        self.assertEqual(len(bpy.data.meshes), meshes - 1)

    def test_cancel_fields_preserves_every_baked_detail_and_the_displayed_frame(self):
        root, cloth = garment()
        g = store.load(root)
        pin = pins.add(g, g.pieces[0].id, (0, 0))
        store.save(root, g)
        pin_tools.select(bpy.context, pin.id)
        playback(root, cloth)
        finish_animation.follow(root)
        root.rotation_euler.z, root.location = .32, (1, 2, 3)
        root.scale = (.85,) * 3
        self.scene.frame_set(2, subframe=.5)
        before = visible(root)
        saved = {o.name: o[animation_cache.PROPERTY] for o in root.children}
        for settings, field, change in ((self.scene.designblender_pin, 'radius', 15),
                                        (self.scene.designblender_placement, 'location', (.1, 0, 1))):
            value = getattr(settings, field)
            original = tuple(value) if field == 'location' else value
            setattr(settings, field, change)
            bpy.context.view_layer.update()
            self.assertFalse(animation_cache.enabled(cloth))
            setattr(settings, field, original)
            self.scene.frame_set(1)
            self.scene.frame_set(2, subframe=.5)
            self.assertTrue(finish_animation.showing(root))
            self.assertNotIn(finish_animation._WARNING, root)
            self.assertEqual(saved, {o.name: o[animation_cache.PROPERTY] for o in root.children})
            for name, expected in before.items():
                np.testing.assert_allclose(visible(root)[name], expected, atol=1e-6)

    def test_detail_edit_only_retires_the_finished_bake_on_commit(self):
        root, cloth = self.details()
        state.selection.add(store.load(root).pieces[0].buttons[0].id)
        settings = self.scene.designblender_buttons
        original = settings.diameter
        settings.diameter = 24
        self.assertTrue(animation_cache.enabled(cloth))
        settings.diameter = original
        fabric_panels._forget_field_edit()
        self.assertTrue(finish_animation.showing(root))
        settings.diameter = 24
        fabric_panels._forget_field_edit()
        self.assertTrue(animation_cache.enabled(cloth))
        self.assertFalse(finish_animation.active(root))

    def test_save_during_detail_edit_retires_only_the_finished_bake(self):
        root, cloth = self.details()
        state.selection.add(store.load(root).pieces[0].buttons[0].id)
        self.scene.designblender_buttons.diameter = 30
        path = str(self.folder / 'button.blend')
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        root = state.root(bpy.context)
        self.assertAlmostEqual(store.load(root).pieces[0].buttons[0].diameter, .03)
        self.assertTrue(animation_cache.enabled(shape_object.find(root)))
        self.assertFalse(finish_animation.active(root))
        self.assertIn('Follow Animation again', root[finish_animation._WARNING])

    def test_stitch_name_keeps_the_finished_recording_but_spacing_changes_it(self):
        root, cloth = self.details()
        g = store.load(root)
        g.stitches[0].name = 'Left edge'
        store.save(root, g)
        self.assertTrue(finish_animation.showing(root))
        self.assertFalse(finished_mesh.stale(root))
        g.stitches[0].gap *= 2
        store.save(root, g)
        self.assertFalse(finish_animation.active(root))
        self.assertTrue(animation_cache.enabled(cloth))

    def test_print_field_uses_the_renamed_source_cache(self):
        g, root, cloth = flat_panels(.04)
        state.selection.add(g.pieces[0].id)
        playback(root, cloth)
        finish_animation.follow(root)
        source = animation_cache.modifier_for(cloth)
        source.name = 'Custom motion'
        settings = self.scene.designblender_fabric
        settings.piece_print_x = 10
        self.assertEqual(settings.piece_print_x, 10)
        self.assertNotIn(root, animation_cache._staging)
        self.scene.frame_set(2)
        self.assertTrue(finish_animation.showing(root))
        self.assertEqual(animation_cache.modifier_for(cloth), source)

    def test_cancel_fold_preview_restores_finished_playback(self):
        g, root, cloth = flat_panels(.04)
        playback(root, cloth)
        obj, _ = finish_animation.follow(root)
        before = visible(root)[obj.name]
        finished_mesh.show(root, False)
        turn, mesh = fold_tools._turn(bpy.context, root, g, [g.seams[0].id], False)
        fold_tools._check_preview(cloth, mesh)
        preview = fold_tools._Preview(cloth)
        turn.to(1., max_steps=1)
        preview.move(turn.positions)
        bpy.context.view_layer.update()
        preview.restore()
        bpy.context.view_layer.update()
        self.assertTrue(finish_animation.active(root))
        finished_mesh.show(root, True)
        self.scene.frame_set(3)
        matrix = transform(3)
        np.testing.assert_allclose(visible(root)[obj.name], before @ matrix[:3, :3].T + matrix[:3, 3], atol=2e-6)

    def test_hiding_a_piece_only_hides_its_hardware_in_simulated_view(self):
        root, _ = self.details()
        self.scene.frame_set(3)
        buckle = hardware_mesh.instances(root)[0]
        expected = visible(root)[buckle.name]
        finished_mesh.show(root, False)
        state.selection.clear()
        state.selection.add(store.load(root).pieces[0].id)
        self.assertEqual(bpy.ops.designblender.hide_pieces(action='HIDE'), {'FINISHED'})
        self.scene.frame_set(1)
        surface_parts._tick()
        self.assertTrue(finish_animation.active(root))
        self.assertTrue(buckle.hide_viewport and buckle.hide_render)
        self.assertEqual(bpy.ops.designblender.hide_pieces(action='SHOW'), {'FINISHED'})
        finished_mesh.show(root, True)
        self.scene.frame_set(3)
        self.assertTrue(finish_animation.showing(root))
        np.testing.assert_allclose(visible(root)[buckle.name], expected, atol=2e-6)

    def test_one_hundred_twenty_five_buckles_do_not_force_repeated_file_reads(self):
        root, cloth = garment()
        g = store.load(root)
        hardware.copy_along(g, g.pieces[0].hardware[0].id, 124, start=(0, -.29), end=(0, .29))
        store.save(root, g)
        playback(root, cloth)
        finish_animation.follow(root)
        self.assertEqual(len(hardware_mesh.instances(root)), 125)
        finish_animation._check(self.scene)
        with patch.object(point_cache, 'verify', wraps=point_cache.verify) as verify:
            self.scene.frame_set(2)
            self.scene.frame_set(3)
            verify.assert_not_called()
            path = Path(animation_cache.record(hardware_mesh.instances(root)[0])['path'])
            path.write_bytes(path.read_bytes()[:-1])
            self.scene.frame_set(1)
            self.assertFalse(finish_animation.active(root))
            verify.assert_called_once()

    def test_save_as_and_move_project_with_relative_caches(self):
        root, _ = self.details()
        name = root.name
        self.scene.frame_set(3)
        expected = visible(root)
        directory = self.folder / 'copied'
        directory.mkdir()
        bpy.ops.wm.save_as_mainfile(filepath=str(self.folder / 'first.blend'))
        bpy.ops.wm.save_as_mainfile(filepath=str(directory / 'second.blend'))
        moved = self.folder / 'relocated'
        shutil.move(directory, moved)
        bpy.ops.wm.open_mainfile(filepath=str(moved / 'second.blend'))
        root = bpy.data.objects[name]
        bpy.context.scene.frame_set(1)
        bpy.context.scene.frame_set(3)
        self.assertTrue(finish_animation.active(root))
        for item in root.children:
            path = item.modifiers[animation_cache.MODIFIER].filepath
            self.assertTrue(path.startswith('//'), path)
            self.assertEqual(Path(path[2:]).parent, Path('second_cache'))
        for name, positions in expected.items():
            np.testing.assert_allclose(visible(root)[name], positions, atol=1e-6)

    def test_blender_alembic_and_usd_round_trip_every_mesh(self):
        root, _ = self.details()
        self.scene.frame_start, self.scene.frame_end = 1, 3
        expected = {}
        for frame in (1, 3):
            self.scene.frame_set(frame)
            expected[frame] = {len(p): p for p in visible(root).values()}
        self.assertEqual(len(expected[1]), 6)
        abc, usd = [str(self.folder / ('garment.' + ext)) for ext in ('abc', 'usdc')]
        bpy.ops.wm.alembic_export(filepath=abc, start=1, end=3, apply_subdiv=True,
                                  export_custom_properties=False,
                                  as_background_job=False, use_instancing=False)
        bpy.ops.wm.usd_export(filepath=usd, export_animation=True,
                              export_custom_properties=False, export_subdivision='TESSELLATE',
                              export_materials=False, export_armatures=False, export_shapekeys=False)
        # Release imported cache files before TemporaryDirectory removes them on Windows.
        self.addCleanup(bpy.ops.wm.read_factory_settings, use_empty=True)
        for importer, path in ((bpy.ops.wm.alembic_import, abc), (bpy.ops.wm.usd_import, usd)):
            with self.subTest(path=path):
                previous = set(bpy.data.objects)
                self.assertEqual(importer(filepath=path), {'FINISHED'})
                meshes = [o for o in set(bpy.data.objects) - previous if o.type == 'MESH']
                self.assertEqual(len(meshes), 6)
                for frame in (3, 1):
                    self.scene.frame_set(frame)
                    graph = bpy.context.evaluated_depsgraph_get()
                    for obj in meshes:
                        p = points(obj, graph)
                        np.testing.assert_allclose(p, expected[frame][len(p)], atol=3e-6, err_msg=obj.name)

    def test_sansar_writes_the_same_drape_during_playback(self):
        from blender.test_sansar_export import _closed_tube_garment
        from blender.test_sansar_v2_export import show
        from designblender.blender import sansar_export
        root, _ = show(_closed_tube_garment(.1))
        path = self.folder / 'tube.glb'

        def exported(version):
            sansar_export.export(bpy.context, root, str(path), format=version)
            return path.read_bytes()

        before = {version: exported(version) for version in ('V1', 'V2')}
        playback(root, shape_object.find(root))
        finish_animation.follow(root)
        self.scene.frame_set(3)
        for version in before:
            self.assertEqual(exported(version), before[version])
