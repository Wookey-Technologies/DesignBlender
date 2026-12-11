# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import (animation, animation_cache, finish_rebuild, finished_mesh, fit, hidden_pieces, shape_object, state, store,
                                  surface_parts, tack_body, tack_tools, tack_view)
from designblender.core import document, editing, tacks


def cube(z=.8, subdivide=False):
    bpy.ops.mesh.primitive_cube_add(size=.2, location=(0, 0, z))
    obj = bpy.context.object
    if subdivide:
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.subdivide(number_cuts=1)
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.update()
    return obj


class TacksBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.target = cube()
        bpy.context.scene.designblender.body = self.target
        garment = document.new_garment('Tacks')
        garment.particle_distance = .025
        piece = editing.add_rectangle(garment, 'Panel', (-.12, -.12), (.12, .12))
        piece.placement = document.Placement(location=(0, 0, .95))
        self.created = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = self.created
        fingerprint, points, triangles = tack_body.surface(bpy.context, self.target)
        face = triangles[np.argmax(points[triangles].mean(axis=1)[:, 2])]
        self.place = points[face].mean(axis=0)
        point = tack_body.make(self.created, fingerprint, face, (1/3, 1/3, 1/3), self.place)
        self.tack = tacks.add(garment, piece.id, (-.05, -.05), body=point, length=.01)
        self.cloth = tacks.add(garment, piece.id, (.07, -.07), piece.id, (.07, .07))
        store.save(self.created, garment)
        shape_object.sync(self.created, garment)
        bpy.context.view_layer.update()

    def root(self):
        return state.root(bpy.context)

    def test_body_place_follows_pose_and_new_topology_is_found_or_removed_with_a_message(self):
        root = self.root()
        self.target.location.x += .02
        bpy.context.view_layer.update()
        places, moved, warnings = tack_body.resolve(bpy.context, root, store.load(root), self.target)
        np.testing.assert_allclose(places[self.tack.id], self.place + (.02, 0, 0), atol=1e-7)
        np.testing.assert_allclose(moved[self.tack.id].position, self.place + (.02, 0, 0), atol=1e-7)
        self.assertEqual(warnings, [])
        target = cube(subdivide=True)
        places, moved, warnings = tack_body.resolve(bpy.context, root, store.load(root), target)
        self.assertIn(self.tack.id, moved)
        self.assertIn('nearest place', warnings[0])
        tack_body.keep(root, places, moved)
        self.assertEqual(store.load(root).tacks[0].body.mesh, tack_body.surface(bpy.context, target)[0])
        target = cube(z=4, subdivide=True)
        # A different topology is needed; moving the same mesh preserves its anchor.
        target.modifiers.new('More faces', 'TRIANGULATE')
        bpy.context.view_layer.update()
        places, moved, warnings = tack_body.resolve(bpy.context, root, store.load(root), target)
        self.assertEqual(places, {})
        self.assertIn('removed', warnings[0])
        tack_body.keep(root, places, moved)
        self.assertEqual([t.id for t in store.load(root).tacks], [self.cloth.id])

    def test_fit_and_apply_empty_size_keep_body_places_in_the_scene(self):
        root = self.root()
        root.matrix_world = Matrix.Translation((1, -2, .2)) @ Matrix.Rotation(.4, 4, 'Z') @ Matrix.Scale(1.5, 4)
        bpy.context.view_layer.update()
        point = store.load(root).tacks[0].body
        before = np.array(root.matrix_world) @ np.r_[point.position, 1]
        shape_object.apply_size(root)
        after = np.array(root.matrix_world) @ np.r_[store.load(root).tacks[0].body.position, 1]
        np.testing.assert_allclose(after, before, atol=1e-6)
        _, fitted, _ = fit.keep(root, 1.2)
        np.testing.assert_allclose(fitted.tacks[0].body.position, store.load(root).tacks[0].body.position)
        self.assertEqual(fitted.tacks[0].length, .01)
        places, _, warnings = tack_body.resolve(bpy.context, root, fitted, self.target)
        np.testing.assert_allclose(places[self.tack.id], self.place)
        self.assertEqual(warnings, [])

    def test_replacing_a_moved_body_uses_the_last_resolved_place(self):
        root = self.root()
        self.target.location.x += .3
        bpy.context.view_layer.update()
        places, moved, warnings = tack_body.resolve(bpy.context, root, store.load(root), self.target)
        self.assertEqual(warnings, [])
        tack_body.keep(root, places, moved)
        target = cube(subdivide=True)
        target.location.x += .3
        bpy.context.view_layer.update()
        places, moved, warnings = tack_body.resolve(bpy.context, root, store.load(root), target)
        self.assertIsNotNone(moved[self.tack.id])
        np.testing.assert_allclose(places[self.tack.id], self.place + (.3, 0, 0), atol=1e-7)
        tack_body.keep(root, places, moved)
        self.assertEqual(len(store.load(root).tacks), 2)

    def test_finished_surface_has_pattern_positions_for_tack_marks(self):
        root = self.root()
        finished, _ = finished_mesh.create(root, store.load(root))
        finished_mesh.show(root, True)
        bpy.context.view_layer.update()
        self.assertIs(surface_parts._source(root), finished)
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        region = next(r for r in area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(area=area, region=region):
            with patch.object(tack_view.view3d_utils, 'location_3d_to_region_2d', return_value=(100., 100.)):
                marks = tack_view.markers(bpy.context, store.load(root))
        self.assertEqual(len(marks), 2)
        np.testing.assert_allclose(marks[0][1][1], self.place, atol=1e-6)
        half = store.load(root).fabrics[0].thickness / 2
        np.testing.assert_allclose(marks[0][1][0], (-.05, -.05, .95 + half), atol=1e-6)

    def test_hidden_pieces_hide_tack_marks_on_stopped_and_live_cloth(self):
        root = self.root()
        garment = store.load(root)
        mesh = shape_object.read(shape_object.find(root))
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        region = next(r for r in area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(area=area, region=region):
            with patch.object(tack_view.view3d_utils, 'location_3d_to_region_2d', return_value=(100., 100.)):
                for options in ({}, dict(mesh=mesh, positions=mesh.positions)):
                    with self.subTest(live=bool(options)):
                        self.assertEqual(len(tack_view.markers(bpy.context, garment, **options)), 2)
                        hidden_pieces.choose(root, [garment.pieces[0].id])
                        self.assertEqual(tack_view.markers(bpy.context, garment, **options), [])
                        hidden_pieces.choose(root, [])
                        self.assertEqual(len(tack_view.markers(bpy.context, garment, **options)), 2)

    def test_rebuild_updates_body_tacks_and_preserves_the_old_finish(self):
        root = self.root()
        old, _ = finished_mesh.create(root, store.load(root))
        old[finished_mesh._BODY] = self.target
        old_points = np.array([v.co for v in old.data.vertices])
        target = cube(subdivide=True)
        bpy.context.scene.designblender.body = target
        replacement, _ = finish_rebuild.rebuild(root, target)
        self.assertIsNot(replacement, old)
        self.assertTrue(old.get(finish_rebuild.BACKUP))
        np.testing.assert_array_equal([v.co for v in old.data.vertices], old_points)
        self.assertEqual(store.load(root).tacks[0].body.mesh, tack_body.surface(bpy.context, target)[0])
        self.assertEqual(len(store.load(root).tacks), 2)

    def test_failed_rebuild_does_not_update_body_anchors(self):
        root = self.root()
        old, _ = finished_mesh.create(root, store.load(root))
        old[finished_mesh._BODY] = self.target
        before = root[store.PROPERTY]
        target = cube(subdivide=True)
        with patch.object(finished_mesh, '_create', side_effect=ValueError('Cannot rebuild')):
            with self.assertRaisesRegex(ValueError, 'Cannot rebuild'):
                finish_rebuild.rebuild(root, target)
        self.assertEqual(root[store.PROPERTY], before)
        self.assertIs(finished_mesh.find(root), old)

    def test_save_reopen_and_undo_redo_changes_and_removal(self):
        root = self.root()
        name = root.name
        original = root[store.PROPERTY]
        bpy.ops.ed.undo_push(message='Tacks')
        tack_tools.selected = (name, self.tack.id)
        bpy.context.scene.designblender_tacks.length = 25
        bpy.ops.ed.undo_push(message='Tack length')
        changed = root[store.PROPERTY]
        bpy.ops.designblender.tack_command(action='DELETE', tack_id=self.tack.id)
        deleted = root[store.PROPERTY]
        bpy.ops.ed.undo()
        self.assertEqual(self.root()[store.PROPERTY], changed)
        bpy.ops.ed.undo()
        self.assertEqual(self.root()[store.PROPERTY], original)
        bpy.ops.ed.redo()
        bpy.ops.ed.redo()
        self.assertEqual(self.root()[store.PROPERTY], deleted)
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'tacks.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        self.assertEqual(bpy.data.objects[name][store.PROPERTY], deleted)

    def test_animation_uses_body_tacks_with_animated_wind_and_records_the_result(self):
        settings = bpy.context.scene.designblender_simulation
        settings.start_frame, settings.end_frame, settings.gravity = 1, 24, False
        self.target.keyframe_insert('location', frame=1)
        self.target.location.x += .05
        self.target.keyframe_insert('location', frame=24)
        bpy.ops.designblender.add_wind()
        field = bpy.context.object.field
        field.strength, field.noise = 1., .5
        job = animation.Job(bpy.context)
        message = None
        try:
            deadline = time.monotonic() + 60
            while message is None and time.monotonic() < deadline:
                message = job.tick(bpy.context)
                time.sleep(.001)
        finally:
            message = job.close(message or 'Timed out')
        self.assertIn('Animation complete', message)
        held = next(t for t in job.data.tacks if t.b is None)
        points = animation_cache.positions(job.obj, 24)
        self.assertLess(np.linalg.norm(held.a.center(points) - self.place - (.05, 0, 0)), .025)
        self.assertIsNotNone(animation_cache.record(job.obj))
        saved = store.load(self.root()).tacks[0].body
        np.testing.assert_allclose(saved.position, self.place + (.05, 0, 0), atol=1e-7)
        self.assertTrue(animation_cache.enabled(job.obj))
        self.assertFalse(job.changed(bpy.context))


if __name__ == '__main__':
    unittest.main()
