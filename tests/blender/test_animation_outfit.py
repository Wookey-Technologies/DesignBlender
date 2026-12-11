# SPDX-License-Identifier: Apache-2.0
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Vector

import designblender
from designblender import solver
from designblender.blender import animation, animation_cache, body, outfit, shape_object, store, tack_body
from designblender.core import measure, tacks
from designblender.solver.point_holds import patch as grip
from outfit_samples import garments
from worn_outfit import touching_order


def complete(job, frame=None):
    deadline = time.monotonic()+40
    while time.monotonic() < deadline:
        message = job.tick(bpy.context)
        if message:
            return message
        if frame is not None and job.completed >= frame:
            job.runner.stop()
            return 'Stopped'
        time.sleep(.002)
    raise AssertionError('Animation timed out')


class AnimationOutfitTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.roots, _ = garments()
        self.scene = bpy.context.scene
        settings = self.scene.designblender_simulation
        settings.start_frame, settings.end_frame, settings.gravity = 1, 4, False
        outfit.choose(self.roots[1], self.roots[0], 'SIMULATE')

    def job(self):
        job = animation.Job(bpy.context)
        self.addCleanup(lambda: job.close('Cleanup', keep=False) if job.runner.alive() else None)
        return job

    def record(self):
        job = self.job()
        message = complete(job)
        self.assertEqual(message, 'Animation complete')
        job.close(message)
        return [shape_object.find(root)[animation_cache.PROPERTY] for root in self.roots]

    def assert_records(self, expected):
        self.assertEqual([shape_object.find(root).get(animation_cache.PROPERTY) for root in self.roots], expected)
        for root in self.roots:
            obj = shape_object.find(root)
            self.assertTrue(obj.modifiers[animation_cache.MODIFIER].show_viewport)

    def test_completed_samples_are_staged_until_every_garment_finishes(self):
        previous = self.record()
        job = self.job()
        complete(job, 2)
        self.assert_records(previous)
        message = job.close('Stopped')
        self.assertIn('Kept frames 1–2', message)
        self.assertEqual([animation_cache.record(shape_object.find(r))['end'] for r in self.roots], [2, 2])

    def test_moving_roots_keep_the_starting_drapes_under_playback(self):
        self.scene.frame_set(1)
        before = [shape_object.read(shape_object.find(root)).positions for root in self.roots]
        for index, root in enumerate(self.roots):
            root.keyframe_insert('location', frame=1)
            root.keyframe_insert('rotation_euler', frame=1)
            root.location.x += .4*(index+1)
            root.rotation_euler.z += .2*(index+1)
            root.keyframe_insert('location', frame=4)
            root.keyframe_insert('rotation_euler', frame=4)
        job = self.job()
        self.assertEqual(complete(job), 'Animation complete')
        # Publication must use its captured start pose even after scrubbing.
        self.scene.frame_set(2)
        job.close('Animation complete')
        self.scene.frame_set(1)
        for root, expected in zip(self.roots, before):
            obj = shape_object.find(root)
            self.assertTrue(animation_cache.enabled(obj))
            animation_cache.clear(obj)
            np.testing.assert_allclose(shape_object.read(obj).positions, expected, atol=1e-6)

    def test_first_save_and_save_as_keep_a_running_cached_outfit(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            directory = Path(directory)
            with patch.object(animation_cache, 'folder', return_value=directory/'unsaved'):
                self.record()
            outfit.choose(self.roots[1], self.roots[0], 'STILL')
            job = self.job()
            with patch.object(animation, '_job', job):
                for name in ('First save', 'Save as'):
                    old_path = animation_cache.record(job.participants[0].obj)['path']
                    bpy.ops.wm.save_as_mainfile(filepath=str(directory/(name+'.blend')), check_existing=False)
                    self.assertNotEqual(animation_cache.record(job.participants[0].obj)['path'], old_path)
                    self.assertFalse(job.changed(bpy.context), name)
                self.assertEqual(complete(job), 'Animation complete')
                job.close('Animation complete')

    def test_replacing_a_kept_recording_still_stops_the_outfit(self):
        self.record()
        outfit.choose(self.roots[1], self.roots[0], 'STILL')
        job = self.job()
        member = job.participants[0]
        cache = animation_cache.writer(len(member.obj.data.vertices))
        for _ in range(4):
            cache.append(np.array([v.co[:] for v in member.obj.data.vertices]))
        animation_cache.attach(member.root, member.obj, cache, 1, member.reports)
        cache.close()
        self.assertTrue(job.changed(bpy.context))
        job.close('Stopped', keep=False)

    def test_worker_failure_leaves_both_previous_caches_and_files_untouched(self):
        previous = self.record()
        files = {animation_cache.record(shape_object.find(r))['path']: None for r in self.roots}
        files = {path: Path(path).read_bytes() for path in files}
        job = self.job()
        complete(job, 2)
        job.runner.state, job.runner.error = 'failed', 'Failed test frame'
        job.close('Stopped: Failed test frame')
        self.assert_records(previous)
        for path, contents in files.items():
            self.assertEqual(Path(path).read_bytes(), contents)

    def test_undo_and_file_load_handler_discard_the_pending_outfit(self):
        previous = self.record()
        job = self.job()
        complete(job, 2)
        with patch.object(animation, '_job', job):
            animation.before_replacing()
            self.assertFalse(animation.running())
        self.assertFalse(job.runner.alive())
        self.assert_records(previous)

    def test_second_cache_write_failure_leaves_both_previous_caches(self):
        previous = self.record()
        job = self.job()
        with patch.object(job.members[1].cache, 'append', side_effect=OSError('Disk full')):
            with self.assertRaisesRegex(OSError, 'Disk full'):
                complete(job)
        job.close('Disk full')
        self.assert_records(previous)

    def test_second_publish_failure_restores_both_previous_meshes_and_modifiers(self):
        previous = self.record()
        for root in self.roots:
            shape_object.find(root).modifiers.new('Thickness', 'SOLIDIFY')
        modifiers = [[(m.name, m.type) for m in shape_object.find(r).modifiers] for r in self.roots]
        shapes = [shape_object.read(shape_object.find(r)).positions for r in self.roots]
        meshes = len(bpy.data.meshes)
        job = self.job()
        complete(job)
        attach = animation_cache.attach
        def fail_second(root, *args):
            if root == job.members[1].root:
                raise OSError('Cannot attach second cache')
            attach(root, *args)
        with patch.object(animation_cache, 'attach', fail_second):
            with self.assertRaisesRegex(OSError, 'second cache'):
                job.close('Animation complete')
        self.assert_records(previous)
        self.assertEqual([[(m.name, m.type) for m in shape_object.find(r).modifiers] for r in self.roots], modifiers)
        self.assertEqual(len(bpy.data.meshes), meshes)
        for root, points in zip(self.roots, shapes):
            np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, points)

    def deleted(self, index):
        previous = self.record()
        job = self.job()
        complete(job, 2)
        remaining = shape_object.find(self.roots[1-index])
        bpy.data.objects.remove(shape_object.find(self.roots[index]), do_unlink=True)
        self.assertIn('changed', job.tick(bpy.context))
        job.close('Stopped')
        self.assertEqual(remaining[animation_cache.PROPERTY], previous[1-index])

    def test_deleting_the_inner_garment_discards_the_whole_staged_range(self):
        self.deleted(0)

    def test_deleting_the_active_garment_discards_the_whole_staged_range(self):
        self.deleted(1)

    def test_deleting_a_garment_empty_discards_its_pending_diagnostics_too(self):
        previous = self.record()
        job = self.job()
        complete(job, 2)
        job.members[0].reports[0]['inside'] = 1
        remaining = shape_object.find(self.roots[1])
        bpy.data.objects.remove(self.roots[0], do_unlink=True)
        message = job.tick(bpy.context)
        self.assertIn('changed', message)
        job.close(message)
        self.assertEqual(remaining[animation_cache.PROPERTY], previous[1])

    def test_keep_still_uses_every_cached_frame_without_replacing_the_shirt(self):
        target = self.scene.designblender.body
        target.keyframe_insert('location', frame=1)
        target.location.x += .012
        target.keyframe_insert('location', frame=4)
        self.scene.frame_set(1)
        previous = self.record()
        obj = shape_object.find(self.roots[0])
        expected = [animation_cache.positions(obj, frame) for frame in range(1, 5)]
        outfit.choose(self.roots[1], self.roots[0], 'STILL')
        job = self.job()
        self.assertEqual(len(job.members), 1)
        self.assertEqual(len(job.participants), 2)
        self.assertEqual(complete(job), 'Animation complete')
        points = job.runner.take_frame()
        self.assertIsNone(points)
        job.close('Animation complete')
        self.assertEqual(obj[animation_cache.PROPERTY], previous[0])
        for frame, positions in enumerate(expected, 1):
            self.scene.frame_set(frame)
            np.testing.assert_array_equal(animation_cache.positions(obj, frame), positions)
        self.assertGreater(np.linalg.norm(expected[-1]-expected[0], axis=1).max(), .005)
        self.assertTrue(all(not r['inside'] and not r['crossings'] for r in job.reports))

    def test_animated_wind_and_body_tack_keep_the_jacket_outside_its_recorded_shirt(self):
        self.scene.designblender_simulation.end_frame = 16
        target = self.scene.designblender.body
        target.keyframe_insert('location', frame=1)
        target.location.x += .02
        target.keyframe_insert('location', frame=16)
        previous = self.record()
        shirt, jacket = self.roots
        inner = shape_object.find(shirt)
        path = Path(animation_cache.record(inner)['path'])
        contents = path.read_bytes()
        outfit.choose(jacket, shirt, 'STILL')
        self.scene.frame_set(1)
        g = store.load(jacket)
        mesh, points, _ = shape_object.starting_shape(jacket, g)
        patch = grip(mesh, g.pieces[0].id, (0, -.04), .01)
        place = patch.center(points)
        fingerprint, vertices, triangles = tack_body.surface(bpy.context, target)
        raised = place + (0, 0, .04)
        feet, _ = measure.tri_closest_features(raised, *vertices[triangles].transpose(1, 0, 2))
        face = np.argmin(np.linalg.norm(feet-raised, axis=1))
        tri, foot = vertices[triangles[face]], feet[face]
        uv = np.linalg.lstsq((tri[1:]-tri[0]).T, foot-tri[0], rcond=None)[0]
        anchor = tack_body.make(jacket, fingerprint, triangles[face], np.r_[1-uv.sum(), uv], foot)
        tack = tacks.add(g, g.pieces[0].id, (0, -.04), body=anchor, length=.015)
        store.save(jacket, g)
        bpy.ops.designblender.add_wind()
        field = bpy.context.object
        direction = place-foot
        direction[2] = 0
        field.rotation_euler = Vector(direction).to_track_quat('Z', 'Y').to_euler()
        field.field.noise = 0
        field.field.strength = 0
        field.field.keyframe_insert('strength', frame=1)
        field.field.strength = 6
        field.field.keyframe_insert('strength', frame=8)

        def record_jacket():
            job = self.job()
            self.assertEqual(complete(job), 'Animation complete')
            job.close('Animation complete')
            result = []
            for frame in range(1, 17):
                self.scene.frame_set(frame)
                lower, upper = [animation_cache.positions(shape_object.find(root), frame) for root in self.roots]
                near, reversed_order = touching_order(lower, shape_object.read(inner).triangles, upper)
                self.assertGreater(near, 20, frame)
                self.assertEqual(reversed_order, 0, frame)
                self.assertEqual(job.reports[frame-1]['inside'], 0, frame)
                self.assertEqual(job.reports[frame-1]['crossings'], 0, frame)
                result.append(upper)
            self.assertTrue(animation_cache.enabled(shape_object.find(jacket)))
            self.assertFalse(job.changed(bpy.context))
            return np.array(result)

        self.scene.designblender_simulation.wind = False
        calm = record_jacket()
        self.scene.designblender_simulation.wind = True
        blown = record_jacket()
        self.assertGreater(np.linalg.norm(blown[-1]-calm[-1], axis=1).max(), .0005)
        moved_anchor = tacks.place(store.load(jacket).tacks[0].body, body.read(bpy.context, target).positions)
        self.assertLess(np.linalg.norm(patch.center(blown[-1])-moved_anchor), .025)
        g = store.load(jacket)
        tacks.delete(g, [tack.id])
        store.save(jacket, g)
        loose = record_jacket()
        self.assertGreater(np.linalg.norm(patch.center(loose[-1])-moved_anchor),
                           np.linalg.norm(patch.center(blown[-1])-moved_anchor)+.005)
        self.assertEqual(inner[animation_cache.PROPERTY], previous[0])
        self.assertEqual(path.read_bytes(), contents)

    def test_stale_short_missing_and_corrupt_obstacles_refuse_before_changing_any_cache(self):
        self.record()
        obj = shape_object.find(self.roots[0])
        outfit.choose(self.roots[1], self.roots[0], 'STILL')
        saved = obj[animation_cache.PROPERTY]
        for kind in ('stale', 'short', 'missing', 'corrupt'):
            with self.subTest(kind=kind):
                obj[animation_cache.PROPERTY] = saved
                modifier = obj.modifiers[animation_cache.MODIFIER]
                modifier.show_viewport = modifier.show_render = True
                if kind == 'stale':
                    animation_cache.invalidate(self.roots[0])
                elif kind == 'short':
                    self.scene.designblender_simulation.end_frame = 5
                else:
                    modifier.filepath = str(Path(bpy.app.tempdir)/(kind+'.pc2'))
                    if kind == 'corrupt':
                        Path(modifier.filepath).write_bytes(b'bad cache')
                before = [shape_object.find(r)[animation_cache.PROPERTY] for r in self.roots]
                with self.assertRaisesRegex(ValueError, 'Shirt: Choose Simulate Too or animate it first'):
                    self.job()
                self.assertEqual(before, [shape_object.find(r)[animation_cache.PROPERTY] for r in self.roots])
                self.scene.designblender_simulation.end_frame = 4

    def test_unsafe_cached_motion_refuses_without_replacing_either_recording(self):
        self.record()
        obj = shape_object.find(self.roots[0])
        cache = animation_cache.writer(len(obj.data.vertices))
        points = np.array([v.co[:] for v in obj.data.vertices])
        cache.append(points)
        for _ in range(3):
            cache.append(np.broadcast_to(points[0], points.shape))
        animation_cache.attach(self.roots[0], obj, cache, 1, [])
        cache.close()
        previous = [shape_object.find(r)[animation_cache.PROPERTY] for r in self.roots]
        outfit.choose(self.roots[1], self.roots[0], 'STILL')
        job = self.job()
        message = complete(job)
        self.assertIn('cached garment cannot move safely', message)
        self.assertIn('Shirt', message)
        job.close(message)
        self.assert_records(previous)

    def test_a_jacket_caught_between_crossing_recordings_refuses(self):
        # The recorded coat closes in through the jacket and past the recorded
        # shirt, so no path can keep the jacket between them.
        for root in self.roots:
            bpy.data.objects.remove(root, do_unlink=True)
        self.roots, _ = garments(3)
        shirt, jacket, coat = self.roots
        outfit.order(self.roots)
        self.scene.designblender.garment = jacket
        for other in (shirt, coat):
            outfit.choose(jacket, other, 'SIMULATE')
        self.record()
        obj, inner = shape_object.find(coat), shape_object.find(shirt)
        world = np.asarray(shape_object.world_matrix(obj))
        points = animation_cache.positions(obj, 1)  # world coordinates
        center = points.mean(axis=0)
        cache = animation_cache.writer(len(points))
        for size in (1, .97, .90, .80):
            moved = points.copy()
            moved[:, :2] = center[:2] + (points[:, :2]-center[:2])*size
            cache.append((moved-world[:3, 3]) @ np.linalg.inv(world[:3, :3]).T)
        animation_cache.attach(coat, obj, cache, 1, [])
        cache.close()
        previous = [shape_object.find(r)[animation_cache.PROPERTY] for r in self.roots]
        files = {Path(animation_cache.record(shape_object.find(r))['path']): None for r in self.roots}
        files = {path: path.read_bytes() for path in files}
        for other in (shirt, coat):
            outfit.choose(jacket, other, 'STILL')
        job = self.job()
        message = complete(job)
        self.assertIn('cached garment cannot move safely', message)
        self.assertGreaterEqual(job.completed, 1)
        job.close(message)
        self.assert_records(previous)
        self.assertEqual(inner[animation_cache.PROPERTY], previous[0])
        for path, contents in files.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_changing_a_cached_shirts_color_keeps_the_running_outfit_current(self):
        self.record()
        outfit.choose(self.roots[1], self.roots[0], 'STILL')
        job = self.job()
        garment = store.load(self.roots[0])
        garment.fabrics[0].color = (.2, .3, .4)
        with patch.object(animation, '_job', job):
            store.save(self.roots[0], garment)
        self.assertFalse(job.changed(bpy.context))
        self.assertEqual(complete(job), 'Animation complete')
        job.close('Animation complete')

    def test_clear_drape_and_invalidation_affect_only_the_selected_garment(self):
        previous = self.record()
        inner = shape_object.find(self.roots[0])
        self.scene.frame_set(3)
        expected = animation_cache.positions(shape_object.find(self.roots[1]), 3)
        self.assertEqual(bpy.ops.designblender.animation_drape(), {'FINISHED'})
        np.testing.assert_allclose(shape_object.read(shape_object.find(self.roots[1])).positions, expected, atol=1e-6)
        self.assertEqual(inner[animation_cache.PROPERTY], previous[0])
        self.assertEqual(bpy.ops.designblender.clear_animation(), {'FINISHED'})
        self.assertIsNone(animation_cache.record(shape_object.find(self.roots[1])))
        self.assertEqual(inner[animation_cache.PROPERTY], previous[0])

    def test_inside_warning_names_the_affected_garment_with_frame_and_point_counts(self):
        job = self.job()
        complete(job, 2)
        job.members[0].reports[0]['inside'] = 2
        job.members[0].reports[1]['inside'] = 3
        message = job.close('Stopped')
        self.assertIn('Shirt: Cloth inside the body on 2 frames (up to 3 points per frame)', message)
        self.assertIn('Use a smaller particle distance', message)
        self.assertNotIn('Jacket: Cloth inside', message)

    def test_inside_warning_also_names_a_kept_garment_without_replacing_its_cache(self):
        previous = self.record()
        outfit.choose(self.roots[1], self.roots[0], 'STILL')
        job = self.job()
        complete(job, 2)
        job.participants[0].reports[0]['inside'] = 1
        message = job.close('Stopped')
        self.assertIn('Shirt: Cloth inside the body on 1 frame (up to 1 point per frame)', message)
        self.assertEqual(shape_object.find(self.roots[0])[animation_cache.PROPERTY], previous[0])
