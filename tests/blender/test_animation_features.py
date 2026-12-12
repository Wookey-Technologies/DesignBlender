# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import (
    animation, animation_cache, body, fabric_look, fit_map, graphic_look,
    outfit, shape_object, store, surface_parts,
)
from designblender.core import colorways, drape, graphics, hardware, sizes
from animation_samples import garment, playback, points, transform


class AnimationFeaturesTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.root, self.obj = garment()
        bpy.context.view_layer.update()
        surface_parts.refresh(self.root)
        self.parts = {kind: (kind.instances(self.root) if hasattr(kind, 'instances')
                            else [kind.find(self.root)]) for kind in surface_parts.kinds()}
        self.before = {obj.name: points(obj) for objects in self.parts.values() for obj in objects}
        playback(self.root, self.obj)

    def assert_frame(self, frame, live=False, depsgraph=None, offset=(0, 0, 0)):
        matrix = transform(frame)
        for kind, objects in self.parts.items():
            if live and not getattr(kind, 'LIVE', False):
                for obj in objects:
                    self.assertTrue(obj.hide_viewport)
                continue
            for obj in objects:
                self.assertFalse(obj.hide_render or obj.hide_viewport, kind.NAME)
                expected = self.before[obj.name] @ matrix[:3, :3].T + matrix[:3, 3]+offset
                world = np.array(self.root.matrix_world)
                expected = expected @ world[:3, :3].T+world[:3, 3]
                np.testing.assert_allclose(points(obj, depsgraph), expected, atol=2e-6, err_msg=kind.NAME)

    def test_scrub_updates_every_kind_without_a_timer(self):
        for frame in (3, 1, 2):
            bpy.context.scene.frame_set(frame)
            self.assert_frame(frame)

    def test_play_updates_live_kinds_and_stop_catches_up(self):
        with patch.object(surface_parts, 'playing', return_value=True):
            for frame in (2, 3, 1):
                bpy.context.scene.frame_set(frame)
                self.assert_frame(frame, live=True)
                surface_parts._tick()
                self.assert_frame(frame, live=True)
        surface_parts._tick()
        self.assert_frame(1)

    def test_parts_follow_an_animated_garment_transform_as_well_as_the_cache(self):
        self.root.keyframe_insert('location', frame=1)
        self.root.location = (.1, .2, -.1)
        self.root.keyframe_insert('location', frame=3)
        for frame in (3, 1, 2):
            bpy.context.scene.frame_set(frame)
            self.assert_frame(frame)

    def test_render_updates_every_kind_on_each_rendered_frame(self):
        scene = bpy.context.scene
        camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
        scene.collection.objects.link(camera)
        camera.location = (0, 0, 4)
        scene.camera = camera
        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 1
        scene.render.resolution_x = scene.render.resolution_y = 16
        scene.render.resolution_percentage = 100
        scene.frame_start, scene.frame_end = 1, 3
        modifier = self.obj.modifiers.new('Render surface', 'DISPLACE')
        modifier.direction, modifier.mid_level, modifier.strength = 'Z', 0, .03
        modifier.show_viewport = False
        frames, errors = [], []

        def check(scene):
            try:
                self.assert_frame(scene.frame_current, depsgraph=bpy.context.evaluated_depsgraph_get(), offset=(0, 0, .03))
                frames.append(scene.frame_current)
            except Exception as error:
                errors.append(str(error))

        bpy.app.handlers.render_write.append(check)
        try:
            with tempfile.TemporaryDirectory() as folder:
                scene.render.filepath = str(Path(folder)/'parts-')
                # Render must also override the cheaper Play refresh.
                with patch.object(surface_parts, 'playing', return_value=True):
                    bpy.ops.render.render(animation=True)
                self.assertEqual(len(list(Path(folder).glob('*.png'))), 3)
        finally:
            bpy.app.handlers.render_write.remove(check)
        self.assertEqual(errors, [])
        self.assertEqual(frames, [1, 2, 3])
        surface_parts._tick()
        self.assert_frame(scene.frame_current)

    def test_fit_maps_measure_evaluated_cloth_and_current_body_pose(self):
        bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, .8))
        target = bpy.context.object
        target.keyframe_insert('location', frame=1)
        target.location.z = 1.1
        target.keyframe_insert('location', frame=3)
        bpy.context.scene.designblender.body = target
        settings = bpy.context.scene.designblender_fit_map
        original = shape_object.read(self.obj).positions
        for frame in (1, 3, 2):
            bpy.context.scene.frame_set(frame)
            expected = animation_cache.positions(self.obj, frame)
            for mode in ('STRETCH', 'ALONG', 'ACROSS', 'DISTANCE'):
                settings.mode = mode
                display = fit_map.current(bpy.context)
                np.testing.assert_allclose(display.positions, expected, atol=1e-6)
                display.prepare(settings)
                if mode == 'DISTANCE':
                    display.future.result(timeout=10)
                    self.assertTrue(display.prepare(settings))
                    surface = body.read(bpy.context, target)
                    heights = np.unique(surface.positions[:, 2])
                    expected_distance = np.abs(expected[:, 2, None]-heights).min(axis=1)*1000
                    expected_distance[(expected[:, 2] > heights.min()) & (expected[:, 2] < heights.max())] *= -1
                    np.testing.assert_allclose(display.values, expected_distance[display.measure.vertices], atol=1e-4)
                else:
                    np.testing.assert_allclose(display.values, 0, atol=.001)
        np.testing.assert_array_equal(shape_object.read(self.obj).positions, original)

    def test_pending_fit_distance_never_draws_a_previous_frame(self):
        from concurrent.futures import Future
        bpy.ops.mesh.primitive_plane_add(size=4)
        bpy.context.scene.designblender.body = bpy.context.object
        settings = bpy.context.scene.designblender_fit_map
        settings.mode = 'DISTANCE'
        first = fit_map.current(bpy.context)
        future = Future()
        with patch.object(fit_map, 'ThreadPoolExecutor') as pool:
            pool.return_value.submit.return_value = future
            self.assertFalse(first.prepare(settings))
            bpy.context.scene.frame_set(3)
            current = fit_map.current(bpy.context)
            self.assertIsNot(current, first)
            future.set_result((np.zeros(len(first.positions)), np.ones(len(first.positions), bool), .01))
            self.assertIsNone(current.values)
            np.testing.assert_allclose(current.positions, animation_cache.positions(self.obj, 3), atol=1e-6)

    def test_fit_stretch_and_surface_parts_follow_deformation(self):
        original = shape_object.read(self.obj).positions
        cache = animation_cache.writer(len(original))
        cache.append(original)
        stretched = original.copy()
        stretched[:, 0] *= 1.2
        cache.append(stretched)
        animation_cache.attach(self.root, self.obj, cache, 1, [])
        cache.close()
        bpy.context.scene.frame_set(2)
        settings = bpy.context.scene.designblender_fit_map
        settings.mode = 'STRETCH'
        display = fit_map.current(bpy.context)
        self.assertTrue(display.prepare(settings))
        np.testing.assert_allclose(display.values, 20, atol=.001)
        # Compare a full rebuild on the captured cloth with the animated result.
        animated = {obj.name: points(obj) for objects in self.parts.values() for obj in objects}
        bpy.ops.designblender.animation_drape()
        surface_parts._cache.clear()
        surface_parts.refresh(self.root)
        for objects in self.parts.values():
            for obj in objects:
                np.testing.assert_allclose(points(obj), animated[obj.name], atol=1e-6)
        settings.mode = 'STRETCH'
        captured = fit_map.current(bpy.context)
        np.testing.assert_allclose(captured.positions, stretched, atol=1e-6)

    def test_fit_distance_uses_shape_keys_and_refreshes_body_edits_in_same_frame(self):
        bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, .8))
        target = bpy.context.object
        target.shape_key_add(name='Basis')
        key = target.shape_key_add(name='Pose')
        for vertex in key.data:
            vertex.co.z += .1
        key.value = 0
        key.keyframe_insert('value', frame=1)
        key.value = 1
        key.keyframe_insert('value', frame=3)
        bpy.context.scene.designblender.body = target
        settings = bpy.context.scene.designblender_fit_map
        settings.mode = 'DISTANCE'
        previous = None
        for frame in (1, 3, 2):
            bpy.context.scene.frame_set(frame)
            display = fit_map.current(bpy.context)
            self.assertIsNot(display, previous)
            self.assertFalse(display.prepare(settings))
            display.future.result(timeout=10)
            self.assertTrue(display.prepare(settings))
            np.testing.assert_array_equal(display.distance.surface.positions, body.read(bpy.context, target).positions)
            previous = display
        target.location.z += .2
        bpy.context.view_layer.update()
        self.assertIsNot(fit_map.current(bpy.context), previous)

    def test_playback_reuses_unchanged_fit_metric_but_refreshes_after_an_edit(self):
        bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, .8))
        target = bpy.context.object
        target.keyframe_insert('location', frame=1)
        target.location.z = 1.1
        target.keyframe_insert('location', frame=3)
        bpy.context.scene.designblender.body = target
        bpy.context.scene.frame_set(1)
        settings = bpy.context.scene.designblender_fit_map
        settings.mode = 'STRETCH'
        first = fit_map.current(bpy.context)
        first.prepare(settings)
        bpy.context.scene.frame_set(2)
        current = fit_map.current(bpy.context)
        current.prepare(settings)
        self.assertIs(current.measure, first.measure)
        self.assertIs(current.data, first.data)
        g = store.load(self.root)
        g.pieces[0].grain += .2
        store.save(self.root, g)
        changed = fit_map.current(bpy.context)
        changed.prepare(settings)
        self.assertIsNot(changed.measure, first.measure)

    def test_capture_and_clear_preserve_details_graphics_and_pattern(self):
        material = fabric_look.material(self.root, store.load(self.root).default_fabric)
        group = material.node_tree.nodes[graphic_look.GROUP].node_tree
        attributes = set(self.obj.data.attributes.keys())
        before = shape_object.read(self.obj)
        artwork = [item.value for item in self.obj.data.attributes[graphic_look.READY].data]
        with patch.object(surface_parts, 'playing', return_value=True):
            bpy.context.scene.frame_set(3)
            expected = animation_cache.positions(self.obj, 3)
            self.assertEqual(bpy.ops.designblender.animation_drape(), {'FINISHED'})
        self.assert_frame(3)
        self.assertTrue(animation_cache.record(self.obj)['stale'])
        self.assertEqual(attributes, set(self.obj.data.attributes.keys()))
        np.testing.assert_array_equal(shape_object.read(self.obj).rest, before.rest)
        np.testing.assert_array_equal(shape_object.read(self.obj).vertex_piece, before.vertex_piece)
        np.testing.assert_array_equal([item.value for item in self.obj.data.attributes[graphic_look.READY].data], artwork)
        self.assertEqual(shape_object.read(self.obj).pattern, drape.pattern(store.load(self.root)))
        _, start, _ = shape_object.starting_shape(self.root, store.load(self.root))
        np.testing.assert_allclose(start, expected, atol=1e-6)
        self.assertEqual(bpy.ops.designblender.clear_animation(), {'FINISHED'})
        self.assert_frame(3)
        self.assertIs(material.node_tree.nodes[graphic_look.GROUP].node_tree, group)
        np.testing.assert_allclose(shape_object.read(self.obj).positions, expected, atol=1e-6)

    def test_clear_returns_every_part_to_the_saved_drape_immediately(self):
        bpy.context.scene.frame_set(3)
        self.assertEqual(bpy.ops.designblender.clear_animation(), {'FINISHED'})
        self.assert_frame(1)

    def finish(self, job):
        deadline = time.monotonic()+30
        while time.monotonic() < deadline:
            message = job.tick(bpy.context)
            if message:
                self.assertTrue(message.startswith('Animation complete'), message)
                job.close(message)
                return
            time.sleep(.002)
        job.close('Timed out')
        self.fail('Animation timed out')

    def test_size_switch_disables_playback_and_animation_uses_current_size(self):
        g = store.load(self.root)
        sizes.from_percent(g, {'Large': 120})
        store.save(self.root, g)
        playback(self.root, self.obj)
        self.assertEqual(bpy.ops.designblender.size(action='SWITCH', name='Large'), {'FINISHED'})
        self.assertTrue(animation_cache.record(self.obj)['stale'])
        g = store.load(self.root)
        expected, _, _ = shape_object.starting_shape(self.root, g)
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.start_frame, settings.end_frame = False, 1, 2
        job = animation.Job(bpy.context)
        self.finish(job)
        np.testing.assert_array_equal(shape_object.read(job.obj).rest, expected.rest.astype(np.float32))
        self.assertEqual(shape_object.read(job.obj).pattern, drape.pattern(g))
        self.assertEqual(store.load(self.root).current_size, 'Large')

    def red_look(self):
        """Add a second colorway with its own colors and return its id."""
        g = store.load(self.root)
        red = colorways.add(g, 'Red').id
        colorways.switch(g, red)
        for _, item in colorways.color_items(g):
            item.color = (.8, .1, .1)
        colorways.switch(g, 'colorway-base')
        store.save(self.root, g)
        return red

    def switch(self, look):
        self.assertEqual(bpy.ops.designblender.colorway(action='SWITCH', colorway=look), {'FINISHED'})
        bpy.context.view_layer.update()

    def test_colorway_switch_keeps_the_recording_and_every_part_follows(self):
        red = self.red_look()
        bpy.context.view_layer.update()
        self.assertTrue(animation_cache.enabled(self.obj))
        hardware = [obj for obj in self.root.children_recursive if 'Buckle' in obj.name]
        self.assertTrue(hardware)
        looks = [(obj.name, [slot.material for slot in obj.material_slots]) for obj in hardware]
        recorded = animation_cache.positions(self.obj, 2)
        for look, frames in ((red, (3, 1, 2)), ('colorway-base', (2, 3, 1))):
            self.switch(look)
            for frame in frames:
                bpy.context.scene.frame_set(frame)
                self.assertTrue(animation_cache.enabled(self.obj))
                self.assert_frame(frame)
            self.assertEqual(store.load(self.root).current_colorway, look)
        np.testing.assert_array_equal(animation_cache.positions(self.obj, 2), recorded)
        self.assertEqual([(obj.name, [slot.material for slot in obj.material_slots]) for obj in hardware], looks)
        # Moving a part is still a real change.
        g = store.load(self.root)
        g.pieces[0].buttons[0].position = (.02, .05)
        store.save(self.root, g)
        self.assertFalse(animation_cache.enabled(self.obj))

    def test_colorway_switch_during_play_keeps_the_recording(self):
        red = self.red_look()
        with patch.object(surface_parts, 'playing', return_value=True):
            bpy.context.scene.frame_set(2)
            for look, frame in ((red, 3), ('colorway-base', 1)):
                self.switch(look)
                bpy.context.scene.frame_set(frame)
                self.assertTrue(animation_cache.enabled(self.obj))
                self.assert_frame(frame, live=True)
        surface_parts._tick()
        self.assert_frame(1)

    def test_undoing_a_colorway_switch_keeps_the_recording(self):
        red = self.red_look()
        bpy.context.view_layer.update()
        name = self.root.name
        bpy.ops.ed.undo_push(message='Before')
        self.switch(red)
        bpy.ops.ed.undo_push(message='Colorway')
        for step, look in ((bpy.ops.ed.undo, 'colorway-base'), (bpy.ops.ed.redo, red)):
            step()
            bpy.context.view_layer.update()
            root = bpy.data.objects[name]
            self.assertEqual(store.load(root).current_colorway, look)
            self.assertTrue(animation_cache.enabled(shape_object.find(root)))

    def test_colorway_switch_does_not_stop_a_running_animation(self):
        red = self.red_look()
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.start_frame, settings.end_frame = False, 1, 3
        job = animation.Job(bpy.context)
        with patch.object(animation, '_job', job):
            self.switch(red)
            self.assertFalse(job.changed(bpy.context))
            self.finish(job)
        bpy.context.view_layer.update()
        self.assertTrue(animation_cache.enabled(job.obj))
        self.assertEqual(animation_cache.record(job.obj)['end'], 3)
        self.assertEqual(store.load(self.root).current_colorway, red)

    def test_shape_edit_stops_a_running_animation(self):
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.start_frame, settings.end_frame = False, 1, 3
        job = animation.Job(bpy.context)
        try:
            with patch.object(animation, '_job', job):
                g = store.load(self.root)
                g.pieces[0].buttons[0].position = (.02, .05)
                store.save(self.root, g)
                self.assertTrue(job.changed(bpy.context))
        finally:
            job.close('Stopped', keep=False)

    def test_recording_uses_scene_range_and_keeps_start_pose_until_publication(self):
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 8, 10
        scene.designblender_simulation.gravity = False
        self.assertEqual((scene.designblender_animation_start, scene.designblender_animation_end), (8, 10))
        scene.frame_end = 9
        job = animation.Job(bpy.context)
        complete = False
        try:
            self.assertEqual((job.start, job.end), (8, 9))
            with patch.object(animation, '_job', job):
                g = store.load(self.root)
                graphics.add_graphic(g, g.pieces[0].id)
                store.save(self.root, g)
                self.assertFalse(job.changed(bpy.context))
                self.assertTrue(animation_cache.enabled(self.obj))
                self.assertEqual(job.document, self.root[store.PROPERTY])
                while not (message := job.tick(bpy.context)):
                    self.assertEqual(scene.frame_current, 8)
                    time.sleep(.002)
                self.assertEqual(message, 'Animation complete')
                self.assertEqual(scene.frame_current, 8)
                complete = True
        finally:
            job.close('Animation complete' if complete else 'Stopped', keep=complete)
        self.assertEqual(scene.frame_current, 9)
        self.assertEqual(animation_cache.record(self.obj)['end'], 9)

    def test_cancel_first_range_edit_keeps_following_the_timeline_after_reload(self):
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 7, 25
        for field in ('designblender_animation_start', 'designblender_animation_end'):
            original = getattr(scene, field)
            setattr(scene, field, original + 10)
            setattr(scene, field, original)
            for name in ('start_frame', 'end_frame'):
                self.assertFalse(scene.designblender_simulation.is_property_set(name))
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory, 'cancel.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            scene = bpy.context.scene
            scene.frame_start, scene.frame_end = 3, 50
            self.assertEqual(animation.frame_range(scene), (3, 50))
            scene.designblender_simulation.gravity = False
            job = animation.Job(bpy.context)
            try:
                self.assertEqual((job.start, job.end), (3, 50))
            finally:
                job.close('Stopped', keep=False)

    def test_editing_either_end_keeps_the_displayed_range_across_save(self):
        scene = bpy.context.scene
        scene.frame_start, scene.frame_end = 7, 25
        scene.designblender_animation_end = 21
        self.assertEqual((scene.frame_start, scene.frame_end), (7, 25))
        scene.frame_start, scene.frame_end = 1, 250
        self.assertEqual(animation.frame_range(scene), (7, 21))
        scene.designblender_animation_start = 11
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory, 'range.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        scene = bpy.context.scene
        self.assertEqual(animation.frame_range(scene), (11, 21))
        # Old files sometimes saved just one end and used the old default for the other.
        scene.designblender_simulation.property_unset('start_frame')
        scene.frame_start = 7
        self.assertEqual(animation.frame_range(scene), (1, 21))

    def test_simulating_one_garment_keeps_the_other_drape_and_parts(self):
        other_root, other = garment()
        before = shape_object.read(other)
        other_parts = {obj.name: points(obj) for obj in other_root.children if obj.type == 'MESH'}
        bpy.context.scene.designblender.garment = self.root
        outfit.choose(self.root, other_root, 'IGNORE')
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.start_frame, settings.end_frame = False, 1, 3
        job = animation.Job(bpy.context)
        self.finish(job)
        self.assertIsNone(animation_cache.record(other))
        for frame in (1, 3, 2):
            bpy.context.scene.frame_set(frame)
            np.testing.assert_array_equal(shape_object.read(other).positions, before.positions)
            for obj in other_root.children:
                if obj.name in other_parts:
                    np.testing.assert_array_equal(points(obj), other_parts[obj.name])

    def test_two_recordings_keep_each_garments_parts_and_fit_map_on_its_own_frame(self):
        other_root, other = garment()
        other_root.location.x = 1.5
        bpy.context.view_layer.update()
        other_parts = {kind: (kind.instances(other_root) if hasattr(kind, 'instances')
                             else [kind.find(other_root)]) for kind in surface_parts.kinds()}
        before = {obj.name: points(obj) for objects in other_parts.values() for obj in objects}
        playback(other_root, other)
        scene = bpy.context.scene
        scene.designblender_fit_map.mode = 'STRETCH'
        for frame in (3, 1, 2):
            scene.frame_set(frame)
            self.assert_frame(frame)
            matrix = transform(frame)
            for kind, objects in other_parts.items():
                for obj in objects:
                    expected = before[obj.name] @ matrix[:3, :3].T + matrix[:3, 3]+(1.5, 0, 0)
                    np.testing.assert_allclose(points(obj), expected, atol=2e-6, err_msg=kind.NAME)
            for root, obj in ((self.root, self.obj), (other_root, other)):
                scene.designblender.garment = root
                display = fit_map.current(bpy.context)
                np.testing.assert_allclose(display.positions, animation_cache.positions(obj, frame), atol=1e-6)

    def test_animation_keeps_hardware_weight_and_reports_a_stability_limit(self):
        g = store.load(self.root)
        item = next(x for p in g.pieces for x in p.hardware)
        hardware.set_part(g, item.id, weight=1000000)
        store.save(self.root, g)
        settings = bpy.context.scene.designblender_simulation
        settings.gravity, settings.start_frame, settings.end_frame = False, 1, 2
        job = animation.Job(bpy.context)
        self.assertTrue(any('for stability' in w for w in job.warnings))
        self.finish(job)
