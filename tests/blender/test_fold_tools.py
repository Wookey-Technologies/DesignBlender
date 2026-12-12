# SPDX-License-Identifier: Apache-2.0
"""The 3D fold shares the solver angle and keeps its shape through edits."""
import math
import tempfile
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix

import designblender
from designblender.blender import animation_cache, finished_mesh, fold_tools, placement_tools, shape_object, starter_tools, state, store
from designblender.core import checks, document, editing, folding, lines, meshing, sewing
from designblender.core.document import Guide, Placement, Span
from designblender.blender.delaunay import cdt
from samples import add_rectangle
from designblender.export.point_cache import Writer


def make_fold(seam=False):
    g = document.new_garment('Fold')
    g.particle_distance = .012
    p = add_rectangle(g, 'Main', .10 if not seam else .06, .06)
    p.placement = Placement()
    if seam:
        q = add_rectangle(g, 'Flap', .04, .06)
        q.placement = Placement(location=(.065, 0, 0))
        item = sewing.add_seam(g, [Span(p.outline[1].id)], [Span(q.outline[3].id, 1, 0)]).id
    else:
        item = lines.add_line(g, p.id, [(p.outline[0].id, .6), (p.outline[2].id, .4)])
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    shape_object.sync(root, store.load(root))
    state.selection.clear()
    state.selection.add(item)
    return root, item


class FoldToolsTest(unittest.TestCase):
    def test_saved_band_cannot_fold_entirely_inside_body(self):
        root, item = make_fold(seam=True)
        mesh, flat, _ = shape_object.starting_shape(root, store.load(root))
        fold_tools.fold(bpy.context, [item], math.pi)
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            path = starter_tools.save_starter_file(root, 'Turned band')
            bpy.ops.mesh.primitive_cube_add(size=1, location=(.05, .03, -.5005))
            bpy.context.scene.designblender.body = bpy.context.object
            bpy.context.view_layer.update()
            surface = fold_tools._body_surface(bpy.context)
            folded, done, stopped = folding.refold(store.load(root), mesh, flat, [item], surface)
            self.assertEqual(done, [])
            self.assertEqual(stopped, {item: 'the body'})
            self.assertFalse(checks.check_body_penetration(*surface, folded).count)
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
        loaded = state.root(bpy.context)
        mesh, positions, _ = shape_object.starting_shape(loaded, store.load(loaded))
        self.assertGreaterEqual(positions[:, 2].min(), -.0005)

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()

    def test_saved_starter_keeps_folded_curved_placement_at_a_new_cursor(self):
        self._saved_curved_placement()

    def test_saved_starter_keeps_turned_curved_placement_at_a_new_cursor(self):
        self._saved_curved_placement(tuple(Euler((.3, .2, .1)).to_quaternion()))

    def _saved_curved_placement(self, rotation=(1, 0, 0, 0)):
        g = document.new_garment('Folded band')
        g.particle_distance = .012
        p = add_rectangle(g, 'Band', .10, .06)
        g.guides.append(Guide('guide-1', 'Band', (.2, -.3, .1), (1, 0, 0, 0), .2, .08, .08))
        p.placement = Placement(guide=g.guides[0].id, height=.04, around=.3, location=(.01, -.02, .005),
                                rotation=rotation)
        item = lines.add_line(g, p.id, [(p.outline[1].id, .7), (p.outline[3].id, .3)])
        root = store.create(bpy.context, g)
        root.matrix_world = Matrix.Translation((.2, -.3, .1)) @ Matrix.Rotation(.4, 4, 'Z')
        bpy.context.scene.designblender.garment = root
        bpy.context.view_layer.update()
        shape_object.sync(root, store.load(root))
        reached, blocker = fold_tools.fold(bpy.context, [item], -math.pi / 2)
        self.assertIsNone(blocker)
        self.assertAlmostEqual(reached, -math.pi / 2)
        original = shape_object.read(shape_object.find(root))
        world = np.array(root.matrix_world)
        local = (original.positions - world[:3, 3]) @ world[:3, :3]
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            path = starter_tools.save_starter_file(root, 'Folded band')
            saved, _, _ = starter_tools.load_starter_file(path)
            self.assertEqual(len(saved.guides), 1)
            self.assertEqual(saved.pieces[0].placement.guide, saved.guides[0].id)
            bpy.context.scene.cursor.location = (-.4, .2, .3)
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
            loaded = state.root(bpy.context)
            shape = shape_object.read(shape_object.find(loaded))
            def order(mesh):
                return np.lexsort((mesh.rest[:, 1].round(7), mesh.rest[:, 0].round(7)))
            np.testing.assert_allclose(shape.positions[order(shape)],
                                       local[order(original)] + bpy.context.scene.cursor.location, atol=3e-6)
            state.selection.clear()
            self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
            np.testing.assert_allclose(shape_object.read(shape_object.find(loaded)).positions,
                                       shape.positions, atol=3e-6)

    def test_reset_and_saved_starter_replay_sequential_parallel_folds(self):
        root, first = make_fold()
        g = store.load(root)
        p = g.pieces[0]
        # The first line is at x=.06; add another at x=.08 on its flap.
        second = lines.add_line(g, p.id, [(p.outline[1].id, .5), (p.outline[3].id, .5)])
        store.save(root, g)
        shape_object.sync(root, g)
        for item in (first, second):
            fold_tools.fold(bpy.context, [item], math.pi / 2)
        original = shape_object.read(shape_object.find(root))
        before = original.positions.copy()
        state.selection.clear()
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        np.testing.assert_allclose(shape_object.read(shape_object.find(root)).positions, before, atol=2e-6)
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            path = starter_tools.save_starter_file(root, 'Two folds')
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
            loaded = shape_object.read(shape_object.find(state.root(bpy.context)))
            def order(shape):
                return np.lexsort((shape.rest[:, 1].round(7), shape.rest[:, 0].round(7), shape.vertex_piece))
            np.testing.assert_allclose(loaded.positions[order(loaded)], before[order(original)], atol=2e-6)

    def test_cancel_preserves_recorded_animation_before_and_after_preview(self):
        for preview in (False, True):
            with self.subTest(preview=preview), tempfile.TemporaryDirectory() as tmp:
                root, item = make_fold()
                obj = shape_object.find(root)
                before = shape_object.read(obj).positions.copy()
                cache = Writer(Path(tmp) / 'fold.pc2', len(before))
                cache.append(before)
                cache.append(before + [0, 0, .005])
                cache.close()
                animation_cache.attach(root, obj, cache, 1, [])
                saved = obj[animation_cache.PROPERTY]
                op = SimpleNamespace(_follow=lambda context: None, _status=lambda context: None,
                                     _clean_up=lambda context: None)
                op._restore = MethodType(fold_tools.DESIGNBLENDER_OT_fold_drag._restore, op)
                context = SimpleNamespace(scene=bpy.context.scene, window=bpy.context.window,
                                          window_manager=SimpleNamespace(modal_handler_add=lambda op: None,
                                                                         windows=bpy.context.window_manager.windows,
                                                                         event_timer_add=lambda *a, **kw: None))
                event = SimpleNamespace(mouse_region_x=0, mouse_region_y=0, mouse_x=0, mouse_y=0, shift=False)
                with patch.object(fold_tools, '_pick', return_value=item), \
                     patch.object(fold_tools, '_ray_hit', return_value=(None, None)):
                    self.assertEqual(fold_tools.DESIGNBLENDER_OT_fold_drag.invoke(op, context, event), {'RUNNING_MODAL'})
                if preview:
                    fold_tools.DESIGNBLENDER_OT_fold_drag._show(op, context, math.pi / 2, (0, 0))
                fold_tools.DESIGNBLENDER_OT_fold_drag.cancel(op, context)
                np.testing.assert_array_equal(shape_object.read(obj).positions, before)
                self.assertEqual(obj[animation_cache.PROPERTY], saved)
                modifier = obj.modifiers[animation_cache.MODIFIER]
                self.assertTrue(modifier.show_viewport and modifier.show_render)
                np.testing.assert_allclose(animation_cache.positions(obj, 2), before + [0, 0, .005], atol=1e-7)

    def test_edited_topology_is_rejected_before_preview_or_face_indexing(self):
        root, item = make_fold()
        obj = shape_object.find(root)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
        bm.free()
        before = shape_object.read(obj).positions.copy()
        reports = []
        op = SimpleNamespace(report=lambda kind, message: reports.append((kind, message)))
        event = SimpleNamespace(mouse_region_x=0, mouse_region_y=0, shift=False)
        with patch.object(fold_tools, '_pick', return_value=None), \
             patch.object(fold_tools, '_ray_hit', return_value=(len(obj.data.polygons) - 1, None)):
            self.assertEqual(fold_tools.DESIGNBLENDER_OT_fold_drag.invoke(op, bpy.context, event), {'CANCELLED'})
        self.assertIn('topology was edited', reports[0][1])
        np.testing.assert_array_equal(shape_object.read(obj).positions, before)
        self.assertEqual(fold_tools.folded(root), [])

    def test_cancel_preserves_finished_mesh_display_with_and_without_preview(self):
        root, item = make_fold()
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {'FINISHED'})
        obj, result = shape_object.find(root), finished_mesh.find(root)
        before = shape_object.read(obj).positions.copy()
        def display():
            return (root.get(finished_mesh._SHOW), obj.hide_viewport, obj.hide_render,
                    result.hide_viewport, result.hide_render)
        saved = display()
        self.assertEqual(saved, (True, True, True, False, False))
        for move in (False, True):
            preview = fold_tools._Preview(obj)
            if move:
                turn, _ = fold_tools._turn(bpy.context, root, store.load(root), [item])
                turn.to(math.pi / 2)
                preview.move(turn.positions)
            op = SimpleNamespace(preview=preview, _clean_up=lambda context: None)
            op._restore = MethodType(fold_tools.DESIGNBLENDER_OT_fold_drag._restore, op)
            fold_tools.DESIGNBLENDER_OT_fold_drag.cancel(op, bpy.context)
            self.assertEqual(display(), saved)
            np.testing.assert_array_equal(shape_object.read(obj).positions, before)

    def test_obstructed_starter_load_and_reset_warn_and_match_actual_angle(self):
        root, item = make_fold()
        fold_tools.fold(bpy.context, [item], -math.pi / 2)
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            path = starter_tools.save_starter_file(root, 'Blocked fold')
            bpy.ops.mesh.primitive_cube_add(size=1, location=(.07, .03, .016))
            obstacle = bpy.context.object
            obstacle.scale = (.12, .10, .002)
            bpy.context.view_layer.update()
            bpy.context.scene.designblender.body = obstacle
            reports = []
            op = SimpleNamespace(filepath=str(path), add_to_current=False,
                                 report=lambda kind, message: reports.append((kind, message)))
            self.assertEqual(starter_tools.DESIGNBLENDER_OT_load_saved_starter.execute(op, bpy.context), {'FINISHED'})
            self.assertEqual(reports[0][0], {'WARNING'})
            self.assertIn('Could not restore', reports[0][1])
            loaded = state.root(bpy.context)
            g = store.load(loaded)
            line = g.pieces[0].lines[0].id
            self._assert_partial_angle(loaded, line)
            # Ask for the original angle again, then exercise Reset's replay path.
            folding.set_fold(g, [line], math.pi / 2, 'valley')
            store.save(loaded, g)
            state.selection.clear()
            reports.clear()
            self.assertEqual(placement_tools.DESIGNBLENDER_OT_reset_placement.execute(op, bpy.context), {'FINISHED'})
            self.assertEqual(reports[0][0], {'WARNING'})
            self.assertIn('Could not restore', reports[0][1])
            self._assert_partial_angle(loaded, line)

    def _assert_partial_angle(self, root, item):
        g = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, g)
        crease = folding.hinges(g, mesh, [item])[0].creases[0]
        actual = folding.measured(crease, mesh, positions)
        self.assertGreater(abs(actual), .1)
        self.assertLess(abs(actual), math.pi / 2)
        self.assertAlmostEqual(folding.signed(g, item), actual, places=5)
        self.assertIn(item, fold_tools.folded(root))

    def test_line_and_open_seam_fold_match_angle_and_reset(self):
        for seam in (False, True):
            with self.subTest(seam=seam):
                root, item = make_fold(seam)
                self.assertEqual(bpy.ops.designblender.fold(angle=math.pi / 2, direction='valley'), {'FINISHED'})
                g = store.load(root)
                self.assertAlmostEqual(folding.signed(g, item), -math.pi / 2)
                m, x, _ = shape_object.starting_shape(root, g)
                for h in folding.hinges(g, m, [item]):
                    for c in h.creases:
                        self.assertAlmostEqual(folding.measured(c, m, x), -math.pi / 2, delta=.02)
                self.assertEqual(checks.check_cloth_crossings(x, m.triangles).count, 0)
                state.selection.clear()
                self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
                _, reset, _ = shape_object.starting_shape(root, store.load(root))
                np.testing.assert_allclose(reset, x, atol=2e-6)

    def test_pattern_edit_and_larger_side_survive_reset_and_saved_starter(self):
        root, item = make_fold()
        self.assertEqual(bpy.ops.designblender.fold(angle=math.pi / 2, other_side=True), {'FINISHED'})
        g = store.load(root)
        old = shape_object.read(shape_object.find(root))
        # A small outline edit carries the existing fold rather than flattening it.
        point = g.pieces[0].outline[2].start
        editing.set_point_position(g, point, (.102, .06))
        store.save(root, g)
        shape_object.sync(root, store.load(root))
        new = shape_object.read(shape_object.find(root))
        self.assertGreater(float(np.ptp(new.positions[:, 2])), .05)
        state.selection.clear()
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        m, x, _ = shape_object.starting_shape(root, store.load(root))
        self.assertGreater(float(np.ptp(x[:, 2])), .05)
        with tempfile.TemporaryDirectory() as tmp:
            starter_tools._custom_starters_dir = Path(tmp)
            self.addCleanup(setattr, starter_tools, '_custom_starters_dir', None)
            path = starter_tools.save_starter_file(root, 'Folded')
            self.assertEqual(starter_tools.load_starter_folds(path), {item: True})
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
            loaded = state.root(bpy.context)
            self.assertEqual(list(fold_tools.fold_sides(loaded).values()), [True])
            kept = shape_object.read(shape_object.find(loaded))
            self.assertGreater(float(np.ptp(kept.positions[:, 2])), .05)

    def test_selected_seams_have_angle_and_direction_controls(self):
        root, item = make_fold(True)
        settings = bpy.context.scene.designblender_seam
        settings.angle = math.radians(123)
        settings.direction = 'valley'
        seam = store.load(root).seams[0]
        self.assertAlmostEqual(seam.fold.angle, math.radians(123), places=6)
        self.assertEqual(seam.fold.direction, 'valley')
        self.assertAlmostEqual(settings.angle, seam.fold.angle, places=6)
        self.assertEqual(settings.direction, 'valley')
        self.assertEqual(bpy.ops.designblender.fold(), {'FINISHED'})
        self.assertAlmostEqual(folding.signed(store.load(root), item), -math.radians(123), places=5)
