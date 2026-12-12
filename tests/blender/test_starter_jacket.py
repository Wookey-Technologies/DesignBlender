# SPDX-License-Identifier: Apache-2.0
import math
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
import odd_avatars
from designblender.blender import body, fold_tools, shape_object, starter_tools, state, store
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from designblender.core import body_guides, checks, colorways, placement, starter_jacket, starters, surface_seams
from test_fold_tools import make_fold
from test_placement_tools import make_standing_body


class JacketStarterTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()

    def _body(self, scale=1.0, degrees=0.0):
        human = make_standing_body('Mannequin', facing_y=-1)
        human.data.remesh_voxel_size = 0.018
        bpy.context.view_layer.objects.active = human
        human.select_set(True)
        bpy.ops.object.voxel_remesh()
        human.rotation_euler.z = math.radians(degrees)
        human.scale = (scale,) * 3
        human.location = (0.4, -0.2, 0.0)
        bpy.context.view_layer.update()
        bpy.context.scene.designblender.body = human
        return human

    def _clear(self, human, root):
        garment = store.load(root)
        mesh, positions, left = shape_object.starting_shape(root, garment)
        skin = body.read(bpy.context, human, require_closed=True)
        self.assertFalse(left)
        self.assertTrue(garment.guides)
        self.assertEqual(checks.check_body_penetration(skin.positions, skin.triangles, positions).count, 0)
        self.assertEqual(checks.check_surface_crossings(positions, mesh.triangles, skin.positions, skin.triangles).count, 0)
        self.assertEqual(checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count, 0)
        return garment, mesh, positions, skin

    def test_wrapped_sleeves_and_cuffs_on_a_turned_body(self):
        human = self._body(degrees=90)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket'), {'FINISHED'})
        root = state.root(bpy.context)
        garment, mesh, positions, _ = self._clear(human, root)
        pieces = {p.name: p for p in garment.pieces}
        for side in ('Left', 'Right'):
            sleeve, cuff = pieces[f'{side} Sleeve'], pieces[f'{side} Cuff']
            arm = next(g for g in garment.guides if g.id == sleeve.placement.guide)
            axis = placement.rotation_matrix(arm.rotation)[:, 2]
            own = mesh.vertex_piece == mesh.pieces.index(cuff.id)
            end = ((positions[own] - arm.location) @ axis).max()
            self.assertLess(end, arm.length, 'The cuff must end before the hand')
            self.assertGreater(end, 0.85 * arm.length, 'The cuff must reach the wrist')
        for chain in mesh.chains:
            a = garment.piece(mesh.pieces[mesh.vertex_piece[chain.a[0]]]).name
            b = garment.piece(mesh.pieces[mesh.vertex_piece[chain.b[0]]]).name
            if a == b and a.endswith(('Sleeve', 'Cuff')):
                self.assertLess(np.linalg.norm(positions[chain.a] - positions[chain.b], axis=1).max(), 0.02, a)

    def test_small_bodies_start_clear(self):
        human = self._body()
        for scale in (0.1, 0.2):
            with self.subTest(scale=scale):
                human.scale = (scale,) * 3
                bpy.context.view_layer.update()
                self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket'), {'FINISHED'})
                self._clear(human, state.root(bpy.context))

    def _add_pockets(self):
        self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket', pockets=True), {'FINISHED'})
        return state.root(bpy.context)

    def _pocket_distances(self, root):
        garment = store.load(root)
        mesh, x, _ = shape_object.starting_shape(root, garment)
        pairs = list(surface_seams.supports(garment, mesh, x, mesh.chains))
        self.assertEqual(len(pairs), 2)
        for _, patch, front, normal in pairs:
            self.assertGreater(np.min(np.sum((x[patch] - x[front]) * normal, axis=1)), 0)
        return [np.max(np.linalg.norm(x[a] - x[b], axis=1)) for _, a, b, _ in pairs]

    def test_jackets_check_the_fitted_wrist_once_with_or_without_pockets(self):
        odd_avatars.build('person')
        for pockets in (False, True):
            with self.subTest(pockets=pockets), patch.object(body_guides, 'check_starter_fit',
                    wraps=body_guides.check_starter_fit) as coverage:
                self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket', pockets=pockets), {'FINISHED'})
                coverage.assert_called_once()
                garment = store.load(state.root(bpy.context))
                lengths = {g.name: g.length for g in garment.guides}
                for name, _, _, length, _, _ in coverage.call_args.args[2]:
                    if name.endswith(' Arm'):
                        self.assertAlmostEqual(length, lengths[name])

    def test_mirror_distance_after_applying_the_body_rotation(self):
        human = self._body(degrees=90)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        self.assertAlmostEqual(human.rotation_euler.z, 0.)
        root = self._add_pockets()
        g = store.load(root)
        for name in ('Left Pocket', 'Right Pocket'):
            state.selection.clear()
            state.selection.add(next(p.id for p in g.pieces if p.name == name))
            distance = .005 if name == 'Left Pocket' else .006
            bpy.context.scene.designblender_placement.distance = distance
            np.testing.assert_allclose(self._pocket_distances(root), distance, atol=2e-6)

    def test_size_switch_moves_the_bent_front_with_the_pocket_and_refuses_crossings(self):
        odd_avatars.build('person')
        root = self._add_pockets()
        before = self._pocket_distances(root)
        op = bpy.ops.designblender
        self.assertEqual(op.sizes_percent(names='M,S,L', percents='100,95,115'), {'FINISHED'})
        self.assertEqual(op.size(action='SWITCH', name='S'), {'FINISHED'})
        np.testing.assert_allclose(self._pocket_distances(root), before, atol=2e-7)
        small = shape_object.read(shape_object.find(root)).positions
        with self.assertRaisesRegex(RuntimeError, 'cross itself'):
            op.size(action='SWITCH', name='L')
        self.assertEqual(store.load(root).current_size, 'S')
        np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, small)

    def test_reset_the_renamed_jacket_without_resetting_the_scarf(self):
        odd_avatars.build('person')
        root = self._add_pockets()
        g = store.load(root)
        jacket = {p.id for p in g.pieces}
        next(p for p in g.pieces if p.name == 'Right Pocket').name = 'Phone'
        store.save(root, g)
        bpy.context.scene.cursor.location = (4., 0., 0.)
        self.assertEqual(bpy.ops.designblender.add_starter(
            kind='scarf', manual_placement=True, add_to_current=True), {'FINISHED'})
        obj = shape_object.find(root)
        before = shape_object.read(obj)
        moved = before.positions + (0., 0., .1)
        shape_object.move(obj, moved)
        state.selection.clear()
        state.selection.update(jacket)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        after = shape_object.read(obj)
        for i, pid in enumerate(before.pieces):
            own = before.vertex_piece == i
            expected = before.positions if pid in jacket else moved
            np.testing.assert_allclose(after.positions[own], expected[own], atol=2e-7)

    def test_reset_all_respects_an_unwrapped_back(self):
        self._reset_custom_back('wrap', 0.)

    def test_reset_all_respects_a_back_distance_edit(self):
        self._reset_custom_back('distance', .005)

    def _reset_custom_back(self, field, value):
        odd_avatars.build('person')
        root = self._add_pockets()
        g = store.load(root)
        back = next(p for p in g.pieces if p.name == 'Back')
        state.selection.clear()
        state.selection.add(back.id)
        settings = bpy.context.scene.designblender_placement
        setattr(settings, field, value)
        self.assertAlmostEqual(getattr(settings, field), value)
        state.selection.update(p.id for p in g.pieces)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        g = store.load(root)
        if field == 'wrap':
            self.assertEqual(g.piece(back.id).placement.wrap, 0)
        else:
            self.assertAlmostEqual(np.linalg.norm(g.piece(back.id).placement.location), value)
        shape = shape_object.read(shape_object.find(root))
        own = shape.vertex_piece == shape.pieces.index(back.id)
        expected = placement.positions(g, g.piece(back.id), shape.rest[own])
        np.testing.assert_allclose(shape.positions[own], expected, atol=2e-7)

    def test_reset_reuses_the_body_and_checks_only_moving_shoulders_against_all_cloth(self):
        odd_avatars.build('person')
        root = self._add_pockets()
        shape = shape_object.read(shape_object.find(root))
        with patch.object(starters, 'prepare_body_clearance', wraps=starters.prepare_body_clearance) as prepare, \
                patch.object(starters, '_piece_body_overlap_info', wraps=starters._piece_body_overlap_info) as overlap, \
                patch.object(checks, 'check_cloth_crossings', wraps=checks.check_cloth_crossings) as crossing:
            self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        prepare.assert_not_called()
        self.assertTrue(overlap.called)
        for args, _ in overlap.call_args_list:
            self.assertLess(len(args[1]), len(shape.triangles))
            self.assertLess(len(args[3]), len(args[2].tris))
        active = crossing.call_args.kwargs['moving']
        self.assertEqual(len(active), len(shape.triangles))
        self.assertTrue(active.any() and not active.all())

    def test_manual_reset_does_not_need_a_body_surface(self):
        bpy.ops.mesh.primitive_circle_add()
        bpy.context.scene.designblender.body = bpy.context.object
        for kind in ('hooded_jacket', 'scarf'):
            self.assertEqual(bpy.ops.designblender.add_starter(
                kind=kind, manual_placement=True, pockets=True), {'FINISHED'})
            root = state.root(bpy.context)
            garment = store.load(root)
            self.assertFalse(garment.guides)
            if kind == 'scarf':
                garment.pieces[0].name = 'Right Pocket'
                store.save(root, garment)
            with patch.object(body, 'read', side_effect=AssertionError('Unexpected body read')):
                self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})

    def test_pocket_jacket_brings_shoulders_in_and_resets_the_whole_start(self):
        human = odd_avatars.build('person').object
        self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket', pockets=True), {'FINISHED'})
        root = state.root(bpy.context)
        garment, mesh, positions, _ = self._clear(human, root)
        back = next(p for p in garment.pieces if p.name == 'Back')
        own = mesh.vertex_piece == mesh.pieces.index(back.id)
        upright = placement.positions(garment, back, mesh.rest[own])
        highest = mesh.rest[own, 1].argmax()
        self.assertGreater(np.linalg.norm(positions[own][highest] - upright[highest]), .04)
        state.selection.update(mesh.pieces)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        _, _, reset, _ = self._clear(human, root)
        np.testing.assert_allclose(reset, positions, atol=2e-7)

    def test_patch_pockets_start_outside_and_save_with_their_thread_colors(self):
        human = self._body(scale=1.5, degrees=90)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket', pockets=True), {'FINISHED'})
        root = state.root(bpy.context)
        garment, mesh, positions, _ = self._clear(human, root)

        def check_pockets(g, m, x):
            pockets = set()
            for chain, patch, panel, normal in surface_seams.supports(g, m, x, m.chains):
                pocket = g.piece(m.pieces[m.vertex_piece[patch[0]]])
                pockets.add(pocket.name)
                delta = x[patch] - x[panel]
                self.assertGreater(np.sum(delta * normal, axis=1).min(), 0)
                self.assertLess(np.linalg.norm(delta, axis=1).max(), .007)
            self.assertEqual(pockets, {'Left Pocket', 'Right Pocket'})

        check_pockets(garment, mesh, positions)
        state.selection.update(mesh.pieces)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        _, _, reset, _ = self._clear(human, root)
        np.testing.assert_allclose(reset, positions, atol=2e-7)
        second = colorways.add(garment, 'Gold')
        colorways.switch(garment, second.id)
        for stitch in garment.stitches:
            stitch.color = (.8, .5, .1)
        store.save(root, garment)
        with tempfile.TemporaryDirectory() as folder, patch.object(starter_tools, '_custom_starters_dir', folder):
            path = starter_tools.save_starter_file(root, 'Pocket jacket')
            bpy.context.scene.designblender.body = None
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
        root = state.root(bpy.context)
        saved = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, saved)
        check_pockets(saved, mesh, positions)
        self.assertEqual(len(saved.stitches), 4)
        self.assertEqual({s.color for s in saved.stitches}, {(.8, .5, .1)})
        colorways.switch(saved, saved.colorways[0].id)
        self.assertNotIn((.8, .5, .1), {s.color for s in saved.stitches})

    def test_saved_jacket_load_rolls_sleeves_and_cuffs_before_replaying_folds(self):
        root, item = make_fold()
        garment = store.load(root)
        garment.pieces[0].placement.location = (2., 0., 0.)
        garment.particle_distance = .025
        store.save(root, garment)
        shape_object.sync(root, garment, reset=[garment.pieces[0].id])
        reached, blocker = fold_tools.fold(bpy.context, [item], -math.pi / 2)
        self.assertIsNone(blocker)
        self.assertAlmostEqual(reached, -math.pi / 2)
        human = self._body(degrees=25)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket', add_to_current=True), {'FINISHED'})
        with tempfile.TemporaryDirectory() as folder, patch.object(starter_tools, '_custom_starters_dir', folder):
            path = starter_tools.save_starter_file(root, 'Jacket with folded tab')
            self.assertEqual(bpy.ops.designblender.load_saved_starter(filepath=str(path)), {'FINISHED'})
        loaded = state.root(bpy.context)
        self.assertEqual(len(fold_tools.folded(loaded)), 1)
        garment, mesh, positions, skin = self._clear(human, loaded)
        tree = BVHTree.FromPolygons(skin.positions.tolist(), skin.triangles.tolist(), all_triangles=True)
        checked = set()
        for chain in mesh.chains:
            a, b = (garment.piece(mesh.pieces[mesh.vertex_piece[ids[0]]]).name for ids in (chain.a, chain.b))
            if a != b or not a.endswith(('Sleeve', 'Cuff')):
                continue
            checked.add(a)
            for start, end in zip(positions[chain.a], positions[chain.b]):
                delta = Vector(end - start)
                self.assertLess(delta.length, .02, a)
                self.assertIsNone(tree.ray_cast(Vector(start), delta.normalized(), delta.length)[0], a)
        self.assertEqual(checked, {'Left Sleeve', 'Right Sleeve', 'Left Cuff', 'Right Cuff'})

    def test_modest_rotations_start_clear(self):
        human = self._body()
        for degrees in (15, 20, 25):
            with self.subTest(degrees=degrees):
                human.rotation_euler.z = math.radians(degrees)
                bpy.context.view_layer.update()
                self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket'), {'FINISHED'})
                self._clear(human, state.root(bpy.context))

    def test_failed_merge_preserves_current_work(self):
        self._body()
        self.assertEqual(bpy.ops.designblender.add_starter(kind='scarf'), {'FINISHED'})
        root = state.root(bpy.context)
        root.scale = (1.5,) * 3
        bpy.context.view_layer.update()
        before = root[store.PROPERTY]
        obj = shape_object.find(root)
        positions = shape_object.read(obj).positions.copy()
        selected = set(state.selection)
        objects = set(bpy.data.objects)
        active = bpy.context.view_layer.objects.active
        for width in (0.18, 0.20, 0.24, 0.26):
            with self.subTest(width=width):
                with self.assertRaisesRegex(RuntimeError, 'no room'):
                    bpy.ops.designblender.add_starter(kind='hooded_jacket', band_width=width, add_to_current=True)
                self.assertEqual(root[store.PROPERTY], before)
                np.testing.assert_array_equal(shape_object.read(obj).positions, positions)
                np.testing.assert_allclose(root.scale, (1.5,) * 3)
                self.assertEqual(set(state.selection), selected)
                self.assertEqual(set(bpy.data.objects), objects)
                self.assertIs(bpy.context.view_layer.objects.active, active)

    def test_sleeve_clearance_search_refuses_an_obstructed_last_candidate(self):
        self._body()
        self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket'), {'FINISHED'})
        root = state.root(bpy.context)
        garment = store.load(root)
        mesh, positions, _ = shape_object.starting_shape(root, garment)
        torso = next(g for g in garment.guides if g.name == 'Jacket')
        torso.start_radius = torso.end_radius = 10.0
        with self.assertRaisesRegex(starter_jacket.StarterError, 'beside the jacket'):
            starter_jacket.starting_positions(garment, mesh, positions, mesh.pieces)

    def test_reset_respects_a_custom_cuff_placement(self):
        self._body()
        self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket'), {'FINISHED'})
        root = state.root(bpy.context)
        garment = store.load(root)
        cuff = next(p for p in garment.pieces if p.name == 'Left Cuff')
        cuff.placement.around = 0.3
        store.save(root, garment)
        state.selection.clear()
        state.selection.add(cuff.id)
        self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
        shape = shape_object.read(shape_object.find(root))
        own = shape.vertex_piece == shape.pieces.index(cuff.id)
        expected = placement.positions(garment, cuff, shape.rest[own])
        np.testing.assert_allclose(shape.positions[own], expected, atol=2e-7)

    def test_reset_recovers_wrapped_arrangement_and_keeps_other_cloth(self):
        human = self._body(degrees=20)
        self.assertEqual(bpy.ops.designblender.add_starter(kind='scarf'), {'FINISHED'})
        self.assertEqual(bpy.ops.designblender.add_starter(kind='hooded_jacket', add_to_current=True), {'FINISHED'})
        root = state.root(bpy.context)
        garment = store.load(root)
        selected = set(state.selection)
        obj = shape_object.find(root)
        before = shape_object.read(obj)
        original = {(before.pieces[i], tuple(rest)): point
                    for i, rest, point in zip(before.vertex_piece, before.rest, before.positions)}
        # Reset both the whole new jacket and just its cuffs. Other cloth stays edited.
        for reset_ids in (selected, {p.id for p in garment.pieces if p.name.endswith('Cuff')}):
            with self.subTest(reset_ids=reset_ids):
                current = shape_object.read(obj)
                shifted = np.array([original[current.pieces[i], tuple(rest)]
                                    for i, rest in zip(current.vertex_piece, current.rest)])
                shape_object.move(obj, shifted + (0.0, 0.0, 0.4))
                state.selection.clear()
                state.selection.update(reset_ids)
                self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
                after = shape_object.read(obj)
                for i, pid in enumerate(after.pieces):
                    own = after.vertex_piece == i
                    expected = np.array([original[pid, tuple(rest)] for rest in after.rest[own]])
                    expected += (0.0 if pid in reset_ids else 0.4) * np.array([0, 0, 1])
                    np.testing.assert_allclose(after.positions[own], expected, atol=2e-7)
                skin = body.read(bpy.context, human, require_closed=True)
                tree = BVHTree.FromPolygons(skin.positions.tolist(), skin.triangles.tolist(), all_triangles=True)
                mesh, positions, _ = shape_object.starting_shape(root, garment)
                for chain in mesh.chains:
                    a, b = (mesh.pieces[mesh.vertex_piece[ids[0]]] for ids in (chain.a, chain.b))
                    if a != b or a not in reset_ids or not garment.piece(a).name.endswith(('Sleeve', 'Cuff')):
                        continue
                    self.assertLess(np.linalg.norm(positions[chain.a] - positions[chain.b], axis=1).max(), 0.02)
                    for start, end in zip(positions[chain.a], positions[chain.b]):
                        delta = end - start
                        length = float(np.linalg.norm(delta))
                        self.assertIsNone(tree.ray_cast(Vector(start), Vector(delta / length), length)[0])

    def test_jacket_without_human_guides_uses_the_cursor(self):
        bpy.ops.mesh.primitive_cube_add(size=0.8)
        bpy.context.scene.designblender.body = bpy.context.object
        bpy.context.scene.cursor.location = (1.0, 2.0, 0.5)
        before = set(bpy.data.objects)
        with self.assertRaisesRegex(RuntimeError, 'Manual at Cursor.*G/R/S.*pins'):
            bpy.ops.designblender.add_starter(kind='hooded_jacket')
        self.assertEqual(set(bpy.data.objects), before)
        self.assertIsNone(state.root(bpy.context))
        self.assertEqual(bpy.ops.designblender.add_starter(
            kind='hooded_jacket', manual_placement=True), {'FINISHED'})
        root = state.root(bpy.context)
        garment = store.load(root)
        self.assertFalse(garment.guides)
        self.assertTrue(all(p.placement.guide is None for p in garment.pieces))
        np.testing.assert_allclose(root.location, (1.0, 2.0, 0.5))
