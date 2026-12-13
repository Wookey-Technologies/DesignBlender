# SPDX-License-Identifier: Apache-2.0
"""Join meshing, cloth transfer and command integration in Blender."""
import copy
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import drape_record, finished_mesh, pattern_editor, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, drape, editing, lines, meshing, mirroring, shaping
from core.test_join import cut_fixture, two_rectangles


def check_mesh(test, garment):
    document.validate(garment)
    mesh = meshing.build(garment, cdt)
    test.assertGreater(len(mesh.triangles), 0)
    a, b, c = (mesh.rest[mesh.triangles[:, k]] for k in range(3))
    test.assertTrue((((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) > 0).all())
    test.assertEqual(len(np.unique(mesh.triangles)), len(mesh.rest))
    return mesh


def check_carried_cloth(test, before, after, moves):
    flat = before.rest.copy()
    names = [before.pieces[int(i)] for i in before.vertex_piece]
    for kept, removed, rotation, offset, _, _ in moves:
        own = np.array([name == removed for name in names])
        flat[own] = flat[own] @ rotation.T + offset
        names = [kept if name == removed else name for name in names]
    used = np.zeros(len(flat), bool)
    welded = 0
    for piece, point, solid in zip(after.vertex_piece, after.rest, after.positions):
        name = after.pieces[int(piece)]
        hit = (np.linalg.norm(flat - point, axis=1) < 2e-7) & np.array([n == name for n in names])
        test.assertTrue(hit.any())
        test.assertLessEqual(hit.sum(), 2)
        np.testing.assert_allclose(solid, before.positions[hit].mean(axis=0), atol=1e-7)
        used |= hit
        welded += int(hit.sum() == 2)
    test.assertTrue(used.all(), 'Every old cloth vertex must survive, alone or in a welded pair')
    test.assertEqual(len(after.rest), len(before.rest) - welded)
    test.assertGreater(welded, 1)


class JoinMeshTest(unittest.TestCase):
    def test_random_round_trips_validate_and_mesh(self):
        for kind in ('straight', 'curved', 'multi'):
            for seed in range(12):
                for keep in (False, True):
                    with self.subTest(kind=kind, seed=seed, keep=keep):
                        g, p, lid = cut_fixture(seed, kind)
                        shaping.cut(g, lid)
                        check_mesh(self, g)
                        editing.move_pieces(g, [g.pieces[-1].id], (1.4, -1.2))
                        editing.rotate_pieces(g, [g.pieces[-1].id], 1.7, (0, 0))
                        shaping.join(g, g.seams[-1].id, keep)
                        check_mesh(self, g)

    def test_linked_joins_and_internal_junction_mesh(self):
        for keep in (False, True):
            g, p, lid = cut_fixture(kind='curved', details=False)
            mirroring.mirror_copy(g, [p.id])
            shaping.cut(g, lid)
            shaping.join(g, g.seams[1].id, keep)
            check_mesh(self, g)
            g, a, b, seam = two_rectangles(reverse=True)
            lines.add_line(g, b.id, [(seam.b[0].edge, .4), (.95, .3)])
            shaping.join(g, seam.id, keep)
            check_mesh(self, g)

    def test_rigid_local_reframe_preserves_details_and_mesh(self):
        from designblender.core import graphics
        g, a, lid = cut_fixture(kind='curved')
        shaping.cut(g, lid)
        seam = g.seams[-1]
        b = g.edge_owners()[seam.b[0].edge][0]
        rot, offset = editing._rotation(.831), np.array([.42, -.73])
        b.points = {pid: tuple(rot @ pos + offset) for pid, pos in b.points.items()}
        for edge in document.piece_edges(b):
            if edge.start_handle is not None:
                edge.start_handle = tuple(rot @ edge.start_handle)
                edge.end_handle = tuple(rot @ edge.end_handle)
        graphics.reframe(b, -rot.T @ offset, -.831)
        b.grain += .831
        result = shaping.join(g, seam.id)
        self.assertFalse(result['messages'])
        self.assertEqual(len(a.graphics), 3)
        check_mesh(self, g)


class JoinCommandTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        state.selection.clear()
        bpy.context.scene.designblender_shape.keep_join_line = False

    def save(self, g):
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        return root

    def command(self, name):
        region = next(r for r in self.area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(area=self.area, region=region):
            return getattr(bpy.ops.designblender, name)()

    def test_layer_cut_and_join_preserve_the_back_at_the_displayed_spacing(self):
        from designblender.blender import layer_tools
        for spacing in (.9, 1.1):
            g, front, line = cut_fixture(details=False)
            back = editing.add_rectangle(g, 'Back', (1, 0), (1.3, .3))
            back.placement = document.Placement(location=(1, 0, .5))
            root = self.save(g)
            mesh, positions, _ = shape_object.starting_shape(root, g, spacing_scale=spacing)
            own = mesh.vertex_piece == mesh.pieces.index(back.id)
            peak = np.flatnonzero(own)[np.argmin(np.linalg.norm(mesh.rest[own], axis=1))]
            positions[peak, 2] += .02
            obj = shape_object.show(root, mesh, positions)
            expected = shape_object.read(obj).positions[own]
            _, layered, points, _ = layer_tools._prepare(bpy.context, root, store.load(root), [front.id], set(), True)
            self.assertEqual(layered.spacing_scale, spacing)
            np.testing.assert_allclose(points[layered.vertex_piece == layered.pieces.index(back.id)], expected, atol=1e-7)
            for command in ('cut', 'join_pieces'):
                state.selection.clear()
                state.selection.add(line if command == 'cut' else store.load(root).seams[-1].id)
                self.assertEqual(self.command(command), {'FINISHED'})
                self.assertEqual(shape_object.mesh_spacing(obj), spacing)
                shown = shape_object.read(obj)
                np.testing.assert_array_equal(shown.positions[shown.vertex_piece == shown.pieces.index(back.id)], expected)

    def test_seam_and_two_edges_selection_and_result_selection(self):
        for edge_selection in (False, True):
            g, a, lid = cut_fixture(details=False)
            shaping.cut(g, lid)
            seam = g.seams[-1]
            root = self.save(g)
            state.selection.clear()
            state.selection.update([seam.a[0].edge, seam.b[0].edge] if edge_selection else [seam.id])
            self.assertEqual(self.command('join_pieces'), {'FINISHED'})
            self.assertEqual(state.selection, {a.id})
            check_mesh(self, store.load(root))

    def test_disabled_seam_and_ambiguous_selection_leave_scene_unchanged(self):
        g, a, b, seam = two_rectangles()
        a.placement = document.Placement()
        b.placement = document.Placement()
        root = self.save(g)
        obj = shape_object.sync(root, g)
        shape = shape_object.read(obj)
        data = obj.data
        before = root[store.PROPERTY]
        for chosen in ([], [a.id], [a.outline[0].id, b.outline[2].id], [seam.id, a.id]):
            state.selection.clear()
            state.selection.update(chosen)
            self.assertEqual(self.command('join_pieces'), {'CANCELLED'})
            self.assertEqual(root[store.PROPERTY], before)
            self.assertIs(obj.data, data)
        seam.enabled = False
        store.save(root, g)
        before = root[store.PROPERTY]
        state.selection.clear()
        state.selection.add(seam.id)
        self.assertEqual(self.command('join_pieces'), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
        np.testing.assert_array_equal(shape_object.read(obj).positions, shape.positions)

    def test_cut_and_join_carry_drape_materials_and_invalidate_finished_record(self):
        for kind in ('straight', 'curved', 'multi'):
            g, a, lid = cut_fixture(kind=kind, details=False)
            root = self.save(g)
            obj = shape_object.sync(root, g)
            initial = shape_object.read(obj)
            positions = np.column_stack([initial.rest, .03 * np.sin(initial.rest[:, 0] * 7) + .1])
            shape_object.move(obj, positions)
            original = shape_object.read(obj)
            state.selection.clear()
            state.selection.add(lid)
            self.assertEqual(self.command('cut'), {'FINISHED'})
            g = store.load(root)
            self.assertEqual(obj.data[shape_object._TOPOLOGY],
                             shape_object.topology_stamp(meshing.build(g, cdt)))
            cut = shape_object.read(obj)
            expected = drape._carry(original, original.triangles, cut.rest)
            np.testing.assert_allclose(cut.positions, expected, atol=1e-7)
            # Make the two seam layers visibly distinct before joining.
            second = g.edge_owners()[g.seams[-1].b[0].edge][0]
            positions = cut.positions.copy()
            positions[cut.vertex_piece == cut.pieces.index(second.id), 2] += .018
            shape_object.move(obj, positions)
            cut = shape_object.read(obj)
            material = bpy.data.materials.new('Join material')
            obj.data.materials.append(material)
            record = dict(kind='custom', pose='bind', meshSha256='test', clearance=.02, settled=True)
            drape_record.restore(obj.data, record)
            finished_mesh.create(root, g)
            result_obj = finished_mesh.find(root)
            self.assertFalse(finished_mesh.stale(root))
            state.selection.clear()
            state.selection.add(g.seams[-1].id)
            result = shaping.join(copy.deepcopy(g), g.seams[-1].id)
            self.assertEqual(self.command('join_pieces'), {'FINISHED'})
            joined = shape_object.read(obj)
            check_carried_cloth(self, cut, joined, result['moves'])
            self.assertLess(len(joined.positions), len(cut.positions))
            self.assertIn(material, list(obj.data.materials))
            self.assertIsNone(drape_record.read(obj.data))
            self.assertIs(finished_mesh.find(root), result_obj)
            self.assertTrue(finished_mesh.stale(root))
            check_mesh(self, store.load(root))
            finished_mesh.create(root, store.load(root))
            self.assertFalse(finished_mesh.stale(root))

    def test_join_of_simulated_garment(self):
        from designblender import solver
        from designblender.solver import sansar_clothfit
        if sansar_clothfit.library_missing():
            self.skipTest('solver library not built')
        g, a, lid = cut_fixture(kind='curved', details=False)
        shaping.cut(g, lid)
        mesh = check_mesh(self, g)
        start = np.column_stack([mesh.rest, np.full(len(mesh.rest), .8)])
        data, warnings = solver.cloth_input(g, mesh, start)
        self.assertEqual(warnings, [])
        sim = solver.backend().start(data, gravity=-9.81)
        try:
            for _ in range(30):
                sim.step(1 / 120)
            positions = sim.positions()
        finally:
            sim.close()
        root = self.save(g)
        obj = shape_object.show(root, mesh, positions)
        before = shape_object.read(obj)
        moves = shaping.join(copy.deepcopy(g), g.seams[-1].id)['moves']
        state.selection.add(g.seams[-1].id)
        self.assertEqual(self.command('join_pieces'), {'FINISHED'})
        check_carried_cloth(self, before, shape_object.read(obj), moves)
        check_mesh(self, store.load(root))

    def test_mirrored_join_preserves_all_four_drapes(self):
        g, a, lid = cut_fixture(kind='multi', details=False)
        partner = mirroring.mirror_copy(g, [a.id])[0]
        partner.placement = document.Placement(location=(1, 0, .1))
        root = self.save(g)
        obj = shape_object.sync(root, g)
        state.selection.add(lid)
        self.assertEqual(self.command('cut'), {'FINISHED'})
        g = store.load(root)
        old = shape_object.read(obj)
        self.assertEqual(len(old.pieces), 4)
        state.selection.clear()
        state.selection.add(g.seams[1].id)
        moves = shaping.join(copy.deepcopy(g), g.seams[1].id)['moves']
        self.assertEqual(self.command('join_pieces'), {'FINISHED'})
        joined = shape_object.read(obj)
        check_carried_cloth(self, old, joined, moves)
        self.assertEqual(len(joined.pieces), 2)
        self.assertEqual(state.selection, {a.id, partner.id})
        check_mesh(self, store.load(root))

    def test_unmatched_3d_seam_gets_a_new_mesh_with_the_same_drape(self):
        g, a, lid = cut_fixture(details=False)
        shaping.cut(g, lid)
        root = self.save(g)
        obj = shape_object.sync(root, g)
        shape = shape_object.read(obj)
        edge = g.edge_owners()[g.seams[-1].a[0].edge]
        seam_x = edge[0].points[edge[1].start][0]
        index = next(i for i, rest in enumerate(shape.rest) if abs(rest[0] - seam_x) < 1e-6)
        shape.rest[index, 0] += .001
        shape_object.show(root, shape, shape.positions)
        bend = lambda rest: np.column_stack([rest, .03 * np.sin(rest[:, 0] * 7) + .1])
        shape_object.move(obj, bend(shape_object.read(obj).rest))
        state.selection.add(g.seams[-1].id)
        self.assertEqual(self.command('join_pieces'), {'FINISHED'})
        garment = store.load(root)
        joined = shape_object.read(obj)
        self.assertEqual(joined.pieces, [a.id])
        in_order = lambda rest: rest[np.lexsort(np.round(rest, 5).T)]
        np.testing.assert_allclose(in_order(joined.rest), in_order(check_mesh(self, garment).rest), atol=1e-6)
        np.testing.assert_allclose(joined.positions, bend(joined.rest), atol=5e-4)

    def test_single_3d_piece_extends_over_the_joined_piece(self):
        for placed in (0, 1):
            with self.subTest(placed=placed):
                g, a, b, seam = two_rectangles()
                (a, b)[placed].placement = document.Placement()
                root = self.save(g)
                obj = shape_object.sync(root, g)
                state.selection.clear()
                state.selection.add(seam.id)
                self.assertEqual(self.command('join_pieces'), {'FINISHED'})
                joined = shape_object.read(obj)
                self.assertEqual(joined.pieces, [a.id])
                self.assertEqual(len(joined.rest), len(check_mesh(self, store.load(root)).rest))
                flat = np.linalg.norm(joined.rest[joined.triangles[:, 0]] - joined.rest[joined.triangles[:, 1]], axis=1)
                solid = np.linalg.norm(joined.positions[joined.triangles[:, 0]]
                                       - joined.positions[joined.triangles[:, 1]], axis=1)
                np.testing.assert_allclose(solid, flat, atol=1e-4)

    def test_join_keeps_modifiers_when_only_the_absorbed_panel_is_placed(self):
        g, a, b, seam = two_rectangles()
        b.placement = document.Placement()
        root = self.save(g)
        obj = shape_object.sync(root, g)
        modifier = obj.modifiers.new('My smoothing', 'SMOOTH')
        state.selection.add(seam.id)
        self.assertEqual(self.command('join_pieces'), {'FINISHED'})
        self.assertEqual(shape_object.find(root), obj)
        self.assertEqual(obj.modifiers.get('My smoothing'), modifier)
        self.assertEqual(shape_object.piece_ids(root), {a.id})

    def test_edit_mode_refusal_leaves_scene_unchanged(self):
        g, a, b, seam = two_rectangles()
        a.placement = b.placement = document.Placement()
        root = self.save(g)
        obj = shape_object.sync(root, g)
        state.selection.add(seam.id)
        before, data = root[store.PROPERTY], obj.data
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            self.assertEqual(self.command('join_pieces'), {'CANCELLED'})
            self.assertEqual(root[store.PROPERTY], before)
            self.assertIs(obj.data, data)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')

    def test_running_simulation_and_ambiguous_seam_refusals(self):
        from unittest.mock import patch
        g, a, b, seam = two_rectangles()
        root = self.save(g)
        state.selection.add(seam.id)
        before = root[store.PROPERTY]
        with patch('designblender.blender.simulate.running', return_value=True):
            self.assertEqual(self.command('join_pieces'), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
        g.seams.append(document.Seam(g.new_id('seam'), [document.Span(seam.a[0].edge, .2, .8)],
                                     [document.Span(seam.b[0].edge, .8, .2)]))
        store.save(root, g)
        state.selection.clear()
        state.selection.update([seam.a[0].edge, seam.b[0].edge])
        before = root[store.PROPERTY]
        self.assertEqual(self.command('join_pieces'), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
