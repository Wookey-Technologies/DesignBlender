# SPDX-License-Identifier: Apache-2.0
"""Pleat meshing, command integration and a short simulation without a body."""
import copy
import math
import unittest
from unittest import mock

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import pattern_editor, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document as doc, drape, meshing, shaping
from core import test_pleats as core_pleats
from pleat_samples import panel, review_panel
import tangles


def check_mesh(test, g):
    doc.validate(g)
    mesh = meshing.build(g, cdt)
    a, b, c = (mesh.rest[mesh.triangles[:, k]] for k in range(3))
    test.assertTrue((np.cross(b - a, c - a) > 0).all())
    test.assertEqual(len(np.unique(mesh.triangles)), len(mesh.rest))
    for chain in mesh.chains:
        test.assertEqual(len(chain.a), len(chain.b))
    return mesh


def crease_angles(mesh, positions, line):
    corners = positions[mesh.triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    faces = {}
    for i, tri in enumerate(mesh.triangles):
        for a, b in zip(tri, np.roll(tri, -1)):
            faces.setdefault(tuple(sorted((a, b))), []).append(i)
    result = []
    for edge in line.edges:
        ids = mesh.edge_vertices[edge.id]
        for a, b in zip(ids, ids[1:]):
            adjacent = faces[tuple(sorted((a, b)))]
            def side(face):
                u = mesh.rest[b] - mesh.rest[a]
                v = mesh.rest[mesh.triangles[face]].mean(axis=0) - mesh.rest[a]
                return u[0] * v[1] - u[1] * v[0]
            right, left = sorted(adjacent, key=side)
            axis = positions[b] - positions[a]
            axis /= np.linalg.norm(axis)
            result.append(math.degrees(math.atan2(axis @ np.cross(normals[left], normals[right]),
                                                  normals[left] @ normals[right])))
    return np.array(result)


class PleatMeshTest(core_pleats.PleatTest):
    def check(self, g):
        super().check(g)
        check_mesh(self, g)

    def test_starting_the_outline_at_the_other_hem_keeps_the_box_pleat_rows(self):
        g, piece, lid = review_panel(.01)
        shaping.pleat(g, lid, .01, 'box', close='both')
        piece = g.piece(piece.id)

        def points():
            mesh = check_mesh(self, g)
            xy = mesh.rest[mesh.vertex_piece == mesh.pieces.index(piece.id)]
            return sorted(map(tuple, xy.round(9)))

        # The top and bottom edges run in opposite directions. Flipping
        # the grid here can cross the layers before the first step.
        original = points()
        piece.outline = piece.outline[2:] + piece.outline[:2]
        self.assertEqual(points(), original)


class PleatCommandTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        state.selection.clear()

    def save(self, g):
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        return root

    def command(self):
        region = next(r for r in self.area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(area=self.area, region=region):
            return bpy.ops.designblender.pleat()

    def test_settings_command_selects_folds_and_meshes_unplaced_cloth(self):
        for kind in ('knife', 'box'):
            for flip in (False, True):
                g, p, lid = panel()
                p.placement = None
                root = self.save(g)
                state.selection.clear()
                state.selection.add(lid)
                settings = bpy.context.scene.designblender_shape
                settings.pleat_kind, settings.pleat_flip = kind, flip
                settings.pleat_depth, settings.pleat_count, settings.pleat_spacing = .01, 2, .03
                settings.pleat_close = 'both'
                self.assertEqual(self.command(), {'FINISHED'})
                result = store.load(root)
                check_mesh(self, result)
                self.assertEqual(state.selection, {l.id for l in result.pieces[0].lines if l.fold.angle})
                self.assertEqual(len(state.selection), 4 if kind == 'knife' else 8)
                self.assertIsNone(shape_object.find(root))

    def test_refusal_leaves_document_mesh_and_selection_unchanged(self):
        g, p, lid = panel()
        root = self.save(g)
        obj = shape_object.sync(root, g)
        before, data = root[store.PROPERTY], obj.data
        for selection in (set(), {p.id}, {lid}):
            state.selection.clear()
            state.selection.update(selection)
            bpy.context.scene.designblender_shape.pleat_count = 3
            bpy.context.scene.designblender_shape.pleat_spacing = .2
            self.assertEqual(self.command(), {'CANCELLED'})
            self.assertEqual(root[store.PROPERTY], before)
            self.assertEqual(obj.data, data)
            self.assertEqual(state.selection, selection)
        with mock.patch('designblender.blender.simulate.running', return_value=True):
            self.assertEqual(self.command(), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
        state.selection.add(lid)
        bpy.context.scene.designblender_shape.pleat_count = 1
        with mock.patch('designblender.blender.shape_object.pleat_shape', side_effect=meshing.MeshError('Cannot mesh')):
            self.assertEqual(self.command(), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
        self.assertEqual(obj.data, data)

    def test_pleating_keeps_preview_spacing_with_an_unplaced_piece(self):
        from samples import add_rectangle
        g, _, lid = panel()
        add_rectangle(g, "Unplaced", .2, .3)
        root = self.save(g)
        mesh, points, _ = shape_object.starting_shape(root, g, spacing_scale=1.1)
        shape_object.show(root, mesh, points)
        original = copy.deepcopy(g)
        result = shaping.pleat(g, lid, .015)
        changed, _ = shape_object.pleat_shape(root, original, g, result['moves'])
        self.assertEqual(changed.spacing_scale, 1.1)
        self.assertEqual(changed.pieces, mesh.pieces)
        np.testing.assert_array_equal(changed.rest, meshing.build(g, cdt, mesh.pieces, spacing_scale=1.1).rest)

    def test_old_drape_and_transformed_garment_survive_with_separated_layers(self):
        g, p, lid = panel(band=True)
        root = self.save(g)
        root.location, root.rotation_euler = (1, -.4, .7), (.7, .2, .4)
        root.scale = (1.2, .9, 1.1)
        obj = shape_object.sync(root, g)
        old = shape_object.read(obj)
        pos = old.positions + np.column_stack([np.zeros(len(old.rest)), .004 * np.sin(old.rest[:, 0] * 12),
                                                .01 * np.cos(old.rest[:, 1] * 17)])
        shape_object.move(obj, pos)
        old = shape_object.read(obj)
        original = copy.deepcopy(g)
        result = shaping.pleat(g, lid, .015, count=2, spacing=.04)
        mesh, positions = shape_object.pleat_shape(root, original, g, result['moves'])
        self.assertTrue(np.isfinite(positions).all())
        for i, piece in enumerate(mesh.pieces):
            own = mesh.vertex_piece == i
            triangles = old.triangles[old.vertex_piece[old.triangles[:, 0]] == old.pieces.index(piece)]
            moves = [m for m in result['moves'] if m['piece'] == piece]
            query, height = shape_object._pleat_coordinates(mesh.rest[own], moves)
            expected = drape._carry(old, triangles, query)
            if piece != p.id:
                np.testing.assert_allclose(positions[own], expected, atol=2e-7)
            else:
                still = np.abs(height) < 1e-10
                np.testing.assert_allclose(positions[own][still], expected[still], atol=2e-7)
                gap = np.linalg.norm(positions[own] - expected, axis=1)
                self.assertGreater(gap.max(), .0029)
                self.assertLessEqual(gap.max(), .00601)
        self.assertEqual(root[store.PROPERTY], doc.dumps(original))

    def test_box_and_inverted_box_start_with_opposite_layer_order(self):
        for flip, sign in ((False, 1), (True, -1)):
            g, p, lid = panel()
            result = shaping.pleat(g, lid, .015, 'box', flip)
            move = result['moves'][0]
            query = move['origin'] + np.array([0, .015, .03, .045, .06])[:, None] * move['normal'] + (0, .06)
            folded, height = shape_object._pleat_coordinates(query, result['moves'])
            self.assertGreater(sign * height[2], .0029)
            self.assertAlmostEqual(height[0], 0)
            self.assertAlmostEqual(height[-1], 0)
            self.assertLess(np.linalg.norm(folded[-1] - folded[0]), .001)

    def test_a_range_of_sizes_starts_settles_and_keeps_layer_order(self):
        cases = (('knife', False, .01, .02, 1, True, 'start', 300),
                 ('knife', True, .02, .012, 1, True, 'both', 40),
                 ('knife', False, .01, .01, 1, False, 'start', 40),
                 ('box', False, .01, .01, 1, True, 'both', 40),
                 ('box', False, .03, .02, 3, False, 'start', 40),
                 ('box', True, .05, .02, 3, True, 'start', 400))
        for kind, flip, depth, pd, count, sew, close, steps in cases:
            with self.subTest(kind=kind, flip=flip, depth=depth, pd=pd):
                # Raising the distance after making a 1 cm pleat must also work.
                g, p, lid = review_panel(.01 if depth == .01 else pd, flip)
                root = self.save(g)
                before = copy.deepcopy(g)
                result = shaping.pleat(g, lid, depth, kind, flip, count, .15, sew, close)
                mesh, positions = shape_object.pleat_shape(root, before, g, result['moves'])
                if depth == .01:
                    shape_object.show(root, mesh, positions)
                    store.save(root, g)
                    g.particle_distance = pd
                    mesh, positions, _ = shape_object.starting_shape(root, g)
                self.assertTrue(all(len(c.a) >= 2 for c in mesh.chains))
                identity = np.arange(len(positions))
                for chain in mesh.chains:
                    for a, b in zip(chain.a, chain.b):
                        identity[identity == identity[b]] = identity[a]
                faces = identity[mesh.triangles]
                edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
                _, owners = np.unique(edges, axis=0, return_counts=True)
                self.assertLessEqual(owners.max(), 2)
                data, warnings = solver.cloth_input(g, mesh, positions)
                self.assertEqual(warnings, [])
                sim = solver.backend().start(data, gravity=0)
                try:
                    quiet = 0
                    for step in range(1000 if steps >= 300 else steps):
                        sim.step(1 / 120)
                        quiet = quiet + 1 if sim.motion() < 5e-5 else 0
                        if steps >= 300 and step + 1 >= steps and quiet >= 30:
                            break
                    end = sim.positions()
                    self.assertTrue(sim.sewn())
                    if steps >= 300:
                        self.assertLess(sim.motion(), 5e-5)
                        self.assertGreaterEqual(quiet, 30)
                finally:
                    sim.close()
                self.assertEqual(tangles.crossings(end, faces), 0)
                gap = max(np.linalg.norm(end[c.a] - end[c.b], axis=1).max() for c in mesh.chains)
                self.assertLess(gap, .001)
                solid = drape.Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles, end)
                triangles = mesh.triangles[mesh.triangle_piece == mesh.pieces.index(p.id)]
                for move in result['moves']:
                    k = round(move['width'] / depth)
                    probes = (move['origin'] + (np.arange(-1, k + 1) + .5)[:, None]
                              * depth * move['normal'] + .5 * (move['end'] - move['origin']))
                    z = drape._carry(solid, triangles, probes)[:, 2]
                    if kind == 'knife':
                        self.assertTrue((np.diff(z[:3]) < 0).all(), z)
                    else:
                        sign = -1 if flip else 1
                        self.assertTrue((sign * np.diff(z[:3]) > 0).all(), z)
                        self.assertTrue((sign * np.diff(z[3:]) < 0).all(), z)
                for lid in result['lines']:
                    line = shaping._find_line(g, lid)[1]
                    angles = crease_angles(mesh, positions, line)
                    sign = 1 if line.fold.direction == 'mountain' else -1
                    self.assertGreater(sign * np.median(angles[1:-1]), 120)

    def test_bent_drape_keeps_front_and_refuses_neighboring_cloth_atomically(self):
        for kind, flip in (('knife', False), ('box', True)):
            g, p, lid = review_panel(.02, flip)
            root = self.save(g)
            obj = shape_object.sync(root, g)
            old = shape_object.read(obj)
            pos = old.positions.copy()
            x = pos[:, 0].copy()
            pos[:, 0] = .65 * np.sin(x / .65)
            pos[:, 2] += .65 * (np.cos(x / .65) - 1)
            shape_object.move(obj, pos)
            old = shape_object.read(obj)
            before = copy.deepcopy(g)
            result = shaping.pleat(g, lid, .03, kind, flip, 3, .15)
            mesh, positions = shape_object.pleat_shape(root, before, g, result['moves'])
            own = mesh.vertex_piece == mesh.pieces.index(p.id)
            query = mesh.rest[own].copy()
            front = np.ones(len(query), bool)
            for move in reversed(result['moves']):
                x = (query - move['origin']) @ move['normal']
                front &= (x < -1e-6) | (x > move['width'] + 1e-6)
                query[x > move['width']] -= move['width'] * move['normal']
            triangles = old.triangles[old.vertex_piece[old.triangles[:, 0]] == old.pieces.index(p.id)]
            expected = drape._carry(old, triangles, query[front])
            np.testing.assert_allclose(positions[own][front], expected, atol=2e-7)
            data, _ = solver.cloth_input(g, mesh, positions)
            sim = solver.backend().start(data, gravity=0)
            try:
                for _ in range(30):
                    sim.step(1 / 120)
            finally:
                sim.close()
        # Put another piece across the new layers, without touching the old front.
        g, p, lid = review_panel(.02)
        from designblender.core import editing
        obstacle = editing.add_rectangle(g, 'Neighbor', (0, 0), (.5, .4))
        obstacle.placement = doc.Placement(location=(0, 0, .9985))
        root = self.save(g)
        obj = shape_object.sync(root, g)
        state.selection.clear()
        state.selection.add(lid)
        settings = bpy.context.scene.designblender_shape
        settings.pleat_depth, settings.pleat_count = .03, 1
        before, data = root[store.PROPERTY], obj.data
        self.assertEqual(self.command(), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
        self.assertEqual(obj.data, data)
        self.assertEqual(state.selection, {lid})

    def test_edit_mode_and_invalid_transform_refusals_are_atomic(self):
        g, p, lid = panel()
        root = self.save(g)
        obj = shape_object.sync(root, g)
        state.selection.add(lid)
        before, data = root[store.PROPERTY], obj.data
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            self.assertEqual(self.command(), {'CANCELLED'})
            self.assertEqual(root[store.PROPERTY], before)
            self.assertEqual(obj.data, data)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
        root.scale = (0, 1, 1)
        self.assertEqual(self.command(), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
        self.assertEqual(obj.data, data)

    def test_contact_elsewhere_in_the_garment_does_not_refuse_a_pleat(self):
        from designblender.core import editing
        g, p, lid = panel()
        for turn in (0, math.pi / 2):  # two other pieces, one through the other
            other = editing.add_rectangle(g, 'Other', (1, 0), (1.1, .1))
            other.placement = doc.Placement(location=(3, 0, 0),
                                            rotation=(math.cos(turn / 2), math.sin(turn / 2), 0, 0))
        root = self.save(g)
        shape_object.sync(root, g)
        state.selection.add(lid)
        settings = bpy.context.scene.designblender_shape
        settings.pleat_depth, settings.pleat_count = .02, 1
        self.assertEqual(self.command(), {'FINISHED'})

    def test_fold_signs_match_solver_input_for_both_kinds_and_mirrors(self):
        from designblender.core import mirroring
        for kind in ('knife', 'box'):
            for flip in (False, True):
                g, p, lid = panel()
                mirroring.mirror_copy(g, [p.id])
                result = shaping.pleat(g, lid, .015, kind, flip)
                mesh = check_mesh(self, g)
                data, _ = solver.cloth_input(g, mesh, np.column_stack([mesh.rest, np.zeros(len(mesh.rest))]))
                for lid in result['lines']:
                    line = shaping._find_line(g, lid)[1]
                    angle = math.pi if line.fold.direction == 'mountain' else -math.pi
                    for edge in line.edges:
                        ids = mesh.edge_vertices[edge.id]
                        for a, b in zip(ids, ids[1:]):
                            self.assertEqual(data.folds[tuple(sorted((a, b)))], angle)

    def test_box_and_inverted_box_closed_ends_start_simulation(self):
        for flip in (False, True):
            g, p, lid = panel()
            root = self.save(g)
            before = copy.deepcopy(g)
            result = shaping.pleat(g, lid, .015, 'box', flip, close='both')
            mesh, positions = shape_object.pleat_shape(root, before, g, result['moves'])
            data, _ = solver.cloth_input(g, mesh, positions)
            sim = solver.backend().start(data, gravity=0)
            try:
                for _ in range(60):
                    sim.step(1 / 120)
                self.assertTrue(np.isfinite(sim.positions()).all())
                self.assertTrue(sim.sewn())
            finally:
                sim.close()
