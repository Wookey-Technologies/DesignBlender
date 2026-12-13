# SPDX-License-Identifier: Apache-2.0
"""Drafting commands, 3D placement and sewn starters in several sizes."""
import unittest

import bmesh
import bpy
import numpy as np
from mathutils import Euler

import designblender
from designblender import solver
from designblender.blender import draft_tools, pattern_editor, shape_object, state, store, tack_body
from designblender.blender.delaunay import cdt
from designblender.core import (checks, curves, document as d, draft_edits, editing, lines, meshing,
                                mirroring, polylines, sizes, starters, symmetry, tacks)


class DraftToolsTest(unittest.TestCase):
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

    def op(self, name, **values):
        region = next(r for r in self.area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(area=self.area, region=region):
            return getattr(bpy.ops.designblender, name)(**values)

    def panels(self):
        g = d.new_garment('Panels')
        for i in range(3):
            p = editing.add_rectangle(g, str(i), (i * .7, i * .1), (i * .7 + .4, i * .1 + .6))
            p.placement = d.Placement(location=(i * .6, 0, 0))
        return g

    def test_commands_use_selection_and_layout_never_changes_3d(self):
        g = self.panels()
        root = self.save(g)
        state.selection.add(g.pieces[0].outline[0].id)
        self.assertEqual(self.op('divide_edge', parts=4), {'FINISHED'})
        changed = store.load(root)
        self.assertEqual(len(changed.pieces[0].outline), 7)
        shape_object.sync(root, changed)
        before = shape_object.read(shape_object.find(root)).positions.copy()
        state.selection.clear()
        state.selection.update(p.id for p in changed.pieces)
        for side in draft_edits._ALIGN:
            self.assertEqual(self.op('align', side=side), {'FINISHED'})
            self.assertEqual([p.placement for p in store.load(root).pieces], [p.placement for p in g.pieces])
            np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, before)
        for vertical in (False, True):
            self.assertEqual(self.op('distribute', vertical=vertical), {'FINISHED'})
            np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, before)

    def test_flip_keeps_the_other_panels_at_final_spacing(self):
        g = self.panels()
        g.particle_distance = .04
        root = self.save(g)
        mesh, positions, _ = shape_object.starting_shape(root, g, spacing_scale=.9)
        obj = shape_object.show(root, mesh, positions)
        before = shape_object.read(obj)
        state.selection.add(g.pieces[0].id)
        self.assertEqual(self.op('flip'), {'FINISHED'})
        self.assertEqual(shape_object.mesh_spacing(obj), .9)
        after = shape_object.read(obj)
        np.testing.assert_array_equal(after.rest[after.vertex_piece == 1], before.rest[before.vertex_piece == 1])

    def test_flip_refuses_a_seam_crossing_without_saving_or_moving_the_shape(self):
        g = self.panels()
        a, b = g.pieces[:2]
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(a.outline[1].id)], [d.Span(b.outline[3].id)]))
        root = self.save(g)
        shape_object.sync(root, g)
        before, positions = root[store.PROPERTY], shape_object.read(shape_object.find(root)).positions.copy()
        state.selection.add(a.id)
        self.assertEqual(self.op('flip'), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
        np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, positions)

    def test_sewn_free_placements_mirror_in_world_under_a_moved_rotated_scaled_root(self):
        g = self.panels()
        a, b = g.pieces[:2]
        a.points[a.outline[2].start] = (.12, .3)
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(a.outline[0].id)], [d.Span(b.outline[0].id)]))
        root = self.save(g)
        root.location, root.rotation_euler, root.scale = (1, 2, .5), (.2, -.3, .4), (1.2, 1.2, 1.2)
        bpy.context.view_layer.update()
        for piece in (a, b):
            piece.placement.rotation = tuple(Euler((.1, .2, .3)).to_quaternion())
        store.save(root, g)
        places = {p.id: shape_object.placed_positions(root, g, p, list(p.points.values())) for p in (a, b)}
        state.selection.update((a.id, b.id))
        self.assertEqual(self.op('flip'), {'FINISHED'})
        after = store.load(root)
        for piece in after.pieces[:2]:
            expected = places[piece.id] * (-1, 1, 1)
            np.testing.assert_allclose(shape_object.placed_positions(root, after, piece, list(piece.points.values())), expected, atol=1e-7)
        self.assertEqual(after.pieces[2], g.pieces[2])

    def test_flip_refuses_a_symmetric_front_moving_away_from_an_unselected_panel(self):
        g = self.panels()
        front, left, right = g.pieces
        symmetry.make_symmetric(g, front.id)
        for a, b in ((front.outline[3], left.outline[1]), (front.outline[1], right.outline[3])):
            g.seams.append(d.Seam(g.new_id('seam'), [d.Span(a.id)], [d.Span(b.id)]))
        root = self.save(g)
        obj = shape_object.sync(root, g)
        before, positions = root[store.PROPERTY], shape_object.read(obj).positions.copy()
        state.selection.update((front.id, left.id))
        self.assertEqual(self.op('flip'), {'CANCELLED'})
        self.assertEqual(root[store.PROPERTY], before)
        np.testing.assert_array_equal(shape_object.read(obj).positions, positions)

    def test_sewn_flip_uses_the_evaluated_body_middle_with_an_off_center_origin(self):
        g = self.panels()
        a, b = g.pieces[:2]
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(a.outline[0].id)], [d.Span(b.outline[0].id)]))
        root = self.save(g)
        bpy.ops.mesh.primitive_cube_add(size=1)
        body = bpy.context.object
        for vertex in body.data.vertices:
            vertex.co.x += 2
        # Find the middle of the evaluated shape, including shape keys.
        body.shape_key_add(name='Basis')
        moved = body.shape_key_add(name='Moved')
        for vertex in moved.data:
            vertex.co.x += .4
        moved.value = 1
        body.location, body.rotation_euler, body.scale = (1, -2, .5), (.1, .2, .3), (1.2, .8, 1.1)
        bpy.context.scene.designblender.body = body
        bpy.context.view_layer.update()
        world = np.array(body.matrix_world)
        origin = world[:3, :3] @ (2.4, 0, 0) + world[:3, 3]
        normal = np.linalg.inv(world).T[:3, 0]
        normal /= np.linalg.norm(normal)
        for p, x in ((a, 2.2), (b, 2.6)):
            p.placement = d.Placement(location=tuple(world[:3, :3] @ (x, 0, 0) + world[:3, 3]))
        store.save(root, g)
        obj = shape_object.sync(root, g)
        before = shape_object.read(obj)
        state.selection.update((a.id, b.id))
        self.assertEqual(self.op('flip'), {'FINISHED'})
        after = shape_object.read(shape_object.find(root))
        expected = before.positions - 2 * ((before.positions - origin) @ normal)[:, None] * normal
        own = np.isin(before.vertex_piece, [0, 1])
        np.testing.assert_allclose(after.positions[own], expected[own], atol=2e-6)
        saved = store.load(root)
        for p in saved.pieces[:2]:
            old = shape_object.placed_positions(root, g, g.piece(p.id), list(g.piece(p.id).points.values()))
            expected = old - 2 * ((old - origin) @ normal)[:, None] * normal
            np.testing.assert_allclose(shape_object.placed_positions(root, saved, p, list(p.points.values())), expected, atol=2e-6)

    def test_flip_transfers_cloth_after_dissolving_a_collinear_boundary_vertex(self):
        g = d.new_garment('Hand edited panel')
        g.particle_distance = 1
        p = editing.add_polygon(g, 'Panel', [(0, 0), (.4, 0), (.4, .3), (.4, .6), (0, .6), (0, .3)])
        p.placement = d.Placement()
        root = self.save(g)
        obj = shape_object.sync(root, g)
        shape = shape_object.read(obj)
        positions = shape.positions.copy()
        positions[:, 2] += .1 * shape.rest[:, 0]
        shape_object.move(obj, positions)
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            middle = max((v for v in bm.verts if len([e for e in v.link_edges if e.is_boundary]) == 2 and
                          np.linalg.norm(np.cross(*(e.other_vert(v).co-v.co for e in v.link_edges if e.is_boundary))) < 1e-8),
                         key=lambda v: v.index)
            bmesh.ops.dissolve_verts(bm, verts=[middle])
            bm.to_mesh(obj.data)
        finally:
            bm.free()
        self.assertEqual(len(obj.data.vertices), len(shape.rest)-1)
        state.selection.add(p.id)
        self.assertEqual(self.op('flip'), {'FINISHED'})
        after = shape_object.read(shape_object.find(root))
        np.testing.assert_allclose(after.positions[:, :2], after.rest, atol=2e-7)
        np.testing.assert_allclose(after.positions[:, 2], -.1 * after.rest[:, 0], atol=2e-7)
        d.validate(store.load(root))

    def test_sewn_flip_rebinds_body_tacks_and_follows_later_poses(self):
        g = self.panels()
        a, b, other = g.pieces
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(a.outline[0].id)], [d.Span(b.outline[0].id)]))
        root = self.save(g)
        root.location, root.rotation_euler, root.scale = (1, -2, .5), (.2, -.3, .4), (1.2, 1.2, 1.2)
        bpy.ops.mesh.primitive_cube_add(size=1)
        body = bpy.context.object
        for vertex in body.data.vertices:
            vertex.co.x += 2
        body.shape_key_add(name='Basis')
        posed = body.shape_key_add(name='Posed')
        for vertex in posed.data:
            vertex.co.x += .4
        posed.value = 1
        body.location, body.rotation_euler, body.scale = (1, -2, .5), (.1, .2, .3), (1.2, .8, 1.1)
        bpy.context.scene.designblender.body = body
        bpy.context.view_layer.update()
        fingerprint, points, triangles = tack_body.surface(bpy.context, body)
        world = np.array(body.matrix_world)
        origin = world[:3, :3] @ (2.4, 0, 0) + world[:3, 3]
        normal = np.linalg.inv(world).T[:3, 0]
        normal /= np.linalg.norm(normal)
        face = triangles[np.argmax((points[triangles].mean(axis=1) - origin) @ normal)]
        target = points[face].mean(axis=0)
        anchor = tack_body.make(root, fingerprint, face, (1/3, 1/3, 1/3), target)
        held = [tacks.add(g, p.id, (.05, .02), body=anchor, length=.01, side='back').id
                for p in (a, b, other)]
        store.save(root, g)
        obj = shape_object.sync(root, g)
        before_shape = shape_object.read(obj).positions.copy()
        state.selection.update((a.id, b.id))
        for vertical in (False, True):
            self.assertEqual(self.op('flip', vertical=vertical), {'FINISHED'})
            saved = store.load(root)
            expected = target - 2 * np.dot(target - origin, normal) * normal
            places, _, warnings = tack_body.resolve(bpy.context, root, saved, body)
            self.assertEqual(warnings, [])
            for tid in held[:2]:
                np.testing.assert_allclose(places[tid], expected, atol=2e-7)
                tack = tacks.find(saved, tid)
                np.testing.assert_allclose(np.array(root.matrix_world) @ np.r_[tack.body.position, 1], np.r_[expected, 1], atol=2e-7)
                self.assertEqual((tack.length, tack.side), (.01, 'back'))
            self.assertEqual(tacks.find(saved, held[2]), tacks.find(g, held[2]))
            # New barycentric coordinates, rather than only a moved fallback position.
            body.location.y += .03
            bpy.context.view_layer.update()
            moved, _, _ = tack_body.resolve(bpy.context, root, saved, body)
            np.testing.assert_allclose(moved[held[0]], expected + (0, .03, 0), atol=2e-7)
            body.location.y -= .03
            bpy.context.view_layer.update()
            self.assertEqual(self.op('flip', vertical=vertical), {'FINISHED'})
            restored = store.load(root)
            places, _, _ = tack_body.resolve(bpy.context, root, restored, body)
            np.testing.assert_allclose(places[held[0]], target, atol=2e-7)
            np.testing.assert_allclose(shape_object.read(shape_object.find(root)).positions, before_shape, atol=2e-6)

    def test_single_and_symmetric_flip_carry_body_tacks_with_or_without_placement(self):
        bpy.ops.mesh.primitive_cube_add(size=1)
        body = bpy.context.object
        bpy.context.scene.designblender.body = body
        bpy.context.view_layer.update()
        for symmetric, placed in ((False, True), (False, False), (True, True), (True, False)):
            with self.subTest(symmetric=symmetric, placed=placed):
                g = self.panels()
                g.pieces = g.pieces[:1]
                p = g.pieces[0]
                if symmetric:
                    symmetry.make_symmetric(g, p.id)
                root = self.save(g)
                fingerprint, points, triangles = tack_body.surface(bpy.context, body)
                face = triangles[np.argmax(points[triangles].mean(axis=1)[:, 2])]
                target = points[face].mean(axis=0)
                anchor = tack_body.make(root, fingerprint, face, (1/3, 1/3, 1/3), target)
                tack = tacks.add(g, p.id, (target[0], .02), body=anchor)
                store.save(root, g)
                obj = shape_object.sync(root, g)
                center = shape_object.read(obj).positions.mean(axis=0)[0] if not placed and not symmetric else 0
                if not placed:
                    p.placement = None
                    store.save(root, g)
                state.selection.clear()
                state.selection.add(p.id)
                self.assertEqual(self.op('flip'), {'FINISHED'})
                places, _, warnings = tack_body.resolve(bpy.context, root, store.load(root), body)
                self.assertEqual(warnings, [])
                expected = target.copy()
                expected[0] = 2 * center - expected[0]
                np.testing.assert_allclose(places[tack.id], expected, atol=2e-7)

    def test_body_tack_flip_refuses_missing_mismatched_or_unreachable_body_without_changes(self):
        g = self.panels()
        p = g.pieces[0]
        tacks.add(g, p.id, (.05, .02), body=d.BodyPoint('missing', (0, 1, 2), (1, 0, 0), (.1, 0, 0)))
        root = self.save(g)
        obj = shape_object.sync(root, g)
        state.selection.add(p.id)

        def refused():
            before, positions = root[store.PROPERTY], shape_object.read(obj).positions.copy()
            self.assertEqual(self.op('flip'), {'CANCELLED'})
            self.assertEqual(root[store.PROPERTY], before)
            np.testing.assert_array_equal(shape_object.read(obj).positions, positions)

        refused()
        bpy.ops.mesh.primitive_cube_add(size=1, location=(3, 0, .5))
        body = bpy.context.object
        bpy.context.scene.designblender.body = body
        bpy.context.view_layer.update()
        refused()  # A different mesh must not silently replace the body end.
        fingerprint, points, triangles = tack_body.surface(bpy.context, body)
        face = triangles[0]
        g.tacks[0].body = tack_body.make(root, fingerprint, face, (1/3, 1/3, 1/3), points[face].mean(axis=0))
        store.save(root, g)
        refused()  # Reflecting this lone panel puts its target far from the body.

    def test_sewn_flip_refuses_a_small_surface_miss_without_changing_cloth_or_tacks(self):
        # The right wall slopes; its reflection misses the flat left wall by 4 cm.
        vertices = [(x if x < 0 else x + .8 * y, y, z)
                    for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        mesh = bpy.data.meshes.new('Slanted body')
        mesh.from_pydata(vertices, [], faces)
        body = bpy.data.objects.new('Slanted body', mesh)
        bpy.context.collection.objects.link(body)
        bpy.context.scene.designblender.body = body
        g = self.panels()
        a, b = g.pieces[:2]
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(a.outline[0].id)], [d.Span(b.outline[0].id)]))
        root = self.save(g)
        obj = shape_object.sync(root, g)
        state.selection.update((a.id, b.id))
        for scale in (.001, 1, 100):
            body.scale = (scale,) * 3
            bpy.context.view_layer.update()
            fingerprint, points, triangles = tack_body.surface(bpy.context, body)
            # Right wall, at y = .45 and z = 0.
            face = next(tri for tri in triangles if set(tri) == {4, 6, 7})
            weights = tuple({4: .05, 6: .45, 7: .5}[int(v)] for v in face)
            anchor = tack_body.make(root, fingerprint, face, weights, np.array(weights) @ points[face])
            g.tacks.clear()
            a.tack_points.clear()
            tacks.add(g, a.id, (.05, .02), body=anchor)
            store.save(root, g)
            before, positions = root[store.PROPERTY], shape_object.read(obj).positions.copy()
            for vertical in (False, True):
                with self.subTest(scale=scale, vertical=vertical):
                    self.assertEqual(self.op('flip', vertical=vertical), {'CANCELLED'})
                    self.assertEqual(root[store.PROPERTY], before)
                    np.testing.assert_array_equal(shape_object.read(obj).positions, positions)

    def test_stationary_flipped_body_tack_keeps_its_touching_component_in_a_later_pose(self):
        vertices = [(x, y, z) for x in (-1., 0.) for y in (-.5, .5) for z in (-.5, .5)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        vertices += [(x, y, z) for x in (0., 1.) for y in (-.5, .5) for z in (-.5, .5)]
        faces += [tuple(v + 8 for v in face) for face in faces.copy()]
        mesh = bpy.data.meshes.new('Touching body parts')
        mesh.from_pydata(vertices, [], faces)
        body = bpy.data.objects.new('Touching body parts', mesh)
        bpy.context.collection.objects.link(body)
        bpy.context.scene.designblender.body = body
        bpy.context.view_layer.update()
        g = d.new_garment('Stationary tack')
        p = editing.add_rectangle(g, 'Front', (-.2, -.2), (.2, .2))
        symmetry.make_symmetric(g, p.id)
        p = g.piece(p.id)
        p.placement = d.Placement()
        root = self.save(g)
        fingerprint, points, triangles = tack_body.surface(bpy.context, body)
        face = next(tri for tri in triangles if set(tri) == {8, 9, 11})
        weights = tuple({8: .3, 9: .1, 11: .6}[int(v)] for v in face)
        target = np.array(weights) @ points[face]
        anchor = tack_body.make(root, fingerprint, face, weights, target)
        tid = tacks.add(g, p.id, (0., .02), body=anchor).id
        store.save(root, g)
        shape_object.sync(root, g)
        state.selection.add(p.id)
        for vertical in (False, True):
            self.assertEqual(self.op('flip', vertical=vertical), {'FINISHED'})
            saved = store.load(root)
            kept = tacks.find(saved, tid).body
            self.assertEqual(kept.vertices, anchor.vertices)
            np.testing.assert_allclose(kept.weights, anchor.weights, atol=1e-15)
            places, _, warnings = tack_body.resolve(bpy.context, root, saved, body)
            self.assertEqual(warnings, [])
            np.testing.assert_allclose(places[tid], target, atol=1e-15)
        body.shape_key_add(name='Basis')
        key = body.shape_key_add(name='Separate second part')
        for vertex in key.data[8:]:
            vertex.co.x += .2
        key.value = 1
        bpy.context.view_layer.update()
        places, _, _ = tack_body.resolve(bpy.context, root, store.load(root), body)
        np.testing.assert_allclose(places[tid], target + (.2, 0, 0), atol=1e-8)

    def test_linked_pair_flips_once_and_keeps_placements(self):
        g = self.panels()
        g.pieces = g.pieces[:1]
        right = mirroring.mirror_copy(g, [g.pieces[0].id])[0]
        right.placement = d.Placement(location=(.6, 0, 0))
        root = self.save(g)
        state.selection.update(p.id for p in g.pieces)
        self.assertEqual(self.op('flip', vertical=True), {'FINISHED'})
        after = store.load(root)
        self.assertEqual([p.placement for p in after.pieces], [p.placement for p in g.pieces])
        d.validate(after)

    def test_flip_carries_a_drape_and_pin_targets_and_twice_restores_them(self):
        for placed in (True, False):
            with self.subTest(placed=placed):
                g = self.panels()
                g.pieces = g.pieces[:1]
                p = g.pieces[0]
                p.pins.append(d.Pin(g.new_id('pin'), (.05, .02), target=(.05, .02, .08)))
                root = self.save(g)
                root.location, root.rotation_euler, root.scale = (1, -2, .5), (.2, -.3, .4), (1.2, 1.2, 1.2)
                obj = shape_object.sync(root, g)
                source = shape_object.read(obj)
                positions = source.positions.copy()
                positions[:, 2] += .03 * np.sin(source.rest[:, 0] * 10) + .01 * np.cos(source.rest[:, 1] * 9)
                shape_object.move(obj, positions)
                positions = shape_object.read(obj).positions.astype(float)
                if not placed:
                    p.placement = None
                    store.save(root, g)
                state.selection.clear()
                state.selection.add(p.id)
                self.assertEqual(self.op('flip'), {'FINISHED'})
                shape = shape_object.read(shape_object.find(root))
                self.assertEqual(shape.pieces, [p.id])
                self.assertGreater(np.ptp(shape.positions[:, 2]), .01)
                at = np.array(root.matrix_world)[:3, 3] if placed else positions.mean(axis=0)
                across = np.array(root.matrix_world)[:3, 0] if placed else np.array([1., 0., 0.])
                across /= np.linalg.norm(across)
                expected = positions - 2 * ((positions - at) @ across)[:, None] * across
                for i in (0, 1, 2, 3):
                    point = source.rest[i] * (-1, 1)
                    j = np.argmin(np.linalg.norm(shape.rest - point, axis=1))
                    np.testing.assert_allclose(shape.rest[j], point, atol=2e-7)
                    np.testing.assert_allclose(shape.positions[j], expected[i], atol=2e-6)
                target = store.load(root).pieces[0].pins[0].target
                self.assertNotEqual(target, p.pins[0].target)
                self.assertEqual(self.op('flip'), {'FINISHED'})
                shape = shape_object.read(shape_object.find(root))
                np.testing.assert_allclose(shape.rest, source.rest, atol=2e-7)
                np.testing.assert_allclose(shape.positions, positions, atol=2e-6)
                np.testing.assert_allclose(store.load(root).pieces[0].pins[0].target, p.pins[0].target, atol=5e-7)

    def test_symmetric_flip_keeps_an_uneven_drape_and_its_sewn_side_in_place(self):
        g = self.panels()
        p, q = g.pieces[:2]
        symmetry.make_symmetric(g, p.id)
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(p.outline[3].id, .2, .8)], [d.Span(q.outline[1].id, .2, .8)]))
        p.pins.append(d.Pin(g.new_id('pin'), (.05, 0), target=(.05, 0, 0)))
        root = self.save(g)
        obj = shape_object.sync(root, g)
        original = shape_object.read(obj)
        positions = original.positions.copy()
        positions[:, 2] += positions[:, 0] * .15
        shape_object.move(obj, positions)
        state.selection.add(p.id)
        self.assertEqual(self.op('flip'), {'FINISHED'})
        after = shape_object.read(shape_object.find(root))
        np.testing.assert_array_equal(after.rest, original.rest)
        np.testing.assert_allclose(after.positions, positions, atol=2e-7)
        target = store.load(root).pieces[0].pins[0].target
        np.testing.assert_allclose(target, (-.05, 0, -.015), atol=2e-7)

    def test_round_drag_limit_covers_every_size_without_changing_the_saved_document(self):
        g = self.panels()
        sizes.from_percent(g, {'Small': 80, 'Large': 120})
        root = self.save(g)
        p = g.pieces[0]
        # The plain tool mixin can be tested without constructing a Blender RNA operator.
        class Round:
            change = draft_tools.DESIGNBLENDER_OT_round_corner.change
            typed_length = lambda self, context: 2.
        tool = Round()
        tool.typed, tool.corners, tool.limit = '200', [p.outline[0].start], draft_edits.largest_radius(g, [p.outline[0].start])
        before = root[store.PROPERTY]
        label = tool.change(g, bpy.context)
        self.assertIn('limited', label)
        self.assertEqual(root[store.PROPERTY], before)
        for size in g.sizes:
            d.validate(sizes.at_size(g, size.name))


class StarterDraftingTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def simulate(self, root, g):
        d.validate(g)
        mesh, positions, _ = shape_object.starting_shape(root, g)
        for finding in checks.run_all(g, mesh, positions):
            if finding.kind != 'open_seam':
                self.assertEqual(finding.count, 0, (g.name, g.current_size, finding.kind))
        data, _ = solver.cloth_input(g, mesh, positions, pin_matrix=np.eye(4))
        sim = solver.backend().start(data, [], 0, None)
        try:
            for _ in range(30):
                sim.step(1 / 60)
            result = sim.positions()
        finally:
            sim.close()
        self.assertTrue(np.isfinite(result).all())
        self.assertLess(np.max(np.linalg.norm(result - positions, axis=1)), 1.)
        self.assertEqual(checks.check_cloth_crossings(result, mesh.triangles, mesh.chains).count, 0)

    def test_real_starters_before_and_after_every_edit_in_three_sizes(self):
        for kind in ('tshirt', 'trousers', 'skirt'):
            with self.subTest(kind=kind):
                g = starters.draft(kind)
                sizes.rename(g, g.base_size, 'M')
                sizes.from_percent(g, {'S': 98, 'L': 102})
                root = store.create(bpy.context, g)
                bpy.context.scene.designblender.garment = root
                for size in g.sizes:
                    self.simulate(root, sizes.at_size(g, size.name))
                for index in range(len(g.pieces)):
                    p = g.pieces[index]
                    corners = [e.start for i, e in enumerate(p.outline)
                               if curves.tangent(editing.edge_curve(p, p.outline[i - 1]), 1) @
                               curves.tangent(editing.edge_curve(p, e), 0) < .9]
                    corner = min(corners, key=lambda pid: p.points[pid][1])
                    draft_edits.round_corners(g, [corner], .01)
                    draft_edits.divide_edges(g, [g.pieces[index].outline[0].id], 3)
                p = g.pieces[0]
                # A free line inside a real panel, continued to a second line and trimmed back.
                mesh = meshing.build(g, cdt)
                candidates = mesh.rest[mesh.triangles[mesh.triangle_piece == 0]].mean(axis=1)
                paths = [lines._path(p, p.outline)] + [lines._path(p, line.edges) for line in p.lines]
                room = np.min([polylines.distance_to_segments(candidates, path[:-1], path[1:]) for path in paths], axis=0)
                if p.symmetry is not None:
                    room = np.minimum(room, abs(candidates[:, 0]))
                center = editing.to_table(p, candidates[np.argmax(room)])
                wall = lines.add_line(g, p.id, [center + (.02, -.03), center + (.02, .03)])
                post = lines.add_line(g, p.id, [center + (-.02, 0), center])
                draft_edits.extend_line(g, post)
                draft_edits.trim_line(g, wall)
                plan = draft_edits.flip_plan(g, [p.id for p in g.pieces])
                draft_edits.flip_pieces(g, plan.pieces)
                for piece in g.pieces:
                    if piece.id in plan.together:
                        draft_tools._mirror_placement(g, piece, root, np.zeros(3), np.array([1., 0., 0.]))
                draft_edits.align_pieces(g, [p.id for p in g.pieces], 'bottom')
                if len(g.pieces) >= 3:
                    draft_edits.distribute_pieces(g, [p.id for p in g.pieces], 0)
                for size in g.sizes:
                    self.simulate(root, sizes.at_size(g, size.name))


if __name__ == '__main__':
    unittest.main()
