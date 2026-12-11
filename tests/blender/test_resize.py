# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix

import designblender
from designblender import solver
from designblender.blender import check_tools, drape_record, fabric_look, finished_mesh, placement_tools, shape_object, simulate, state, store, sansar_export
from designblender.blender.delaunay import cdt
from designblender.core import document as doc, editing, meshing, mirroring, placement
from resize_samples import FACTORS, garment
from designblender.export import sansar_glb
from samples import add_rectangle


class ResizeMeshTest(unittest.TestCase):
    def assertMeshScaled(self, before, after, factor):
        self.assertEqual(before.pieces, after.pieces)
        for field in ('triangles', 'vertex_piece', 'triangle_piece'):
            np.testing.assert_array_equal(getattr(after, field), getattr(before, field))
        np.testing.assert_allclose(after.rest, before.rest * factor, rtol=1e-12, atol=1e-13)
        for a, b in zip(before.chains, after.chains):
            self.assertEqual(a.seam, b.seam)
            np.testing.assert_array_equal(a.a, b.a)
            np.testing.assert_array_equal(a.b, b.b)
        for edge, vertices in before.edge_vertices.items():
            np.testing.assert_array_equal(after.edge_vertices[edge], vertices)

    def test_complex_mesh_keeps_order_at_every_size_and_inverse(self):
        original = garment()
        before = meshing.build(original, cdt)
        for factor in FACTORS:
            with self.subTest(factor=factor):
                g = copy.deepcopy(original)
                editing.scale_garment(g, factor)
                self.assertMeshScaled(before, meshing.build(g, cdt), factor)
        editing.scale_garment(original, .97)
        editing.scale_garment(original, 1 / .97)
        self.assertMeshScaled(before, meshing.build(original, cdt), 1)

    def test_half_segment_and_merge_thresholds(self):
        g = doc.new_garment('Half')
        a = add_rectangle(g, 'Half', .105, .125)
        # Cuts just above and below the merge distance must keep the same fate.
        b = add_rectangle(g, 'Other', .105, .125)
        g.seams.extend(doc.Seam(g.new_id('seam'), [doc.Span(a.outline[1].id, f, .9)],
                                [doc.Span(b.outline[1].id, f, .9)]) for f in (0, .00004, .00008, .00016))
        before = meshing.build(g, cdt)
        for factor in FACTORS:
            scaled = copy.deepcopy(g)
            editing.scale_garment(scaled, factor)
            self.assertMeshScaled(before, meshing.build(scaled, cdt), factor)


class ResizeBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g = doc.new_garment('Sized')
        self.g.particle_distance = .02
        self.piece = editing.add_rectangle(self.g, 'Panel', (-.1, -.15), (.1, .15))
        self.piece.placement = doc.Placement(location=(.2, .1, .8), rotation=tuple(Euler((.6, .2, .3)).to_quaternion()))
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        bpy.context.scene.designblender.body = None
        state.selection.clear()
        state.selection.add(self.piece.id)

    def shape(self):
        return shape_object.read(shape_object.find(self.root))

    def test_refused_simulation_does_not_apply_the_object_size(self):
        obj = shape_object.sync(self.root, self.g)
        self.root.scale = (.3,) * 3
        bpy.context.view_layer.update()
        text, data = self.root[store.PROPERTY], obj.data
        bpy.context.scene.designblender_simulation.gravity = True
        with self.assertRaisesRegex(solver.SolverError, 'Choose a body'):
            simulate.DESIGNBLENDER_OT_simulate._start(SimpleNamespace(), bpy.context)
        self.assertEqual(self.root[store.PROPERTY], text)
        self.assertIs(obj.data, data)
        np.testing.assert_allclose(self.root.scale, .3)

    def test_simulate_applies_object_size_and_refuses_invalid_sizes_without_changes(self):
        obj = shape_object.sync(self.root, self.g)
        original = self.root[store.PROPERTY]
        bpy.context.scene.designblender_simulation.gravity = False
        for scale in ((.3, .4, .3), (-.3,) * 3, (0,) * 3):
            self.root.scale = scale
            bpy.context.view_layer.update()
            data = obj.data
            with self.assertRaises(placement.PlacementError):
                simulate.DESIGNBLENDER_OT_simulate._start(SimpleNamespace(), bpy.context)
            self.assertEqual(self.root[store.PROPERTY], original)
            self.assertIs(obj.data, data)
        self.root.scale = (.3,) * 3
        bpy.context.view_layer.update()
        before = self.shape()
        operator = SimpleNamespace(report=lambda *args: None)
        try:
            simulate.DESIGNBLENDER_OT_simulate._start(operator, bpy.context)
            np.testing.assert_allclose(self.root.scale, 1)
            np.testing.assert_allclose(self.shape().rest, before.rest * .3, atol=1e-8)
            np.testing.assert_allclose(operator.data.positions, before.positions, atol=2e-7)
            self.assertAlmostEqual(operator.size, .3)
        finally:
            simulate._stop()

    def test_hidden_shape_export_uses_current_transform(self):
        shape_object.sync(self.root, self.g)
        finished_mesh.create(self.root, self.g)
        self.root.location = (2, -3, 1)
        bpy.context.view_layer.update()
        before = self.shape().positions
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'moved.glb')
            sansar_export.export(bpy.context, self.root, str(path), facing='+Y')
            _, payload = sansar_glb.verify_garment_glb(path.read_bytes())
            np.testing.assert_allclose(payload.arranged, before, atol=3e-7)
            self.root.scale = (0,) * 3
            bpy.context.view_layer.update()
            with self.assertRaisesRegex(sansar_export.ExportError, 'zero scale'):
                sansar_export.export(bpy.context, self.root, str(path))

    def test_applying_unit_size_keeps_exact_shape_and_transform(self):
        self.root.rotation_euler = (.2, .3, .4)
        obj = shape_object.sync(self.root, self.g)
        before, data = self.shape(), obj.data
        inverse = obj.matrix_parent_inverse.copy()
        text = self.root[store.PROPERTY]
        shape_object.apply_size(self.root)
        self.assertIs(obj.data, data)
        self.assertEqual(obj.matrix_parent_inverse, inverse)
        self.assertEqual(self.root[store.PROPERTY], text)
        np.testing.assert_array_equal(self.shape().positions, before.positions)

    def test_apply_preserves_drape_materials_record_children_and_finished_mesh(self):
        for factor in (.3, 3):
            with self.subTest(factor=factor):
                shape_object.sync(self.root, self.g, [self.piece.id])
                obj = shape_object.find(self.root)
                shape = self.shape()
                shape.positions[:, 2] += .08 * np.sin(shape.rest[:, 0] * 15)
                shape_object.move(obj, shape.positions)
                drape_record.restore(obj.data, {'kind': 'custom', 'clearance': .003, 'settled': True})
                record = drape_record.read(obj.data)
                finished, _ = finished_mesh.create(self.root, self.g)
                child = bpy.data.objects.new('Child', None)
                bpy.context.collection.objects.link(child)
                child.parent = self.root
                child.location = (1, 2, 3)
                self.root.location = (1, -2, .4)
                self.root.rotation_euler = (.2, .3, .7)
                self.root.scale = (factor,) * 3
                bpy.context.view_layer.update()
                before = self.shape()
                child_world = np.array(child.matrix_world)
                finished_world = np.array(finished.matrix_world)
                finished_local = np.array([v.co[:] for v in finished.data.vertices])
                thickness = finished.modifiers[-1].thickness
                materials = list(obj.data.materials)
                fabric_look.set_width(materials[0], .073)
                repeat = fabric_look.width(materials[0])
                self.assertEqual(bpy.ops.designblender.apply_size(), {'FINISHED'})
                np.testing.assert_allclose(self.root.scale, 1)
                np.testing.assert_allclose(self.shape().positions, before.positions, atol=5e-7)
                np.testing.assert_allclose(self.shape().rest, before.rest * factor, atol=3e-8)
                np.testing.assert_array_equal(self.shape().triangles, before.triangles)
                np.testing.assert_allclose(child.matrix_world, child_world, atol=3e-7)
                np.testing.assert_allclose(finished.matrix_world, finished_world, atol=3e-7)
                np.testing.assert_array_equal([v.co[:] for v in finished.data.vertices], finished_local)
                self.assertEqual(finished.modifiers[-1].thickness, thickness)
                self.assertTrue(finished_mesh.stale(self.root))
                self.assertEqual(drape_record.read(obj.data), record)
                self.assertEqual(list(obj.data.materials), materials)
                self.assertEqual(fabric_look.width(materials[0]), repeat)
                self.assertEqual(store.load(self.root).fabrics, self.g.fabrics)
                # Sync must keep the drape and its exact rest correspondence.
                shape_object.sync(self.root, store.load(self.root))
                np.testing.assert_allclose(self.shape().positions, before.positions, atol=5e-7)
                self.assertEqual(drape_record.read(obj.data), record)
                self.g = store.load(self.root)

    def test_finished_mesh_regeneration_has_physical_thickness_after_apply(self):
        obj = shape_object.sync(self.root, self.g)
        self.root.designblender_finish.density = 0
        finished, _ = finished_mesh.create(self.root, self.g)
        self.root.scale = (.3,) * 3
        bpy.context.view_layer.update()
        shape_object.apply_size(self.root)
        finished, _ = finished_mesh.create(self.root, store.load(self.root))
        bpy.context.view_layer.update()
        evaluated = finished.evaluated_get(bpy.context.evaluated_depsgraph_get())
        data = evaluated.to_mesh()
        try:
            p = np.array([v.co[:] for v in data.vertices])
            n = len(finished.data.vertices)
            linear = np.array(finished.matrix_world)[:3, :3]
            thickness = np.linalg.norm((p[n:] - p[:n]) @ linear.T, axis=1)
            np.testing.assert_allclose(thickness, self.g.fabrics[0].thickness, rtol=0, atol=2e-7)
        finally:
            evaluated.to_mesh_clear()

    def test_hidden_cloth_follows_the_garment_and_its_size(self):
        g = doc.new_garment('Hidden')
        piece = add_rectangle(g, 'Panel', .2, .3)
        piece.placement = doc.Placement(location=(0, 0, 1))
        root = store.create(bpy.context, g)
        cloth = shape_object.sync(root, g)
        before = shape_object.read(cloth).positions
        finished_mesh.create(root, g)
        finished_mesh.show(root, True)
        self.assertTrue(cloth.hide_viewport)
        # Blender does not update the world matrix of the hidden cloth.
        root.matrix_world = Matrix.LocRotScale((1, 2, 3), Euler((.2, .3, .4)), (.3, .3, .3))
        bpy.context.view_layer.update()
        world = np.array(root.matrix_world)
        expected = before @ world[:3, :3].T + world[:3, 3]
        np.testing.assert_allclose(shape_object.starting_shape(root, g)[1], expected, atol=1e-6)
        shape_object.apply_size(root)
        mesh, positions, _ = shape_object.starting_shape(root, store.load(root))
        np.testing.assert_allclose(positions, expected, atol=1e-6)
        sides = mesh.triangles[:, :2]
        np.testing.assert_allclose(np.linalg.norm(np.diff(positions[sides], axis=1), axis=2),
                                   np.linalg.norm(np.diff(mesh.rest[sides], axis=1), axis=2), atol=1e-6)

    def test_apply_keeps_hand_edited_topology(self):
        obj = shape_object.sync(self.root, self.g)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        edge = next(e for e in bm.edges if len(e.link_faces) == 2)
        bmesh.ops.dissolve_edges(bm, edges=[edge], use_verts=False, use_face_split=False)
        bm.to_mesh(obj.data)
        bm.free()
        faces = [tuple(p.vertices) for p in obj.data.polygons]
        self.root.scale = (.3,) * 3
        bpy.context.view_layer.update()
        before = self.shape().positions
        shape_object.apply_size(self.root)
        shape_object.sync(self.root, store.load(self.root))
        self.assertEqual([tuple(p.vertices) for p in obj.data.polygons], faces)
        np.testing.assert_allclose(self.shape().positions, before, atol=1e-7)

    def test_invalid_sizes_and_scaled_or_sheared_parents_are_atomic(self):
        shape_object.sync(self.root, self.g)
        text = self.root[store.PROPERTY]
        for values in ((0, 0, 0), (-1, -1, 1), (-1, -1, -1), (1, 2, 1)):
            self.root.scale = values
            bpy.context.view_layer.update()
            data = shape_object.find(self.root).data
            with self.assertRaises(placement.PlacementError):
                shape_object.apply_size(self.root)
            self.assertEqual(self.root[store.PROPERTY], text)
            self.assertIs(shape_object.find(self.root).data, data)
        self.root.scale = (.3,) * 3
        parent = bpy.data.objects.new('Parent', None)
        bpy.context.collection.objects.link(parent)
        self.root.parent = parent
        for matrix in (Matrix.Scale(2, 4), Matrix(((1, .2, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))):
            parent.matrix_world = matrix
            bpy.context.view_layer.update()
            with self.assertRaisesRegex(placement.PlacementError, 'parent'):
                shape_object.apply_size(self.root)
            self.assertEqual(self.root[store.PROPERTY], text)
        parent.matrix_world = Matrix.Translation((2, 3, 4)) @ Matrix.Rotation(.4, 4, 'Y')
        self.root.scale = (.3, .30000001, .3)
        bpy.context.view_layer.update()
        before = self.shape().positions
        shape_object.apply_size(self.root)
        np.testing.assert_allclose(self.shape().positions, before, atol=5e-7)

    def test_zero_scale_reports_for_placement_sync_simulation_and_checks(self):
        shape_object.sync(self.root, self.g)
        self.root.scale = (0, 0, 0)
        bpy.context.view_layer.update()
        text = self.root[store.PROPERTY]
        for action in (lambda: shape_object.sync(self.root, self.g),
                       lambda: shape_object.starting_shape(self.root, self.g),
                       lambda: shape_object.move(shape_object.find(self.root), np.zeros_like(self.shape().positions))):
            with self.assertRaisesRegex(placement.PlacementError, 'zero.*Scale'):
                action()
        bpy.context.scene.designblender_simulation.gravity = False
        for action in (bpy.ops.designblender.reset_placement, bpy.ops.designblender.apply_size,
                       bpy.ops.designblender.check_garment, bpy.ops.designblender.place_free):
            with self.assertRaisesRegex(RuntimeError, 'zero.*Scale'):
                action()
        with self.assertRaisesRegex(placement.PlacementError, 'zero.*Scale'):
            simulate.DESIGNBLENDER_OT_simulate._start(None, bpy.context)
        self.assertEqual(self.root[store.PROPERTY], text)

    def test_moved_parented_free_fields_reset_mirror_and_new_pieces(self):
        parent = bpy.data.objects.new('Rig', None)
        bpy.context.collection.objects.link(parent)
        parent.matrix_world = Matrix.Translation((2, -1, .4)) @ Matrix.Rotation(.7, 4, 'Z')
        self.root.parent = parent
        self.root.rotation_euler = (.2, -.5, .3)
        self.root.location = (-.3, .2, 1)
        bpy.context.view_layer.update()
        obj = shape_object.sync(self.root, self.g)
        self.assertPlacement(self.g, self.piece, self.shape())
        original = self.shape().positions
        shape_object.move(obj, original + (.1, .2, .3))
        self.root.location.x += 1
        bpy.context.view_layer.update()
        draped = self.shape().positions
        shape_object.sync(self.root, self.g)
        np.testing.assert_allclose(self.shape().positions, draped, atol=3e-7)
        settings = bpy.context.scene.designblender_placement
        settings.location = (.4, .2, .9)
        settings.rotation = (.3, .6, .7)
        current = store.load(self.root)
        np.testing.assert_allclose(current.pieces[0].placement.location, settings.location)
        self.assertPlacement(current, current.pieces[0], self.shape())
        saved = self.shape().positions
        shape_object.move(obj, saved + (.2, .1, -.4))
        bpy.ops.designblender.reset_placement()
        np.testing.assert_allclose(self.shape().positions, saved, atol=3e-7)
        copies = editing.duplicate_pieces(current, [self.piece.id], (.3, 0))
        self.assertIsNone(copies[0].placement)
        copies[0].placement = doc.Placement(location=(.1, 0, .7))
        shape_object.sync(self.root, current)
        self.assertPlacement(current, copies[0], self.shape())
        # Body mirror plane is in world space, even under a turned garment.
        current.pieces.remove(copies[0])
        partner = mirroring.mirror_copy(current, [self.piece.id])[0]
        placement_tools.mirror_placement(current, current.pieces[0], np.zeros(3), np.array((1, 0, 0)), self.root)
        left = shape_object.placed_positions(self.root, current, current.pieces[0], np.array([[0, 0]]))[0]
        right = shape_object.placed_positions(self.root, current, partner, np.array([[0, 0]]))[0]
        np.testing.assert_allclose(right, left * (-1, 1, 1), atol=1e-7)

    def test_body_check_uses_moved_free_placement(self):
        self.root.location = (3, -4, 2)
        self.root.rotation_euler = (.4, -.3, .8)
        bpy.context.view_layer.update()
        center = shape_object.placed_positions(self.root, self.g, self.piece, np.zeros((1, 2)))[0]
        bpy.ops.mesh.primitive_cube_add(size=1, location=center)
        bpy.context.scene.designblender.body = bpy.context.object
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        inside = next(f for f in check_tools._findings if f.kind == 'body_penetration')
        self.assertGreater(inside.count, 0)

    def assertPlacement(self, g, piece, shape):
        own = shape.vertex_piece == shape.pieces.index(piece.id)
        expected = shape_object.placed_positions(self.root, g, piece, shape.rest[own])
        np.testing.assert_allclose(shape.positions[own], expected, atol=4e-7)

    def test_guides_stay_at_body_and_detach_in_garment_frame(self):
        guide = doc.Guide(self.g.new_id('guide'), 'Form', (2, 1, -3), (1, 0, 0, 0), 2, .3, .3)
        self.g.guides.append(guide)
        self.piece.placement = doc.Placement(guide=guide.id, around=.4, height=.9, wrap=0)
        store.save(self.root, self.g)
        self.root.location = (4, -2, 1)
        self.root.rotation_euler = (.4, .7, -.2)
        bpy.context.view_layer.update()
        shape_object.sync(self.root, self.g)
        before = self.shape()
        np.testing.assert_allclose(before.positions, placement.positions(self.g, self.piece, before.rest), atol=3e-7)
        bpy.context.scene.designblender_placement.guide = 'NONE'
        np.testing.assert_allclose(self.shape().positions, before.positions, atol=4e-7)

    def test_unapplied_size_uses_old_simulation_metric_and_exports_old_pattern(self):
        shape_object.sync(self.root, self.g)
        original = self.shape()
        mesh = meshing.build(self.g, cdt)
        expected_lengths = np.sort(np.linalg.norm(np.roll(mesh.rest[mesh.triangles], -1, axis=1)
                                                  - mesh.rest[mesh.triangles], axis=2).ravel())
        with tempfile.TemporaryDirectory() as folder:
            for factor in (.3, 3):
                self.root.scale = (factor,) * 3
                bpy.context.view_layer.update()
                _, positions, _ = shape_object.starting_shape(self.root, self.g)
                np.testing.assert_allclose(positions, original.positions * factor, atol=2e-7)
                data, _ = solver.cloth_input(self.g, mesh, positions)
                metric_lengths = np.sort(np.linalg.norm(np.roll(data.metric, -1, axis=1) - data.metric, axis=2).ravel())
                np.testing.assert_allclose(metric_lengths, expected_lengths, atol=1e-12)
                path = Path(folder, 'unapplied.glb')
                sansar_export.export(bpy.context, self.root, str(path), facing='+Y')
                _, payload = sansar_glb.verify_garment_glb(path.read_bytes())
                corners = np.array(payload.corner_rest).reshape(-1, 3, 3)
                lengths = np.sort(np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2).ravel())
                np.testing.assert_allclose(lengths, expected_lengths, atol=1e-7)
                np.testing.assert_allclose(np.ptp(payload.arranged, axis=0), np.ptp(positions, axis=0), atol=2e-7)

    def test_applied_sizes_simulate_with_scaled_rest_lengths(self):
        for factor in (.3, 3):
            with self.subTest(factor=factor):
                self.root.scale = (factor,) * 3
                bpy.context.view_layer.update()
                shape_object.sync(self.root, self.g, [self.piece.id])
                shape_object.apply_size(self.root)
                g = store.load(self.root)
                mesh, positions, _ = shape_object.starting_shape(self.root, g)
                data, _ = solver.cloth_input(g, mesh, positions)
                sim = solver.backend().start(data, [], 0, None)
                try:
                    for _ in range(5):
                        sim.step(1 / 60)
                    result = sim.positions()
                finally:
                    sim.close()
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_allclose(result, positions, atol=5e-6)
                self.g = g
