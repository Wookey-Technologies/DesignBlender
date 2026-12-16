# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bpy
import bmesh
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import body, drape_record, sansar_export, shape_object, simulate, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import Placement
from designblender.export import body_record
from samples import two_panels


class DrapeRecordTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g = two_panels()
        self.g.pieces[0].placement = Placement(location=(0, 0, 2))
        self.g.pieces[1].placement = Placement(location=(0, 0, 2))
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        bpy.ops.mesh.primitive_cube_add(size=2)
        self.target = bpy.context.object
        bpy.context.scene.designblender.body = self.target
        self.body = body.read(bpy.context, self.target)
        self.mesh = meshing.build(self.g, cdt)
        self.positions = np.column_stack([self.mesh.rest, np.full(len(self.mesh.rest), 1.25)])
        self.obj = shape_object.show(self.root, self.mesh, self.positions)

    def record(self):
        drape_record.write(self.obj.data, self.body, self.positions, True)
        return drape_record.read(self.obj.data)

    def start(self):
        operator = simulate.Run()
        operator.report = Mock()
        runner = Mock(state="running", steps=3, shown_steps=3, substeps=120,
                      shown_scale=1.0, shown_steam=None, tight=False, fit_target=1.0,
                      hanging=False, stopping=False, hang_warning="")
        runner.take_positions.return_value = self.positions
        with patch.object(simulate, "Runner", return_value=runner), patch.object(simulate.solver, "backend"):
            operator._start(bpy.context)
        self.obj = shape_object.find(self.root)
        return operator, runner

    def tick(self, operator):
        return simulate.DESIGNBLENDER_OT_simulate.modal(
            operator, bpy.context, SimpleNamespace(type="TIMER", value="NOTHING"))

    def test_custom_body_has_no_guessed_id_or_morphs_and_reader_copies_it(self):
        self.target.name = "sansar-male-1"
        record = self.record()
        self.assertEqual(set(record), {"kind", "pose", "meshSha256", "clearance", "settled"})
        self.assertEqual((record["kind"], record["pose"], record["settled"]), ("custom", "bind", True))
        self.assertAlmostEqual(record["clearance"], 0.25)
        read, warnings = sansar_export.read_body_record(self.root)
        self.assertEqual((read, warnings), (record, []))
        read["kind"] = "changed"
        self.assertEqual(drape_record.read(self.obj.data), record)

    def test_only_a_known_hash_can_be_stock(self):
        digest = body_record.mesh_sha256(self.body.positions, self.body.triangles)
        with patch.dict(body_record.REFERENCE_BODIES, {digest: "test-reference"}):
            record = self.record()
        self.assertEqual((record["kind"], record["id"]), ("stock", "test-reference"))
        self.body.positions[0, 0] += 0.001
        record = self.record()
        self.assertEqual(record["kind"], "custom")
        self.assertNotIn("id", record)

    def test_hash_of_the_read_body_is_stable_until_a_vertex_moves(self):
        def digest():
            snapshot = body.read(bpy.context, self.target)
            return body_record.mesh_sha256(snapshot.positions, snapshot.triangles)
        before = digest()
        self.assertEqual(digest(), before)
        self.target.data.vertices[0].co.x += 0.001
        self.target.data.update()
        bpy.context.view_layer.update()
        self.assertNotEqual(digest(), before)

    def test_simulation_records_its_prepared_caps_and_reports_once(self):
        bm = bmesh.new()
        bm.from_mesh(self.target.data)
        top = max(bm.faces, key=lambda f: f.calc_center_median().z)
        bmesh.ops.delete(bm, geom=[top], context="FACES_ONLY")
        bm.to_mesh(self.target.data)
        bm.free()
        visible = body.read(bpy.context, self.target, require_closed=False)
        prepared = body.read(bpy.context, self.target)
        expected = body_record.mesh_sha256(prepared.positions, prepared.triangles)
        self.assertNotEqual(expected, body_record.mesh_sha256(visible.positions, visible.triangles))
        operator, runner = self.start()
        operator.report.assert_called_once()
        runner.state = "stopped"
        self.tick(operator)
        self.assertEqual(drape_record.read(self.obj.data)["meshSha256"], expected)
        operator, runner = self.start()
        operator.report.assert_not_called()
        runner.state = "stopped"
        self.tick(operator)

    def test_signed_clearance_on_faces_edges_vertices_and_contact(self):
        for points, expected in (([[0, 0, 1.2], [0, 0, 1.4]], 0.2),
                                 ([[0, 0, 0.75], [0, 0, 1.2]], -0.25),
                                 ([[1.2, 1.2, 0]], np.sqrt(0.08)),
                                 ([[1.2, 1.2, 1.2]], np.sqrt(0.12)),
                                 ([[0, 0, 1]], 0)):
            with self.subTest(points=points):
                self.assertAlmostEqual(drape_record.clearance(self.body, points), expected)

    def test_signed_clearance_at_a_concave_body_edge(self):
        outline = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
        vertices = [(x, y, z) for z in (-1, 1) for x, y in outline]
        faces = [list(reversed(range(6))), list(range(6, 12))]
        faces += [[i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6] for i in range(6)]
        mesh = bpy.data.meshes.new("Concave body")
        mesh.from_pydata(vertices, [], faces)
        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.update()
        snapshot = body.read(bpy.context, obj)
        self.assertAlmostEqual(drape_record.clearance(snapshot, [[0.9, 0.9, 0]]), -np.sqrt(0.02))
        self.assertAlmostEqual(drape_record.clearance(snapshot, [[1.1, 1.1, 0]]), 0.1)

    def test_settled_and_stopped_results_are_stored_once_at_the_visible_shape(self):
        for status in ("settled", "stopped"):
            with self.subTest(status=status):
                operator, runner = self.start()
                with patch.object(drape_record, "clearance", wraps=drape_record.clearance) as gap:
                    self.tick(operator)
                    gap.assert_not_called()
                    self.assertIsNone(drape_record.read(self.obj.data))
                    runner.state = status
                    self.assertEqual(self.tick(operator), {"FINISHED"})
                    gap.assert_called_once()
                record = drape_record.read(self.obj.data)
                self.assertEqual(record["settled"], status == "settled")
                self.assertAlmostEqual(record["clearance"], 0.25)
                np.testing.assert_allclose(shape_object.read(self.obj).positions, self.positions)

    def test_displaying_live_steam_leaves_the_original_metric_for_the_final_solve(self):
        operator, runner = self.start()
        self.addCleanup(simulate._stop)
        before = operator.combined.metric.copy()
        runner.shown_steam = np.full(len(before), .9)
        self.assertEqual(self.tick(operator), {"PASS_THROUGH"})
        np.testing.assert_array_equal(operator.fit_display.data.metric, before * .9)
        np.testing.assert_array_equal(operator.combined.metric, before)

    def test_save_before_manual_stop_keeps_the_unchecked_pose_unfinished(self):
        bpy.context.scene.designblender_simulation.stop_when_settled = False
        operator, runner = self.start()
        self.addCleanup(simulate._stop)
        simulate._operator = operator
        runner.state = "settled"
        self.assertEqual(self.tick(operator), {"PASS_THROUGH"})
        shown = shape_object.read(self.obj).positions
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'before-stop.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            runner.state = "stopped"
            self.assertEqual(self.tick(operator), {"FINISHED"})
            self.assertTrue(drape_record.read(self.obj.data)["settled"])
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            obj = shape_object.find(bpy.context.scene.designblender.garment)
            np.testing.assert_array_equal(shape_object.read(obj).positions, shown)
            self.assertFalse(drape_record.read(obj.data)["settled"])
            self.assertNotIn(drape_record.CLOTH_KEY, obj.data)

    def test_stopping_after_the_cloth_came_to_rest_still_counts_as_settled(self):
        bpy.context.scene.designblender_simulation.stop_when_settled = False
        for before, expected in (("settled", True), ("running", False)):
            with self.subTest(before=before):
                operator, runner = self.start()
                for status in ("settled", before):
                    runner.state = status
                    self.assertEqual(self.tick(operator), {"PASS_THROUGH"})
                runner.state = "stopped"
                self.assertEqual(self.tick(operator), {"FINISHED"})
                self.assertIs(drape_record.read(self.obj.data)["settled"], expected)

    def test_uses_evaluated_body_snapshot_even_if_it_moves_or_changes(self):
        self.target.modifiers.new("Subdivide", "SUBSURF").levels = 1
        self.target.matrix_world = Matrix.Translation((0, 0, -3))
        bpy.context.view_layer.update()
        snapshot = body.read(bpy.context, self.target)
        operator, runner = self.start()
        self.target.location.x += 10
        self.target.data.vertices[0].co.x += 0.1
        bpy.context.view_layer.update()
        self.assertEqual(self.tick(operator), {"FINISHED"})
        record = drape_record.read(self.obj.data)
        self.assertEqual(record["meshSha256"], body_record.mesh_sha256(snapshot.positions, snapshot.triangles))
        self.assertAlmostEqual(record["clearance"], drape_record.clearance(snapshot, self.positions), places=6)
        self.target.location.y += 10
        self.assertEqual(drape_record.read(self.obj.data), record)

    def test_start_without_body_removes_previous_record(self):
        self.record()
        bpy.context.scene.designblender.body = None
        bpy.context.scene.designblender_simulation.gravity = False
        operator, runner = self.start()
        runner.state = "stopped"
        self.tick(operator)
        self.assertIsNone(drape_record.read(self.obj.data))
        record, warnings = sansar_export.read_body_record(self.root)
        self.assertIsNone(record)
        self.assertEqual(len(warnings), 1)
        self.assertIn("no recorded body", warnings[0])

    def test_startup_failure_keeps_the_previous_body_until_a_pose_is_shown(self):
        previous = self.record()
        self.target.location.z -= .25
        operator, runner = self.start()
        runner.state, runner.steps, runner.shown_steps = "failed", 0, 0
        runner.error = "Could not start"
        runner.take_positions.return_value = None
        self.assertEqual(self.tick(operator), {"FINISHED"})
        self.assertEqual(drape_record.read(self.obj.data), previous)

    def test_quality_change_keeps_the_saved_mesh_and_clearance_until_the_first_pose(self):
        self.g.seams.clear()
        self.g.particle_distance = .05
        store.save(self.root, self.g)
        mesh = meshing.build(self.g, cdt, spacing_scale=1.1)
        x, y = mesh.rest.T
        self.positions = np.column_stack((x - .6 * mesh.vertex_piece, y, 1.25 + .05 * np.cos(30 * x)))
        self.obj = shape_object.show(self.root, mesh, self.positions)
        before = shape_object.read(self.obj)
        self.positions = before.positions
        previous = self.record()
        bpy.context.scene.designblender_simulation.quality = 'FINAL'
        with tempfile.TemporaryDirectory() as folder:
            for status in ('failed', 'stopped'):
                operator, runner = self.start()
                simulate._operator = operator
                runner.steps = runner.shown_steps = 0
                runner.take_positions.return_value = None
                self.assertGreater(len(operator.mesh_data.rest), len(before.rest))
                np.testing.assert_array_equal(shape_object.read(self.obj).positions, before.positions)
                path = os.path.join(folder, status + '.blend')
                if status == 'failed':
                    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
                runner.state, runner.error = status, "Could not start" if status == 'failed' else ""
                self.assertEqual(self.tick(operator), {"FINISHED"})
                self.assertEqual(drape_record.read(self.obj.data), previous)
                if status == 'stopped':
                    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            for status in ('failed', 'stopped'):
                bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, status + '.blend'), load_ui=False)
                root = bpy.context.scene.designblender.garment
                obj = shape_object.find(root)
                saved = shape_object.read(obj)
                np.testing.assert_array_equal(saved.positions, before.positions)
                np.testing.assert_array_equal(saved.triangles, before.triangles)
                self.assertEqual(shape_object.mesh_spacing(obj), 1.1)
                record, warnings = sansar_export.read_body_record(root)
                self.assertEqual((record, warnings), (previous, []))
                self.assertAlmostEqual(record['clearance'], drape_record.clearance(self.body, saved.positions))

    def test_write_without_body_also_clears_a_record(self):
        self.record()
        drape_record.write(self.obj.data, None, self.positions, False)
        self.assertIsNone(drape_record.read(self.obj.data))

    def test_rebuild_reset_and_clear_discard_the_record(self):
        for action in ("rebuild", "reset", "remesh", "clear"):
            with self.subTest(action=action):
                self.obj = shape_object.show(self.root, self.mesh, self.positions)
                self.record()
                if action == "rebuild":
                    shape_object.show(self.root, self.mesh, self.positions)
                elif action == "reset":
                    shape_object.sync(self.root, self.g, reset=[self.g.pieces[0].id])
                elif action == "remesh":
                    self.g.particle_distance *= 0.9
                    shape_object.sync(self.root, self.g)
                else:
                    shape_object.clear(self.root)
                self.assertIsNone(sansar_export.read_body_record(self.root)[0])

    def test_sync_that_preserves_the_drape_keeps_its_record(self):
        before = self.record()
        shape_object.sync(self.root, self.g)
        self.assertEqual(drape_record.read(self.obj.data), before)

    def test_rebuild_during_simulation_does_not_label_the_new_shape(self):
        for action in ("rebuild", "reset", "place", "place_and_body"):
            with self.subTest(action=action):
                operator, runner = self.start()
                if action == "rebuild":
                    for _ in range(2):
                        shape_object.show(self.root, self.mesh, self.positions)
                elif action == "reset":
                    shape_object.sync(self.root, self.g, reset=[self.g.pieces[0].id])
                else:
                    shape_object.move(self.obj, self.positions + (0, 0, 1))
                    garment = store.load(self.root)
                    placement = garment.pieces[0].placement
                    placement.location = (0, 0, placement.location[2] + 1)
                    store.save(self.root, garment)
                    if action == "place_and_body":
                        self.target.location.x += 1
                        bpy.context.view_layer.update()
                self.assertEqual(self.tick(operator), {"FINISHED"})
                self.assertIsNone(sansar_export.read_body_record(self.root)[0])

    def test_save_and_reopen_keeps_the_shape_and_body_together(self):
        before = self.record()
        with tempfile.TemporaryDirectory() as folder:
            filepath = os.path.join(folder, "drape.blend")
            bpy.ops.wm.save_as_mainfile(filepath=filepath)
            self.target.location.x += 20
            drape_record.clear(self.obj.data)
            bpy.ops.wm.open_mainfile(filepath=filepath)
        root = bpy.context.scene.designblender.garment
        obj = shape_object.find(root)
        self.assertEqual(drape_record.read(obj.data), before)
        np.testing.assert_allclose(shape_object.read(obj).positions, self.positions, atol=1e-6)

    def test_no_shape_reader_warns(self):
        shape_object.clear(self.root)
        record, warnings = sansar_export.read_body_record(self.root)
        self.assertIsNone(record)
        self.assertEqual(len(warnings), 1)
