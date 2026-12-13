# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import drape_record, drape_run, hold_record, shape_object, simulate, store
from designblender.core import checks, graphics, puckering
from designblender.export.body_record import mesh_sha256
from designblender.solver import sansar_clothfit
from held_bands import STEP, advance, cuff, four_legged_body, rotation, skirt, turn


@unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
class HeldBandSimulationTest(unittest.TestCase):
    def test_turning_the_skirt_and_body_keeps_the_same_band_support_without_gravity(self):
        results = []
        for angle in (0, 30, 60, 90):
            with self.subTest(angle=angle):
                _, _, data, body = skirt(distance=.03, height=.3, flare=.1)
                matrix = rotation(angle)
                body = turn(data, body, matrix)
                sim = solver.backend().start(data, [body], gravity=0)
                try:
                    advance(sim, 480)
                    self.assertTrue(sim.sewn())
                    points = sim.positions()
                    self.assertEqual(checks.check_body_penetration(body.positions, body.triangles, points).count, 0)
                    slip = np.einsum("ij,ij->i", data.holds[0].reference - points[data.holds[0].vertices],
                                     data.holds[0].across)
                    self.assertLess(np.abs(slip).max(), .002)
                    results.append(slip)
                finally:
                    sim.close()
        for points in results[1:]:
            np.testing.assert_allclose(points, results[0], atol=.0005, rtol=0)

    def test_a_single_wrapped_cuff_holds_on_a_horizontal_arm(self):
        _, _, data, body = cuff()
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 360)
            self.assertTrue(sim.sewn())
            hold, = data.holds
            points = sim.positions()
            self.assertLess(np.abs(points[hold.vertices, 0] - hold.reference[:, 0]).max(), .005)
            self.assertLess(np.linalg.norm(points[hold.vertices, 1:] - (0, .9), axis=1).max(), .085)
            self.assertEqual(checks.check_body_penetration(body.positions, body.triangles, points).count, 0)
        finally:
            sim.close()

    def test_a_band_holds_around_the_horizontal_neck_of_a_four_legged_body(self):
        body = four_legged_body()
        matrix = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        upright = solver.Body(body.positions @ matrix.T + (0, 0, .2), body.triangles)
        _, _, data, _ = skirt(body=upright, height=.12, flare=.03, ease=.01, offset=.008)
        data.positions -= (0, 0, .2)
        data.holds[0].reference -= (0, 0, .2)
        turn(data, upright, matrix.T)
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 360)
            self.assertTrue(sim.sewn())
            hold, = data.holds
            points = sim.positions()
            self.assertLess(np.abs(points[hold.vertices, 0] - hold.reference[:, 0]).max(), .005)
            self.assertEqual(checks.check_body_penetration(body.positions, body.triangles, points).count, 0)
        finally:
            sim.close()

    def test_a_curved_neckline_keeps_its_shape_on_the_body(self):
        from designblender.core import meshing
        from designblender.core.document import Attachment, Span, new_garment
        from designblender.core.editing import add_polygon
        from designblender.blender.delaunay import cdt
        from test_solver import ellipsoid

        garment = new_garment("Curved neckline")
        garment.particle_distance = .02
        piece = add_polygon(garment, "Front", np.array([[-.15, -.2], [.15, -.2], [.15, .1], [-.15, .1]]))
        edge = piece.outline[2]
        edge.start_handle, edge.end_handle = (-.08, -.22), (.08, -.22)
        garment.attachments.append(Attachment(garment.new_id("attachment"), "neck", [Span(edge.id)]))
        mesh = meshing.build(garment, cdt)
        x, z = mesh.rest.T
        y = -.12 * np.sqrt(1 - (x / .2)**2 - (z / .4)**2) - .008
        data, _ = solver.cloth_input(garment, mesh, np.column_stack([x, y, z + 1.1]))
        body = ellipsoid(np.array([.2, .12, .4]), np.array([0, 0, 1.1]), around=24, up=16)
        hold, = data.holds
        self.assertGreater(np.ptp(hold.across[:, 0]), .8)
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 240)
            points = sim.positions()
            self.assertLess(np.linalg.norm(points[hold.vertices] - hold.reference, axis=1).max(), .02)
            self.assertEqual(checks.check_body_penetration(body.positions, body.triangles, points).count, 0)
        finally:
            sim.close()

    def test_flat_panels_can_slide_around_the_body_before_the_band_anchors(self):
        garment, mesh, data, body = skirt(height=.1, flare=.03)
        front = mesh.vertex_piece == 0
        data.positions = np.column_stack([np.where(front, mesh.rest[:, 0], -mesh.rest[:, 0]),
                                          np.where(front, -.18, .18), 1.0 + mesh.rest[:, 1]])
        data, _ = solver.cloth_input(garment, mesh, data.positions)
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 480)
            self.assertTrue(sim.sewn())
            hold, = data.holds
            sag = hold.reference[:, 2] - sim.positions()[hold.vertices, 2]
            self.assertLess(np.mean(np.abs(sag)), .005)
        finally:
            sim.close()

    def test_default_firm_hold_supports_a_heavy_skirt(self):
        _, mesh, data, body = skirt(.01, ease=.06)
        hold, = data.holds
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 360)
            self.assertTrue(sim.sewn())
            sag = hold.reference[:, 2] - sim.positions()[hold.vertices, 2]
            slip = np.einsum("ij,ij->i", hold.reference - sim.positions()[hold.vertices], hold.across)
            self.assertLess(sag.mean(), .005)
            self.assertLess(abs(slip.mean()), .001)
            before = sim.positions()
            previous = before[hold.vertices]
            peak = 0
            for _ in range(60):
                sim.step(STEP)
                current = sim.positions()[hold.vertices]
                peak = max(peak, np.linalg.norm(current - previous, axis=1).max())
                previous = current
            self.assertLess(peak, .0005)
            movement = np.linalg.norm(sim.positions()[hold.vertices] - before[hold.vertices], axis=1)
            self.assertLess(np.percentile(movement, 95), .001)
            self.assertEqual(checks.check_body_penetration(body.positions, body.triangles, sim.positions()).count, 0)
            # The hem keeps draping outside the held band.
            free = np.setdiff1d(np.arange(len(mesh.rest)), hold.vertices)
            self.assertGreater(np.max(np.linalg.norm(sim.positions()[free] - data.positions[free], axis=1)), .03)
        finally:
            sim.close()

    def test_fine_closed_skirts_keep_draping_without_solver_errors(self):
        for distance in (.006, .004):
            with self.subTest(distance=distance):
                _, _, data, body = skirt(distance, gap=0, height=.06, flare=.03)
                hold, = data.holds
                sim = solver.backend().start(data, [body])
                try:
                    self.assertTrue(sim.sewn())
                    advance(sim, 24)
                    points = sim.positions()
                    sag = hold.reference[:, 2] - points[hold.vertices, 2]
                    self.assertLess(sag.mean(), .005)
                    self.assertLess(sag.max(), .01)
                    self.assertEqual(checks.check_body_penetration(body.positions, body.triangles, points).count, 0)
                finally:
                    sim.close()

    def test_repeated_runs_keep_the_original_band_plane(self):
        _, _, data, body = skirt()
        hold, = data.holds
        heights = []
        poses = []
        for run in range(4):
            sim = solver.backend().start(data, [body])
            try:
                advance(sim, 420 if run == 0 else 120)
                data.positions = sim.positions()
                heights.append(data.positions[hold.vertices, 2].mean())
                poses.append(data.positions[hold.vertices].copy())
            finally:
                sim.close()
        self.assertLess(np.ptp(heights), .0005)
        drift = np.einsum("ij,ij->i", poses[-1] - poses[0], hold.across)
        self.assertLess(np.abs(drift).max(), .001)
        slip = np.einsum("ij,ij->i", hold.reference - data.positions[hold.vertices], hold.across)
        self.assertLess(abs(slip.mean()), .001)

    def test_a_band_more_than_ten_centimeters_away_is_pulled_in(self):
        _, _, data, body = skirt(offset=.13, gap=.015)
        hold, = data.holds
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 600)
            self.assertTrue(sim.sewn())
            slip = np.einsum("ij,ij->i", hold.reference - sim.positions()[hold.vertices], hold.across)
            self.assertLess(abs(slip.mean()), .002)
            self.assertLess(np.mean(np.linalg.norm(sim.positions()[hold.vertices, :2], axis=1)), .15)
        finally:
            sim.close()

    def test_missing_body_and_disabled_attachment_follow_the_ordinary_path(self):
        g, mesh, data, _ = skirt()
        ordinary = replace(data, holds=[])
        for bodies in ([],):
            a, b = solver.backend().start(data, bodies), solver.backend().start(ordinary, bodies)
            try:
                advance(a, 15)
                advance(b, 15)
                np.testing.assert_array_equal(a.positions(), b.positions())
            finally:
                a.close()
                b.close()
        g.attachments[0].enabled = False
        self.assertEqual(solver.cloth_input(g, mesh, data.positions)[0].holds, [])

    def test_a_band_beyond_the_body_is_pulled_to_the_nearest_surface(self):
        _, _, data, body = skirt(height=.12, flare=.03)
        data.positions[:, 2] += .5
        data.holds[0].reference[:, 2] += .5
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 360)
            held = data.holds[0].vertices
            self.assertLess(sim.positions()[held, 2].mean(), data.positions[held, 2].mean() - .02)
        finally:
            sim.close()

    def test_hand_wins_then_the_band_returns_without_moving_frozen_cloth(self):
        g, mesh, data, body = skirt()
        g.pieces[1].state = "frozen"
        from designblender.core.document import Fabric
        fabric = Fabric(g.new_id("fabric"), "Light lining", density=.08, thickness=.0003)
        g.fabrics.append(fabric)
        g.pieces[1].fabric = fabric.id
        data, _ = solver.cloth_input(g, mesh, data.positions)
        hold, = data.holds
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 300)
            before = sim.positions()
            patch = hold.vertices[(~data.locked[hold.vertices]) & (np.abs(mesh.rest[hold.vertices, 0]) < .035)]
            self.assertGreater(len(patch), 0)
            target = before[patch] + (0, 0, .035)
            sim.grab(patch, target)
            advance(sim, 120)
            self.assertGreater((sim.positions()[patch, 2] - before[patch, 2]).mean(), .01)
            sim.release()
            advance(sim, 180)
            self.assertLess(abs((sim.positions()[patch, 2] - hold.reference[np.searchsorted(hold.vertices, patch), 2]).mean()), .005)
            np.testing.assert_allclose(sim.positions()[data.locked], data.positions[data.locked], atol=1e-9)
        finally:
            sim.close()


class HeldFrameRecordTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g, self.mesh, self.data, self.body = skirt()
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        self.obj = shape_object.show(self.root, self.mesh, self.data.positions)

    def test_adding_artwork_mid_drape_keeps_original_band_frames_on_resume(self):
        settings = bpy.context.scene.designblender_simulation
        run = SimpleNamespace()
        drape_run.prepare(run, self.root, [self.body], settings)
        drape_run.resize(run)
        run.shape = self.obj.name
        final = run.positions @ rotation(5).T + (0, .008, 0)
        shape_object.move(self.obj, final)
        with patch.object(simulate, '_operator', SimpleNamespace(members=[run])):
            graphics.add_graphic(self.g, self.g.pieces[0].id)
            store.save(self.root, self.g)
        self.assertEqual(run.saved, self.root[store.PROPERTY])
        self.assertTrue(drape_run.keep(run, self.root, self.obj, 1, False))
        self.assertTrue(drape_record.was_draped(self.obj.data))
        resumed = SimpleNamespace()
        drape_run.prepare(resumed, self.root, [self.body], settings)
        drape_run.resize(resumed)
        np.testing.assert_allclose(resumed.positions, final, atol=1e-6)
        np.testing.assert_array_equal(resumed.data.holds[0].reference, run.data.holds[0].reference)
        np.testing.assert_array_equal(resumed.data.holds[0].across, run.data.holds[0].across)

    def test_moving_and_turning_a_print_keeps_the_band_frames(self):
        signature = hold_record.key(self.g, self.mesh, self.body)
        piece = self.g.pieces[0]
        piece.print_x, piece.print_y, piece.print_angle = .01, -.02, .3
        self.assertEqual(signature, hold_record.key(self.g, self.mesh, self.body))
        piece.grain += .3
        self.assertNotEqual(signature, hold_record.key(self.g, self.mesh, self.body))

    def test_edge_and_seam_puckering_keep_the_band_frames(self):
        signature = hold_record.key(self.g, self.mesh, self.body)
        ids = [self.g.pieces[0].outline[0].id, self.g.seams[0].id]
        puckering.set_puckering(self.g, ids)
        self.assertEqual(signature, hold_record.key(self.g, self.mesh, self.body))
        puckering.set_puckering(self.g, ids, width=.03, variation=.6)
        self.assertEqual(signature, hold_record.key(self.g, self.mesh, self.body))

    def version_19_text(self):
        old = json.loads(self.root[store.PROPERTY])
        old['schema_version'] = 19
        for seam in old['garment']['seams']:
            del seam['pucker']
        for piece in old['garment']['pieces']:
            for field in ('print_x', 'print_y', 'print_angle'):
                del piece[field]
            for edge in piece['outline']:
                del edge['pucker']
        return json.dumps(old, sort_keys=True, indent=1, ensure_ascii=False)

    def test_version_19_reference_survives_a_print_edit_before_continuing(self):
        self.root[store.PROPERTY] = self.version_19_text()
        digest = hashlib.sha256(self.root[store.PROPERTY].encode())
        digest.update(np.asarray(self.mesh.rest, dtype='<f8').tobytes())
        digest.update(np.asarray(self.mesh.vertex_piece, dtype='<u4').tobytes())
        digest.update(mesh_sha256(self.body.positions, self.body.triangles).encode())
        final = self.data.positions + (0, 0, .003)
        hold_record.write(self.obj.data, digest.hexdigest(), self.data, final)
        garment = store.load(self.root)
        garment.pieces[0].print_x = .032
        store.save(self.root, garment)
        continued, _ = solver.cloth_input(garment, self.mesh, final)
        hold_record.read(self.obj, hold_record.key(garment, self.mesh, self.body), continued)
        np.testing.assert_array_equal(continued.holds[0].reference, self.data.holds[0].reference)

    def test_band_key_survives_bend_migration_and_resave_but_not_a_fabric_edit(self):
        old = json.loads(self.version_19_text())
        for f in old["garment"]["fabrics"]:
            del f["buckling"], f["legacy_bend"]
        saved = json.dumps(old, sort_keys=True, indent=1, ensure_ascii=False)
        self.root[store.PROPERTY] = saved
        key = hold_record._key(saved, self.mesh, self.body)
        garment = store.load(self.root)
        garment.pieces[0].print_x = .032
        store.save(self.root, garment)
        opened = store.load(self.root)
        self.assertEqual(key, hold_record.key(opened, self.mesh, self.body))
        opened.fabrics[0].buckling = .5
        self.assertNotEqual(key, hold_record.key(opened, self.mesh, self.body))

    def test_editing_both_bends_in_json_drops_the_old_band_support(self):
        old = json.loads(self.version_19_text())
        fabric = old["garment"]["fabrics"][0]
        del fabric["buckling"], fabric["legacy_bend"]
        self.root[store.PROPERTY] = json.dumps(old)
        garment = store.load(self.root)
        key = hold_record.key(garment, self.mesh, self.body)
        final = self.data.positions + (0, 0, .01)
        hold_record.write(self.obj.data, key, self.data, final)
        store.save(self.root, garment)
        saved = json.loads(self.root[store.PROPERTY])
        saved["garment"]["fabrics"][0].update(bend_warp=40e-6, bend_weft=40e-6)
        self.root[store.PROPERTY] = json.dumps(saved)
        edited = store.load(self.root)
        continued, _ = solver.cloth_input(edited, self.mesh, final)
        expected = continued.holds[0].reference.copy()
        signature = hold_record.resume(self.obj, self.root[store.PROPERTY], edited,
                                       self.mesh, self.body, continued)
        self.assertNotEqual(signature, key)
        np.testing.assert_array_equal(continued.holds[0].reference, expected)

    def test_v19_drape_resumes_with_original_band_frames(self):
        saved = self.version_19_text()
        self.root[store.PROPERTY] = saved
        final = self.data.positions + (0, .008, 0)
        shape_object.move(self.obj, final)
        hold_record.write(self.obj.data, hold_record._key(saved, self.mesh, self.body), self.data, final)
        run = SimpleNamespace()
        drape_run.prepare(run, self.root, [self.body], bpy.context.scene.designblender_simulation)
        drape_run.resize(run)
        np.testing.assert_array_equal(run.data.holds[0].reference, self.data.holds[0].reference)
        np.testing.assert_array_equal(run.data.holds[0].across, self.data.holds[0].across)
        self.assertEqual(run.hold_key, hold_record.key(self.g, self.mesh, self.body))

    def test_record_survives_a_finished_drape_and_rejects_edits_or_a_different_body(self):
        signature = hold_record.key(self.g, self.mesh, self.body)
        reference = self.data.holds[0].reference.copy()
        across = self.data.holds[0].across.copy()
        final = self.data.positions @ rotation(20).T - (.001, .001, .002)
        hold_record.write(self.obj.data, signature, self.data, final)
        continued, _ = solver.cloth_input(self.g, self.mesh, final)
        hold_record.read(self.obj, signature, continued)
        np.testing.assert_array_equal(continued.holds[0].reference, reference)
        np.testing.assert_array_equal(continued.holds[0].across, across)
        moved, _ = solver.cloth_input(self.g, self.mesh, final + (0, 0, .1))
        hold_record.read(self.obj, signature, moved)
        np.testing.assert_array_equal(moved.holds[0].reference[:, 2], final[moved.holds[0].vertices, 2] + .1)
        self.body.positions[0, 0] += .01
        self.assertNotEqual(signature, hold_record.key(self.g, self.mesh, self.body))
        changed, _ = solver.cloth_input(self.g, self.mesh, final)
        hold_record.read(self.obj, "different", changed)
        np.testing.assert_array_equal(changed.holds[0].reference[:, 2], final[changed.holds[0].vertices, 2])

    def test_simulate_without_body_reports_once_and_starts_with_gravity(self):
        operator = SimpleNamespace(report=Mock())
        with patch.object(simulate, "Runner", return_value=Mock()), patch.object(simulate.solver, "backend"):
            try:
                simulate.DESIGNBLENDER_OT_simulate._start(operator, bpy.context)
                messages = [call.args[1] for call in operator.report.call_args_list]
                self.assertEqual(messages, ["No body is selected. The garment will simulate without holding its marked bands."])
            finally:
                simulate._stop()

    def test_a_mark_between_cloth_points_still_warns_without_a_body(self):
        from designblender.core.document import Span
        self.g.attachments[0].width = 1e-6
        self.g.attachments[0].spans = [Span(self.g.pieces[0].outline[2].id, .0123, .0124)]
        self.assertEqual(solver.cloth_input(self.g, self.mesh, self.data.positions)[0].holds, [])
        store.save(self.root, self.g)
        operator = SimpleNamespace(report=Mock())
        with patch.object(simulate, "Runner", return_value=Mock()), patch.object(simulate.solver, "backend"):
            try:
                simulate.DESIGNBLENDER_OT_simulate._start(operator, bpy.context)
                self.assertEqual(operator.report.call_count, 1)
                self.assertIn("No body is selected", operator.report.call_args.args[1])
            finally:
                simulate._stop()
