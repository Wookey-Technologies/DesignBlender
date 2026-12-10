# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import hold_record, shape_object, simulate, store
from designblender.core import checks
from designblender.solver import sansar_clothfit
from held_bands import STEP, advance, skirt


@unittest.skipIf(sansar_clothfit.unavailable(), "solver library not built")
class HeldBandSimulationTest(unittest.TestCase):
    def test_flat_panels_can_slide_around_the_body_before_the_band_anchors(self):
        _, mesh, data, body = skirt(height=.1, flare=.03)
        front = mesh.vertex_piece == 0
        data.positions = np.column_stack([np.where(front, mesh.rest[:, 0], -mesh.rest[:, 0]),
                                          np.where(front, -.18, .18), 1.0 + mesh.rest[:, 1]])
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 480)
            self.assertTrue(sim.sewn())
            hold, = data.holds
            sag = hold.reference[:, 2] - sim.positions()[hold.vertices, 2]
            self.assertLess(np.max(np.abs(sag)), .005)
        finally:
            sim.close()

    def test_heavy_skirt_closes_and_holds_at_both_particle_distances(self):
        results = []
        for distance in (.02, .01):
            g, mesh, data, body = skirt(distance, ease=.06)
            hold, = data.holds
            sim = solver.backend().start(data, [body])
            try:
                advance(sim, 480)
                self.assertTrue(sim.sewn())
                sag = hold.reference[:, 2] - sim.positions()[hold.vertices, 2]
                self.assertLess(abs(sag.mean()), .001)
                self.assertLess(sag.max(), .005)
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
                results.append(sag.mean())
            finally:
                sim.close()
        self.assertLess(abs(results[0] - results[1]), .0005)

    def test_repeated_runs_keep_the_original_height(self):
        _, _, data, body = skirt()
        hold, = data.holds
        heights = []
        for run in range(4):
            sim = solver.backend().start(data, [body])
            try:
                advance(sim, 420 if run == 0 else 120)
                data.positions = sim.positions()
                heights.append(data.positions[hold.vertices, 2].mean())
            finally:
                sim.close()
        self.assertLess(np.ptp(heights), .0005)
        self.assertLess(abs(hold.reference[:, 2].mean() - heights[-1]), .001)

    def test_a_band_more_than_ten_centimeters_away_is_pulled_in(self):
        _, _, data, body = skirt(offset=.13, gap=.015)
        hold, = data.holds
        sim = solver.backend().start(data, [body])
        try:
            advance(sim, 600)
            self.assertTrue(sim.sewn())
            self.assertLess(abs((hold.reference[:, 2] - sim.positions()[hold.vertices, 2]).mean()), .002)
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

    def test_a_band_above_the_body_explains_where_to_place_it(self):
        _, _, data, body = skirt()
        data.positions[:, 2] += 2
        data.holds[0].reference[:, 2] += 2
        sim = solver.backend().start(data, [body])
        try:
            with self.assertRaisesRegex(solver.SolverError, "Place the held band beside the body"):
                sim.step(STEP)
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


class HeldHeightRecordTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g, self.mesh, self.data, self.body = skirt()
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        self.obj = shape_object.show(self.root, self.mesh, self.data.positions)

    def test_record_survives_a_finished_drape_and_rejects_edits_or_a_different_body(self):
        signature = hold_record.key(self.g, self.mesh, self.body)
        heights = self.data.holds[0].reference[:, 2].copy()
        final = self.data.positions - (0, 0, .002)
        hold_record.write(self.obj.data, signature, self.data, final)
        continued, _ = solver.cloth_input(self.g, self.mesh, final)
        hold_record.read(self.obj, signature, continued)
        np.testing.assert_array_equal(continued.holds[0].reference[:, 2], heights)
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
