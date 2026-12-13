# SPDX-License-Identifier: Apache-2.0
"""Short drapes with known sewing gaps, including a failure between poses."""

import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import api, solver
from designblender.blender import cli, outfit, shape_object, simulate, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from samples import two_panels


class DrapeReportTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        bpy.context.scene.designblender_simulation.gravity = False

    def panels(self, *, frozen=True, collapse=False, gap=.046, x=0.):
        garment = two_panels()
        garment.particle_distance = .08
        if not gap:
            garment.seams.clear()
            garment.pieces.pop()
        if frozen:
            for p in garment.pieces:
                p.state = 'frozen'
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        mesh = meshing.build(garment, cdt)
        positions = np.column_stack((x + mesh.rest[:, 0], gap * mesh.vertex_piece, .6 + mesh.rest[:, 1]))
        if collapse:
            a, b, _ = mesh.triangles[0]
            positions[b] = positions[a]
        shape_object.show(root, mesh, positions)
        bpy.context.view_layer.update()
        return garment

    def problem(self, reply, code, count=2):
        self.assertFalse(reply['ok'])
        row, = reply['problems']
        self.assertEqual(row['code'], code, reply)
        self.assertEqual(row['message'], reply['result']['error'])
        self.assertEqual(row['values']['steps'], reply['result']['steps'])
        self.assertEqual(row['values']['open_seams'], count)
        self.assertEqual(row['values']['sewing_finished'], not count)
        self.assertFalse(simulate.running())
        return row

    def test_collapsed_face_names_the_submitted_piece_and_area_limit(self):
        garment = self.panels(collapse=True)
        row = self.problem(api.simulate('Normal'), 'triangle_too_small')
        self.assertIn('5e-05 mm²', row['message'])
        self.assertEqual(row['where']['pieces'], [garment.pieces[0].id])
        self.assertCountEqual(row['where']['seams'], [s.id for s in garment.seams])
        self.assertEqual(row['values']['min_area_mm2'], 5e-5)
        self.assertEqual(row['values']['area_mm2'], 0)
        self.assertIn('spacing', row['fix'])

    def test_stalled_seam_reports_the_join_and_all_open_gaps(self):
        garment = self.panels()
        code, reply = cli.run(['simulate', '--quality', 'Normal', '--json'])
        self.assertEqual(code, 1)
        row = self.problem(reply, 'seam_stalled')
        self.assertIn('Front and Back', row['message'])
        seam, = row['where']['seams']
        self.assertIn(f'({seam})', row['message'])
        self.assertEqual(row['where']['pieces'], [p.id for p in garment.pieces])
        self.assertEqual(row['values']['gap_mm'], 46)
        self.assertGreater(row['values']['steps'], 0)
        self.assertEqual({gap['seam'] for gap in row['values']['seam_gaps']}, {s.id for s in garment.seams})
        self.assertTrue(all(gap['closing'] is False for gap in row['values']['seam_gaps']))
        self.assertIn('closer', row['fix'])
        message, fix = cli.problem_lines(reply)
        self.assertIn(f'Front and Back ({seam})', message)
        self.assertIn('46.00 mm', message)
        self.assertIn(row['fix'], fix)

    def test_blocked_join_can_belong_to_another_garment_with_the_same_ids(self):
        self.panels(gap=.086, x=2.)
        scene = bpy.context.scene
        other = scene.designblender.garment
        self.panels()
        outfit.choose(scene.designblender.garment, other, 'STILL')
        row = self.problem(api.simulate('Normal'), 'seam_stalled', count=4)
        self.assertEqual(row['values']['garment'], other.name)
        self.assertEqual(row['values']['gap_mm'], 86)
        self.assertEqual(row['values']['seam_gaps'][0]['garment'], other.name)

    def fail_after_one_step(self, reason):
        step = simulate._StepLimit.step

        def stop_after_one(limit, dt):
            if limit.steps:
                raise solver.SolverError(reason)
            step(limit, dt)

        with patch.object(simulate._StepLimit, 'step', stop_after_one):
            return api.simulate('Normal')

    def test_failure_after_a_step_keeps_solver_reason_and_last_pose(self):
        garment = self.panels()
        reason = ('A cloth triangle is too small. Each needs at least 5e-05 mm². '
                  'Remove collapsed faces or simplify the mesh.')
        row = self.problem(self.fail_after_one_step(reason), 'triangle_too_small')
        self.assertIn(reason, simulate.summary(bpy.context))
        self.assertEqual(row['message'], reason)
        self.assertEqual(row['values']['steps'], 1)
        self.assertEqual(row['values']['min_area_mm2'], 5e-5)
        self.assertNotIn('area_mm2', row['values'])
        self.assertCountEqual(row['where']['seams'], [s.id for s in garment.seams])

    def test_short_ui_report_does_not_replace_solver_details(self):
        self.panels()
        reason = 'surface checkpoint refused: seed crossing faces 12 / 33'
        row = self.problem(self.fail_after_one_step(reason), 'failed')
        self.assertEqual(row['message'], reason)
        self.assertNotIn('12 / 33', simulate.summary(bpy.context))

    def timeout(self):
        # Start the worker at the stop request, so the first pose never
        # depends on how fast the machine can finish a step.
        start = simulate.Runner._run

        def delayed(runner, *args):
            runner._stopping.wait()
            start(runner, *args)

        with patch.object(simulate.Runner, '_run', delayed):
            return api.simulate('Normal', timeout_s=.0001)

    def test_timeout_with_no_seams_to_sew(self):
        self.panels(gap=0.)
        row = self.problem(self.timeout(), 'timeout', count=0)
        self.assertIn('Sewing finished', row['message'])
        self.assertEqual(row['values']['seam_gaps'], [])

    def test_timeout_and_step_limit_distinguish_unknown_and_closing(self):
        garment = self.panels(frozen=False)
        row = self.problem(self.timeout(), 'timeout')
        values = row['values']
        self.assertEqual(values['timeout_s'], .0001)
        self.assertGreaterEqual(values['elapsed_s'], values['timeout_s'])
        self.assertIn(f"step {values['steps']}", row['message'])
        self.assertCountEqual(row['where']['seams'], [s.id for s in garment.seams])
        self.assertIn(values['seam_gaps'][0]['seam'], row['message'])
        self.assertAlmostEqual(values['max_gap_mm'], 46, places=4)
        self.assertIsNone(values['seam_gaps'][0]['closing'])
        limited = self.problem(api.simulate('Normal', max_steps=15), 'step_limit')
        self.assertTrue(limited['values']['seam_gaps'][0]['closing'])
        self.assertLess(limited['values']['max_gap_mm'], values['max_gap_mm'])
