# SPDX-License-Identifier: Apache-2.0
"""Short drapes with known sewing gaps, including a failure between poses."""

import threading
import time
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import api, solver
from designblender.blender import check_tools, cli, outfit, seam_view, shape_object, simulate, store
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing, sewing
from samples import add_rectangle, two_panels


class DrapeReportTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        bpy.context.scene.designblender_simulation.gravity = False

    def panels(self, *, frozen=True, collapse=False, gap=.046, x=0., garment=None):
        garment = garment or two_panels()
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

    def flat_seam(self, distance, closed=None, x=0.):
        garment = document.new_garment('Side seam')
        garment.particle_distance = .04
        front = add_rectangle(garment, 'Front', .12, .36)
        back = add_rectangle(garment, 'Lower back', .12, .18 if closed is not None else .36)
        side = [document.Span(back.outline[3].id, 1., 0.)]
        if closed is not None:
            yoke = add_rectangle(garment, 'Yoke', .12, .18)
            side.append(document.Span(yoke.outline[3].id, 1., 0.))
        seam = sewing.add_seam(garment, [document.Span(front.outline[1].id)], side)
        if closed is not None:
            sewing.set_zipper(garment, [seam.id], closed=closed)
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        mesh = meshing.build(garment, cdt)
        positions = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
        positions[:, 0] += x + np.choose(mesh.vertex_piece, [0., .12 + distance, .3])
        positions[mesh.vertex_piece == 2, 1] += .20
        shape_object.show(root, mesh, positions)
        bpy.context.view_layer.update()
        return root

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

    def test_bad_still_lining_is_named_instead_of_the_widest_open_seam(self):
        garment = document.new_garment('Lining')
        garment.next_id = 102
        flap = add_rectangle(garment, 'Pocket flap', .25, .30)
        self.panels(garment=garment, collapse=True, x=2.)
        scene = bpy.context.scene
        other = scene.designblender.garment
        self.panels(frozen=False)
        outfit.choose(scene.designblender.garment, other, 'STILL')
        reply = api.simulate('Normal')
        row = self.problem(reply, 'triangle_too_small')
        self.assertEqual(row['where'], dict(pieces=[flap.id], seams=[], edges=[]))
        self.assertEqual(row['values']['area_mm2'], 0.)
        self.assertEqual(row['values']['triangle_pieces'],
                         [dict(garment=other.name, piece=flap.id, name=flap.name)])
        message, _ = cli.problem_lines(reply)
        for text in (other.name, flap.name, flap.id, '0 mm²', '5e-05 mm²'):
            self.assertIn(text, message)
        self.assertNotIn('Front and Back', message)

    def test_collapsed_pieces_keep_both_owners_even_when_ids_match(self):
        scene = bpy.context.scene
        lining = self.panels(gap=0., collapse=True, x=2.)
        other = scene.designblender.garment
        coat = self.panels(gap=0., collapse=True)
        active = scene.designblender.garment
        outfit.choose(active, other, 'SIMULATE')
        self.assertEqual(lining.pieces[0].id, coat.pieces[0].id)
        row = self.problem(api.simulate('Normal'), 'triangle_too_small', count=0)
        self.assertCountEqual(row['values']['triangle_pieces'],
                              [dict(garment=r.name, piece=coat.pieces[0].id, name='Front') for r in (active, other)])

    def test_small_collision_face_has_body_area_and_body_fix(self):
        self.panels(frozen=False)
        mesh = bpy.data.meshes.new('Tapered body')
        end = 4e-6
        mesh.from_pydata([(0, 0, -.1), (.6, 0, -.1), (0, .5, -.1), (0, 0, .4), (end, 0, .4), (0, end, .4)],
                         [], [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)])
        mesh.update()
        target = bpy.data.objects.new('Tapered body', mesh)
        bpy.context.collection.objects.link(target)
        target.rotation_euler[2] = 1.3
        self.assertTrue(api.use_body(target)['ok'])
        reply = api.simulate('Normal')
        row = self.problem(reply, 'triangle_too_small')
        self.assertEqual(row['where'], dict(pieces=[], seams=[], edges=[]))
        self.assertEqual(row['values']['surface'], 'body')
        self.assertAlmostEqual(row['values']['area_mm2'], 8e-6, delta=1e-10)
        self.assertIn('collision mesh', row['fix'])
        self.assertNotIn('spacing', row['fix'])
        message, _ = cli.problem_lines(reply)
        self.assertIn(target.name, message)
        self.assertIn('8e-06 mm²', message)
        self.assertNotIn('Front', message)

    def test_terminal_keeps_unequal_flat_edge_lengths(self):
        garment = document.new_garment('Coat')
        a = add_rectangle(garment, 'Front', .25, .30)
        b = add_rectangle(garment, 'Back', .25, .40)
        sewing.add_seam(garment, [document.Span(a.outline[1].id)], [document.Span(b.outline[1].id)])
        self.panels(garment=garment)
        reply = api.simulate('Normal')
        self.problem(reply, 'seam_stalled', count=1)
        message, _ = cli.problem_lines(reply)
        self.assertIn('30.0 cm and 40.0 cm', message)
        self.assertIn('mm.', message)

    def test_same_piece_name_appears_once_with_both_ids(self):
        garment = two_panels()
        for panel in garment.pieces:
            panel.name = 'Side'
        self.panels(garment=garment)
        row = self.problem(api.simulate('Normal'), 'seam_stalled')
        self.assertNotIn('Side and Side', row['message'])
        self.assertEqual(seam_view._display.names, ['Side', 'Side'])
        for gap in row['values']['seam_gaps']:
            self.assertEqual(gap['name'], 'Side')
            self.assertEqual(gap['pieces'], [p.id for p in garment.pieces])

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

    def test_crossing_after_the_last_pass_fails_and_names_the_closed_seam(self):
        root = self.flat_seam(0.)
        garment = store.load(root)
        seam, = garment.seams
        other = self.flat_seam(0., x=1.)
        outfit.choose(other, root, 'SIMULATE')

        # Fold the whole back over the front. The two panels overlap only
        # once Blender rounds away the last few nanometres of space.
        def folded(limit, count):
            points = limit.simulation.positions()
            back = (points[:, 0] > .12) & (points[:, 0] < .3)
            points[back, 0] = .24 - points[back, 0]
            points[:, 2] = 1.
            points[back & (points[:, 0] < .11999), 2] += 1e-8
            return points

        with patch.object(simulate._StepLimit, 'hang', folded, create=True):
            reply = api.simulate('Normal')
        row = self.problem(reply, 'cloth_crossing', count=0)
        self.assertEqual(reply['result']['state'], 'failed')
        self.assertFalse(reply['result']['settled'])
        self.assertEqual(bpy.context.scene.designblender.garment, root)
        self.assertEqual(row['values']['garment'], root.name)
        self.assertIn(root.name, row['message'])
        self.assertIn('Front and Lower back', row['message'])
        self.assertIn('simulate again', row['message'])
        self.assertIn(seam.id, simulate.summary(bpy.context))
        self.assertEqual(row['where']['seams'], [seam.id])
        self.assertEqual(row['where']['pieces'], [p.id for p in garment.pieces])
        checked = next(p for p in api.check()['problems'] if p['code'] == 'cloth_crossing')
        self.assertIn('Front and Lower back', checked['message'])
        self.assertEqual(checked['where']['seams'], [seam.id])

    def overlap_outfit(self):
        lining = self.flat_seam(0.)
        jacket = self.flat_seam(0., x=1.)
        skirt = self.flat_seam(0., x=2.)
        outfit.choose(skirt, lining, 'STILL')
        outfit.choose(skirt, jacket, 'SIMULATE')
        outfit.choose(jacket, lining, 'IGNORE')

        def overlap(limit, count):
            points = limit.simulation.positions()
            points[(points[:, 0] > .9) & (points[:, 0] < 1.3), 0] -= 1
            points[:, 2] = 0.
            return points

        with patch.object(simulate._StepLimit, 'hang', overlap, create=True):
            row = self.problem(api.simulate('Normal'), 'cloth_crossing', count=0)
        return jacket, lining, row

    def test_recovery_shows_the_crossing_even_if_the_new_active_garment_ignores_its_lining(self):
        jacket, lining, _ = self.overlap_outfit()
        context = bpy.context
        self.assertEqual(context.scene.designblender.garment, jacket)
        self.assertIn((lining, 'IGNORE'), outfit.choices(context.scene, jacket))
        self.assertTrue(check_tools.current(context, jacket))
        self.assertGreater(len(check_tools._marks[0]), 0)
        self.assertEqual(bpy.ops.designblender.select_check_finding(kind='garment_crossing'), {'FINISHED'})
        self.assertEqual(context.object, shape_object.find(jacket))
        bpy.ops.object.mode_set(mode='OBJECT')
        outfit.choose(jacket, lining, 'STILL')
        outfit.choose(jacket, lining, 'IGNORE')
        self.assertFalse(any(p['code'] == 'garment_crossing' for p in api.check()['problems']))

    def test_outfit_crossing_keeps_matching_ids_with_each_owner_in_both_replies(self):
        jacket, lining, failed = self.overlap_outfit()
        checked = next(p for p in api.check()['problems'] if p['code'] == 'garment_crossing')
        garment = store.load(jacket)
        seam, = garment.seams
        expected = dict(pieces=[p.id for p in garment.pieces], seams=[seam.id],
                        edges=[seam.a[0].edge, seam.b[0].edge])
        for row in (failed, checked):
            self.assertEqual(row['where'], expected)
            self.assertEqual(row['values']['garment'], jacket.name)
            self.assertCountEqual(row['values']['locations'],
                                  [dict(expected, garment=root.name) for root in (jacket, lining)])

    def test_fixed_patch_pocket_reports_stitches_with_designed_gaps(self):
        from pockets import coupon
        garment, mesh, points = coupon()
        points[mesh.vertex_piece == 1, 2] = 1. + mesh.chains[0].gap
        coat = store.create(bpy.context, garment)
        shape_object.show(coat, mesh, points)
        scarf = self.flat_seam(0., x=1.)
        outfit.choose(scarf, coat, 'STILL')

        def cover(limit, count):
            pose = limit.simulation.positions()
            moving = pose[:, 0] > .9
            pose[moving, 0] -= .86
            pose[moving, 2] = points[-1, 2]
            return pose

        with patch.object(simulate._StepLimit, 'hang', cover, create=True):
            failed = self.problem(api.simulate('Normal'), 'cloth_crossing', count=0)
        pocket = next(row for row in failed['values']['locations'] if row['garment'] == coat.name)
        self.assertCountEqual(pocket['seams'], [s.id for s in garment.seams])
        self.assertCountEqual(pocket['edges'], [span.edge for s in garment.seams for span in s.a + s.b])

    def test_crossing_at_a_partial_zipper_omits_edges_above_the_slider(self):
        root = self.flat_seam(0., closed=.45)
        seam, = store.load(root).seams

        def folded(limit, count):
            points = limit.simulation.positions()
            back = (points[:, 0] > .12) & (points[:, 0] < .25)
            points[back, 0] = .24 - points[back, 0]
            points[:, 2] = 1.
            return points

        with patch.object(simulate._StepLimit, 'hang', folded, create=True):
            failed = self.problem(api.simulate('Normal'), 'cloth_crossing', count=0)
        checked = next(p for p in api.check()['problems'] if p['code'] == 'cloth_crossing')
        for row in (failed, checked):
            self.assertEqual(row['where']['edges'], [seam.a[0].edge, seam.b[0].edge])

    def fail_after(self, reason, steps=1):
        step = simulate._StepLimit.step

        def stop(limit, dt):
            if limit.steps == steps:
                raise solver.SolverError(reason)
            step(limit, dt)

        with patch.object(simulate._StepLimit, 'step', stop):
            return api.simulate('Normal')

    def test_failure_after_a_step_keeps_solver_reason_and_last_pose(self):
        garment = self.panels()
        reason = ('A cloth triangle is too small. Each needs at least 5e-05 mm². '
                  'Remove collapsed faces or simplify the mesh.')
        row = self.problem(self.fail_after(reason), 'triangle_too_small')
        self.assertIn(reason, simulate.summary(bpy.context))
        self.assertEqual(row['message'], reason)
        self.assertEqual(row['values']['steps'], 1)
        self.assertEqual(row['values']['min_area_mm2'], 5e-5)
        self.assertNotIn('area_mm2', row['values'])
        self.assertCountEqual(row['where']['seams'], [s.id for s in garment.seams])

    def test_failure_preserves_the_last_moving_pose(self):
        self.panels(frozen=False)
        root = bpy.context.scene.designblender.garment
        initial = shape_object.read(shape_object.find(root)).positions
        read = simulate._StepLimit.positions
        poses = []

        def watch(limit):
            positions = read(limit)
            poses.append(positions.copy())
            return positions

        with patch.object(simulate._StepLimit, 'positions', watch):
            row = self.problem(self.fail_after('Stopped between poses', steps=8), 'failed')
        self.assertEqual(row['values']['steps'], 8)
        saved = shape_object.read(shape_object.find(root)).positions
        self.assertGreater(np.max(np.abs(saved - initial)), 1e-5)
        np.testing.assert_allclose(saved, poses[-1], atol=1e-7, rtol=0.)

    def test_short_ui_report_does_not_replace_solver_details(self):
        self.panels()
        for problem in ('crossing', 'coplanar overlap', 'clearance'):
            with self.subTest(problem=problem):
                reason = f'surface checkpoint refused: seed {problem} faces 12 / 33'
                row = self.problem(self.fail_after(reason), 'failed')
                self.assertEqual(row['message'], reason)
                self.assertIn(problem, simulate.summary(bpy.context))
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

    def test_timeout_before_first_step_knows_setup_joined_the_seam(self):
        root = self.flat_seam(.004)
        initial = shape_object.read(shape_object.find(root)).positions
        row = self.problem(self.timeout(), 'timeout', count=0)
        self.assertEqual(row['values']['steps'], 0)
        self.assertEqual(row['values']['max_gap_mm'], 0.)
        self.assertIn('input pose', row['message'])
        np.testing.assert_allclose(shape_object.read(shape_object.find(root)).positions, initial, atol=1e-7)

    def test_fully_open_zipper_on_another_garment_has_no_stitches(self):
        other = self.flat_seam(.086, closed=0., x=2.)
        self.panels(gap=0., frozen=False)
        for mode in ('STILL', 'SIMULATE'):
            with self.subTest(mode=mode):
                outfit.choose(bpy.context.scene.designblender.garment, other, mode)
                row = self.problem(self.timeout(), 'timeout', count=0)
                self.assertEqual(row['where']['seams'], [])

    def test_zipper_omits_the_yoke_beyond_the_slider(self):
        root = self.flat_seam(.037, closed=1/3)
        garment = store.load(root)
        seam, = garment.seams
        for mode in ('SIMULATE', 'STILL'):
            with self.subTest(mode=mode):
                if mode == 'STILL':
                    self.panels(gap=0., frozen=False, x=2.)
                    outfit.choose(bpy.context.scene.designblender.garment, root, mode)
                row = self.problem(self.timeout(), 'timeout', count=1)
                gap, = row['values']['seam_gaps']
                self.assertEqual(gap['name'], 'Front and Lower back')
                self.assertEqual(gap['pieces'], [p.id for p in garment.pieces[:2]])
                self.assertEqual(row['where']['edges'], [seam.a[0].edge, seam.b[0].edge])
                self.assertAlmostEqual(gap['gap_mm'], 37., places=4)

    def timeout_at_step(self, steps):
        # Hold the worker inside the last allowed step until polling requests
        # a stop. The worker publishes that pose before returning.
        start, step = simulate.Runner._run, simulate._StepLimit.step
        reached = threading.Event()

        def run(runner, *args):
            def advance(limit, dt):
                step(limit, dt)
                if limit.steps == steps:
                    reached.set()
                    runner._stopping.wait()

            with patch.object(simulate._StepLimit, 'step', advance):
                start(runner, *args)

        with patch.object(simulate.Runner, '_run', run), patch.object(simulate, 'time') as clock:
            clock.monotonic.side_effect = lambda: 2. if reached.is_set() else 0.
            clock.sleep = time.sleep
            return api.simulate('Normal', timeout_s=1, max_steps=steps+1)

    def test_moving_timeout_reports_progress(self):
        self.panels(frozen=False)
        row = self.problem(self.timeout_at_step(16), 'timeout')
        self.assertEqual(row['values']['steps'], 16)
        self.assertTrue(all(g['closing'] is True for g in row['values']['seam_gaps']))

    def test_frozen_timeout_reports_no_progress(self):
        self.panels()
        row = self.problem(self.timeout_at_step(243), 'timeout')
        self.assertEqual(row['values']['steps'], 243)
        self.assertTrue(all(g['closing'] is False for g in row['values']['seam_gaps']))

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
