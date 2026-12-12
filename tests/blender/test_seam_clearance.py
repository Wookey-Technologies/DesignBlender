# SPDX-License-Identifier: Apache-2.0
"""Starts with small overlaps beside seams, and starters on several bodies."""
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import (animation, body, check_tools, drape_record, drape_run, finish_checks, outfit,
                                   shape_object, shape_tools, simulate, start_clearance, state, store)
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, editing, layers, lines, meshing, seam_clearance, sewing, shaping
from test_placement_tools import make_standing_body
from test_start_checks import submitted_run
from test_outfit import Run


def overlapping_bands(overlap=.0004):
    g = document.new_garment('Sewn bands')
    g.particle_distance = .04
    a = editing.add_rectangle(g, 'Leg', (0, 0), (.1, .1))
    b = editing.add_rectangle(g, 'Band', (.2, 0), (.3, .1))
    sewing.add_seam(g, [sewing.edge_span(a.outline[1].id, 0)], [sewing.edge_span(b.outline[3].id, 1)])
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    g = store.load(root)
    mesh = meshing.build(g, cdt)
    positions = np.column_stack([mesh.rest, np.zeros(len(mesh.rest))])
    own = mesh.vertex_piece == 1
    positions[own, 0] += .1 - overlap
    positions[own, 2] = positions[own, 0] - .05 + overlap / 2
    shape_object.show(root, mesh, positions)
    bpy.context.scene.designblender_simulation.gravity = False
    return root


def overlapping_outfit(mode):
    secondary = overlapping_bands()
    secondary.name = 'Secondary'
    backup = overlapping_bands()
    backup.name = 'Backup'
    primary = overlapping_bands(-.01)
    primary.name = 'Primary'
    primary.location.x = 1
    outfit.choose(primary, secondary, 'SIMULATE')
    outfit.choose(primary, backup, mode)
    if mode != 'IGNORE':
        outfit.choose(secondary, backup, 'IGNORE')
    return primary, secondary, backup


def fan(count, gap, reverse):
    """Triangles sewn around a common tip. Only the first two tips touch."""
    points = np.array([
        (0, 0), (40, 0), (gap, 40),
        (0, 0), (-gap, 40), (-40, 0),
        (-15, -15), (-55, -15), (-15, -55),
        (15, -15), (15, -55), (55, -15),
    ][:3 * count]) * .001
    rest = points.copy()
    rest[:, 0] += np.repeat(np.arange(count), 3)
    faces = np.arange(len(points)).reshape(-1, 3)
    seams = [(a[[0, 2]], b[[0, 1]]) for a, b in zip(faces, faces[1:])]
    if reverse:
        seams = [(b[::-1], a[::-1]) for a, b in reversed(seams)]
    start = np.column_stack([points, np.zeros(len(points))])
    return solver.ClothInput(start, rest, faces, rest[faces], np.zeros(len(points), bool),
                             seams, [solver.Fabric('f', 'Cotton')], np.zeros(count, int))


def assert_weld(self, data):
    sim = solver.backend().start(data, gravity=0)
    try:
        for _ in range(240):
            sim.step(1 / 120)
            if sim.sewn():
                break
        self.assertTrue(sim.sewn())
        end = sim.positions()
        for a, b in data.seams:
            np.testing.assert_array_equal(end[a], end[b])
        return end
    finally:
        sim.close()


class SeamJunctionTest(unittest.TestCase):
    def test_miniature_junction_uses_the_cloths_sewing_reserve(self):
        data = fan(3, 8, False)
        data.positions /= 16
        data.rest /= 16
        data.metric /= 16
        unit = data.working_unit()
        self.assertLess(unit, 1)
        before = data.positions.copy()
        start_clearance.prepare([('Small fan', data, False)], [])
        moved = np.linalg.norm(data.positions[[0, 3]] - before[[0, 3]], axis=1)
        np.testing.assert_allclose(moved, seam_clearance.SETBACK * unit)

    def test_touching_pair_moves_to_meet_the_other_panels_in_either_seam_order(self):
        # The other ends of the first seam start 16 mm apart or also touch.
        for count, gap in ((3, 8), (4, 8), (4, 0)):
            for reverse in (False, True):
                with self.subTest(count=count, gap=gap, reverse=reverse):
                    data = fan(count, gap, reverse)
                    start_clearance.prepare([('Fan', data, False)], [])
                    assert_weld(self, data)


class SeamClearanceBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def step(self, data, bodies):
        session = solver.backend().start(data, bodies, 0.)
        try:
            session.step(1 / 120)
        finally:
            session.close()

    def simulation(self):
        run = Run()
        self.addCleanup(simulate._stop)
        run._start(bpy.context)
        simulate._stop()
        return run

    def resize(self, run):
        drape_run.resize(run)
        bodies = [run.simulated_body] if run.simulated_body is not None else []
        start_clearance.prepare([(run.root, run.data, False)], bodies)

    def placed(self, garment, offset=0.):
        root = store.create(bpy.context, garment)
        garment = store.load(root)
        mesh = meshing.build(garment, cdt)
        positions = np.column_stack([mesh.rest, np.zeros(len(mesh.rest))])
        for i, piece in enumerate(mesh.pieces):
            positions[mesh.vertex_piece == i, :2] += garment.piece(piece).layout.position
        positions[:, 1] += offset
        return root, mesh, positions

    def read_start(self, root, mesh, positions):
        shape_object.show(root, mesh, positions)
        settings = bpy.context.scene.designblender_simulation
        settings.gravity = False
        run = SimpleNamespace()
        drape_run.prepare(run, root, [], settings)
        return run.data

    def fold_at_join(self, width=.04, *, offset=.001, depth=.001, flap=.00025, pocket=None):
        g = document.new_garment('Fold')
        g.particle_distance = .08
        a = editing.add_rectangle(g, 'Front', (-width, -.03), (0, .03))
        b = editing.add_rectangle(g, 'Side', (offset, -.03), (width + offset, .03))
        editing.add_polygon(g, 'Flap', [(-.75 * width, -.012), (-.125 * width, 0), (-.75 * width, .012)])
        sewing.add_seam(g, [sewing.edge_span(a.outline[1].id, 0)], [sewing.edge_span(b.outline[3].id, 1)])
        if pocket is not None:
            base = editing.add_rectangle(g, 'Base', (.2, -.05), (.5, .15))
            lines.add_line(g, base.id, [(.25, 0), (.35, 0)])
            patch = editing.add_rectangle(g, 'Patch', (.25, 0), (.35, .10))
            line = g.piece(base.id).lines[0].edges[0]
            sewing.add_seam(g, [sewing.edge_span(patch.outline[0].id, 0)], [sewing.edge_span(line.id, 0)])
        root, mesh, p = self.placed(g)
        bpy.context.scene.designblender.garment = root
        p[mesh.vertex_piece == 1, 2] = depth
        p[mesh.vertex_piece == 2, 2] = flap
        if pocket is not None:
            p[mesh.vertex_piece == 4, 2] = mesh.chains[-1].gap + pocket
        self.read_start(root, mesh, p)
        return root

    def escape(self, steps):
        """Pause the worker at a known pose until Esc asks it to stop."""
        run = Run()
        ready, attached = Event(), Event()
        backend = solver.backend()
        start = backend.start

        def pause():
            ready.set()
            attached.wait()
            run.runner._stopping.wait()

        def controlled_start(*args):
            session = start(*args)
            step = session.step

            def advance(seconds):
                step(seconds)
                if run.runner.steps + 1 == steps:
                    pause()

            if steps:
                attached.wait()
                session.step = advance
            else:
                pause()
            return session

        self.addCleanup(simulate._stop)
        with patch.object(backend, 'start', controlled_start):
            run._start(bpy.context)
            simulate._operator = run
            attached.set()
            while run.runner.alive() and not ready.is_set():
                time.sleep(.001)
            result = run.modal(bpy.context, SimpleNamespace(type='ESC', value='PRESS'))
        self.assertEqual(result, {'FINISHED'})
        self.assertFalse(run.runner.error, run.runner.error)
        self.assertEqual(run.runner.shown_steps, steps)

    def prepared(self, root):
        run = SimpleNamespace()
        drape_run.prepare(run, root, [], bpy.context.scene.designblender_simulation)
        self.resize(run)
        return run.data

    def test_escape_partway_through_a_narrow_seam_then_resume_and_reopen(self):
        root = self.fold_at_join(.006, offset=0, depth=.011, flap=.002)
        obj = shape_object.find(root)
        shape = shape_object.read(obj)
        uninterrupted = assert_weld(self, self.prepared(root))
        self.assertFalse(checks.check_cloth_crossings(uninterrupted, shape.triangles).count)
        self.escape(75)
        stopped = shape_object.read(obj).positions
        self.assertFalse(checks.check_cloth_crossings(stopped, shape.triangles).count)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'esc.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            for reopen in (False, True):
                if reopen:
                    bpy.ops.wm.open_mainfile(filepath=path)
                    root = state.root(bpy.context)
                data = self.prepared(root)
                a, b = data.seams[0]
                joined = seam_clearance.shared_corners(stopped, (a, b))
                self.assertTrue(checks.check_cloth_crossings(joined, data.triangles).count)
                np.testing.assert_allclose(data.positions[a] - data.positions[b], stopped[a] - stopped[b], atol=1e-8)
                end = assert_weld(self, data)
                self.assertFalse(checks.check_cloth_crossings(end, data.triangles).count)
                np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, stopped)

    def test_early_stop_counts_the_gap_across_the_fold(self):
        root = self.fold_at_join(.006, offset=0, depth=.011, flap=.002)
        self.escape(40)
        stopped = shape_object.read(shape_object.find(root)).positions
        data = self.prepared(root)
        a, b = data.seams[0]
        self.assertGreater(np.linalg.norm(stopped[a] - stopped[b], axis=1).min(), .008)
        self.assertLess(np.linalg.norm(data.positions - stopped, axis=1).max(), .003)
        end = assert_weld(self, data)
        self.assertFalse(checks.check_cloth_crossings(end, data.triangles).count)

    def test_stopped_fine_cloth_can_leave_space_for_sewing_beside_a_fixed_flap(self):
        root = self.fold_at_join(.010)
        g = store.load(root)
        g.pieces[2].state = 'frozen'
        store.save(root, g)
        obj = shape_object.find(root)
        p = shape_object.read(obj).positions
        drape_record.write(obj.data, None, p, False)
        data = self.prepared(root)
        a, b = data.seams[0]
        self.assertGreater(np.linalg.norm(data.positions[a] - data.positions[b], axis=1).max(), .010)
        np.testing.assert_array_equal(data.positions[data.locked], p[data.locked])
        end = assert_weld(self, data)
        self.assertFalse(checks.check_cloth_crossings(end, data.triangles).count)

    def test_unfinished_internal_stitch_defers_every_join(self):
        for width in (.006, .04):
            root = self.fold_at_join(width, pocket=.0015)
            before = shape_object.read(shape_object.find(root)).positions
            data = self.prepared(root)
            np.testing.assert_allclose(data.positions, before, atol=1e-8)
            self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
            self.assertFalse([f.message for f in check_tools._findings if f.count])
            sim = solver.backend().start(data, gravity=0)
            try:
                self.assertFalse(sim.sewn())
                for _ in range(240):
                    sim.step(1 / 120)
                    if sim.sewn():
                        break
                self.assertTrue(sim.sewn())
                end = sim.positions()
                a, b = data.seams[0]
                np.testing.assert_array_equal(end[a], end[b])
                self.assertFalse(checks.check_cloth_crossings(end, data.triangles).count)
            finally:
                sim.close()
            shape_object.clear(root)
        self.fold_at_join(.006, pocket=0.)
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertTrue(any(f.message.startswith('When the seam closes') for f in check_tools._findings))

    def test_outfit_refusal_and_check_mark_the_same_pieces_until_the_order_changes(self):
        root = self.fold_at_join(.006)
        root.name = 'Base'
        g = store.load(root)
        g.pieces[2].state = 'off'
        store.save(root, g)
        shape_object.show(root, *shape_object.starting_shape(root, g)[:2])
        g = document.new_garment('Overlay')
        g.particle_distance = .08
        editing.add_polygon(g, 'Flap', [(-.0045, -.012), (-.00075, 0), (-.0045, .012)])
        other, mesh, p = self.placed(g)
        p[:, 2] = .00025
        shape_object.show(other, mesh, p)
        outfit.choose(root, other, 'STILL')
        self.addCleanup(simulate._stop)
        message = 'When the seam closes, Base: Front crosses Overlay: Flap'
        outfit.order([root, other])
        run = Run()
        run._start(bpy.context)
        simulate._operator = run
        while run.runner.alive() and not run.runner.steps:
            time.sleep(.001)
        self.assertEqual(run.runner.state, 'failed')
        run.modal(bpy.context, SimpleNamespace(type='TIMER', value='NOTHING'))
        self.assertIn(message, simulate._message)
        marks = check_tools._marks[0]
        self.assertEqual(len(marks), 2)
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        finding = next(f for f in check_tools._findings if f.kind == 'garment_crossing')
        self.assertEqual(finding.message, message)
        np.testing.assert_allclose(check_tools._marks[0], marks, atol=1e-8)
        self.assertEqual(bpy.ops.designblender.select_check_finding(kind=finding.kind), {'FINISHED'})
        self.assertEqual(bpy.context.object, shape_object.find(root))
        bpy.ops.object.mode_set(mode='OBJECT')
        # With the flap underneath, layer placement can lift the front clear.
        outfit.order([other, root])
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertFalse([f.message for f in check_tools._findings if f.count])
        self.step(self.simulation().combined, [])

    def small_fold(self, width, stretch):
        root = self.fold_at_join(width)
        g = store.load(root)
        editing.scale_garment(g, .5)
        store.save(root, g)
        mesh = meshing.build(g, cdt)
        p = shape_object.read(shape_object.find(root)).positions
        p[:, 0] *= .5
        p[mesh.vertex_piece == 1, 0] += .0005
        p[:, 1] *= .5 * stretch
        shape_object.show(root, mesh, p)
        return root

    def test_join_preview_uses_the_stretched_shape_too(self):
        root = self.small_fold(.012, 2.5)
        data = self.prepared(root)
        self.assertEqual(data.working_unit(), 1.)
        with self.assertRaisesRegex(solver.SolverError, 'crossing'):
            self.step(data, [])
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertTrue(any(f.message == 'When the seam closes, Front crosses Flap' for f in check_tools._findings))

    def test_join_preview_accounts_for_a_pending_resize(self):
        root = self.fold_at_join(.006)
        root.scale = (.5,) * 3
        bpy.context.view_layer.update()
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertFalse(any(f.kind == 'cloth_crossing' and f.count for f in check_tools._findings))
        data = self.prepared(root)
        self.assertLess(data.working_unit(), 1.)
        self.step(data, [])

    def test_larger_still_garment_sets_the_sewing_scale(self):
        root = self.small_fold(.026, 1.)
        self.assertLess(self.prepared(root).working_unit(), 1.)
        g = document.new_garment('Outer')
        editing.add_rectangle(g, 'Large', (.6, -.06), (.72, .06))
        other, mesh, p = self.placed(g)
        shape_object.show(other, mesh, p)
        outfit.choose(root, other, 'STILL')
        run = self.simulation()
        self.assertEqual(run.combined.working_unit(), 1.)
        a, b = run.combined.seams[0]
        points = run.combined.positions
        self.assertGreater(np.linalg.norm(points[a] - points[b], axis=1).max(), .010)
        assert_weld(self, run.combined)

    def test_stop_beside_a_fold_sews_directly_and_after_reload(self):
        root = self.fold_at_join()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'stopped.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            for reopen in (False, True):
                if reopen:
                    bpy.ops.wm.open_mainfile(filepath=path)
                    root = state.root(bpy.context)
                run = SimpleNamespace()
                drape_run.prepare(run, root, [], bpy.context.scene.designblender_simulation)
                data = run.data
                self.assertFalse(checks.check_cloth_crossings(data.positions, data.triangles).count)
                joined = seam_clearance.shared_corners(data.positions, data.seams[0])
                self.assertTrue(checks.check_cloth_crossings(joined, data.triangles).count)
                start_clearance.prepare([(root.name, data, False)], [])
                end = assert_weld(self, data)
                np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, run.positions)
                shape_object.move(shape_object.find(root), end)
                self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
                self.assertFalse([f.message for f in check_tools._findings if f.count])

    def test_blocked_join_is_named_and_marked_again_by_check_garment(self):
        root = self.fold_at_join(width=.006)
        g = store.load(root)
        mesh, p, _ = shape_object.starting_shape(root, g)
        run = submitted_run(root, g, mesh, p)
        start_clearance.prepare(run.entries, [])
        with self.assertRaisesRegex(solver.SolverError, 'crossing') as caught:
            self.step(run.combined, [])
        message = check_tools.simulation_refusal(bpy.context, run, str(caught.exception))
        self.assertIn('When the seam closes, Front crosses Flap', message)
        self.assertIsNotNone(check_tools._marks)
        refused = check_tools._findings[0].triangles
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        finding = next(f for f in check_tools._findings if f.kind == 'cloth_crossing')
        self.assertTrue(finding.count)
        np.testing.assert_array_equal(refused, np.unique(finding.detail['face_pairs'][0]))
        self.assertIn(finding.message, message)
        self.assertIsNotNone(check_tools._marks)

    def lined_panels(self):
        g = document.new_garment('Lined')
        g.particle_distance = .05
        a = editing.add_rectangle(g, 'Front', (-.1, -.1), (.1, .1))
        b = editing.add_rectangle(g, 'Side', (.12, -.1), (.32, .1))
        sewing.add_seam(g, [document.Span(a.outline[1].id)], [document.Span(b.outline[3].id, 1, 0)])
        layers.add_layer(g, [a.id], outside=False)
        root, mesh, p = self.placed(g)
        bpy.context.scene.designblender.garment = root
        return root, mesh, p

    def test_escape_before_first_step_preserves_lining_placement_after_reload(self):
        root, mesh, p = self.lined_panels()
        lining = mesh.vertex_piece == 2
        p[lining, :2] = mesh.rest[lining] + store.load(root).pieces[0].layout.position
        obj = shape_object.show(root, mesh, p)
        bpy.context.scene.designblender_simulation.gravity = False
        self.escape(0)
        self.assertFalse(drape_record.was_draped(obj.data))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'before.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = state.root(bpy.context)
        self.assertEqual(set(self.prepared(root).layers), {-1, 0})
        self.escape(1)
        self.assertTrue(drape_record.was_draped(shape_object.find(root).data))
        self.escape(0)
        self.assertTrue(drape_record.was_draped(shape_object.find(root).data))
        self.assertFalse(self.prepared(root).layers)

    def test_unmarked_bodyless_lining_keeps_a_partly_sewn_stack_on_its_side(self):
        root, mesh, p = self.lined_panels()
        lining = mesh.vertex_piece == 2
        p[lining, :2] = mesh.rest[lining] + store.load(root).pieces[0].layout.position
        # Early files only kept a mesh. A draping edge has pulled close
        # to its shell, but the side seam to the next panel is still open.
        p[:, 2] = p[:, 0] ** 2
        p[lining, 2] -= .001 + .002 * p[lining, 1]
        self.read_start(root, mesh, p)
        obj = shape_object.find(root)
        self.assertFalse(drape_record.was_draped(obj.data))
        data = self.prepared(root)
        self.assertFalse(data.layers)
        self.step(data, [])
        p[lining, 2] += .002
        shape_object.move(obj, p)
        self.assertEqual(set(self.prepared(root).layers), {-1, 0})

    def test_stopped_lining_is_not_spread_again_while_a_side_seam_is_open(self):
        root, mesh, p = self.lined_panels()
        p[mesh.vertex_piece == 2, 2] = -.003
        first = self.read_start(root, mesh, p)
        self.assertEqual(set(first.layers), {-1, 0})
        bpy.ops.mesh.primitive_cube_add(size=.25, location=(0, 0, -1))
        surface = body.read(bpy.context, bpy.context.object)
        drape_record.write(shape_object.find(root).data, surface, p, False)
        run = SimpleNamespace()
        drape_run.prepare(run, root, [surface], bpy.context.scene.designblender_simulation)
        self.assertFalse(run.data.layers)
        np.testing.assert_array_equal(run.data.positions, first.positions)
        self.step(run.data, [surface])
        drape_record.write(shape_object.find(root).data, None, p, False)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'lining.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
            bpy.ops.wm.open_mainfile(filepath=path)
            root = state.root(bpy.context)
            drape_run.prepare(run, root, [], bpy.context.scene.designblender_simulation)
            self.assertFalse(run.data.layers)
            drape_record.clear(shape_object.find(root).data)
            drape_run.prepare(run, root, [], bpy.context.scene.designblender_simulation)
            self.assertEqual(run.data.layers, first.layers)

    def test_corner_rounding_does_not_hide_the_open_end_of_a_seam(self):
        # Blender rounds the third tip to opposite sides of 2 mm. The
        # other end of the touching seam still needs to close by 16 mm.
        for offset in (0., 1.):
            with self.subTest(offset=offset):
                g = document.new_garment('Three tips')
                g.particle_distance = .02
                a = editing.add_polygon(g, 'Right', [(0, 0), (.04, 0), (.008, .04)])
                b = editing.add_polygon(g, 'Left', [(0, 0), (-.008, .04), (-.04, 0)])
                c = editing.add_polygon(g, 'Lower', [(0, 0), (-.04, 0), (0, -.04)])
                for left, right in ((a, b), (b, c)):
                    sewing.add_seam(g, [sewing.edge_span(left.outline[2].id, 1)],
                                    [sewing.edge_span(right.outline[0].id, 0)])
                root, mesh, p = self.placed(g, offset)
                p[mesh.vertex_piece == 2, 1] -= .002
                data = self.read_start(root, mesh, p)
                start_clearance.prepare([(root, data, False)], [])
                assert_weld(self, data)

    def test_simulate_checks_both_pockets_after_sewing_offsets_on_one_surface(self):
        from pockets import coupon
        context = bpy.context
        g, mesh, p = coupon()
        p[:, 2] = 0.
        roots = []
        for name, x in (("First", -.5), ("Second", .1)):
            root = store.create(context, g)
            root.name = name
            shape_object.show(root, mesh, p + (x, 0., 0.))
            roots.append(root)
        context.scene.designblender.garment = roots[0]
        outfit.choose(*roots, 'SIMULATE')
        # The panels start clear. Sewing lifts each patch past the bottom face.
        bottom = mesh.chains[0].gap / 2
        self.assertGreater(bottom, 0.)
        bpy.ops.mesh.primitive_cube_add(size=2., location=(0., 0., 1. + bottom))
        context.scene.designblender.body = context.object
        messages = []
        run = Run()
        run.report = lambda level, text: messages.append((level, text))
        self.addCleanup(simulate._stop)
        with patch.object(finish_checks, '_surface', wraps=finish_checks._surface) as surface:
            run._start(context)
            simulate._stop()
            surface.assert_called_once()
        self.assertEqual(len(run.members), 2)
        for member in run.members:
            self.assertLess(member.positions[:, 2].max(), bottom)
            self.assertGreater(run.combined.positions[member.region, 2].max(), bottom)
            self.assertTrue(any(level == {'WARNING'} and
                                text.startswith(f'{member.root}: Cloth inside the body (Patch pocket)')
                                for level, text in messages), messages)

    def test_restart_preserves_a_patch_sewn_to_an_internal_line(self):
        g = document.new_garment('Patch')
        g.particle_distance = .025
        base = editing.add_rectangle(g, 'Base', (-.15, -.05), (.15, .15))
        lines.add_line(g, base.id, [(-.1, 0), (0, 0)])
        left = editing.add_rectangle(g, 'Left', (-.1, 0), (0, .1))
        right = editing.add_rectangle(g, 'Right', (0, 0), (.1, .1))
        sewing.add_seam(g, [sewing.edge_span(left.outline[1].id, 0)], [sewing.edge_span(right.outline[3].id, 1)])
        line = g.piece(base.id).lines[0].edges[0]
        sewing.add_seam(g, [sewing.edge_span(left.outline[0].id, 0)], [sewing.edge_span(line.id, 0)])
        root, mesh, p = self.placed(g)
        gap = mesh.chains[-1].gap
        self.assertGreater(gap, checks.MAX_SEAM_GAP)
        p[mesh.vertex_piece != 0, 2] = gap
        data = self.read_start(root, mesh, p)
        before = data.positions.copy()
        start_clearance.prepare([(root, data, False)], [])
        np.testing.assert_array_equal(data.positions, before)
        sim = solver.backend().start(data, gravity=0)
        try:
            self.assertTrue(sim.sewn())
            sim.step(1 / 120)
            np.testing.assert_allclose(sim.positions(), before, atol=1e-7)
        finally:
            sim.close()

    def strips(self, split=False, overlap=False):
        g = document.new_garment('Joined strips')
        g.particle_distance = .02
        tip = 0 if overlap else .008
        a = editing.add_polygon(g, 'Right', [(0, 0), (.04, 0), (.04, .12), (tip, .12), (0, .08), (0, .04)])
        b = editing.add_polygon(g, 'Left', [(0, 0), (0, .04), (0, .08), (-tip, .12), (-.04, .12), (-.04, 0)])
        c = editing.add_rectangle(g, 'Lower', (-.04, -.06), (0, -.02))
        left = [sewing.edge_span(a.outline[i].id, 1) for i in (5, 4, 3)]
        right = [sewing.edge_span(b.outline[i].id, 0) for i in (0, 1, 2)]
        if split:
            sewing.add_seam(g, left[:1], right[:1])
            left, right = left[1:], right[1:]
        sewing.add_seam(g, left, right)
        sewing.add_seam(g, [sewing.edge_span(b.outline[5].id, 1)], [sewing.edge_span(c.outline[2].id, 0)])
        root, mesh, p = self.placed(g)
        if overlap:
            seam = mesh.chains[0]
            for side, sign in ((seam.a, 1), (seam.b, -1)):
                p[side, 0] = sign * np.interp(p[side, 1].round(6), [0, .04, .08, .12], [0, .008, 0, -.0002])
        return self.read_start(root, mesh, p)

    def test_touching_edge_can_be_sewn_in_two_sections(self):
        whole, split = self.strips(), self.strips(split=True)
        np.testing.assert_array_equal(whole.positions, split.positions)
        for data in (whole, split):
            start_clearance.prepare([('Strips', data, False)], [])
        np.testing.assert_array_equal(whole.positions, split.positions)
        assert_weld(self, split)

    def test_overlap_and_touching_corner_clear_in_one_start(self):
        data = self.strips(overlap=True)
        self.assertGreater(checks.check_cloth_crossings(data.positions, data.triangles).count, 0)
        start_clearance.prepare([('Strips', data, False)], [])
        self.assertEqual(checks.check_cloth_crossings(data.positions, data.triangles).count, 0)
        assert_weld(self, data)

    def test_simulate_secondary_uses_the_primary_ignore_choice(self):
        primary, secondary, backup = overlapping_outfit('IGNORE')
        self.assertEqual(dict(outfit.choices(bpy.context.scene, secondary))[backup], 'STILL')
        for order in ([primary, secondary, backup], [secondary, primary, backup], [secondary, backup, primary]):
            with self.subTest(order=[r.name for r in order]):
                outfit.order(order)
                with patch.object(shape_object, 'starting_shape', wraps=shape_object.starting_shape) as start:
                    run = self.simulation()
                self.assertEqual([call.args[0] for call in start.call_args_list],
                                 [r for r in order if r != backup])
                self.assertEqual({m.root for m in run.members}, {primary.name, secondary.name})
                self.assertEqual(checks.check_cloth_crossings(run.combined.positions, run.combined.triangles).count, 0)
                self.step(run.combined, [])

    def test_simulate_secondary_checks_the_actual_still_and_moving_participants(self):
        primary, secondary, backup = overlapping_outfit('STILL')
        before = shape_object.read(shape_object.find(secondary)).positions
        for mode in ('STILL', 'SIMULATE'):
            with self.subTest(mode=mode):
                outfit.choose(primary, backup, mode)
                run = self.simulation()
                member = next(m for m in run.members if m.root == secondary.name)
                np.testing.assert_array_equal(member.data.positions, before)
                self.assertGreater(checks.check_cloth_crossings(member.data.positions, member.data.triangles).count, 0)

    def test_animation_secondary_uses_the_primary_ignore_choice(self):
        primary, secondary, backup = overlapping_outfit('IGNORE')
        self.assertEqual(dict(outfit.choices(bpy.context.scene, secondary))[backup], 'STILL')
        settings = bpy.context.scene.designblender_simulation
        settings.start_frame, settings.end_frame = 1, 2
        with patch.object(shape_object, 'starting_shape', wraps=shape_object.starting_shape) as start:
            job = animation.Job(bpy.context)
        message = None
        try:
            self.assertEqual([call.args[0] for call in start.call_args_list], [secondary, primary])
            self.assertEqual({m.root for m in job.members}, {primary, secondary})
            for member in job.members:
                self.assertEqual(checks.check_cloth_crossings(member.data.positions, member.data.triangles).count, 0)
            while message is None:
                message = job.tick(bpy.context)
                time.sleep(.002)
            self.assertTrue(message.startswith('Animation complete'), message)
        finally:
            job.close(message or 'Stopped')

    def test_animation_secondary_checks_the_actual_moving_participants(self):
        primary, secondary, backup = overlapping_outfit('SIMULATE')
        before = shape_object.read(shape_object.find(secondary)).positions
        settings = bpy.context.scene.designblender_simulation
        settings.start_frame, settings.end_frame = 1, 2
        job = animation.Job(bpy.context)
        try:
            member = next(m for m in job.members if m.root == secondary)
            np.testing.assert_array_equal(member.data.positions, before)
            self.assertGreater(checks.check_cloth_crossings(member.data.positions, member.data.triangles).count, 0)
        finally:
            job.close('Stopped')

    def test_animation_reports_a_solver_refusal_before_the_first_frame(self):
        overlapping_outfit('IGNORE')
        settings = bpy.context.scene.designblender_simulation
        settings.start_frame, settings.end_frame = 1, 2
        runner = Mock(state='failed', error='The cloth crosses the body.')
        runner.submit_frame.side_effect = solver.SolverError('The animation has stopped. Simulate it again.')
        runner.take_frame.return_value = None
        with patch.object(animation, 'Runner', return_value=runner):
            job = animation.Job(bpy.context)
        try:
            names = ' and '.join(member.root.name for member in job.participants)
            self.assertEqual(job.tick(bpy.context), f'Stopped: {names}: The cloth crosses the body.')
            self.assertEqual(job.completed, 0)
        finally:
            job.close('Stopped')
        runner.stop.assert_called_once()

    def test_small_overlap_opens_without_changing_the_pattern_or_the_shape(self):
        root = overlapping_bands()
        before = root[store.PROPERTY]
        obj = shape_object.find(root)
        saved = shape_object.read(obj).positions.copy()
        run = SimpleNamespace()
        drape_run.prepare(run, root, [], bpy.context.scene.designblender_simulation)
        self.assertGreater(checks.check_cloth_crossings(run.data.positions, run.data.triangles).count, 0)
        self.resize(run)
        self.assertEqual(checks.check_cloth_crossings(run.data.positions, run.data.triangles).count, 0)
        self.assertEqual(root[store.PROPERTY], before)
        np.testing.assert_array_equal(shape_object.read(obj).positions, saved)
        self.step(run.data, [])

    def test_deep_crossing_keeps_the_existing_refusal_and_mark(self):
        root = overlapping_bands(.025)
        run = SimpleNamespace()
        drape_run.prepare(run, root, [], bpy.context.scene.designblender_simulation)
        before = run.data.positions.copy()
        self.resize(run)
        np.testing.assert_array_equal(run.data.positions, before)
        with self.assertRaisesRegex(solver.SolverError, 'surface checkpoint refused') as caught:
            self.step(run.data, [])
        submitted = submitted_run(root, run.garment, run.mesh_data, run.positions)
        message = check_tools.simulation_refusal(bpy.context, submitted, str(caught.exception))
        self.assertIn('Leg crosses Band', message)
        self.assertGreater(len(check_tools._marks[0]), 0)

    def test_clear_start_positions_are_bit_identical(self):
        root = overlapping_bands(-.01)
        run = SimpleNamespace()
        drape_run.prepare(run, root, [], bpy.context.scene.designblender_simulation)
        before = run.data.positions.tobytes()
        self.resize(run)
        self.assertEqual(run.data.positions.tobytes(), before)

    def test_animation_also_opens_the_starting_overlap(self):
        root = overlapping_bands()
        saved = root[store.PROPERTY]
        settings = bpy.context.scene.designblender_simulation
        settings.start_frame, settings.end_frame = 1, 2
        job = animation.Job(bpy.context)
        message = None
        try:
            self.assertEqual(checks.check_cloth_crossings(job.data.positions, job.data.triangles).count, 0)
            while message is None:
                message = job.tick(bpy.context)
                time.sleep(.002)
            self.assertTrue(message.startswith('Animation complete'), message)
            self.assertEqual(root[store.PROPERTY], saved)
        finally:
            job.close(message or 'Stopped')

    def test_cut_band_above_darts_starts_on_a_curved_body(self):
        """The cut edge is sewn back to itself, but the darts give one side other points."""
        target = make_standing_body()
        bpy.context.view_layer.objects.active = target
        target.select_set(True)
        target.data.remesh_voxel_size = .02
        bpy.ops.object.voxel_remesh()
        bpy.context.scene.designblender.body = target
        g = document.new_garment('Panel')
        g.particle_distance = .02
        g.guides = [document.Guide('guide-1', 'Torso', (0, 0, .85), (1, 0, 0, 0), .6, .2, .2)]
        panel = editing.add_rectangle(g, 'Panel', (-.2, 0), (.2, .4))
        panel.placement = document.Placement(guide='guide-1', around=0., height=0., wrap=1.)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        g = store.load(root)
        shape_object.sync(root, g)
        panel = g.pieces[0]
        left, right = panel.outline[3], panel.outline[1]
        line = lines.add_line(g, panel.id, [(left.id, .12), (right.id, .88)])
        state.selection.clear()
        state.selection.add(line)
        command = SimpleNamespace(sew=True, sources=[])
        shape_tools.DESIGNBLENDER_OT_cut.change(command, g)
        shape = shape_object.cut_shape(root, g, command.sources)
        store.save(root, g)
        shape_object.show(root, *shape)
        g = store.load(root)
        lower = min(g.pieces, key=lambda p: min(y for _, y in p.points.values()))
        top = max(lower.outline, key=lambda e: lower.points[e.start][1] + lower.points[e.end][1])
        shaping.add_dart(g, top.id, .4, .02, .1)
        store.save(root, g)
        bpy.context.scene.designblender_simulation.gravity = False
        run = SimpleNamespace()
        surface = body.read(bpy.context, target)
        drape_run.prepare(run, root, [surface], bpy.context.scene.designblender_simulation)
        self.assertIs(run.simulated_body, surface)
        before = run.data.positions.copy()
        self.assertGreater(checks.check_cloth_crossings(before, run.data.triangles).count, 0)
        run = self.simulation()
        self.assertIs(run.simulated_body, surface)
        self.assertEqual(checks.check_cloth_crossings(run.data.positions, run.data.triangles).count, 0)
        self.assertEqual(checks.check_surface_crossings(run.data.positions, run.data.triangles,
            surface.positions, surface.triangles).count, 0)
        self.assertLess(np.linalg.norm(run.data.positions - before, axis=1).max(), .002)
        self.step(run.data, run.bodies)

    def test_starters_start_clear_on_other_body_widths_and_facings(self):
        for kind, width, facing, setting in (('trousers', 1., 1, 'AUTO'), ('trousers', 1.25, -1, 'AUTO'),
                                             ('trousers', .8, -1, 'NEG_Y'), ('scarf', 1.25, -1, 'AUTO')):
            with self.subTest(kind=kind, width=width, facing=facing, setting=setting):
                bpy.ops.object.select_all(action='DESELECT')
                target = make_standing_body(facing_y=facing)
                for vertex in target.data.vertices:
                    vertex.co.x *= width
                    vertex.co.y *= width
                bpy.context.view_layer.objects.active = target
                target.select_set(True)
                target.data.remesh_voxel_size = .02
                bpy.ops.object.voxel_remesh()
                bpy.context.scene.designblender.body = target
                bpy.context.scene.designblender_placement.facing = setting
                self.assertEqual(bpy.ops.designblender.add_starter(kind=kind), {'FINISHED'})
                root = state.root(bpy.context)
                garment = store.load(root)
                mesh, positions, _ = shape_object.starting_shape(root, garment)
                data, _ = solver.cloth_input(garment, mesh, positions)
                surface = body.read(bpy.context, target)
                self.assertEqual(checks.check_cloth_crossings(data.positions, data.triangles).count, 0)
                self.assertEqual(checks.check_surface_crossings(data.positions, data.triangles,
                    surface.positions, surface.triangles).count, 0)
                if kind == 'trousers':
                    front = [garment.piece(p).name.startswith('Front') for p in mesh.pieces]
                    front = np.array(front)[mesh.vertex_piece]
                    self.assertGreater((data.positions[front, 1].mean() - data.positions[~front, 1].mean()) * facing, 0)
                self.step(data, [surface])
                for obj in list(bpy.context.scene.objects):
                    bpy.data.objects.remove(obj, do_unlink=True)


if __name__ == '__main__':
    unittest.main()
