# SPDX-License-Identifier: Apache-2.0
import copy
import math
from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender import solver
from designblender.blender import fit, sansar_export, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing
from designblender.export import sansar_glb
from held_bands import cuff, cylinder, skirt
from samples import add_rectangle
from small_details import pattern
from test_folds import strip
from designblender.solver.sansar_clothfit import _search_radius

STEP = 1 / 120


class RestSizeTest(unittest.TestCase):
    def compare(self, garment, mesh, data, factor, bodies=(), grab=False):
        scaled = copy.deepcopy(garment)
        editing.scale_garment(scaled, factor)
        fresh_mesh = meshing.build(scaled, cdt)
        np.testing.assert_array_equal(fresh_mesh.triangles, mesh.triangles)
        fresh, _ = solver.cloth_input(scaled, fresh_mesh, data.positions)
        np.testing.assert_allclose(fresh.metric, data.metric * factor, atol=1e-14)
        fresh.locked = data.locked.copy()
        for a, b in zip(fresh.holds, data.holds):
            # Continuing a drape keeps its band frames through hold_record.
            a.reference[:] = b.reference
            a.across[:] = b.across
        live = solver.backend().start(data, bodies, 0.0)
        other = solver.backend().start(fresh, bodies, 0.0)
        try:
            before = live.positions()
            np.testing.assert_allclose(other.positions(), before, atol=1e-12)
            self.assertAlmostEqual(live.set_rest_scale(factor), factor, places=12)
            np.testing.assert_array_equal(live.positions(), before)
            if grab:
                vertices = np.flatnonzero(~data.locked)[:4]
                targets = before[vertices] + (0, 0, .015)
                live.grab(vertices, targets)
                other.grab(vertices, targets)
            for step in range(120):
                live.step(STEP)
                other.step(STEP)
                np.testing.assert_allclose(live.positions(), other.positions(), rtol=0, atol=2e-7,
                                           err_msg=f"fresh scaled pattern differs at step {step}")
            self.assertEqual(live.sewn(), other.sewn())
        finally:
            live.close()
            other.close()

    def test_live_rest_matches_fresh_scaled_pattern_with_mass_grain_and_mixed_fabrics(self):
        g = document.new_garment('Two fabrics')
        g.particle_distance = .025
        a, b = [add_rectangle(g, name, .15, .15) for name in ('Cotton', 'Silk')]
        silk = copy.deepcopy(g.fabrics[0])
        silk.id = g.new_id('fabric')
        silk.density *= .3
        silk.bend_warp *= .2
        silk.bend_weft *= .4
        g.fabrics.append(silk)
        b.fabric, b.grain = silk.id, .6
        mesh = meshing.build(g, cdt)
        for factor in (.7, 1.3):
            positions = np.column_stack([mesh.rest * factor, np.ones(len(mesh.rest))])
            positions[mesh.vertex_piece == 1, 0] += .3
            data, _ = solver.cloth_input(g, mesh, positions)
            data.locked[:] = mesh.rest[:, 1] == mesh.rest[:, 1].max()
            with self.subTest(factor=factor):
                self.compare(g, mesh, data, factor, grab=True)

    def test_live_rest_matches_fresh_scaled_folds_and_open_and_welded_seams(self):
        for kind, gap in (('line', 0), ('seam', 0), ('seam', .006)):
            with self.subTest(kind=kind, gap=gap):
                g, mesh, data = strip(kind, angle=math.pi / 3, gap=gap, distance=.02)
                self.compare(g, mesh, data, 1.05)

    def test_live_rest_matches_fresh_scaled_held_bands(self):
        g, mesh, data, body = cuff()
        g.attachments[0].region = 'wrists'
        self.compare(g, mesh, data, 1.03, [body])

    def test_anchored_band_follows_the_resized_contact_clearance(self):
        g = document.new_garment('Band clearance')
        g.particle_distance = .008
        p = add_rectangle(g, 'Panel', .08, .08)
        g.attachments.append(document.Attachment(g.new_id('attachment'), 'other',
                                                 [document.Span(p.outline[2].id)]))
        mesh = meshing.build(g, cdt)
        positions = np.column_stack([mesh.rest - .04, np.full(len(mesh.rest), 1.503)])
        data, _ = solver.cloth_input(g, mesh, positions)
        sim = solver.backend().start(data, [cylinder()], gravity=0)
        try:
            for _ in range(120):
                sim.step(STEP)
            before = sim.positions()[data.holds[0].vertices, 2].mean()
            sim.set_rest_scale(1.5)
            for _ in range(240):
                sim.step(STEP)
            after = sim.positions()[data.holds[0].vertices, 2].mean()
        finally:
            sim.close()
        editing.scale_garment(g, 1.5)
        mesh = meshing.build(g, cdt)
        fresh, _ = solver.cloth_input(g, mesh, positions)
        radius = .5 * _search_radius(fresh)
        thickness = g.fabrics[0].thickness
        skin = min(.0025, .55 * radius, radius - thickness - .000501)
        expected = 1.5 + skin + thickness / 2 + .0005
        self.assertGreater(after - before, .0003)
        self.assertAlmostEqual(after, expected, delta=.0001)

    def test_live_rest_matches_fresh_scaled_hole_dart_and_different_particle_distances(self):
        g = pattern('dart20', .03)
        piece = g.pieces[0]
        hole = lines.add_rectangle(g, piece.id, (.20, .20), (.26, .26))
        lines.set_hole(g, [hole], True)
        g.seams.append(document.Seam(g.new_id('seam'), [document.Span(piece.outline[1].id)],
                                     [document.Span(piece.outline[2].id, 1, 0)]))
        other = add_rectangle(g, 'Frozen pocket', .1, .12)
        other.particle_distance, other.state = .02, 'frozen'
        mesh = meshing.build(g, cdt)
        positions = np.column_stack([mesh.rest * .9, np.ones(len(mesh.rest))])
        positions[:, 2] += .03 * np.sin(mesh.rest[:, 0] * 10) * np.cos(mesh.rest[:, 1] * 7)
        positions[mesh.vertex_piece == 1, 0] += .5
        data, _ = solver.cloth_input(g, mesh, positions)
        self.compare(g, mesh, data, .9)

    def test_frozen_shape_stays_fixed_while_its_rest_size_changes(self):
        g = document.new_garment('Frozen and free')
        g.particle_distance = .02
        a, b = [add_rectangle(g, name, .1, .1) for name in ('Frozen', 'Free')]
        a.state = 'frozen'
        mesh = meshing.build(g, cdt)
        positions = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
        own = mesh.vertex_piece == 1
        positions[own, :2] *= .7
        positions[own, 0] += .3
        data, _ = solver.cloth_input(g, mesh, positions)
        live = solver.backend().start(data, gravity=0)
        try:
            before = live.positions()
            self.assertAlmostEqual(live.set_rest_scale(.7), .7)
            for _ in range(60):
                live.step(STEP)
            np.testing.assert_array_equal(live.positions()[data.locked], before[data.locked])
        finally:
            live.close()

    def test_live_rest_matches_fresh_contact_gaps_at_a_short_corner(self):
        g = pattern('clipped', .02)
        mesh = meshing.build(g, cdt)
        positions = np.column_stack([mesh.rest * .3, np.ones(len(mesh.rest))])
        data, _ = solver.cloth_input(g, mesh, positions)
        self.compare(g, mesh, data, .3)

    def test_shrinking_stops_at_twenty_percent_principal_stretch(self):
        g = document.new_garment('Tight cloth')
        g.particle_distance = .025
        add_rectangle(g, 'Panel', .1, .1)
        mesh = meshing.build(g, cdt)
        data, _ = solver.cloth_input(g, mesh, np.column_stack([mesh.rest, np.ones(len(mesh.rest))]))
        live = solver.backend().start(data, gravity=0)
        try:
            before = live.positions()
            allowed = live.set_rest_scale(.3)
            self.assertAlmostEqual(allowed, 1 / 1.20, places=10)
            self.assertAlmostEqual(live.stretch(), 1.20, places=10)
            np.testing.assert_array_equal(live.positions(), before)
            self.assertGreater(live.set_rest_scale(1.2), allowed)
        finally:
            live.close()

    def test_one_stretched_spot_does_not_keep_the_garment_from_shrinking(self):
        g = document.new_garment('Pulled at one point')
        g.particle_distance = .01
        add_rectangle(g, 'Panel', .2, .2)
        mesh = meshing.build(g, cdt)
        positions = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
        corner = np.argmax(mesh.rest.sum(1))
        positions[corner, :2] += .007
        data, _ = solver.cloth_input(g, mesh, positions)
        live = solver.backend().start(data, gravity=0)
        try:
            self.assertAlmostEqual(live.set_rest_scale(.9), .9)
        finally:
            live.close()

    def test_untouched_or_unit_fit_is_bitwise_identical(self):
        g, mesh, data, body = skirt(distance=.04)
        a = solver.backend().start(data, [body])
        b = solver.backend().start(data, [body])
        try:
            for _ in range(120):
                b.set_rest_scale(1)
                a.step(STEP)
                b.step(STEP)
                np.testing.assert_array_equal(a.positions(), b.positions())
        finally:
            a.close()
            b.close()

    def test_invalid_fit_values_change_nothing(self):
        _, _, data = strip('line', distance=.02)
        sim = solver.backend().start(data, gravity=0)
        try:
            before = sim.positions()
            for factor in (0, -.1, .299, 1.501, float('nan'), float('inf')):
                with self.assertRaisesRegex(solver.SolverError, 'Fit must be between'):
                    sim.set_rest_scale(factor)
                np.testing.assert_array_equal(sim.positions(), before)
        finally:
            sim.close()
        self.assertEqual(sim.stretch(), 0)


class KeepFitTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_keep_uses_drape_center_in_garment_frame_and_preserves_frozen_shape(self):
        g = document.new_garment('Offset garment')
        a = add_rectangle(g, 'Frozen', .1, .1)
        a.state = 'frozen'
        a.placement = document.Placement(location=(.2, .3, .8))
        root = store.create(bpy.context, g)
        root.matrix_world = Matrix.Translation((2, -1, .4)) @ Matrix.Rotation(.6, 4, 'Y')
        bpy.context.view_layer.update()
        obj = shape_object.sync(root, g)
        before = shape_object.read(obj)
        own_center = (np.array(a.placement.location) + (.05, .05, 0))
        obj, after, mesh = fit.keep(root, .72)
        expected = own_center + (np.array(a.placement.location) - own_center) * .72
        np.testing.assert_allclose(after.pieces[0].placement.location, expected, atol=2e-7)
        np.testing.assert_array_equal(shape_object.read(obj).positions, before.positions)
        np.testing.assert_allclose(shape_object.read(obj).rest, before.rest * .72, atol=1e-8)
        self.assertEqual(after.pieces[0].state, 'frozen')
        self.assertEqual(after.fabrics, g.fabrics)
        self.assertAlmostEqual(after.particle_distance, g.particle_distance * .72)

    def test_export_and_saved_document_use_the_fitted_pattern(self):
        g = document.new_garment('Fitted export')
        p = add_rectangle(g, 'Panel', .1, .15)
        p.placement = document.Placement(location=(.2, .3, 1))
        root = store.create(bpy.context, g)
        shape_object.sync(root, g)
        obj, garment, mesh = fit.keep(root, .72)
        self.assertEqual(document.loads(root[store.PROPERTY]), garment)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'fit.glb')
            sansar_export.export(bpy.context, root, str(path), facing='+Y')
            _, payload = sansar_glb.verify_garment_glb(path.read_bytes())
        rest = np.asarray(payload.corner_rest).reshape(-1, 3, 3)
        lengths = np.linalg.norm(np.roll(rest, -1, axis=1) - rest, axis=2)
        expected = mesh.rest[mesh.triangles]
        expected = np.linalg.norm(np.roll(expected, -1, axis=1) - expected, axis=2)
        np.testing.assert_allclose(np.sort(lengths.ravel()), np.sort(expected.ravel()), atol=1e-8)

    def test_pattern_edit_ending_fit_keeps_the_drape_for_remeshing(self):
        g = document.new_garment('Edited during Fit')
        p = add_rectangle(g, 'Panel', .1, .15)
        p.placement = document.Placement(location=(0, 0, 1))
        root = store.create(bpy.context, g)
        obj = shape_object.sync(root, g)
        before = shape_object.read(obj)
        g.particle_distance *= 2
        store.save(root, g)
        obj, garment, mesh = fit.keep(root, .8)
        np.testing.assert_array_equal(shape_object.read(obj).positions, before.positions)
        np.testing.assert_allclose(shape_object.read(obj).rest, before.rest * .8, atol=1e-8)
        rebuilt, positions, _ = shape_object.starting_shape(root, garment)
        self.assertEqual(len(positions), len(mesh.rest))
        self.assertTrue(np.isfinite(positions).all())
