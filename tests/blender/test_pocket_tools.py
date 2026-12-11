# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from types import SimpleNamespace
import unittest

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender import solver
from designblender.blender import (
    button_mesh, drape_run, finish_armature, finished_mesh, seam_view, shape_object, shape_tools, state, stitch_mesh, store, surface_parts,
)
from designblender.blender.delaunay import cdt
from designblender.core import buttons, checks, document as d, editing, lines, meshing, sewing, stitches, surface_seams
from designblender.solver import outfit as cloth_scene
from pockets import coupon
from samples import add_rectangle


class PocketToolsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_pocket_checks_and_feedback_count_sideways_slip_like_the_solver(self):
        for side in (1, -1):
            with self.subTest(side=side):
                g, mesh, positions = coupon(side=side, frozen=True)
                own = mesh.vertex_piece == 1
                positions[own, 0] += .00204
                positions[own, 2] = 1 + side*.0005
                root = store.create(bpy.context, g)
                bpy.context.scene.designblender.garment = root
                obj = shape_object.show(root, mesh, positions)
                data, _ = solver.cloth_input(g, mesh, positions)
                sim = solver.backend().start(data, gravity=0)
                try:
                    self.assertFalse(sim.sewn())
                finally:
                    sim.close()
                finding = next(f for f in checks.run_all(g, mesh, positions) if f.kind == 'open_seam')
                self.assertEqual(finding.count, 3)
                self.assertAlmostEqual(finding.detail['max_gap'], np.hypot(.00204, mesh.chains[0].gap-.0005))
                display = seam_view.Display(root, obj, g, mesh, positions)
                self.assertEqual(display.gaps.open.sum(), 3)
                self.assertGreater(len(display.lines), 0)
                positions[own, 0] -= .00204
                positions[own, 2] = 1 + side*mesh.chains[0].gap
                display.update(obj, positions, 1, 0, False)
                self.assertFalse(display.gaps.open.any())
                finding = next(f for f in checks.run_all(g, mesh, positions) if f.kind == 'open_seam')
                self.assertEqual(finding.count, 0)
                data, _ = solver.cloth_input(g, mesh, positions)
                sim = solver.backend().start(data, gravity=0)
                try:
                    self.assertTrue(sim.sewn())
                finally:
                    sim.close()

    def test_place_unplaced_pocket_on_existing_shape_with_transformed_root(self):
        g, mesh, positions = coupon()
        g.pieces[0].placement = d.Placement(location=(0, 0, 1))
        g.pieces[1].placement = None
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        root.matrix_world = Matrix.Translation((.3, .4, .2)) @ Matrix.Rotation(.3, 4, 'Z')
        state.selection.clear()
        state.selection.add(g.pieces[1].id)
        self.assertEqual(bpy.ops.designblender.place_on_sewn_lines(), {'FINISHED'})
        saved = store.load(root)
        self.assertIsNotNone(saved.pieces[1].placement)
        mesh, positions, left_out = shape_object.starting_shape(root, saved)
        self.assertEqual(left_out, [])
        self.assertEqual(checks.check_open_seams(positions, mesh.chains).count, 0,
                         (saved.pieces[1].placement, [np.linalg.norm(positions[c.a]-positions[c.b], axis=1).tolist() for c in mesh.chains]))
        self.assertEqual(checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count, 0)

    def test_scaled_garment_keeps_physical_sewing_gap(self):
        for scale in ((3, 3, 3), (2, .7, 3)):
            with self.subTest(scale=scale):
                g, _, _ = coupon()
                g.pieces[0].placement = d.Placement(location=(0, 0, 1), rotation=(float(np.cos(.2)), float(np.sin(.2)), 0, 0))
                g.pieces[1].placement = None
                root = store.create(bpy.context, g)
                bpy.context.scene.designblender.garment = root
                root.matrix_world = Matrix.Translation((.3, .4, .2)) @ Matrix.Rotation(.3, 4, 'Z')
                root.scale = scale
                bpy.context.view_layer.update()
                state.selection.clear()
                state.selection.add(g.pieces[1].id)
                self.assertEqual(bpy.ops.designblender.place_on_sewn_lines(), {'FINISHED'})
                mesh, positions, missing = shape_object.starting_shape(root, store.load(root))
                self.assertFalse(missing)
                for chain in mesh.chains:
                    np.testing.assert_allclose(np.linalg.norm(positions[chain.a]-positions[chain.b], axis=1),
                                               chain.gap, atol=1e-6)
                for chain, attached, base, normal in surface_seams.supports(store.load(root), mesh, positions, mesh.chains):
                    np.testing.assert_allclose(positions[attached]-positions[base], normal*chain.gap, atol=1e-6)
                self.assertEqual(checks.check_open_seams(positions, mesh.chains).count, 0)

    def test_place_an_inside_lining_on_its_coat(self):
        g, mesh, positions = coupon('lining')
        g.pieces[0].placement = d.Placement(location=(0, 0, 1))
        g.pieces[1].layer = -1
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        state.selection.clear()
        state.selection.add(g.pieces[1].id)
        self.assertEqual(bpy.ops.designblender.place_on_sewn_lines(), {'FINISHED'})
        saved = store.load(root)
        self.assertEqual(saved.pieces[0].placement, g.pieces[0].placement)
        mesh, positions, _ = shape_object.starting_shape(root, saved)
        np.testing.assert_allclose(positions[mesh.vertex_piece == 1, 2], 1-mesh.chains[0].gap, atol=1e-6)
        self.assertEqual(checks.check_open_seams(positions, mesh.chains).count, 0)

    def sheet_over_a_kept_pocket(self):
        g, mesh, positions = coupon()
        g.fabrics[0].thickness = .0006
        mesh = meshing.build(g, cdt)
        positions[mesh.vertex_piece == 1, 2] = 1+mesh.chains[0].gap
        root = store.create(bpy.context, g)
        shape_object.show(root, mesh, positions)
        coat = d.new_garment('Coat')
        coat.particle_distance, coat.fabrics[0].thickness = .025, .002
        left, right = [add_rectangle(coat, name, .15, .3) for name in ('Coat left', 'Coat right')]
        coat.seams.append(d.Seam(coat.new_id('seam'), [d.Span(left.outline[1].id)], [d.Span(right.outline[3].id, 1, 0)]))
        coat_mesh = meshing.build(coat, cdt)
        start = np.column_stack((coat_mesh.rest, np.full(len(coat_mesh.rest), 1.02)))
        start[:, :2] += .05
        start[coat_mesh.vertex_piece == 1, 0] += .16
        data, _ = solver.cloth_input(coat, coat_mesh, start)
        kept = drape_run.obstacle(root).data
        return cloth_scene.combine([('Shirt', kept, True), ('Coat', data, False)]), kept, coat_mesh

    def test_thick_coat_closes_over_a_thin_kept_pocket(self):
        (data, regions), kept, coat_mesh = self.sheet_over_a_kept_pocket()
        sim = solver.backend().start(data, gravity=0)
        try:
            for step in range(720):
                if step == 360:
                    sim.set_gravity(-9.81)
                sim.step(1/120)
            self.assertTrue(sim.sewn())
            now = sim.positions()
        finally:
            sim.close()
        np.testing.assert_array_equal(now[regions[0]], kept.positions)
        self.assertEqual(checks.check_open_seams(now[regions[1]], coat_mesh.chains).count, 0)
        self.assertEqual(checks.check_cloth_crossings(now, data.triangles).count, 0)
        # It rests on the shirt and over the pocket, at its own thickness.
        coat = now[regions[1], 2]
        self.assertGreater(coat.min(), 1.002)
        self.assertLess(coat.min(), 1.003)
        self.assertGreater(coat.max(), kept.positions[:, 2].max()+.002)

    def test_unused_thick_fabric_does_not_refuse_an_outfit(self):
        g, mesh, positions = coupon()
        data, _ = solver.cloth_input(g, mesh, positions)
        other = d.new_garment('Plain')
        other.fabrics.append(replace(other.fabrics[0], id=other.new_id('fabric'), name='Wool', thickness=.004))
        add_rectangle(other, 'Sheet', .1, .1)
        other_mesh = meshing.build(other, cdt)
        root = store.create(bpy.context, other)
        shape_object.show(root, other_mesh, np.column_stack((other_mesh.rest, np.full(len(other_mesh.rest), 2.))))
        kept = drape_run.obstacle(root).data
        self.assertEqual(len(kept.fabrics), 2)
        combined, _ = cloth_scene.combine([('Coat', data, False), ('Plain', kept, True)])
        self.assertEqual(combined.thickness, data.thickness)
        # Its distance to the body follows the same fabric.
        clearances = []
        for extra in ([], kept.fabrics[1:]):
            sim = solver.backend().start(replace(data, fabrics=data.fabrics+extra), gravity=0)
            clearances.append(sim._clearance)
            sim.close()
        self.assertEqual(*clearances)

    def cut_garment(self):
        g = d.new_garment('Cut')
        g.particle_distance = .025
        front, pocket = add_rectangle(g, 'Front', .3, .3), add_rectangle(g, 'Patch pocket', .3, .1)
        ends = [editing.split_edge(g, front.outline[i].id, .5)[0] for i in (3, 1)]
        lid = lines.add_line(g, front.id, ends)
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(pocket.outline[0].id)], [d.Span(front.lines[0].edges[0].id)]))
        for piece, place in zip(g.pieces, ((0, 0, 1), (0, .15, 1.01))):
            piece.placement = d.Placement(location=place)
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        return root, lid

    def test_cut_command_names_the_pocket_and_keeps_the_garment(self):
        root, lid = self.cut_garment()
        before = root[store.PROPERTY]
        state.selection.clear()
        state.selection.add(lid)
        reports = []
        command = SimpleNamespace(report=lambda level, message: reports.append(message))
        command.change = lambda g: shape_tools.DESIGNBLENDER_OT_cut.change(command, g)
        self.assertEqual(shape_tools.DESIGNBLENDER_OT_cut.execute(command, bpy.context), {'CANCELLED'})
        self.assertIn('Patch pocket', reports[0])
        self.assertEqual(root[store.PROPERTY], before)
        bpy.context.scene.designblender_shape.sew_cut = False
        self.assertEqual(shape_tools.DESIGNBLENDER_OT_cut.execute(command, bpy.context), {'FINISHED'})
        run = SimpleNamespace()
        settings = bpy.context.scene.designblender_simulation
        settings.gravity = False
        drape_run.prepare(run, root, [], settings)
        self.assertEqual([len(run.mesh_data.pieces), run.mesh_data.chains[0].gap], [3, 0])
        # Sewing the cut afterwards would join three edges.
        g = store.load(root)
        a, b = g.pieces[0].outline, g.pieces[2].outline
        sewn = g.seams[0].b[0].edge
        loose = next(e for e in b if np.allclose(g.pieces[2].points[e.start], g.pieces[0].points[next(x for x in a if x.id == sewn).end]))
        sewing.add_seam(g, [d.Span(sewn)], [d.Span(loose.id, 1, 0)])
        store.save(root, g)
        with self.assertRaisesRegex(solver.SolverError, 'Front and Patch pocket and Front 2: .*Remove one'):
            drape_run.prepare(run, root, [], settings)

    def test_finished_thickness_stitches_buttons_and_armature_keep_pocket_surface(self):
        from blender.test_finish_armature import rigged_tubes
        g, mesh, positions = coupon()
        positions[mesh.vertex_piece == 1, 2] = 1+mesh.chains[0].gap
        patch = g.pieces[1]
        stitches.add_stitch(g, [patch.outline[i].id for i in (3, 0, 1)], offset=.002)
        button = buttons.add(g, g.pieces[0].id, (.2, .19))
        hole = buttons.add(g, patch.id, (.05, .09), buttonhole=True)
        buttons.fasten(g, [button.id], [hole.id])
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        shape_object.show(root, mesh, positions)
        obj, _ = finished_mesh.create(root, g)
        self.assertEqual(len(obj.data.vertices), len(positions))
        bpy.context.view_layer.update()
        surface_parts.refresh(root, g)
        self.assertGreater(len(stitch_mesh.find(root).data.vertices), 0)
        self.assertGreater(len(button_mesh.find(root).data.vertices), 0)
        # Put the garment beside the test rig's weighted shell, with its pocket facing out.
        rig, body = rigged_tubes()
        local = np.empty(len(obj.data.vertices)*3, np.float32)
        obj.data.vertices.foreach_get('co', local)
        points = local.reshape(-1, 3)
        theta = (points[:, 0]-.2)*4
        radius = .112+(points[:, 2]-1)
        points[:] = np.column_stack((radius*np.sin(theta), -radius*np.cos(theta), .35+points[:, 1]))
        obj.data.vertices.foreach_set('co', points.ravel())
        bpy.context.view_layer.update()
        finish_armature.attach(obj, body)
        self.assertTrue(all(v.groups for v in obj.data.vertices))
        bones = {group.index for group in obj.vertex_groups if group.name in rig.data.bones}
        self.assertTrue(all(abs(sum(g.weight for g in v.groups if g.group in bones)-1) < 1e-6 for v in obj.data.vertices))
        self.assertTrue(any(m.type == 'ARMATURE' and m.object == rig for m in obj.modifiers))

    def test_place_on_sewn_lines_leaves_unrelated_selected_pieces_unplaced(self):
        g, _, _ = coupon()
        g.pieces[0].placement = d.Placement(location=(0, 0, 1))
        g.pieces[1].placement = None
        sleeve = add_rectangle(g, 'Sleeve', .1, .2)
        sleeve.placement = None
        root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = root
        state.selection.clear()
        state.selection.update((g.pieces[1].id, sleeve.id))
        self.assertEqual(bpy.ops.designblender.place_on_sewn_lines(), {'FINISHED'})
        saved = store.load(root)
        self.assertIsNotNone(saved.pieces[1].placement)
        self.assertIsNone(saved.piece(sleeve.id).placement)
        self.assertNotIn(sleeve.id, shape_object.read(shape_object.find(root)).pieces)
