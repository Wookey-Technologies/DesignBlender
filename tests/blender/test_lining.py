# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Vector

import designblender
from animation_samples import playback
from designblender import solver
from designblender.blender import (animation_cache, body, button_mesh, cloth_drag, finish_animation, finished_mesh,
                                   fold_tools, game_mesh, layer_tools, pin_view, shape_object, state, store)
from designblender.core import buttons, checks, document as d, editing, finish, layers, lines, pins, placement, quads, sewing, starters
from designblender.export import sansar, sansar_v2


class LiningTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        state.selection.clear()
        self.g = d.new_garment('Double cloth')
        self.g.particle_distance = .023
        self.p = editing.add_rectangle(self.g, 'Panel', (-.09, -.09), (.09, .09))
        self.p.placement = d.Placement()

    def install(self):
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        state.selection.add(self.p.id)

    def add(self, outside):
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        with bpy.context.temp_override(area=area):
            op = bpy.ops.designblender.add_layer_outside if outside else bpy.ops.designblender.add_layer_inside
            return op()

    def shape(self):
        return shape_object.read(shape_object.find(self.root))

    def reset(self):
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        with bpy.context.temp_override(area=area):
            self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})

    def simulate(self, collider=None, steps=1):
        g = store.load(self.root)
        mesh, start, _ = shape_object.starting_shape(self.root, g)
        data, _ = solver.cloth_input(g, mesh, start)
        sim = solver.backend().start(data, [collider] if collider else [], gravity=0)
        try:
            for _ in range(steps):
                sim.step(1/120)
            self.assertTrue(sim.sewn())
            return mesh, sim.positions()
        finally:
            sim.close()

    def test_miniature_lining_keeps_its_lift_on_reset_and_sews(self):
        editing.scale_garment(self.g, 1 / 8)
        self.g.fabrics[0].thickness /= 32
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        gap = 1.5 * self.g.fabrics[0].thickness + .002 / 32
        self.assertAlmostEqual(store.load(self.root).pieces[1].placement.location[2], -gap)
        shape = self.shape()
        np.testing.assert_allclose(shape.positions[shape.vertex_piece == 1, 2], -gap)
        self.reset()
        shape = self.shape()
        np.testing.assert_allclose(shape.positions[shape.vertex_piece == 1, 2], -gap)
        self.simulate()

    def test_miniature_lining_keeps_its_layer_until_the_side_seam_closes(self):
        g, p = self.g, self.p
        q = editing.add_rectangle(g, 'Side', (.09, -.09), (.27, .09))
        q.placement = d.Placement(location=(.18, 0., 0.))
        sewing.add_seam(g, [d.Span(p.outline[1].id)], [d.Span(q.outline[3].id, 1, 0)])
        editing.scale_garment(g, 1 / 8)
        (lining,), _ = layers.add_layer(g, [p.id], outside=False)
        lining.placement = d.Placement(location=(0., 0., -.0001))
        self.install()
        mesh, points, _ = shape_object.starting_shape(self.root, g)
        side = mesh.vertex_piece == 1
        for gap, open_seam in ((.0001, True), (.00004, False)):
            placed = points.copy()
            placed[side, 0] += gap
            data, _ = solver.cloth_input(g, mesh, placed)
            self.assertEqual(bool(data.layers), open_seam)

    def test_hand_edited_face_on_unselected_panel_stays_intact(self):
        q = editing.add_rectangle(self.g, 'Other', (.4, -.09), (.58, .09))
        q.placement = d.Placement(location=(.5, 0., 0.))
        self.install()
        obj = shape_object.sync(self.root, self.g)
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            own = bm.verts.layers.int[shape_object._PIECE]
            face = next(f for f in bm.faces if f.verts[0][own] == 1 and not any(v.is_boundary for v in f.verts))
            bmesh.ops.poke(bm, faces=[face])['verts'][0].co.z = .015
            bm.to_mesh(obj.data)
        finally:
            bm.free()
        before = self.shape()
        self.assertEqual(self.add(True), {'CANCELLED'})
        self.assertEqual(store.load(self.root), self.g)
        self.assertEqual(state.selection, {self.p.id})
        np.testing.assert_array_equal(self.shape().positions, before.positions)
        np.testing.assert_array_equal(self.shape().triangles, before.triangles)

    def test_fold_and_its_copy_reset_together(self):
        lid = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .33), (self.p.outline[2].id, .67)])
        self.install()
        shape_object.sync(self.root, self.g)
        fold_tools.fold(bpy.context, [lid], math.pi/3, other_side=True)
        self.assertEqual(self.add(True), {'FINISHED'})
        before = self.shape()
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        with bpy.context.temp_override(area=area):
            self.assertEqual(bpy.ops.designblender.reset_placement(), {'CANCELLED'})
        np.testing.assert_array_equal(self.shape().positions, before.positions)
        state.selection.add(self.p.id)
        self.reset()
        g = store.load(self.root)
        self.assertEqual(fold_tools.fold_sides(self.root), {p.lines[0].id: True for p in g.pieces})
        shape = self.shape()
        for i, p in enumerate(g.pieces):
            self.assertAlmostEqual(p.lines[0].fold.angle, math.pi/3)
            self.assertGreater(np.ptp(shape.positions[shape.vertex_piece == i, 2]), .04)

    def test_third_layer_sews_to_middle_even_when_original_edge_is_selected(self):
        self.install()
        for index in (0, 2):
            state.selection.clear()
            state.selection.add(self.p.outline[index].id)
            self.assertEqual(self.add(True), {'FINISHED'})
        mesh, _ = self.simulate()
        self.assertEqual([(mesh.vertex_piece[c.a[0]], mesh.vertex_piece[c.b[0]]) for c in mesh.chains],
                         [(0, 1), (1, 2)])

    def test_short_corner_line_between_two_sewn_edges_starts(self):
        t = .015 / .18
        lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, t), (self.p.outline[-1].id, 1-t)])
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        mesh, _ = self.simulate()
        paths = [mesh.edge_vertices[p.lines[0].edges[0].id] for p in store.load(self.root).pieces]
        self.assertGreater(max(map(len, paths)), 2)

    def test_equal_numbers_still_make_a_manifold_panel(self):
        self.p.pressure = 20.
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        g = store.load(self.root)
        g.pieces[1].layer = g.pieces[0].layer
        store.save(self.root, g)
        mesh, x = self.simulate()
        sansar.prepare(g, mesh, x)
        with self.assertRaisesRegex(editing.EditError, 'different numbers'):
            layers.add_layer(g, [self.p.id], outside=True)

    def test_narrow_strap_keeps_fold_segments_when_sewn(self):
        self.g = d.new_garment('Strap')
        self.g.particle_distance = .02
        self.p = editing.add_rectangle(self.g, 'Strap', (-.08, -.01), (.08, .01))
        self.p.placement = d.Placement()
        lid = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        lines.set_fold(self.g, [lid], math.pi/3)
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        mesh, _ = self.simulate()
        edges = finish._edges(mesh.triangles)
        for p in store.load(self.root).pieces:
            path = mesh.edge_vertices[p.lines[0].edges[0].id]
            for a, b in zip(path, path[1:]):
                self.assertEqual(len(edges[tuple(sorted((a, b)))]), 2)

    def test_mirror_sewing_switch_controls_second_armhole(self):
        for enabled in (False, True):
            bpy.context.scene.designblender_mirror_sewing = enabled
            self.g = starters.draft_sleeveless_top()
            self.g.particle_distance = .04
            self.p = self.g.pieces[0]
            self.install()
            edge = self.p.outline[2].id
            state.selection.clear()
            state.selection.add(edge)
            self.assertEqual(self.add(False), {'FINISHED'})
            joins = store.load(self.root).seams[len(self.g.seams):]
            self.assertEqual([s.a[0].edge for s in joins], [edge, self.p.symmetry[edge]] if enabled else [edge])

    def test_reversed_zipper_between_duplicates_is_not_a_layer_join(self):
        q, = editing.duplicate_pieces(self.g, [self.p.id], (.4, 0))
        q.placement = d.Placement(location=(.18, 0., 0.), rotation=(0., 0., 0., 1.))
        q.layer = 1
        s = sewing.add_seam(self.g, [d.Span(self.p.outline[1].id)], [d.Span(q.outline[1].id, 1., 0.)])
        sewing.set_zipper(self.g, [s.id], closed=1.)
        sewing.reverse_seam(self.g, s.id)
        self.install()
        mesh, x, _ = shape_object.starting_shape(self.root, self.g)
        finding = next(f for f in checks.run_all(self.g, mesh, x) if f.kind == 'flipped_seam')
        self.assertEqual(finding.detail['seams'], [s.id])
        self.assertEqual(layers.contact_layers(self.g, self.g.pieces), [0, 1])

    def test_split_a_lined_edge_then_reverse_only_one_join(self):
        self.p.pressure = 10
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        g = store.load(self.root)
        editing.split_edge(g, self.p.outline[0].id, .5)
        g = d.loads(d.dumps(g))
        for expected in ([], [g.seams[0].id]):
            if expected:
                sewing.reverse_seam(g, expected[0])
            mesh, x, _ = shape_object.starting_shape(self.root, g)
            finding = next(f for f in checks.run_all(g, mesh, x) if f.kind == 'flipped_seam')
            self.assertEqual(finding.detail['seams'], expected)

    def test_body_over_turned_panel_decides_outside_and_refusal_is_atomic(self):
        # The cloth front points into the cube, along world X.
        bpy.ops.mesh.primitive_cube_add(size=.5, location=(.251, 0, 0))
        bpy.context.scene.designblender.body = bpy.context.object
        self.p.placement.rotation = (math.sqrt(.5), 0., math.sqrt(.5), 0.)
        self.install()
        shape_object.sync(self.root, self.g)
        old = self.shape()
        saved = self.root[store.PROPERTY]
        self.assertEqual(self.add(False), {'CANCELLED'})
        self.assertEqual(self.root[store.PROPERTY], saved)
        for _ in range(2):
            self.assertIn('farther from the body', layer_tools.last_failure(bpy.context))
            self.assertIn(self.p.name, layer_tools.last_failure(bpy.context))
        np.testing.assert_array_equal(self.shape().positions, old.positions)
        self.assertEqual(state.selection, {self.p.id})
        self.assertEqual(self.add(True), {'FINISHED'})
        self.assertIsNone(layer_tools.last_failure(bpy.context))
        shape = self.shape()
        self.assertLess(shape.positions[shape.vertex_piece == 1, 0].max(), -.001)

    def test_clear_refusal_when_the_same_body_moves_or_cloth_is_edited(self):
        bpy.ops.mesh.primitive_cube_add(size=.4, location=(0, 0, -.201))
        cube = bpy.context.scene.designblender.body = bpy.context.object
        self.install()
        cloth = shape_object.sync(self.root, self.g)
        self.assertEqual(self.add(False), {'CANCELLED'})
        self.assertIn('No room', layer_tools.last_failure(bpy.context))
        cube.location.z -= .15
        bpy.context.view_layer.update()
        self.assertIsNone(layer_tools.last_failure(bpy.context))
        cube.location.z += .15
        bpy.context.view_layer.update()
        self.assertEqual(self.add(False), {'CANCELLED'})
        self.assertIn('No room', layer_tools.last_failure(bpy.context))
        shape_object.move(cloth, self.shape().positions + (0, 0, .15))
        bpy.context.view_layer.update()
        self.assertIsNone(layer_tools.last_failure(bpy.context))
        self.assertEqual(self.add(False), {'FINISHED'})

    def test_unplaced_piece_and_crossing_another_panel_do_not_publish_a_copy(self):
        self.p.placement = None
        self.install()
        self.assertEqual(self.add(True), {'CANCELLED'})
        self.assertIsNone(shape_object.find(self.root))
        self.assertIn('Place Panel', layer_tools.last_failure(bpy.context))
        state.selection.clear()
        self.assertIsNone(layer_tools.last_failure(bpy.context))
        state.selection.add(self.p.id)
        self.assertIsNone(layer_tools.last_failure(bpy.context))
        self.p.placement = d.Placement()
        flap = editing.add_rectangle(self.g, 'Flap', (-.05, -.05), (.05, .05))
        flap.placement = d.Placement(location=(0., 0., .051),
                                     rotation=(math.sqrt(.5), 0., math.sqrt(.5), 0.))
        store.save(self.root, self.g)
        shape_object.sync(self.root, self.g)
        before = self.shape()
        self.assertEqual(self.add(True), {'CANCELLED'})
        self.assertEqual(store.load(self.root), self.g)
        np.testing.assert_array_equal(self.shape().positions, before.positions)
        self.assertEqual(self.add(False), {'FINISHED'})

    def test_outline_selection_repeated_offsets_follow_the_current_shape_and_reload(self):
        self.install()
        obj = shape_object.sync(self.root, self.g)
        old = self.shape()
        # A hand-shaped roll, well away from the stored flat placement.
        u, v = old.rest.T
        shape_object.move(obj, np.column_stack((.2*np.sin(u/.2), v, .7+.2*np.cos(u/.2))))
        before = self.shape()
        for index in (0, 1):
            if index:
                # The previous outer layer moved outward after the first copy.
                shape = self.shape()
                own = shape.vertex_piece == 1
                shape.positions[own] += .02 * (shape.positions[own] - (0., 0., .7)) * (1., 0., 1.)
                shape_object.move(obj, shape.positions)
            state.selection.clear()
            state.selection.add(self.p.outline[index].id)
            self.assertEqual(self.add(True), {'FINISHED'})
            self.assertEqual(state.selection, {store.load(self.root).pieces[-1].id})
        g, shape = store.load(self.root), self.shape()
        self.assertEqual([p.layer for p in g.pieces], [0, 1, 2])
        self.assertEqual(len(g.seams), 2)
        np.testing.assert_array_equal(shape.positions[shape.vertex_piece == 0], before.positions)
        radii = np.linalg.norm(shape.positions[:, (0, 2)] - (0., .7), axis=1)
        for i in range(2):
            self.assertGreater(radii[shape.vertex_piece == i+1].min(), radii[shape.vertex_piece == i].max() + .001)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'layers.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.root = state.root(bpy.context)
            self.assertEqual(store.load(self.root), g)
            _, positions, missing = shape_object.starting_shape(self.root, g)
            self.assertFalse(missing)
            np.testing.assert_allclose(positions, shape.positions, atol=1e-7)

    def test_guide_wrap_around_horizontal_axis_follows_all_the_way_round(self):
        rotation = (math.sqrt(.5), math.sqrt(.5), 0., 0.)
        guide = d.Guide(self.g.new_id('guide'), 'Roll', (1., 0., 1.), rotation, .4, .055, .055)
        self.g.guides.append(guide)
        self.p.placement = d.Placement(guide=guide.id, height=.2)
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        shape = self.shape()
        xyz = (shape.positions - guide.location) @ placement.rotation_matrix(rotation)
        radius = np.linalg.norm(xyz[:, :2], axis=1)
        self.assertLess(radius[shape.vertex_piece == 1].max(), .054)
        self.assertGreater(radius[shape.vertex_piece == 1].min(), .05)
        self.assertEqual(store.load(self.root).pieces[-1].placement.guide, guide.id)
        self.reset()
        shape = self.shape()
        xyz = (shape.positions - guide.location) @ placement.rotation_matrix(rotation)
        radius = np.linalg.norm(xyz[:, :2], axis=1)
        self.assertLess(radius[shape.vertex_piece == 1].max(), .054)
        self.assertGreater(radius[shape.vertex_piece == 1].min(), .05)
        self.assertEqual(checks.check_cloth_crossings(shape.positions, shape.triangles).count, 0)

    def test_pressure_seals_a_panel_with_no_body(self):
        self.p.pressure = 35
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        g = store.load(self.root)
        mesh, start, _ = shape_object.starting_shape(self.root, g)
        data, _ = solver.cloth_input(g, mesh, start)
        self.assertEqual(set(data.pressures), {-35., 35.})
        for chain in mesh.chains:
            np.testing.assert_allclose(start[chain.a], start[chain.b], atol=1e-7)
        self.assertLess(start[mesh.vertex_piece == 1, 2].min(), -.001)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(160):
                sim.step(1/120)
            end = sim.positions()
            self.assertTrue(sim.sewn())
            self.assertGreater(end[mesh.vertex_piece == 0, 2].mean() - end[mesh.vertex_piece == 1, 2].mean(), .005)
            for finding in checks.run_all(g, mesh, end):
                self.assertEqual(finding.count, 0, finding.message)
        finally:
            sim.close()

    def test_limb_nearer_than_main_body_does_not_flip_part_of_the_shell(self):
        bpy.ops.mesh.primitive_cube_add(size=.5, location=(0., 0., -.28))
        base = bpy.context.object
        bpy.ops.mesh.primitive_cube_add(size=.1, location=(.09, 0., .066))
        target = bpy.context.object
        target.scale = (1, 2, 1)
        base.select_set(True)
        bpy.ops.object.join()
        bpy.context.scene.designblender.body = target
        bpy.context.view_layer.update()
        collider = body.read(bpy.context, target)
        self.g.particle_distance = .012
        self.p.pressure = -10
        self.install()
        self.assertEqual(self.add(True), {'FINISHED'})
        mesh, x = self.simulate(collider)
        self.assertEqual(checks.check_cloth_crossings(x, mesh.triangles, mesh.chains).count, 0)

    def test_inflate_on_body_reload_change_pressure_and_resume(self):
        bpy.ops.mesh.primitive_cube_add(size=.5, location=(0., 0., -.26))
        bpy.context.scene.designblender.body = bpy.context.object
        self.p.pressure = 20.
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        mesh, x = self.simulate(body.read(bpy.context, bpy.context.scene.designblender.body), 40)
        self.assertGreater(x[mesh.vertex_piece == 0, 2].mean() - x[mesh.vertex_piece == 1, 2].mean(), .004)
        shape_object.show(self.root, mesh, x)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'inflated.blend')
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.root = state.root(bpy.context)
            g = store.load(self.root)
            g.pieces[0].pressure, g.pieces[1].pressure = 25., -25.
            store.save(self.root, g)
            collider = body.read(bpy.context, bpy.context.scene.designblender.body)
            mesh, start, _ = shape_object.starting_shape(self.root, g)
            data, _ = solver.cloth_input(g, mesh, start)
            self.assertFalse(data.layers)
            np.testing.assert_allclose(data.positions, x, atol=2e-7)
            mesh, x = self.simulate(collider, 5)
            for finding in checks.run_all(g, mesh, x, collider.positions, collider.triangles):
                self.assertEqual(finding.count, 0, finding.message)

    def test_finished_lining_keeps_its_pins_and_button(self):
        self.install()
        self.add(False)
        root, context = self.root, bpy.context
        g = store.load(root)
        shell, lining = g.pieces
        for p in g.pieces:
            pins.add_paths(g, [p.outline[0].id])
            pins.add_area(g, p.id, d.PinArea([[(-.03, 0), (0, .03), (.03, 0), (-.03, 0)]], p.points))
        buttons.add(g, lining.id, (.04, .04))
        store.save(root, g)
        area = next(a for a in context.screen.areas if a.type == 'VIEW_3D')
        region = next(r for r in area.regions if r.type == 'WINDOW')
        event = SimpleNamespace(mouse_x=0, mouse_y=0)
        ray = Vector((.006, -.003, -1)), Vector((0, 0, 1))
        settings = root.designblender_finish
        settings.density, settings.quad_size = 0, .03
        with context.temp_override(area=area, region=region), patch.object(cloth_drag, 'ray', return_value=ray), \
                patch.object(cloth_drag, 'view_at', return_value=(area, region, None)):
            context.space_data.shading.show_xray = True
            for topology in ('TRIANGLES', 'QUADS'):
                for thick in (False, True):
                    settings.topology, settings.thickness = topology, thick
                    playback(root, shape_object.find(root))
                    finish_animation.follow(root)
                    self.assertTrue(animation_cache.enabled(button_mesh.find(root)))
                    self.assertEqual(pin_view.pick(context, event)[0], lining.id)
                    self.assertEqual(len(pin_view.markers(context, g, root=root)), 4)
                    box = [(-1e4, -1e4), (1e4, -1e4), (1e4, 1e4), (-1e4, 1e4), (-1e4, -1e4)]
                    self.assertEqual(set(pin_view.areas(context, root, box)), {shell.id, lining.id})

    def test_old_finish_keeps_the_shell_face_when_placement_returns(self):
        from designblender.blender import finish_edits
        self.install()
        shape_object.sync(self.root, self.g)
        self.add(False)
        root = self.root
        root.designblender_finish.density = 0
        root.designblender_finish.thickness = False
        finished_mesh.create(root, store.load(root))
        context = bpy.context
        area = next(a for a in context.screen.areas if a.type == 'VIEW_3D')
        region = next(r for r in area.regions if r.type == 'WINDOW')
        ray = Vector((.005, .002, 1)), Vector((0, 0, -1))
        with context.temp_override(area=area, region=region), patch.object(cloth_drag, 'ray', return_value=ray), \
                patch.object(cloth_drag, 'view_at', return_value=(area, region, None)):
            state.selection.clear()
            state.selection.add(self.p.id)
            for op in (bpy.ops.designblender.remove_placement, bpy.ops.designblender.place_free):
                self.assertEqual(op(), {'FINISHED'})
                finished_mesh.show(root, True)
                context.view_layer.update()
                self.assertEqual(pin_view.pick(context, SimpleNamespace(mouse_x=0, mouse_y=0))[0], self.p.id)
            # Older meshes may have lost both the saved IDs and the display index.
            mesh = finished_mesh.find(root).data
            del mesh[finish_edits._STAMPS]
            owners = mesh.attributes[shape_object._PIECE].data
            owners.foreach_set('value', np.full(len(owners), -1, np.int32))
            mesh.update()
            context.view_layer.update()
            with self.assertRaisesRegex(ValueError, 'Update the finished mesh'):
                pin_view.pick(context, SimpleNamespace(mouse_x=0, mouse_y=0))

    def test_game_charts_keep_both_layers_of_a_padded_panel(self):
        self.install()
        self.add(False)
        root = self.root
        root.designblender_finish.density = 0
        finished_mesh.create(root, store.load(root))
        for thick in (False, True):
            root.designblender_finish.thickness = thick
            model = game_mesh.read(root, None)
            self.assertEqual(set(model.chart), {0, 1})
            self.assertEqual(bool((model.back >= 0).any()), thick)
            a, b, c = model.surface.flat[model.surface.triangles].transpose(1, 0, 2)
            self.assertTrue((game_mesh.simplify.cross(b-a, c-a) > 0).all())

    def test_padded_panel_welds_in_both_finishes_and_sansar_formats(self):
        self.p.pressure = 20.
        self.install()
        self.assertEqual(self.add(False), {'FINISHED'})
        g = store.load(self.root)
        mesh, x, _ = shape_object.starting_shape(self.root, g)
        before = mesh.triangles.copy()
        result = finish.build(g, self.shape(), mesh.chains)
        quad = quads.build(g, self.shape(), mesh)
        v1 = sansar.prepare(g, mesh, x)
        v2 = sansar_v2.prepare(g, mesh, x)
        for faces in (result.faces, quad.faces, v1.triangles, v2.triangles):
            edges = [(int(a), int(b)) for face in faces for a, b in zip(face, np.roll(face, -1))]
            self.assertEqual(len(edges), len(set(edges)))
            self.assertEqual(set(edges), {(b, a) for a, b in edges})
        for chain in mesh.chains:
            np.testing.assert_array_equal(result.vertex_map[chain.a], result.vertex_map[chain.b])
        self.assertEqual([p['pressure'] for p in v2.extension['pieces']], [20., 20.])
        np.testing.assert_array_equal(mesh.triangles, before)

    def test_top_keeps_end_matching_and_a_reversed_join_is_still_reported(self):
        self.g = starters.draft_sleeveless_top()
        self.g.particle_distance = .04
        self.p = self.g.pieces[0]
        self.install()
        state.selection.add(self.g.pieces[1].id)
        self.assertEqual(self.add(False), {'FINISHED'})
        g = store.load(self.root)
        mesh, start, _ = shape_object.starting_shape(self.root, g)
        data, _ = solver.cloth_input(g, mesh, start)
        self.assertEqual(set(data.layers), {-1, 0})
        for chain in mesh.chains[8:]:
            np.testing.assert_allclose(mesh.rest[chain.a], mesh.rest[chain.b], atol=1e-7)
        g.seams[0].b[0].start, g.seams[0].b[0].end = 0., 1.
        mesh, start, _ = shape_object.starting_shape(self.root, g)
        flipped = next(f for f in checks.run_all(g, mesh, start) if f.kind == 'flipped_seam')
        self.assertEqual(flipped.detail['seams'], [g.seams[0].id])
