# SPDX-License-Identifier: Apache-2.0
"""Place one piece against its sewn partner, with the rest of the scene intact."""

import math
from types import SimpleNamespace
import unittest

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender import solver
from designblender.blender import (animation_cache, drape_record, fold_tools, outfit, placement_tools,
                                   shape_object, state, store)
from designblender.blender.delaunay import cdt
from designblender.core import checks, document as d, meshing
from pockets import coupon, line
from samples import add_rectangle


class SurfacePlacementTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def select(self, g, piece):
        self.root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = self.root
        state.selection.clear()
        state.selection.add(piece.id)
        return self.root

    def test_pocket_from_piece_list_on_a_guide_before_first_drape(self):
        g, _, _ = coupon()
        front, pocket = g.pieces
        guide = d.Guide(g.new_id('guide'), "Wrap", (0, 0, 0), (1, 0, 0, 0), .5, .15, .15)
        g.guides.append(guide)
        front.placement = d.Placement(guide=guide.id, wrap=1.)
        root = self.select(g, pocket)
        state.selection.clear()
        bpy.context.scene.designblender_placement.piece = pocket.id
        self.assertEqual(bpy.ops.designblender.place_on_surface(offset=.005), {'FINISHED'})
        mesh, points, missing = shape_object.starting_shape(root, store.load(root))
        self.assertFalse(missing)
        placed = points[mesh.vertex_piece == 1]
        np.testing.assert_allclose(np.hypot(placed[:, 0], placed[:, 1]), .155, atol=.0008)
        # The offset follows the actual triangles, whose normals can tilt
        # slightly along the cylinder axis at the sewing line.
        from designblender.core.surface_pattern import vertex_normals
        normals = vertex_normals(points, mesh.triangles)
        for chain in mesh.chains:
            np.testing.assert_allclose(points[chain.a], points[chain.b] + .005 * normals[chain.b], atol=1e-7)

    def test_pocket_follows_drape_and_keeps_other_pieces(self):
        g, mesh, positions = coupon(frozen=True)
        front, pocket = g.pieces
        front.placement = d.Placement(location=(0, 0, 1))
        root = self.select(g, pocket)
        root.matrix_world = Matrix.Translation((.5, .1, -.2)) @ Matrix.Rotation(.45, 4, 'X')
        bpy.context.view_layer.update()
        x, y = mesh.rest.T
        a = (x-.2)/.14
        positions[:] = np.column_stack((.14*np.sin(a), y, .14*np.cos(a)))
        positions[mesh.vertex_piece == 1] += (1, 0, 0)
        obj = shape_object.show(root, mesh, positions)
        drape_record.write(obj.data, None, positions, True)
        initial = shape_object.local_positions(obj)
        own = mesh.vertex_piece == 1
        for side, offset in [('OVER', .004), ('UNDER', -.003)]:
            with self.subTest(side=side):
                self.assertEqual(bpy.ops.designblender.place_on_surface(side=side, offset=abs(offset)), {'FINISHED'})
                self.assertFalse(drape_record.was_draped(obj.data))
                np.testing.assert_array_equal(shape_object.local_positions(obj)[~own], initial[~own])
                saved = store.load(root)
                self.assertEqual(saved.piece(front.id).placement, front.placement)
                self.assertIsNotNone(saved.piece(pocket.id).placement)
                m, placed, missing = shape_object.starting_shape(root, saved)
                self.assertFalse(missing)
                new = placed[own]
                np.testing.assert_allclose(np.hypot(new[:, 0], new[:, 2]), .14+offset, atol=.0008)
                np.testing.assert_allclose(new[:, 1], y[own]+.1, atol=.0001)
                for c in m.chains:
                    np.testing.assert_allclose(np.linalg.norm(placed[c.a]-placed[c.b], axis=1), abs(offset), atol=1e-6)
                self.assertFalse(checks.check_cloth_crossings(placed, m.triangles).count)

    def test_unplaced_cuff_wraps_a_two_panel_sleeve_and_sews(self):
        g = d.new_garment("Sleeve")
        g.particle_distance = .018
        front, back = [add_rectangle(g, name, .18, .12) for name in ('Front', 'Back')]
        front.state = back.state = 'frozen'
        cuff = add_rectangle(g, "Cuff", .36, .04)
        for p, q, i, j in [(front, back, 1, 3), (back, front, 1, 3), (cuff, cuff, 1, 3)]:
            g.seams.append(d.Seam(g.new_id("seam"), [d.Span(p.outline[i].id)], [d.Span(q.outline[j].id, 1, 0)]))
        g.seams.append(d.Seam(g.new_id("seam"), [d.Span(cuff.outline[2].id, 1, 0)],
                              [d.Span(p.outline[0].id) for p in (front, back)]))
        root = self.select(g, cuff)
        mesh = meshing.build(g, cdt, [front.id, back.id])
        radius = .18 / np.pi
        a = mesh.rest[:, 0] / radius + np.pi * mesh.vertex_piece
        x = np.column_stack((mesh.rest[:, 1], radius*np.cos(a), radius*np.sin(a)))
        shape_object.show(root, mesh, x)
        self.assertEqual(bpy.ops.designblender.place_on_surface(side='BESIDE', offset=.001), {'FINISHED'})
        saved = store.load(root)
        mesh, x, missing = shape_object.starting_shape(root, saved)
        self.assertFalse(missing)
        band = x[mesh.vertex_piece == 2]
        np.testing.assert_allclose([band[:, 0].min(), band[:, 0].max()], [-.041, -.001], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(band[:, 1:], axis=1), radius, atol=.001)
        data, _ = solver.cloth_input(saved, mesh, x)
        sim = solver.backend().start(data, gravity=0)
        try:
            for _ in range(30):
                sim.step(1/120)
            self.assertTrue(sim.sewn())
            self.assertFalse(any(f.count for f in checks.run_all(saved, mesh, sim.positions())))
        finally:
            sim.close()

    def test_curved_cuff_follows_both_halves_of_a_tapered_sleeve(self):
        g = d.new_garment('Tapered sleeve')
        g.next_id = 1000
        g.particle_distance = .012
        n = 10

        def sector(name, count, inner, outer):
            angles = np.arange(count + 1) * (np.pi / (2*n))
            arc = np.column_stack((np.cos(angles), np.sin(angles)))
            points = {g.new_id('point'): tuple(x) for x in np.vstack((outer*arc, inner*arc[::-1]))}
            ids = list(points)
            edges = [d.Edge(g.new_id('edge'), a, b) for a, b in zip(ids, ids[1:] + ids[:1])]
            piece = d.Piece(g.new_id('piece'), name, points, edges)
            g.pieces.append(piece)
            return piece

        # The two runs on the flat cuff turn through 90 degrees each.
        front, back = [sector(name, n, .12, .20) for name in ('Front', 'Back')]
        cuff = sector('Cuff', 2*n, .09, .12)
        for a, b, i in [(front, back, n), (back, front, n), (cuff, cuff, 2*n)]:
            g.seams.append(d.Seam(g.new_id('seam'), [d.Span(a.outline[i].id)], [d.Span(b.outline[-1].id, 1, 0)]))
        join = d.Seam(g.new_id('seam'), [d.Span(e.id) for e in cuff.outline[:2*n]],
                      [d.Span(e.id, 1, 0) for p in (front, back) for e in p.outline[2*n:n:-1]])
        g.seams.append(join)
        root = self.select(g, cuff)
        mesh = meshing.build(g, cdt, [front.id, back.id])
        angle = np.arctan2(mesh.rest[:, 1], mesh.rest[:, 0]) * 2 + np.pi * mesh.vertex_piece
        radius = np.linalg.norm(mesh.rest, axis=1)
        shape_object.show(root, mesh, np.column_stack((.5*radius*np.cos(angle), .5*radius*np.sin(angle),
                                                       -radius*np.sqrt(.75))))
        self.assertEqual(bpy.ops.designblender.place_on_surface(side='BESIDE', offset=.003), {'FINISHED'})
        mesh, x, _ = shape_object.starting_shape(root, store.load(root))
        self.assertEqual(sum(c.seam == join.id for c in mesh.chains), 2)
        for chain in mesh.chains:
            expected = .003 if chain.seam == join.id else 0
            np.testing.assert_allclose(np.linalg.norm(x[chain.a]-x[chain.b], axis=1), expected, atol=.00002)
        self.assertFalse(checks.check_cloth_crossings(x, mesh.triangles).count)

    def test_reversed_pocket_stitches_turn_the_whole_piece_over(self):
        g, _, _ = coupon(spacing=.02, frozen=True)
        front, pocket = g.pieces
        front.placement = d.Placement()
        for key in {k for e in front.lines[0].edges for k in (e.start, e.end)}:
            u, v = front.points[key]
            front.points[key] = (.4-u, v)
        root = self.select(g, pocket)
        for side, gap in [('OVER', .003), ('UNDER', -.003)]:
            self.assertEqual(bpy.ops.designblender.place_on_surface(side=side), {'FINISHED'})
            mesh, x, _ = shape_object.starting_shape(root, store.load(root))
            own = mesh.vertex_piece == 1
            u, v = mesh.rest[own].T
            np.testing.assert_allclose(x[own], np.column_stack((.25-u, .1+v, np.full(len(u), gap))), atol=1e-7)
            self.assertFalse(checks.check_cloth_crossings(x, mesh.triangles).count)

    def test_placing_a_folded_collar_keeps_the_crease_through_reset(self):
        g = d.new_garment('Shirt')
        shirt = add_rectangle(g, 'Shirt', .20, .20)
        collar = add_rectangle(g, 'Collar', .20, .08)
        shirt.placement, collar.placement = d.Placement(), d.Placement(location=(0, .2, 0))
        g.seams.append(d.Seam(g.new_id('seam'), [d.Span(collar.outline[0].id)], [d.Span(shirt.outline[2].id, 1, 0)]))
        crease = line(g, collar, [(0, .05), (.2, .05)])
        root = self.select(g, collar)
        obj = shape_object.sync(root, store.load(root))
        fold_tools.fold(bpy.context, [crease.id], math.pi / 2)
        before = shape_object.read(obj)
        for operation in (lambda: bpy.ops.designblender.place_on_surface(side='BESIDE'),
                          bpy.ops.designblender.reset_placement):
            self.assertEqual(operation(), {'FINISHED'})
            shape = shape_object.read(obj)
            own = shape.vertex_piece == 1
            self.assertAlmostEqual(np.ptp(shape.positions[own, 2]), .03, places=6)
            np.testing.assert_array_equal(shape.positions[~own], before.positions[~own])
            self.assertEqual(fold_tools.folded(root), [crease.id])

    def test_linked_duplicate_keeps_its_mesh_and_drape(self):
        g, mesh, x = coupon()
        x[mesh.vertex_piece == 1, 0] += .5
        root = self.select(g, g.pieces[1])
        obj = shape_object.show(root, mesh, x)
        drape_record.write(obj.data, None, x, True)
        root.select_set(True)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = root
        bpy.ops.object.duplicate(linked=True)
        other = bpy.context.view_layer.objects.active
        other.location.x = 2
        bpy.context.view_layer.update()
        copy = shape_object.find(other)
        self.assertEqual(copy.data, obj.data)
        before, doc = shape_object.local_positions(copy), other[store.PROPERTY]
        self.assertEqual(bpy.ops.designblender.place_on_surface(), {'FINISHED'})
        self.assertNotEqual(copy.data, obj.data)
        self.assertEqual(other[store.PROPERTY], doc)
        np.testing.assert_array_equal(shape_object.local_positions(copy), before)
        self.assertTrue(drape_record.was_draped(copy.data))
        self.assertFalse(drape_record.was_draped(obj.data))

    def test_first_placement_protects_paint_masks_and_uvs_on_the_back(self):
        g, _, _ = coupon()
        front, pocket = g.pieces
        front.placement = d.Placement()
        back = add_rectangle(g, 'Back', .4, .4)
        back.placement = d.Placement(location=(0, 0, -.15))
        root = self.select(g, pocket)
        obj = shape_object.sync(root, g)
        data, saved = obj.data, root[store.PROPERTY]
        shape = shape_object.read(obj)
        vertex = int(np.flatnonzero(shape.vertex_piece == shape.pieces.index(back.id))[0])
        group = obj.vertex_groups.new(name='Back weights')
        group.add([vertex], .75, 'REPLACE')
        data.attributes.new('Mask', 'FLOAT', 'POINT').data[vertex].value = .5
        data.uv_layers.new(name='Back UV')
        with self.assertRaisesRegex(RuntimeError, 'rebuild.*vertex groups'):
            bpy.ops.designblender.place_on_surface()
        self.assertEqual(obj.data, data)
        self.assertEqual(group.weight(vertex), .75)
        self.assertEqual(data.attributes['Mask'].data[vertex].value, .5)
        self.assertIn('Back UV', data.uv_layers)
        obj.vertex_groups.remove(group)
        data.uv_layers.remove(data.uv_layers['Back UV'])
        with self.assertRaisesRegex(RuntimeError, 'rebuild.*Mask'):
            bpy.ops.designblender.place_on_surface()
        data.attributes.remove(data.attributes['Mask'])
        data.uv_layers.new(name='Back UV')
        with self.assertRaisesRegex(RuntimeError, 'rebuild.*Back UV'):
            bpy.ops.designblender.place_on_surface()
        self.assertEqual(root[store.PROPERTY], saved)
        self.assertEqual(obj.data, data)

    def test_repositioning_a_meshed_pocket_keeps_paint_and_extra_uvs(self):
        g, mesh, x = coupon()
        root = self.select(g, g.pieces[1])
        obj = shape_object.show(root, mesh, x)
        data = obj.data
        obj.vertex_groups.new(name='Paint').add([0], .75, 'REPLACE')
        data.attributes.new('Mask', 'FLOAT', 'POINT').data[0].value = .5
        data.uv_layers.new(name='Print').uv[0].vector = (.25, .75)
        self.assertEqual(bpy.ops.designblender.place_on_surface(), {'FINISHED'})
        self.assertEqual(obj.data, data)
        self.assertEqual(obj.vertex_groups['Paint'].weight(0), .75)
        self.assertEqual(data.attributes['Mask'].data[0].value, .5)
        self.assertEqual(tuple(data.uv_layers['Print'].uv[0].vector), (.25, .75))

    def test_only_faces_deletion_names_the_piece_and_leaves_it_alone(self):
        g, mesh, x = coupon()
        g.pieces[0].placement = d.Placement(location=(0, 0, 1))
        root = self.select(g, g.pieces[1])
        for missing, piece in enumerate(g.pieces):
            obj = shape_object.show(root, mesh, x)
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                owner = bm.verts.layers.int[shape_object._PIECE]
                faces = [f for f in bm.faces if f.verts[0][owner] == missing]
                bmesh.ops.delete(bm, geom=faces, context='FACES_ONLY')
                bm.to_mesh(obj.data)
            finally:
                bm.free()
            before = shape_object.read(obj)
            with self.assertRaisesRegex(RuntimeError, piece.name + ' has no surface'):
                bpy.ops.designblender.place_on_surface()
            self.assertIsNone(store.load(root).pieces[1].placement)
            np.testing.assert_array_equal(shape_object.read(obj).triangles, before.triangles)
            np.testing.assert_array_equal(shape_object.read(obj).positions, before.positions)

    def test_refuse_body_and_keep_old_drape(self):
        g, mesh, positions = coupon()
        root = self.select(g, g.pieces[1])
        obj = shape_object.show(root, mesh, positions)
        drape_record.write(obj.data, None, positions, True)
        before = shape_object.local_positions(obj)
        saved = root[store.PROPERTY]
        # Entire pocket under the surface, with no triangle cutting through the box.
        bpy.ops.mesh.primitive_cube_add(size=1, location=(.2, .16, .975))
        block = bpy.context.object
        block.scale = (.14, .16, .049)
        bpy.context.scene.designblender.body = block
        with self.assertRaisesRegex(RuntimeError, 'body'):
            bpy.ops.designblender.place_on_surface(side='UNDER')
        self.assertEqual(saved, root[store.PROPERTY])
        np.testing.assert_array_equal(shape_object.local_positions(obj), before)
        self.assertTrue(drape_record.was_draped(obj.data))

    def test_rebuild_names_the_support_that_hits_the_body(self):
        g, _, _ = coupon()
        front, pocket = g.pieces
        front.placement = d.Placement()
        root = self.select(g, pocket)
        obj = shape_object.sync(root, g)
        before = obj.data
        # The obstacle is well away from the pocket.
        bpy.ops.mesh.primitive_cube_add(size=.04, location=(.06, .06, 0))
        bpy.context.scene.designblender.body = bpy.context.object
        with self.assertRaisesRegex(RuntimeError, "Coat front meets the body.*offset won't clear"):
            bpy.ops.designblender.place_on_surface()
        self.assertEqual(obj.data, before)
        self.assertIsNone(store.load(root).piece(pocket.id).placement)

    def test_simulation_gap_would_lift_the_pocket_through_a_flap(self):
        g, _, _ = coupon(frozen=True)
        front, pocket = g.pieces
        front.placement = d.Placement()
        flap = add_rectangle(g, "Flap", .15, .15)
        flap.state = 'frozen'
        flap.placement = d.Placement(location=(.125, .085, .0015),
                                     rotation=(math.cos(.004), math.sin(.004), 0, 0))
        root = self.select(g, pocket)
        obj = shape_object.sync(root, g)
        saved, data = root[store.PROPERTY], obj.data
        with self.assertRaisesRegex(RuntimeError, 'crosses cloth.*Simulate'):
            bpy.ops.designblender.place_on_surface(offset=.001)
        self.assertEqual(saved, root[store.PROPERTY])
        self.assertEqual(obj.data, data)
        self.assertEqual(bpy.ops.designblender.place_on_surface(offset=.003), {'FINISHED'})
        saved = store.load(root)
        mesh, x, _ = shape_object.starting_shape(root, saved)
        start, _ = solver.cloth_input(saved, mesh, x)
        self.assertFalse(checks.check_cloth_crossings(start.positions, start.triangles).count)

    def test_pending_size_keeps_the_displayed_spacing_for_a_sewn_band(self):
        g = d.new_garment("Band")
        g.particle_distance = .02
        panel = add_rectangle(g, "Panel", .3, .24)
        band = add_rectangle(g, "Band", .3, .08)
        panel.placement = d.Placement()
        band.placement = d.Placement(location=(0, .25, 0))
        g.seams.append(d.Seam(g.new_id("seam"), [d.Span(panel.outline[2].id, 1, 0)],
                              [d.Span(band.outline[0].id)]))
        root = self.select(g, band)
        for spacing in (.9, 1.1):
            root.scale = (1.,) * 3
            mesh = meshing.build(g, cdt, spacing_scale=spacing)
            points = np.column_stack((mesh.rest, np.zeros(len(mesh.rest))))
            points[mesh.vertex_piece == 1, 1] += .25
            obj = shape_object.show(root, mesh, points)
            root.scale = (1.2,) * 3
            bpy.context.view_layer.update()
            before = shape_object.local_positions(obj)
            self.assertEqual(bpy.ops.designblender.place_on_surface(
                piece_id=band.id, side='BESIDE', offset=.003), {'FINISHED'})
            self.assertEqual(shape_object.mesh_spacing(obj), spacing)
            fixed = mesh.vertex_piece == 0
            np.testing.assert_array_equal(shape_object.local_positions(obj)[fixed], before[fixed])

    def test_pending_size_and_applied_size_use_the_same_miniature_gap(self):
        g, _, _ = coupon()
        front, pocket = g.pieces
        front.placement = d.Placement()
        root = self.select(g, pocket)
        obj = shape_object.sync(root, g)
        root.scale = (.025,)*3
        bpy.context.view_layer.update()
        op = bpy.ops.designblender.place_on_surface

        def default():
            dialog = SimpleNamespace(offset=op.get_rna_type().properties['offset'].default,
                                     properties=SimpleNamespace(is_property_set=lambda name: False))
            context = SimpleNamespace(scene=bpy.context.scene,
                                      window_manager=SimpleNamespace(invoke_props_dialog=lambda op: None))
            placement_tools.DESIGNBLENDER_OT_place_on_surface.invoke(dialog, context, None)
            return dialog.offset

        gap = default()
        self.assertAlmostEqual(gap, .003/64, places=10)
        self.assertEqual(op(side='UNDER'), {'FINISHED'})
        self.assertAlmostEqual(np.ptp(shape_object.read(obj).positions[:, 2]), gap, places=9)
        shape_object.apply_size(root)
        self.assertEqual(default(), gap)
        self.assertEqual(op(side='UNDER'), {'FINISHED'})
        self.assertAlmostEqual(np.ptp(shape_object.read(obj).positions[:, 2]), gap, places=9)

    def play(self, obj, second):
        cache = animation_cache.writer(len(second))
        cache.append(shape_object.local_positions(obj))
        cache.append(second)
        cache.close()
        animation_cache.attach(obj.parent, obj, cache, 1, [])
        bpy.context.scene.frame_set(2)

    def test_recorded_support_requires_frame_as_drape(self):
        g, mesh, x = coupon()
        root = self.select(g, g.pieces[1])
        obj = shape_object.show(root, mesh, x)
        self.play(obj, x + (0, 0, .18))
        saved = root[store.PROPERTY]
        with self.assertRaisesRegex(RuntimeError, 'Use Frame as Drape'):
            bpy.ops.designblender.place_on_surface()
        self.assertTrue(animation_cache.enabled(obj))
        self.assertEqual(root[store.PROPERTY], saved)
        np.testing.assert_allclose(animation_cache.positions(obj, 2), x + (0, 0, .18), atol=1e-7)

    def test_collision_uses_visible_frame_of_another_garment(self):
        g, mesh, x = coupon()
        x[mesh.vertex_piece == 1, 0] += .45
        root = self.select(g, g.pieces[1])
        obj = shape_object.show(root, mesh, x)
        other = d.new_garment('Moving flap')
        flap = add_rectangle(other, 'Flap', .08, .10)
        flap.placement = d.Placement(location=(.16, .15, 1.3))
        coat = store.create(bpy.context, other)
        obstacle = shape_object.sync(coat, other)
        outfit.choose(root, coat, 'STILL')
        second = shape_object.local_positions(obstacle)
        second[:, 2] = 1.001 + (second[:, 0]-.16)*.05
        self.play(obstacle, second)
        before = shape_object.local_positions(obj)
        with self.assertRaisesRegex(RuntimeError, 'Moving flap'):
            bpy.ops.designblender.place_on_surface()
        np.testing.assert_array_equal(shape_object.local_positions(obj), before)
        bpy.context.scene.frame_set(1)
        self.assertEqual(bpy.ops.designblender.place_on_surface(), {'FINISHED'})

    def test_refuse_another_panel_and_another_garment(self):
        g, _, _ = coupon()
        front, pocket = g.pieces
        front.placement = d.Placement()
        blocker = add_rectangle(g, 'Flap', .08, .1)
        blocker.placement = d.Placement(location=(.16, .15, .003))
        root = self.select(g, pocket)
        with self.assertRaisesRegex(RuntimeError, 'crosses'):
            bpy.ops.designblender.place_on_surface()
        self.assertIsNone(shape_object.find(root))
        other = d.new_garment('Apron')
        flap = add_rectangle(other, 'Flap', .08, .1)
        flap.placement = blocker.placement
        g.pieces.remove(blocker)
        store.save(root, g)
        shape_object.sync(store.create(bpy.context, other), other)
        with self.assertRaisesRegex(RuntimeError, 'Apron'):
            bpy.ops.designblender.place_on_surface()
        self.assertIsNone(shape_object.find(root))
        self.assertIsNone(store.load(root).pieces[1].placement)

    def test_seam_and_selection_errors_do_not_place_anything(self):
        g, _, _ = coupon()
        front, pocket = g.pieces
        root = self.select(g, pocket)
        with self.assertRaisesRegex(RuntimeError, 'place the other piece'):
            bpy.ops.designblender.place_on_surface()
        front.placement = d.Placement()
        store.save(root, g)
        with self.assertRaisesRegex(RuntimeError, 'outline'):
            bpy.ops.designblender.place_on_surface(side='BESIDE')
        state.selection.add(front.id)
        with self.assertRaisesRegex(RuntimeError, 'one piece'):
            bpy.ops.designblender.place_on_surface()
        self.assertIsNone(shape_object.find(root))
