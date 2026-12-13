# SPDX-License-Identifier: Apache-2.0
"""Place one piece against its sewn partner, with the rest of the scene intact."""

import unittest

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender import solver
from designblender.blender import drape_record, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import checks, document as d, meshing
from pockets import coupon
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
