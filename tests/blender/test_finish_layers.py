# SPDX-License-Identifier: Apache-2.0
"""Check the actual cloth, including subdivision, backs and open rims."""

import unittest

import bpy
import numpy as np

import designblender
from animation_samples import playback
from designblender.blender import (check_tools, finish_animation, finish_checks, finish_clearance,
                                   finished_mesh, game_mesh, shape_object, store)
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, fabrics, layers, meshing
from pockets import coupon
from samples import add_rectangle


def surface(obj):
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    points = finish_clearance._positions(mesh)
    triangles = finish_clearance._triangles(mesh)
    piece = np.array([x.value for x in mesh.attributes[shape_object._PIECE].data])
    return points, triangles, piece[[t.polygon_index for t in mesh.loop_triangles]]


def install(garment, mesh, positions):
    for piece in garment.pieces:
        piece.placement = document.Placement()
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    cloth = shape_object.show(root, mesh, positions)
    return root, cloth


def pocket(gap=.00025, side=1, kind='pocket'):
    g, mesh, positions = coupon(kind, side=side, spacing=.035)
    positions[mesh.vertex_piece == 1, 2] = 1 + side * gap
    return install(g, mesh, positions)


class FinishLayersTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_pocket_rim_stays_above_front_and_clear_cloth_does_not_move(self):
        root, cloth = pocket()
        drape = shape_object.read(cloth)
        settings = root.designblender_finish
        for topology in ('TRIANGLES', 'QUADS'):
            settings.topology = topology
            obj, _ = finished_mesh.create(root, store.load(root))
            for density in (0, 1, 2):
                settings.density = density
                settings.thickness = False
                base = finish_clearance.shape(obj.data)
                settings.thickness = True
                p, t, own = surface(obj)
                self.assertGreater(p[t[own == 1], 2].min(), p[t[own == 0], 2].max())
                self.assertFalse(finish_checks.findings(bpy.context, root, None))
                settings.thickness = False
                np.testing.assert_array_equal(finish_clearance.shape(obj.data), base)
        np.testing.assert_array_equal(shape_object.read(cloth).positions, drape.positions)

    def test_clear_pocket_keeps_its_shape_and_hand_crossing_marks_both_sides_without_a_body(self):
        root, cloth = pocket(.006)
        obj, _ = finished_mesh.create(root, store.load(root))
        np.testing.assert_array_equal(finish_clearance.shape(obj.data), shape_object.read(cloth).positions)
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        self.assertTrue(check_tools.current(bpy.context, root))
        # Push through from the mouth on one side, leaving the simulated cloth alone.
        for v in obj.data.vertices:
            if v.co.z > 1 and v.co.x > .2:
                v.co.z -= .012
        obj.data.update()
        bpy.context.view_layer.update()
        self.assertFalse(check_tools.current(bpy.context, root))
        self.assertEqual(bpy.ops.designblender.check_garment(), {'FINISHED'})
        finding, = [f for f in check_tools._findings if f.kind == 'finished_layers']
        self.assertGreater(finding.count, 0)
        for piece in store.load(root).pieces:
            self.assertIn(piece.name, finding.message)
        self.assertFalse(len(finding.vertices))
        self.assertEqual(len(finding.detail['marks']), finding.count)
        self.assertIn(finding.message, finish_checks.export_warnings(bpy.context, root))
        self.assertGreaterEqual(len(check_tools._marks[0]), finding.count)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            edited, = finish_checks.findings(bpy.context, root, None)
            self.assertEqual(edited.message, finding.message)
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')

    def test_flat_patch_lying_exactly_on_the_front(self):
        root, _ = pocket(0)
        settings = root.designblender_finish
        settings.density = 0
        settings.thickness = False
        obj, _ = finished_mesh.create(root, store.load(root))
        p, t, own = surface(obj)
        self.assertGreater(p[t[own == 1], 2].min(), p[t[own == 0], 2].max())

    def test_thin_pocket_entirely_buried_in_thick_fabric(self):
        g, mesh, positions = coupon()
        g.fabrics[0].thickness = .003
        thin = fabrics.add_fabric(g)
        thin.thickness = .0004
        g.pieces[1].fabric = thin.id
        positions[mesh.vertex_piece == 1, 2] = 1.00025
        root, _ = install(g, mesh, positions)
        obj, _ = finished_mesh.create(root, store.load(root))
        p, t, own = surface(obj)
        self.assertGreater(p[t[own == 1], 2].min(), p[t[own == 0], 2].max())
        # Restore the buried patch. Its faces never pierce the outside.
        finish_clearance.move(obj.data, positions)
        finding, = finish_checks.findings(bpy.context, root, None)
        self.assertEqual(finding.kind, 'finished_layers')

    def test_smoothing_alone_can_roll_a_fold_through_a_flap(self):
        g, _, _ = coupon()
        g.seams = g.seams[:1]
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        patch = mesh.vertex_piece == 1
        positions[(positions[:, 0] < .14999) & ~patch, 2] += .003
        positions[patch] += (.15, .1, .0003)
        root, cloth = install(g, mesh, positions)
        settings = root.designblender_finish
        settings.thickness = False
        settings.density = 0
        obj, _ = finished_mesh.create(root, store.load(root))
        base = shape_object.read(cloth).positions
        np.testing.assert_array_equal(finish_clearance.shape(obj.data), base)
        for density in (1, 2):
            settings.density = density
            moved = finish_clearance.shape(obj.data)
            self.assertGreater(moved[patch, 2].max(), base[patch, 2].max())
            np.testing.assert_array_equal(moved[~patch], base[~patch])
            p, t, own = surface(obj)
            self.assertFalse(len(checks._crossing_pairs(p, t, own)))
        settings.density = 0
        np.testing.assert_array_equal(finish_clearance.shape(obj.data), base)

    def test_inside_patch_keeps_its_side_when_following_a_recording(self):
        root, cloth = pocket(side=-1, kind='lining')
        playback(root, cloth)
        obj, _ = finish_animation.follow(root)
        for frame in range(1, 4):
            bpy.context.scene.frame_set(frame)
            self.assertTrue(finish_animation.active(root))
            self.assertFalse(finish_checks.findings(bpy.context, root, None))
            p, t, own = surface(obj)
            direction = np.array([np.sin((frame - 1) * .25), 0., np.cos((frame - 1) * .25)])
            self.assertLess((p[t[own == 1]] @ direction).max(), (p[t[own == 0]] @ direction).min())

    def test_turned_hem_is_one_continuous_fold(self):
        g = document.new_garment('Quilt')
        g.particle_distance = .035
        front = add_rectangle(g, 'Front', .22, .18)
        layers.add_layer(g, [front.id], outside=False)
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest, 1 - mesh.vertex_piece * .0003))
        root, _ = install(g, mesh, positions)
        for topology in ('TRIANGLES', 'QUADS'):
            settings = root.designblender_finish
            settings.topology = topology
            obj, opened = finished_mesh.create(root, store.load(root))
            self.assertEqual(opened, 0)
            base = finish_clearance._triangles(obj.data)
            _, counts = np.unique(np.sort(base[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
                                  axis=0, return_counts=True)
            self.assertTrue((counts == 2).all())
            for density in (0, 1, 2):
                settings.density = density
                for thick in (False, True):
                    settings.thickness = thick
                    p, t, own = surface(obj)
                    self.assertFalse(len(checks._crossing_pairs(p, t, own)), (topology, density, thick))

    def test_game_fit_checks_new_crossings_at_the_rim(self):
        root, _ = pocket(.004)
        root.designblender_finish.density = 0
        finished_mesh.create(root, store.load(root))
        model = game_mesh.read(root, None)
        self.addCleanup(bpy.data.meshes.remove, model.cloth)
        surface = model.surface
        points = surface.points[:, :3].copy()
        self.assertFalse(len(game_mesh.layer_intersections(model, surface, points)))
        patch = surface.vertex[model.chart == 1]
        # Only the back and the rim touch the front.
        points[np.unique(np.r_[patch, model.back[patch]]), 2] -= .0035
        bad = game_mesh.layer_intersections(model, surface, points)
        self.assertEqual(set(model.chart[surface.triangles[bad, 0]]), {0, 1})
