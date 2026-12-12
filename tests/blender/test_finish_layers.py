# SPDX-License-Identifier: Apache-2.0
"""Check the actual cloth, including subdivision, backs and open rims."""

import unittest

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

import designblender
from animation_samples import playback
from designblender.blender import (body, check_tools, finish_animation, finish_checks, finish_clearance,
                                   finished_mesh, game_asset, game_mesh, shape_object, store)
from designblender.blender.delaunay import cdt
from designblender.core import checks, document, fabrics, layers, meshing
from blender.test_game_asset import make
from pockets import coupon, line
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


def box(top):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(.2, .2, top - .5))
    target = bpy.context.object
    bpy.context.scene.designblender.body = target
    bpy.context.view_layer.update()
    return body.read(bpy.context, target)


def thin_pocket():
    g, mesh, positions = coupon(spacing=.035)
    g.fabrics[0].thickness = .003
    thin = fabrics.add_fabric(g)
    thin.thickness = .0004
    g.pieces[1].fabric = thin.id
    positions[mesh.vertex_piece == 1, 2] = 1.00025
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

    def test_numbered_flap_folded_back_over_its_stitching(self):
        g, _, _ = coupon()
        g.fabrics[0].thickness = .001
        g.pieces[1].layer = 1
        g.seams = g.seams[:1]
        mesh = meshing.build(g, cdt)
        p = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        patch = mesh.vertex_piece == 1
        p[patch] = p[patch] * (-1, 1, 1) + (.15, .1, .00025)
        root, _ = install(g, mesh, p)
        obj, _ = finished_mesh.create(root, g)
        for density in (1, 2):
            root.designblender_finish.density = density
            p, t, own = surface(obj)
            self.assertGreater(p[t[own == 1], 2].min(), p[t[own == 0], 2].max())

    def test_middle_lining_moves_away_from_the_inner_panel(self):
        g = document.new_garment('Three layers')
        g.particle_distance = .035
        g.fabrics[0].thickness = .001
        front = add_rectangle(g, 'Shell', .25, .2)
        for i in (0, 2):
            layers.add_layer(g, [front.id], [front.outline[i].id], outside=False)
        mesh = meshing.build(g, cdt)
        p = np.column_stack((mesh.rest, 1 - np.choose(mesh.vertex_piece, [0, .003, .00325])))
        root, _ = install(g, mesh, p)
        obj, _ = finished_mesh.create(root, g)
        for density in (1, 2):
            root.designblender_finish.density = density
            p, t, own = surface(obj)
            middle = (p[:, 1] > .08) & (p[:, 1] < .12)
            heights = [p[v[middle[v]], 2] for v in (np.unique(t[own == i]) for i in range(3))]
            for upper, lower in zip(heights, heights[1:]):
                self.assertGreater(upper.min(), lower.max())

    def test_inside_pocket_clears_the_body_and_the_front(self):
        collision = box(.999)
        g, mesh, p = coupon(side=-1, spacing=.035)
        g.fabrics[0].thickness = .001
        p[mesh.vertex_piece == 1, 2] = .99975
        root, _ = install(g, mesh, p)
        obj, _ = finished_mesh.create(root, g)
        for density in (1, 2):
            root.designblender_finish.density = density
            p, t, own = surface(obj)
            self.assertGreater(p[:, 2].min(), collision.positions[:, 2].max())
            self.assertFalse(finish_checks.findings(bpy.context, root, collision))
            self.assertLess(p[t[own == 1], 2].max(), p[t[own == 0], 2].max())

    def test_body_between_inside_pocket_controls_stays_clear(self):
        g, mesh, p = coupon(side=-1, spacing=.035)
        g.fabrics[0].thickness = .001
        p[mesh.vertex_piece == 1, 2] = .99975
        tri = mesh.triangles[mesh.triangle_piece == 1][0]
        x, y, _ = p[tri].mean(0)
        bpy.ops.mesh.primitive_cube_add(size=.006, location=(x, y, .996))
        target = bpy.context.object
        bpy.context.scene.designblender.body = target
        bpy.context.view_layer.update()
        collision = body.read(bpy.context, target)
        root, _ = install(g, mesh, p)
        obj, _ = finished_mesh.create(root, g)
        for density in (1, 2):
            root.designblender_finish.density = density
            self.assertFalse(finish_checks.findings(bpy.context, root, collision))
            q, t, own = surface(obj)
            patch = BVHTree.FromPolygons(q.tolist(), t[own == 1].tolist(), all_triangles=True)
            # Check the underside above the box. Cloth beyond its edges can hang lower.
            for corner in collision.positions:
                hit = patch.ray_cast((*corner[:2], 0), (0, 0, 1))[0]
                self.assertGreater(hit.z, collision.positions[:, 2].max())

    def test_sewn_lining_can_use_the_space_above_the_body(self):
        collision = box(.99)
        g = document.new_garment('Lined')
        g.particle_distance = .035
        g.fabrics[0].thickness = .001
        front = add_rectangle(g, 'Outer', .3, .2)
        layers.add_layer(g, [front.id], outside=False)
        mesh = meshing.build(g, cdt)
        p = np.column_stack((mesh.rest, 1.0006 + .00025 * (mesh.vertex_piece == 0)))
        root, _ = install(g, mesh, p)
        obj, opened = finished_mesh.create(root, g)
        self.assertEqual(opened, 0)
        for density in (1, 2):
            root.designblender_finish.density = density
            self.assertFalse(finish_checks.findings(bpy.context, root, collision))
            self.assertGreater(surface(obj)[0][:, 2].min(), collision.positions[:, 2].max())

    def test_padded_collar_does_not_lift_pocket_through_its_cover(self):
        g, _, _ = coupon()
        g.fabrics[0].thickness = .0005
        g.pieces[1].layer = 1
        add_rectangle(g, 'Cover', .18, .22).layer = 2
        padding = fabrics.add_fabric(g)
        padding.thickness = .005
        add_rectangle(g, 'Collar', .24, .1).fabric = padding.id
        mesh = meshing.build(g, cdt)
        p = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        p[mesh.vertex_piece == 1] += (.15, .1, .00025)
        p[mesh.vertex_piece == 2] += (.11, .06, .00175)
        p[mesh.vertex_piece == 3] += (0, .5, 0)
        root, _ = install(g, mesh, p)
        obj, _ = finished_mesh.create(root, g)
        for density in (1, 2):
            root.designblender_finish.density = density
            p, t, own = surface(obj)
            for i in (0, 1):
                self.assertGreater(p[t[own == i + 1], 2].min(), p[t[own == i], 2].max())

    def test_follow_animation_with_an_unused_shape_key_checks_for_buried_cloth(self):
        root, cloth = thin_pocket()
        obj, _ = finished_mesh.create(root, store.load(root))
        obj.shape_key_add(name='Basis')
        obj.shape_key_add(name='Fit')
        playback(root, cloth)
        obj, _ = finish_animation.follow(root)
        for frame in (1, 2, 3):
            bpy.context.scene.frame_set(frame)
            self.assertTrue(finish_animation.active(root))
            self.assertFalse(finish_checks.findings(bpy.context, root, None))
            p, t, own = surface(obj)
            n = np.array([np.sin((frame - 1) * .25), 0., np.cos((frame - 1) * .25)])
            self.assertGreater((p[t[own == 1]] @ n).min(), (p[t[own == 0]] @ n).max())

    def test_applied_thickness_still_reports_a_buried_pocket(self):
        root, cloth = thin_pocket()
        obj, _ = finished_mesh.create(root, store.load(root))
        finish_clearance.move(obj.data, shape_object.read(cloth).positions)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for modifier in list(obj.modifiers):
            self.assertEqual(bpy.ops.object.modifier_apply(modifier=modifier.name), {'FINISHED'})
            finding, = finish_checks.findings(bpy.context, root, None)
            self.assertEqual(finding.kind, 'finished_layers')
            self.assertIn(finding.message, finish_checks.export_warnings(bpy.context, root))

    def test_coincident_cloth_on_a_tilted_plane(self):
        g, mesh, p = coupon(spacing=.035)
        p[:, 0] /= np.sqrt(2)
        p[:, 2] = p[:, 0]
        root, _ = install(g, mesh, p)
        root.designblender_finish.thickness = False
        obj, _ = finished_mesh.create(root, g)
        for density in (1, 2):
            root.designblender_finish.density = density
            p, t, own = surface(obj)
            self.assertFalse(len(checks._crossing_pairs(p, t, own)))
            self.assertGreater((p[t[own == 1]] @ (-1, 0, 1)).min(), 0)

    def test_reduced_level_keeps_small_sewn_pocket_above_a_hollow(self):
        g = document.new_garment('Small pocket')
        g.particle_distance = .03
        g.fabrics[0].thickness = .0006
        front = add_rectangle(g, 'Front', .3, .3)
        patch = add_rectangle(g, 'Pocket', .03, .03)
        patch.layer = 1
        a, b = .135, .165
        seam = line(g, front, [(a, b), (a, a), (b, a), (b, b)])
        for i, edge in zip((3, 0, 1), seam.edges):
            g.seams.append(document.Seam(g.new_id('seam'), [document.Span(patch.outline[i].id)],
                                         [document.Span(edge.id)]))
        mesh = meshing.build(g, cdt)
        p = np.column_stack((mesh.rest, np.ones(len(mesh.rest))))
        p[mesh.vertex_piece == 1, :2] += a
        p[:, 2] -= .012 * np.exp(-np.sum((p[:, :2] - .15)**2, axis=1) / .05**2)
        p[mesh.vertex_piece == 1, 2] += .0012
        root, _ = install(g, mesh, p)
        root.designblender_finish.density = 1
        obj, opened = finished_mesh.create(root, g)
        self.assertEqual(opened, 0)
        total = len(surface(obj)[1])
        level, = make(root, (160,))
        self.assertLess(len(level.data.polygons), total)
        p, t, own = surface(level)
        tree = BVHTree.FromPolygons(p.tolist(), t[own == 0].tolist(), all_triangles=True)
        patch = p[np.unique(t[own == 1])]
        self.assertGreater(len(patch), 0)
        for v in patch:
            hit = tree.ray_cast((*v[:2], 2.), (0, 0, -1))[0]
            self.assertGreater(v[2], hit.z)
        self.assertFalse(len(checks._crossing_pairs(p, t, own)))

    def test_export_checks_an_edited_level_with_and_without_a_body(self):
        root, _ = pocket(.002)
        finished_mesh.create(root, store.load(root))
        level, = make(root, (900,))
        self.assertFalse(game_asset._export_warnings(bpy.context, root, [level], 'GLTF'))
        p = finish_clearance._positions(level.data)
        p[(p[:, 2] > 1.001) & (p[:, 0] > .2), 2] -= .004
        finish_clearance.move(level.data, p)
        for target in (False, True):
            if target:
                box(.95)
            warnings = game_asset._export_warnings(bpy.context, root, [level], 'GLTF')
            self.assertTrue(any(level.name in w and 'crossing layers' in w for w in warnings), warnings)
