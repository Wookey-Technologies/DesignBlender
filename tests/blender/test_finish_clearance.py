# SPDX-License-Identifier: Apache-2.0
"""Clearance of the evaluated shell, including edges between clear vertices."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import designblender
from designblender.blender import body, drape_record, finish_clearance, finished_mesh, shape_object, store
from designblender.core import document, finish, meshing
from designblender.export import body_record
from designblender.core.document import Seam, Span
from samples import add_rectangle


def ring(taper=0, gap=.0002, layers=1, columns=48, rows=8, transform=None, layer_gap=.003):
    garment = document.new_garment('Contact ring')
    garment.fabrics[0].thickness = .001
    positions, rest, faces, own, chains = [], [], [], [], []
    count = (columns + 1) * rows
    for layer in range(layers):
        piece = add_rectangle(garment, str(layer), 1, .4)
        seam = Seam(garment.new_id('seam'), [Span(piece.outline[1].id)],
                    [Span(piece.outline[3].id, 1, 0)])
        garment.seams.append(seam)
        offset = layer * count
        for j, z in enumerate(np.linspace(.3, .7, rows)):
            radius = (.18 + taper * z) / np.cos(np.pi / columns) + gap + layer * layer_gap
            for i in range(columns + 1):
                angle = i * 2 * np.pi / columns
                positions.append((radius * np.cos(angle), radius * np.sin(angle), z))
                rest.append((i / columns, z - .3))
                own.append(layer)
                if i < columns and j < rows - 1:
                    a = offset + j * (columns + 1) + i
                    b, d = a + 1, a + columns + 1
                    faces.extend([(a, b, d + 1), (a, d + 1, d)])
        a = offset + np.arange(rows) * (columns + 1)
        chains.append(meshing.SeamChain(seam.id, a + columns, a))
    mesh = meshing.GarmentMesh([p.id for p in garment.pieces], np.array(rest), np.array(own),
                               np.array(faces), np.repeat(np.arange(layers), (rows-1)*columns*2),
                               chains, {})
    root = store.create(bpy.context, garment)
    bpy.context.scene.designblender.garment = root
    positions = np.array(positions)
    if transform is not None:
        root.matrix_world = transform
        world = np.array(transform)
        positions = positions @ world[:3, :3].T + world[:3, 3]
    cloth = shape_object.show(root, mesh, positions)
    return root, cloth, garment, mesh, positions


def cylinder(taper=0, transform=None, closed=False):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=closed, cap_tris=True, segments=192, radius1=.18,
                          radius2=.18+taper, depth=1,
                          matrix=Matrix.Translation((0, 0, .5)))
    data = bpy.data.meshes.new('Open collision body')
    bm.to_mesh(data)
    bm.free()
    obj = bpy.data.objects.new(data.name, data)
    bpy.context.collection.objects.link(obj)
    if transform is not None:
        obj.matrix_world = transform
    bpy.context.scene.designblender.body = obj
    bpy.context.view_layer.update()
    return obj


def create(sample):
    root, _, garment, mesh, positions = sample
    with patch.object(shape_object, 'starting_shape', return_value=(mesh, positions, False)):
        return finished_mesh.create(root, garment)[0]


def surface(obj):
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        p = finish_clearance._positions(mesh)
        t = finish_clearance._triangles(mesh).copy()
        world = np.array(evaluated.matrix_world)
        return p @ world[:3, :3].T + world[:3, 3], t
    finally:
        evaluated.to_mesh_clear()


def tree(positions, faces):
    return BVHTree.FromPolygons(positions.tolist(), faces.tolist(), all_triangles=True)


def layer_crossings(obj):
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = ev.to_mesh()
    try:
        p = finish_clearance._positions(data)
        t = finish_clearance._triangles(data)
        owner = np.array([x.value for x in data.attributes[shape_object._PIECE].data])
        piece = owner[np.array([x.polygon_index for x in data.loop_triangles])]
        return tree(p, t[piece == 0]).overlap(tree(p, t[piece == 1]))
    finally:
        ev.to_mesh_clear()


class FinishClearanceTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def assert_clear(self, obj, collision):
        p, t = surface(obj)
        self.assertEqual(tree(p, t).overlap(tree(collision.positions, collision.triangles)), [])
        bvh = tree(collision.positions, collision.triangles)
        signed = [(point - hit).dot(normal) for point in map(Vector, p)
                  for hit, normal, _, _ in [bvh.find_nearest(point)]]
        self.assertGreaterEqual(min(signed), -1e-7)

    def test_frame_clears_an_edge_even_while_another_patch_stays_inside(self):
        target = cylinder(closed=True)
        collision = body.read(bpy.context, target)
        points = np.array([[.1802, -.014, .2], [.1802, .014, .2], [.1802, .014, .25],
                           [.1802, -.004, .6], [.1802, .004, .6], [.1802, .004, .65]])
        faces = np.arange(6).reshape(2, 3)
        allowed = np.arange(6) < 3
        bp, bt = collision.positions, collision.triangles
        bvh = tree(bp, bt)

        def evaluate(frame):
            return frame - (.0005, 0, 0), faces

        before, _ = evaluate(points)
        self.assertGreater(np.linalg.norm(before[:3, :2], axis=1).min(), .18)
        self.assertTrue(tree(before, faces[:1]).overlap(bvh))
        result = finish_clearance.clear_frame(points, faces, bp, bt, evaluate, .001, .001, allowed)
        self.assertFalse(tree(evaluate(result)[0], faces[:1]).overlap(bvh))
        np.testing.assert_array_equal(result[3:], points[3:])
        np.testing.assert_array_equal(allowed, np.arange(6) < 3)
        self.assertLess(np.linalg.norm(result - points, axis=1).max(), .0005)

    def test_check_finds_crossing_edges_and_a_wholly_enclosed_finish(self):
        from designblender.blender import finish_checks
        sample = ring()
        obj = create(sample)
        sample[0].designblender_finish.thickness = False
        collision = body.read(bpy.context, cylinder())
        found, = finish_checks.findings(bpy.context, sample[0], collision)
        self.assertIn('crosses', found.message)
        obj.scale.x = obj.scale.y = .8
        found, = finish_checks.findings(bpy.context, sample[0], collision)
        self.assertIn('is inside', found.message)
        self.assertEqual(found.count, len(surface(obj)[1]))

    def test_crossing_outer_ring_does_not_hide_a_buried_lining(self):
        from designblender.blender import finish_checks
        sample = ring(layers=2, layer_gap=-.035)
        root = sample[0]
        obj = create(sample)
        root.designblender_finish.thickness = False
        collision = body.read(bpy.context, cylinder())
        outer, lining = finish_checks.findings(bpy.context, root, collision)
        self.assertIn('crosses', outer.message)
        self.assertIn('is inside', lining.message)
        self.assertEqual(lining.count, len(surface(obj)[1]) // 2)
        self.assertLess(np.linalg.norm(lining.detail['marks'][:, :, :2], axis=2).max(), .16)
        self.assertEqual(finish_checks.export_warnings(bpy.context, root), [outer.message, lining.message])

    def test_density_leaves_an_untracked_or_hand_cut_mesh_in_place(self):
        from designblender.blender import finish_edits
        cylinder()
        for cut in (True, False):
            sample = ring()
            obj = create(sample)
            if cut:
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                bm.faces.ensure_lookup_table()
                bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
                bm.to_mesh(obj.data)
                bm.free()
            else:
                obj.data.attributes.remove(obj.data.attributes[finish_edits._BASE])
            before = finish_clearance.shape(obj.data)
            sample[0].designblender_finish.density = 2
            np.testing.assert_array_equal(finish_clearance.shape(obj.data), before)

    def test_cylinder_and_cone_all_densities_and_panel_changes(self):
        for taper in (0, -.08):
            with self.subTest(taper=taper):
                target = cylinder(taper)
                collision = body.read(bpy.context, target)
                sample = ring(taper)
                # The simulated triangles, not just their vertices, start clear.
                self.assertEqual(tree(sample[4], sample[3].triangles).overlap(
                    tree(collision.positions, collision.triangles)), [])
                obj = create(sample)
                for density in (0, 1, 2, 3, 0, 2):
                    for thickness in (False, True):
                        sample[0].designblender_finish.density = density
                        sample[0].designblender_finish.thickness = thickness
                        self.assert_clear(obj, collision)
                # Welded cut stays joined; only two circular hems remain.
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                self.assertEqual(sum(e.is_boundary for e in bm.edges), 96)
                self.assertTrue(all(e.is_manifold or e.is_boundary for e in bm.edges))
                bm.free()

    def test_clear_vertices_can_still_have_crossing_edges(self):
        sample = ring()
        obj = create(sample)
        sample[0].designblender_finish.thickness = False
        target = cylinder()
        collision = body.read(bpy.context, target)
        p, t = surface(obj)
        bvh = tree(collision.positions, collision.triangles)
        signed = [(Vector(point)-hit).dot(n) for point in p
                  for hit, n, _, _ in [bvh.find_nearest(point)]]
        self.assertGreater(min(signed), 0)
        self.assertGreater(len(tree(p, t).overlap(bvh)), 0)
        finish_clearance.capture(obj, collision)
        finish_clearance.correct(obj)
        self.assert_clear(obj, collision)
        delta = np.array([x.vector[:] for x in obj.data.attributes[finish_clearance._DELTA].data])
        self.assertLess(np.linalg.norm(delta, axis=1).max(), .0002)
        _, edges = finish.clearance_limits(finish_clearance._positions(obj.data),
                                           finish_clearance._triangles(obj.data), .001)
        self.assertLess(np.linalg.norm(delta[edges[:, 0]]-delta[edges[:, 1]], axis=1).max(), .0001)

    def test_clear_cloth_and_outer_layer_do_not_move(self):
        target = cylinder()
        sample = ring(layers=2)
        obj = create(sample)
        sample[0].designblender_finish.density = 2
        collision = body.read(bpy.context, target)
        self.assert_clear(obj, collision)
        delta = np.array([x.vector[:] for x in obj.data.attributes[finish_clearance._DELTA].data])
        self.assertGreater(np.linalg.norm(delta[:384], axis=1).max(), 0)
        np.testing.assert_array_equal(delta[384:], 0)
        # Both complete shells remain separate, including their rims.
        self.assertEqual(layer_crossings(obj), [])
        clear_sample = ring(gap=.02)
        clear = create(clear_sample)
        np.testing.assert_array_equal([x.vector[:] for x in clear.data.attributes[finish_clearance._DELTA].data], 0)

    def test_close_layer_caps_correction_before_the_shells_touch(self):
        sample = ring(layers=2, layer_gap=.0012)
        obj = create(sample)
        self.assertEqual(layer_crossings(obj), [])
        target = cylinder()
        finish_clearance.capture(obj, body.read(bpy.context, target))
        for density in (0, 1, 2):
            sample[0].designblender_finish.density = density
            self.assertEqual(layer_crossings(obj), [])
            delta = np.array([x.vector[:] for x in obj.data.attributes[finish_clearance._DELTA].data])
            self.assertLess(np.linalg.norm(delta[:384], axis=1).max(), .00017)

    def test_moved_body_and_existing_inside_cloth_have_bounded_moves(self):
        target = cylinder()
        target.location.x = .03
        bpy.context.view_layer.update()
        sample = ring()
        obj = create(sample)
        delta = np.array([x.vector[:] for x in obj.data.attributes[finish_clearance._DELTA].data])
        self.assertLess(np.linalg.norm(delta, axis=1).max(), .006)
        source = finish_clearance._positions(obj.data) - delta
        collision = body.read(bpy.context, target)
        bvh = tree(collision.positions, collision.triangles)
        inside = [i for i, point in enumerate(source)
                  if (Vector(point)-bvh.find_nearest(point)[0]).dot(bvh.find_nearest(point)[1]) < -.002]
        self.assertGreater(len(inside), 0)
        np.testing.assert_array_equal(delta[inside], 0)
        before = finish_clearance._positions(obj.data)
        target.location.x += .2
        bpy.context.view_layer.update()
        sample[0].designblender_finish.density = 1
        np.testing.assert_allclose(finish_clearance._positions(obj.data), before, atol=2e-7)
        # A large hand-set shell must not increase the fabric's travel budget.
        obj.modifiers[1].thickness = .03
        sample[0].designblender_finish.density = 2
        delta = np.array([x.vector[:] for x in obj.data.attributes[finish_clearance._DELTA].data])
        self.assertLess(np.linalg.norm(delta, axis=1).max(), .01)

    def test_no_body_deleted_body_and_unusable_body(self):
        sample = ring()
        obj = create(sample)
        self.assertNotIn(finish_clearance._BODY, obj.data)
        self.assertNotIn(finish_clearance._DELTA, obj.data.attributes)
        target = cylinder()
        bpy.data.objects.remove(target, do_unlink=True)
        self.assertNotIn(finish_clearance._BODY, create(sample).data)
        empty = bpy.data.objects.new('No surface', bpy.data.meshes.new('No surface'))
        bpy.context.collection.objects.link(empty)
        bpy.context.scene.designblender.body = empty
        self.assertNotIn(finish_clearance._BODY, create(sample).data)

    def test_reposed_body_does_not_correct_against_a_different_surface(self):
        target = cylinder()
        collision = body.read(bpy.context, target)
        sample = ring()
        drape_record.restore(sample[1].data, {
            'meshSha256': body_record.mesh_sha256(collision.positions, collision.triangles)})
        target.data.vertices[0].co.x += .02
        target.data.update()
        bpy.context.view_layer.update()
        obj = create(sample)
        self.assertNotIn(finish_clearance._BODY, obj.data)
        self.assertNotIn(finish_clearance._DELTA, obj.data.attributes)


    def test_rotated_scaled_garment_keeps_edits_without_body(self):
        transform = Matrix.Translation((.4, -.3, .8)) @ Matrix.Rotation(1.2, 4, (.3, .7, .2)) @ Matrix.Diagonal((1.7, 1.7, 1.7, 1))
        target = cylinder(-.08, transform)
        sample = ring(-.08, transform=transform)
        obj = create(sample)
        turn = Matrix.Rotation(.8, 4, 'Y') @ Matrix.Diagonal((1.4, 1.4, 1.4, 1))
        obj.matrix_world = turn @ obj.matrix_world
        target.matrix_world = turn @ target.matrix_world
        bpy.context.view_layer.update()
        collision = body.read(bpy.context, target)
        bpy.data.objects.remove(target, do_unlink=True)
        group = obj.vertex_groups.new(name='Hand selection')
        group.add([3, 7], .37, 'REPLACE')
        material = bpy.data.materials.new('Hand material')
        obj.data.materials[0] = material
        obj.modifiers[0].name = 'Hand density'
        obj.data.vertices[3].co.x += .00003
        delta = np.array([x.vector[:] for x in obj.data.attributes[finish_clearance._DELTA].data])
        edited = finish_clearance._positions(obj.data) - delta
        for density in (0, 2, 1):
            sample[0].designblender_finish.density = density
            self.assert_clear(obj, collision)
            self.assertAlmostEqual(group.weight(3), .37)
            self.assertIs(obj.data.materials[0], material)
            self.assertEqual(obj.modifiers[0].name, 'Hand density')
            delta = np.array([x.vector[:] for x in obj.data.attributes[finish_clearance._DELTA].data])
            np.testing.assert_allclose(finish_clearance._positions(obj.data)-delta, edited, atol=2e-7)
        crease = obj.data.attributes['crease_edge']
        crease.data.foreach_set('value', np.zeros(len(crease.data), np.float32))
        obj.data.update()
        sample[0].designblender_finish.density = 2
        self.assert_clear(obj, collision)
        self.assertTrue(all(x.value == 0 for x in crease.data))

    def test_saved_collision_copy_without_body_and_repeated_updates(self):
        target = cylinder()
        collision = body.read(bpy.context, target)
        sample = ring()
        obj = create(sample)
        old = obj.data[finish_clearance._BODY]
        obj = create(sample)
        self.assertNotIn(old, list(bpy.data.meshes))
        name, root_name = obj.name, sample[0].name
        bpy.data.objects.remove(target, do_unlink=True)
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'finished.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        obj, root = bpy.data.objects[name], bpy.data.objects[root_name]
        self.assertIn(finish_clearance._BODY, obj.data)
        for density in (0, 2, 1):
            root.designblender_finish.density = density
            self.assert_clear(obj, collision)

    def test_update_keeps_custom_vertex_groups_and_modifier_group(self):
        cylinder()
        sample = ring()
        obj = create(sample)
        obj.vertex_groups['Fabric Thickness'].add([5], .23, 'REPLACE')
        group = obj.vertex_groups.new(name='Hand thickness')
        group.add([3, 7], .37, 'REPLACE')
        obj.modifiers[1].vertex_group = group.name
        custom = obj.modifiers.new('Hand smoothing', 'SMOOTH')
        custom.factor = .1
        create(sample)
        group = obj.vertex_groups['Hand thickness']
        self.assertAlmostEqual(group.weight(3), .37)
        self.assertAlmostEqual(group.weight(7), .37)
        self.assertEqual(obj.modifiers[1].vertex_group, group.name)
        self.assertEqual(obj.modifiers[-1], custom)
        self.assertAlmostEqual(obj.vertex_groups['Fabric Thickness'].weight(5), .23)

    def test_folded_seam_shell_has_no_long_spikes(self):
        from test_finished_mesh import flat_panels
        garment, root, cloth = flat_panels()
        obj = finished_mesh.create(root, garment)[0]
        self.assertTrue(obj.modifiers[1].use_even_offset)
        source = shape_object.read(cloth)
        second = source.vertex_piece == 1
        x = source.positions[second, 0].copy()
        source.positions[second, 0] = .4 - x
        source.positions[second, 2] = (x - .2) * .005
        shape_object.move(cloth, source.positions)
        obj = finished_mesh.create(root, garment)[0]
        self.assertFalse(obj.modifiers[1].use_even_offset)
        p, _ = surface(obj)
        half = len(p)//2
        self.assertLess(np.linalg.norm(p[:half]-p[half:], axis=1).max(), .0013)
        obj.modifiers[1].use_even_offset = True
        finished_mesh.create(root, garment)
        self.assertTrue(obj.modifiers[1].use_even_offset)

    def test_welding_clear_seam_sides_can_need_body_clearance(self):
        from test_finished_mesh import flat_panels
        garment, root, cloth = flat_panels()
        target = cylinder(closed=True)
        for vertex in target.data.vertices:
            vertex.co.x /= 18
            vertex.co.y /= 18
        target.data.update()
        source = shape_object.read(cloth)
        x = source.positions[:, 0].copy()
        second = source.vertex_piece == 1
        source.positions[:, 0] = .00972 + abs(x - .2) * .05
        source.positions[:, 1] = np.where(second, .0024, -.0024)
        source.positions[:, 2] = .35 + source.rest[:, 1]
        shape_object.move(cloth, source.positions)
        collision = body.read(bpy.context, target)
        self.assertEqual(tree(source.positions, source.triangles).overlap(
            tree(collision.positions, collision.triangles)), [])
        root.designblender_finish.density = 0
        root.designblender_finish.thickness = False
        obj = finished_mesh.create(root, garment)[0]
        self.assert_clear(obj, collision)
        root.designblender_finish.density = 1
        root.designblender_finish.thickness = True
        self.assert_clear(obj, collision)
