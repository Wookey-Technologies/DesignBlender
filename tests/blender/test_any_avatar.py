# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from designblender.blender import body, collision_body
from designblender.core import checks
from designblender.export.body_record import mesh_sha256
from designblender import solver
from designblender.solver import sansar_clothfit
from designblender.core.document import new_garment
from designblender.core import fabrics, meshing
from designblender.blender.delaunay import cdt
from samples import add_rectangle
from any_avatar import human, trousers, tube
from held_bands import body_slice, four_legged_body


def avatar(bm, name="Avatar"):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def cube(bm, center=(0, 0, 0), scale=(1, 1, 1)):
    return bmesh.ops.create_cube(bm, size=1,
                                 matrix=Matrix.Translation(center) @ Matrix.Diagonal((*scale, 1)))


def beveled_overlap(bevel):
    bm = bmesh.new()
    cube(bm)
    corner = min(bm.verts, key=lambda v: sum(v.co))
    bmesh.ops.bevel(bm, geom=[corner], offset=bevel, segments=1, affect="VERTICES")
    cube(bm, (.4, .1, .1))
    return bm


def closed(result):
    edges = result.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    return (np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2).all()


class PreparationTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        body._cache.clear()

    def test_rotating_a_closed_mesh_cannot_turn_the_collision_copy_inside_out(self):
        bm = bmesh.new()
        cube(bm)
        obj = avatar(bm, "Turned prop")
        obj.matrix_world = Matrix.Rotation(np.pi, 4, 'Y')
        original = [tuple(f.vertices) for f in obj.data.polygons]
        for surface in (body.read(bpy.context, obj), body.AnimationBody(bpy.context, obj).initial):
            a, b, c = surface.positions[surface.triangles].transpose(1, 0, 2)
            self.assertAlmostEqual(np.einsum('ij,ij->', a, np.cross(b, c)) / 6, 1., places=5)
        self.assertEqual([tuple(f.vertices) for f in obj.data.polygons], original)

    def test_signed_volume_is_checked_separately_for_each_closed_part(self):
        bm = bmesh.new()
        try:
            cube(bm)
            small = cube(bm, (2, 0, 0), (.1, .1, .1))
            bmesh.ops.reverse_faces(bm, faces=[f for f in bm.faces if f.verts[0] in small['verts']])
            surface = collision_body.solid_arrays(bm, "Two parts")
            a, b, c = surface.positions[surface.triangles].astype(float).transpose(1, 0, 2)
            self.assertAlmostEqual(np.einsum('ij,ij->', a, np.cross(b, c)) / 6, 1.001)
        finally:
            bm.free()

    def test_flat_closed_part_names_the_body_and_a_blender_repair(self):
        bm = bmesh.new()
        verts = [bm.verts.new(p) for p in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0))]
        for face in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)):
            bm.faces.new([verts[i] for i in face])
        obj = avatar(bm, "Flat form")
        with self.assertRaisesRegex(body.BodyError, "Flat form, part 1.*volume.*Edit Mode.*Solidify"):
            body.read(bpy.context, obj)

    def test_flat_part_on_a_joined_body_reports_a_world_point_on_that_part(self):
        bm = bmesh.new()
        cube(bm)
        verts = [bm.verts.new((x, y, 3)) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
        for face in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)):
            bm.faces.new([verts[i] for i in face])
        with self.assertRaisesRegex(collision_body.PreparationError, r"world XYZ \([01], [01], 3\) m"):
            collision_body.solid_arrays(bm, "Prop")
        obj = avatar(bm, "Prop")
        obj.location = (4., 5., 6.)
        with self.assertRaisesRegex(body.BodyError, r"Prop, part 2.*world XYZ \([45], [56], 9\) m.*volume"):
            body.read(bpy.context, obj)

    def test_enclosed_miniature_shell_away_from_the_origin(self):
        bm = bmesh.new()
        for size in (.03, .015):
            cube(bm, (1, 1, 1), (size,) * 3)
        obj = avatar(bm)
        changes = []
        surface = body.read(bpy.context, obj, report=changes.append)
        self.assertEqual(len(surface.positions), 8)
        np.testing.assert_allclose(np.ptp(surface.positions, axis=0), .03, atol=1e-7)
        self.assertIn("removed enclosed parts", changes[0])

    def test_repeated_ray_hit_uses_winding_instead_of_counting_twice(self):
        bm = bmesh.new()
        self.addCleanup(bm.free)
        cube(bm, (1, 1, 1), (.03,) * 3)
        hit = Vector((1.015, 1.006, 1.008))
        tree = Mock()
        tree.ray_cast.side_effect = [(hit, None, 2, 0.)] * 2
        self.assertTrue(collision_body._inside(tree, bm, Vector((1.,) * 3), .03))
        self.assertGreater(tree.ray_cast.call_args.args[0].x, hit.x)

    def test_clean_closed_arrays_match_the_original_reader_exactly(self):
        bm = bmesh.new()
        cube(bm)
        cube(bm, (3, 0, 0), (.3, .3, .3))
        obj = avatar(bm)
        obj.matrix_world = Matrix.Translation((2, -1, .5)) @ Matrix.Diagonal((-2, 3, 1, 1))
        old = body.read(bpy.context, obj, require_closed=False)
        result = body.read(bpy.context, obj)
        np.testing.assert_array_equal(result.positions, old.positions)
        np.testing.assert_array_equal(result.triangles, old.triangles)

    def test_caps_face_outward_and_leave_the_avatar_unchanged(self):
        bm = bmesh.new()
        cube(bm)
        top = max(bm.faces, key=lambda f: f.calc_center_median().z)
        bmesh.ops.delete(bm, geom=[top], context="FACES_ONLY")
        obj = avatar(bm, "Cut neck")
        before = body.read(bpy.context, obj, require_closed=False)
        result = body.read(bpy.context, obj)
        self.assertTrue(closed(result))
        self.assertEqual(checks.check_body_penetration(result.positions, result.triangles, [[0, 0, .49]]).count, 1)
        self.assertEqual(checks.check_body_penetration(result.positions, result.triangles, [[0, 0, .51]]).count, 0)
        after = body.read(bpy.context, obj, require_closed=False)
        self.assertEqual(mesh_sha256(before.positions, before.triangles), mesh_sha256(after.positions, after.triangles))
        self.assertEqual(len(bpy.data.objects), 1)

    def test_overlaps_and_enclosed_parts_have_one_outer_surface(self):
        bm = bmesh.new()
        cube(bm)
        cube(bm, (.4, 0, 0), (1, .8, .8))
        cube(bm, (0, 0, 0), (.05, .05, .05))
        obj = avatar(bm)
        result = body.read(bpy.context, obj)
        self.assertTrue(closed(result))
        points = [[x, 0, 0] for x in (-.4, -.05, .05, .3, .49, .6, .85)]
        self.assertEqual(checks.check_body_penetration(result.positions, result.triangles, points).count, len(points))
        self.assertFalse(((np.abs(result.positions[:, 0] - .5) < .01)
                          & (np.abs(result.positions[:, 1]) < .3)
                          & (np.abs(result.positions[:, 2]) < .3)).any())

    def test_loose_geometry_inward_parts_and_duplicate_faces(self):
        bm = bmesh.new()
        cube(bm)
        cube(bm, (2, 0, 0), (.3, .3, .3))
        for f in bm.faces:
            f.normal_flip()
        a, b = bm.verts.new((5, 5, 5)), bm.verts.new((6, 5, 5))
        bm.edges.new((a, b))
        obj = avatar(bm)
        # Blender meshes can store duplicate polygons even though BMesh.new refuses them.
        verts = [tuple(v.co) for v in obj.data.vertices]
        faces = [tuple(p.vertices) for p in obj.data.polygons]
        obj.data.clear_geometry()
        obj.data.from_pydata(verts, [(len(verts)-2, len(verts)-1)], faces + [faces[0], faces[0][::-1]])
        result = body.read(bpy.context, obj)
        self.assertTrue(closed(result))
        self.assertLess(result.positions.max(), 3)
        self.assertEqual(checks.check_body_penetration(result.positions, result.triangles, [[0, 0, 0], [2, 0, 0]]).count, 2)

    def test_crowded_edge_is_rebuilt_without_changing_the_avatar(self):
        bm = bmesh.new()
        cube(bm)
        edge = next(iter(bm.edges))
        bm.faces.new([*edge.verts, bm.verts.new((0, 0, 1))])
        obj = avatar(bm, "Shared edge")
        result = body.read(bpy.context, obj)
        self.assertTrue(closed(result))
        self.assertEqual(len(obj.data.polygons), 7)

    def test_failed_union_rebuilds_the_original_parts_as_an_outer_surface(self):
        bm = bmesh.new()
        cube(bm)
        cube(bm, (.4, 0, 0))
        obj = avatar(bm, "Overlapping hooves")
        with patch.object(collision_body, "_union", side_effect=lambda *args: bmesh.new()):
            result = body.read(bpy.context, obj)
        self.assertTrue(closed(result))
        # The rebuilt copy must cover the skin, including near a rounded corner.
        points = [[.899, .499, .499], [-.499, -.499, -.499], [.49, 0, 0]]
        self.assertEqual(checks.check_body_penetration(result.positions, result.triangles, points).count, len(points))
        self.assertEqual(len(bpy.data.objects), 1)

    def assert_solver_accepts(self, surface, scale):
        # Keep cloth spacing above the physical limit while testing small bodies.
        _, data = tube(max(.1, scale), center=(2, 0))
        simulation = solver.backend().start(data, [surface], gravity=0.)
        try:
            simulation.step(1 / 120)
            self.assertTrue(np.isfinite(simulation.positions()).all())
        finally:
            simulation.close()

    def test_solver_valid_union_preserves_a_thin_appendage(self):
        for scale in (1., 10.):
            with self.subTest(scale=scale):
                bm = beveled_overlap(1e-5)
                bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=8,
                                      radius1=.005, radius2=.005, depth=.6,
                                      matrix=Matrix.Translation((.1, .2, .8)))
                bm.transform(Matrix.Scale(scale, 4))
                obj = avatar(bm, "Thin feeler")
                messages = []
                result = body.read(bpy.context, obj, report=messages.append)
                self.assertTrue(closed(result))
                self.assertNotIn("rebuilt", " ".join(messages))
                self.assertLess(len(result.triangles), 1000)
                section = body_slice(result, .95 * scale)
                girth = np.linalg.norm(np.diff(section, axis=0), axis=1).sum()
                self.assertAlmostEqual(girth, 16 * .005 * np.sin(np.pi / 8) * scale,
                                       delta=1e-6 * scale)
                self.assert_solver_accepts(result, scale)

    def test_miniature_body_keeps_a_usable_union_for_the_scaled_solve(self):
        bm = bmesh.new()
        for radius, center in ((.01, (0, 0, .01)), (.007, (.0081, .0007, .018))):
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=radius,
                                      matrix=Matrix.Translation(center))
        obj = avatar(bm, 'Small overlapping spheres')
        messages = []
        surface = body.read(bpy.context, obj, report=messages.append)
        self.assertTrue(closed(surface))
        self.assertNotIn('rebuilt', ' '.join(messages))
        g = new_garment('Cap')
        add_rectangle(g, 'Top', .01, .01)
        g.particle_distance = .0005
        fabrics.apply_preset(g, g.default_fabric, 'Cotton Poplin')
        mesh = meshing.build(g, cdt)
        positions = np.column_stack((mesh.rest - .005, np.full(len(mesh.rest), .029)))
        data, _ = solver.cloth_input(g, mesh, positions)
        sim = solver.backend().start(data, [surface], gravity=0.)
        self.addCleanup(sim.close)
        sim.step(1 / 120)

    def test_small_sliver_union_is_repaired_before_solver_start(self):
        for scale in (.1, .03):
            with self.subTest(scale=scale):
                bm = beveled_overlap(2e-5)
                bm.transform(Matrix.Scale(scale, 4))
                obj = avatar(bm, "Small overlapping parts")
                source = body.read(bpy.context, obj, require_closed=False)
                messages = []
                result = body.read(bpy.context, obj, report=messages.append)
                self.assertTrue(closed(result))
                self.assertIn("rebuilt overlapping parts", " ".join(messages))
                self.assert_solver_accepts(result, scale)
                after = body.read(bpy.context, obj, require_closed=False)
                np.testing.assert_array_equal(after.positions, source.positions)
                np.testing.assert_array_equal(after.triangles, source.triangles)

    def test_closed_union_with_collinear_triangles_rebuilds_the_original_parts(self):
        bm = bmesh.new()
        cube(bm)
        cube(bm, (.4, 0, 0))
        obj = avatar(bm, "Boolean ears")

        def damaged_union(*args):
            result = bmesh.new()
            vertices = [result.verts.new(p) for p in ((0, 0, 0), (1, 0, 0), (.5, 1e-12, 0), (.5, .5, 1))]
            for face in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)):
                result.faces.new([vertices[i] for i in face])
            self.assertTrue(collision_body._closed(result))
            return result

        with patch.object(collision_body, "_union", side_effect=damaged_union):
            result = body.read(bpy.context, obj)
        self.assertTrue(closed(result))
        p = result.positions[result.triangles]
        area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        self.assertGreater(area.min(), 1e-10)
        points = [[.899, .499, .499], [-.499, -.499, -.499], [.49, 0, 0]]
        self.assertEqual(checks.check_body_penetration(result.positions, result.triangles, points).count, len(points))
        self.assertEqual(len(bpy.data.objects), 1)

    def test_cache_reuses_preparation_and_reports_each_repair_once(self):
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=.2)
        obj = avatar(bm)
        messages = []
        with patch.object(collision_body, "prepare", wraps=collision_body.prepare) as prepare:
            first = body.read(bpy.context, obj, report=messages.append)
            self.assertIs(first, body.read(bpy.context, obj, report=messages.append))
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(len(messages), 1)
            obj.data.vertices[0].co.x -= .1
            obj.data.update()
            self.assertIsNot(first, body.read(bpy.context, obj))
            self.assertEqual(prepare.call_count, 2)
            obj.location.z = 1
            bpy.context.view_layer.update()
            self.assertIsNot(first, body.read(bpy.context, obj))
            self.assertEqual(prepare.call_count, 3)

    def test_cache_tracks_shape_keys_and_modifier_changes(self):
        bm = bmesh.new()
        cube(bm)
        obj = avatar(bm)
        first = body.read(bpy.context, obj)
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Long neck")
        key.data[0].co.z += .2
        key.value = 1
        bpy.context.view_layer.update()
        second = body.read(bpy.context, obj)
        self.assertIsNot(first, second)
        obj.modifiers.new("Smooth body", "SUBSURF").levels = 1
        bpy.context.view_layer.update()
        third = body.read(bpy.context, obj)
        self.assertIsNot(second, third)
        self.assertGreater(len(third.positions), len(second.positions))

    def test_damaged_part_names_the_avatar_and_the_remedy(self):
        mesh = bpy.data.meshes.new("Broken")
        mesh.from_pydata([(0, 0, 0), (0, 0, 0), (0, 0, 0)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new("Broken", mesh)
        bpy.context.scene.collection.objects.link(obj)
        with self.assertRaisesRegex(body.BodyError, "Broken, part 1.*Delete.*thickness"):
            body.read(bpy.context, obj)

    def test_failed_repair_names_the_part_and_remedy(self):
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=.2)
        obj = avatar(bm, "Cape")
        with patch.object(collision_body, "_modified", side_effect=RuntimeError("repair failed")):
            with self.assertRaisesRegex(body.BodyError, "Cape, part 1.*Delete.*thickness"):
                body.read(bpy.context, obj)
        self.assertEqual(len(bpy.data.objects), 1)


def no_crossings(test, prepared, positions, triangles):
    bp, bt = prepared.positions, prepared.triangles
    a, b = positions[triangles], bp[bt]
    overlap = ((a.min(1)[:, None] <= b.max(1)) & (a.max(1)[:, None] >= b.min(1))).all(2)
    ci, bi = np.nonzero(overlap)
    pos = np.concatenate([positions, bp])
    faces = np.concatenate([triangles, bt + len(positions)])
    test.assertFalse(checks._triangles_intersect(pos, faces, ci, bi + len(triangles)).any())


@unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
class DrapeTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        body._cache.clear()

    def drape(self, obj, mesh, data, steps=210):
        prepared = body.read(bpy.context, obj)
        sim = solver.backend().start(data, [prepared])
        moved = 0
        try:
            for step in range(steps):
                sim.step(1 / 120)
                if step % 30 == 29 or step == steps - 1:
                    points = sim.positions()
                    moved = max(moved, float(np.linalg.norm(points - data.positions, axis=1).max()))
                    self.assertEqual(checks.check_body_penetration(prepared.positions, prepared.triangles, points).count, 0)
                    no_crossings(self, prepared, points, mesh.triangles)
            self.assertTrue(sim.sewn())
            self.assertGreater(moved, .0001)
        finally:
            sim.close()

    def test_trousers_skirt_and_neck_loop_on_small_and_large_humans(self):
        for cut in (False, True):
            for height in (.3, 5.):
                scale = height / (.82 if cut else 1)
                obj = avatar(human(cut), "Cut human" if cut else "Closed human")
                obj.scale = (scale,) * 3
                bpy.context.view_layer.update()
                for name, garment in (("Trousers", trousers(scale)), ("Skirt", tube(scale)),
                                      ("Neck loop", tube(scale, radii=(.05, .065), bottom=.82, top=.87, loop=True))):
                    with self.subTest(cut=cut, scale=scale, garment=name):
                        self.drape(obj, *garment)

    def test_overlapping_parts_at_both_sizes(self):
        for height in (.3, 5.):
            scale = height / .82
            bm = human(True)
            cube(bm, (0, 0, .6), (.27, .18, .35))
            obj = avatar(bm)
            obj.scale = (scale,) * 3
            bpy.context.view_layer.update()
            for name, garment in (("Trousers", trousers(scale)), ("Skirt", tube(scale, radii=(.18, .15))),
                                  ("Neck loop", tube(scale, radii=(.05, .065), bottom=.82, top=.87, loop=True))):
                with self.subTest(scale=scale, garment=name):
                    self.drape(obj, *garment)

    def test_long_neck_four_legged_body_in_a_turned_pose(self):
        animal = four_legged_body()
        animal.positions[animal.positions[:, 0] > .6, 0] += .7
        for height in (.3, 5.):
            scale = height / 1.16
            bm = bmesh.new()
            verts = [bm.verts.new(p) for p in animal.positions]
            for face in animal.triangles:
                bm.faces.new([verts[i] for i in face])
            obj = avatar(bm, "Long neck")
            mesh, data = tube(scale, center=(0, 0), radii=(.18, .20), bottom=.3, top=.55, loop=True)
            # Put the loop around the horizontal neck, then turn the entire arrangement.
            matrix = np.array(Matrix.Rotation(.7, 3, 'Z') @ Matrix.Rotation(.4, 3, 'X'))
            data.positions = np.column_stack([1.38 * scale + data.positions[:, 2], data.positions[:, 0],
                                              .85 * scale + data.positions[:, 1]])
            for hold in data.holds:
                hold.reference = data.positions[hold.vertices].copy()
                hold.across[:] = (1, 0, 0)
                hold.reference = hold.reference @ matrix.T
                hold.across = hold.across @ matrix.T
            data.positions = data.positions @ matrix.T
            obj.matrix_world = Matrix(matrix.tolist()).to_4x4() @ Matrix.Diagonal((scale, scale, scale, 1))
            bpy.context.view_layer.update()
            with self.subTest(height=height):
                self.drape(obj, mesh, data)

            mesh, data = trousers(2.4 * scale)
            data.positions = np.column_stack([.5 * scale + .5 * data.positions[:, 1], data.positions[:, 0],
                                              data.positions[:, 2] / 2.4 * .85])
            for hold in data.holds:
                hold.reference = data.positions[hold.vertices] @ matrix.T
                hold.across[:] = np.array([0, 0, 1]) @ matrix.T
            data.positions = data.positions @ matrix.T
            with self.subTest(height=height, garment="Trousers on front legs"):
                self.drape(obj, mesh, data)

            mesh, data = tube(scale, radii=(.8, .42), bottom=.2, top=.65, distance=.1)
            data.positions = data.positions @ matrix.T
            for hold in data.holds:
                hold.reference = hold.reference @ matrix.T
                hold.across = hold.across @ matrix.T
            with self.subTest(height=height, garment="Skirt"):
                self.drape(obj, mesh, data)

    def test_cut_male_reference(self):
        fixture = np.load(Path(__file__).resolve().parents[1] / "fixtures/male_cut.npz")
        bm = bmesh.new()
        verts = [bm.verts.new(p) for p in fixture["positions"]]
        for face in fixture["triangles"]:
            bm.faces.new([verts[i] for i in face])
        obj = avatar(bm, "Male, head and hands removed")
        self.drape(obj, *tube(1, radii=(.24, .18), bottom=.7, top=1.02), steps=90)

    def test_sheet_parts_collide_on_both_sides_at_both_sizes(self):
        for size in (.3, 5.):
            bm = bmesh.new()
            bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=size / 2)
            obj = avatar(bm, "Hair card")
            prepared = body.read(bpy.context, obj)
            for side in (-1, 1):
                garment = new_garment("Sheet on card")
                garment.particle_distance = size / 10
                add_rectangle(garment, "Sheet", size / 3, size / 3)
                mesh = meshing.build(garment, cdt)
                positions = np.column_stack([mesh.rest, np.full(len(mesh.rest), side * size / 20)])
                data, _ = solver.cloth_input(garment, mesh, positions)
                sim = solver.backend().start(data, [prepared], gravity=-side * 9.81)
                try:
                    for _ in range(90):
                        sim.step(1 / 120)
                    points = sim.positions()
                    self.assertGreater((side * points[:, 2]).min(), 0)
                    self.assertLess((side * points[:, 2]).max(), size / 20)
                    no_crossings(self, prepared, points, mesh.triangles)
                finally:
                    sim.close()

    def test_clean_closed_reader_gives_identical_solver_results(self):
        obj = avatar(human())
        mesh, data = tube(1)
        raw = body.read(bpy.context, obj, require_closed=False)
        prepared = body.read(bpy.context, obj)
        simulations = [solver.backend().start(data, [surface]) for surface in (raw, prepared)]
        try:
            for _ in range(30):
                for sim in simulations:
                    sim.step(1 / 120)
            np.testing.assert_array_equal(simulations[0].positions(), simulations[1].positions())
        finally:
            for sim in simulations:
                sim.close()
