# SPDX-License-Identifier: Apache-2.0
from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import designblender
from designblender import solver
from designblender.blender import body, check_tools, shape_object, state, store, surface_pattern
from designblender.core import checks, document, drape, editing, meshing, sewing
from designblender.blender.delaunay import cdt
from surface_samples import animal, capped_bands, lowpoly


def select_faces(obj, predicate=lambda face: True):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if obj.mode != "EDIT":
        bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bm = bmesh.from_edit_mesh(obj.data)
    for item in (*bm.verts, *bm.edges, *bm.faces):
        item.select_set(False)
    for face in bm.faces:
        if predicate(face):
            face.select_set(True)
    bmesh.update_edit_mesh(obj.data)


def cylinder(segments=32, rings=1, taper=False):
    bpy.ops.mesh.primitive_cone_add(vertices=segments, radius1=.2, radius2=.1 if taper else .2,
                                   depth=.7, end_fill_type="NOTHING", location=(0, 0, 1))
    obj = bpy.context.object
    obj.name = "Cone" if taper else "Cylinder"
    if rings > 1:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        vertical = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > .6]
        bmesh.ops.subdivide_edges(bm, edges=vertical, cuts=rings - 1, use_grid_fill=True)
        bm.to_mesh(obj.data)
        bm.free()
    return obj


def branched(animal=False):
    """Join only Blender primitives, using Blender's voxel remesher."""
    parts = []

    def ellipsoid(center, scale):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1, location=center)
        obj = bpy.context.object
        obj.scale = scale
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        parts.append(obj)

    if animal:
        ellipsoid((0, 0, .65), (.5, .22, .25))
        for x in (-.3, .3):
            for y in (-.13, .13):
                ellipsoid((x, y, .3), (.075, .075, .35))
        bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=.16, radius2=.09, depth=.65,
                                       location=(.38, 0, 1.0))
        parts.append(bpy.context.object)
        ellipsoid((.45, 0, 1.38), (.23, .14, .14))
    else:
        ellipsoid((0, 0, 1), (.36, .22, .27))
        for x in (-.2, .2):
            ellipsoid((x, 0, .55), (.14, .16, .5))
    bpy.ops.object.select_all(action="DESELECT")
    for obj in parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = "Long neck form" if animal else "Y branch"
    obj.data.remesh_voxel_size = .035
    bpy.ops.object.voxel_remesh()
    smooth = obj.modifiers.new("Smooth joins", "SMOOTH")
    smooth.iterations = 3
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    return obj


def prepared():
    root = state.root(bpy.context)
    garment = store.load(root)
    mesh, positions, _ = shape_object.starting_shape(root, garment)
    return root, garment, mesh, positions


class SurfaceOperatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        designblender.register()

    @classmethod
    def tearDownClass(cls):
        designblender.unregister()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        state.selection.clear()

    def make(self, obj, predicate=lambda face: True, **options):
        select_faces(obj, predicate)
        obj.update_from_editmode()
        before = ([tuple(v.co) for v in obj.data.vertices],
                  [tuple(p.vertices) for p in obj.data.polygons],
                  [p.select for p in obj.data.polygons])
        started = time.perf_counter()
        self.assertEqual(bpy.ops.designblender.pattern_from_faces(**options), {"FINISHED"})
        self.assertEqual(obj.mode, "EDIT")
        obj.update_from_editmode()
        self.assertEqual(before, ([tuple(v.co) for v in obj.data.vertices],
                                 [tuple(p.vertices) for p in obj.data.polygons],
                                 [p.select for p in obj.data.polygons]))
        root, garment, mesh, positions = prepared()
        document.validate(garment)
        self.assertTrue(np.isfinite(positions).all())
        self.assertLessEqual(len(garment.pieces), 64)
        mismatch = max((abs(sewing.side_length(garment, s.a) - sewing.side_length(garment, s.b)) /
                        min(sewing.side_length(garment, s.a), sewing.side_length(garment, s.b))
                        for s in garment.seams), default=0)
        self.assertLessEqual(mismatch, .0102)
        v, f, selected, _, _ = surface_pattern.read_selection(bpy.context)
        findings = checks.run_all(garment, mesh, positions, v, f)
        self.assertTrue(all(not item.count and not item.skipped for item in findings),
                        [(c.kind, c.count, c.message) for c in findings])
        tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
        clearance = min(tree.find_nearest(Vector(p))[3] for p in positions)
        self.assertGreater(clearance, .0009)
        self.assertFalse(tree.overlap(BVHTree.FromPolygons(positions.tolist(), mesh.triangles.tolist(), all_triangles=True)))
        data, _ = solver.cloth_input(garment, mesh, positions)
        simulation = solver.backend().start(data, [], gravity=0)
        simulation.close()
        print(f"[{obj.name}: {len(selected)} triangles, {len(garment.pieces)} pieces, "
              f"seam error {mismatch * 100:.3f}%, clearance {clearance * 1000:.2f} mm, "
              f"{time.perf_counter() - started:.2f}s] ", end="", flush=True)
        return root, garment, mesh, positions

    def test_primitives_coarse_open_cone_and_sphere_selections(self):
        for segments, taper in ((8, False), (32, False), (48, True)):
            with self.subTest(segments=segments, taper=taper):
                self.setUp()
                _, garment, _, _ = self.make(cylinder(segments, taper=taper))
                self.assertEqual(len(garment.pieces), 1)
                self.assertEqual(len(garment.seams), 1)
        for cap in (True, False):
            with self.subTest(cap=cap):
                self.setUp()
                bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=.25, location=(0, 0, 1))
                self.make(bpy.context.object, lambda face: not cap or face.calc_center_median().z > .08)
        self.setUp()
        bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=.2, radius2=0, depth=.7,
                                       end_fill_type="NOTHING", location=(0, 0, 1))
        _, garment, _, _ = self.make(bpy.context.object)
        self.assertEqual(len(garment.pieces), 1)
        self.assertEqual(len(garment.seams), 1)

    def test_bent_tube(self):
        obj = cylinder(rings=12)
        for v in obj.data.vertices:
            q = (v.co.z + .35) * 1.5
            x, y = v.co.x, v.co.y
            v.co = ((.6 + x) * math.cos(q), y, (.6 + x) * math.sin(q))
        self.make(obj)

    def test_marked_bands_with_a_curved_end_keep_the_good_bands(self):
        vertices, faces, seams = capped_bands()
        mesh = bpy.data.meshes.new("Marked bands and curved end")
        mesh.from_pydata(vertices.tolist(), [], faces.tolist())
        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        marked = {tuple(sorted(e)) for e in seams}
        for edge in mesh.edges:
            edge.use_seam = tuple(sorted(edge.vertices)) in marked
        _, garment, _, _ = self.make(obj)
        self.assertLessEqual(len(garment.pieces), 22)

    def test_coarse_creature_recovers_clear_cloth_and_keeps_the_source(self):
        vertices, selected, faces, _ = lowpoly()
        mesh = bpy.data.meshes.new("Coarse creature")
        mesh.from_pydata(vertices.tolist(), [], faces.tolist())
        obj = bpy.data.objects.new("Coarse creature", mesh)
        bpy.context.scene.collection.objects.link(obj)
        selected = {tuple(sorted(f)) for f in selected}
        _, garment, cloth, positions = self.make(
            obj, lambda face: tuple(sorted(v.index for v in face.verts)) in selected)
        self.assertLessEqual(len(garment.pieces), 6)
        collision = body.read(bpy.context, obj)
        tree = BVHTree.FromPolygons(collision.positions.tolist(), collision.triangles.tolist(), all_triangles=True)
        self.assertGreater(min(tree.find_nearest(Vector(p))[3] for p in positions), .016)
        data, _ = solver.cloth_input(garment, cloth, positions)
        simulation = solver.backend().start(data, [collision])
        try:
            for _ in range(6):
                simulation.step(1 / 120)
            end = simulation.positions()
            self.assertTrue(simulation.sewn())
        finally:
            simulation.close()
        self.assertFalse(tree.overlap(BVHTree.FromPolygons(end.tolist(), cloth.triangles.tolist(), all_triangles=True)))
        self.assertTrue(all(not c.count and not c.skipped for c in checks.run_all(
            garment, cloth, end, collision.positions, collision.triangles)))

    def test_failed_generated_outline_has_a_useful_atomic_refusal(self):
        obj = cylinder()
        select_faces(obj)
        with patch.object(surface_pattern.surface_pattern, "add_to_garment",
                          side_effect=document.DocumentError("A seam uses a missing edge")):
            with self.assertRaisesRegex(RuntimeError, "clean outlines.*mark simpler seams.*smaller region"):
                bpy.ops.designblender.pattern_from_faces()
        self.assertIsNone(bpy.context.scene.designblender.garment)
        self.assertIsNone(bpy.context.scene.designblender.body)
        self.assertEqual(obj.mode, "EDIT")

    def test_unused_fabric_does_not_change_surface_clearance_or_mesh_spacing(self):
        vertices = np.array(((0, 0, 1), (.2, 0, 1), (.2, .2, 1), (0, .2, 1)))
        faces = np.array(((0, 1, 2), (0, 2, 3)))
        surface = vertices, faces, faces, [], np.tile((0., 0, 1), (4, 1))
        results = []
        for unused in (False, True):
            g = document.new_garment('From surface')
            if unused:
                g.fabrics.append(document.Fabric(g.new_id('fabric'), 'Unused wool', thickness=.004))
            garment, _, _, mesh, positions = surface_pattern.prepare(
                bpy.context, None, g, 'Front', surface, .005, .05, .04)
            results.append((garment.particle_distance, mesh.triangles, positions))
        self.assertEqual(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        np.testing.assert_array_equal(results[0][2], results[1][2])

    def test_animal_coat_and_marked_back_start_and_sew_without_crossings(self):
        for name in ("coat", "marked-back"):
            with self.subTest(name=name):
                self.setUp()
                vertices, selected, faces, _, seams = animal(name)
                mesh = bpy.data.meshes.new(name)
                mesh.from_pydata(vertices.tolist(), [], faces.tolist())
                obj = bpy.data.objects.new(name, mesh)
                bpy.context.scene.collection.objects.link(obj)
                marked = {tuple(sorted(e)) for e in seams}
                for edge in mesh.edges:
                    edge.use_seam = tuple(sorted(edge.vertices)) in marked
                selected = {tuple(sorted(f)) for f in selected}
                _, garment, cloth, positions = self.make(
                    obj, lambda face: tuple(sorted(v.index for v in face.verts)) in selected)
                self.assertLessEqual(len(garment.pieces), 8)
                collision = body.read(bpy.context, obj)
                data, _ = solver.cloth_input(garment, cloth, positions)
                simulation = solver.backend().start(data, [collision], gravity=-9.81)
                try:
                    for _ in range(30):
                        simulation.step(1 / 120)
                    end = simulation.positions()
                    self.assertTrue(simulation.sewn())
                    findings = checks.run_all(garment, cloth, end, collision.positions, collision.triangles)
                    self.assertTrue(all(not f.count and not f.skipped for f in findings),
                                    [(f.kind, f.count, f.message) for f in findings])
                finally:
                    simulation.close()

    def test_y_branch_and_long_neck_on_a_four_legged_form(self):
        obj = branched()
        self.make(obj, lambda face: .25 < (obj.matrix_world @ face.calc_center_median()).z < 1.12)
        self.setUp()
        obj = branched(animal=True)
        obj.rotation_euler = (.2, -.15, .65)
        obj.scale = (.75, .75, .75)
        bpy.context.view_layer.update()
        # Select in its own coordinates before its arbitrary world transform.
        self.make(obj, lambda face: .78 < face.calc_center_median().z + obj.location.z < 1.22)

    def test_real_sizes_and_unapplied_rotated_nonuniform_and_negative_scale(self):
        for height, ease in ((.2, 3), (8., 15), (5.6, 3)):
            self.setUp()
            obj = cylinder()
            factor = height / .7
            obj.scale = (factor, factor * .8, factor)
            obj.rotation_euler = (.7, -.35, 1.2)
            obj.location = (2, -1, .5)
            bpy.context.view_layer.update()
            self.make(obj, ease=ease)
        self.setUp()
        obj = cylinder()
        obj.scale.x = -1
        self.make(obj)
        self.setUp()
        obj = cylinder()
        for vertex in obj.data.vertices:
            vertex.co *= 100000
        obj.scale = (.2 / (.7 * 100000),) * 3
        self.make(obj, ease=3)

    def test_pose_uses_evaluated_armature_without_changing_the_cage(self):
        obj = cylinder(rings=5)
        cage = np.array([v.co for v in obj.data.vertices])
        bpy.ops.object.armature_add(location=(0, 0, 1))
        rig = bpy.context.object
        group = obj.vertex_groups.new(name=rig.data.bones[0].name)
        group.add(list(range(len(obj.data.vertices))), 1, "REPLACE")
        modifier = obj.modifiers.new("Pose", "ARMATURE")
        modifier.object = rig
        rig.pose.bones[0].rotation_mode = "XYZ"
        rig.pose.bones[0].rotation_euler = (.65, .2, .4)
        bpy.context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        root, _, _, positions = self.make(obj)
        np.testing.assert_array_equal(np.array([v.co for v in obj.data.vertices]), cage)
        evaluated, _, _, _, _ = surface_pattern.read_selection(bpy.context)
        original = cage + np.array(obj.location)
        self.assertGreater(np.linalg.norm(evaluated - original, axis=1).max(), .1)
        self.assertLess(np.linalg.norm(positions.mean(axis=0) - evaluated.mean(axis=0)), .1)

    def test_dense_twenty_thousand_quad_surface(self):
        obj = cylinder(segments=128, rings=156)
        self.assertEqual(len(obj.data.polygons), 19968)
        self.make(obj)
        self.setUp()
        obj = cylinder(segments=128, rings=156)
        for v in obj.data.vertices:
            q = (v.co.z + .35) * 1.5
            x, y = v.co.x, v.co.y
            v.co = ((.6 + x) * math.cos(q), y, (.6 + x) * math.sin(q))
        self.make(obj)

    def test_inward_closed_source_uses_outward_room_without_editing_normals(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=.25, location=(0, 0, 1))
        obj = bpy.context.object
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
        bm.free()
        self.make(obj, lambda f: f.calc_center_median().z > .08)

    def test_hole_and_open_mesh(self):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=9, y_subdivisions=9, size=.6)
        obj = bpy.context.object
        _, garment, _, _ = self.make(obj, lambda f: f.calc_center_median().length > .1)
        self.assertTrue(any(line.hole for line in garment.pieces[0].lines))
        self.assertIsNone(bpy.context.scene.designblender.body)

    def test_isolated_mark_inside_selected_faces_warns_about_missing_sewing(self):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=.4)
        obj = bpy.context.object
        center = min(obj.data.vertices, key=lambda v: v.co.length)
        edge = next(e for e in obj.data.edges if center.index in e.vertices[:])
        edge.use_seam = True
        select_faces(obj)
        with redirect_stdout(io.StringIO()) as report:
            self.assertEqual(bpy.ops.designblender.pattern_from_faces(), {"FINISHED"})
        self.assertIn("Made 1 piece with 0 seams.", report.getvalue())
        self.assertIn("Warning: Some internal lines were not sewn", report.getvalue())

    def test_add_to_moved_current_garment_carries_the_old_shape(self):
        obj = cylinder()
        select_faces(obj)
        garment = document.new_garment("Existing")
        piece = editing.add_rectangle(garment, "Old panel", (0, 0), (.15, .2))
        piece.placement = document.Placement(location=(2, 2, 2))
        root = store.create(bpy.context, garment)
        root.matrix_world = Matrix.Translation((1, 2, 0)) @ Matrix.Rotation(.3, 4, "Z")
        state_root = bpy.context.scene.designblender
        state_root.garment = root
        shape_object.sync(root, garment)
        before = shape_object.read(shape_object.find(root))
        self.assertEqual(bpy.ops.designblender.pattern_from_faces(new_garment=False), {"FINISHED"})
        self.assertEqual(state.root(bpy.context), root)
        _, after, mesh, positions = prepared()
        kept = mesh.vertex_piece == mesh.pieces.index(piece.id)
        np.testing.assert_allclose(positions[kept], before.positions, atol=1e-6)
        self.assertEqual(len(after.pieces), 2)
        reset_mesh, reset, _ = shape_object.starting_shape(root, after, [after.pieces[-1].id])
        self.assertTrue(np.isfinite(reset).all())
        self.assertEqual(reset_mesh.pieces, mesh.pieces)

    def test_topology_modifiers_empty_selection_and_nonmanifold_are_atomic_refusals(self):
        obj = cylinder()
        obj.modifiers.new("Subdivision", "SUBSURF")
        select_faces(obj)
        with self.assertRaisesRegex(RuntimeError, "topology"):
            bpy.ops.designblender.pattern_from_faces()
        self.assertFalse(store.roots(bpy.context.scene))
        bpy.ops.object.mode_set(mode="OBJECT")
        obj.modifiers.clear()
        select_faces(obj, lambda face: False)
        with self.assertRaisesRegex(RuntimeError, "Select some faces"):
            bpy.ops.designblender.pattern_from_faces()
        self.assertFalse(store.roots(bpy.context.scene))
        bpy.ops.object.mode_set(mode="OBJECT")
        mesh = bpy.data.meshes.new("Non-manifold")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)], [],
                         [(0, 1, 2), (1, 0, 3), (0, 1, 4)])
        obj = bpy.data.objects.new("Non-manifold", mesh)
        bpy.context.collection.objects.link(obj)
        bpy.ops.object.select_all(action="DESELECT")
        select_faces(obj)
        with self.assertRaisesRegex(RuntimeError, "non-manifold"):
            bpy.ops.designblender.pattern_from_faces()
        self.assertFalse(store.roots(bpy.context.scene))

    def test_short_real_simulations_close_seams_and_keep_size_and_clearance(self):
        for taper in (False, True, "cap"):
            self.setUp()
            if taper == "cap":
                bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=.25, location=(0, 0, 1))
                obj = bpy.context.object
                self.make(obj, lambda f: f.calc_center_median().z > .08)
            else:
                obj = cylinder(segments=32, taper=taper)
                self.make(obj)
            root, garment, _, _ = prepared()
            garment.particle_distance = .04
            mesh = meshing.build(garment, cdt)
            positions, missing = drape.transfer(shape_object.read(shape_object.find(root)), mesh)
            self.assertFalse(missing)
            data, _ = solver.cloth_input(garment, mesh, positions)
            collision = body.read(bpy.context, obj)
            simulation = solver.backend().start(data, [collision], gravity=0)
            try:
                for _ in range(60):
                    simulation.step(1 / 120)
                end = simulation.positions()
                self.assertTrue(simulation.sewn())
                findings = checks.run_all(garment, mesh, end, collision.positions, collision.triangles)
                self.assertTrue(all(not f.count and not f.skipped for f in findings), [(f.kind, f.message) for f in findings])
                np.testing.assert_allclose(np.ptp(end, axis=0), np.ptp(positions, axis=0), rtol=.12, atol=.005)
                print(f"[real solver: {len(end)} vertices, 60 steps, all checks clean] ", end="", flush=True)
            finally:
                simulation.close()

    def test_a_strip_too_narrow_for_the_fabric_is_an_atomic_refusal(self):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=8, size=.1)
        obj = bpy.context.object
        obj.scale.x = .01
        select_faces(obj)
        with self.assertRaisesRegex(RuntimeError, "too close|wider piece"):
            bpy.ops.designblender.pattern_from_faces()
        self.assertFalse(store.roots(bpy.context.scene))
        self.assertEqual(obj.mode, "EDIT")

    def test_a_mesh_template_inside_the_chosen_body_is_an_atomic_refusal(self):
        bpy.ops.mesh.primitive_cube_add(size=.5)
        bpy.context.scene.designblender.body = bpy.context.object
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=.1)
        obj = bpy.context.object
        select_faces(obj)
        with self.assertRaisesRegex(RuntimeError, "chosen Body"):
            bpy.ops.designblender.pattern_from_faces()
        self.assertFalse(store.roots(bpy.context.scene))
        self.assertEqual(obj.mode, "EDIT")

    def test_adding_the_same_surface_twice_refuses_overlapping_cloth(self):
        source = cylinder()
        select_faces(source)
        garment = document.new_garment("Layers")
        garment.particle_distance = .04
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        self.assertEqual(bpy.ops.designblender.pattern_from_faces(new_garment=False), {"FINISHED"})
        before = root[store.PROPERTY]
        with self.assertRaisesRegex(RuntimeError, "overlaps"):
            bpy.ops.designblender.pattern_from_faces(new_garment=False)
        self.assertEqual(root[store.PROPERTY], before)
        self.assertEqual(len(store.load(root).pieces), 1)

    def test_short_gravity_drape_keeps_seams_closed_and_cloth_outside(self):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=.25, location=(0, 0, 1))
        obj = bpy.context.object
        root, garment, _, _ = self.make(obj, lambda f: f.calc_center_median().z > .08)
        garment.particle_distance = .03
        mesh = meshing.build(garment, cdt)
        positions, missing = drape.transfer(shape_object.read(shape_object.find(root)), mesh)
        self.assertFalse(missing)
        data, _ = solver.cloth_input(garment, mesh, positions)
        collision = body.read(bpy.context, obj)
        simulation = solver.backend().start(data, [collision], gravity=-9.81)
        try:
            for _ in range(60):
                simulation.step(1 / 120)
            end = simulation.positions()
            self.assertTrue(simulation.sewn())
            self.assertLess(end[:, 2].mean(), positions[:, 2].mean() - .001)
            findings = checks.run_all(garment, mesh, end, collision.positions, collision.triangles)
            self.assertTrue(all(not f.count and not f.skipped for f in findings), [(f.kind, f.message) for f in findings])
            body_tree = BVHTree.FromPolygons(collision.positions.tolist(), collision.triangles.tolist(), all_triangles=True)
            cloth_tree = BVHTree.FromPolygons(end.tolist(), mesh.triangles.tolist(), all_triangles=True)
            self.assertFalse(body_tree.overlap(cloth_tree))
            edges = np.unique(np.sort(mesh.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
            length = np.linalg.norm(end[edges[:, 1]] - end[edges[:, 0]], axis=1)
            rest = np.linalg.norm(mesh.rest[edges[:, 1]] - mesh.rest[edges[:, 0]], axis=1)
            self.assertLess(np.mean(np.abs(length / rest - 1)), .05)
            self.assertLess((length / rest).max(), 1.2)
        finally:
            simulation.close()

    def test_save_reload_and_pattern_edit_keep_the_curved_shape(self):
        root, garment, mesh, positions = self.make(cylinder())
        text = document.dumps(garment)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "surface.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(path))
            bpy.ops.wm.open_mainfile(filepath=str(path))
        root, garment, restored, kept = prepared()
        self.assertEqual(document.dumps(garment), text)
        np.testing.assert_array_equal(restored.triangles, mesh.triangles)
        np.testing.assert_allclose(kept, positions, atol=1e-6)
        piece = garment.pieces[0]
        point = piece.outline[0].start
        x, y = piece.points[point]
        piece.points[point] = (x + .002, y)
        store.save(root, garment)
        shape_object.sync(root, garment)
        edited = shape_object.read(shape_object.find(root))
        radius = np.linalg.norm(edited.positions[:, :2], axis=1)
        self.assertGreater(radius.min(), .2)
        self.assertLess(radius.max(), .24)


if __name__ == "__main__":
    unittest.main()
