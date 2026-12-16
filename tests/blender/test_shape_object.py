# SPDX-License-Identifier: Apache-2.0
import time
import unittest

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from designblender.blender import drape_run, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import drape, meshing, placement
from designblender.core.document import Placement
from samples import add_rectangle, two_panels
from small_details import pattern


def roll(rest):
    """Bend cloth into a 0.2 m radius cylinder, a shape with no stretch."""
    angle = rest[:, 0] / 0.2
    return np.column_stack([0.2 * np.sin(angle), -0.2 * np.cos(angle), 1 + rest[:, 1]])


# Flat triangles with 13 mm edges sit up to 0.11 mm inside that cylinder.
FLATNESS = 2e-4


def shape_of(mesh, positions):
    return drape.Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles, positions)


class TransferTest(unittest.TestCase):
    def setUp(self):
        self.g = two_panels()
        self.old = meshing.build(self.g, cdt)
        self.shape = shape_of(self.old, roll(self.old.rest))

    def test_same_mesh_is_unchanged(self):
        positions, missing = drape.transfer(self.shape, self.old)
        self.assertEqual(missing, [])
        np.testing.assert_allclose(positions, self.shape.positions, atol=1e-12)

    def test_new_resolution_follows_the_surface(self):
        self.g.particle_distance = 0.006
        mesh = meshing.build(self.g, cdt)
        positions, _ = drape.transfer(self.shape, mesh)
        np.testing.assert_allclose(positions, roll(mesh.rest), atol=FLATNESS)

    def test_curved_bodice_keeps_its_drape_after_remeshing(self):
        g = pattern("curves", 0.02)
        old = meshing.build(g, cdt)
        shape = shape_of(old, roll(old.rest))
        g.particle_distance = 0.01
        mesh = meshing.build(g, cdt)
        positions, missing = drape.transfer(shape, mesh)
        self.assertEqual(missing, [])
        np.testing.assert_allclose(positions, roll(mesh.rest), atol=6e-4)

    def test_grown_piece_continues_the_shape(self):
        front = self.g.pieces[0]
        front.points = {k: (x, y * 1.05) for k, (x, y) in front.points.items()}  # 3 cm longer
        mesh = meshing.build(self.g, cdt)
        positions, _ = drape.transfer(self.shape, mesh)
        inside = mesh.rest[:, 1] <= 0.6
        np.testing.assert_allclose(positions[inside], roll(mesh.rest[inside]), atol=FLATNESS)
        # Past the old edge the curve can only be continued approximately.
        np.testing.assert_allclose(positions, roll(mesh.rest), atol=2e-3)

    def test_smaller_and_new_pieces(self):
        front = self.g.pieces[0]
        front.points = {k: (x * 0.8, y) for k, (x, y) in front.points.items()}
        new = add_rectangle(self.g, "Pocket", 0.1, 0.1)
        mesh = meshing.build(self.g, cdt)
        positions, missing = drape.transfer(self.shape, mesh)
        self.assertEqual(missing, [new.id])
        pocket = mesh.vertex_piece == 2
        self.assertTrue(np.isnan(positions[pocket]).all())
        np.testing.assert_allclose(positions[~pocket], roll(mesh.rest[~pocket]), atol=1e-3)

    def test_speed(self):
        self.g.particle_distance = 0.005
        mesh = meshing.build(self.g, cdt)
        shape = shape_of(mesh, roll(mesh.rest))
        self.g.particle_distance = 0.0051
        other = meshing.build(self.g, cdt)
        start = time.perf_counter()
        positions, _ = drape.transfer(shape, other)
        print(f"{len(other.rest)} vertices in {time.perf_counter() - start:.2f} s ", end="")
        np.testing.assert_allclose(positions, roll(other.rest), atol=FLATNESS)


class ShapeObjectTest(unittest.TestCase):
    def test_touching_pair_stays_exact_with_an_open_third_sewn_layer(self):
        from types import SimpleNamespace
        chains = [meshing.SeamChain('first', np.array([0]), np.array([1])),
                  meshing.SeamChain('second', np.array([1]), np.array([2]))]
        positions = np.array([[.1, .2, 1.5], [.1 + 6e-8, .2, 1.5], [.1 + .0008, .2, 1.5]])
        fixed = shape_object._coincident_seams(SimpleNamespace(chains=chains), positions)
        np.testing.assert_array_equal(fixed[0], fixed[1])
        np.testing.assert_allclose(fixed[0], positions[:2].mean(axis=0), atol=1e-15)
        np.testing.assert_array_equal(fixed[2], positions[2])
        np.testing.assert_array_equal(positions[2], [.1008, .2, 1.5])

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.g = two_panels()
        self.root = store.create(bpy.context, self.g)

    def test_final_check_matches_mesh_readback_on_a_moved_garment(self):
        from types import SimpleNamespace
        self.root.matrix_world = Matrix.Translation((.22, -.15, .2)) @ Matrix.Rotation(.28, 4, "Z")
        bpy.context.view_layer.update()
        mesh = meshing.build(self.g, cdt)
        points = roll(mesh.rest)
        obj = shape_object.show(self.root, mesh, points)
        member = SimpleNamespace(region=slice(3, None), shape_matrix=shape_object.world_matrix(obj))
        outfit = np.vstack([points[:3], points])
        shown = drape_run.storage([member])(outfit)
        np.testing.assert_array_equal(shown[3:], shape_object.read(obj).positions)
        np.testing.assert_array_equal(shown[:3], outfit[:3])

    def test_round_trip_with_a_moved_root(self):
        self.root.matrix_world = Matrix.Translation((1, 2, 3)) @ Matrix.Rotation(0.5, 4, "Z")
        bpy.context.view_layer.update()
        mesh = meshing.build(self.g, cdt)
        self.assertIsNone(shape_object.find(self.root))
        obj = shape_object.show(self.root, mesh, roll(mesh.rest))
        self.assertIs(shape_object.find(self.root), obj)
        shape = shape_object.read(obj)
        self.assertEqual(shape.pieces, mesh.pieces)
        np.testing.assert_array_equal(shape.vertex_piece, mesh.vertex_piece)
        np.testing.assert_array_equal(shape.triangles, mesh.triangles)
        np.testing.assert_allclose(shape.rest, mesh.rest, atol=1e-6)
        np.testing.assert_allclose(shape.positions, roll(mesh.rest), atol=1e-5)

    def test_pattern_point(self):
        mesh = meshing.build(self.g, cdt)
        obj = shape_object.show(self.root, mesh, roll(mesh.rest))
        triangle = len(mesh.triangles) - 1  # on the back
        piece, point = shape_object.pattern_point(obj, triangle, (0.5, 0.25, 0.25))
        self.assertEqual(piece, self.g.pieces[1].id)
        expected = np.dot((0.5, 0.25, 0.25), mesh.rest[mesh.triangles[triangle]])
        np.testing.assert_allclose(point, expected, atol=1e-6)

    def test_replacing_keeps_the_object_and_materials(self):
        mesh = meshing.build(self.g, cdt)
        obj = shape_object.show(self.root, mesh, roll(mesh.rest))
        obj.data.materials.append(bpy.data.materials.new("Denim"))
        before = len(bpy.data.meshes)
        self.g.particle_distance = 0.02
        mesh = meshing.build(self.g, cdt)
        self.assertEqual(shape_object.show(self.root, mesh, roll(mesh.rest)), obj)
        self.assertEqual(len(obj.data.vertices), len(mesh.rest))
        self.assertEqual([m.name for m in obj.data.materials], ["Default", "Denim"])
        self.assertEqual(len(bpy.data.meshes), before)

    def test_edit_mode_reads_hand_edits_and_refuses_changes(self):
        self.g.pieces[0].placement = Placement()
        mesh, positions, _ = shape_object.starting_shape(self.root, self.g)
        obj = shape_object.show(self.root, mesh, positions)
        before, meshes = shape_object.read(obj), len(bpy.data.meshes)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            edit = bmesh.from_edit_mesh(obj.data)
            edit.verts.ensure_lookup_table()
            edit.verts[0].co.z += 0.25
            shape = shape_object.read(obj)
            np.testing.assert_allclose(shape.positions[0] - before.positions[0], (0, 0, 0.25), atol=1e-6)
            np.testing.assert_array_equal(shape.positions[1:], before.positions[1:])
            np.testing.assert_array_equal(shape.rest, before.rest)
            np.testing.assert_array_equal(shape.vertex_piece, before.vertex_piece)
            np.testing.assert_array_equal(shape.triangles, before.triangles)
            with self.assertRaisesRegex(placement.PlacementError, "Leave Edit Mode"):
                shape_object.sync(self.root, self.g, [self.g.pieces[0].id])
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        self.assertEqual(len(bpy.data.meshes), meshes)
        np.testing.assert_array_equal(shape_object.read(obj).positions, shape.positions)

    def test_starting_shape(self):
        front, back = self.g.pieces
        mesh, _, left_out = shape_object.starting_shape(self.root, self.g)
        self.assertEqual((mesh.pieces, left_out), ([], [front, back]))
        front.placement = Placement(location=(0.0, 0.0, 2.0))
        mesh, positions, left_out = shape_object.starting_shape(self.root, self.g)
        self.assertEqual((mesh.pieces, left_out), ([front.id], [back]))
        np.testing.assert_allclose(positions[:, 2], 2.0)

        # A shape moved by hand wins over the placement; new pieces use theirs.
        shape_object.show(self.root, mesh, positions + (0, 0, 1))
        back.placement = Placement()
        mesh, positions, left_out = shape_object.starting_shape(self.root, self.g)
        self.assertEqual(left_out, [])
        np.testing.assert_allclose(positions[mesh.vertex_piece == 0][:, 2], 3.0, atol=1e-6)
        np.testing.assert_allclose(positions[mesh.vertex_piece == 1][:, 2], 0.0, atol=1e-6)
