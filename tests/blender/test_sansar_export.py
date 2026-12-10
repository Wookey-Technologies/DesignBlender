# SPDX-License-Identifier: Apache-2.0
import math
import os
import struct
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import sansar_export, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import Fabric, Placement, Seam, Span, new_garment
from designblender.export import sansar, sansar_glb, sansar_payload
from samples import add_rectangle


def _closed_tube_garment(particle_distance=0.05):
    """Two rectangles sewn into a closed tube with both fronts facing outward."""
    g = new_garment("Tube")
    g.particle_distance = particle_distance
    front = add_rectangle(g, "Front", 0.5, 0.6)
    back = add_rectangle(g, "Back", 0.5, 0.6)
    # Front right (bottom->top) meets Back left (top->bottom reversed), and vice versa.
    g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[1].id)], [Span(back.outline[3].id, 1.0, 0.0)]))
    g.seams.append(Seam(g.new_id("seam"), [Span(front.outline[3].id)], [Span(back.outline[1].id, 1.0, 0.0)]))
    return g


def _tube_positions(mesh, gap=0.0, front_bulge=0.03):
    """Bend Front (-Y) and Back (+Y) into a cylinder with outward fronts.

    `gap` separates the two side seams by `gap` meters. `front_bulge` pushes
    the front slightly further toward -Y so -Y vs +Y orientation is unambiguous.
    """
    radius = 1.0 / (2.0 * math.pi)
    x = mesh.rest[:, 0]
    y = mesh.rest[:, 1]
    is_front = mesh.vertex_piece == 0
    pos = np.empty((len(x), 3), dtype=float)

    # Front: x=0 at (-R, 0), x=0.25 at (0, -R - bulge), x=0.5 at (+R, 0).
    theta = math.pi * (1.0 - x[is_front] / 0.5)
    pos[is_front, 0] = radius * np.cos(theta)
    pos[is_front, 1] = -(radius + front_bulge * np.sin(theta)) * np.sin(theta) - gap / 2.0
    pos[is_front, 2] = 0.7 + y[is_front]

    # Back: x=0 at (+R, 0), x=0.25 at (0, +R), x=0.5 at (-R, 0).
    phi = math.pi * (x[~is_front] / 0.5)
    pos[~is_front, 0] = radius * np.cos(phi)
    pos[~is_front, 1] = radius * np.sin(phi) + gap / 2.0
    pos[~is_front, 2] = 0.7 + y[~is_front]
    return pos


def _datablock_counts():
    return {
        "objects": len(bpy.data.objects),
        "meshes": len(bpy.data.meshes),
        "materials": len(bpy.data.materials),
        "images": len(bpy.data.images),
        "textures": len(bpy.data.textures),
    }


def _payload_version(gltf, binary):
    view = gltf["extensions"][sansar_glb.EXTENSION]["payloadBufferView"]
    raw = sansar_glb.buffer_view_bytes(gltf, binary, view)
    return struct.unpack_from("<I", raw, 8)[0]


class SansarExportBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.unit_settings.system = "METRIC"
        bpy.context.scene.unit_settings.scale_length = 1.0
        designblender.register()
        self.addCleanup(designblender.unregister)

    def _create_draped_tube(self, garment=None, gap=0.0):
        garment = garment or _closed_tube_garment()
        mesh = meshing.build(garment, cdt)
        pos = _tube_positions(mesh, gap=gap)
        root = store.create(bpy.context, garment)
        shape_object.show(root, mesh, pos)
        bpy.context.scene.designblender.garment = root
        return root, garment, mesh, pos

    def test_full_export_single_color_welded_v2_and_orientations(self):
        root, garment, mesh, _ = self._create_draped_tube()
        seam_pairs = sum(len(c.a) for c in mesh.chains)
        expected_particles = len(mesh.rest) - seam_pairs

        # Keep an existing selection and active object to verify preservation.
        cube_mesh = bpy.data.meshes.new("Keep")
        cube = bpy.data.objects.new("Keep", cube_mesh)
        bpy.context.scene.collection.objects.link(cube)
        cube.select_set(True)
        bpy.context.view_layer.objects.active = cube
        before = _datablock_counts()

        with tempfile.TemporaryDirectory() as folder:
            path_neg = os.path.join(folder, "tube_neg_y.glb")
            path_pos = os.path.join(folder, "tube_pos_y.glb")

            warnings = sansar_export.export(bpy.context, root, path_neg, facing="-Y", fabric="COTTON")
            self.assertEqual(warnings, [])
            self.assertEqual(_datablock_counts(), before)
            self.assertTrue(cube.select_get())
            self.assertIs(bpy.context.view_layer.objects.active, cube)

            raw_neg = open(path_neg, "rb").read()
            gltf_neg, payload_neg = sansar_glb.verify_garment_glb(raw_neg)
            _, bin_neg = sansar_glb.read_glb(raw_neg)

            self.assertEqual(_payload_version(gltf_neg, bin_neg), 2)
            self.assertEqual(len(payload_neg.rest), expected_particles)
            self.assertEqual(len(payload_neg.triangles) // 3, len(mesh.triangles))
            self.assertEqual(len(payload_neg.seams), 0)
            self.assertEqual(payload_neg.section_index_counts, [])
            self.assertEqual(len(payload_neg.corner_rest), len(payload_neg.triangles))
            # Cotton preset values carried through.
            for field_name, val in sansar.FABRICS["COTTON"][2].items():
                self.assertAlmostEqual(getattr(payload_neg, field_name), sansar_payload.f32(val), places=6)

            # Front bulge (-Y in Blender) rotated 180 deg around Z -> now protrudes toward +Y!
            ys_neg = [p[1] for p in payload_neg.arranged]
            self.assertGreater(max(ys_neg), abs(min(ys_neg)) + 0.02)

            # Export with facing="+Y" (no rotation) and Denim fabric.
            warnings = sansar_export.export(bpy.context, root, path_pos, facing="+Y", fabric="DENIM")
            self.assertEqual(warnings, [])
            self.assertEqual(_datablock_counts(), before)

            raw_pos = open(path_pos, "rb").read()
            gltf_pos, payload_pos = sansar_glb.verify_garment_glb(raw_pos)
            self.assertEqual(len(payload_pos.rest), expected_particles)
            for field_name, val in sansar.FABRICS["DENIM"][2].items():
                self.assertAlmostEqual(getattr(payload_pos, field_name), sansar_payload.f32(val), places=6)

            # Front bulge stays toward -Y when facing="+Y".
            ys_pos = [p[1] for p in payload_pos.arranged]
            self.assertGreater(abs(min(ys_pos)), max(ys_pos) + 0.02)

            # Exact 180-degree Z rotation relationship between -Y and +Y exports.
            arr_neg = np.array(payload_neg.arranged)
            arr_pos = np.array(payload_pos.arranged)
            np.testing.assert_allclose(arr_neg[:, 0], -arr_pos[:, 0], atol=1e-5)
            np.testing.assert_allclose(arr_neg[:, 1], -arr_pos[:, 1], atol=1e-5)
            np.testing.assert_allclose(arr_neg[:, 2], arr_pos[:, 2], atol=1e-5)

            # Outward normals check on both exports: every triangle faces away from the Z axis.
            for label, pg in (("-Y", payload_neg), ("+Y", payload_pos)):
                pts = np.array(pg.arranged)
                tris = np.array(pg.triangles).reshape(-1, 3)
                a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
                normals = np.cross(b - a, c - a)
                centers = (a + b + c) / 3.0
                radial = centers[:, 0] * normals[:, 0] + centers[:, 1] * normals[:, 1]
                self.assertTrue((radial > 0.0).all(), f"Found inward triangle for facing={label}")

    def test_two_fabric_colors_produce_v4_sections_and_warning(self):
        garment = _closed_tube_garment()
        red = Fabric(garment.new_id("fabric"), "Red", color=(0.8, 0.1, 0.1))
        blue = Fabric(garment.new_id("fabric"), "Blue", color=(0.1, 0.2, 0.85))
        garment.fabrics.extend([red, blue])
        garment.pieces[0].fabric = red.id
        garment.pieces[1].fabric = blue.id

        root, _, mesh, _ = self._create_draped_tube(garment=garment)
        front_tris = int((mesh.triangle_piece == 0).sum())
        back_tris = int((mesh.triangle_piece == 1).sum())

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "two_colors.glb")
            warnings = sansar_export.export(bpy.context, root, path, facing="-Y", fabric="SILK")
            self.assertEqual(len(warnings), 1)
            self.assertIn("Silk", warnings[0])

            raw = open(path, "rb").read()
            gltf, pg = sansar_glb.verify_garment_glb(raw)
            _, binary = sansar_glb.read_glb(raw)

            self.assertEqual(_payload_version(gltf, binary), 4)
            self.assertEqual(pg.section_index_counts, [3 * front_tris, 3 * back_tris])
            self.assertEqual(len(gltf["meshes"][0]["primitives"]), 2)
            colors = [m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in gltf["materials"]]
            np.testing.assert_allclose(colors[0], (0.8, 0.1, 0.1), atol=1e-5)
            np.testing.assert_allclose(colors[1], (0.1, 0.2, 0.85), atol=1e-5)

    def test_open_seam_refused_and_leaves_no_datablocks(self):
        root, _, _, _ = self._create_draped_tube(gap=0.015)
        shape_obj = shape_object.find(root)
        shape_obj.select_set(True)
        bpy.context.view_layer.objects.active = shape_obj
        before = _datablock_counts()

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "should_not_exist.glb")
            with self.assertRaises(sansar_export.ExportError) as ctx:
                sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")
            msg = str(ctx.exception)
            self.assertIn("Front", msg)
            self.assertIn("Back", msg)
            self.assertIn("15.0 mm", msg)
            self.assertFalse(os.path.exists(path))

        self.assertEqual(_datablock_counts(), before)
        self.assertTrue(shape_obj.select_get())
        self.assertIs(bpy.context.view_layer.objects.active, shape_obj)

    def test_cleanup_after_failure_during_gltf_export(self):
        root, _, _, _ = self._create_draped_tube()
        before = _datablock_counts()

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "fail.glb")
            orig = sansar_export._run_gltf_export
            try:
                def boom(_path):
                    raise sansar_export.ExportError("forced glTF failure")
                sansar_export._run_gltf_export = boom
                with self.assertRaisesRegex(sansar_export.ExportError, "forced glTF failure"):
                    sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")
                self.assertFalse(os.path.exists(path))
            finally:
                sansar_export._run_gltf_export = orig

        self.assertEqual(_datablock_counts(), before)

    def test_missing_3d_shape_and_unit_scale_refused(self):
        garment = _closed_tube_garment()
        root = store.create(bpy.context, garment)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "out.glb")
            with self.assertRaisesRegex(sansar_export.ExportError, "Simulate"):
                sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")

        # Add 3D shape, then change scene unit scale to something other than 1.0.
        mesh = meshing.build(garment, cdt)
        shape_object.show(root, mesh, _tube_positions(mesh))
        bpy.context.scene.unit_settings.scale_length = 0.01
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "out.glb")
            with self.assertRaisesRegex(sansar_export.ExportError, "Unit Scale"):
                sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")

    def test_left_out_piece_reported_as_warning_and_pattern_edit_transfers(self):
        root, garment, _, _ = self._create_draped_tube()
        # Add an unplaced piece (left out) and tweak particle_distance so starting_shape transfers.
        garment = store.load(root)
        add_rectangle(garment, "Collar", 0.2, 0.1)
        garment.particle_distance = 0.045
        store.save(root, garment)

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "edited.glb")
            warnings = sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")
            self.assertTrue(any("Collar" in w for w in warnings), warnings)
            sansar_glb.verify_garment_glb(open(path, "rb").read())

    def test_operator_exports_current_garment(self):
        root, _, _, _ = self._create_draped_tube()
        before = _datablock_counts()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "op.glb")
            res = bpy.ops.designblender.export_sansar(filepath=path, facing="-Y", fabric="JERSEY")
            self.assertEqual(res, {"FINISHED"})
            _, pg = sansar_glb.verify_garment_glb(open(path, "rb").read())
            for field_name, val in sansar.FABRICS["JERSEY"][2].items():
                self.assertAlmostEqual(getattr(pg, field_name), sansar_payload.f32(val), places=6)
        self.assertEqual(_datablock_counts(), before)
