# SPDX-License-Identifier: Apache-2.0
import math
import os
import struct
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import body, drape_record, sansar_export, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import meshing
from designblender.core.document import Attachment, Fabric, Placement, Seam, Span, new_garment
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


def _welded_particle_ids(mesh):
    """Independently compute welded particle IDs from mesh seam chains."""
    n = len(mesh.rest)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for chain in mesh.chains:
        for a, b in zip(chain.a.tolist(), chain.b.tolist()):
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
    roots = sorted({find(v) for v in range(n)})
    root_to_pid = {r: pid for pid, r in enumerate(roots)}
    return np.array([root_to_pid[find(v)] for v in range(n)], dtype=int)


def _assert_corner_rest_matches_pattern(case, mesh, pg):
    """Compare decoded corner-rest edge lengths against source pattern edges via particle IDs."""
    v2p = _welded_particle_ids(mesh)
    expected = {}
    for tri in mesh.triangles:
        pids = tuple(int(v2p[v]) for v in tri)
        key = tuple(sorted(pids))
        edges = {}
        for k in range(3):
            pa, pb = pids[k], pids[(k + 1) % 3]
            va, vb = int(tri[k]), int(tri[(k + 1) % 3])
            edges[tuple(sorted((pa, pb)))] = float(np.linalg.norm(mesh.rest[vb] - mesh.rest[va]))
        expected[key] = edges

    seen = set()
    case.assertEqual(len(pg.corner_rest), len(pg.triangles))
    for i in range(0, len(pg.triangles), 3):
        pids = (pg.triangles[i], pg.triangles[i + 1], pg.triangles[i + 2])
        corners = [np.array(pg.corner_rest[i + k], dtype=float) for k in range(3)]
        for c in corners:
            case.assertAlmostEqual(c[2], 0.0, places=6)
        key = tuple(sorted(pids))
        case.assertIn(key, expected)
        seen.add(key)
        for k in range(3):
            edge_key = tuple(sorted((pids[k], pids[(k + 1) % 3])))
            actual_len = float(np.linalg.norm(corners[(k + 1) % 3] - corners[k]))
            case.assertAlmostEqual(actual_len, expected[key][edge_key], places=5)
    case.assertEqual(len(seen), len(expected))


class SansarExportBlenderTest(unittest.TestCase):
    def test_wind_is_left_out_with_a_plain_message_in_both_formats(self):
        root, _, _, _ = self._create_draped_tube()
        bpy.ops.designblender.add_wind()
        bpy.context.view_layer.update()
        with tempfile.TemporaryDirectory(dir='.') as folder:
            for format in ('V1', 'V2'):
                warnings = sansar_export.export(bpy.context, root, os.path.join(folder, f'{format}.glb'), format=format)
                self.assertTrue(any('leaves out wind' in warning for warning in warnings))

    def test_v1_reader_accepts_a_garment_with_held_bands_and_no_added_pin_weights(self):
        garment = _closed_tube_garment()
        garment.attachments.append(Attachment(garment.new_id("attachment"), "waist",
                                             [Span(p.outline[2].id) for p in garment.pieces]))
        root, *_ = self._create_draped_tube(garment)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "held.glb")
            warnings = sansar_export.export(bpy.context, root, path)
            self.assertEqual(len(warnings), 1)
            self.assertIn("held bands", warnings[0])
            with open(path, "rb") as stream:
                data = stream.read()
            sansar_glb.verify_garment_glb(data)
            gltf, binary = sansar_glb.read_glb(data)
            info = gltf["extensions"][sansar_glb.EXTENSION]
            self.assertEqual(info["schemaVersion"], 1)
            self.assertNotIn("attachments", info)
            payload = sansar_payload.decode(sansar_glb.buffer_view_bytes(gltf, binary, info["payloadBufferView"]))
            self.assertFalse(any(payload.pins))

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

    def test_v1_bytes_are_identical_with_or_without_a_drape_record(self):
        root, _, _, positions = self._create_draped_tube()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "tube.glb")
            warnings = sansar_export.export(bpy.context, root, path)
            with open(path, "rb") as stream:
                before = stream.read()
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1)
            snapshot = body.read(bpy.context, bpy.context.object)
            drape_record.write(shape_object.find(root).data, snapshot, positions, True)
            self.assertIsNotNone(sansar_export.read_body_record(root)[0])
            self.assertEqual(sansar_export.export(bpy.context, root, path), warnings)
            with open(path, "rb") as stream:
                self.assertEqual(stream.read(), before)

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
            _assert_corner_rest_matches_pattern(self, mesh, payload_neg)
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
            _assert_corner_rest_matches_pattern(self, mesh, payload_pos)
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
            _assert_corner_rest_matches_pattern(self, mesh, pg)
            self.assertEqual(len(gltf["meshes"][0]["primitives"]), 2)
            colors = [m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in gltf["materials"]]
            np.testing.assert_allclose(colors[0], (0.8, 0.1, 0.1), atol=1e-5)
            np.testing.assert_allclose(colors[1], (0.1, 0.2, 0.85), atol=1e-5)

    def test_v1_checks_open_seams_and_exports_the_sewn_starter_pockets(self):
        with tempfile.TemporaryDirectory() as folder:
            for kind in ("hooded_jacket", "shirt"):
                with self.subTest(starter=kind):
                    self.assertEqual(bpy.ops.designblender.add_starter(kind=kind, pockets=True), {"FINISHED"})
                    path = os.path.join(folder, kind + ".glb")
                    root = state.root(bpy.context)
                    with self.assertRaisesRegex(sansar.ExportError, "still open"):
                        sansar_export.export(bpy.context, root, path, format="V1")
                    self.assertFalse(os.path.exists(path))

                    # Use just the flat left front and patch to exercise the real
                    # pocket corners and baked thread without a full drape.
                    g = store.load(root)
                    for p in g.pieces:
                        if p.name not in ("Left Front", "Left Pocket"):
                            p.placement = None
                    mesh = meshing.build(g, cdt, [p.id for p in g.pieces if p.placement])
                    seam, = mesh.chains
                    pos = np.column_stack((mesh.rest, mesh.vertex_piece * seam.gap))
                    front = store.create(bpy.context, g)
                    shape_object.show(front, mesh, pos)
                    sansar_export.export(bpy.context, front, path, texture_size=1024)
                    with open(path, "rb") as stream:
                        doc, payload = sansar_glb.verify_garment_glb(stream.read())
                    self.assertTrue(doc["images"])
                    self.assertEqual(payload.seams, [])
                    # At a stitch, two pattern charts share the same particle.
                    charts = {}
                    for vertex, rest in zip(payload.triangles, payload.corner_rest):
                        charts.setdefault(vertex, set()).add(rest)
                    joined = [v for v, points in charts.items() if len(points) > 1]
                    self.assertEqual(len(joined), 2 * len(seam.a) - 1)
                    np.testing.assert_array_equal(np.array(payload.arranged)[joined, 2], 0)

    def test_v1_draped_jacket_keeps_both_pockets_ordinary_seams_and_thread(self):
        from pathlib import Path
        from designblender import solver
        from designblender.blender import start_clearance
        from designblender.core import checks, stitches, surface_seams
        from test_placement_tools import make_remeshed_body

        skin = body.read(bpy.context, make_remeshed_body())
        self.assertEqual(bpy.ops.designblender.add_starter(kind="hooded_jacket", pockets=True), {"FINISHED"})
        root = state.root(bpy.context)
        g = store.load(root)
        for stitch in g.stitches:
            stitch.color = (1., 0., 0.)
        store.save(root, g)
        mesh, start, missing = shape_object.starting_shape(root, g)
        self.assertFalse(missing)
        data, _ = solver.cloth_input(g, mesh, start)
        start_clearance.prepare([(root.name, data, False)], [skin])
        sim = solver.backend().start(data, [skin])
        try:
            for _ in range(240):
                sim.step(1 / 120)
                if sim.sewn():
                    break
            self.assertTrue(sim.sewn())
            pos = sim.positions().copy()
        finally:
            sim.close()
        shape_object.move(shape_object.find(root), pos)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "jacket.glb")
            sansar_export.export(bpy.context, root, str(path), facing="+Y", texture_size=2048)
            raw = path.read_bytes()
            doc, payload = sansar_glb.verify_garment_glb(raw)
            _, binary = sansar_glb.read_glb(raw)
            png = Path(folder, "thread.png")
            png.write_bytes(sansar_glb.buffer_view_bytes(doc, binary, doc["images"][0]["bufferView"]))
            image = bpy.data.images.load(str(png))
            try:
                pixels = np.empty((2048, 2048, 4), np.float32)
                image.pixels.foreach_get(pixels.ravel())
            finally:
                bpy.data.images.remove(image)

        points = np.array(payload.arranged)
        triangles = np.array(payload.triangles).reshape(-1, 3)
        self.assertEqual(checks.check_cloth_crossings(points, triangles).count, 0)
        binding = _welded_particle_ids(mesh)
        edges = {(a, b) for face in triangles for a, b in zip(face, np.roll(face, -1))}
        boundary = {v for a, b in edges if (b, a) not in edges for v in (a, b)}
        for chain in mesh.chains:
            if not chain.gap:
                path = binding[chain.a]
                for a, b in zip(path, path[1:]):
                    self.assertIn((a, b), edges)
                    self.assertIn((b, a), edges)

        # Identify the exported pieces by their UV charts, even if glTF reordered the faces.
        pieces = [g.piece(pid) for pid in mesh.pieces]
        original = sansar.pattern_uvs(pieces, mesh)
        uv = np.array(payload.uvs).reshape(-1, 2)[payload.render_triangles].reshape(-1, 3, 2)

        def chart(index):
            pattern = original[mesh.triangle_piece == index].reshape(-1, 2)
            low, high = pattern.min(axis=0), pattern.max(axis=0)
            own = ((uv >= low - 1e-6) & (uv <= high + 1e-6)).all(axis=(1, 2))
            return triangles[own], low, high

        found = set()
        for _, patch, panel, _ in surface_seams.supports(g, mesh, pos, mesh.chains):
            index = mesh.vertex_piece[patch[0]]
            piece = pieces[index]
            found.add(piece.name)
            pocket, low, high = chart(index)
            front, _, _ = chart(mesh.vertex_piece[panel[0]])
            shared = np.intersect1d(pocket, front)
            self.assertEqual(len(shared), 2 * len(patch) - 1)
            self.assertTrue(set(binding[patch]) <= set(shared))
            for a, b in zip(panel, panel[1:]):
                midpoint = (pos[a] + pos[b]) / 2
                self.assertLess(np.linalg.norm(points[shared] - midpoint, axis=1).min(), 1e-6)
            mouth = binding[mesh.edge_vertices[piece.outline[-1].id]]
            self.assertGreater(len(mouth), 2)
            self.assertTrue(set(mouth) <= boundary)
            self.assertTrue(set(mouth[1:-1]) <= set(np.setdiff1d(pocket, front)))
            self.assertTrue(set(mouth[[0, -1]]) <= set(shared))

            # Sample the actual image at the centers of the edge and hem dashes.
            flat = mesh.rest[mesh.vertex_piece == index]
            thread = stitches.segments(g, piece.id)
            xy = (thread.positions.mean(axis=1) - flat.min(axis=0)) / np.ptp(flat, axis=0)
            x, y = ((low + xy * (high - low)) * 2048).astype(int).T
            red = pixels[y, x, 0]
            cx, cy = ((low + high) / 2 * 2048).astype(int)
            self.assertEqual(len(set(thread.ids)), 2)
            for row in set(thread.ids):
                self.assertGreater(np.mean(red[thread.ids == row] - pixels[cy, cx, 0] > .04), .9)

        self.assertEqual(found, {"Left Pocket", "Right Pocket"})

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

    def test_selected_object_in_another_scene_does_not_leak(self):
        root, _, _, _ = self._create_draped_tube()
        other_scene = bpy.data.scenes.new("OtherScene")
        other_mesh = bpy.data.meshes.new("OtherSceneMesh")
        other_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        other_obj = bpy.data.objects.new("OtherSceneObject", other_mesh)
        other_scene.collection.objects.link(other_obj)
        other_obj.select_set(True, view_layer=other_scene.view_layers[0])

        before = _datablock_counts()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "active_scene_only.glb")
            sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")
            raw = open(path, "rb").read()
            gltf, _ = sansar_glb.verify_garment_glb(raw)
            self.assertEqual(len(gltf["meshes"]), 1)
            names = [n.get("name", "") for n in gltf.get("nodes", [])]
            self.assertNotIn("OtherSceneObject", names)
        self.assertEqual(_datablock_counts(), before)

    def test_mirrored_world_transform_refused(self):
        root, _, _, _ = self._create_draped_tube()
        shape_obj = shape_object.find(root)
        before = _datablock_counts()

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mirrored.glb")

            # Negative scale on the 3D shape object itself.
            shape_obj.scale = (-1.0, 1.0, 1.0)
            with self.assertRaises(sansar_export.ExportError) as ctx:
                sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")
            self.assertIn("mirrored", str(ctx.exception).lower())
            self.assertIn("scale", str(ctx.exception).lower())
            self.assertFalse(os.path.exists(path))

            # Negative scale inherited from the garment root object.
            shape_obj.scale = (1.0, 1.0, 1.0)
            root.scale = (-1.0, 1.0, 1.0)
            with self.assertRaises(sansar_export.ExportError) as ctx:
                sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")
            self.assertIn("mirrored", str(ctx.exception).lower())
            self.assertFalse(os.path.exists(path))

        self.assertEqual(_datablock_counts(), before)

    def test_edit_mode_refused(self):
        root, _, _, _ = self._create_draped_tube()
        shape_obj = shape_object.find(root)
        shape_obj.select_set(True)
        bpy.context.view_layer.objects.active = shape_obj
        bpy.ops.object.mode_set(mode="EDIT")
        before = _datablock_counts()

        try:
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "edit_mode.glb")
                with self.assertRaisesRegex(
                    sansar_export.ExportError, "Switch to Object Mode before exporting"
                ):
                    sansar_export.export(bpy.context, root, path, facing="-Y", fabric="COTTON")
                self.assertFalse(os.path.exists(path))
            self.assertEqual(_datablock_counts(), before)
        finally:
            if bpy.context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")

    def test_sansar_panel_uses_property_split(self):
        class _Layout:
            def __init__(self):
                self.use_property_split = False
                self.use_property_decorate = True
                self.props = []

            def prop(self, _data, name, **_kwargs):
                self.props.append((name, self.use_property_split))

            def operator(self, *_args, **_kwargs):
                pass

            def box(self):
                return self

            def label(self, **_kwargs):
                pass

        layout = _Layout()
        sansar_export.DESIGNBLENDER_PT_sansar_export.draw(type("_P", (), {"layout": layout})(), bpy.context)
        self.assertTrue(layout.use_property_split)
        self.assertFalse(layout.use_property_decorate)
        self.assertIn(("garment", False), layout.props)
        self.assertIn(("format", True), layout.props)
        self.assertIn(("facing", True), layout.props)
        self.assertIn(("fabric", True), layout.props)
