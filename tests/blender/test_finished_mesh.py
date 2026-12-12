# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import time
import unittest

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import (
    check_tools, drape_record, fabric_look, finished_mesh, sansar_export, shape_object, state, store,
)
from designblender.blender.delaunay import cdt
from designblender.core import colorways, document, fabrics, finish, meshing
from designblender.core.document import Placement, Seam, Span
from samples import add_rectangle
from blender.test_check_tools import _make_draped_tube


def flat_panels(spacing=0.025):
    g = document.new_garment("Finished panels")
    g.particle_distance = spacing
    a, b = [add_rectangle(g, name, 0.2, 0.3) for name in ("Print", "Plain")]
    a.placement, b.placement = Placement(), Placement(location=(0.2, 0, 0))
    g.seams.append(Seam(g.new_id("seam"), [Span(a.outline[1].id)], [Span(b.outline[3].id, 1, 0)]))
    other = fabrics.add_fabric(g, "Denim")
    other.thickness = 0.0012
    b.fabric = other.id
    root = store.create(bpy.context, g)
    bpy.context.scene.designblender.garment = root
    cloth = shape_object.sync(root, g)
    return g, root, cloth


def evaluated(obj):
    bpy.context.view_layer.update()
    target = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = target.to_mesh()
    try:
        pos = np.empty(len(data.vertices) * 3, np.float32)
        data.vertices.foreach_get("co", pos)
        return pos.reshape(-1, 3).copy(), len(data.polygons), [len(p.vertices) for p in data.polygons]
    finally:
        target.to_mesh_clear()


class FinishedMeshTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_sewn_tube_uv_materials_source_record_and_root_transform(self):
        root, cloth, mesh = _make_draped_tube()
        g = store.load(root)
        denim = fabrics.add_fabric(g, "Denim")
        g.pieces[1].fabric = denim.id
        g.pieces[1].grain = 0.4
        store.save(root, g)
        root.matrix_world = Matrix.Translation((0.1, 0.2, 0.3)) @ Matrix.Rotation(0.2, 4, "Z")
        bpy.context.view_layer.update()
        drape_record.restore(cloth.data, {"unchanged": 1})
        before = shape_object.read(cloth)
        data, text, record = cloth.data, root[store.PROPERTY], drape_record.read(cloth.data)
        source, positions, _ = shape_object.starting_shape(root, g)
        expected = finish.build(g, document_shape(source, positions), source.chains)
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {"FINISHED"})
        obj = finished_mesh.find(root)
        self.assertEqual(obj.parent, root)
        self.assertIs(shape_object.find(root), cloth)
        self.assertIs(cloth.data, data)
        self.assertEqual(root[store.PROPERTY], text)
        self.assertEqual(drape_record.read(data), record)
        np.testing.assert_array_equal(shape_object.read(cloth).positions, before.positions)
        self.assertEqual(len(obj.data.vertices), len(expected.positions))
        self.assertLess(len(obj.data.vertices), len(before.positions))
        local = np.array([v.co[:] for v in obj.data.vertices])
        world = np.array(obj.matrix_world)
        np.testing.assert_allclose(local @ world[:3, :3].T + world[:3, 3], expected.positions, atol=1e-7)
        uv = np.empty(expected.uv.size, np.float32)
        obj.data.uv_layers["Pattern"].uv.foreach_get("vector", uv)
        np.testing.assert_allclose(uv.reshape(expected.uv.shape), expected.uv, atol=1e-7)
        self.assertEqual(list(obj.data.materials), [fabric_look.material(root, f.id) for f in g.fabrics])
        self.assertTrue(all(p.use_smooth for p in obj.data.polygons))
        self.assertTrue(cloth.hide_viewport and cloth.hide_render)
        self.assertFalse(obj.hide_viewport or obj.hide_render)
        bpy.context.view_layer.update()
        self.assertFalse(finished_mesh.stale(root))

    def test_real_evaluated_thickness_average_and_rim(self):
        g, root, cloth = flat_panels()
        root.designblender_finish.density = 0
        obj, opened = finished_mesh.create(root, g)
        self.assertEqual(opened, 0)
        sub, solid = obj.modifiers
        self.assertEqual((sub.type, sub.levels, sub.uv_smooth), ("SUBSURF", 0, "PRESERVE_BOUNDARIES"))
        self.assertEqual((solid.offset, solid.use_even_offset, solid.use_rim), (0, True, True))
        n = len(obj.data.vertices)
        pos, faces, corners = evaluated(obj)
        self.assertEqual(len(pos), 2 * n)
        x = np.array([v.co.x for v in obj.data.vertices])
        expected = np.where(x < 0.2 - 1e-6, g.fabrics[0].thickness,
                            np.where(x > 0.2 + 1e-6, g.fabrics[1].thickness,
                                     (g.fabrics[0].thickness + g.fabrics[1].thickness) / 2))
        np.testing.assert_allclose(abs(pos[n:, 2] - pos[:n, 2]), expected, atol=1e-8)
        np.testing.assert_allclose((pos[n:, 2] + pos[:n, 2]) / 2, 0, atol=1e-8)
        self.assertGreater(faces, 2 * len(obj.data.polygons))
        self.assertIn(4, corners)  # hem rim quads
        bm = bmesh.new()
        target = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        evaluated_mesh = target.to_mesh()
        try:
            bm.from_mesh(evaluated_mesh)
            self.assertTrue(all(e.is_manifold for e in bm.edges))
        finally:
            bm.free()
            target.to_mesh_clear()
        root.designblender_finish.density = 1
        pos, _, _ = evaluated(obj)
        left, right = pos[pos[:, 0] < 0.1], pos[pos[:, 0] > 0.3]
        self.assertAlmostEqual(float(np.ptp(left[:, 2])), g.fabrics[0].thickness, delta=1e-8)
        self.assertAlmostEqual(float(np.ptp(right[:, 2])), g.fabrics[1].thickness, delta=1e-8)
        root.designblender_finish.thickness = False
        self.assertFalse(solid.show_viewport or solid.show_render)
        pos, _, _ = evaluated(obj)
        self.assertTrue((pos[:, 2] == 0).all())

    def test_update_keeps_object_modifiers_settings_and_custom_materials(self):
        g, root, _ = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        obj.name = "My finished garment"
        obj.modifiers[0].levels = 3
        obj.modifiers[0].render_levels = 2
        solid = obj.modifiers[1]
        solid.name = "My thickness"
        solid.thickness = 0.003
        solid.offset = -0.25
        solid.show_render = False
        added = obj.modifiers.new("User bevel", "BEVEL")
        mat = bpy.data.materials.new("User material")
        obj.data.materials[0] = mat
        extra = bpy.data.materials.new("Hem")
        obj.data.materials.append(extra)
        obj.data.polygons[0].material_index = 2
        g.pieces[0].grain = 0.2
        store.save(root, g)
        old, modifiers, count = obj.data, list(obj.modifiers), len(bpy.data.meshes)
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {"FINISHED"})
        self.assertIs(finished_mesh.find(root), obj)
        self.assertEqual(obj.name, "My finished garment")
        self.assertNotEqual(obj.data, old)
        self.assertEqual(len(bpy.data.meshes), count)
        self.assertEqual(list(obj.modifiers), modifiers)
        self.assertEqual(obj.modifiers[-1], added)
        self.assertEqual((obj.modifiers[0].levels, obj.modifiers[0].render_levels), (3, 2))
        self.assertAlmostEqual(solid.thickness, 0.003)
        self.assertEqual((solid.offset, solid.show_render), (-0.25, False))
        self.assertIs(obj.data.materials[0], mat)
        self.assertIs(obj.data.materials[2], extra)
        self.assertEqual(obj.data.polygons[0].material_index, 2)

    def test_scaled_root_and_renamed_thickness_group(self):
        g, root, cloth = flat_panels()
        root.scale = (2, 2, 2)
        bpy.context.view_layer.update()
        root.designblender_finish.density = 0
        obj, _ = finished_mesh.create(root, g)
        np.testing.assert_allclose(np.array(obj.matrix_world), np.eye(4), atol=1e-7)
        obj.vertex_groups[0].name = "User renamed thickness"
        finished_mesh.create(root, g)
        pos, _, _ = evaluated(obj)
        n = len(obj.data.vertices)
        self.assertAlmostEqual(float(np.ptp(pos[:n, 2]) * 2),
                               g.fabrics[1].thickness - g.fabrics[0].thickness, delta=1e-8)
        self.assertAlmostEqual(float(np.max(abs(pos[n:, 2] - pos[:n, 2]))),
                               g.fabrics[1].thickness, delta=1e-8)

    def test_seams_stay_straight_when_subdivided(self):
        g, root, _ = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        root.designblender_finish.thickness = False
        for density in (1, 2, 3):
            root.designblender_finish.density = density
            target = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            data = target.to_mesh()
            first = {v for p in data.polygons if p.material_index == 0 for v in p.vertices}
            second = {v for p in data.polygons if p.material_index == 1 for v in p.vertices}
            x = np.array([data.vertices[v].co.x for v in first & second])
            target.to_mesh_clear()
            self.assertGreater(len(x), 10)
            np.testing.assert_allclose(x, 0.2, atol=1e-6)

    def test_rim_does_not_bend_the_shading_of_the_cloth(self):
        g, root, _ = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        for face in data.polygons:
            if abs(face.normal.z) > 0.99:
                for corner in face.loop_indices:
                    self.assertGreater(abs(data.corner_normals[corner].vector.z), 0.99)

    def test_update_follows_fabric_thickness_unless_the_user_set_it(self):
        g, root, _ = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        solid = finished_mesh._modifier(obj, "SOLIDIFY")
        g.fabrics[1].thickness = 0.004
        store.save(root, g)
        finished_mesh.create(root, g)
        self.assertAlmostEqual(solid.thickness, 0.004)
        solid.thickness = 0.01
        g.fabrics[1].thickness = 0.002
        store.save(root, g)
        finished_mesh.create(root, g)
        self.assertAlmostEqual(solid.thickness, 0.01)

    def test_moving_the_garment_does_not_make_it_stale(self):
        g, root, cloth = flat_panels()
        finished_mesh.create(root, g)
        bpy.context.view_layer.update()
        root.location, root.rotation_euler = (1, 2, 3), (0.3, 0.4, 0.5)
        bpy.context.view_layer.update()
        self.assertFalse(finished_mesh.stale(root))
        root.designblender_finish.show = "SIMULATED"
        bpy.context.view_layer.update()
        self.assertFalse(finished_mesh.stale(root))
        cloth.location.x += 0.1
        bpy.context.view_layer.update()
        self.assertTrue(finished_mesh.stale(root))

    def test_show_stale_rewrite_delete_and_duplicate(self):
        g, root, cloth = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        settings = root.designblender_finish
        settings.show = "SIMULATED"
        self.assertFalse(cloth.hide_viewport or cloth.hide_render)
        self.assertTrue(obj.hide_viewport and obj.hide_render)
        settings.show = "FINISHED"
        shape_object.move(cloth, shape_object.read(cloth).positions + (0, 0, 0.1))
        bpy.context.view_layer.update()
        self.assertEqual(settings.show, "SIMULATED")
        self.assertTrue(finished_mesh.stale(root))
        finished_mesh.create(root, g)
        bpy.context.view_layer.update()
        self.assertFalse(finished_mesh.stale(root))
        settings.show = "SIMULATED"
        bpy.context.view_layer.update()
        cloth.data.vertices[0].co.z += 0.02
        cloth.data.update()
        bpy.context.view_layer.update()
        self.assertTrue(finished_mesh.stale(root))
        finished_mesh.create(root, g)
        duplicate = root.copy()
        bpy.context.collection.objects.link(duplicate)
        for child in root.children:
            copy = child.copy()
            bpy.context.collection.objects.link(copy)
            copy.parent = duplicate
        bpy.context.view_layer.update()
        duplicate_cloth, duplicate_finished = shape_object.find(duplicate), finished_mesh.find(duplicate)
        self.assertIsNot(duplicate_cloth, cloth)
        self.assertFalse(finished_mesh.stale(duplicate))
        original_material = fabric_look.material(root, g.default_fabric)
        fabric_look.make_local(duplicate)
        self.assertIsNot(fabric_look.material(duplicate, g.default_fabric), original_material)
        self.assertIs(duplicate_finished.data.materials[0], duplicate_cloth.data.materials[0])
        finished_mesh.create(duplicate, g)
        self.assertIsNot(duplicate_finished.data, obj.data)
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.context.view_layer.update()
        self.assertIsNone(finished_mesh.find(root))
        self.assertEqual(settings.show, "SIMULATED")
        self.assertFalse(cloth.hide_viewport or cloth.hide_render)
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {"FINISHED"})

    def test_pattern_edit_and_hand_topology_including_edit_mode(self):
        g, root, cloth = flat_panels()
        original_data = cloth.data
        drape_record.restore(cloth.data, {"kept": 7})
        g.particle_distance = 0.018
        store.save(root, g)
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {"FINISHED"})
        self.assertIs(cloth.data, original_data)
        self.assertEqual(drape_record.read(cloth.data), {"kept": 7})
        # A deleted vertex and a subdivided edge give different source counts.
        for operation in ("delete", "split"):
            root.designblender_finish.show = "SIMULATED"
            bpy.context.view_layer.objects.active = cloth
            bpy.ops.object.mode_set(mode="EDIT")
            bm = bmesh.from_edit_mesh(cloth.data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            if operation == "delete":
                bmesh.ops.delete(bm, geom=[bm.verts[len(bm.verts) // 2]], context="VERTS")
            else:
                bmesh.ops.subdivide_edges(bm, edges=[bm.edges[0]], cuts=1)
            bmesh.update_edit_mesh(cloth.data)
            self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {"FINISHED"})
            bpy.ops.object.mode_set(mode="OBJECT")

    def test_save_reload_preserves_surface_and_settings(self):
        g, root, _ = flat_panels()
        obj, _ = finished_mesh.create(root, g)
        root.designblender_finish.density = 2
        names = root.name, obj.name
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = str(Path(folder, "finished.blend").resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = bpy.data.objects[names[0]]
        self.assertEqual(finished_mesh.find(root).name, names[1])
        self.assertEqual(root.designblender_finish.density, 2)
        self.assertEqual(root.designblender_finish.show, "FINISHED")
        self.assertFalse(finished_mesh.stale(root))

    def test_current_hand_faces_and_extra_missing_vertices_keep_their_topology(self):
        g, root, cloth = flat_panels()
        bpy.context.view_layer.objects.active = cloth
        for operation in ("split", "delete", "reverse"):
            root.designblender_finish.show = "SIMULATED"
            bpy.ops.object.mode_set(mode="EDIT")
            bm = bmesh.from_edit_mesh(cloth.data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            if operation == "split":
                bmesh.ops.subdivide_edges(bm, edges=[bm.edges[0]], cuts=1)
                # Loose hand-added vertices with default attributes are harmless.
                bm.verts.new((0, 0, 1))
            elif operation == "delete":
                bmesh.ops.delete(bm, geom=[bm.verts[len(bm.verts) // 2]], context="VERTS")
            else:
                bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
            bmesh.update_edit_mesh(cloth.data)
            source = shape_object.read(cloth)
            obj, _ = finished_mesh.create(root, g)
            self.assertEqual(len(obj.data.polygons), len(source.triangles))
            self.assertEqual(len(shape_object.read(cloth).positions), len(source.positions))
            bpy.ops.object.mode_set(mode="OBJECT")

    def test_hand_reversed_front_does_not_weld_to_the_other_piece(self):
        g, root, cloth = flat_panels()
        bm = bmesh.new()
        bm.from_mesh(cloth.data)
        own = bm.verts.layers.int[shape_object._PIECE]
        bmesh.ops.reverse_faces(bm, faces=[f for f in bm.faces if f.verts[0][own] == 1])
        bm.to_mesh(cloth.data)
        bm.free()
        obj, _ = finished_mesh.create(root, g)
        self.assertEqual(len(obj.data.vertices), len(cloth.data.vertices))

    def test_open_disabled_off_and_new_fabric_updates(self):
        g, root, cloth = flat_panels()
        positions = shape_object.read(cloth).positions
        positions[shape_object.read(cloth).vertex_piece == 1, 2] += 0.006
        shape_object.move(cloth, positions)
        obj, opened = finished_mesh.create(root, g)
        self.assertEqual(opened, 1)
        self.assertEqual(obj[finished_mesh._OPEN_SEAMS], 1)
        self.assertEqual(len(obj.data.vertices), len(cloth.data.vertices))
        g.seams[0].enabled = False
        store.save(root, g)
        _, opened = finished_mesh.create(root, g)
        self.assertEqual(opened, 0)
        self.assertEqual(obj[finished_mesh._OPEN_SEAMS], 0)
        new = fabrics.add_fabric(g, "Linen")
        g.pieces[1].fabric = new.id
        custom = bpy.data.materials.new("Extra hand material")
        obj.data.materials.append(custom)
        store.save(root, g)
        finished_mesh.create(root, g)
        self.assertIs(obj.data.materials[2], custom)
        self.assertIs(obj.data.materials[3], fabric_look.material(root, new.id))
        g.pieces[1].state = "off"
        store.save(root, g)
        finished_mesh.create(root, g)
        self.assertTrue(all(p.material_index == 0 for p in obj.data.polygons))

    def test_checks_and_sansar_keep_using_the_simulated_mesh(self):
        root, cloth, _ = _make_draped_tube()
        with tempfile.TemporaryDirectory(dir=".") as folder:
            before, after = str(Path(folder, "before.glb")), str(Path(folder, "after.glb"))
            sansar_export.export(bpy.context, root, before)
            obj, _ = finished_mesh.create(root, store.load(root))
            obj.location.x += 3
            obj.data.vertices[0].co.z += 10
            self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})
            self.assertEqual(next(f for f in check_tools._findings if f.kind == "open_seam").count, 0)
            sansar_export.export(bpy.context, root, after)
            self.assertEqual(Path(before).read_bytes(), Path(after).read_bytes())
        self.assertIs(shape_object.find(root), cloth)

    def test_partial_qualification_survives_look_update_and_file_reload(self):
        g, root, cloth = flat_panels()
        positions = shape_object.read(cloth).positions
        positions[shape_object.read(cloth).vertex_piece == 1, 2] += .006
        shape_object.move(cloth, positions)
        look = colorways.add(g, 'Another look')
        store.save(root, g)
        obj, opened = finished_mesh.create(root, g)
        self.assertEqual(opened, 1)
        data = obj.data
        obj, opened = finished_mesh.create(root, g, colorway=look.id)
        self.assertIs(obj.data, data)
        self.assertEqual(opened, 1)
        self.assertEqual(obj[finished_mesh._OPEN_SEAMS], 1)
        name = root.name
        with tempfile.TemporaryDirectory(dir='.') as folder:
            path = str(Path(folder, 'partial.blend').resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
            self.assertEqual(finished_mesh.find(bpy.data.objects[name])[finished_mesh._OPEN_SEAMS], 1)

    def test_create_time_about_ten_thousand_vertices(self):
        g, root, cloth = flat_panels(spacing=0.0038)
        count = len(cloth.data.vertices)
        self.assertTrue(8000 < count < 12000, count)
        start = time.perf_counter()
        self.assertEqual(bpy.ops.designblender.create_finished_mesh(), {"FINISHED"})
        print(f"Create Finished Mesh: {count} source vertices in {time.perf_counter() - start:.3f} s")


def document_shape(mesh, positions):
    from designblender.core.drape import Shape
    return Shape(mesh.pieces, mesh.vertex_piece, mesh.rest, mesh.triangles, positions)
