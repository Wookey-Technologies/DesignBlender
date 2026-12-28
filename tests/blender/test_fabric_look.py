# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import tempfile
import time
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import drape_record, fabric_look as look, fabric_panels, pattern_editor, shape_object, state, store
from designblender.core import document, editing, fabrics, meshing
from designblender.core.document import Placement
from samples import two_panels


def uv_array(mesh):
    result = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers["Pattern"].uv.foreach_get("vector", result)
    return result.reshape(-1, 2)


class FabricLookTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.g = two_panels()
        self.g.particle_distance = 0.04
        self.other = fabrics.add_fabric(self.g, "Denim")
        self.g.pieces[1].fabric = self.other.id
        for p in self.g.pieces:
            p.placement = Placement()
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root

    def show(self):
        return shape_object.sync(self.root, self.g)

    def mat(self, fid=None):
        return look.material(self.root, fid or self.g.default_fabric)

    def image(self):
        return bpy.data.images.new("Print", width=200, height=100)

    def test_materials_uvs_and_slots_survive_clear_rebuild_and_rename(self):
        obj = self.show()
        self.assertEqual(len(self.root[look.MATERIALS]), 2)
        a, b = self.mat(), self.mat(self.other.id)
        self.assertEqual(list(obj.data.materials), [a, b])
        self.assertAlmostEqual(look.node(a, look.SURFACE).inputs["Roughness"].default_value, 0.8)
        np.testing.assert_allclose(a.diffuse_color[:3], self.g.fabrics[0].color)
        a.name = "User renamed this material"
        extra = bpy.data.materials.new("Extra")
        obj.data.materials.append(extra)
        shape_object.sync(self.root, self.g, [self.g.pieces[0].id])
        self.assertEqual(list(obj.data.materials), [a, b, extra])
        for face in obj.data.polygons:
            pid = shape_object.piece_at_face(obj, face.index)
            self.assertEqual(face.material_index, int(pid == self.g.pieces[1].id))
        shape_object.clear(self.root)
        self.assertEqual(self.mat(), a)
        self.show()
        self.assertEqual(self.mat(), a)

    def test_grain_and_assignment_refresh_preserve_mesh_positions_and_record(self):
        obj = self.show()
        data = obj.data
        positions = shape_object.read(obj).positions + (0, 0, 0.23)
        shape_object.move(obj, positions)
        drape_record.restore(data, {"test": 7})
        record = drape_record.read(data)
        self.g.pieces[0].grain = 0.37
        self.g.pieces[1].grain = -0.61
        self.g.pieces[0].fabric = self.other.id
        store.save(self.root, self.g)
        self.assertEqual(obj.data, data)
        self.assertEqual(drape_record.read(data), record)
        np.testing.assert_allclose(shape_object.read(obj).positions, positions, atol=1e-7)
        shape = shape_object.read(obj)
        for face in data.polygons:
            for loop in face.loop_indices:
                v = data.loops[loop].vertex_index
                grain = self.g.piece(shape.pieces[shape.vertex_piece[v]]).grain
                x, y = shape.rest[v]
                expected = (x * math.cos(grain) + y * math.sin(grain),
                            -x * math.sin(grain) + y * math.cos(grain))
                np.testing.assert_allclose(uv_array(data)[loop], expected, atol=1e-7)
        self.assertEqual(list(data.materials), [self.mat(self.other.id)])
        self.assertTrue(all(p.material_index == 0 for p in data.polygons))

    def test_texture_tint_aspect_and_editable_nodes(self):
        self.show()
        mat = self.mat()
        image = self.image()
        before = tuple(mat.diffuse_color)
        look.set_image(mat, image)
        self.assertEqual(tuple(mat.diffuse_color), before)
        np.testing.assert_allclose(look.node(mat, look.TINT).inputs[1].default_value, before)
        look.set_width(mat, 0.2)
        np.testing.assert_allclose(look.node(mat, look.MAPPING).inputs["Scale"].default_value, (5, 10, 1))
        self.assertEqual(look.node(mat, look.TEXTURE).extension, "REPEAT")
        self.assertEqual(look.node(mat, look.UV).uv_map, "Pattern")
        custom = mat.node_tree.nodes.new("ShaderNodeValue")
        custom.outputs[0].default_value = 0.123
        surface = look.node(mat, look.SURFACE)
        surface.inputs["Roughness"].default_value = 0.27
        look.node(mat, look.MAPPING).inputs["Location"].default_value.x = 0.31
        # A document color edit only changes the color values.
        self.g.fabrics[0].color = (0.1, 0.3, 0.4)
        store.save(self.root, self.g)
        np.testing.assert_allclose(mat.diffuse_color[:3], self.g.fabrics[0].color)
        self.assertAlmostEqual(surface.inputs["Roughness"].default_value, 0.27)
        self.assertAlmostEqual(look.node(mat, look.MAPPING).inputs["Location"].default_value.x, 0.31)
        self.assertEqual(look.node(mat, look.TEXTURE).image, image)
        # An unrelated save preserves a hand edited node color too.
        surface.inputs["Base Color"].default_value = (0.7, 0.5, 0.2, 1)
        self.g.name = "New garment name"
        store.save(self.root, self.g)
        self.assertAlmostEqual(surface.inputs["Base Color"].default_value[0], 0.7)
        look.set_image(mat, None)
        self.assertIsNone(look.node(mat, look.TEXTURE).image)
        self.assertEqual(look.node(mat, look.TINT).inputs[0].default_value, 0)
        mat.node_tree.nodes.remove(surface)
        bpy.context.scene.designblender_fabric.fabric_roughness = 0.5
        self.assertIsNone(look.node(mat, look.SURFACE))
        self.assertIn(custom, list(mat.node_tree.nodes))

    def test_slot_replacement_is_adopted_and_extras_stay_after_fabrics(self):
        obj = self.show()
        replacement = bpy.data.materials.new("User shader")
        replacement.diffuse_color = (0.5, 0.1, 0.2, 1)
        obj.data.materials[1] = replacement
        extra = bpy.data.materials.new("Extra")
        obj.data.materials.append(extra)
        self.g.pieces[0].fabric = self.other.id
        store.save(self.root, self.g)
        self.assertEqual(self.root[look.MATERIALS][self.other.id], replacement)
        self.assertEqual(list(obj.data.materials), [replacement, extra])
        np.testing.assert_allclose(replacement.diffuse_color, (0.5, 0.1, 0.2, 1))
        shape_object.sync(self.root, self.g, [self.g.pieces[0].id])
        self.assertEqual(list(obj.data.materials), [replacement, extra])

    def test_duplicate_fabric_copies_texture_and_delete_cleans_up(self):
        self.show()
        image = self.image()
        look.set_image(self.mat(), image)
        bpy.ops.designblender.duplicate_fabric()
        g = store.load(self.root)
        copy = g.fabrics[-1]
        mat = self.mat(copy.id)
        self.assertNotEqual(mat, self.mat())
        self.assertEqual(look.node(mat, look.TEXTURE).image, image)
        name = mat.name
        bpy.ops.designblender.delete_fabric()
        self.assertNotIn(copy.id, self.root[look.MATERIALS])
        self.assertNotIn(name, bpy.data.materials)
        # An independent user keeps the datablock alive.
        name = self.mat(self.other.id).name
        holder = bpy.data.meshes.new("Other mesh")
        holder.materials.append(self.mat(self.other.id))
        fabrics.delete_fabric(self.g, self.other.id)
        store.save(self.root, self.g)
        self.assertIn(name, bpy.data.materials)

    def test_root_copies_are_independent_whichever_is_edited_first(self):
        for edit_original in (False, True):
            with self.subTest(edit_original=edit_original):
                self.show()
                copy = self.root.copy()
                bpy.context.collection.objects.link(copy)
                child = shape_object.find(self.root).copy()
                child.data = child.data.copy()
                bpy.context.collection.objects.link(child)
                child.parent = copy
                changed, untouched = (self.root, copy) if edit_original else (copy, self.root)
                g = store.load(changed)
                g.fabrics[0].color = (0.12, 0.45, 0.67)
                before = tuple(look.material(untouched, g.default_fabric).diffuse_color)
                store.save(changed, g)
                self.assertNotEqual(look.material(changed, g.default_fabric), look.material(untouched, g.default_fabric))
                self.assertEqual(tuple(look.material(untouched, g.default_fabric).diffuse_color), before)
                bpy.data.objects.remove(child, do_unlink=True)
                bpy.data.objects.remove(copy, do_unlink=True)

    def test_fields_before_shape_and_cancel(self):
        settings = bpy.context.scene.designblender_fabric
        text = self.root[store.PROPERTY]
        settings.fabric_roughness = 0.3
        fabric_panels._forget_field_edit()
        settings.fabric_texture_width = 231.7
        fabric_panels._forget_field_edit()
        mat = self.mat()
        image = self.image()
        settings.fabric_texture = str(image.session_uid)
        self.assertEqual(self.root[store.PROPERTY], text)
        self.assertIsNone(shape_object.find(self.root))
        for name, value in (("fabric_roughness", 0.6), ("fabric_texture_width", 500)):
            before = getattr(settings, name)
            mapping = tuple(look.node(mat, look.MAPPING).inputs["Scale"].default_value)
            setattr(settings, name, value)
            setattr(settings, name, before)
            self.assertEqual(getattr(settings, name), before)
            self.assertEqual(tuple(look.node(mat, look.MAPPING).inputs["Scale"].default_value), mapping)
        self.show()
        self.assertEqual(self.mat(), mat)
        self.assertAlmostEqual(settings.fabric_roughness, 0.3)
        self.assertAlmostEqual(settings.fabric_texture_width, 231.7, places=3)

    def test_metallic_field_reads_the_node_and_survives_undo_and_reload(self):
        settings = bpy.context.scene.designblender_fabric
        self.assertEqual(settings.fabric_metallic, 0)
        self.show()
        look.metallic_input(self.mat()).default_value = 0.62  # set by hand in the Shader Editor
        text = self.root[store.PROPERTY]
        self.assertAlmostEqual(settings.fabric_metallic, 0.62)
        look.refresh(self.root, store.load(self.root))
        self.assertAlmostEqual(settings.fabric_metallic, 0.62)
        bpy.ops.ed.undo_push(message="Before metallic")
        settings.fabric_metallic = 0.25
        self.assertEqual(self.root[store.PROPERTY], text)
        self.assertAlmostEqual(look.metallic(self.mat()), 0.25)
        self.assertEqual(look.metallic(self.mat(self.other.id)), 0)
        bpy.ops.ed.undo_push(message="Metallic")
        fabric = self.g.default_fabric
        for step, wanted in ((bpy.ops.ed.undo, 0.62), (bpy.ops.ed.redo, 0.25)):
            self.assertEqual(step(), {"FINISHED"})
            self.assertAlmostEqual(look.metallic(look.material(state.root(bpy.context), fabric)), wanted)
            self.assertAlmostEqual(bpy.context.scene.designblender_fabric.fabric_metallic, wanted)
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = str(Path(folder, "metal.blend").resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        self.assertAlmostEqual(bpy.context.scene.designblender_fabric.fabric_metallic, 0.25)

    def test_save_reload_keeps_pointers_texture_uv_and_fields(self):
        obj = self.show()
        look.set_image(self.mat(), self.image())
        look.set_width(self.mat(), 0.17)
        self.mat().name = "Renamed fabric material"
        expected = uv_array(obj.data)
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = str(Path(folder, "look.blend").resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.open_mainfile(filepath=path)
        root = state.root(bpy.context)
        mat = look.material(root, store.load(root).default_fabric)
        self.assertEqual(mat.name, "Renamed fabric material")
        self.assertEqual(look.node(mat, look.TEXTURE).image.name, "Print")
        self.assertAlmostEqual(look.width(mat), 0.17, places=6)
        np.testing.assert_array_equal(uv_array(shape_object.find(root).data), expected)
        self.assertEqual(root[look._OWNER], root)

    def test_preview_and_simulation_refresh_do_not_touch_document_or_mesh(self):
        obj = self.show()
        data, text = obj.data, self.root[store.PROPERTY]
        uv = uv_array(data)
        preview = document.loads(text)
        preview.pieces[0].grain = 1.1
        state.set_preview(preview)
        state.garment(bpy.context)
        np.testing.assert_array_equal(uv_array(data), uv)
        state.set_preview(None)
        # The simulation checks precisely these identities and text.
        for _ in range(3):
            shape_object.move(obj, shape_object.read(obj).positions + (0, 0, 0.01))
            look.refresh(self.root, store.load(self.root))
            self.assertEqual(self.root[store.PROPERTY], text)
            self.assertEqual(obj.data, data)

    def test_pattern_texture_geometry_uses_same_uv_and_off_stays_gray(self):
        obj = self.show()
        image = self.image()
        p = self.g.pieces[0]
        p.grain, p.layout.rotation, p.layout.position = 0.3, 0.7, (0.8, 0.9)
        self.g.pieces[1].state = "off"
        drawing = pattern_editor.build(self.g, set(), None, looks={self.g.default_fabric: (image, 0.2),
                                                                self.other.id: (image, 0.2)})
        self.assertEqual(len(drawing.textures), 1)
        self.assertEqual(drawing.fills[0][1], pattern_editor._FILL_OFF)
        piece, corners, im, width, tint = drawing.textures[0]
        local = editing.to_local(piece, corners)
        np.testing.assert_allclose(editing.to_table(piece, local), corners)
        self.assertEqual((im, width, tint), (image, 0.2, self.g.fabrics[0].color))

    def test_presets_default_and_deletion_refresh_only_appearance(self):
        obj = self.show()
        mesh = obj.data
        positions = shape_object.read(obj).positions.copy()
        mat = self.mat()
        image = self.image()
        look.set_image(mat, image)
        look.set_width(mat, 0.14)
        look.node(mat, look.SURFACE).inputs["Roughness"].default_value = 0.31
        fabrics.apply_preset(self.g, self.g.default_fabric, "Linen")
        store.save(self.root, self.g)
        self.assertEqual(look.node(mat, look.TEXTURE).image, image)
        self.assertAlmostEqual(look.width(mat), 0.14)
        self.assertAlmostEqual(look.node(mat, look.SURFACE).inputs["Roughness"].default_value, 0.31)
        np.testing.assert_allclose(mat.diffuse_color[:3], self.g.fabrics[0].color)
        fabrics.set_default_fabric(self.g, self.other.id)
        store.save(self.root, self.g)
        self.assertEqual(list(mesh.materials), [self.mat(self.other.id)])
        fabrics.set_default_fabric(self.g, self.g.fabrics[0].id)
        removed_name = self.mat(self.other.id).name
        fabrics.delete_fabric(self.g, self.other.id)
        store.save(self.root, self.g)
        self.assertEqual(list(mesh.materials), [mat])
        self.assertNotIn(removed_name, bpy.data.materials)
        self.assertEqual(obj.data, mesh)
        np.testing.assert_array_equal(shape_object.read(obj).positions, positions)

    def test_missing_nodes_disable_fields_and_are_not_rebuilt(self):
        from test_fabric_panels import _FakeLayout

        class Layout(_FakeLayout):
            def __init__(self, props):
                super().__init__()
                self.props = props

            def row(self, **kwargs):
                return Layout(self.props)

            column = row
            box = row

            def prop(self, obj, name, **kwargs):
                self.props[name] = self.enabled

        self.show()
        mat = self.mat()
        for name in (look.SURFACE, look.TEXTURE, look.MAPPING, look.TINT):
            mat.node_tree.nodes.remove(look.node(mat, name))
        count = len(mat.node_tree.nodes)
        fields = {}
        panel = type("Panel", (), {"layout": Layout(fields)})()
        fabric_panels.DESIGNBLENDER_PT_fabric.draw(panel, bpy.context)
        for name in ("fabric_color", "fabric_roughness", "fabric_metallic", "fabric_texture", "fabric_texture_width"):
            self.assertFalse(fields[name])
        settings = bpy.context.scene.designblender_fabric
        settings.fabric_texture = str(self.image().session_uid)
        settings.fabric_texture_width = 50
        settings.fabric_roughness = 0.2
        settings.fabric_metallic = 0.2
        self.assertEqual(len(mat.node_tree.nodes), count)

    def test_color_field_applies_when_adopting_another_fabric_material(self):
        obj = self.show()
        replacement = self.mat(self.other.id).copy()
        obj.data.materials[0] = replacement
        self.g.fabrics[0].color = (0.24, 0.36, 0.48)
        store.save(self.root, self.g)
        self.assertEqual(self.mat(), replacement)
        np.testing.assert_allclose(replacement.diffuse_color[:3], self.g.fabrics[0].color)

    def test_shared_user_material_does_not_write_on_refresh_or_leave_orphans(self):
        obj = self.show()
        shared = self.mat()
        obj.data.materials[1] = shared
        look.refresh(self.root, self.g)
        bpy.context.view_layer.update()
        updates = []
        def record_updates(scene, depsgraph):
            updates.extend(update.id.original for update in depsgraph.updates)
        bpy.app.handlers.depsgraph_update_post.append(record_updates)
        try:
            look.refresh(self.root, self.g)
            bpy.context.view_layer.update()
        finally:
            bpy.app.handlers.depsgraph_update_post.remove(record_updates)
        self.assertNotIn(shared, updates)
        name = shared.name
        obj.data.materials[0] = bpy.data.materials.new("User A")
        obj.data.materials[1] = bpy.data.materials.new("User B")
        look.refresh(self.root, self.g)
        self.assertNotIn(name, bpy.data.materials)

    def test_pattern_edits_and_undo_in_edit_mode_show_after_leaving_it(self):
        obj = self.show()
        bpy.context.view_layer.objects.active = obj
        for change in (0.4, 0.9):
            before = uv_array(obj.data)
            bpy.ops.object.mode_set(mode="EDIT")
            self.g.pieces[0].grain = change
            self.g.pieces[1].fabric = None if change == 0.4 else self.other.id
            store.save(self.root, self.g)
            look._restore()  # as undo does, which forgets what was cached
            bpy.ops.object.mode_set(mode="OBJECT")
            bpy.context.view_layer.update()
            self.assertFalse(np.allclose(uv_array(obj.data), before))
            self.assertEqual(len(obj.data.materials), 1 if change == 0.4 else 2)

    def test_unreadable_garment_does_not_stop_the_others_refreshing(self):
        broken = self.root.copy()
        broken.name = "A broken garment"  # sorted first
        bpy.context.collection.objects.link(broken)
        broken[store.PROPERTY] = "{}"
        obj = self.show()
        obj.data.uv_layers.remove(obj.data.uv_layers["Pattern"])
        look._restore()
        self.assertIn("Pattern", obj.data.uv_layers)

    def test_2700_vertex_refresh_is_read_only_and_fast(self):
        rest = np.array([(x * 0.01, y * 0.01) for y in range(60) for x in range(45)])
        tris = []
        for y in range(59):
            for x in range(44):
                a = y * 45 + x
                tris.extend([(a, a + 1, a + 46), (a, a + 46, a + 45)])
        tris = np.array(tris)
        mesh = meshing.GarmentMesh([self.g.pieces[0].id], rest, np.zeros(2700, int), tris,
                                   np.zeros(len(tris), int), [], {})
        obj = shape_object.show(self.root, mesh, np.column_stack((rest, np.zeros(2700))))
        bpy.context.view_layer.update()
        before = self.root[store.PROPERTY], obj.data.as_pointer(), uv_array(obj.data).copy()
        updates = []
        def record_updates(scene, depsgraph):
            updates.extend(update.id.original for update in depsgraph.updates)
        bpy.app.handlers.depsgraph_update_post.append(record_updates)
        self.addCleanup(bpy.app.handlers.depsgraph_update_post.remove, record_updates)
        start = time.perf_counter()
        for _ in range(1000):
            look.refresh(self.root, self.g)
        elapsed = (time.perf_counter() - start) / 1000
        print(f"2700-vertex unchanged fabric refresh: {elapsed * 1000:.4f} ms (1000 calls)")
        self.assertLess(elapsed, 0.005)
        bpy.context.view_layer.update()
        self.assertNotIn(obj.data, updates)
        self.assertNotIn(self.mat(), updates)
        self.assertNotIn(self.root, updates)
        self.assertEqual((self.root[store.PROPERTY], obj.data.as_pointer()), before[:2])
        np.testing.assert_array_equal(uv_array(obj.data), before[2])
