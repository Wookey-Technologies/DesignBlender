# SPDX-License-Identifier: Apache-2.0
"""Reference pictures belong to the garment's Empty and to nothing else."""
import math
from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import fabric_look, pattern_editor, pictures, shape_object, state, store
from designblender.core import colorways, document, editing, meshing, sizes
from designblender.core import pictures as core
from designblender.blender.delaunay import cdt


class PicturesTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        garment = document.new_garment("Garment")
        garment.particle_distance = 0.05
        editing.add_rectangle(garment, "Front", (-0.1, -0.1), (0.1, 0.1))
        self.root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = self.root
        # A real file, as a user would have, with a name to look for later.
        self.path = self.folder / "reference-scan.png"
        image = bpy.data.images.new("Scan", 40, 20)
        image.filepath_raw, image.file_format = str(self.path), "PNG"
        image.save()
        bpy.data.images.remove(image)

    def editor(self):
        area = bpy.context.window_manager.windows[0].screen.areas[0]
        area.ui_type = pattern_editor.TREE_TYPE
        region = next(r for r in area.regions if r.type == "WINDOW")
        return bpy.context.temp_override(area=area, region=region)

    def add(self):
        with self.editor():
            result = bpy.ops.designblender.add_picture(filepath=str(self.path))
        self.assertEqual(result, {"FINISHED"})
        return pictures.active(state.root(bpy.context))

    def arrange(self, item):
        item.position, item.rotation, item.width = (0.2, 0.1), 0.3, 0.5
        item.opacity, item.locked = 0.4, True
        return pictures.placement(item)

    def test_add_creates_a_garment_and_leaves_the_document_alone(self):
        text = self.root[store.PROPERTY]
        item = self.add()
        self.assertEqual((item.name, item.image.name, item.image.users), ("reference-scan.png",) * 2 + (1,))
        self.assertEqual(pictures.placement(item).aspect, 0.5)
        self.assertAlmostEqual(item.shown_width, 1000.0, places=2)
        self.assertEqual(self.root[store.PROPERTY], text)
        bpy.context.scene.designblender.garment = None
        self.add()
        root = state.root(bpy.context)
        self.assertNotEqual(root, self.root)
        self.assertEqual((len(root.designblender_pictures), len(self.root.designblender_pictures)), (1, 1))
        self.assertEqual(store.load(root).pieces, [])
        self.assertEqual(root.designblender_pictures[0].image, item.image)

    def test_unreadable_file_is_refused(self):
        self.path.write_text("not a picture")
        images = len(bpy.data.images)
        with self.editor():
            self.assertEqual(bpy.ops.designblender.add_picture(filepath=str(self.path)), {"CANCELLED"})
        self.assertEqual(len(bpy.data.images), images)
        self.assertEqual(len(self.root.designblender_pictures), 0)

    def test_width_and_rotation_fields_keep_the_middle_in_place(self):
        item = self.add()
        item.position, item.rotation, item.width = (0.2, 0.1), 0.3, 0.5
        middle = core.box(pictures.placement(item)).mean(axis=0)
        item.shown_width = 250.0
        item.shown_rotation = math.radians(90)
        self.assertAlmostEqual(item.width, 0.25, places=6)
        self.assertAlmostEqual(item.rotation, math.pi / 2, places=6)
        np.testing.assert_allclose(core.box(pictures.placement(item)).mean(axis=0), middle, atol=1e-6)

    def test_save_and_reopen_with_a_relative_path_or_packed(self):
        blend = str(self.folder / "garment.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        item = self.add()
        self.assertEqual(item.image.filepath, "//reference-scan.png")
        placed = self.arrange(item)
        item.warp = np.eye(3).ravel() + np.arange(9) * 0.01
        placed = pictures.placement(item)
        bpy.ops.wm.save_mainfile()
        bpy.ops.wm.open_mainfile(filepath=blend)
        item = pictures.active(state.root(bpy.context))
        self.assertEqual(pictures.placement(item), placed)
        self.assertTrue(item.locked)
        self.assertEqual(tuple(item.image.size), (40, 20))
        item.image.pack()
        bpy.ops.wm.save_mainfile()
        self.path.unlink()
        bpy.ops.wm.open_mainfile(filepath=blend)
        item = pictures.active(state.root(bpy.context))
        self.assertTrue(pictures.loaded(item))
        self.assertEqual(len(pictures.visible(state.root(bpy.context))), 1)

    def test_missing_file_or_image_is_left_out(self):
        blend = str(self.folder / "garment.blend")
        self.add()
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        self.path.unlink()
        bpy.ops.wm.open_mainfile(filepath=blend)
        root = state.root(bpy.context)
        item = pictures.active(root)
        self.assertFalse(pictures.loaded(item))
        self.assertEqual(pictures.visible(root), [])
        # Finding the file again, as the panel offers, brings it back in place.
        placed = item.width, tuple(item.position)
        moved = bpy.data.images.new("Scan", 40, 20)
        moved.filepath_raw, moved.file_format = str(self.folder / "moved.png"), "PNG"
        moved.save()
        item.image.filepath = str(self.folder / "moved.png")
        self.assertTrue(pictures.loaded(item))
        self.assertEqual((item.width, tuple(item.position)), placed)
        self.assertEqual(len(pictures.visible(root)), 1)
        bpy.data.images.remove(item.image)
        self.assertIsNone(item.image)
        self.assertEqual(pictures.bounds(root), [])
        with self.editor():
            self.assertFalse(bpy.ops.designblender.size_picture.poll())
            self.assertEqual(bpy.ops.designblender.remove_picture(), {"FINISHED"})

    def test_copied_and_appended_garments_have_their_own_placement(self):
        placed = self.arrange(self.add())
        copy = self.root.copy()
        bpy.context.scene.collection.objects.link(copy)
        self.assertEqual(pictures.placement(copy.designblender_pictures[0]), placed)
        copy.designblender_pictures[0].position = (1.0, 1.0)
        copy.designblender_pictures[0].visible = False
        self.assertEqual(pictures.placement(self.root.designblender_pictures[0]), placed)
        self.assertTrue(self.root.designblender_pictures[0].visible)
        self.assertEqual(copy.designblender_pictures[0].image.users, 2)
        library = str(self.folder / "library.blend")
        bpy.ops.wm.save_as_mainfile(filepath=library)
        bpy.ops.wm.read_homefile(use_empty=True)
        with bpy.data.libraries.load(library) as (source, target):
            target.objects = [name for name in source.objects if name == "Garment"]
        root = target.objects[0]
        self.assertEqual(pictures.placement(root.designblender_pictures[0]), placed)
        self.assertEqual(tuple(root.designblender_pictures[0].image.size), (40, 20))

    def test_sizes_and_colorways_share_the_pictures(self):
        placed = self.arrange(self.add())
        garment = store.load(self.root)
        sizes.add(garment, "L")
        colorways.add(garment, "Blue")
        sizes.switch(garment, "L")
        colorways.switch(garment, garment.colorways[0].id)
        store.save(self.root, garment)
        self.assertEqual(pictures.placement(self.root.designblender_pictures[0]), placed)
        self.assertEqual(len(pictures.visible(self.root)), 1)

    def exports(self, name):
        """Everything a garment can be written to, as bytes."""
        result = {}
        for operator, ending in (("export_pdf_pattern", "pdf"), ("export_fabric_layout_svg", "svg"),
                                 ("export_dxf_pattern", "dxf"), ("export_svg_pattern", "svg"),
                                 ("export_sansar", "glb")):
            path = self.folder / name / f"{operator}.{ending}"
            path.parent.mkdir(exist_ok=True)
            self.assertEqual(getattr(bpy.ops.designblender, operator)(filepath=str(path)), {"FINISHED"}, operator)
            result[operator] = path.read_bytes()
        return result

    def test_never_exported_printed_or_in_the_fabric(self):
        garment = store.load(self.root)
        garment.fabrics[0].width = 1.4
        garment.pieces[0].placement = document.Placement(location=(0, 0, 1))
        store.save(self.root, garment)
        mesh = meshing.build(garment, cdt)
        shape_object.show(self.root, mesh, np.column_stack((mesh.rest, np.zeros(len(mesh.rest)))))
        before = self.exports("before")
        item = self.add()
        item.image.pack()
        after = self.exports("after")
        for name, data in before.items():
            self.assertEqual(data, after[name], name)
            self.assertNotIn(b"reference-scan", after[name])
        self.assertEqual(item.image.users, 1)
        for material in bpy.data.materials:
            for node in material.node_tree.nodes if material.node_tree else ():
                self.assertIsNot(getattr(node, "image", None), item.image)
        self.assertIsNone(fabric_look.node(fabric_look.material(self.root, garment.default_fabric),
                                           fabric_look.TEXTURE).image)


if __name__ == "__main__":
    unittest.main()
