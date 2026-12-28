# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import (colorway_look, fabric_library as library, fabric_library_tools as tools,
                                   fabric_look as look, fabric_panels, fabric_swatch, graphic_look, sansar_export,
                                   shape_object, state, store)
from designblender.core import colorways, document, fabrics, sizes
from designblender.core.fabric_presets import GROUPS, METALLIC, ROUGHNESS
from measure_fabric_drape import ORDER, PLATE, RADIUS, coefficient, drape, starting_shape
from samples import two_panels

ops = bpy.ops.designblender


def _no_picture(*_args, **_kwargs):
    raise RuntimeError("turned off for this test")


class FabricLibraryTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.temporary = Path(temporary.name).resolve()
        self.folder = self.temporary / "fabrics"
        for target, name, value in ((library, "_custom_folder", self.folder),
                                    (fabric_swatch, "render", _no_picture)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.settings = bpy.context.window_manager.designblender_fabric_library
        self.settings.group, self.settings.search = "ALL", ""
        tools._chosen = ""
        self.start()

    def start(self):
        """A garment with two pieces, shown in 3D."""
        g = two_panels()
        g.particle_distance = 0.04
        for p in g.pieces:
            p.placement = document.Placement()
        self.root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = self.root
        shape_object.sync(self.root, g)

    @property
    def garment(self):
        return store.load(self.root)

    @property
    def active(self):
        return fabric_panels.active_fabric(bpy.context, self.garment)

    def print_image(self, name="Flowers", red=.2):
        image = bpy.data.images.new(name, 8, 4)
        self.pixels = np.tile(np.array([red, .4, .6, 1, 1, 0, 0, 1], np.float32), 16)
        image.pixels.foreach_set(self.pixels)
        return image

    def make_flowered(self):
        """Change the chosen fabric in every way a user can."""
        ops.apply_fabric_preset(preset="Velvet")
        s = bpy.context.scene.designblender_fabric
        s.fabric_color, s.fabric_density, s.fabric_friction = (.1, .2, .3), .31, .42
        s.fabric_roughness = .25
        s.fabric_metallic = .35
        mat = look.material(self.root, self.active.id)
        look.set_image(mat, self.print_image())
        look.set_width(mat, .07)
        mat.node_tree.nodes.new("ShaderNodeValue").outputs[0].default_value = .63
        return mat

    def new_file(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.assertEqual(list(bpy.data.images), [])
        self.start()

    def path(self, name="Flowered velvet"):
        return str(dict(library.saved())[name])

    def check_flowered(self, fabric, mat):
        for key, value in dict(density=.31, stretch_warp=8000, bend_weft=1.1e-5, friction=.42).items():
            self.assertAlmostEqual(getattr(fabric, key), value, places=6)
        np.testing.assert_allclose(fabric.color, (.1, .2, .3), atol=1e-6)
        self.assertAlmostEqual(look.node(mat, look.SURFACE).inputs["Roughness"].default_value, .25)
        self.assertAlmostEqual(look.metallic(mat), .35)
        self.assertAlmostEqual(look.width(mat), .07, places=5)
        self.assertAlmostEqual(mat.node_tree.nodes["Value"].outputs[0].default_value, .63)

    def test_saved_fabric_loads_in_a_new_file_without_its_image_file(self):
        original = self.make_flowered()
        image = look.node(original, look.TEXTURE).image
        source = self.temporary / "flowers.png"
        image.filepath_raw, image.file_format = str(source), "PNG"
        image.save()
        look.set_image(original, bpy.data.images.load(str(source)))
        bpy.data.images.remove(image)
        ids = {kind: len(getattr(bpy.data, kind)) for kind in ("materials", "images", "node_groups", "scenes")}
        self.assertEqual(ops.save_fabric(name="Flowered velvet"), {"FINISHED"})
        self.assertEqual(ids, {kind: len(getattr(bpy.data, kind)) for kind in ids})
        self.assertFalse(look.node(original, look.TEXTURE).image.packed_file)  # the user's file is untouched
        source.unlink()
        self.new_file()
        self.assertEqual([name for name, _ in library.saved()], ["Flowered velvet"])
        self.assertEqual(ops.add_fabric(saved=self.path()), {"FINISHED"})
        self.assertEqual(self.active.name, "Flowered velvet")
        mat = look.material(self.root, self.active.id)
        self.check_flowered(self.active, mat)
        image = look.node(mat, look.TEXTURE).image
        self.assertTrue(image.packed_file)
        self.assertEqual(tuple(image.size), (8, 4))
        pixels = np.empty(8 * 4 * 4, np.float32)
        image.pixels.foreach_get(pixels)
        np.testing.assert_allclose(pixels, self.pixels, atol=.01)
        # A second copy shares the image, and gets its own name and material.
        ops.add_fabric(saved=self.path())
        self.assertEqual(self.active.name, "Flowered velvet 2")
        other = look.material(self.root, self.active.id)
        self.assertNotEqual(other, mat)
        self.assertEqual(look.node(other, look.TEXTURE).image, image)
        self.assertEqual(len(bpy.data.images), 1)
        # And it lives on in the .blend, with nothing left in the library.
        library.delete(self.path())
        blend = str(self.temporary / "garment.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        bpy.ops.wm.open_mainfile(filepath=blend)
        self.root = bpy.context.scene.designblender.garment
        saved = next(f for f in self.garment.fabrics if f.name == "Flowered velvet")
        self.check_flowered(saved, look.material(self.root, saved.id))

    def test_replacing_a_fabric_keeps_its_name_and_pieces(self):
        self.make_flowered()
        ops.save_fabric(name="Flowered velvet")
        self.new_file()
        ops.add_fabric(preset="Denim")
        fabric, g = self.active, self.garment
        g.pieces[0].fabric = fabric.id
        store.save(self.root, g)
        self.assertEqual(ops.apply_fabric_preset(saved=self.path()), {"FINISHED"})
        self.assertEqual((self.active.id, self.active.name), (fabric.id, "Denim"))
        self.assertEqual(self.garment.pieces[0].fabric, fabric.id)
        mat = look.material(self.root, fabric.id)
        self.check_flowered(self.active, mat)
        obj = shape_object.find(self.root)
        self.assertIn(mat, list(obj.data.materials))
        self.assertEqual({m for m in bpy.data.materials if m.users == 0}, set())

    def test_missing_image_and_missing_look_still_load(self):
        source = self.temporary / "flowers.png"
        image = self.print_image()
        image.filepath_raw, image.file_format = str(source), "PNG"
        image.save()
        bpy.data.images.remove(image)
        mat = self.make_flowered()
        look.set_image(mat, bpy.data.images.load(str(source)))
        source.unlink()
        look.node(mat, look.TEXTURE).image.reload()
        self.assertEqual(ops.save_fabric(name="No image"), {"FINISHED"})
        # A saved fabric whose look was lost, and one whose look is not a .blend.
        ops.save_fabric(name="No look")
        ops.save_fabric(name="Bad look")
        for name in ("No look", "Bad look"):
            path = Path(self.path(name))
            found = path.with_name(json.loads(path.read_text())["look"])
            found.unlink() if name == "No look" else found.write_bytes(b"not a blend file")
        self.new_file()
        name, values, mat, warnings = library.load(self.path("No image"))
        self.assertEqual(warnings, ["image 'flowers.png' is missing"])
        self.assertIsNone(look.node(mat, look.TEXTURE).image)
        for name in ("No image", "No look", "Bad look"):
            with self.subTest(name):
                self.assertEqual(ops.add_fabric(saved=self.path(name)), {"FINISHED"})
                self.assertAlmostEqual(self.active.density, .31)
                mat = look.material(self.root, self.active.id)
                np.testing.assert_allclose(look.node(mat, look.TINT).inputs[1].default_value[:3],
                                           (.1, .2, .3), atol=1e-6)
                self.assertEqual(look.node(mat, look.TINT).inputs[0].default_value, 0)

    def test_saved_buckling_and_legacy_bend(self):
        ops.apply_fabric_preset(preset="Taffeta")
        ops.save_fabric(name="Crisp")
        path = Path(self.path("Crisp"))
        _, values = library.values(path)
        self.assertEqual(values["buckling"], 1)
        self.assertNotEqual(values["bend_weft"], values["bend_warp"])
        data = json.loads(path.read_text())
        data["format"] = 1
        del data["buckling"]
        path.write_text(json.dumps(data))
        _, old = library.values(path)
        mean = (values["bend_warp"] + values["bend_weft"]) / 2
        self.assertEqual((old["bend_weft"], old["bend_warp"], old["buckling"]), (mean, mean, 0))

    def test_replacing_saved_poplin_keeps_old_interfacing_exactly(self):
        g = self.garment
        fabrics.apply_preset(g, g.default_fabric, "Cotton Poplin")
        g.pieces[0].interfacing = document.Interfacing(bending=10)
        old = json.loads(document.dumps(g))
        old["schema_version"] = 22
        row = old["garment"]["fabrics"][0]
        del row["buckling"], row["legacy_bend"]
        self.root[store.PROPERTY] = json.dumps(old)
        expected = (6e-6 * 10 + 5e-6 * 10) / 2
        self.assertEqual(self.active.scaled_bend(10), (expected, expected))
        self.assertEqual(ops.save_fabric(name="Shirt"), {"FINISHED"})
        path = library.path_for("Shirt")
        self.assertEqual(ops.apply_fabric_preset(saved=str(path)), {"FINISHED"})
        self.assertEqual(self.active.scaled_bend(10), (expected, expected))
        # A fabric saved by the old add-on has only the original pair.
        saved = json.loads(path.read_text())
        saved.update(format=1, bend_warp=6e-6, bend_weft=5e-6)
        del saved["legacy_bend"], saved["buckling"]
        path.write_text(json.dumps(saved))
        self.assertEqual(ops.add_fabric(saved=str(path)), {"FINISHED"})
        self.assertEqual(self.active.scaled_bend(10), (expected, expected))

    def test_damaged_files_change_nothing(self):
        ops.save_fabric(name="Good")
        path = Path(self.path("Good"))
        good = json.loads(path.read_text())
        before = self.root[store.PROPERTY]
        for change in ({"density": -1}, {"friction": float("nan")}, {"color": [2, 0, 0]}, {"color": 5},
                       {"density": "heavy"}, {"format": 99}, {"format": None}, {"shear": None},
                       {"legacy_bend": [1]}, {"legacy_bend": [-1, 1]}, {"legacy_bend": [1, 2]}):
            with self.subTest(change):
                path.write_text(json.dumps(good | change))
                self.assertEqual(ops.add_fabric(saved=str(path)), {"CANCELLED"})
                self.assertEqual(ops.apply_fabric_preset(saved=str(path)), {"CANCELLED"})
        for text in ("", "{", "[]", "{}"):
            path.write_text(text)
            self.assertEqual(ops.add_fabric(saved=str(path)), {"CANCELLED"})
        path.unlink()
        self.assertEqual(ops.add_fabric(saved=str(path)), {"CANCELLED"})
        self.assertEqual(self.root[store.PROPERTY], before)
        # A look outside the library folder is never opened.
        path.write_text(json.dumps(good | {"look": "../other.fabric.blend"}))
        self.assertIsNone(library.load(path)[2])

    def test_rename_replace_and_delete(self):
        ops.apply_fabric_preset(preset="Denim")
        self.assertEqual(ops.save_fabric(name="Heavy 布"), {"FINISHED"})
        with self.assertRaisesRegex(RuntimeError, "already saved"):
            ops.save_fabric(name="Heavy 布")
        ops.apply_fabric_preset(preset="Suede")
        self.assertEqual(ops.save_fabric(name="Heavy 布", replace=True), {"FINISHED"})
        self.assertEqual(library.values(self.path("Heavy 布"))[1]["density"], .38)
        self.assertEqual(len(list(self.folder.iterdir())), 2)  # nothing left from the first save
        # Saving shows the fabric, so it can be renamed or deleted at once.
        self.assertEqual((self.settings.group, tools.chosen()[0]), ("SAVED", "Heavy 布"))
        self.assertEqual(ops.rename_saved_fabric(name="Café suede"), {"FINISHED"})
        self.assertEqual([name for name, _ in library.saved()], ["Café suede"])
        self.assertEqual(tools.chosen()[0], "Café suede")
        self.assertEqual(len(list(self.folder.iterdir())), 2)
        self.assertIsNotNone(library.load(self.path("Café suede"))[2])
        ops.save_fabric(name="Other")
        with self.assertRaisesRegex(RuntimeError, "already saved"):
            ops.rename_saved_fabric(name="Café suede")
        with self.assertRaisesRegex(RuntimeError, "letters or numbers"):
            ops.rename_saved_fabric(name="  ")
        self.assertEqual(ops.delete_saved_fabric(), {"FINISHED"})
        self.assertEqual([name for name, _ in library.saved()], ["Café suede"])
        self.assertEqual(ops.delete_saved_fabric(), {"FINISHED"})
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertFalse(ops.rename_saved_fabric.poll())

    def pending_command(self, command):
        ops.save_fabric(name="Keep A")
        ops.save_fabric(name="Keep B")
        self.settings.choice = "saved:" + library.path_for("Keep A").stem
        operator = SimpleNamespace(target="", name="", report=lambda *_: None)
        dialog = SimpleNamespace(invoke_confirm=lambda *_a, **_k: {"RUNNING_MODAL"},
                                 invoke_props_dialog=lambda *_a, **_k: {"RUNNING_MODAL"})
        self.assertEqual(command.invoke(operator, SimpleNamespace(window_manager=dialog), None),
                         {"RUNNING_MODAL"})
        self.settings.choice = "saved:" + library.path_for("Keep B").stem
        operator.name = "Renamed A"
        return operator

    def test_dialog_commands_keep_the_fabric_the_user_saw(self):
        for command in (tools.DESIGNBLENDER_OT_rename_saved_fabric,
                        tools.DESIGNBLENDER_OT_delete_saved_fabric):
            with self.subTest(command=command.bl_idname):
                operator = self.pending_command(command)
                self.assertEqual(command.execute(operator, bpy.context), {"FINISHED"})
                names = {name for name, _ in library.saved()}
                self.assertIn("Keep B", names)
                self.assertNotIn("Keep A", names)
                for _, path in library.saved():
                    library.delete(path)

    def test_dialog_commands_fail_if_the_confirmed_fabric_disappears(self):
        for command in (tools.DESIGNBLENDER_OT_rename_saved_fabric,
                        tools.DESIGNBLENDER_OT_delete_saved_fabric):
            with self.subTest(command=command.bl_idname):
                operator = self.pending_command(command)
                library.delete(library.path_for("Keep A"))
                self.assertEqual(command.execute(operator, bpy.context), {"CANCELLED"})
                self.assertEqual([name for name, _ in library.saved()], ["Keep B"])
                library.delete(library.path_for("Keep B"))

    def tiled_image(self, name, second):
        for number, color in ((1001, (.2, .4, .6, 1)), (1002, second)):
            image = bpy.data.images.new(name, 8, 4)
            image.pixels[:] = list(color) * 32
            image.filepath_raw, image.file_format = str(self.temporary / f"{name}.{number}.png"), "PNG"
            image.save()
            bpy.data.images.remove(image)
        image = bpy.data.images.load(str(self.temporary / f"{name}.1001.png"))
        image.source, image.filepath = "TILED", str(self.temporary / f"{name}.<UDIM>.png")
        image.tiles.new(1002)
        image.reload()
        image.pack()
        return image

    def test_painted_udim_keeps_every_tile_without_changing_the_source(self):
        mat = self.make_flowered()
        image = self.tiled_image("Painted", (0, 1, 0, 1))
        original = {p.tile_number: (p.filepath, bytes(p.packed_file.data)) for p in image.packed_files}
        image.tiles.active_index = 1
        settings = lambda: (image.filepath, image.file_format, image.tiles.active_index,
                            image.colorspace_settings.name, image.alpha_mode)
        before = settings()
        image.pixels[:] = [.6, .1, .1, 1] * 32
        look.set_image(mat, image)
        path, _ = library.save(self.root, self.garment, self.active, "Painted")
        self.assertTrue(image.is_dirty)
        self.assertEqual(settings(), before)
        self.assertEqual({p.tile_number: (p.filepath, bytes(p.packed_file.data))
                          for p in image.packed_files}, original)
        np.testing.assert_allclose(image.pixels[:4], [.6, .1, .1, 1], atol=.005)
        for file in self.temporary.glob("Painted.*.png"):
            file.unlink()
        self.new_file()
        _, _, mat, warnings = library.load(path)
        self.assertEqual(warnings, [])
        loaded = look.node(mat, look.TEXTURE).image
        self.assertEqual(loaded.source, "TILED")
        self.assertEqual([tile.number for tile in loaded.tiles], [1001, 1002])
        np.testing.assert_allclose(loaded.pixels[:4], [.6, .1, .1, 1], atol=.005)
        # Tile 1002 keeps its green artwork rather than becoming a copy of 1001.
        packed = next(p for p in loaded.packed_files if p.tile_number == 1002)
        file = self.temporary / "green.png"
        file.write_bytes(packed.packed_file.data)
        green = bpy.data.images.load(str(file))
        np.testing.assert_allclose(green.pixels[:4], [0, 1, 0, 1], atol=.005)

    def test_udim_reuse_checks_all_tiles_and_reuses_identical_images(self):
        mat = self.make_flowered()
        paths = []
        for name, color in (("Red", (1, 0, 0, 1)), ("Green", (0, 1, 0, 1))):
            image = self.tiled_image(name, color)
            look.set_image(mat, image)
            paths.append(library.save(self.root, self.garment, self.active, name)[0])
        self.new_file()
        images = []
        for path in paths + paths:
            _, _, mat, warnings = library.load(path)
            self.assertEqual(warnings, [])
            images.append(look.node(mat, look.TEXTURE).image)
        self.assertNotEqual(images[0], images[1])
        self.assertEqual(images[0], images[2])
        self.assertEqual(images[1], images[3])
        payload = lambda image, tile: next(bytes(p.packed_file.data) for p in image.packed_files
                                          if p.tile_number == tile)
        self.assertEqual(payload(images[0], 1001), payload(images[1], 1001))
        self.assertNotEqual(payload(images[0], 1002), payload(images[1], 1002))

    def test_load_uses_the_saved_material_with_other_dependency_materials(self):
        mat = self.make_flowered()
        mat.name, mat["marker"] = "AAA actual fabric", "fabric"
        mesh = bpy.data.meshes.new("Coordinate mesh")
        dependency = bpy.data.materials.new("ZZ coordinate material")
        dependency["marker"] = "dependency"
        mesh.materials.append(dependency)
        obj = bpy.data.objects.new("Coordinates", mesh)
        mat.node_tree.nodes.new("ShaderNodeTexCoord").object = obj
        path, _ = library.save(self.root, self.garment, self.active, "Referenced")
        with bpy.data.libraries.load(str(path.with_name(json.loads(path.read_text())["look"]))) as (source, _):
            self.assertEqual(len(source.materials), 2)
        self.new_file()
        _, wanted, loaded, warnings = library.load(path)
        self.assertEqual(warnings, [])
        self.assertEqual(loaded["marker"], "fabric")
        self.check_flowered(SimpleNamespace(**wanted), loaded)

    def test_failed_refresh_keeps_the_picture_after_a_format_one_import(self):
        ops.apply_fabric_preset(preset="Cotton Poplin")
        jpeg = (tools.PICTURES / tools.picture_file("Cotton Poplin")).read_bytes()
        with patch.object(fabric_swatch, "render", lambda f, m, path: path.write_bytes(jpeg)):
            self.assertEqual(ops.save_fabric(name="Old"), {"FINISHED"})
        path = library.path_for("Old")
        original = library.picture(path)
        saved = json.loads(path.read_text())
        saved["format"] = 1
        del saved["buckling"]
        path.write_text(json.dumps(saved))
        self.assertEqual(ops.apply_fabric_preset(saved=str(path)), {"FINISHED"})
        self.assertEqual(ops.save_fabric(name="Old", replace=True), {"FINISHED"})
        self.assertEqual(library.picture(path), original)
        self.assertEqual(original.read_bytes(), jpeg)

    def test_failed_refresh_keeps_the_picture_for_matching_fabric_values(self):
        ops.apply_fabric_preset(preset="Organza")
        settings = bpy.context.scene.designblender_fabric
        settings.fabric_bend_warp = settings.fabric_bend_weft = 0
        name = "My organza"
        jpeg = (tools.PICTURES / tools.picture_file("Organza")).read_bytes()
        with patch.object(fabric_swatch, "render", lambda f, m, path: path.write_bytes(jpeg)):
            self.assertEqual(ops.save_fabric(name=name), {"FINISHED"})
        path = library.path_for(name)
        original = library.picture(path)
        self.assertIsNotNone(original)
        # The test's usual render stub fails, as a solve with zero bend can.
        self.assertEqual(ops.save_fabric(name=name, replace=True), {"FINISHED"})
        self.assertEqual(library.picture(path), original)
        self.assertEqual(original.read_bytes(), jpeg)
        _, values, material, warnings = library.load(path)
        self.assertEqual(values["bend_warp"], 0)
        self.assertIsNotNone(material)
        self.assertEqual(warnings, [])
        settings.fabric_density = .25
        self.assertEqual(ops.save_fabric(name=name, replace=True), {"FINISHED"})
        self.assertIsNone(library.picture(path))
        self.assertFalse(original.exists())

    def test_failed_save_keeps_the_old_fabric(self):
        ops.save_fabric(name="Kept")
        before = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        ops.apply_fabric_preset(preset="Leather")
        replace = os.replace

        def fail(source, target):
            if str(target).endswith(".json"):
                raise OSError("disk full")
            replace(source, target)

        with patch.object(os, "replace", fail), self.assertRaisesRegex(RuntimeError, "disk full"):
            ops.save_fabric(name="Kept", replace=True)
        for name, data in before.items():
            self.assertEqual((self.folder / name).read_bytes(), data)
        self.assertFalse(list(self.folder.glob(".tmp-*")))

    def test_colorways_and_sizes(self):
        self.make_flowered()
        ops.save_fabric(name="Flowered velvet")
        self.new_file()
        g = self.garment
        sizes.from_percent(g, {"Large": 110})
        first = g.current_colorway
        colorways.switch(g, colorways.add(g, "Second").id)
        store.save(self.root, g)
        outline = [dict(p.points) for p in self.garment.pieces]
        g = self.garment
        default = g.default_fabric
        old = colorway_look.material(self.root, default, first)
        old_color = next(c for c in g.colorways if c.id == first).colors[default]
        ops.apply_fabric_preset(saved=self.path())
        g = self.garment
        self.check_flowered(self.active, look.material(self.root, default))
        # The other colorway keeps its look. Cloth behavior is the garment's own.
        self.assertEqual(colorway_look.material(self.root, default, first), old)
        colorways.switch(g, first)
        store.save(self.root, g)
        self.assertEqual(self.active.color, old_color)
        self.assertAlmostEqual(self.active.density, .31)
        # A new fabric looks the same in every colorway until one is edited.
        ops.add_fabric(saved=self.path())
        g, fabric = self.garment, self.active
        mats = [colorway_look.material(self.root, fabric.id, c.id) for c in g.colorways]
        self.assertEqual(len(set(mats)), 2)
        for mat, colorway in zip(mats, g.colorways):
            self.check_flowered(fabric, mat)
            np.testing.assert_allclose(colorway.colors[fabric.id], fabric.color)
        self.assertEqual(outline, [dict(p.points) for p in g.pieces])
        self.assertEqual(len(g.sizes), 2)

    def test_artwork_stays_with_the_garment(self):
        g = self.garment
        logo = graphic_look.link_image(self.root, g, self.print_image("Logo"))
        g.pieces[0].graphics.append(document.Graphic(g.new_id("graphic"), "Logo", logo, (0, 0), 0, .1, .1))
        store.save(self.root, g)
        mat = look.material(self.root, g.default_fabric)
        self.assertIsNotNone(look.node(mat, graphic_look.GROUP))
        ops.save_fabric(name="Plain")
        self.assertIsNotNone(look.node(mat, graphic_look.GROUP))
        self.new_file()
        ops.add_fabric(saved=self.path("Plain"))
        loaded = look.material(self.root, self.active.id)
        self.assertIsNone(look.node(loaded, graphic_look.GROUP))
        self.assertTrue(look.node(loaded, look.SURFACE).inputs["Base Color"].is_linked)
        self.assertEqual(list(bpy.data.images), [])

    def test_images_inside_node_groups_are_saved(self):
        mat = self.make_flowered()
        group = bpy.data.node_groups.new("Weave", "ShaderNodeTree")
        group.nodes.new("ShaderNodeTexImage").image = self.print_image("Threads", red=.9)
        mat.node_tree.nodes.new("ShaderNodeGroup").node_tree = group
        ops.save_fabric(name="Woven")
        self.assertFalse(group.nodes[0].image.packed_file)
        self.new_file()
        ops.add_fabric(saved=self.path("Woven"))
        self.assertEqual({i.name for i in bpy.data.images if i.packed_file}, {"Flowers", "Threads"})

    def test_presets_bring_their_shine_and_keep_a_texture(self):
        ops.add_fabric(preset="Silk Satin")
        mat = look.material(self.root, self.active.id)
        read = lambda: look.node(mat, look.SURFACE).inputs["Roughness"].default_value
        self.assertAlmostEqual(read(), ROUGHNESS["Silk Satin"])
        self.assertAlmostEqual(look.metallic(mat), METALLIC["Silk Satin"])
        image = self.print_image()
        look.set_image(mat, image)
        ops.apply_fabric_preset(preset="Fleece")
        self.assertEqual(look.material(self.root, self.active.id), mat)
        self.assertAlmostEqual(read(), ROUGHNESS["Fleece"])
        self.assertEqual(look.metallic(mat), 0)
        self.assertEqual(look.node(mat, look.TEXTURE).image, image)
        np.testing.assert_allclose(look.node(mat, look.TINT).inputs[1].default_value[:3],
                                   fabrics.PRESETS["Fleece"]["color"], atol=1e-6)

    def test_picker_groups_and_search(self):
        names = lambda: [item[1] for item in tools._items()]
        self.assertEqual(names(), list(fabrics.PRESETS))
        for group, wanted in GROUPS.items():
            self.settings.group = group
            self.assertEqual(names(), list(wanted))
        self.settings.group = "ALL"
        self.settings.search = "KNIT"
        self.assertEqual(names(), list(GROUPS["Knits"]))
        self.assertEqual(tools.chosen()[:2], ("Jersey Knit", "Jersey Knit"))
        self.settings.search = "rib kn"
        self.assertEqual(names(), ["Rib Knit"])
        self.settings.choice = "preset:Rib Knit"
        self.settings.search = ""
        self.assertEqual(self.settings.choice, "preset:Rib Knit")
        self.settings.search = "nothing like this"
        self.assertIsNone(tools.chosen())
        self.settings.search = ""
        self.settings.group = "SAVED"
        self.assertIsNone(tools.chosen())
        ops.save_fabric(name="Mine")
        self.settings.group, self.settings.search = "ALL", "my fabrics"
        self.assertEqual(names(), ["Mine"])
        self.assertIs(tools._items(), tools._items())  # nothing is rebuilt while drawing

    def test_every_built_in_fabric_has_a_small_picture(self):
        wanted = {tools.picture_file(name) for name in fabrics.PRESETS}
        self.assertEqual({p.name for p in tools.PICTURES.iterdir()}, wanted)
        self.assertLess(sum(p.stat().st_size for p in tools.PICTURES.iterdir()), 1_000_000)

    def test_saved_and_built_in_fabrics_export_the_same(self):
        """The library adds nothing to what Sansar receives."""
        from test_sansar_export import _closed_tube_garment, _tube_positions
        from designblender.blender.delaunay import cdt
        from designblender.core import meshing

        def exported(saved):
            g = _closed_tube_garment()
            mesh = meshing.build(g, cdt)
            root = store.create(bpy.context, g)
            bpy.context.scene.designblender.garment = root
            shape_object.show(root, mesh, _tube_positions(mesh))
            if saved:
                ops.apply_fabric_preset(saved=self.path("Same"))
            else:
                ops.apply_fabric_preset(preset="Velvet")
                ops.save_fabric(name="Same")
            path = self.temporary / f"{saved}.glb"
            sansar_export.export(bpy.context, root, str(path), facing="-Y")
            for obj in list(bpy.data.objects):
                bpy.data.objects.remove(obj)
            return path.read_bytes()

        self.assertEqual(exported(False), exported(True))


class SwatchTest(unittest.TestCase):
    def test_plate_edge_is_a_closed_ring_of_held_edges(self):
        fabric = fabrics.add_fabric(document.new_garment("Clamp"), "Crepe de Chine")
        for spacing in (.01, .015):
            data = fabric_swatch.swatch(fabric, spacing=spacing)
            radius = np.linalg.norm(data.rest, axis=1)
            rim = np.flatnonzero(abs(radius - PLATE) < 1e-7)
            self.assertTrue(data.locked[rim].all())
            held = data.triangles[data.locked[data.triangles].all(axis=1)]
            a, b, c = data.rest[held].transpose(1, 0, 2)
            area = np.linalg.det(np.stack([b - a, c - a], axis=1)).sum() / 2
            self.assertGreater(area, .99 * np.pi * PLATE ** 2)
            angle = np.arctan2(data.rest[rim, 1], data.rest[rim, 0])
            rim = rim[np.argsort(angle)]
            edges = {(a, b) for tri in data.triangles for a, b in zip(tri, np.roll(tri, -1))}
            for a, b in zip(rim, np.roll(rim, -1)):
                self.assertIn((a, b), edges)
                self.assertIn((b, a), edges)

    def test_shadow_counts_only_cloth_outside_the_plate(self):
        # Only the small rectangle contributes, even with most of the disk bare.
        points = np.array([[.10, -.01], [.13, -.01], [.13, .01], [.10, .01]])
        triangles = np.array([[0, 1, 2], [0, 2, 3]])
        expected = .03 * .02 / (np.pi * (RADIUS ** 2 - PLATE ** 2))
        self.assertAlmostEqual(coefficient(points, triangles), expected, delta=.0005)
        self.assertEqual(coefficient(points * .5, triangles), 0)

    def test_hanging_start_keeps_the_waves_when_requested(self):
        fabric = fabrics.add_fabric(document.new_garment("Waves"), "Canvas")

        def positions(start):
            return starting_shape(fabric, start, fabric_swatch.SPACING).positions

        waves = positions("waves")
        self.assertGreater(np.max(abs(waves[:, 2] - positions("waves 2")[:, 2])), .001)
        hanging = positions("hanging")
        self.assertAlmostEqual(hanging[:, 2].min(), -.8 * (RADIUS - PLATE))
        np.testing.assert_allclose(positions("hanging with waves") - hanging,
                                   waves - positions("flat"), atol=1e-12)

    def test_default_preview_and_alternate_folds_keep_canvas_closer_than_leather(self):
        g = document.new_garment("Preview")
        samples = [fabrics.add_fabric(g, name) for name in ("Canvas", "Leather")]
        values = []
        for fabric in samples:
            _, points, triangles = fabric_swatch.drape(fabric)
            values.append(100 * coefficient(points, triangles))
        scores = [values]
        for start in ("waves 2", "hanging with waves"):
            scores.append([drape(f, start)[0] for f in samples])
        canvas, leather = zip(*scores)
        self.assertLess(max(canvas), min(leather), scores)

    def test_settled_drape_from_flat_and_hanging_starts(self):
        # Use fewer points than the full 10 mm measurement.
        g = document.new_garment("Drape")
        samples = [fabrics.add_fabric(g, name) for name in ORDER]
        for start in ("flat", "waves", "hanging"):
            with self.subTest(start=start):
                values = [drape(f, start, spacing=.015)[0] for f in samples]
                self.assertTrue(np.all(np.diff(values) > 0), dict(zip(ORDER, values)))
                self.assertGreater(values[-1] - values[0], 40)

    def test_denim_picker_hem_matches_the_current_drape(self):
        def silhouette(path):
            image = bpy.data.images.load(str(path))
            try:
                pixels = np.array(image.pixels[:]).reshape(-1, 4)
                # Blue denim against the gray plate and floor.
                return pixels[:, 2] - pixels[:, 0] > .07
            finally:
                bpy.data.images.remove(image)

        fabric = fabrics.add_fabric(document.new_garment("Picker"), "Denim")
        material = look._new(fabric)
        self.addCleanup(bpy.data.materials.remove, material)
        look.set_roughness(material, ROUGHNESS["Denim"])
        shipped = silhouette(tools.PICTURES / tools.picture_file("Denim"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preview.jpg"
            fabric_swatch.render(fabric, material, path)
            current = silhouette(path)
        # Allow for antialiasing and JPEG differences near the hem.
        self.assertLess(np.count_nonzero(shipped != current), .05 * current.sum())

    def test_picture_leaves_the_open_file_alone(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        g = document.new_garment("Swatch")
        fabric = fabrics.add_fabric(g, "Denim")
        mat = look._new(fabric)
        ids = {kind: set(getattr(bpy.data, kind)) for kind in (
            "scenes", "objects", "meshes", "materials", "lights", "cameras", "worlds")}
        shape = fabric_swatch.drape(fabric, spacing=.02, seconds=.2)
        self.assertLess(shape[1][:, 2].min(), -.005)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "denim.jpg"
            fabric_swatch.render(fabric, mat, path, shape, pixels=32)
            image = bpy.data.images.load(str(path))
            self.assertEqual(tuple(image.size), (32, 32))
            pixels = np.empty(32 * 32 * 4, np.float32)
            image.pixels.foreach_get(pixels)
            self.assertGreater(pixels.reshape(-1, 4)[:, :3].std(), .02)
        for kind, before in ids.items():
            self.assertEqual(set(getattr(bpy.data, kind)), before, kind)
