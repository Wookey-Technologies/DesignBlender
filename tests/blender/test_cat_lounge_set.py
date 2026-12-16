# SPDX-License-Identifier: Apache-2.0
import importlib.util
import math
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

import designblender
from designblender import api
from designblender.blender import api as blender_api, graphic_look, outfit, shape_object, store
from designblender.core import curves, editing
from designblender.export import sansar_glb, sansar_v3_check
from docs.agents import sample_bodies


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/cat-lounge-set/build.py"
check_private_paths = runpy.run_path(str(ROOT / "test-garments/private_paths.py"))["check_private_paths"]


class ExtensionTest(unittest.TestCase):
    def test_manual_shrug_uses_the_registered_extensions_selection(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        import bl_ext.user_default
        name = "bl_ext.user_default.designblender"
        spec = importlib.util.spec_from_file_location(name, ROOT / "designblender/__init__.py")
        addon = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {name: addon}), patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(addon)
            addon.register()
            try:
                ex = runpy.run_path(str(SCRIPT))
                self.assertIs(ex["designblender"], addon)
                ex["apply"](ex["shrug"](placement="cursor"))
                self.assertEqual(len(ex["store"].load(ex["current"]()).pieces), 13)
            finally:
                addon.unregister()


class CatLoungeSetTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        with patch.object(sys, "path", sys.path.copy()):
            self.example = runpy.run_path(str(SCRIPT))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_occupied_folder_keeps_original_files(self):
        for name in ("cat.png", "03-sash.glb", "front.png", "cat-lounge-set.blend"):
            with self.subTest(name=name):
                path = self.folder / name
                path.write_bytes(b"original")
                with self.assertRaisesRegex(FileExistsError, "empty"):
                    self.example["build"](self.folder)
                self.assertEqual(list(self.folder.iterdir()), [path])
                self.assertEqual(path.read_bytes(), b"original")
                path.unlink()

    def test_wraps_and_hood_follow_the_mannequin(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="female"))
        body = bpy.context.scene.designblender.body
        move = Matrix.Translation((2, 1, .25)) @ Matrix.Rotation(math.pi / 2, 4, 'Z')
        hood = ex["shrug"]()
        body.parent.matrix_world = move
        bpy.context.view_layer.update()
        turned = ex["shrug"]()
        for guide in hood.guides:
            if guide.name in ("Hood Sides", "Hood Crown"):
                other = next(g for g in turned.guides if g.name == guide.name)
                np.testing.assert_allclose(other.location, move @ Vector(guide.location), atol=.001)
        self.assertEqual(ex["facing"](), "+X")
        for make in ("corset", "sash"):
            ex["apply"](ex[make]())
            root = ex["current"]()
            mesh = shape_object.read(shape_object.find(root))
            garment = store.load(root)
            _, reset, _ = shape_object.starting_shape(root, garment, mesh.pieces)
            np.testing.assert_allclose(reset, mesh.positions, atol=1e-6)
            local = (mesh.positions - move.translation) @ np.array(move.to_3x3())
            self.assertLess(abs(local[:, :2]).max(), .32)
            self.assertAlmostEqual(local[:, 2].max(), 1.445 if make == "corset" else 1.206, places=3)
            if make == "sash":
                self.assertLess(local[mesh.vertex_piece == 4, 1].mean(), -.13)

    def test_wrapped_patterns_match_after_applying_body_scale(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="female"))
        body = bpy.context.scene.designblender.body

        def draft(name):
            ex["apply"](ex[name]())
            root = ex["current"]()
            mesh = shape_object.read(shape_object.find(root))
            self.assertAlmostEqual(mesh.positions[:, 2].max(), .7225 if name == "corset" else .603, places=5)
            return mesh.positions

        body.parent.matrix_world = Matrix.Scale(.5, 4)
        bpy.context.view_layer.update()
        expected = {name: draft(name) for name in ("corset", "sash")}
        body.parent.matrix_world = Matrix.Identity(4)
        body.data.transform(Matrix.Scale(.5, 4))
        body.data.update()
        bpy.context.view_layer.update()
        for name, points in expected.items():
            np.testing.assert_allclose(draft(name), points, atol=1e-6)

    def test_manual_wraps_center_the_band_on_a_turned_cursor(self):
        ex = self.example
        animal, _ = sample_bodies.animal()
        ex["require"](api.use_body(animal))
        cursor = bpy.context.scene.cursor
        cursor.matrix = Matrix.Translation((3, -1, 2)) @ Matrix.Rotation(1.2, 4, 'X')
        for name in ("corset", "sash"):
            ex["apply"](ex[name](placement="cursor"))
            root = ex["current"]()
            mesh = shape_object.read(shape_object.find(root))
            _, reset, _ = shape_object.starting_shape(root, store.load(root), mesh.pieces)
            np.testing.assert_allclose(reset, mesh.positions, atol=1e-6)
            band = mesh.positions[mesh.vertex_piece < (8 if name == "corset" else 4)]
            local = (band - cursor.location) @ np.array(cursor.matrix.to_3x3())
            self.assertLess(np.abs(local).max(), .21)
            self.assertLess(local[:, 2].min(), -.04)
            self.assertGreater(local[:, 2].max(), .04)

    def test_python_console_can_line_the_hood_without_an_open_viewport(self):
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                area.type = "CONSOLE"
        console = next(area for area in bpy.context.screen.areas if area.type == "CONSOLE")
        with bpy.context.temp_override(area=console):
            self.example["apply"](self.example["shrug"](placement="cursor"))
            garment = store.load(self.example["current"]())
            self.assertEqual(len(garment.pieces), 13)
            self.assertEqual(sum(p.name.endswith("Lining") for p in garment.pieces), 3)

    def test_near_axis_facing_keeps_the_mannequins_full_turn(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="female"))
        body = bpy.context.scene.designblender.body
        body.parent.matrix_world = Matrix.Rotation(math.radians(.25), 4, "Z")
        bpy.context.view_layer.update()
        expected = body.matrix_world.to_quaternion() @ Vector((0, -1, 0))
        np.testing.assert_allclose(ex["facing"](), expected[:2], atol=1e-8)

    def test_manual_patterns_on_a_four_legged_body(self):
        ex = self.example
        animal, _ = sample_bodies.animal()
        ex["require"](api.use_body(animal))
        spacing = {}
        for scale in (1., .25, .125, .1, .05, 2.):
            animal.scale = (scale,) * 3
            bpy.context.view_layer.update()
            for i, (name, count) in enumerate((("trousers", 4), ("shrug", 13))):
                with self.subTest(scale=scale, pattern=name):
                    bpy.context.scene.cursor.location = (3 + i, 0, 0)
                    ex["apply"](ex[name](placement="cursor"))
                    root = ex["current"]()
                    g = store.load(root)
                    self.assertEqual(len(g.pieces), count)
                    self.assertGreater(shape_object.read(shape_object.find(root)).positions[:, 0].min(), 2)
                    self.assertAlmostEqual(g.particle_distance, spacing.setdefault(name, g.particle_distance) * scale)
                    if name == "trousers":
                        ex["remove_pressure_and_elastic"](g)
                        for region, index in (("waist", 3), ("ankles", 0)):
                            held = {s.edge for a in g.attachments if a.enabled and a.region == region for s in a.spans}
                            self.assertEqual(held, {p.outline[index].id for p in g.pieces})

    def test_ties_start_outside_the_sash_without_separate_contact_layers(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="female"))
        g = ex["sash"]()
        ex["apply"](g)
        mesh = shape_object.read(shape_object.find(ex["current"]()))
        pieces = {p.name: p for p in g.pieces}
        normal = Quaternion(pieces["Bow"].placement.rotation) @ Vector((0, 0, 1))
        self.assertEqual(len({p.layer for p in g.pieces}), 1)

        def depth(piece):
            index = mesh.pieces.index(pieces[piece].id)
            return mesh.positions[mesh.vertex_piece == index] @ normal

        for tail in ("Long tail", "Short tail"):
            self.assertGreater(depth(tail).min(), depth("Sash 1").max())
            self.assertGreater(depth("Bow").min(), depth(tail).max())
        self.assertGreater(depth("Knot wrap").min(), depth("Bow").max())

        # Leave enough cloth between the two stitch lines for a standing loop.
        bow, wrap = pieces["Bow"], pieces["Knot wrap"]
        anchors = {line.edges[0].id: editing.edge_curve(bow, line.edges[0]).mean(axis=0)
                   for line in bow.lines}
        joins = {s.b[0].edge: anchors[s.a[0].edge] for s in g.seams if s.enabled and s.a[0].edge in anchors}
        gap = np.linalg.norm(joins[wrap.outline[0].id] - joins[wrap.outline[2].id])
        self.assertGreater(curves.length(editing.edge_curve(wrap, wrap.outline[1])), 1.3 * gap)

    def test_keyhole_is_open_only_between_two_center_seams(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="female"))
        ex["apply"](ex["shrug"]())
        g = store.load(ex["current"]())
        fronts = [next(p for p in g.pieces if p.name == side + " Front") for side in ("Left", "Right")]
        joins = [{span.edge for span in seam.a + seam.b} for seam in g.seams if seam.enabled]
        for index in (5, 7):
            self.assertIn({p.outline[index].id for p in fronts}, joins)
        for p in fronts:
            curve = p.outline[6]
            self.assertIsNotNone(curve.start_handle)
            self.assertNotIn(curve.id, set.union(*joins))
            self.assertEqual(p.outline[7].end, p.outline[0].start)
            # The opening spans most of the front and clears the center bodice panel.
            edge = editing.edge_curve(p, curve)
            throat = p.points[p.outline[5].start][1]
            hem = p.points[p.outline[7].end][1]
            self.assertGreater(edge[0, 1] - edge[-1, 1], .7 * (throat - hem))
            center = (edge[0, 0] + edge[-1, 0]) / 2
            self.assertGreater(abs(curves.evaluate(edge, .5)[0] - center), .08)

    def test_diagonal_mannequin_exports_after_draping(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="female"))
        body = bpy.context.scene.designblender.body
        body.parent.matrix_world = Matrix.Rotation(math.pi / 4, 4, "Z")
        bpy.context.view_layer.update()
        g = ex["corset"]()
        g.particle_distance = .03
        ex["apply"](g)
        ex["require"](api.simulate("Preview"))
        root = ex["current"]()
        before = shape_object.read(shape_object.find(root)).positions
        path = self.folder / "turned.glb"
        ex["export"](root, path)
        np.testing.assert_allclose(ex["facing"](), (math.sqrt(.5), -math.sqrt(.5)), atol=1e-6)
        np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, before)
        sansar_v3_check.check(path.read_bytes())

    def test_preview_still_holds_the_gathers_on_both_sides(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="female"))
        for name in ("trousers", "sash", "shrug"):
            g = ex[name]()
            if name == "trousers":
                bands = {"waist": {p.outline[3].id for p in g.pieces},
                         "ankles": {p.outline[0].id for p in g.pieces}}
                self.assertTrue(all(p.pressure for p in g.pieces))
            elif name == "sash":
                bands = {"waist": {p.outline[2].id for p in g.pieces if p.name.startswith("Sash ")}}
                self.assertEqual(len(bands["waist"]), 4)
                self.assertTrue(any(p.pressure for p in g.pieces))
            else:
                bands = {"wrists": {p.outline[0].id for p in g.pieces if p.name.endswith("Cuff")}}
                self.assertEqual(len(bands["wrists"]), 2)
                self.assertFalse(any(p.pressure for p in g.pieces))
            self.assertEqual({s.edge for e in g.elastics for s in e.spans}, set.union(*bands.values()))
            ex["remove_pressure_and_elastic"](g)
            self.assertFalse(g.elastics)
            self.assertFalse(any(p.pressure for p in g.pieces))
            for region, edges in bands.items():
                held = {s.edge for a in g.attachments if a.enabled and a.region == region for s in a.spans}
                self.assertEqual(held, edges)

    def test_pack_move_and_resume_sash_with_all_four_patterns(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="female"))
        images = ex["art"].make(self.folder)
        roots = []
        for name in ("trousers", "corset", "sash", "shrug"):
            ex["apply"](ex[name]())
            ex["decorate"](images)
            roots.append(ex["current"]())
        # The lined crown should start above the forehead, clear of the head.
        body = bpy.context.scene.designblender.body
        head = max((body.matrix_world @ v.co for v in body.data.vertices), key=lambda v: v.z)
        shrug = store.load(roots[3])
        mesh = shape_object.read(shape_object.find(roots[3]))
        for name in ("Center Hood", "Center Hood Lining"):
            crown = next(p for p in shrug.pieces if p.name == name)
            brow = editing.edge_curve(crown, crown.outline[2])
            nape = editing.edge_curve(crown, crown.outline[0])
            self.assertGreater(curves.length(brow), curves.length(nape), name)
            side = editing.edge_curve(crown, crown.outline[1])
            self.assertGreater(abs(curves.evaluate(side, .65)[0]), abs(brow[0, 0]), name)
            points = mesh.positions[mesh.vertex_piece == mesh.pieces.index(crown.id)]
            self.assertTrue(np.any((points[:, 1] < head.y) & (points[:, 2] > head.z)), name)
        ex["wear_together"](roots)
        bpy.context.scene.designblender.garment = roots[2]
        # Exercise a short stop here. The build also restarts the settled set.
        self.assertEqual(api.simulate("Normal", max_steps=2)["result"]["steps"], 2)
        bpy.context.scene.render.filepath = str(self.folder / "front.png")
        path = self.folder / "cat-lounge-set.blend"
        ex["save_scene"](path)
        check_private_paths(path, extra=(self.folder, ROOT))
        moved = self.folder / "moved"
        moved.mkdir()
        path = path.rename(moved / path.name)
        bpy.ops.wm.open_mainfile(filepath=str(path))
        frame = Path(bpy.context.scene.render.frame_path(frame=1)).resolve()
        self.assertTrue(frame.is_relative_to(moved.resolve()))
        self.assertNotIn("front.png", frame.name)
        paw = bpy.data.images["paw.png"]
        self.assertEqual(paw.filepath, "//paw.png")
        self.assertTrue(paw.packed_file)
        self.assertEqual(paw.packed_files[0].filepath, paw.filepath)
        self.assertTrue(all(paw.size))
        rows = outfit.choices(bpy.context.scene, ex["current"]())
        self.assertEqual([(r.name, mode) for r, mode in rows], [
            ("Balloon trousers", "STILL"), ("Princess bodice", "STILL"),
            ("Side tie", "SIMULATE"), ("Cat shrug", "STILL")])
        result = api.simulate("Normal", max_steps=2)["result"]
        self.assertEqual(result["steps"], 2, result)
        self.assertEqual(result["state"], "step_limit")

    def test_preview_bodice(self):
        ex = self.example
        images = ex["art"].make(self.folder)
        ex["require"](api.use_body(mannequin="female"))
        corset = ex["corset"]()
        corset.particle_distance = .03
        root = ex["drape"](corset, images, "Preview")
        path = self.folder / "corset.glb"
        with patch.object(blender_api, "_checks", wraps=blender_api._checks) as checks:
            ex["export"](root, path)
            self.assertEqual(checks.call_count, 1)
        check_private_paths(path, extra=(self.folder, ROOT))
        data = path.read_bytes()
        gltf = sansar_v3_check.check(data)
        cloth = gltf["extensions"]["SANSAR_cloth"]
        self.assertEqual(cloth["schemaVersion"], 3)
        self.assertEqual(len(gltf["images"]), 3)
        self.assertTrue(cloth["attachments"])

        # Read the actual base color atlas. Only the cat has black fur and green eyes.
        gltf, binary = sansar_glb.read_glb(data)
        pbr = gltf["materials"][0]["pbrMetallicRoughness"]
        texture = gltf["textures"][pbr["baseColorTexture"]["index"]]
        view = gltf["images"][texture["source"]]["bufferView"]
        color = self.folder / "color.png"
        color.write_bytes(sansar_glb.buffer_view_bytes(gltf, binary, view))
        atlas = bpy.data.images.load(str(color))
        pixels = np.empty(len(atlas.pixels), np.float32)
        atlas.pixels.foreach_get(pixels)
        r, g, b = pixels.reshape(-1, 4)[:, :3].T
        self.assertGreater(np.count_nonzero((r < .1) & (g < .1) & (b < .1)), 1000)
        self.assertGreater(np.count_nonzero((g > .7) & (g > r) & (b < .6)), 100)

        graphic = store.load(root).pieces[0].graphics[0]
        del root[graphic_look.IMAGES][graphic.image]
        with self.assertRaisesRegex(RuntimeError, "artwork"):
            ex["export"](root, self.folder / "missing.glb")
