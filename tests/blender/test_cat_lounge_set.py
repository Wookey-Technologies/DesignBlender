# SPDX-License-Identifier: Apache-2.0
import io
import math
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import bpy
from mathutils import Matrix, Vector
import numpy as np
import zstandard

import designblender
from designblender import api
from designblender.blender import api as blender_api, graphic_look, outfit, shape_object, store
from designblender.export import sansar_glb, sansar_v2_check
from docs.agents import sample_bodies


class CatLoungeSetTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        script = Path(__file__).resolve().parents[2] / "examples/cat-lounge-set/build.py"
        with patch.object(sys, "path", sys.path.copy()):
            self.example = runpy.run_path(str(script))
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

    def test_manual_patterns_on_a_four_legged_body(self):
        ex = self.example
        animal, _ = sample_bodies.animal()
        ex["require"](api.use_body(animal))
        for i, (name, count) in enumerate((("trousers", 4), ("shrug", 13))):
            bpy.context.scene.cursor.location = (3 + i, 0, 0)
            ex["apply"](ex[name](placement="cursor"))
            root = ex["current"]()
            self.assertEqual(len(store.load(root).pieces), count)
            self.assertGreater(shape_object.read(shape_object.find(root)).positions[:, 0].min(), 2)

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
            points = mesh.positions[mesh.vertex_piece == mesh.pieces.index(crown.id)]
            self.assertTrue(np.any((points[:, 1] < head.y) & (points[:, 2] > head.z)), name)
        ex["wear_together"](roots)
        bpy.context.scene.designblender.garment = roots[2]
        # Exercise a short stop here. The build also restarts the settled set.
        self.assertEqual(api.simulate("Normal", max_steps=2)["result"]["steps"], 2)
        bpy.context.scene.render.filepath = str(self.folder / "front.png")
        path = self.folder / "cat-lounge-set.blend"
        ex["save_scene"](path)
        raw = path.read_bytes()
        if raw.startswith(b'\x28\xb5\x2f\xfd'):
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True) as stream:
                raw = stream.read()
        self.assertTrue(raw.startswith(b"BLENDER"))
        for private in (Path.home(), self.folder, Path(__file__).resolve().parents[2]):
            self.assertFalse(str(private).encode() in raw, private)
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
        data = path.read_bytes()
        gltf = sansar_v2_check.check(data)
        cloth = gltf["extensions"]["SANSAR_cloth"]
        self.assertEqual(cloth["schemaVersion"], 2)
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
