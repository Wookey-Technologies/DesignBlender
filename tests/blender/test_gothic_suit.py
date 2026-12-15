# SPDX-License-Identifier: Apache-2.0
"""Check the five cuts and start a short drape without waiting for a full fitting."""

from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import bpy
from mathutils import Matrix
import numpy as np

import designblender
from designblender import api, solver
from designblender.blender import (body, fabric_look, fabric_maps, fold_tools, hardware_mesh, outfit,
                                   shape_object, starter_tools, state, store)
from designblender.core import buttons, curves, editing, sewing
from designblender.export import sansar_v2
from designblender.solver.moving import Motion
from docs.agents import sample_bodies

CUTS = ("shirt", "trousers", "waistcoat", "belt", "jacket")
SCRIPT = Path(__file__).resolve().parents[2] / "examples/gothic-suit/build.py"


class GothicSuitTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        with patch.object(sys, "path", sys.path.copy()):
            self.example = runpy.run_path(str(SCRIPT))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_build_keeps_existing_files(self):
        path = self.folder / "05-jacket.glb"
        path.write_bytes(b"original")
        with self.assertRaisesRegex(FileExistsError, "empty"):
            self.example["build"](self.folder)
        self.assertEqual(path.read_bytes(), b"original")

    def test_rotated_half_size_mannequin_keeps_the_whole_arrangement(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        rig = bpy.context.scene.designblender.body.parent

        def centers(name):
            root = ex["apply"](ex[name]())
            shape = shape_object.read(shape_object.find(root))
            return np.array([shape.positions[shape.vertex_piece == i].mean(axis=0)
                             for i in range(len(shape.pieces))])

        original = {name: centers(name) for name in CUTS}
        move = Matrix.Translation((2, 1, .2)) @ Matrix.Rotation(math.pi/2, 4, 'Z') @ Matrix.Scale(.5, 4)
        rig.matrix_world = move @ rig.matrix_world
        bpy.context.view_layer.update()
        self.assertEqual(ex["facing"](), "+X")
        for name, points in original.items():
            with self.subTest(cut=name):
                expected = points @ np.asarray(move.to_3x3()).T + move.translation
                np.testing.assert_allclose(centers(name), expected, atol=.005)
                root = ex["current"]()
                state.selection.clear()
                state.selection.update(p.id for p in store.load(root).pieces)
                self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
                shape = shape_object.read(shape_object.find(root))
                self.assertLess(np.linalg.norm(shape.positions - move.translation, axis=1).max(), 1.)

    def test_manual_cuts_keep_the_waist_at_the_cursor_on_a_small_animal(self):
        ex = self.example
        animal, _ = sample_bodies.animal()
        animal.scale = (.25,) * 3
        animal.rotation_euler.z = .58
        ex["require"](api.use_body(animal))
        scene = bpy.context.scene
        scene.cursor.location = (1, 2, .6)
        scene.cursor.rotation_euler = (.6, .3, .8)
        scale = starter_tools._body_scale(bpy.context)
        meshes = ex["silver"].make()
        for name in CUTS:
            with self.subTest(cut=name):
                root = ex["apply"](ex[name](placement="cursor"))
                ex["fittings"](root, meshes)
                self.assertEqual(scene.designblender.body, animal)
                g = store.load(root)
                shape = shape_object.read(shape_object.find(root))
                self.assertEqual(len(shape.pieces), len(g.pieces))
                local = (shape.positions - scene.cursor.location) @ np.array(scene.cursor.matrix.to_3x3())
                self.assertLess(abs(local[:, :2]).max(), .65 * scale)
                self.assertLess(abs(local[:, 2]).max(), 1.1 * scale)
                if name == "belt":
                    self.assertAlmostEqual(np.ptp(local[:, 2]), .061 * scale, places=5)
                    self.assertAlmostEqual(g.pieces[0].hardware[0].scale[0], scale, places=5)

    def test_reopened_pockets_and_lapels_reset_and_sew(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        for name in ("trousers", "waistcoat", "jacket"):
            root = ex["apply"](ex[name]())
            if name == "jacket":
                ex["support"](root)
        path = self.folder / "reset.blend"
        ex["save_scene"](path)
        bpy.ops.wm.open_mainfile(filepath=str(path))
        scene = bpy.context.scene
        for root in store.roots(scene):
            with self.subTest(garment=root.name):
                scene.designblender.garment = root
                for other in store.roots(scene):
                    if root != other:
                        outfit.choose(root, other, 'IGNORE')
                g = state.garment(bpy.context)
                folds = {s.id: s.fold.angle for s in g.seams if s.fold.angle > 2}
                if g.name != "Straight trousers":
                    self.assertEqual(len(folds), 2)
                    self.assertTrue(folds.keys() <= set(fold_tools.folded(root)))
                state.selection.clear()
                state.selection.update(p.id for p in g.pieces)
                self.assertEqual(bpy.ops.designblender.reset_placement(), {'FINISHED'})
                self.assertEqual({s.id: s.fold.angle for s in store.load(root).seams if s.id in folds}, folds)
                self.assertNotIn('cloth_crossing', [p['code'] for p in api.check()['problems']])
                reply = api.simulate("Normal", max_steps=2)
                self.assertEqual(reply["result"]["steps"], 2, reply)

    def test_coat_supports_follow_the_body_and_export_as_body_attachments(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        root = ex["apply"](ex["jacket"]())
        ex["support"](root)
        g = store.load(root)
        mesh, xyz, _ = shape_object.starting_shape(root, g)
        data, _ = solver.cloth_input(g, mesh, xyz, np.asarray(root.matrix_world), draped=True)
        skin = body.read(bpy.context, bpy.context.scene.designblender.body)
        motion = Motion(data, [skin], .003)
        change = np.array((.1, 0., 0.))
        moved = replace(skin, positions=skin.positions + change)
        _, _, before, _ = motion.targets([skin], np.eye(4))
        _, _, after, _ = motion.targets([moved], np.eye(4))
        self.assertGreater(len(before), 0)
        np.testing.assert_allclose(after, before + change, atol=1e-7)
        exported = sansar_v2.prepare(g, mesh, xyz)
        self.assertEqual([a["kind"] for a in exported.extension["attachments"]], ["body"] * 10)

    def test_frogs_clear_a_roll_in_the_front_after_fitting(self):
        ex = self.example
        root = ex["apply"](ex["jacket"](placement="cursor"))
        ex["fittings"](root, ex["silver"].make())
        g = store.load(root)
        mesh, xyz, _ = shape_object.starting_shape(root, g)
        # Roll the front at the lapel, tapering the bend below the top loop.
        own = mesh.vertex_piece == mesh.pieces.index(g.pieces[0].id)
        x, y = mesh.rest[own].T
        roll = .7 * np.maximum(-.021 - x, 0) * np.clip((y + .05) / .04, 0, 1)
        xyz[own] = np.column_stack((x + 2, y, roll))
        shape_object.show(root, mesh, xyz)
        with self.assertRaisesRegex(RuntimeError, "frog"):
            ex["check_frogs"](root)
        ex["support"](root)
        ex["check_frogs"](root)

    def test_tall_stand_flares_above_two_wide_revers(self):
        g = self.example["jacket"](placement="cursor")
        stand = next(p for p in g.pieces if p.name == "High stand")
        base, rise, top, _ = [curves.length(editing.edge_curve(stand, e)) for e in stand.outline]
        self.assertGreater(rise, .14)
        self.assertGreater(top, 1.4 * base)
        for name in ("Left Revers", "Right Revers"):
            flap = next(p for p in g.pieces if p.name == name)
            roll = editing.edge_curve(flap, flap.outline[0])
            self.assertTrue(curves.is_line(roll))
            tip = flap.points[flap.outline[2].start]
            self.assertGreater(curves.nearest(roll, tip)[2], .10)

    def test_cutaway_gathers_only_above_the_hip_and_keeps_the_frogs_at_the_edge(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        root = ex["apply"](ex["jacket"]())
        ex["fittings"](root, ex["silver"].make())
        ex["support"](root)
        g = store.load(root)
        left, right, back = g.pieces[:3]
        # The back reaches well below the belt in the sample cut.
        self.assertGreater(np.ptp(list(back.points.values()), axis=0)[1], .73)
        bound = {s.edge for trim in g.trims if trim.kind == "binding" for s in trim.spans}
        for front in (left, right):
            skirt, waist = front.outline[1:3]
            for edge in (skirt, waist):
                seam, = [s for s in g.seams if s.a[0].edge == edge.id]
                self.assertEqual(g.edge_owners()[seam.b[0].edge][0].id, back.id)
                length = sewing.side_length(g, seam.b)
                ease = sewing.side_length(g, seam.a) - length
                if edge == waist:
                    self.assertTrue(.04 < ease / length < .05)
                    self.assertIsNotNone(edge.pucker)
                else:
                    self.assertAlmostEqual(ease, 0, places=5)
            opening, sweep = front.outline[-2:]
            self.assertTrue({opening.id, sweep.id} <= bound)
            turn = editing.edge_curve(front, sweep)
            self.assertFalse(curves.is_line(turn))
            self.assertGreater(abs(turn[-1, 0] - turn[0, 0]), .10)
            edge = editing.edge_curve(front, opening)
            row = [h for h in front.hardware if h.name == "Frog"]
            self.assertEqual(len(row), 8)
            for h in row:
                # Allow space for the rosette and the leather binding.
                t, _, inset = curves.nearest(edge, h.position)
                self.assertTrue(0 < t < 1)
                self.assertTrue(.029 < inset < .04)

    def test_cuts_fasteners_and_wear_order(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        self.assertEqual(ex["facing"](), "-Y")
        meshes = ex["silver"].make()
        images = ex["weave"].make(self.folder)
        roots, documents = [], []
        counts = Counter()
        for name in ("shirt", "trousers", "waistcoat", "belt", "jacket"):
            root = ex["apply"](ex[name]())
            roots.append(root)
            ex["wear_together"](roots, outfit)
            ex["fittings"](root, meshes)
            ex["decorate"](root, images)
            if name == "jacket":
                ex["support"](root)
            g = store.load(root)
            documents.append(g)
            for p in g.pieces:
                for item in p.hardware:
                    if item.name == "Drop":
                        self.assertEqual(item.weight, 0)
                    else:
                        self.assertGreater(item.weight, 0)
                    self.assertEqual(hardware_mesh.mesh_for(root, item), meshes[item.name])
                    counts[item.name] += 1
            for f in g.fabrics:
                mat = fabric_look.material(root, f.id)
                self.assertIsNotNone(fabric_maps.image(mat, 'normal'))
            if name == "shirt":
                reply = api.simulate("Normal", max_steps=2)
                self.assertEqual(reply["result"]["state"], "step_limit", reply)
                self.assertEqual(reply["result"]["steps"], 2)

        shirt, trousers, vest, belt, coat = documents
        # A separate pocket layer would split the saved contact group.
        for layer, g in enumerate(documents):
            self.assertEqual({p.layer for p in g.pieces}, {layer})
        self.assertTrue(buttons.fastened_pairs(shirt))
        self.assertEqual(len(buttons.fastened_pairs(vest)), 12)
        self.assertEqual(sum(p.name.endswith("Pocket") for p in trousers.pieces), 2)
        self.assertEqual(counts["Drop"], 1)
        self.assertGreater(counts["Links"], 12)
        self.assertTrue(belt.attachments)
        self.assertEqual(sum(len(p.pins) for p in coat.pieces), 10)
        self.assertGreaterEqual(sum(s.fold.angle > 0 for s in coat.seams), 3)
        self.assertTrue(any(t.kind == "binding" for t in coat.trims))
        self.assertEqual((counts["Frog"], counts["Clasp"], counts["Epaulette"]), (16, 6, 2))
        self.assertEqual((counts["Brooch"], counts["Cartouche"], counts["Button"]), (1, 1, 12))
        for root in roots:
            self.assertEqual(list(outfit.choices(bpy.context.scene, root)),
                             [(o, "SIMULATE" if o == root else "STILL") for o in roots])
