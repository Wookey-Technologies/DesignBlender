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
from designblender.blender import (body, drape_record, fabric_look, fabric_maps, fold_tools, hardware_mesh, outfit,
                                   sansar_export, sansar_meshes, sansar_textures, shape_object, starter_tools, state, store)
from designblender.core import buttons, checks, curves, editing, hardware, polylines, sewing
from designblender.export import sansar_glb, sansar_v3, sansar_v3_check
from designblender.solver.moving import Motion
from blender.test_finished_mesh import flat_panels
from docs.agents import sample_bodies
from sansar_file import Cloth, client_pose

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

    def test_apply_refuses_another_garment_and_keeps_both_documents(self):
        ex = self.example
        shirt = ex["apply"](ex["shirt"](placement="cursor"))
        belt = ex["belt"](placement="cursor")
        before = [r[store.PROPERTY] for r in (shirt, belt.root)]
        scene = bpy.context.scene
        scene.designblender.garment = shirt
        with self.assertRaisesRegex(ValueError, "garment"):
            ex["apply"](belt)
        self.assertEqual(before, [r[store.PROPERTY] for r in (shirt, belt.root)])
        scene.designblender.garment = belt.root
        self.assertEqual(ex["apply"](belt), belt.root)
        self.assertEqual(shirt[store.PROPERTY], before[0])
        self.assertEqual(len(store.load(belt.root).pieces), 4)

    def test_turning_the_animal_and_cursor_does_not_resize_any_pattern(self):
        ex = self.example
        animal, _ = sample_bodies.animal()
        animal.scale = (.65,) * 3
        ex["require"](api.use_body(animal))
        scene = bpy.context.scene
        sizes = {}
        for angle in (0., math.pi/4, math.pi/2):
            animal.rotation_euler.z = scene.cursor.rotation_euler.z = angle
            bpy.context.view_layer.update()
            for name in CUTS:
                with self.subTest(angle=angle, cut=name):
                    g = ex[name](placement="cursor").garment
                    extents = [np.ptp(list(p.points.values()), axis=0) for p in g.pieces]
                    np.testing.assert_allclose(extents, sizes.setdefault(name, extents), atol=1e-6)

    def test_sleeves_and_cuffs_follow_articulated_shoulders(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        target = bpy.context.scene.designblender.body
        for side, sign in (("L", -1), ("R", 1)):
            bone = target.parent.pose.bones[side + "_shoulder"]
            pivot = Matrix.Translation(bone.head)
            bone.matrix = pivot @ Matrix.Rotation(sign * math.radians(25), 4, 'Y') @ pivot.inverted() @ bone.matrix
        bpy.context.view_layer.update()
        root = ex["apply"](ex["jacket"]())
        skin = body.read(bpy.context, target)
        mesh = shape_object.read(shape_object.find(root))
        self.assertEqual(checks.check_surface_crossings(mesh.positions, mesh.triangles,
                                                        skin.positions, skin.triangles).count, 0)
        self.assertEqual(checks.check_body_penetration(skin.positions, skin.triangles, mesh.positions).count, 0)
        for p in store.load(root).pieces:
            if p.name.endswith("Cuff"):
                cuff = mesh.positions[mesh.vertex_piece == mesh.pieces.index(p.id)]
                nearest = np.linalg.norm(skin.positions - cuff.mean(axis=0), axis=1).min()
                self.assertLess(nearest, .06)

    def test_tenth_scale_cuts_can_start_normal_simulation(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        scene = bpy.context.scene
        scene.designblender.body.parent.scale *= .1
        bpy.context.view_layer.update()
        for name in CUTS:
            with self.subTest(cut=name):
                root = ex["apply"](ex[name]())
                for other in store.roots(scene):
                    if other != root:
                        outfit.choose(root, other, 'IGNORE')
                reply = api.simulate("Normal", max_steps=2)
                self.assertEqual(reply["result"]["steps"], 2, reply)

    def test_open_waistcoat_leaves_only_the_slits_and_thread_on_the_left(self):
        ex = self.example
        root = ex["apply"](ex["waistcoat"](placement="cursor"))
        ex["fittings"](root, ex["silver"].make())
        g = store.load(root)
        left, right = g.pieces[:2]
        buttons.unfasten(g, [b.id for b in right.buttons])
        store.save(root, g)
        self.assertFalse(buttons.fastened_pairs(g))
        self.assertFalse(left.hardware)
        self.assertEqual([part.position for part in right.hardware], [b.position for b in right.buttons])
        bpy.ops.designblender.sansar_parts(group='GARMENT', mode='BAKED')
        looks, _, _ = sansar_textures.read(root, g, [left.id, right.id])
        (_, holes), = looks[0].details
        self.assertEqual(holes[:, 4].max(), 0.)
        _, buttons_on_right = looks[1].details[-1]
        self.assertGreater(buttons_on_right[:, 4].max(), .9)

    def test_castings_fit_the_panels_that_receive_the_bake(self):
        ex = self.example
        parts = ex["silver"].make()
        found = set()
        for name in ("shirt", "trousers", "belt"):
            root = ex["apply"](ex[name](placement="cursor"))
            ex["fittings"](root, parts)
            for p, item in hardware_mesh.items(store.load(root)):
                found.add(item.name)
                mesh = hardware_mesh.mesh_for(root, item)
                xy = np.array([v.co[:2] for v in mesh.vertices]) @ hardware_mesh.pattern_matrix(item)
                outline = [curves.flatten(editing.edge_curve(p, e), .00001) for e in p.outline]
                boundary = np.concatenate([path[:-1] for path in outline] + [outline[-1][-1:]])
                self.assertTrue(polylines.contains(boundary, xy + item.position).all(), (p.name, item.name))
        self.assertTrue({"Brooch", "Drop", "Cartouche", "Links"} <= found)

    def test_turned_cuffs_carry_all_three_clasps_on_the_outside(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        root = ex["apply"](ex["jacket"]())
        ex["fittings"](root, ex["silver"].make())
        shape = shape_object.read(shape_object.find(root))
        cuffs = [p for p in store.load(root).pieces if p.name.endswith("Cuff")]
        self.assertEqual(len(cuffs), 2)
        for cuff in cuffs:
            line, = cuff.lines
            self.assertIn(line.id, fold_tools.folded(root))
            self.assertGreater(line.fold.angle, math.radians(160))
            fold = editing.edge_curve(cuff, line.edges[0])[0, 1]
            own = shape.vertex_piece == shape.pieces.index(cuff.id)
            y, xyz = shape.rest[own, 1], shape.positions[own]
            self.assertGreater(fold - y.min(), .08)
            self.assertEqual(len(cuff.hardware), 3)
            self.assertTrue(all(h.position[1] < fold and h.side == "back" for h in cuff.hardware))
            top = xyz[np.isclose(y, y.max())].mean(axis=0)
            hem = xyz[np.isclose(y, y.min())].mean(axis=0)
            self.assertLess(np.linalg.norm(top - hem), .035)

    def test_fitted_clasps_leave_the_bound_cuff_edge_free_to_roll(self):
        ex = self.example
        root = ex["apply"](ex["jacket"](placement="cursor"))
        ex["fittings"](root, ex["silver"].make())
        ex["support"](root)
        cuffs = [p for p in store.load(root).pieces if p.name.endswith("Cuff")]
        self.assertEqual(len(cuffs), 2)
        for cuff in cuffs:
            fold = editing.edge_curve(cuff, cuff.lines[0].edges[0])[0, 1]
            # The last two rows of cloth can turn over the baked metal.
            edge = min(y for x, y in cuff.points.values()) + 2 * cuff.particle_distance
            self.assertEqual(len(cuff.hardware), 3)
            for item in sorted(cuff.hardware, key=lambda h: h.position[1]):
                mesh = hardware_mesh.mesh_for(root, item)
                xy = np.array([v.co[:2] for v in mesh.vertices]) @ hardware_mesh.pattern_matrix(item)
                y = xy[:, 1] + item.position[1]
                self.assertGreater(y.min(), edge)
                self.assertLess(y.max(), fold)
                edge = y.max()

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
                    self.assertLess(abs(local[:, 2].min() + local[:, 2].max()), .002 * scale)
                    ex["check_belt"](root)
                    self.assertAlmostEqual(g.pieces[0].hardware[0].scale[0], scale, places=5)

    def test_reset_keeps_four_inner_layers_and_reopens_both_cuff_folds(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        # Stand in for the four settled layers with light, nested waistbands.
        # The example's restart also runs on the five fully draped garments.
        roots = []
        for i in range(4):
            cut = ex["belt"]()
            guide = cut.garment.guides[0]
            guide.location = (0., .01, 1.15)
            guide.start_radius = guide.end_radius = .151 + .005 * i
            roots.append(ex["apply"](cut))
        coat = ex["apply"](ex["jacket"]())
        ex["support"](coat)
        ex["wear_together"]([*roots, coat], outfit)
        path = self.folder / "layers.blend"
        ex["save_scene"](path)
        bpy.ops.wm.open_mainfile(filepath=str(path))
        scene = bpy.context.scene
        coat = ex["current"]()
        worn = list(outfit.choices(scene, coat))
        self.assertEqual([mode for _, mode in worn], ["STILL"] * 4 + ["SIMULATE"])
        ex["reset_layer"]()
        self.assertEqual(list(outfit.choices(scene, coat)), worn)
        g = store.load(coat)
        for cuff in (p for p in g.pieces if p.name.endswith("Cuff")):
            self.assertGreater(cuff.lines[0].fold.angle, math.radians(160))
        self.assertEqual({p["code"] for p in api.check()["problems"]}, {"open_seam"})
        reply = api.simulate("Normal", max_steps=2)
        self.assertEqual(reply["result"]["steps"], 2, reply)

    def test_belt_support_and_buckle_anchor_span_the_height(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        root = ex["apply"](ex["belt"]())
        ex["fittings"](root, ex["silver"].make())
        g = store.load(root)
        mesh, xyz, _ = shape_object.starting_shape(root, g)
        w = sansar_v3.prepare(g, mesh, xyz)
        band, = w.extension["attachments"]
        self.assertEqual((band["kind"], band["region"]), ("body", "waist"))
        weights = np.zeros(len(w.positions))
        weights[w.lists[band["particles"]][0]] = w.lists[band["weights"]][0]
        self.assertTrue((weights > 0).all())
        edges = np.isclose(abs(w.corner_rest[:, :, 1]), .0305)
        np.testing.assert_allclose(weights[w.triangles[edges]], 1, atol=1e-6)
        parts, _ = sansar_meshes.collect(root, g, mesh, w, [])
        buckle, *eyelets = [anchor["particles"] for _, _, anchor, *_ in parts]
        self.assertEqual(list(map(len, eyelets)), [3, 3, 3])
        self.assertEqual(len(buckle), 16)
        chart = np.full((len(w.positions), 2), np.nan)
        front = w.triangle_piece == 0
        chart[w.triangles[front]] = w.corner_rest[front]
        width, height = np.ptp(chart[buckle], axis=0)
        self.assertGreater(width, .05)
        self.assertAlmostEqual(height, .061, places=5)

    def test_belt_check_detects_a_fold_below_the_middle_eyelet(self):
        ex = self.example
        root = ex["apply"](ex["belt"](placement="cursor"))
        ex["fittings"](root, ex["silver"].make())
        g = store.load(root)
        mesh, xyz, _ = shape_object.starting_shape(root, g)
        eyelet = g.pieces[0].hardware[2]
        x, y = mesh.rest.T
        # Double one row back up under the ring, keeping both rims in place.
        row = (mesh.vertex_piece == 0) & (abs(x - eyelet.position[0]) < .015) & (abs(y + .016) < .005)
        xyz[row, 2] += .019
        shape_object.show(root, mesh, xyz)
        with self.assertRaisesRegex(RuntimeError, "fold at Eyelet"):
            ex["check_belt"](root)

    def test_settled_buckle_stays_with_the_band_when_one_corner_folds(self):
        ex = self.example
        ex["require"](api.use_body(mannequin="male"))
        root = ex["apply"](ex["belt"]())
        ex["fittings"](root, ex["silver"].make())
        # Settle just the belt here. The sample build checks it over all three inner layers.
        ex["require"](api.simulate("Normal", max_steps=700))
        ex["check_belt"](root)
        path = self.folder / "belt.glb"
        sansar_export.export(bpy.context, root, str(path), texture_size=1024, facing="+Y")
        cloth = Cloth(path.read_bytes())
        buckle, *rings = cloth.extension["parts"]
        initial = cloth.positions[:, [0, 2, 1]] * (1, 1, -1)  # glTF Y up
        for ring in rings:
            node = sansar_v3_check._transform(cloth.doc["nodes"][ring["node"]], "Eyelet")
            self.assertLess(abs(node[1, 1]), .5 * np.linalg.norm(node[:3, 1]))

        # Fit the entire band under the buckle independently of the anchor.
        chart = np.full((len(initial), 2), np.nan)
        front = cloth.triangle_piece == 0
        chart[cloth.triangles[front]] = cloth.corner_rest[front]
        under = abs(chart[:, 0]) <= .043
        design = np.column_stack((chart[under], np.ones(under.sum())))
        anchor = buckle["anchor"]
        bind = sansar_v3_check._transform(cloth.doc["nodes"][buckle["node"]], "Cartouche")
        for turn in range(4):
            moved = initial.copy()
            if turn:
                i, a, b = np.roll(anchor["particles"][:3], turn)
                rotation = Matrix.Rotation(math.radians(89), 3, moved[b] - moved[a])
                moved[i] = moved[a] + np.asarray(rotation) @ (moved[i] - moved[a])
            pose = client_pose(anchor, initial, bind, moved)
            u, v, _ = np.linalg.lstsq(design, moved[under], rcond=None)[0]
            normal = np.cross(u, v)
            self.assertGreater(normal @ pose[:3, 1] / np.linalg.norm(normal), math.cos(math.radians(10)))

    def test_belt_edging_stops_before_the_coat_and_detects_a_crossing(self):
        ex = self.example
        belt = ex["apply"](ex["belt"](placement="cursor"))
        g = store.load(belt)
        trim, = g.trims
        self.assertEqual({s.edge for s in trim.spans}, {g.pieces[0].outline[i].id for i in (0, 2)})
        for span in trim.spans:
            self.assertGreaterEqual(min(span.start, span.end), .25)
            self.assertLessEqual(max(span.start, span.end), .75)
        coat = ex["apply"](ex["jacket"](placement="cursor"))
        mesh, xyz, _ = shape_object.starting_shape(coat, store.load(coat))
        xyz += (0, 0, 2)
        shape_object.show(coat, mesh, xyz)
        ex["check_frogs"](coat, belt)
        # Place a triangle across the center of the piping.
        band = shape_object.read(shape_object.find(belt))
        edge = band.positions[(band.vertex_piece == 0) & np.isclose(band.rest[:, 1], .0305)]
        xyz[mesh.triangles[0]] = edge.mean(axis=0) + np.array([(0, -.06, -.05), (0, .06, -.05), (0, 0, .05)])
        shape_object.show(coat, mesh, xyz)
        with self.assertRaisesRegex(RuntimeError, "belt piping"):
            ex["check_frogs"](coat, belt)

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
        exported = sansar_v3.prepare(g, mesh, xyz)
        self.assertEqual([a["kind"] for a in exported.extension["attachments"]], ["body"] * 8)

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

    def test_frogs_allow_for_different_bends_on_the_two_fronts(self):
        ex = self.example
        root = ex["apply"](ex["jacket"](placement="cursor"))
        ex["fittings"](root, ex["silver"].make())
        ex["support"](root)
        ex["cast_frogs"](root)
        g = store.load(root)
        mesh, xyz, _ = shape_object.starting_shape(root, g)
        # Lift the edge under the fourth frog on the left and lower down on the right.
        for front, offset, height in zip(g.pieces[:2], (2, -2), (-.098, -.145)):
            own = mesh.vertex_piece == mesh.pieces.index(front.id)
            x, y = mesh.rest[own].T
            bend = .65 * np.maximum(abs(x) - .051, 0) * np.clip(1 - abs(y - height) / .04, 0, 1)
            xyz[own] = np.column_stack((x + offset, y, bend))
        shape_object.show(root, mesh, xyz)
        with self.assertRaisesRegex(RuntimeError, "frog.*Left Front"):
            ex["check_frogs"](root)
        document = root[store.PROPERTY]
        footprints = hardware_mesh.footprints(root, g)
        ex["fit_frogs"](root)
        ex["check_frogs"](root)
        self.assertEqual(root[store.PROPERTY], document)
        for key, xy in hardware_mesh.footprints(root, g).items():
            np.testing.assert_array_equal(xy, footprints[key])
        left, right = [[h for h in p.hardware if h.name == "Frog"] for p in g.pieces[:2]]
        self.assertEqual([h.mesh for h in left], [h.mesh for h in right])
        self.assertEqual(len({h.mesh for h in left}), 8)
        flat = hardware_mesh.mesh_for(root, left[0])
        self.assertLess(min(v.co.z for v in flat.vertices), .002)
        # Even with a millimeter taken off, neither front should touch a clasp.
        for h in left:
            hardware.set_part(g, h.id, lift=h.lift - .001)
        store.save(root, g)
        ex["check_frogs"](root)

    def fitted_coat(self):
        ex = self.example
        root = ex["apply"](ex["jacket"](placement="cursor"))
        ex["fittings"](root, ex["silver"].make())
        ex["support"](root)
        ex["cast_frogs"](root)
        return root

    def pose_fronts(self, root, angle, cuff=None):
        # Isolate the fronts. Turn the left edge about a fold 50 mm from
        # the pattern origin, keeping the right front flat.
        g = store.load(root)
        mesh, xyz, _ = shape_object.starting_shape(root, g)
        xyz[:, 2] += 3
        for piece, offset in zip(g.pieces[:2], (2, -2)):
            own = mesh.vertex_piece == mesh.pieces.index(piece.id)
            x, y = mesh.rest[own].T
            width = np.maximum(-x - .050, 0) if offset > 0 else np.zeros_like(x)
            turn = math.radians(angle)
            xyz[own] = np.column_stack((x + offset + width * (1 - math.cos(turn)), y, width * math.sin(turn)))
        if cuff is not None:
            piece = next(p for p in g.pieces if p.name == "Right Cuff")
            own = mesh.vertex_piece == mesh.pieces.index(piece.id)
            xy = mesh.rest[own]
            xyz[own, :2] = xy - xy.mean(axis=0) + (-1.95, -.10)
            xyz[own, 2] = cuff
        shape_object.show(root, mesh, xyz)

    def test_frogs_clear_the_cloth_edge_between_braid_vertices(self):
        ex = self.example
        root = self.fitted_coat()
        # Just one degree moves the edge between the vertex rays at frog four.
        for angle in (71, 72):
            with self.subTest(angle=angle):
                self.pose_fronts(root, angle)
                ex["fit_frogs"](root)
                ex["check_frogs"](root)
                right = store.load(root).pieces[1]
                fourth = [h for h in right.hardware if h.name == "Frog"][3]
                obj = next(o for o in hardware_mesh.instances(root) if o[hardware_mesh.MARK] == fourth.id)
                gap = min(abs((obj.matrix_world @ v.co).z) for v in obj.data.vertices)
                self.assertLess(gap, .005)

    def test_nearby_cuff_does_not_lift_the_frogs_but_a_crossing_names_the_cuff(self):
        ex = self.example
        root = self.fitted_coat()
        self.pose_fronts(root, 0, cuff=.025)
        ex["fit_frogs"](root)
        for _, h in hardware_mesh.items(store.load(root)):
            if h.name == "Frog":
                mesh = hardware_mesh.mesh_for(root, h)
                self.assertLess(max(v.co.z for v in mesh.vertices), .012)
        self.pose_fronts(root, 0, cuff=.005)
        with self.assertRaisesRegex(RuntimeError, "frog.*Right Front.*Right Cuff"):
            ex["fit_frogs"](root)

    def test_refit_follows_a_new_roll_and_lets_the_braid_down_again(self):
        ex = self.example
        root = self.fitted_coat()
        self.pose_fronts(root, 0)
        ex["fit_frogs"](root)
        frog = next(h for h in store.load(root).pieces[0].hardware if h.name == "Frog")
        mesh = hardware_mesh.mesh_for(root, frog)
        flat = [v.co[:] for v in mesh.vertices]
        self.pose_fronts(root, 72)
        with self.assertRaisesRegex(RuntimeError, "frog"):
            ex["check_frogs"](root)
        ex["fit_frogs"](root)
        ex["check_frogs"](root)
        self.pose_fronts(root, 0)
        ex["fit_frogs"](root)
        self.assertEqual([v.co[:] for v in mesh.vertices], flat)

    def test_build_preserves_the_settled_key_and_checks_frogs_after_restart(self):
        ex = self.example
        # Stand in for the long drapes with a known roll and the same saved
        # key export checks. Run the actual build, save and restart sequence.
        def simulate(quality, **options):
            root = ex["current"]()
            g = store.load(root)
            if root.name == "Cutaway coat" and g.pieces[0].pins:
                if "max_steps" in options:
                    obj = shape_object.find(root)
                    self.assertEqual(obj.data[drape_record.CLOTH_KEY],
                                     drape_record.cloth_key(root[store.PROPERTY], shape_object.read(obj)))
                    self.assertEqual(len({h.mesh for _, h in hardware_mesh.items(g) if h.name == "Frog"}), 8)
                    ex["check_frogs"](root)
                    # The cloth checks alone miss this obstruction after resume.
                    self.pose_fronts(root, 0, cuff=.005)
                else:
                    self.pose_fronts(root, 72)
                    obj = shape_object.find(root)
                    obj.data[drape_record.CLOTH_KEY] = drape_record.cloth_key(root[store.PROPERTY], shape_object.read(obj))
            return dict(ok=True, warnings=[], result=dict(steps=2, state="step_limit" if "max_steps" in options else "settled"))

        self.enterContext(patch.object(api, "simulate", simulate))
        self.enterContext(patch.object(api, "check", return_value=dict(ok=True, warnings=[], result={})))
        self.enterContext(patch.object(api, "export_sansar", return_value=dict(ok=True, warnings=[], result=dict(particles=1))))
        self.enterContext(patch.object(ex["weave"], "make", return_value={}))
        self.enterContext(patch.dict(ex["build"].__globals__, decorate=lambda *args: None, studio=lambda folder: None))
        with self.assertRaisesRegex(RuntimeError, "frog.*Right Cuff"):
            ex["build"](self.folder)

    def test_turned_up_collar_stands_on_a_shallow_neck_edge(self):
        g = self.example["jacket"](placement="cursor").garment
        collar = next(p for p in g.pieces if p.name == "Turned-up collar")
        self.assertIsNotNone(collar.symmetry)
        self.assertEqual(collar.fabric, g.default_fabric)
        self.assertEqual((collar.interfacing.stretch, collar.interfacing.bending), (2, 24))
        self.assertEqual((collar.grain, collar.pressure), (0, 0))
        self.assertFalse(collar.pins)
        self.assertFalse(collar.tack_points)
        guide = next(item for item in g.guides if item.id == collar.placement.guide)
        self.assertEqual(guide.start_radius, guide.end_radius)
        edges = [editing.edge_curve(collar, e) for e in collar.outline]
        center, rim = edges[2][0], edges[7][0]
        self.assertAlmostEqual(rim[1] - center[1], .074 / math.cos(math.radians(6)))
        self.assertAlmostEqual(center[1] - edges[3][0, 1], .0052, places=6)
        self.assertTrue(curves.is_line(edges[3]))
        np.testing.assert_allclose(curves.tangent(edges[2], 1.), curves.tangent(edges[3], 0.))
        self.assertAlmostEqual(np.linalg.norm(edges[6][0] - edges[3][0]), .066)
        self.assertAlmostEqual(curves.length(edges[4]), math.hypot(.010, .038))
        self.assertAlmostEqual(edges[5][0, 0] - edges[9][0, 0], .4762, places=4)

    def test_collar_matches_four_neck_spans_and_leaves_the_roll_free(self):
        g = self.example["jacket"](placement="cursor").garment
        left, right, back = g.pieces[:3]
        collar = next(p for p in g.pieces if p.name == "Turned-up collar")
        ids = [e.id for e in collar.outline]
        seam, = [s for s in g.seams if any(span.edge in ids for span in s.a + s.b)]
        self.assertEqual(seam.fold.angle, 0)
        self.assertEqual([s.edge for s in seam.a], ids[:4])
        self.assertEqual([(s.start, s.end) for s in seam.a], [(0, 1)] * 4)
        self.assertEqual([s.edge for s in seam.b], [left.outline[5].id, back.outline[6].id,
                                                     back.outline[5].id, right.outline[5].id])
        self.assertEqual([(s.start, s.end) for s in seam.b], [(1, 0)] * 3 + [(0, 1)])
        for a, b in zip(seam.a, seam.b, strict=True):
            self.assertAlmostEqual(sewing.side_length(g, [a]), sewing.side_length(g, [b]))
        self.assertAlmostEqual(sewing.side_length(g, seam.a), .450642, places=6)
        binding, = [t for t in g.trims if t.spans[0].edge in ids]
        self.assertEqual((binding.kind, binding.width), ("binding", .006))
        self.assertEqual([s.edge for s in binding.spans], ids[4:])
        row, = [r for r in g.stitches if r.spans[0].edge in ids]
        self.assertEqual(row.offset, .009)
        self.assertEqual([s.edge for s in row.spans], ids[4:])

        def marks(piece, index, reverse=False):
            edge = piece.outline[index]
            length = curves.length(editing.edge_curve(piece, edge))
            return sorted(length * (1 - n.position if reverse else n.position)
                          for n in piece.notches if n.edge == edge.id)

        shoulder = sewing.side_length(g, seam.b[1:2])
        for piece, i in ((collar, 1), (back, 5)):
            np.testing.assert_allclose(marks(piece, i, True), [.005, shoulder])
            np.testing.assert_allclose(marks(piece, i + 1), [.005, shoulder])
        for front, name, i in ((left, "Left Revers", 0), (right, "Right Revers", 3)):
            flap = next(p for p in g.pieces if p.name == name)
            np.testing.assert_allclose(marks(collar, i, front is right), [.020])
            np.testing.assert_allclose(marks(front, 5, True), [.020])
            np.testing.assert_allclose(marks(front, 6), [.025])
            np.testing.assert_allclose(marks(flap, 0), [.025])
            join, = [s for s in g.seams if s.a[0].edge == front.outline[6].id]
            self.assertEqual(join.b[0].edge, flap.outline[0].id)
            self.assertEqual((join.fold.angle, join.fold.direction), (math.radians(155), "valley"))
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

    def test_light_chain_exports_textured_links_with_open_centers(self):
        garment, root, _ = flat_panels()
        mesh = self.example["silver"].make()["Links"]
        key = hardware_mesh.link_mesh(root, garment, mesh)
        hardware.add(garment, garment.pieces[0].id, key, (.1, .1), "Links")
        store.save(root, garment)
        path = self.folder / "chain.glb"
        sansar_export.export(bpy.context, root, str(path), texture_size=1024)
        access = sansar_v3_check.read_checked(path.read_bytes())
        doc = access.doc
        node, = [n for n in doc["nodes"] if n["name"] == "Links"]
        prim, = doc["meshes"][node["mesh"]]["primitives"]
        self.assertEqual(len(access.read(prim["indices"])), 6*3)
        uv = access.read(prim["attributes"]["TEXCOORD_0"])
        mat = doc["materials"][prim["material"]]
        self.assertEqual(mat["alphaMode"], "MASK")
        self.assertIn("normalTexture", mat)
        color = mat["pbrMetallicRoughness"]["baseColorTexture"]
        image = doc["images"][doc["textures"][color["index"]]["source"]]
        png = self.folder / "links.png"
        png.write_bytes(sansar_glb.buffer_view_bytes(doc, access.binary, image["bufferView"]))
        texture = bpy.data.images.load(str(png))
        self.addCleanup(bpy.data.images.remove, texture)
        width, height = texture.size
        pixels = np.empty((height, width, 4), np.float32)
        texture.pixels.foreach_get(pixels.ravel())
        # All three quads use the same link on the silver texture.
        uv[:, 1] = 1 - uv[:, 1]
        x, y = (uv * (width, height)).astype(int).T
        alpha = pixels[y.min():y.max(), x.min():x.max(), 3]
        self.assertLess(alpha[len(alpha)//2, alpha.shape[1]//2], .5)
        self.assertGreater(alpha.max(), .5)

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
                self.assertFalse(any(p.pins for p in store.load(root).pieces))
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
        self.assertEqual({p.name: len(p.pins) for p in coat.pieces if p.pins},
                         {"Left Front": 4, "Right Front": 4})
        self.assertEqual(sum(s.fold.angle > 0 for s in coat.seams), 2)
        self.assertTrue(any(t.kind == "binding" for t in coat.trims))
        self.assertEqual((counts["Frog"], counts["Clasp"], counts["Epaulette"]), (16, 6, 2))
        self.assertEqual((counts["Brooch"], counts["Cartouche"], counts["Button"]), (1, 1, 12))
        for root in roots:
            self.assertEqual(list(outfit.choices(bpy.context.scene, root)),
                             [(o, "SIMULATE" if o == root else "STILL") for o in roots])
        report = sansar_meshes.part_totals(bpy.context.scene, roots[-1])
        self.assertEqual(len(report["garments"]), 5)
        self.assertTrue(all(0 < row["triangles"] <= row["budget"] for row in report["garments"]))
        self.assertEqual(sum(item["count"] for row in report["garments"] for item in row["items"]), 167)
        self.assertLessEqual(report["total"], 5000)
        for source in meshes.values():
            light = source.designblender_light_mesh
            self.assertLess(len(light.loop_triangles), len(source.loop_triangles))
