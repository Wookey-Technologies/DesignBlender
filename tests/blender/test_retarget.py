# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bmesh
import bpy
from mathutils import Matrix
import numpy as np

import designblender
import odd_avatars
from designblender import api
from designblender.blender import (body, check_tools, cli, drape_record, layer_tools, retarget_tools,
                                   shape_object, state, store, tack_body)
from designblender.core import attachments, buttons, editing, pins, placement, retarget, tacks
from test_check_tools import _make_cylinder_object, _make_draped_tube
from test_placement_tools import make_remeshed_body


class MoveToBodyTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def result(self, reply):
        json.dumps(reply, allow_nan=False)
        self.assertTrue(reply["ok"], reply["problems"])
        return reply["result"]

    def tube(self):
        source = _make_cylinder_object()
        self.result(api.use_body(source))
        root, obj, _ = _make_draped_tube()
        target = _make_cylinder_object("Other")
        target.location.x = 3
        target.scale = (1.25,) * 3
        bpy.context.view_layer.update()
        return root, obj, source, target

    def test_grade_linked_duplicate_leaves_original_alone(self):
        root, obj, _, target = self.tube()
        before = shape_object.read(obj)
        original = root[store.PROPERTY]
        root.select_set(True)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = root
        bpy.ops.object.duplicate(linked=True)
        copy = next(other for other in store.roots(bpy.context.scene) if other != root)
        cloth = shape_object.find(copy)
        self.assertEqual(cloth.data, obj.data)
        bpy.context.scene.designblender.garment = copy
        self.result(api.move_to_body(target, grade=True))
        self.assertNotEqual(cloth.data, obj.data)
        self.assertGreater(shape_object.read(cloth).positions[:, 0].min(), 2.)
        self.assertEqual(root[store.PROPERTY], original)
        np.testing.assert_array_equal(shape_object.read(obj).positions, before.positions)
        np.testing.assert_array_equal(shape_object.read(obj).rest, before.rest)
        self.assertIsNone(drape_record.read(obj.data))

    def edit_edge(self, obj, delete=False):
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        edge = next(edge for edge in bm.edges if len(edge.link_faces) == 2)
        if delete:
            bmesh.ops.delete(bm, geom=[edge.verts[0]], context='VERTS')
        else:
            bmesh.ops.subdivide_edges(bm, edges=[edge], cuts=1, use_grid_fill=True)
            bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    def test_grade_keeps_hand_edits_protected_from_rebuild(self):
        root, obj, _, target = self.tube()
        self.edit_edge(obj)
        before = shape_object.read(obj)
        self.result(api.move_to_body(target, grade=True))
        after = shape_object.read(obj)
        np.testing.assert_allclose(after.rest, 1.25 * before.rest, atol=1e-6)
        np.testing.assert_array_equal(after.triangles, before.triangles)
        with self.assertRaisesRegex(editing.EditError, "topology was edited"):
            layer_tools._prepare(bpy.context, root, store.load(root), [before.pieces[0]], [], True)

    def test_missing_vertex_refuses_before_grade(self):
        root, obj, source, target = self.tube()
        self.edit_edge(obj, delete=True)
        before = shape_object.read(obj)
        original = root[store.PROPERTY]
        reply = api.move_to_body(target, grade=True)
        self.assertFalse(reply["ok"])
        self.assertIn("Update the cloth", reply["problems"][0]["message"])
        self.assertEqual(root[store.PROPERTY], original)
        self.assertEqual(bpy.context.scene.designblender.body, source)
        np.testing.assert_array_equal(shape_object.read(obj).positions, before.positions)

    def test_failed_check_reports_applied_placement(self):
        root, obj, _, target = self.tube()
        with patch.object(check_tools, "collect", side_effect=ValueError("Cannot check")):
            reply = api.move_to_body(target, grade=True)
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["problems"][0]["code"], "check_error")
        self.assertEqual(reply["result"]["target"], target.name)
        self.assertAlmostEqual(reply["result"]["scale"], 1.25)
        self.assertGreater(shape_object.read(obj).positions[:, 0].min(), 2.)

    def test_operator_warns_about_unplaced_active_piece(self):
        root, _, source, target = self.tube()
        garment = store.load(root)
        pocket = editing.add_rectangle(garment, "Pocket", (0, 0), (.15, .18))
        store.save(root, garment)
        op = SimpleNamespace(source=source.name, target=target.name, grade=False, report=Mock())
        self.assertEqual(retarget_tools.DESIGNBLENDER_OT_move_to_body.execute(op, bpy.context), {"FINISHED"})
        problem = api.check()["problems"][0]
        self.assertEqual(problem["where"]["pieces"], [pocket.id])
        op.report.assert_called_with({"WARNING"}, f"{problem['message']}. {problem['fix']}")

    def test_stale_source_refused_even_if_named_explicitly(self):
        root, obj, source, target = self.tube()
        before = shape_object.read(obj).positions
        drape_record.write(obj.data, body.read(bpy.context, source), before, settled=True)
        source.location.x = 2
        reply = api.move_to_body(target)
        self.assertFalse(reply["ok"])
        self.assertIn("original body", reply["problems"][0]["message"])
        with self.assertRaisesRegex(ValueError, "original body"):
            retarget_tools.move(bpy.context, root, source, target, False)
        self.assertEqual(bpy.context.scene.designblender.body, source)
        np.testing.assert_array_equal(shape_object.read(obj).positions, before)

    def test_cloth_shape_keys_refused_before_writing(self):
        root, obj, source, target = self.tube()
        before = shape_object.read(obj)
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Fit")
        key.data[0].co.x += .001
        key.value = 1.
        reply = api.move_to_body(target, grade=True)
        self.assertFalse(reply["ok"])
        self.assertIn("shape keys", reply["problems"][0]["message"])
        self.assertEqual(bpy.context.scene.designblender.body, source)
        np.testing.assert_array_equal(shape_object.read(obj).positions, before.positions)
        np.testing.assert_array_equal(shape_object.read(obj).rest, before.rest)

    def test_import_keeps_constraint_target_through_reload(self):
        root, obj, _, target = self.tube()
        target.location.x = 0
        driver = bpy.data.objects.new("Stand", None)
        bpy.context.collection.objects.link(driver)
        driver.location.x = 3
        target.constraints.new("COPY_LOCATION").target = driver
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "body.blend"
            bpy.data.libraries.write(str(path), {target, driver})
            for item in (target, driver):
                bpy.data.objects.remove(item, do_unlink=True)
            self.result(api.move_to_body(path, grade=True))
            scene = str(Path(folder) / "moved.blend")
            bpy.ops.wm.save_as_mainfile(filepath=scene)
            bpy.ops.wm.open_mainfile(filepath=scene, load_ui=False)
            target = bpy.context.scene.designblender.body
            self.assertEqual(target.constraints[0].target, bpy.context.scene.objects["Stand"])
            self.assertAlmostEqual(target.matrix_world.translation.x, 3.)
            obj = shape_object.find(state.root(bpy.context))
            self.assertAlmostEqual(shape_object.read(obj).positions[:, 0].mean(), 3., delta=.02)

    def test_baked_half_turn_keeps_band_and_measurement_on_the_tail(self):
        animal = odd_avatars.build("four legs")
        start, end = animal.parts["tail"]
        draft = self.result(api.new_garment("tube", placement=dict(
            mode="around_body", start=start.tolist(), end=end.tolist())))
        ring = [p["edges"][0]["id"] for p in draft["pieces"]]
        self.result(api.edit([dict(op="attach", edges=ring, region="other"),
                              dict(op="set_particle_distance", distance=.024)]))
        self.result(api.simulate())
        root = state.root(bpy.context)
        obj = shape_object.find(root)
        old = shape_object.read(obj).positions
        girth = self.result(api.measure())["girths"][0]
        frame = root.matrix_world.copy()
        target = animal.object.copy()
        target.data = animal.object.data.copy()
        bpy.context.collection.objects.link(target)
        rotation = Matrix.Rotation(np.pi, 4, 'Z')
        target.data.transform(rotation)
        target.location.y = 2
        self.result(api.move_to_body(target))
        expected = old @ np.array(rotation)[:3, :3].T + [0, 2, 0]
        np.testing.assert_allclose(shape_object.read(obj).positions, expected, atol=1e-6)
        moved = self.result(api.measure())["girths"][0]
        self.assertTrue(moved["complete"])
        self.assertAlmostEqual(moved["body_m"], girth["body_m"], delta=.001)
        self.result(api.simulate())
        self.result(api.check())
        np.testing.assert_allclose(shape_object.read(obj).positions.mean(0), expected.mean(0), atol=.03)
        with tempfile.TemporaryDirectory() as folder:
            scene, pattern = Path(folder) / "scene.blend", Path(folder) / "document.json"
            cli._save_session(scene, pattern, dict(artifacts=[]))
            saved = cli._build_placement(scene, cli.read_json(pattern))
            np.testing.assert_allclose(saved, Matrix.Translation((0, 2, 0)) @ rotation @ frame, atol=1e-6)

    def draped(self, kind):
        bpy.ops.designblender.add_mannequin(kind='FEMALE')
        self.result(api.new_garment(kind, placement="guides"))
        self.result(api.simulate("Preview"))
        return shape_object.find(state.root(bpy.context))

    def test_quarter_size_shirt_and_joined_arms(self):
        obj = self.draped("tshirt")
        before = shape_object.read(obj)
        source = bpy.context.scene.designblender.body
        target = source.copy()
        bpy.context.collection.objects.link(target)
        target.scale = (.25,) * 3
        self.result(api.move_to_body(target, grade=True))
        np.testing.assert_allclose(shape_object.read(obj).positions, before.positions * .25, atol=1e-6)
        self.result(api.move_to_body(source, grade=True))
        reply = api.move_to_body(odd_avatars.build("arms down").object)
        self.assertEqual(self.result(reply)["method"], "torso")
        self.assertTrue(any("sleeves" in warning for warning in reply["warnings"]))
        self.result(api.simulate("Preview"))
        self.result(api.check())
        points = shape_object.read(obj).positions
        self.assertLess(points[:, 2].min(), .95)
        self.assertGreater(points[:, 2].max(), 1.3)
        self.assertGreater(np.ptp(points[:, 0]), .46)

    def test_trousers_bend_at_the_seat_and_both_knees(self):
        obj = self.draped("trousers")
        target = odd_avatars.build("seated").object
        self.assertEqual(self.result(api.move_to_body(target))["method"], "seated")
        self.result(api.simulate("Preview"))
        self.result(api.check())
        points = shape_object.read(obj).positions
        self.assertGreater(points[:, 2].max(), .88)
        for side in (-1, 1):
            leg = points[points[:, 0] * side > 0]
            self.assertTrue(np.any((leg[:, 1] < -.4) & (leg[:, 2] < .58)))
            self.assertTrue(np.any((abs(leg[:, 1] + .25) < .05) & (leg[:, 2] > .8)))

    def test_upper_body_keeps_arm_guides_on_seated_and_hunched_meshes(self):
        bpy.ops.designblender.add_mannequin(kind='FEMALE')
        source = bpy.context.scene.designblender.body
        _, first = retarget_tools._frame(source, body.read(bpy.context, source))
        wrists = np.array([origin + length * placement.rotation_matrix(rotation)[:, 2]
                           for _, origin, rotation, length, *_ in first[2][2:4]])
        for name in ("seated", "hunched"):
            with self.subTest(name=name):
                avatar = odd_avatars.build(name)
                _, second = retarget_tools._frame(avatar.object, body.read(bpy.context, avatar.object))
                moved, method, _ = retarget.correspondence(first, second, wrists, False, wrists.mean(0))
                self.assertEqual(method, "guides")
                for point, side in zip(moved, ("left arm", "right arm")):
                    self.assertLess(np.linalg.norm(point - avatar.parts[side][1]), .14)

    def test_jacket_follows_baked_diagonal_and_settles_over_wrists(self):
        obj = self.draped("hooded_jacket")
        source = bpy.context.scene.designblender.body
        mesh = bpy.data.meshes.new_from_object(source.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        target = bpy.data.objects.new("Turned", mesh)
        bpy.context.collection.objects.link(target)
        rotation = Matrix.Rotation(np.pi / 4, 4, 'Z')
        target.data.transform(rotation)
        before = shape_object.read(obj).positions
        turn = np.array(rotation)[:3, :3]
        bpy.context.view_layer.update()
        axes, _ = retarget_tools._frame(target, body.read(bpy.context, target))
        np.testing.assert_allclose(axes, turn, atol=.001)
        self.result(api.move_to_body(target))
        np.testing.assert_allclose(shape_object.read(obj).positions, before @ turn.T, atol=1e-6)
        self.result(api.simulate("Preview"))
        self.result(api.check())
        points = shape_object.read(obj).positions @ turn
        self.assertGreater(points[:, 2].max(), 1.78)
        for side in (-1, 1):
            self.assertLess(np.linalg.norm(points - [side * .44, 0, 1.13], axis=1).min(), .08)

    def test_shape_keeps_ease_and_flat_pattern_after_a_turn(self):
        source = _make_cylinder_object(radius=.18)
        target = _make_cylinder_object("Larger", radius=.27)
        target.location = (3, -2, 1)
        target.rotation_euler.y = np.pi / 2
        self.result(api.use_body(source))
        root, obj, _ = _make_draped_tube()
        original = root[store.PROPERTY]
        result = self.result(api.move_to_body(target.name))
        self.assertEqual((result["method"], result["scale"]), ("shape", 1))
        self.assertEqual(root[store.PROPERTY], original)
        self.assertEqual(bpy.context.scene.designblender.body, target)
        p = shape_object.read(obj).positions - target.location[:]
        np.testing.assert_allclose(np.linalg.norm(p[:, 1:], axis=1), .30, atol=.001)
        np.testing.assert_allclose([p[:, 0].min(), p[:, 0].max()], [.25, .75], atol=.001)
        self.assertEqual(api.export_sansar("unused.glb", "-Y")["problems"][0]["code"], "unsettled")

    def test_move_targets_and_rebind_body_tack_on_new_topology(self):
        source = _make_cylinder_object()
        target = _make_cylinder_object("Other", segs=64)
        target.location = (1, 0, 0)
        self.result(api.use_body(source))
        root, obj, _ = _make_draped_tube()
        garment = store.load(root)
        a, b = garment.pieces
        cloth = shape_object.read(obj)
        pin = np.argmin(np.linalg.norm(cloth.positions - [0, -.21, .35], axis=1))
        pins.add(garment, a.id, cloth.rest[pin], target=cloth.positions[pin])
        pins.add(garment, b.id, (.2, .1), hold="body")
        buttons.add(garment, a.id, (.2, .2))
        attachments.add_attachment(garment, [a.outline[0].id], "other")
        tacks.add(garment, a.id, (.3, .4), b.id, (.3, .4))
        key, vertices, faces = tack_body.surface(bpy.context, source)
        face = faces[np.argmin(vertices[faces].mean(axis=1)[:, 1])]
        point = vertices[face].mean(0)
        anchor = tack_body.make(root, key, face, (1/3,) * 3, point)
        tack = tacks.add(garment, a.id, (.2, .3), body=anchor)
        store.save(root, garment)
        self.result(api.move_to_body(target))
        moved = store.load(root)
        self.assertEqual(moved.attachments, garment.attachments)
        self.assertEqual(moved.pieces[0].buttons, a.buttons)
        self.assertEqual(moved.pieces[1].pins, b.pins)
        after = shape_object.read(obj).positions
        np.testing.assert_allclose(moved.pieces[0].pins[0].target, after[pin], atol=1e-6)
        # The finer cylinder bulges slightly beyond the old facets.
        np.testing.assert_allclose(after, cloth.positions + [1, 0, 0], atol=.001)
        self.assertEqual(moved.tacks[0], garment.tacks[0])
        places, _, warnings = tack_body.resolve(bpy.context, root, moved, target)
        self.assertEqual(warnings, [])
        np.testing.assert_allclose(places[tack.id], point + [1, 0, 0], atol=.001)

    def test_cli_grade_and_parent_survive_reopening(self):
        self.result(api.use_body(_make_cylinder_object()))
        root, obj, _ = _make_draped_tube()
        rest = shape_object.read(obj).rest
        spacing = store.load(root).particle_distance
        target = _make_cylinder_object("Other", radius=.225)
        parent = bpy.data.objects.new("Stand", None)
        bpy.context.collection.objects.link(parent)
        target.parent = parent
        parent.location = (0, 2, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "target.blend"
            bpy.data.libraries.write(str(path), {target, parent})
            bpy.data.objects.remove(target, do_unlink=True)
            bpy.data.objects.remove(parent, do_unlink=True)
            session = Path(folder) / "fit"
            session.mkdir()
            bpy.ops.wm.save_as_mainfile(filepath=str(session / "scene.blend"))
            status, reply = cli.run(["session", str(session), "move-to-body", str(path), "--grade"])
            self.assertEqual(status, 0, reply)
            self.assertAlmostEqual(self.result(reply)["scale"], 1.25, places=5)
            self.result(cli.run(["session", str(session), "check"])[1])
            root = state.root(bpy.context)
            self.assertAlmostEqual(bpy.context.scene.designblender.body.matrix_world.translation.y, 2.)
            self.assertAlmostEqual(store.load(root).particle_distance, 1.25 * spacing)
            np.testing.assert_allclose(shape_object.read(shape_object.find(root)).rest, 1.25 * rest, atol=1e-6)

    def test_crossings_keep_the_usual_findings_and_fixes(self):
        source = _make_cylinder_object()
        target = _make_cylinder_object("Other")
        self.result(api.use_body(source))
        root, obj, _ = _make_draped_tube()
        p = shape_object.read(obj).positions
        i = np.argmin(p[:, 1])
        p[i] = (0, .28, .5)
        shape_object.move(obj, p)
        reply = api.move_to_body(target)
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["problems"], api.check()["problems"])
        self.assertTrue(any(problem["code"] in ("cloth_crossing", "body_crossing") and problem["fix"]
                            for problem in reply["problems"]))

    def test_guides_find_the_old_body_after_selecting_a_new_one(self):
        source = make_remeshed_body(location=(0, 0, 0))
        root, obj, _ = _make_draped_tube(.19, .14, .14)
        positions = shape_object.read(obj).positions + [0., 0., .7]
        shape_object.move(obj, positions)
        drape_record.write(obj.data, body.read(bpy.context, source), positions, settled=True)
        target = make_remeshed_body(scale=1.06, degrees=83, location=(-2, 0, .3))
        result = self.result(api.move_to_body(target))
        self.assertEqual((result["method"], result["source"]), ("guides", source.name))
        self.assertLess(shape_object.read(obj).positions[:, 0].max(), -1.)
        self.assertFalse((drape_record.read(obj.data) or {}).get("settled"))
        self.result(api.check())

    def test_rejected_input_keeps_the_old_body_and_cloth(self):
        source = _make_cylinder_object()
        self.result(api.use_body(source))
        root, obj, _ = _make_draped_tube()
        before = shape_object.read(obj)
        for target in (source, obj, root, "missing.obj"):
            reply = api.move_to_body(target, grade=True)
            self.assertFalse(reply["ok"])
            self.assertEqual(bpy.context.scene.designblender.body, source)
            np.testing.assert_array_equal(shape_object.read(obj).positions, before.positions)
            np.testing.assert_array_equal(shape_object.read(obj).rest, before.rest)


if __name__ == "__main__":
    unittest.main()
