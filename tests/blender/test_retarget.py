# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender import api
from designblender.blender import body, cli, drape_record, shape_object, state, store, tack_body
from designblender.core import attachments, buttons, pins, tacks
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
