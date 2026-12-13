# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy

import designblender
from designblender import api
from designblender.blender import (
    check_tools, drape_record, shape_object, simulate, starter_build, state, store,
)
from designblender.core import document, editing, mirroring
from designblender.export import sansar_v2_check
from test_check_tools import _make_cylinder_object
from test_start_checks import crossing_garment


class AuthoringTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def result(self, reply):
        json.dumps(reply, allow_nan=False)
        self.assertTrue(reply["ok"], reply["problems"])
        return reply["result"]

    def problem(self, reply, code):
        json.dumps(reply, allow_nan=False)
        self.assertFalse(reply["ok"])
        row = reply["problems"][0]
        self.assertEqual(row["code"], code, reply)
        self.assertEqual(set(row["where"]), {"pieces", "seams", "edges"})
        self.assertTrue(row["fix"])
        self.assertFalse(reply["artifacts"])

    def example(self, name):
        guide = Path(__file__).resolve().parents[2] / "docs/guide/agents.md"
        source = guide.read_text().split("```python\n", 1)[1].split("```", 1)[0]
        namespace = {"__name__": "example"}
        with patch.object(sys, 'path', sys.path.copy()):
            exec(compile(source, str(guide), 'exec'), namespace)
        run, fit = namespace[name](self.folder)
        self.assertTrue(run["settled"])
        self.assertEqual(run["state"], "settled")
        self.assertGreater(run["steps"], 0)
        root = state.root(bpy.context)
        obj = shape_object.find(root)
        self.assertTrue(drape_record.read(obj.data)["settled"])
        self.assertEqual(len(fit["pieces"]), len(store.load(root).pieces))
        for piece in fit["pieces"]:
            self.assertLessEqual(piece["clearance_min_mm"], piece["clearance_p05_mm"])
            self.assertIsInstance(piece["stretch_p95_percent"], float)
        self.assertGreaterEqual(fit["widest_seam_gap_mm"], 0)
        for view in ("front", "side", "back", "three_quarter", "pattern"):
            self.assertTrue((self.folder / (view + ".png")).read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(len(bpy.data.scenes), 1)
        data = (self.folder / "cloth.glb").read_bytes()
        ext = sansar_v2_check.check(data)["extensions"]["SANSAR_cloth"]
        self.assertEqual(ext["schemaVersion"], 2)
        self.assertGreater(ext["particleCount"], 0)
        return fit

    def test_guide_shirt(self):
        self.example("shirt")

    def test_guide_tail_and_export_guards(self):
        fit = self.example("tail")
        self.assertTrue(fit["girths"][0]["complete"])
        self.assertIsNotNone(fit["girths"][0]["ease_m"])
        path = self.folder / "cloth.glb"
        saved = path.read_bytes()
        row = self.result(api.check())["findings"][0]
        for change in (dict(skipped=True), dict(count=1)):
            with patch.object(check_tools, "collect", return_value=[dict(row, **change)]):
                self.problem(api.export_sansar(path, "-Y"), row["kind"])
        target = bpy.context.scene.designblender.body
        target.location.z += .1
        self.problem(api.export_sansar(path, "-Y"), "stale_drape")
        target.location.z = 0
        obj = shape_object.find(state.root(bpy.context))
        original = obj.data.vertices[0].co.copy()
        obj.data.vertices[0].co.z += .01
        self.problem(api.export_sansar(path, "-Y"), "stale_drape")
        obj.data.vertices[0].co = original
        self.result(api.edit([dict(op="set_fabric", preset="Linen")]))
        self.problem(api.export_sansar(path, "-Y"), "stale_drape")
        self.assertEqual(path.read_bytes(), saved)

    def test_bad_input_refusal_and_step_limit(self):
        self.problem(api.new_garment("unknown"), "unknown_starter")
        self.assertIsNone(state.root(bpy.context))
        self.assertFalse(api.new_garment("tshirt", placement="guides")["ok"])
        self.assertEqual(self.result(api.new_garment("tube"))["placement_used"], "cursor")
        self.problem(api.simulate(), "refused")
        settings = bpy.context.scene.designblender_simulation
        settings.gravity = settings.stop_when_settled = False
        reply = api.simulate(max_steps=2)
        self.problem(reply, "step_limit")
        self.assertEqual(reply["result"]["steps"], 2)
        self.assertFalse(settings.stop_when_settled)
        self.assertFalse(simulate.running())
        self.problem(api.export_sansar(self.folder / "bad.glb", "+Y"), "unsettled")

    def test_solver_refusal_locates_the_crossing_on_the_submitted_pieces(self):
        _, garment, _, _ = crossing_garment()
        reply = api.simulate("Normal", max_steps=2)
        self.problem(reply, "refused")
        self.assertEqual(set(reply["problems"][0]["where"]["pieces"]), {p.id for p in garment.pieces})
        self.assertFalse(simulate.running())

    def test_timeout_stops_the_worker_and_keeps_the_file(self):
        self.result(api.new_garment("tube"))
        self.result(api.use_body(_make_cylinder_object(radius=.03)))
        path = self.folder / "existing.glb"
        path.write_bytes(b"keep")
        with patch.object(simulate, "time") as clock:
            clock.monotonic.side_effect = [0., 2.]
            reply = api.simulate(timeout_s=1)
        self.problem(reply, "timeout")
        self.assertFalse(simulate.running())
        self.problem(api.export_sansar(path, "-Y"), "unsettled")
        self.assertEqual(path.read_bytes(), b"keep")

    def test_body_file_and_repairs_even_after_a_cached_read(self):
        target = _make_cylinder_object(cap_ends=False)
        path = self.folder / "limb.blend"
        bpy.data.libraries.write(str(path), {target})
        result = self.result(api.use_body(path))
        self.assertFalse(result["closed"])
        self.assertTrue(result["collision_closed"])
        self.assertTrue(result["repairs"])
        self.assertEqual(result, self.result(api.use_body(result["name"])))

    def test_document_edits_and_mirror_sewing(self):
        garment = document.new_garment("Vest")
        front = editing.add_rectangle(garment, "Left Front", (0, 0), (.1, .2))
        back = editing.add_rectangle(garment, "Left Back", (.2, 0), (.3, .2))
        mirroring.mirror_copy(garment, [front.id, back.id])
        start = self.result(api.set_garment_json(document.dumps(garment)))
        self.assertEqual(self.result(api.get_garment_json()), start)
        edge = dict(piece="Left Front", edge="Outline 2")
        ops = [dict(op="move_point", point=front.outline[0].start, position=[-.06, -.1]),
               dict(op="set_edge_length", edge=edge, length=.21),
               dict(op="sew", a=edge, b=back.outline[3].id),
               dict(op="place_piece", piece=front.id, location=[.3, 0, .2]),
               dict(op="scale_garment", factor=1.05)]
        updated = self.result(api.edit(ops))
        self.assertEqual(len(updated["changes"]), len(ops))
        self.assertEqual(len(updated["changes"][2]["seams"]), 2)
        self.assertEqual(len(updated["seams"]), 2)
        self.assertIn(front.id, shape_object.piece_ids(state.root(bpy.context)))
        self.assertFalse(api.edit([dict(op="delete_pieces", pieces=[back.id]), dict(op="bad")])["ok"])
        self.assertEqual(self.result(api.get_garment_json())["document"], updated["document"])
        deleted = self.result(api.edit([dict(op="delete_pieces", pieces=[back.id])]))
        self.assertEqual(len(deleted["pieces"]), 3)
        self.result(api.set_garment_json(updated["document"]))

    def test_shared_starter_checks_and_simulation(self):
        self.assertIn("Linen", self.result(api.catalog())["fabrics"])
        context = bpy.context
        with patch.object(starter_build, "build", wraps=starter_build.build) as build:
            data = self.result(api.new_garment("tube", placement="cursor"))
            self.assertEqual(bpy.ops.designblender.add_starter(kind="tube", manual_placement=True), {"FINISHED"})
            self.assertEqual(build.call_count, 2)
            self.assertEqual(self.result(api.get_garment_json())["document"], data["document"])
        with patch.object(check_tools, "collect", wraps=check_tools.collect) as collect:
            self.assertEqual(bpy.ops.designblender.check_garment(), {"FINISHED"})
            rows = api.check()["result"]["findings"]
            self.assertEqual(collect.call_count, 2)
            self.assertEqual([(r["kind"], r["count"]) for r in rows],
                             [(f.kind, f.count) for f in check_tools._findings])
        context.scene.designblender_simulation.gravity = False
        with patch.object(simulate.Run, "advance", autospec=True, side_effect=simulate.Run.advance) as advance:
            self.problem(api.simulate(max_steps=1), "step_limit")
            run = simulate.Run()
            run._start(context)
            self.addCleanup(simulate._stop)
            run.runner.stop()
            event = SimpleNamespace(type="TIMER", value="NOTHING")
            self.assertEqual(simulate.DESIGNBLENDER_OT_simulate.modal(run, context, event), {"FINISHED"})
            self.assertEqual(advance.call_count, 2)
            advance.assert_called_with(run, context, timer=True)
