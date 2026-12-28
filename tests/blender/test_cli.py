# SPDX-License-Identifier: Apache-2.0
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender import api
from designblender.blender import cli, cli_commands, mannequin_tools, state
from designblender.export import sansar, sansar_v3_check
import odd_avatars
from sansar_file import Cloth

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / ("scripts/designblender.cmd" if os.name == "nt" else "scripts/designblender")


class CommandTest(unittest.TestCase):
    def draft_arguments(self, spec):
        cli._build_inputs(spec, Path("job.json"))
        return dict(cli._stages(spec, Path("build")))["new_garment"]

    def test_registry_and_help(self):
        status, help_page = cli.run(["help", "--json"])
        self.assertEqual(status, 0)
        commands = help_page["commands"]
        methods = [c["method"] for c in commands if c["method"]]
        self.assertCountEqual(methods, [n for n, f in inspect.getmembers(api, inspect.isfunction)])
        for cmd in commands:
            self.assertTrue(cmd["summary"] and cmd["outputs"] and cmd["example"])
            self.assertIsInstance(cmd["parameters"], list)
            if cmd["method"] and cmd["method"] != "catalog":
                self.assertEqual([p["name"] for p in cmd["parameters"]],
                                 list(inspect.signature(getattr(api, cmd["method"])).parameters))
            self.assertIn(cmd["name"], cli.run(["help", cmd["group"]])[1])
        detail = cli.run(["help", "simulate"])[1]
        for word in ("--timeout-s", "600", "PREVIEW", "Exit codes"):
            self.assertIn(word, detail)
        self.assertEqual(cli.run(["spec", "template", "tube"])[1]["starter"], "tube")
        catalog = cli.run(["catalog", "measurements", "tshirt"])[1]
        self.assertEqual(catalog["result"]["measurements"]["ease"]["unit"], "m")

    def test_two_word_help_after_an_argument(self):
        status, page = cli.run(["spec", "template", "tube", "--help", "--json"])
        self.assertEqual(status, 0)
        self.assertEqual(page, cli.run(["help", "spec.template", "--json"])[1])

    def test_mannequins_in_template_catalog_and_help(self):
        self.assertEqual(cli.run(["spec.template", "tshirt"])[1]["body"], "mannequin:female")
        shirt = cli.run(["spec.template", "shirt"])[1]
        self.assertEqual(shirt["body"], "mannequin:female")
        self.assertNotIn("measurements", shirt)
        self.assertEqual(self.draft_arguments(shirt)["measurements"], {"ease": .14, "shaping": 0})
        self.assertEqual(shirt["simulate"]["quality"], "Preview")
        measurements = cli.run(["catalog", "measurements", "shirt"])[1]["result"]["measurements"]
        self.assertEqual(measurements["shaping"]["unit"], "ratio")
        self.assertCountEqual(cli.run(["catalog", "mannequins"])[1]["result"]["mannequins"], ["female", "male"])
        self.assertIn("--mannequin", cli.run(["help", "body.use"])[1])
        for kind in ("female", "male"):
            source = "mannequin:" + kind
            self.assertIn(source, cli.run(["help", "spec"])[1])
            match = cli.run(["search", source, "--json"])[1]["matches"][0]
            self.assertEqual(match["name"], source)
            self.assertIn("--mannequin", cli.run(["help", match["topic"]])[1])
        self.assertEqual(cli.run(["body.use", "--mannequin", "unknown"])[0], 2)

    def test_shirt_defaults_follow_the_body_and_respect_explicit_measurements(self):
        straight = {"ease": .14, "shaping": 0}
        for body, defaults in (("mannequin:male", straight), ({"mannequin": "female"}, straight),
                               ("model.blend", None), ({"source": "body.obj"}, None)):
            job = cli.run(["spec.template", "shirt"])[1]
            job["body"] = body
            self.assertEqual(self.draft_arguments(job).get("measurements"), defaults)
            for values in ({}, {"ease": .014, "shaping": .5}, straight):
                self.assertEqual(self.draft_arguments(dict(job, measurements=values))["measurements"], values)

    def test_body_help_covers_transfer_shaping_and_the_forearm_example(self):
        page = cli.run(["help", "bodies"])[1]
        for text in ("move-to-body", "--grade", "--mannequin", "Pockets force straight", "1 - arm_lift"):
            self.assertIn(text, page)
        example = next(line for line in page.splitlines() if "new tube --placement" in line)
        self.assertEqual(json.loads(shlex.split(example)[-1]), cli.run(["spec.template", "tube"])[1]["placement"])

    def test_facing_matches_exporter(self):
        self.assertEqual(cli.run(["spec", "template", "tube"])[1]["facing"], sansar.DEFAULT_FACING)
        for name in ("render", "export"):
            command = cli.run(["help", name, "--json"])[1]["commands"][0]
            facing = next(p for p in command["parameters"] if p["name"] == "facing")
            self.assertEqual(facing["choices"], [key for key, _, _ in sansar.FACINGS])
            if name == "render":
                self.assertEqual(facing["default"], sansar.DEFAULT_FACING)

    def test_search_displayed_flag(self):
        code, reply = cli.run(["search", "--max-steps", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(reply["matches"][0]["name"], "max_steps")

    def test_hold_without_stitches_has_an_off_switch(self):
        command = cli_commands.COMMANDS["export.sansar"]
        for words, value in (([], None), (["--hold-without-stitches"], True), (["--no-hold-without-stitches"], False)):
            arguments = cli_commands.parse(command, ["cloth.glb", "-Y", *words])
            self.assertIs(arguments.get("hold_without_stitches"), value)
        self.assertIn("--no-hold-without-stitches", cli.run(["help", "export.sansar"])[1])

    def test_drape_code_search_links_to_an_explanation(self):
        for code in ("triangle_too_small", "seam_stalled"):
            match = cli.run(["search", code, "--json"])[1]["matches"][0]
            self.assertEqual(match["name"], code)
            self.assertIn(code, cli.run(["help", match["topic"]])[1])

    def test_measurement_types_checked_before_drafting(self):
        for starter, key, value in (("shirt", "pockets", "false"), ("tube", "panels", 3.5),
                                    ("tube", "ease", True), ("poncho", "style", 1)):
            code, reply = cli.run(["new", starter, "--measurements", json.dumps({key: value})])
            self.assertEqual(code, 2)
            self.assertEqual(reply["problems"][0]["code"], "usage")
            self.assertIn(key, reply["problems"][0]["message"])
        with tempfile.TemporaryDirectory() as folder:
            spec = Path(folder) / "job.json"
            spec.write_text(json.dumps(dict(body="body.blend", starter="shirt", measurements={"pockets": "false"})))
            code, reply = cli.run(["build", str(spec)])
            self.assertEqual(code, 2)
            self.assertIn("boolean", reply["problems"][0]["message"])

    def test_search_and_bad_arguments(self):
        for term, kind in [("open seam", "finding"), ("max_steps", "parameter"), ("tube", "starter"),
                           ("Linen", "fabric"), ("chest girth", "measurement"), ("tail band", "guide")]:
            match = cli.run(["search", term, "--json"])[1]["matches"][0]
            self.assertEqual(match["kind"], kind)
            self.assertEqual(cli.run(["help", match["topic"]])[0], 0)
        self.assertIn("open_seam", cli.run(["search", "stitch", "path"])[1])
        for args in (["new"], ["edit", "["], ["simulate", "--quality", "bad"], ["render", "--size", "0"],
                     ["session", "fit"], ["build", "--unknown"], ["help", "unknown"]):
            code, reply = cli.run(args)
            self.assertEqual(code, 2)
            self.assertIn("designblender help", reply["problems"][0]["fix"])


class FileSafetyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def refused(self, *words):
        code, reply = cli.run(list(map(str, words)))
        self.assertEqual(code, 2)
        self.assertIn("overwrite", reply["problems"][0]["message"])
        self.assertFalse(reply["artifacts"])

    def test_failed_build_preserves_spec_under_another_name(self):
        spec = self.folder / "Report.json"
        spec.write_text('{"body":"missing.blend","starter":"tube","output":"."}')
        report = self.folder / "report.json"
        if not report.exists():  # Also exercise the alias on case-sensitive volumes.
            report.hardlink_to(spec)
        before = spec.read_bytes()
        self.refused("build", spec)
        self.assertEqual(spec.read_bytes(), before)
        self.assertEqual(report.read_bytes(), before)

    def test_only_shipped_sources_protect_the_mannequin_library(self):
        spec = self.folder / "job.json"
        for source in ("mannequin:female", {"mannequin": "male"}):
            inputs, _ = cli._build_inputs(dict(body=source), spec)
            self.assertIn(mannequin_tools.LIBRARY, inputs)
        job = dict(body="mannequin:animal.blend")
        inputs, _ = cli._build_inputs(job, spec)
        path = self.folder / "mannequin:animal.blend"
        self.assertIn(path, inputs)
        self.assertEqual(job["body"], {"source": str(path)})

    def test_failure_report_cannot_replace_document(self):
        spec = self.folder / "job.json"
        spec.write_text('{"body":"missing.blend","document":"report.json","output":"."}')
        document = self.folder / "report.json"
        document.write_text('{"garment":{}}')
        self.refused("build", spec)
        self.assertEqual(document.read_text(), '{"garment":{}}')

    def test_build_checks_picture_and_export_before_writing(self):
        spec = self.folder / "job.json"
        spec.write_text('{"body":{"source":"body.blend"},"starter":"tube","output":"."}')
        body = self.folder / "body.blend"
        body.write_bytes(b"original")
        for name in ("front.png", "cloth.glb"):
            output = self.folder / name
            output.hardlink_to(body)
            self.refused("build", spec)
            self.assertFalse((self.folder / "report.json").exists())
            self.assertEqual(body.read_bytes(), b"original")
            output.unlink()

    def test_session_guards_scene_and_snapshot_including_aliases(self):
        for name in ("scene.blend", "document.json"):
            source = self.folder / name
            source.write_bytes(b"original")
            alias = self.folder / (name + ".glb")
            alias.hardlink_to(source)
            for target in (source, alias):
                self.refused("session", self.folder, "export", target, "-Y")
            self.assertEqual(source.read_bytes(), b"original")
        (self.folder / "side.png").hardlink_to(source)
        self.refused("session", self.folder, "render", "--views", "side", "--folder", self.folder)

    def test_blender_save_failure_restores_previous_snapshot(self):
        scene = self.folder / "scene.blend"
        document = self.folder / "document.json"
        document.write_bytes(b"previous")
        pattern = dict(ok=True, result=dict(document={"garment": {}}))
        with (patch.object(cli, "bpy") as blender, patch.object(cli.state, "root", return_value=True),
              patch.object(api, "get_garment_json", return_value=pattern)):
            blender.ops.wm.save_as_mainfile.return_value = {"CANCELLED"}
            with self.assertRaisesRegex(cli.UsageError, "Cannot save"):
                cli._save_session(scene, document, dict(artifacts=[]))
        self.assertEqual(document.read_bytes(), b"previous")


class TemplateTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_session_prefers_the_posed_mesh_to_the_shortcut(self):
        self.assertTrue(api.use_body(mannequin="female")["ok"])
        mesh = bpy.context.scene.designblender.body
        mesh.name = name = "mannequin:female"
        mesh.parent.location.x = 3
        elbow = mesh.parent.pose.bones["L_elbow"]
        elbow.rotation_mode = "XYZ"
        elbow.rotation_euler.z = .5
        expected = api.use_body(mesh)["result"]
        scene = str(self.folder / "scene.blend")
        bpy.ops.wm.save_as_mainfile(filepath=scene)
        code, reply = cli.run(["session", str(self.folder), "body.use", name])
        self.assertEqual(code, 0, reply)
        self.assertEqual(reply["result"], expected)
        bpy.ops.wm.open_mainfile(filepath=scene, use_scripts=False)
        self.assertEqual(bpy.context.scene.designblender.body.name, name)
        self.assertEqual(len(bpy.context.scene.objects), 2)
        code, fresh = cli.run(["body.use", "--mannequin", "female"])
        self.assertEqual(code, 0, fresh)
        self.assertNotEqual(fresh["result"]["mesh_sha256"], expected["mesh_sha256"])

    def test_around_body_templates_start_at_the_neck_waist_and_forearm(self):
        for starter, center in (("scarf", (0, .04, 1.59)), ("skirt", (0, 0, 1.17)), ("tube", (.36, .02, 1.22))):
            with self.subTest(starter=starter):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                spec = cli.run(["spec.template", starter])[1]
                self.assertTrue(api.use_body(spec["body"])["ok"])
                draft = api.new_garment(spec["starter"], spec["measurements"], placement=spec["placement"])
                self.assertTrue(draft["ok"], draft["problems"])
                self.assertEqual(draft["result"]["placement_used"], "around_body")
                root = state.root(bpy.context)
                np.testing.assert_allclose(root.matrix_world.translation, center, atol=.04)

    def test_shirt_template_drafts_on_a_tiny_body_file(self):
        tiny = odd_avatars.build("3 cm tall").object
        bpy.data.libraries.write(str(self.folder / "tiny.blend"), {tiny})
        spec = cli.run(["spec.template", "shirt"])[1]
        spec["body"] = "tiny.blend"
        spec["simulate"]["max_steps"] = 1
        path = self.folder / "tiny.json"
        path.write_text(json.dumps(spec))
        code, reply = cli.run(["build", str(path)])
        self.assertEqual(code, 1, reply)
        self.assertEqual(reply["problems"][0]["code"], "step_limit", reply)
        self.assertEqual(reply["result"]["new_garment"]["placement_used"], "guides")

    def test_button_shirt_template_builds_on_both_mannequins(self):
        for kind in ("female", "male"):
            with self.subTest(kind=kind):
                spec = cli.run(["spec.template", "shirt"])[1]
                if kind == "male":
                    spec["body"] = "mannequin:male"
                path = self.folder / kind / "button.json"
                path.parent.mkdir()
                path.write_text(json.dumps(spec))
                code, reply = cli.run(["build", str(path)])
                self.assertEqual(code, 0, reply["problems"])
                result = reply["result"]
                self.assertEqual(result["use_body"]["name"], kind.title())
                self.assertEqual(result["new_garment"]["placement_used"], "guides")
                self.assertTrue(result["simulate"]["settled"])
                self.assertEqual(result["simulate"]["open_seams"], 0)
                report = result["export_sansar"]["part_triangles"]
                garment, = report["garments"]
                self.assertEqual(garment["triangles"], report["total"])
                self.assertGreater(report["total"], 1)
                self.assertEqual(garment["items"][0]["name"], "Buttons")
                self.assertEqual(garment["budget"], 4000)
                points = Cloth((path.parent / spec["output"] / "cloth.glb").read_bytes()).positions
                self.assertGreater(points[:, 2].max(), 1.5)
                self.assertGreater(points[:, 2].min(), .75)


class LauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        guide = (ROOT / "docs/guide/agents.md").read_text(encoding="utf-8").split("## Command line")[1]
        shirt, setup, tail = re.findall(r"```sh\n(.*?)```", guide, re.S)
        cls.examples = [shirt, tail]
        args = shlex.split(setup)[1:]
        subprocess.run([bpy.app.binary_path, *args[:-1], ROOT / args[-1]], cwd=cls.folder, check=True)
        for line, data in zip(cls.examples, re.findall(r"```json\n(.*?)```", guide, re.S), strict=True):
            (cls.folder / shlex.split(line)[-1]).write_text(data, encoding="utf-8")

    def invoke(self, *args, status=0):
        proc = subprocess.run([LAUNCHER, *args], cwd=self.folder, capture_output=True, text=True,
                              env=dict(os.environ, BLENDER=bpy.app.binary_path))
        self.assertEqual(proc.returncode, status, proc.stderr + proc.stdout[-1000:])
        return json.loads(proc.stdout)

    def test_calls_started_together_each_get_their_reply(self):
        env = dict(os.environ, BLENDER=bpy.app.binary_path)
        calls = [subprocess.Popen([LAUNCHER, "help", "--json"], cwd=self.folder, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, env=env) for _ in range(3)]
        replies = [(call.communicate(), call.returncode) for call in calls]
        for (out, err), status in replies:
            self.assertEqual(status, 0, err)
            self.assertIn("commands", json.loads(out))

    @unittest.skipUnless(hasattr(os, "openpty"), "Needs a pseudo-terminal")
    def test_terminal_failure_shows_only_the_short_report(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        # On macOS closing the last slave can discard unread output.
        self.addCleanup(os.close, slave)
        os.set_blocking(master, False)
        proc = subprocess.run([LAUNCHER, "simulate"], cwd=self.folder, stdout=slave, stderr=subprocess.PIPE,
                              text=True, env=dict(os.environ, BLENDER=bpy.app.binary_path))
        self.assertEqual(proc.returncode, 1, proc.stderr)
        text = os.read(master, 4096).decode()
        self.assertTrue(text.startswith("[refused]"), text)
        self.assertEqual(len(text.splitlines()), 2)
        self.assertNotIn("[refused]", proc.stderr)

    def test_reply_file_preserves_console_and_redirected_output_modes(self):
        output = self.folder / "console.txt"
        command = [bpy.app.binary_path, "-b", "--factory-startup", "--python-exit-code", "3",
                   "-P", ROOT / "scripts/designblender_cli.py", "--", "simulate"]
        for console, args in (("1", []), ("1", ["--json"]), ("", [])):
            with self.subTest(console=console, args=args):
                env = dict(os.environ, DESIGNBLENDER_CLI_OUTPUT=str(output), DESIGNBLENDER_CLI_TTY=console)
                proc = subprocess.run([*command, *args], cwd=self.folder, capture_output=True, text=True, env=env)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                text = output.read_text(encoding="utf-8")
                if console and not args:
                    self.assertTrue(text.startswith("[refused]"), text)
                    self.assertEqual(len(text.splitlines()), 2)
                else:
                    self.assertEqual(json.loads(text)["problems"][0]["code"], "refused")
                self.assertEqual("[refused]" in proc.stderr, not console and not args)

    def draft(self, name, example):
        job = json.loads((self.folder / f"build/{example}.json").read_text())
        source = job["body"]
        if source.startswith("mannequin:"):
            body = self.invoke("session", name, "body.use", "--mannequin", source.removeprefix("mannequin:"))
            self.assertEqual(body["result"]["name"], "Female")
        else:
            self.invoke("session", name, "body.use", "build/" + source)
        placement = job["placement"]
        if isinstance(placement, dict):
            (self.folder / "placement.json").write_text(json.dumps(placement))
            placement = "@placement.json"
        args = ["--placement", placement]
        if "measurements" in job:
            (self.folder / "measurements.json").write_text(json.dumps(job["measurements"]))
            args.extend(["--measurements", "@measurements.json"])
        self.invoke("session", name, "new", job["starter"], *args)
        (self.folder / "operations.json").write_text(json.dumps(job["edits"]))
        return self.invoke("session", name, "edit", "@operations.json")["result"]["document"]

    def test_sample_animal_coordinates(self):
        placement = json.loads((self.folder / "build/tail.json").read_text())["placement"]
        np.testing.assert_allclose([placement["start"], placement["end"]], odd_avatars.four_legs().parts["tail"])
        with bpy.data.libraries.load(str(self.folder / "build/animal.blend")) as (_, loaded):
            loaded.objects = ["Animal"]
        animal, = loaded.objects
        self.addCleanup(bpy.data.batch_remove, [animal, animal.data])
        points = np.array([v.co[:] for v in animal.data.vertices])
        self.assertEqual(len(points), 11888)
        rounded = np.rint(points * 1e5).astype("<i4")
        self.assertEqual(hashlib.sha256(rounded.tobytes()).hexdigest(),
                         "26479d994c500fb7c8a1882c4504fbcb51ae4491578f92eac11f214a0c2757e3")

    def test_guide_and_button_shirt_write_to_different_folders(self):
        path = self.folder / shlex.split(self.examples[0])[-1]
        guide = json.loads(path.read_text())
        shirt = cli.run(["spec.template", "shirt"])[1]
        self.assertNotEqual(path.parent / guide["output"], self.folder / shirt["output"])

    def test_guide_builds(self):
        self.assertEqual(len(self.examples), 2)
        for line in self.examples:
            _, command, path = shlex.split(line)
            report = self.invoke(command, path)
            folder = (self.folder / path).with_suffix("")
            self.assertEqual(json.loads((folder / "report.json").read_text()), report)
            self.assertTrue(report["result"]["use_body"]["closed"])
            self.assertFalse(report["result"]["use_body"]["repairs"])
            self.assertTrue(report["result"]["simulate"]["settled"])
            self.assertTrue(report["result"]["measure"]["girths"][0]["complete"])
            for view in ("front", "side", "back", "three_quarter", "pattern"):
                self.assertTrue((folder / (view + ".png")).read_bytes().startswith(b"\x89PNG"))
            cloth = sansar_v3_check.check((folder / "cloth.glb").read_bytes())["extensions"]["SANSAR_cloth"]
            self.assertGreater(cloth["particleCount"], 0)

    def test_failed_job_stops_and_reports(self):
        spec = json.loads((self.folder / "build/tail.json").read_text())
        spec.update(output="failed", simulate=dict(max_steps=1))
        (self.folder / "build/short.json").write_text(json.dumps(spec))
        reply = self.invoke("build", "build/short.json", status=1)
        self.assertEqual(reply["stage"], "simulate")
        self.assertEqual(reply["problems"][0]["code"], "step_limit")
        self.assertNotIn("check", reply["result"])
        self.assertEqual(reply, json.loads((self.folder / "build/failed/report.json").read_text()))

    def test_timeout_details_reach_the_terminal_and_build_report(self):
        spec = json.loads((self.folder / "build/shirt.json").read_text())
        spec.update(output="timeout", simulate=dict(timeout_s=.0001))
        (self.folder / "build/short-time.json").write_text(json.dumps(spec))
        args = ["build", "build/short-time.json"]
        proc = subprocess.run([LAUNCHER, *args], cwd=self.folder, capture_output=True, text=True,
                              env=dict(os.environ, BLENDER=bpy.app.binary_path))
        self.assertEqual(proc.returncode, 1, proc.stderr)
        reply = json.loads(proc.stdout)
        row, = reply["problems"]
        self.assertEqual(row["code"], "timeout")
        self.assertEqual(row["values"]["steps"], reply["result"]["simulate"]["steps"])
        self.assertTrue(row["where"]["seams"])
        self.assertIn(row["values"]["seam_gaps"][0]["seam"], row["message"])
        self.assertIn(f"[timeout] {row['message']}\n  {row['fix']}", proc.stderr)
        structured = self.invoke(*args, "--json", status=1)
        self.assertEqual(structured, json.loads((self.folder / "build/timeout/report.json").read_text()))
        self.assertEqual(structured["problems"][0]["values"]["timeout_s"], .0001)

    def test_rebuild_tail_document_keeps_placement(self):
        self.draft("band", "tail")
        job = dict(body="build/animal.blend", document="band/document.json", facing="+X",
                   render=dict(views="side", size=128))
        (self.folder / "rebuild.json").write_text(json.dumps(job))
        reply = self.invoke("build", "rebuild.json")
        self.assertTrue(reply["result"]["measure"]["girths"][0]["complete"])
        points = Cloth((self.folder / "rebuild/cloth.glb").read_bytes()).positions
        self.assertLess(points[:, 1].max(), -.5)
        self.assertLess(np.abs(points[:, 0]).max(), .1)
        self.assertAlmostEqual(points[:, 2].mean(), .598, delta=.01)
        (self.folder / "band/document.json").write_text("{}")
        rejected = self.invoke("build", "rebuild.json", status=2)
        self.assertIn("differs", rejected["problems"][0]["message"])
        self.assertNotIn("export_sansar", rejected["result"] or {})

    def test_direct_build_ignores_loaded_garment(self):
        self.draft("sloping", "tail")
        document = self.draft("horizontal", "shirt")
        spec = dict(body="mannequin:female", document=document, render=dict(views="front", size=64))
        (self.folder / "direct.json").write_text(json.dumps(spec))
        result = self.folder / "response.json"
        base = [bpy.app.binary_path, "-b", "--factory-startup", "--disable-autoexec", "sloping/scene.blend",
                "--python-exit-code", "3", "-P", ROOT / "scripts/designblender_cli.py", "--"]

        def direct(*args, status=0):
            proc = subprocess.run([*base, *args], cwd=self.folder,
                                  env=dict(os.environ, DESIGNBLENDER_CLI_OUTPUT=str(result)))
            self.assertEqual(proc.returncode, status)
            return json.loads(result.read_text())

        self.assertEqual(len(direct("get")["result"]["pieces"]), 4)
        error = direct("export", "sloping/scene.blend", "-Y", status=2)
        self.assertIn("overwrite", error["problems"][0]["message"])
        reply = direct("build", "direct.json")
        self.assertIn("origin", " ".join(reply["warnings"]))
        girth = reply["result"]["measure"]["girths"][0]
        self.assertTrue(girth["complete"])
        self.assertEqual(girth["section"]["normal"], [0, 0, 1])

    def test_edit_preserves_workspace_and_editor(self):
        self.invoke("session", "layout", "new", "tube")
        path = str(self.folder / "layout/scene.blend")
        self.addCleanup(bpy.ops.wm.read_factory_settings, use_empty=True)
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=True, use_scripts=False)
        bpy.context.workspace.name = "Custom fit"
        next(area for area in bpy.context.screen.areas if area.type == "VIEW_3D").type = "TEXT_EDITOR"
        bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
        (self.folder / "spacing.json").write_text('[{"op":"set_particle_distance","distance":0.059}]')
        self.invoke("session", "layout", "edit", "@spacing.json")
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=True, use_scripts=False)
        self.assertEqual(bpy.context.workspace.name, "Custom fit")
        self.assertIn("TEXT_EDITOR", [area.type for area in bpy.context.screen.areas])

    def test_failed_snapshot_does_not_commit_scale(self):
        before = self.invoke("session", "scale", "new", "tube")["result"]["document"]
        document = self.folder / "scale/document.json"
        document.rename(document.with_suffix(".old"))
        document.mkdir()
        (self.folder / "scale.json").write_text('[{"op":"scale_garment","factor":1.1}]')
        failed = self.invoke("session", "scale", "edit", "@scale.json", status=2)
        self.assertFalse(failed["artifacts"])
        self.assertEqual(self.invoke("session", "scale", "get")["result"]["document"], before)

    def test_second_draft_warns_about_collisions(self):
        self.invoke("session", "layers", "new", "tube")
        again = self.invoke("session", "layers", "new", "tube")
        self.assertIn("block simulation", " ".join(again["warnings"]))
        self.assertIn("new folder", cli.run(["help", "session"])[1])

    def test_session_across_processes(self):
        document = self.draft("fit", "shirt")
        self.assertEqual(document, json.loads((self.folder / "fit/document.json").read_text()))
        scene = self.folder / "fit/scene.blend"
        before = scene.read_bytes()
        limit = self.invoke("session", "fit", "simulate", "--max-steps", "1", status=1)
        self.assertEqual(limit["problems"][0]["code"], "step_limit")
        self.assertIn("previous pose", limit["problems"][0]["fix"])
        self.assertEqual(limit["problems"][0]["values"]["steps"], 1)
        self.assertTrue(limit["problems"][0]["where"]["seams"])
        self.assertEqual(scene.read_bytes(), before)
        self.assertTrue(self.invoke("session", "fit", "simulate")["result"]["settled"])
        self.invoke("session", "fit", "render", "--views", "front", "--size", "128")
        self.assertTrue((self.folder / "front.png").exists())
        self.invoke("session", "fit", "export", "fit/scene.blend", "-Y", status=2)
        reply = self.invoke("session", "fit", "export", "shirt.glb", "-Y", "--part-budget", "1")
        report = reply["result"]["part_triangles"]
        garment, = report["garments"]
        self.assertEqual(garment["budget"], 1)
        self.assertEqual((garment["triangles"], report["total"], garment["items"]), (0, 0, []))
        self.invoke("session", "fit", "export", "jacket.glb", "-Y", "--body-gap-mm", "8", "--hold-without-stitches")
        for name, gap in (("shirt", None), ("jacket", .008)):
            cloth = sansar_v3_check.check((self.folder / (name + ".glb")).read_bytes())["extensions"]["SANSAR_cloth"]
            self.assertEqual({f.get("contactDistance") for f in cloth["fabrics"]}, {gap})
        self.invoke("session", "fit", "export", "far.glb", "-Y", "--body-gap-mm", "60", status=2)
        self.assertFalse((self.folder / "far.glb").exists())
        self.assertIn("help", self.invoke("new", "missing", status=2)["problems"][0]["fix"])
