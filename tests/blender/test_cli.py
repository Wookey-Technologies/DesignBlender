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

from designblender import api
from designblender.blender import cli
from designblender.export import sansar, sansar_v2_check
from sansar_file import Cloth

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / ("scripts/designblender.cmd" if os.name == "nt" else "scripts/designblender")


class CommandTest(unittest.TestCase):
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
        self.assertEqual(shirt["measurements"], {"ease": .14, "shaping": 0})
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
        with bpy.data.libraries.load(str(self.folder / "build/animal.blend")) as (_, loaded):
            loaded.objects = ["Animal"]
        animal, = loaded.objects
        self.addCleanup(bpy.data.batch_remove, [animal, animal.data])
        points = np.array([v.co[:] for v in animal.data.vertices])
        self.assertEqual(len(points), 11888)
        rounded = np.rint(points * 1e5).astype("<i4")
        self.assertEqual(hashlib.sha256(rounded.tobytes()).hexdigest(),
                         "26479d994c500fb7c8a1882c4504fbcb51ae4491578f92eac11f214a0c2757e3")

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
            cloth = sansar_v2_check.check((folder / "cloth.glb").read_bytes())["extensions"]["SANSAR_cloth"]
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
        self.assertEqual(scene.read_bytes(), before)
        self.assertTrue(self.invoke("session", "fit", "simulate")["result"]["settled"])
        self.invoke("session", "fit", "render", "--views", "front", "--size", "128")
        self.assertTrue((self.folder / "front.png").exists())
        self.invoke("session", "fit", "export", "fit/scene.blend", "-Y", status=2)
        self.invoke("session", "fit", "export", "shirt.glb", "-Y")
        self.assertIn("help", self.invoke("new", "missing", status=2)["problems"][0]["fix"])
