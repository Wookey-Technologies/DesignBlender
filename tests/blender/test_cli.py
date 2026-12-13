# SPDX-License-Identifier: Apache-2.0
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import unittest

import bpy

from designblender import api
from designblender.blender import cli
from designblender.export import sansar_v2_check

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


class LauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        guide = (ROOT / "docs/guide/agents.md").read_text(encoding="utf-8").split("## Command line")[1]
        setup, *cls.examples = re.findall(r"```sh\n(.*?)```", guide, re.S)
        args = shlex.split(setup)[1:]
        subprocess.run([bpy.app.binary_path, *args[:-1], ROOT / args[-1]], cwd=cls.folder, check=True)
        for line, data in zip(cls.examples, re.findall(r"```json\n(.*?)```", guide, re.S), strict=True):
            (cls.folder / shlex.split(line)[-1]).write_text(data, encoding="utf-8")

    def invoke(self, *args, status=0):
        proc = subprocess.run([LAUNCHER, *args], cwd=self.folder, capture_output=True, text=True,
                              env=dict(os.environ, BLENDER=bpy.app.binary_path))
        self.assertEqual(proc.returncode, status, proc.stderr + proc.stdout[-1000:])
        return json.loads(proc.stdout)

    def test_guide_builds(self):
        self.assertEqual(len(self.examples), 2)
        for line in self.examples:
            _, command, path = shlex.split(line)
            report = self.invoke(command, path)
            folder = (self.folder / path).with_suffix("")
            self.assertEqual(json.loads((folder / "report.json").read_text()), report)
            self.assertTrue(report["result"]["simulate"]["settled"])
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

    def test_session_across_processes(self):
        job = json.loads((self.folder / "build/shirt.json").read_text())
        self.invoke("session", "fit", "body.use", "build/person.blend")
        self.invoke("session", "fit", "new", job["starter"], "--placement", job["placement"])
        (self.folder / "edits.json").write_text(json.dumps(job["edits"]))
        edited = self.invoke("session", "fit", "edit", "@edits.json")
        self.assertEqual(edited["result"]["document"], json.loads((self.folder / "fit/document.json").read_text()))
        self.assertTrue(self.invoke("session", "fit", "simulate")["result"]["settled"])
        self.invoke("session", "fit", "render", "--views", "front", "--size", "128")
        self.assertTrue((self.folder / "front.png").exists())
        self.invoke("session", "fit", "export", "shirt.glb", "-Y")
        self.assertIn("help", self.invoke("new", "missing", status=2)["problems"][0]["fix"])
