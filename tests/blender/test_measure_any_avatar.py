# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import measure_any_avatar as measurement


class MeasureAvatarTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name)
        self.path = self.output / "test body.obj"
        # Exercise both reads without building the benchmark mesh in each test.
        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=5)
        self.sphere = bpy.context.object
        self.enterContext(patch.object(measurement, "sphere", return_value=self.sphere))

    def test_translated_body_saves_both_timings_without_cutting(self):
        self.path.write_text("v 2 0 0\nv 3 0 0\nv 2 1 0\nv 2 0 1\n"
                             "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
        measurement.measure(self.path, self.output)
        timings = json.loads((self.output / "any-avatar-times.json").read_text())
        self.assertEqual([(t["case"], t["vertices"], t["closed"]) for t in timings],
                         [("reference", 4, True), ("200k", len(self.sphere.data.vertices), True)])
        self.assertFalse((self.output / "male_cut.npz").exists())

    def test_reference_digest_still_makes_the_neck_and_wrist_cut(self):
        self.path.write_text("v 0 0 0\nv .5 0 0\nv 0 1 0\nv 0 0 1\nv 0 0 2\nv -.8 0 0\nv .8 0 0\n"
                             "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with patch.object(measurement, "MALE_SHA256", digest):
            measurement.measure(self.path, self.output)
        with np.load(self.output / "male_cut.npz") as cut:
            np.testing.assert_array_equal(cut["positions"], [[0, 0, 0], [.5, 0, 0], [0, 1, 0], [0, 0, 1]])
            self.assertEqual(cut["triangles"].shape, (4, 3))

    def test_documented_command_reports_failed_measurement(self):
        self.path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 0\n")
        guide = (measurement.ROOT / "tests/fixtures/README.md").read_text(encoding="utf-8")
        args = shlex.split(guide.split("```sh\n")[1].split("```")[0])
        result = subprocess.run([bpy.app.binary_path, *args[1:-1], self.path], cwd=measurement.ROOT,
                                capture_output=True, text=True)
        self.assertIn("Invalid vertex index 0", result.stdout + result.stderr)
        self.assertEqual(result.returncode, 1)
