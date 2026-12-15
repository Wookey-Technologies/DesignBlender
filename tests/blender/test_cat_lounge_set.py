# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import bpy

import designblender
from designblender import api
from designblender.export import sansar_v2_check


class CatLoungeSetTest(unittest.TestCase):
    def test_preview_bodice(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        script = Path(__file__).resolve().parents[2] / "examples/cat-lounge-set/build.py"
        with patch.object(sys, "path", sys.path.copy()):
            example = runpy.run_path(str(script))

        with tempfile.TemporaryDirectory() as folder:
            images = example["art"].make(Path(folder))
            example["require"](api.use_body(mannequin="female"))
            corset = example["corset"]()
            corset.particle_distance = .03
            root = example["drape"](corset, images, "Preview")
            path = Path(folder) / "corset.glb"
            example["export"](root, path)
            gltf = sansar_v2_check.check(path.read_bytes())
            cloth = gltf["extensions"]["SANSAR_cloth"]
            self.assertEqual(cloth["schemaVersion"], 2)
            self.assertEqual(len(gltf["images"]), 3)
            self.assertTrue(cloth["attachments"])
