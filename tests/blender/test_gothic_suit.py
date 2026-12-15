# SPDX-License-Identifier: Apache-2.0
"""Check the five cuts and start a short drape without waiting for a full fitting."""

from collections import Counter
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import bpy

import designblender
from designblender import api
from designblender.blender import fabric_look, fabric_maps, hardware_mesh, outfit, store
from designblender.core import buttons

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
