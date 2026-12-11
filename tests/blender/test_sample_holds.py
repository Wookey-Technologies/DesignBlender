# SPDX-License-Identifier: Apache-2.0
"""Editable samples keep the original band frames after reopening."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import hold_record, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import document, meshing
from held_bands import rotation, skirt

SAMPLES = Path(__file__).resolve().parents[2] / 'test-garments'
spec = importlib.util.spec_from_file_location('sample_verify', SAMPLES / 'verify.py')
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)
from build import record_drape, save_cloth_document


class SampleHeldFramesTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_builder_saves_original_frames_with_the_finished_shape(self):
        garment, mesh, data, body = skirt()
        final = data.positions @ rotation(20).T - (.001, .001, .002)
        root = store.create(bpy.context, garment)
        # Both a new drape and --from-drape reach this recording step with
        # the initial solver data and the final cloth positions.
        record_drape(root, garment, mesh, data, body, final, True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.blend'
            save_cloth_document(path, root, mesh)
            bpy.ops.wm.open_mainfile(filepath=str(path))
        root, = store.roots(bpy.context.scene)
        cloth = shape_object.find(root)
        positions = shape_object.read(cloth).positions
        np.testing.assert_allclose(positions, final, atol=1e-7, rtol=0)
        continued, _ = solver.cloth_input(garment, mesh, positions)
        self.assertFalse(np.allclose(continued.holds[0].reference, data.holds[0].reference))
        hold_record.read(cloth, hold_record.key(garment, mesh, body), continued)
        for actual, original in zip(continued.holds, data.holds):
            np.testing.assert_array_equal(actual.reference, original.reference)
            np.testing.assert_array_equal(actual.across, original.across)

    def test_delivered_scenes_restore_the_original_frames_and_manifest(self):
        for path in sorted(SAMPLES.glob('*.garment.json')):
            with self.subTest(sample=path.name):
                garment = document.loads(path.read_text())
                mesh = meshing.build(garment, cdt)
                base = path.with_suffix('').with_suffix('')
                bpy.ops.wm.open_mainfile(filepath=str(base.with_suffix('.blend')))
                root, = store.roots(bpy.context.scene)
                holds = json.loads(base.with_suffix('.holds.json').read_text())
                verify.check_held_frames(shape_object.find(root), garment, mesh, holds)

    def test_verifier_rejects_missing_changed_or_stale_frames(self):
        base = SAMPLES / 'short-skirt-male'
        garment = document.loads(base.with_suffix('.garment.json').read_text())
        mesh = meshing.build(garment, cdt)
        holds = json.loads(base.with_suffix('.holds.json').read_text())
        bpy.ops.wm.open_mainfile(filepath=str(base.with_suffix('.blend')))
        root, = store.roots(bpy.context.scene)
        cloth = shape_object.find(root)
        original = cloth.data['designblender_held_frames'].to_dict()
        for field in (None, 'references', 'across', 'positions'):
            with self.subTest(field=field):
                cloth.data['designblender_held_frames'] = original
                if field is None:
                    del cloth.data['designblender_held_frames']
                else:
                    cloth.data['designblender_held_frames'][field][0] += .1
                with self.assertRaises(AssertionError):
                    verify.check_held_frames(cloth, garment, mesh, holds)


if __name__ == '__main__':
    unittest.main()
