# SPDX-License-Identifier: Apache-2.0
"""The sample pattern can be rebuilt without Blender, bodies or the network."""
import importlib.util
from pathlib import Path
import unittest

from designblender.core import document, sewing

SOURCE = Path(__file__).resolve().with_name('recipes.py')
spec = importlib.util.spec_from_file_location('garment_recipes', SOURCE)
recipes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipes)


class TestGarmentsPatternTest(unittest.TestCase):
    def test_hood_has_a_curved_crown_and_matching_neck(self):
        garment = recipes.finish(recipes.hoodie(), 'hoodie')
        hood = garment.pieces[-2:]
        self.assertEqual(len(hood[0].outline),4)
        self.assertTrue(all(edge.start_handle is not None for edge in hood[0].outline))
        for seam in garment.seams[-3:]:
            self.assertAlmostEqual(sewing.side_length(garment,seam.a),sewing.side_length(garment,seam.b),delta=2e-5)
        self.assertFalse(garment.attachments)

    def test_short_skirt_has_a_sewn_waistband_and_matching_gores(self):
        garment = recipes.finish(recipes.skirt(), 'short-skirt')
        document.validate(garment)
        self.assertEqual(document.dumps(garment), document.dumps(recipes.finish(recipes.skirt(), 'short-skirt')))
        self.assertEqual(len(garment.pieces), 8)
        self.assertEqual(len(garment.seams), 12)
        self.assertEqual(garment.attachments[0].region, 'waist')
        self.assertEqual(len(garment.attachments[0].spans), 4)
        for seam in garment.seams:
            self.assertAlmostEqual(sewing.side_length(garment, seam.a), sewing.side_length(garment, seam.b), delta=2e-5)


if __name__ == '__main__':
    unittest.main()
