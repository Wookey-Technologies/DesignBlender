# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import unittest


class GuideTest(unittest.TestCase):
    def test_shirt_renders_omit_blender_source_filename(self):
        images = Path(__file__).resolve().parents[2] / 'docs' / 'guide' / 'images'
        for view in ('collar', 'front'):
            data = (images / f'shirt-{view}.jpg').read_bytes()
            self.assertFalse(b'Blender:File:' in data, view)

    def test_skirt_renders_omit_blender_source_filename(self):
        images = Path(__file__).resolve().parents[2] / 'docs' / 'guide' / 'images'
        for view in ('paths', 'room', 'closed'):
            data = (images / f'skirt-zip-{view}.png').read_bytes()
            self.assertFalse(b'tEXtFile\0' in data, view)
