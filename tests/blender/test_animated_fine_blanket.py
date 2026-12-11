# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy

import designblender
from animated_outfit import keep_still, prepare, record_alone


class AnimatedFineBlanketTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_a_fine_band_follows_a_cached_blanket(self):
        roots, target, data, _ = prepare('blanket', frames=7, fps=24, spacing=.015, alone=True)
        record_alone(roots[0])
        keep_still(roots, target, data)
