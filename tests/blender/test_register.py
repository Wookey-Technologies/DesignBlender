# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy

import designblender


class RegisterTest(unittest.TestCase):
    def test_register_twice(self):
        operators = ["designblender.grab_cloth", "designblender.stop_simulation"]

        def bindings():
            return sorted(item.idname for keymap in bpy.context.window_manager.keyconfigs.addon.keymaps
                          for item in keymap.keymap_items if item.idname in operators)

        for _ in range(2):
            designblender.register()
            try:
                self.assertEqual(bindings(), operators)
            finally:
                designblender.unregister()
            self.assertEqual(bindings(), [])
