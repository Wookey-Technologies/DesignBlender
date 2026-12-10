# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest

import bpy

from designblender.blender import store
from designblender.core.document import DocumentError
from samples import two_panels


class StoreTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def root(self):
        # Undo and file loading replace every object, so look it up each time.
        (root,) = store.roots(bpy.context.scene)
        return root

    def set_grain(self, value, undo_message=None):
        garment = store.load(self.root())
        garment.pieces[0].grain = value
        store.save(self.root(), garment, undo_message)

    def grain(self):
        return store.load(self.root()).pieces[0].grain

    def test_undo_and_redo(self):
        bpy.ops.ed.undo_push(message="Start")
        store.create(bpy.context, two_panels())
        bpy.ops.ed.undo_push(message="Create")
        for value in (1.0, 2.0):
            self.set_grain(value, undo_message="Turn grain")

        self.assertEqual(bpy.ops.ed.undo(), {"FINISHED"})
        self.assertEqual(self.grain(), 1.0)
        bpy.ops.ed.undo()
        self.assertEqual(self.grain(), 0.0)
        bpy.ops.ed.undo()
        self.assertEqual(store.roots(bpy.context.scene), [])
        for expected in (0.0, 1.0, 2.0):
            self.assertEqual(bpy.ops.ed.redo(), {"FINISHED"})
            self.assertEqual(self.grain(), expected)

    def test_save_and_reopen(self):
        garment = two_panels()
        garment.name = "T-shirt é 服"
        store.create(bpy.context, garment)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "garment.blend")
            bpy.ops.wm.save_as_mainfile(filepath=path)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            self.assertEqual(store.roots(bpy.context.scene), [])
            bpy.ops.wm.open_mainfile(filepath=path)
            self.assertEqual(store.load(self.root()), garment)

    def test_invalid_document_changes_nothing(self):
        garment = two_panels()
        store.create(bpy.context, garment)
        bad = two_panels()
        bad.default_fabric = "missing"
        with self.assertRaises(DocumentError):
            store.save(self.root(), bad)
        with self.assertRaises(DocumentError):
            store.create(bpy.context, bad)
        self.assertEqual(store.load(self.root()), garment)
