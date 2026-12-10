# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest

import bpy

import designblender
from designblender.blender import pattern_files, state, store
from designblender.core import document, editing, pattern_dxf, pattern_svg
from designblender.core.pattern_files import PatternError


class PatternFilesTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.folder = tempfile.TemporaryDirectory(dir=os.getcwd())
        self.addCleanup(self.folder.cleanup)
        self.garment = document.new_garment("Pattern files")
        editing.add_rectangle(self.garment, "Front", (0, 0), (.4, .6))
        editing.add_ellipse(self.garment, "Back", (.5, 0), (.9, .6))

    def path(self, name):
        return os.path.join(self.folder.name, name)

    def activate(self):
        root = store.create(bpy.context, self.garment)
        bpy.context.scene.designblender.garment = root
        return root

    def test_all_and_selected_exports_for_each_operator(self):
        self.activate()
        state.selection.add(self.garment.pieces[1].id)
        for extension, codec in (("dxf", pattern_dxf), ("svg", pattern_svg)):
            op = getattr(bpy.ops.designblender, f"export_{extension}_pattern")
            for selected, count in ((False, 2), (True, 1)):
                path = self.path('export.' + extension)
                self.assertEqual(op(filepath=path, selected=selected), {'FINISHED'})
                with open(path) as stream:
                    result = codec.loads(stream.read())
                self.assertEqual(len(result.pieces), count)
                if selected:
                    self.assertEqual(result.pieces[0].name, "Back")

    def test_import_new_and_existing_garment_selects_and_places(self):
        for extension, codec in (("dxf", pattern_dxf), ("svg", pattern_svg)):
            with self.subTest(extension=extension):
                bpy.context.scene.designblender.garment = None
                path = self.path('import.' + extension)
                with open(path, 'w') as stream:
                    stream.write(codec.dumps(self.garment))
                op = getattr(bpy.ops.designblender, f"import_{extension}_pattern")
                self.assertEqual(op(filepath=path), {'FINISHED'})
                first = state.garment(bpy.context)
                self.assertEqual(len(first.pieces), 2)
                self.assertEqual(state.selection, {p.id for p in first.pieces})
                self.assertEqual(op(filepath=path), {'FINISHED'})
                second = state.garment(bpy.context)
                self.assertEqual(len(second.pieces), 4)
                self.assertEqual(state.selection, {p.id for p in second.pieces[2:]})
                document.validate(second)
                right = max(editing.to_table(p, list(p.points.values()))[:, 0].max() for p in second.pieces[:2])
                left = min(editing.to_table(p, list(p.points.values()))[:, 0].min() for p in second.pieces[2:])
                self.assertGreaterEqual(left - right, .049999)

    def test_operator_errors_leave_document_selection_and_files_untouched(self):
        root = self.activate()
        before = root[store.PROPERTY]
        state.selection.add(self.garment.pieces[0].id)
        selected = state.selection.copy()
        for extension in ('svg', 'dxf'):
            path = self.path('bad.' + extension)
            with open(path, 'w') as stream:
                stream.write('truncated stranger input')
            op = getattr(bpy.ops.designblender, f"import_{extension}_pattern")
            with self.assertRaises(RuntimeError):
                op(filepath=path)
            self.assertEqual(root[store.PROPERTY], before)
            self.assertEqual(state.selection, selected)
            state.selection.clear()
            op = getattr(bpy.ops.designblender, f"export_{extension}_pattern")
            with self.assertRaises(RuntimeError):
                op(filepath=path, selected=True)
            with open(path) as stream:
                self.assertEqual(stream.read(), 'truncated stranger input')
            state.selection.update(selected)
        bpy.context.scene.designblender.garment = None
        roots_before = store.roots(bpy.context.scene)
        with self.assertRaises(RuntimeError):
            bpy.ops.designblender.import_svg_pattern(filepath=self.path('missing.svg'))
        self.assertEqual(store.roots(bpy.context.scene), roots_before)

    def test_undo_restores_existing_garment_in_one_step(self):
        self.activate()
        path = self.path('undo.svg')
        with open(path, 'w') as stream:
            stream.write(pattern_svg.dumps(self.garment))
        bpy.ops.ed.undo_push(message="Before import")
        self.assertEqual(bpy.ops.designblender.import_svg_pattern('EXEC_DEFAULT', True, filepath=path), {'FINISHED'})
        self.assertEqual(len(state.garment(bpy.context).pieces), 4)
        self.assertEqual(bpy.ops.ed.undo(), {'FINISHED'})
        self.assertEqual(len(state.garment(bpy.context).pieces), 2)
        self.assertEqual(bpy.ops.ed.redo(), {'FINISHED'})
        self.assertEqual(len(state.garment(bpy.context).pieces), 4)

    def test_new_garment_import_undo_removes_only_its_root(self):
        path = self.path('new.dxf')
        with open(path, 'w') as stream:
            stream.write(pattern_dxf.dumps(self.garment))
        bpy.ops.ed.undo_push(message="Empty scene")
        bpy.ops.designblender.import_dxf_pattern('EXEC_DEFAULT', True, filepath=path)
        self.assertEqual(len(store.roots(bpy.context.scene)), 1)
        bpy.ops.ed.undo()
        self.assertEqual(store.roots(bpy.context.scene), [])
        self.assertIsNone(state.root(bpy.context))
        bpy.ops.ed.redo()
        self.assertEqual(len(state.garment(bpy.context).pieces), 2)

    def test_registration_options_tooltips_and_menu(self):
        for cls in pattern_files._IMPORTS:
            self.assertIn('UNDO', cls.bl_options)
        for cls in pattern_files._EXPORTS:
            for loss in ('seams', 'fabrics', '3D placement', 'symmetry'):
                self.assertIn(loss, cls.__doc__)
        self.assertTrue(hasattr(bpy.types, "DESIGNBLENDER_MT_pattern_files"))
