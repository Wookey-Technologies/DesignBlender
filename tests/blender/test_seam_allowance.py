# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import fabric_panels, finished_mesh, pattern_editor, pattern_files, sansar_export, seam_allowance_tools, shape_object, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, meshing, seam_allowance as sa
from small_details import pattern
from test_finished_mesh import evaluated


class AllowanceBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.g = document.new_garment('Allowance')
        self.g.particle_distance = .04
        self.p = editing.add_rectangle(self.g, 'Cloth', (0, 0), (.3, .4))
        self.p.placement = document.Placement(location=(0, 0, 1))
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root

    def context(self):
        return bpy.context.temp_override(area=self.area, region=next(r for r in self.area.regions if r.type == 'WINDOW'))

    def test_fields_use_selected_unit_keep_mixed_and_restore_exact_snapshot(self):
        q = editing.add_rectangle(self.g, 'Other', (.5, 0), (.8, .4))
        self.p.seam_allowance = .0123456789123; q.seam_allowance = .02
        self.p.outline[0].seam_allowance = 0
        store.save(self.root, self.g)
        state.selection.update([self.p.id, q.id, self.p.outline[0].id, self.p.outline[1].id])
        settings = bpy.context.scene.designblender_allowance
        for unit, size in [('MM', .001), ('CM', .01), ('IN', .0254)]:
            bpy.context.scene.designblender.unit = unit
            fabric_panels._forget_field_edit()
            original = settings.piece
            before = self.root[store.PROPERTY]
            settings.piece = .5
            self.assertAlmostEqual(store.load(self.root).pieces[0].seam_allowance, .5 * size)
            self.assertAlmostEqual(store.load(self.root).pieces[1].seam_allowance, .5 * size)
            settings.piece = original
            self.assertEqual(self.root[store.PROPERTY], before)
            fabric_panels._forget_field_edit()
            original = settings.edge
            settings.edge = .25
            for e in store.load(self.root).pieces[0].outline[:2]:
                self.assertAlmostEqual(e.seam_allowance, .25 * size)
            settings.edge = original
            self.assertEqual(self.root[store.PROPERTY], before)

    def test_reset_is_one_undo_step_with_redo(self):
        self.p.seam_allowance = .01; self.p.outline[0].seam_allowance = 0
        store.save(self.root, self.g)
        before = self.root[store.PROPERTY]
        state.selection.add(self.p.outline[0].id)
        with self.context():
            bpy.ops.ed.undo_push(message='Before allowance reset')
            self.assertEqual(bpy.ops.designblender.reset_edge_allowance('EXEC_DEFAULT', True), {'FINISHED'})
            self.assertIsNone(state.garment(bpy.context).pieces[0].outline[0].seam_allowance)
            bpy.ops.ed.undo()
            self.assertEqual(state.root(bpy.context)[store.PROPERTY], before)
            bpy.ops.ed.redo()
            self.assertIsNone(state.garment(bpy.context).pieces[0].outline[0].seam_allowance)

    def test_save_reload_and_pattern_file_operators_preserve_values(self):
        self.p.seam_allowance = .01
        self.p.outline[0].seam_allowance = 0; self.p.outline[1].seam_allowance = .015
        store.save(self.root, self.g)
        name, before = self.root.name, self.root[store.PROPERTY]
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as folder:
            path = str(Path(folder, 'allowance.blend'))
            bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
            self.root = bpy.data.objects[name]
            self.assertEqual(self.root[store.PROPERTY], before)
            for ext, codec in [('svg', pattern_files.pattern_svg), ('dxf', pattern_files.pattern_dxf)]:
                path = str(Path(folder, 'allowance.' + ext))
                pattern_files.export_file(bpy.context, path, codec)
                pattern_files.import_file(bpy.context, path, codec)
                q = store.load(self.root).pieces[-1]
                self.assertEqual(q.seam_allowance, .01)
                self.assertEqual([e.seam_allowance for e in q.outline], [0, .015, None, None])

    def test_drawing_is_thin_distinct_and_invalid_allowance_is_a_message(self):
        self.p.seam_allowance = .01
        drawing = pattern_editor.build(self.g, set(), None)
        cutting = [(p, w) for p, w, color in drawing.lines if color == pattern_editor._CUTTING]
        self.assertEqual(len(cutting), 1)
        self.assertEqual(cutting[0][1], 1)
        self.assertEqual(cutting[0][0].ndim, 3)
        self.assertNotEqual(pattern_editor._CUTTING, pattern_editor._OUTLINE)
        bad = pattern('step', .01); bad.pieces[0].seam_allowance = .02
        drawing = pattern_editor.build(bad, set(), None)
        self.assertIn('seam allowance is too large', drawing.allowance_messages[bad.pieces[0].id])
        self.assertIn('edge-', drawing.allowance_messages[bad.pieces[0].id])

    def test_mesh_solver_finished_surface_and_sansar_bytes_are_identical(self):
        before_mesh = meshing.build(self.g, cdt)
        cloth = shape_object.sync(self.root, self.g)
        original_data = cloth.data
        before_shape = shape_object.read(cloth)
        before_input = solver.cloth_input(self.g, before_mesh, before_shape.positions)[0]
        first = solver.backend().start(before_input)
        try:
            for _ in range(30):
                first.step(1 / 120)
            before_simulation = first.positions().copy()
        finally:
            first.close()
        finished_mesh.create(self.root, self.g)
        before_finished = evaluated(finished_mesh.find(self.root))
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as folder:
            path = str(Path(folder, 'allowance.glb'))
            sansar_export.export(bpy.context, self.root, path)
            before_export = Path(path).read_bytes()
            self.p.seam_allowance = .5
            self.p.outline[0].seam_allowance = 0; self.p.outline[2].seam_allowance = .015
            store.save(self.root, self.g)
            after_mesh = meshing.build(self.g, cdt)
            self.assertEqual(shape_object.topology_stamp(before_mesh), shape_object.topology_stamp(after_mesh))
            np.testing.assert_array_equal(before_mesh.rest, after_mesh.rest)
            np.testing.assert_array_equal(before_mesh.triangles, after_mesh.triangles)
            self.assertIs(shape_object.find(self.root).data, original_data)
            np.testing.assert_array_equal(shape_object.read(cloth).positions, before_shape.positions)
            data = solver.cloth_input(self.g, after_mesh, before_shape.positions)[0]
            second = solver.backend().start(data)
            try:
                for _ in range(30):
                    second.step(1 / 120)
                np.testing.assert_array_equal(second.positions(), before_simulation)
            finally:
                second.close()
            finished_mesh.create(self.root, self.g)
            after_finished = evaluated(finished_mesh.find(self.root))
            np.testing.assert_array_equal(before_finished[0], after_finished[0])
            self.assertEqual(before_finished[1:], after_finished[1:])
            sansar_export.export(bpy.context, self.root, path)
            self.assertEqual(Path(path).read_bytes(), before_export)
