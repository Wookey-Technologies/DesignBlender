# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
import blf
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import finished_mesh, pattern_editor, seam_view, shape_object, simulate, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, finish, meshing, sewing
from samples import two_panels


class Layout:
    def __init__(self):
        self.operator_context = 'INVOKE_DEFAULT'
        self.text = []

    def column(self, **kwargs):
        return self

    row = split = column

    def label(self, text):
        self.text.append(text)

    def prop(self, *args, **kwargs):
        pass

    def operator(self, *args, **kwargs):
        return SimpleNamespace()

    def panel(self, *_args, **_kwargs):
        return self, None


class SeamViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        designblender.register()

    @classmethod
    def tearDownClass(cls):
        designblender.unregister()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.garment = two_panels()
        self.garment.particle_distance = .05
        self.mesh = meshing.build(self.garment, cdt)
        self.root = store.create(bpy.context, self.garment)
        bpy.context.scene.designblender.garment = self.root
        self.positions = np.column_stack((self.mesh.rest, np.zeros(len(self.mesh.rest))))
        self.positions[self.mesh.vertex_piece == 1, 2] = .032
        self.obj = shape_object.show(self.root, self.mesh, self.positions)
        seam_view.begin(self.root, self.obj, self.garment, self.mesh, self.positions)
        self.display = seam_view._display
        self.context = SimpleNamespace(scene=bpy.context.scene, workspace=bpy.context.workspace,
                                       region=SimpleNamespace(type='UI', width=280),
                                       preferences=bpy.context.preferences, window_manager=bpy.context.window_manager)

    def tearDown(self):
        seam_view.clear()

    def panel_text(self):
        layout = Layout()
        simulate.DESIGNBLENDER_PT_simulate.draw(SimpleNamespace(layout=layout), self.context)
        return layout.text

    def test_lines_only_cross_open_gaps_and_use_pattern_colors(self):
        self.assertIs(seam_view.current(self.context), self.display)
        expected = [pattern_editor.seam_color(s) for s in self.garment.seams]
        np.testing.assert_allclose(self.display.colors, expected)
        self.assertGreater(len(self.display.lines), 0)
        lengths = np.linalg.norm(np.diff(self.display.lines.reshape(-1, 2, 3), axis=1), axis=2)
        self.assertTrue((lengths > .002).all())
        # Closing just some pairs removes those lines immediately.
        for chain in self.mesh.chains:
            self.positions[chain.b[:2]] = self.positions[chain.a[:2]]
        self.display.update(self.obj, self.positions, 15, 0, False)
        lengths = np.linalg.norm(np.diff(self.display.lines.reshape(-1, 2, 3), axis=1), axis=2)
        self.assertTrue((lengths > .002).all())

    def test_stopped_shape_edit_transform_document_and_undo_clear_feedback(self):
        self.display.freeze(self.root, self.obj)
        self.assertIsNotNone(seam_view.current(self.context))
        self.obj.data.vertices[0].co.z += .01
        self.obj.data.update()
        bpy.context.view_layer.update()
        self.assertIsNone(seam_view.current(self.context))
        seam_view._display = self.display
        self.display.freeze(self.root, self.obj)
        self.root.location.x += .1
        bpy.context.view_layer.update()
        self.assertIsNone(seam_view.current(self.context))
        seam_view._display = self.display
        self.display.freeze(self.root, self.obj)
        garment = store.load(self.root)
        garment.pieces[0].name = 'Edited'
        store.save(self.root, garment)
        self.assertIsNone(seam_view.current(self.context))
        seam_view._display = self.display
        simulate._before_replacing_data()
        self.assertIsNone(seam_view._display)

    def test_moved_rotated_scaled_garment_lines_are_in_world_space(self):
        self.root.matrix_world = Matrix.Translation((3, -2, .5)) @ Matrix.Rotation(.73, 4, 'X') @ Matrix.Scale(1.7, 4)
        bpy.context.view_layer.update()
        positions = shape_object.read(self.obj).positions
        self.display.update(self.obj, positions, 15, 0, False)
        pairs = self.display.measure.pairs[self.display.gaps.distances > .002]
        np.testing.assert_allclose(self.display.lines, positions[pairs].reshape(-1, 3), atol=1e-7)
        self.display.freeze(self.root, self.obj)
        self.assertIsNotNone(seam_view.current(self.context))

    def test_panel_sewing_fit_stall_and_fixed_summary_height(self):
        runner = SimpleNamespace(state='running', steps=601, step_ms=12.3456, shown_scale=.97, fit_target=1.04,
                                 tight=False, rest_scale=.97, hanging=False, sewing=True)
        operator = SimpleNamespace(size=1, frozen=False, members=[None])
        with patch.object(simulate, '_runner', runner), patch.object(simulate, '_operator', operator):
            text = self.panel_text()
            self.assertIn('Add Mannequin', text)
            self.assertIn('Sewing before gravity, step 601', ' '.join(text))
            self.assertIn('12.35 ms per step', text)
            self.assertIn('Fit: at 97%, going to 104%', text)
            self.assertIn('Sewing: 2 of 2 seams open', text)
            for step in range(0, 601, 15):
                self.display.update(self.obj, self.positions, step, 0, False)
            text = ' '.join(self.panel_text())
            self.assertIn('Front and Back seam', text)
            self.assertIn('Stopped closing at', text)
            self.assertIn('pull the cloth by hand', text)
            self.display.history.reset()
            open_height = len(self.panel_text())
            for chain in self.mesh.chains:
                self.positions[chain.b] = self.positions[chain.a]
            self.display.update(self.obj, self.positions, 615, 0, False)
            runner.sewing = False
            text = self.panel_text()
            self.assertIn('Draping, step 601', text)
            self.assertIn('12.35 ms per step', text)
            self.assertIn('All seams are closed', text)
            self.assertEqual(len(text), open_height)
            runner.hanging = True
            self.assertIn('Letting the fabric hang', self.panel_text())
            runner.hanging = False
            runner.tight = True
            self.assertIn('The garment is tight at 97%', self.panel_text())

    def test_small_unjoined_seam_names_the_pieces_and_explains_the_stall(self):
        for chain in self.mesh.chains:
            self.positions[chain.b] = self.positions[chain.a]
        chain = self.mesh.chains[0]
        self.positions[chain.b, 2] += .0002
        for step in range(0, 601, 15):
            self.display.update(self.obj, self.positions, step, 0, False)
        text = ' '.join(self.panel_text())
        self.assertNotIn('All seams are closed', text)
        self.assertIn('Front and Back seam', text)
        self.assertIn(chain.seam, text)
        self.assertIn('Stopped closing at 0.2 mm', text)
        self.assertIn('fold or another layer', text)
        self.assertIn('stop and move the pieces', text)
        self.assertLessEqual(len(seam_view.wrapped(self.context, self.display.stall_text()[0])),
                             self.display.name_rows(self.context))
        self.assertEqual(len(self.display.lines), 0)
        self.positions[chain.b] = self.positions[chain.a]
        self.display.update(self.obj, self.positions, 615, 0, False)
        self.assertIn('All seams are closed', self.panel_text())
        self.assertFalse(self.display.stall_text())

    def test_sewing_splits_waiting_joins_from_gaps_over_the_finish_limit(self):
        first, second = self.mesh.chains
        self.display.limit = .0005
        self.positions[first.b] = self.positions[first.a] + (0, 0, self.display.limit)
        self.display.update(self.obj, self.positions, 1, 0, False)
        text = self.panel_text()
        self.assertIn('1 seam waiting to join', text)
        self.assertIn('1 too wide to weld', text)
        self.assertIn('Widest gap: 32.0 mm', text)
        self.positions[second.b] = self.positions[second.a] + (0, 0, .0003)
        self.display.update(self.obj, self.positions, 2, 0, False)
        text = self.panel_text()
        self.assertIn('2 seams waiting to join', text)
        self.assertIn('Gaps within finish limit', text)
        self.assertIn('Widest gap: 0.5 mm', text)

    def test_finish_advice_matches_actual_welds_at_both_scales(self):
        for size, unit in ((.2, 1), (.01, 1/64)):
            for gap, expected in ((.003, 0), (.006, 1)):
                with self.subTest(size=size, gap=gap):
                    g = document.new_garment('Panels')
                    g.particle_distance = size/5
                    a, b = [editing.add_rectangle(g, name, (0, 0), (size, size)) for name in ('A', 'B')]
                    a.placement = document.Placement()
                    b.placement = document.Placement(location=(size + gap*unit, 0, 0))
                    sewing.add_seam(g, [document.Span(a.outline[1].id)], [document.Span(b.outline[3].id, 1, 0)])
                    root = store.create(bpy.context, g)
                    mesh, positions, _ = shape_object.starting_shape(root, g)
                    obj = shape_object.show(root, mesh, positions)
                    display = seam_view.Display(root, obj, g, mesh, positions)
                    self.assertGreater(len(display.lines), 0)
                    layout = Layout()
                    seam_view._panel(layout, self.context, display)
                    result, opened = finished_mesh.create(root, g)
                    self.assertEqual(opened, expected)
                    self.assertEqual(display.wide, opened)
                    self.assertIn('1 too wide to weld' if opened else 'Gaps within finish limit', layout.text)
                    welded = 0 if opened else len(mesh.chains[0].a)
                    self.assertEqual(len(result.data.vertices), len(positions) - welded)

    def test_finish_counts_direct_joins_and_keeps_a_pocket_gap(self):
        shape = shape_object.read(self.obj)
        first, second = self.mesh.chains
        first.a, first.b = np.array([0]), np.array([1])
        second.a, second.b = np.array([1]), np.array([2])
        shape.positions[:3] = [(0, 0, z) for z in (0, .003, .006)]
        for gap in (0., .004):
            second.gap = gap
            shape.positions[2, 2] = .006 + gap
            display = seam_view.Display(self.root, self.obj, self.garment, self.mesh, shape.positions)
            result = finish.build(self.garment, shape, self.mesh.chains)
            self.assertEqual(display.wide, result.open_seams)
            self.assertEqual(result.open_seams, 0)
            layout = Layout()
            seam_view._panel(layout, self.context, display)
            self.assertIn('Gaps within finish limit', layout.text)

    def test_long_piece_names_wrap_and_reserve_the_same_heading_height(self):
        self.display.names = ['Front', 'Very long gathered sleeve panel and back collar facing', 'W' * 80]
        self.display.measure.seams = ['seam-1', 'seam-2', 'seam-3']
        rows = self.display.name_rows(self.context)
        self.assertGreater(rows, 1)
        for name in self.display.names:
            lines = seam_view.wrapped(self.context, name + ' seam')
            self.assertTrue(all(blf.dimensions(0, line)[0] <= 240 for line in lines))
            layout = Layout()
            seam_view.labels(layout, self.context, name + ' seam', rows=rows)
            self.assertEqual(len(layout.text), rows)
        self.context.region = SimpleNamespace(type='WINDOW', width=1400)
        text = 'Something may be in the way: move the pieces or pull the cloth by hand.'
        self.assertTrue(all(blf.dimensions(0, line)[0] <= 180
                            for line in seam_view.wrapped(self.context, text)))
