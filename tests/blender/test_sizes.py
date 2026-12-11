# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest

import bpy
import numpy as np

import designblender
from designblender import solver
from designblender.blender import pattern_editor, pattern_files, shape_object, state, store
from designblender.core import document, drape, editing, sizes


class SizesBlenderTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        g = document.new_garment('Sizes')
        g.particle_distance = .04
        p = editing.add_rectangle(g, 'Panel', (-.2, -.3), (.2, .3))
        p.placement = document.Placement(location=(0, 0, 1))
        sizes.rename(g, 'Base', 'M')
        sizes.from_percent(g, {'S': 90, 'L': 110})
        self.root = store.create(bpy.context, g)
        bpy.context.scene.designblender.garment = self.root
        self.obj = shape_object.sync(self.root, g)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.folder = tempfile.TemporaryDirectory(dir=os.getcwd())
        self.addCleanup(self.folder.cleanup)

    def test_switch_rebuilds_using_existing_drape_transfer_and_one_operator(self):
        old = shape_object.read(self.obj)
        curved = old.positions.copy()
        curved[:, 2] += .2 * np.cos(old.rest[:, 0] * 4)
        shape_object.move(self.obj, curved)
        old = shape_object.read(self.obj)
        self.assertEqual(bpy.ops.designblender.size(action='SWITCH', name='L'), {'FINISHED'})
        garment = store.load(self.root)
        self.assertEqual(garment.current_size, 'L')
        mesh, expected, _ = shape_object.starting_shape(self.root, garment)
        # Compare with transfer from the original drape, including newly grown cloth.
        carried, missing = drape.transfer(old, mesh)
        self.assertEqual(missing, [])
        actual = shape_object.read(shape_object.find(self.root))
        np.testing.assert_allclose(actual.positions, carried, atol=2e-7)
        self.assertGreater(np.ptp(actual.positions[:, 2]), .01)
        self.assertGreater(len(actual.rest), len(old.rest))

    def test_size_and_geometry_survive_blend_save_and_load(self):
        self.assertEqual(bpy.ops.designblender.size(action='SWITCH', name='S'), {'FINISHED'})
        text = self.root[store.PROPERTY]
        shape = shape_object.read(shape_object.find(self.root))
        path = os.path.join(self.folder.name, 'sizes.blend')
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        root = state.root(bpy.context)
        self.assertEqual(root[store.PROPERTY], text)
        self.assertEqual(store.load(root).current_size, 'S')
        np.testing.assert_array_equal(shape_object.read(shape_object.find(root)).positions, shape.positions)

    def test_undraped_size_uses_the_new_placement_geometry(self):
        self.assertEqual(bpy.ops.designblender.size(action='SWITCH', name='L'), {'FINISHED'})
        garment = store.load(self.root)
        shape = shape_object.read(shape_object.find(self.root))
        piece = garment.pieces[0]
        expected = shape_object.placed_positions(self.root, garment, piece, shape.rest)
        np.testing.assert_allclose(shape.positions, expected, atol=2e-7)
        self.assertAlmostEqual(np.ptp(shape.positions[:, 0]), .44, places=6)

    def test_percent_management_and_export_operators(self):
        self.assertEqual(bpy.ops.designblender.size(action='DUPLICATE', name='dog'), {'FINISHED'})
        self.assertEqual(bpy.ops.designblender.size(action='RENAME', name='horse'), {'FINISHED'})
        self.assertEqual(bpy.ops.designblender.size(action='REMOVE'), {'FINISHED'})
        for extension in ('svg', 'dxf'):
            path = os.path.join(self.folder.name, 'sizes.' + extension)
            op = getattr(bpy.ops.designblender, 'export_' + extension + '_pattern')
            self.assertEqual(op(filepath=path, all_sizes=True), {'FINISHED'})
            bpy.context.scene.designblender.garment = None
            op = getattr(bpy.ops.designblender, 'import_' + extension + '_pattern')
            self.assertEqual(op(filepath=path), {'FINISHED'})
            self.assertEqual([s.name for s in state.garment(bpy.context).sizes], ['M', 'S', 'L'])
            bpy.context.scene.designblender.garment = self.root

    def test_live_preview_leaves_original_and_other_sizes_untouched(self):
        from designblender.blender import edit_tools
        g = store.load(self.root)
        sizes.switch(g, 'L')
        store.save(self.root, g)
        original = document.dumps(g)
        point = g.pieces[0].outline[0].start
        state.selection.clear()
        state.selection.add(point)
        transform = edit_tools.Transform(g, 'MOVE', np.array(g.pieces[0].points[point]))
        preview = editing.copy_pieces(g, transform.touched)
        editing.transform_points(preview, [point], offset=(.01, .01))
        self.assertEqual(document.dumps(g), original)
        self.assertEqual(sizes.capture(sizes.at_size(preview, 'M')), sizes.capture(sizes.at_size(g, 'M')))
        document.validate(preview)

    def test_real_simulation_restarts_after_switching_a_draped_panel(self):
        for name in ('L', 'S'):
            self.assertEqual(bpy.ops.designblender.size(action='SWITCH', name=name), {'FINISHED'})
            garment = store.load(self.root)
            mesh, positions, _ = shape_object.starting_shape(self.root, garment)
            data, _ = solver.cloth_input(garment, mesh, positions, pin_matrix=np.array(self.root.matrix_world))
            simulation = solver.backend().start(data, [], -9.81, None)
            try:
                for _ in range(5):
                    simulation.step(1 / 60)
                final = simulation.positions()
            finally:
                simulation.close()
            self.assertTrue(np.isfinite(final).all())
            self.assertLess(final[:, 2].mean(), positions[:, 2].mean())
            shape_object.show(self.root, mesh, final)

    def test_graphic_drag_modes_record_positions_and_keep_other_size_positions(self):
        from types import SimpleNamespace
        from designblender.blender import graphic_tools
        from designblender.core import graphics
        for size in ('M', 'L'):
            for mode, corner in (('MOVE', None), ('ROTATE', None), ('SCALE', None), ('SCALE', 2)):
                with self.subTest(size=size, mode=mode, corner=corner):
                    g = store.load(self.root)
                    sizes.switch(g, size)
                    if not g.pieces[0].graphics:
                        graphic = graphics.add_graphic(g, g.pieces[0].id)
                    else:
                        graphic = g.pieces[0].graphics[0]
                    p = g.pieces[0]
                    old = {s.name: sizes.capture(sizes.at_size(g, s.name)) for s in g.sizes}
                    start = editing.to_table(p, graphic.position) + (.05, .05)
                    tool = SimpleNamespace(pointer=start + (.02, .01), ctrl=False, shift=False)
                    action = graphic_tools.GraphicDrag(g, graphic.id, start, mode, corner)
                    edited = action.apply(bpy.context, tool)
                    store.save(self.root, edited)
                    loaded = store.load(self.root)
                    captured = sizes.capture(loaded)
                    for _ in range(2):
                        sizes.switch(loaded, 'S')
                        sizes.switch(loaded, size)
                        self.assertEqual(sizes.capture(loaded), captured)
                    if size != g.base_size:
                        self.assertEqual(sizes.capture(sizes.at_size(loaded, 'M')), old['M'])

    def test_copy_then_paste_uses_the_chosen_source_and_seam_selection(self):
        from designblender.blender import edit_tools
        from designblender.core import sewing
        g = store.load(self.root)
        sizes.switch(g, 'L')
        p = g.pieces[0]
        source, target = p.outline[0].start, p.outline[2].start
        seam = sewing.add_seam(g, [document.Span(p.outline[0].id)], [document.Span(p.outline[2].id)])
        store.save(self.root, g)
        before = self.root[store.PROPERTY]
        state.selection.clear(); state.selection.add(source)
        self.assertEqual(bpy.ops.designblender.size(action='COPY'), {'FINISHED'})
        self.assertEqual(self.root[store.PROPERTY], before)
        delta = np.subtract(g.pieces[0].points[source], g.size_base.points[source])
        state.selection.clear(); state.selection.add(target)
        self.assertEqual(bpy.ops.designblender.size(action='PASTE'), {'FINISHED'})
        pasted = store.load(self.root)
        np.testing.assert_allclose(np.subtract(pasted.pieces[0].points[target], pasted.size_base.points[target]), delta)
        self.assertEqual(bpy.ops.designblender.size(action='SELECT_SEAM', name='L', seam=seam.id), {'FINISHED'})
        self.assertEqual(state.selection, {seam.id})

    def test_size_switch_crossing_refusal_is_atomic_and_names_the_reset_button(self):
        from unittest.mock import patch
        from designblender.core import checks
        old = self.root[store.PROPERTY]
        shape = shape_object.read(shape_object.find(self.root))
        bad = checks.Finding('cloth_crossing', 'Cloth crossings', 'Crossing', 2, np.array([0, 1]))
        # The switch boundary must refuse before it changes scene geometry.
        with patch.object(checks, 'check_cloth_crossings', return_value=bad):
            with self.assertRaisesRegex(RuntimeError, 'Placement.*Reset'):
                bpy.ops.designblender.size(action='SWITCH', name='L')
        self.assertEqual(self.root[store.PROPERTY], old)
        np.testing.assert_array_equal(shape_object.read(shape_object.find(self.root)).positions, shape.positions)

    def test_nested_outlines_do_not_rebuild_other_sizes_during_a_drag(self):
        from unittest.mock import patch
        from designblender.blender import edit_tools
        g = store.load(self.root)
        point = g.pieces[0].outline[0].start
        state.selection.clear(); state.selection.add(point)
        # Batch creation needs a window; cache lifetime does not.
        with patch.object(pattern_editor, '_batches', return_value=[]):
            pattern_editor._nested_cache = None
            pattern_editor._nested_batches(self.root, g.current_size)
            with patch.object(sizes, 'at_size', side_effect=AssertionError('Rebuilt another size during drag')):
                for distance in (.001, .002, .003):
                    preview = editing.copy_pieces(g, [g.pieces[0].id])
                    with sizes.preview():
                        editing.transform_points(preview, [point], offset=(distance, 0))
                    state.set_preview(preview)
                    pattern_editor._nested_batches(self.root, preview.current_size)
        state.set_preview(None)

    def test_seam_panel_uses_saved_names_during_an_unfinished_structural_preview(self):
        import copy
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from designblender.blender import size_tools
        from designblender.core import sewing
        g = store.load(self.root)
        p = g.pieces[0]
        sewing.add_seam(g, [document.Span(p.outline[0].id)], [document.Span(p.outline[1].id)])
        store.save(self.root, g)
        panel = SimpleNamespace(layout=MagicMock())
        size_tools._seam_cache = None
        size_tools.DESIGNBLENDER_PT_sizes.draw(panel, bpy.context)
        preview = copy.deepcopy(g)
        preview.seams.clear()
        preview.pieces[0].outline.clear()
        state.set_preview(preview)
        try:
            with patch.object(sizes, 'seam_differences', side_effect=AssertionError('Checked other sizes during preview')):
                size_tools.DESIGNBLENDER_PT_sizes.draw(panel, bpy.context)
        finally:
            state.set_preview(None)
