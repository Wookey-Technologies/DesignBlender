# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import bpy
import numpy as np

import designblender
from designblender.blender import animation_cache, drape_record, print_tools, shape_object, state, store
from designblender.core import document, editing, fabrics, pdf, seam_allowance, sizes, starters
from designblender.export import point_cache


class PrintToolsTest(unittest.TestCase):
    def finish_summaries(self):
        with mock.patch.object(print_tools.time, "monotonic", return_value=print_tools._changed_at + 1):
            while print_tools._pending is not None:
                print_tools._update_summaries()
        if bpy.app.timers.is_registered(print_tools._update_summaries):
            bpy.app.timers.unregister(print_tools._update_summaries)

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.folder = tempfile.TemporaryDirectory(dir=os.getcwd())
        self.addCleanup(self.folder.cleanup)

    def path(self, name):
        return os.path.join(self.folder.name, name)

    def activate(self, garment):
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        return root

    def test_export_operators_and_non_destructive_garment(self):
        g = starters.draft("tshirt")
        g.name = "T-shirt Café 型紙"
        seam_allowance.set_pieces(g, [p.id for p in g.pieces], 0.010)
        for p in g.pieces:
            try:
                seam_allowance.cutting_line(p)
            except editing.EditError:
                seam_allowance.set_pieces(g, [p.id], 0.0)
        root = self.activate(g)
        before_doc = root[store.PROPERTY]
        objs_before = len(bpy.data.objects)
        curves_before = len(bpy.data.curves)
        selected_before = tuple(bpy.context.selected_objects)
        active_before = bpy.context.view_layer.objects.active
        selection_before = set(state.selection)

        pdf_path = self.path("tshirt.pdf")
        self.assertEqual(bpy.ops.designblender.export_pdf_pattern(filepath=pdf_path), {"FINISHED"})
        with open(pdf_path, "rb") as stream:
            info = pdf.validate_pdf(stream.read())
        self.assertGreater(info["page_count"], 1)
        # Non-Latin title rendered via Blender font outlines leaves zero temporary data blocks.
        self.assertEqual(len(bpy.data.objects), objs_before)
        self.assertEqual(len(bpy.data.curves), curves_before)

        lay_scaled = self.path("tshirt_layout_scaled.pdf")
        self.assertEqual(
            bpy.ops.designblender.export_fabric_layout_pdf(filepath=lay_scaled, mode="SCALED"),
            {"FINISHED"},
        )
        with open(lay_scaled, "rb") as stream:
            info_s = pdf.validate_pdf(stream.read())
        self.assertEqual(info_s["page_count"], 1)

        lay_roll = self.path("tshirt_layout_roll.pdf")
        self.assertEqual(
            bpy.ops.designblender.export_fabric_layout_pdf(filepath=lay_roll, mode="ROLL"),
            {"FINISHED"},
        )
        with open(lay_roll, "rb") as stream:
            info_r = pdf.validate_pdf(stream.read())
        self.assertGreaterEqual(info_r["page_count"], 1)

        lay_svg = self.path("tshirt_layout.svg")
        self.assertEqual(bpy.ops.designblender.export_fabric_layout_svg(filepath=lay_svg), {"FINISHED"})
        with open(lay_svg, encoding="utf-8") as stream:
            ET.fromstring(stream.read())

        # Garment document and piece table layouts must remain completely unchanged.
        self.assertEqual(root[store.PROPERTY], before_doc)
        self.assertEqual(tuple(bpy.context.selected_objects), selected_before)
        self.assertEqual(bpy.context.view_layer.objects.active, active_before)
        self.assertEqual(state.selection, selection_before)

    def test_export_uses_current_document_without_window_or_cached_results(self):
        g = starters.draft("tshirt")
        root = self.activate(g)
        print_tools.cached_print_plan(bpy.context)
        self.finish_summaries()
        g.name = "Current document"
        store.save(root, g)
        root["undo_marker"] = 1
        bpy.ops.ed.undo_push(message="Before exports")
        root["undo_marker"] = 2
        bpy.ops.ed.undo_push(message="Marker changed")
        with bpy.context.temp_override(window=None, area=None, region=None):
            path = self.path("current.pdf")
            self.assertEqual(bpy.ops.designblender.export_pdf_pattern(filepath=path), {"FINISHED"})
            data = open(path, "rb").read()
            self.assertIn(b"Current document", data)
        self.assertEqual(bpy.ops.ed.undo(), {"FINISHED"})
        self.assertEqual(state.root(bpy.context)["undo_marker"], 1)

    def test_selected_only_and_error_cases(self):
        g = document.new_garment("Two Pieces")
        p1 = editing.add_rectangle(g, "Small", (0.0, 0.0), (0.10, 0.10))
        p2 = editing.add_rectangle(g, "Big", (0.2, 0.0), (0.80, 0.80))
        self.activate(g)

        state.selection.clear()
        state.selection.add(p1.id)
        out = self.path("sel.pdf")
        self.assertEqual(bpy.ops.designblender.export_pdf_pattern(filepath=out, selected=True), {"FINISHED"})
        with open(out, "rb") as stream:
            info = pdf.validate_pdf(stream.read())
        self.assertEqual(info["page_count"], 1)

        # Empty selection with selected=True fails cleanly without creating a file.
        state.selection.clear()
        missing = self.path("none.pdf")
        with self.assertRaises(RuntimeError):
            bpy.ops.designblender.export_pdf_pattern(filepath=missing, selected=True)
        self.assertFalse(os.path.exists(missing))

        # No active garment -> poll is False.
        bpy.context.scene.designblender.garment = None
        self.assertFalse(bpy.ops.designblender.export_pdf_pattern.poll())
        self.assertFalse(bpy.ops.designblender.export_fabric_layout_pdf.poll())
        self.assertFalse(bpy.ops.designblender.export_fabric_layout_svg.poll())

    def test_settings_save_reload_and_undo(self):
        g = document.new_garment("Settings Test")
        f2 = fabrics.add_fabric(g, "Cotton Poplin")
        f2.name = "Lining"
        p1 = editing.add_rectangle(g, "Shell", (0.0, 0.0), (0.30, 0.40))
        p2 = editing.add_rectangle(g, "Lining", (0.4, 0.0), (0.65, 0.35))
        p2.fabric = f2.id
        root = self.activate(g)
        before_doc = root[store.PROPERTY]

        s = bpy.context.scene.designblender_print
        bpy.ops.ed.undo_push(message="Initial print settings")

        s.page_size = "LETTER"
        s.margin_m = 0.012
        s.overlap_m = 0.020
        s.on_fold = True
        s.seam_letters = False
        s.folded = True
        s.one_way = True
        s.tilt_tolerance = 3.5
        s.fabric_width_m = 1.50
        print_tools.write_fabric_widths(root, {g.default_fabric: 1.50, f2.id: 1.15})
        bpy.ops.ed.undo_push(message="Changed print settings")

        # Garment schema / JSON untouched by print settings.
        self.assertEqual(root[store.PROPERTY], before_doc)

        # Save to .blend and reopen.
        blend_path = self.path("print_settings.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        bpy.ops.wm.open_mainfile(filepath=blend_path)

        s2 = bpy.context.scene.designblender_print
        root2 = state.root(bpy.context)
        self.assertEqual(s2.page_size, "LETTER")
        self.assertAlmostEqual(s2.margin_m, 0.012, places=5)
        self.assertAlmostEqual(s2.overlap_m, 0.020, places=5)
        self.assertTrue(s2.on_fold)
        self.assertFalse(s2.seam_letters)
        self.assertTrue(s2.folded)
        self.assertTrue(s2.one_way)
        self.assertAlmostEqual(s2.tilt_tolerance, 3.5, places=4)
        widths = print_tools.read_fabric_widths(root2)
        self.assertAlmostEqual(widths[g.default_fabric], 1.50, places=5)
        self.assertAlmostEqual(widths[f2.id], 1.15, places=5)

        # Undo restores previous settings.
        bpy.ops.ed.undo_push(message="Before revert")
        s2.page_size = "A0"
        s2.folded = False
        print_tools.write_fabric_widths(root2, {g.default_fabric: 1.10})
        bpy.ops.ed.undo_push(message="After revert")
        self.assertEqual(bpy.ops.ed.undo(), {"FINISHED"})
        s3 = bpy.context.scene.designblender_print
        self.assertEqual(s3.page_size, "LETTER")
        self.assertTrue(s3.folded)
        self.assertAlmostEqual(print_tools.read_fabric_widths(state.root(bpy.context))[g.default_fabric], 1.50, places=5)

    def test_cached_summaries_and_panel_registration(self):
        g = starters.draft("skirt")
        self.activate(g)
        with mock.patch.object(print_tools.print_pattern, "plan_print", side_effect=AssertionError("computed during draw")), \
                mock.patch.object(print_tools.fabric_layout, "layout_garment", side_effect=AssertionError("computed during draw")):
            self.assertEqual(print_tools.cached_print_plan(bpy.context), (None, None))
            self.assertEqual(print_tools.cached_fabric_layouts(bpy.context), (None, None))
            self.assertTrue(print_tools.summary_is_stale(bpy.context, 0))
        self.finish_summaries()
        plan, err = print_tools.cached_print_plan(bpy.context)
        self.assertIsNone(err)
        self.assertGreater(plan.page_count, 1)

        lays, lerr = print_tools.cached_fabric_layouts(bpy.context)
        self.assertIsNone(lerr)
        self.assertEqual(len(lays), 1)
        self.assertGreater(lays[0].buy_length, 0.0)
        self.assertTrue(hasattr(bpy.types, "DESIGNBLENDER_PT_print"))
        self.assertFalse(print_tools.summary_is_stale(bpy.context, 1))

        bpy.context.scene.designblender_print.fabric_width_m = 1.1
        self.assertIs(print_tools.cached_fabric_layouts(bpy.context)[0], lays)
        self.assertTrue(print_tools.summary_is_stale(bpy.context, 1))
        with mock.patch.object(print_tools.time, "monotonic", return_value=print_tools._changed_at), \
                mock.patch.object(print_tools.fabric_layout, "layout_garment", side_effect=AssertionError("no debounce")):
            self.assertGreater(print_tools._update_summaries(), 0)
        self.finish_summaries()
        self.assertFalse(print_tools.summary_is_stale(bpy.context, 1))

    def test_pending_work_is_cancelled_on_restore_deletion_and_unregister(self):
        root = self.activate(starters.draft("tshirt"))
        for handler in (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre, bpy.app.handlers.load_pre):
            print_tools.cached_print_plan(bpy.context)
            self.assertTrue(bpy.app.timers.is_registered(print_tools._update_summaries))
            self.assertIn(print_tools._clear_caches, handler)
            print_tools._clear_caches()
            self.assertFalse(bpy.app.timers.is_registered(print_tools._update_summaries))
            self.assertIsNone(print_tools._pending)
        print_tools.cached_fabric_layouts(bpy.context)
        bpy.data.objects.remove(root, do_unlink=True)
        bpy.context.view_layer.update()
        print_tools._check_summary_root()
        self.assertIsNone(print_tools._pending)
        self.assertFalse(bpy.app.timers.is_registered(print_tools._update_summaries))

        self.activate(starters.draft("skirt"))
        print_tools.cached_print_plan(bpy.context)
        print_tools.unregister()
        self.assertFalse(bpy.app.timers.is_registered(print_tools._update_summaries))
        self.assertIsNone(print_tools._pending)
        print_tools.register()

    def test_all_size_exports_keep_drape_animation_and_deferred_summaries(self):
        g = document.new_garment('All sizes')
        g.particle_distance = .04
        p = editing.add_rectangle(g, 'Panel', (0, 0), (.12, .16))
        p.placement = document.Placement(location=(0, 0, 1))
        sizes.rename(g, g.base_size, 'M')
        sizes.from_percent(g, {'S': 90, 'L': 110, 'XL': 120, 'XXL': 130})
        sizes.switch(g, 'S')
        root = self.activate(g)
        shape_object.sync(root, g)
        obj = shape_object.find(root)
        shape = shape_object.read(obj)
        drape_record.restore(obj.data, {'kept': 7})
        cache = point_cache.Writer(self.path('frames.pc2'), len(shape.positions))
        cache.append(shape.positions)
        cache.append(shape.positions + (0, 0, .01))
        cache.close()
        animation_cache.attach(root, obj, cache, 1, [])
        record = animation_cache.record(obj)
        cache_bytes = Path(cache.path).read_bytes()
        before = root[store.PROPERTY]
        coordinates = np.array([v.co[:] for v in obj.data.vertices])
        s = bpy.context.scene.designblender_print
        s.print_sizes = s.layout_sizes = 'ALL'
        with mock.patch.object(print_tools.print_pattern, 'plan_print', side_effect=AssertionError('during draw')), \
                mock.patch.object(print_tools.fabric_layout, 'layout_garment', side_effect=AssertionError('during draw')):
            print_tools.cached_print_plan(bpy.context)
            print_tools.cached_fabric_layouts(bpy.context)
        self.finish_summaries()
        self.assertEqual(len(print_tools.cached_fabric_layouts(bpy.context)[0]), 5)
        self.assertEqual(len(print_tools.cached_print_plan(bpy.context)[0].size_names), 5)
        for extension, operator in (('pdf', bpy.ops.designblender.export_pdf_pattern),
                                    ('layout.pdf', bpy.ops.designblender.export_fabric_layout_pdf),
                                    ('svg', bpy.ops.designblender.export_fabric_layout_svg)):
            self.assertEqual(operator(filepath=self.path('all.' + extension)), {'FINISHED'})
        self.assertEqual(len(list(Path(self.folder.name).glob('all_*.svg'))), 5)
        self.assertFalse(Path(self.path('all.svg')).exists())
        self.assertEqual(root[store.PROPERTY], before)
        self.assertEqual(store.load(root).current_size, 'S')
        np.testing.assert_array_equal(np.array([v.co[:] for v in obj.data.vertices]), coordinates)
        np.testing.assert_array_equal(shape_object.read(obj).positions, shape.positions)
        self.assertEqual(drape_record.read(obj.data), {'kept': 7})
        self.assertEqual(animation_cache.record(obj), record)
        self.assertTrue(animation_cache.enabled(obj))
        self.assertEqual(Path(cache.path).read_bytes(), cache_bytes)

    def test_size_settings_survive_save_without_changing_document_and_hide_for_one_size(self):
        from types import SimpleNamespace
        root = self.activate(starters.draft('tshirt'))
        before = root[store.PROPERTY]
        s = bpy.context.scene.designblender_print
        s.print_sizes = s.layout_sizes = 'ALL'
        panel = SimpleNamespace(layout=mock.MagicMock())
        context = SimpleNamespace(scene=bpy.context.scene, region=SimpleNamespace(width=400))
        with mock.patch.object(print_tools, 'cached_print_plan', return_value=(None, None)), \
                mock.patch.object(print_tools, 'cached_fabric_layouts', return_value=(None, None)), \
                mock.patch.object(print_tools, 'summary_is_stale', return_value=False), \
                mock.patch.object(state, 'garment', return_value=store.load(root)):
            print_tools.DESIGNBLENDER_PT_print.draw(panel, context)
        props = [call.args[1] for call in panel.layout.mock_calls if call[0].endswith('.prop')]
        self.assertNotIn('print_sizes', props)
        self.assertNotIn('layout_sizes', props)
        path = self.path('sizes.blend')
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        self.assertEqual(bpy.context.scene.designblender_print.print_sizes, 'ALL')
        self.assertEqual(bpy.context.scene.designblender_print.layout_sizes, 'ALL')
        self.assertEqual(state.root(bpy.context)[store.PROPERTY], before)


if __name__ == "__main__":
    unittest.main()
