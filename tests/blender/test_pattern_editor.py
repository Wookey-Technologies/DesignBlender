# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import pattern_editor, state, store
from designblender.core import document, editing, fabrics, picking, pins, sewing
from designblender.core.document import Edge, InternalLine, Span
from samples import two_panels


class PatternEditorTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_new_garment_becomes_current(self):
        self.assertIsNone(state.garment(bpy.context))
        self.assertEqual(bpy.ops.designblender.new_garment(), {"FINISHED"})
        self.assertEqual(state.garment(bpy.context).pieces, [])

    def test_pinned_short_edge_still_has_visible_dashes_on_miniature_cloth(self):
        g = document.new_garment('Cuff')
        p = editing.add_rectangle(g, 'Band', (0, 0), (.002, .02))
        pins.add_paths(g, [p.outline[0].id])
        drawing = pattern_editor.build(g, set(), None)
        path, = [path for path, _, color in drawing.lines if color == (1, .4, .3, 1)]
        self.assertGreater(len(path), 1)

    def test_signed_length_input_can_be_incomplete(self):
        for text in ('', '-', '+'):
            self.assertIsNone(state.parse_length(bpy.context, text))
        for unit, size in (('MM', .001), ('CM', .01), ('IN', .0254)):
            bpy.context.scene.designblender.unit = unit
            self.assertAlmostEqual(state.parse_length(bpy.context, '-2'), -2 * size)
            self.assertAlmostEqual(state.parse_length(bpy.context, '+2'), 2 * size)

    def test_unregister_restores_native_node_ui(self):
        from bl_ui.space_toolsystem_toolbar import NODE_PT_tools_active
        draws = list(pattern_editor._ui_originals)
        tools = pattern_editor._original_tools
        lookup = pattern_editor._original_lookup
        designblender.unregister()
        try:
            self.assertIs(NODE_PT_tools_active.__dict__['tools_from_context'], tools)
            self.assertIs(NODE_PT_tools_active._tool_get_by_id.__func__, lookup)
            for cls, original, filtered in draws:
                self.assertIn(original, cls._dyn_ui_initialize())
                self.assertNotIn(filtered, cls._dyn_ui_initialize())
        finally:
            designblender.register()

    def test_state_follows_the_document(self):
        bpy.ops.designblender.new_garment()
        root = state.root(bpy.context)
        garment = store.load(root)
        piece = editing.add_rectangle(garment, "Front", (0, 0), (0.5, 0.6))
        store.save(root, garment)
        self.assertEqual(state.garment(bpy.context).pieces[0].name, "Front")
        state.selection.add(piece.id)

        before = state.revision()
        self.assertIs(state.garment(bpy.context), state.garment(bpy.context))
        self.assertEqual(state.revision(), before)

        editing.delete_pieces(garment, [piece.id])
        store.save(root, garment)
        self.assertEqual(state.garment(bpy.context).pieces, [])
        self.assertEqual(state.selection, set())

    def test_preview_hides_the_saved_garment(self):
        bpy.ops.designblender.new_garment()
        preview = two_panels()
        state.set_preview(preview)
        self.assertIs(state.garment(bpy.context), preview)
        state.set_preview(None)
        self.assertEqual(state.garment(bpy.context).pieces, [])

    def test_deleted_root_is_not_current(self):
        bpy.ops.designblender.new_garment()
        root = state.root(bpy.context)
        bpy.context.scene.collection.objects.unlink(root)
        self.assertIsNone(state.garment(bpy.context))

    def test_collapsed_zipper_span_leaves_the_pattern_open_for_repair(self):
        g = two_panels()
        piece, seam = g.pieces[0], g.seams[0]
        sewing.set_zipper(g, [seam.id])
        seam.a.append(Span(piece.outline[2].id))
        editing.transform_points(g, [piece.outline[1].end], offset=(0., -.6))
        self.assertEqual(sewing.side_length(g, seam.a[:1]), 0)
        drawing = pattern_editor.build(document.loads(document.dumps(g)), set(), None)
        labels = [text for _, text in drawing.labels]
        self.assertIn(piece.name, labels)
        self.assertEqual(labels.count('Zipper'), 2)
        self.assertTrue(all(np.isfinite(points).all() for points, _, _ in drawing.lines))

    def test_build_fills_pieces_but_not_holes(self):
        garment = two_panels()
        piece = garment.pieces[0]
        oval = editing.add_ellipse(garment, "Oval", (0.1, 0.1), (0.3, 0.3))
        hit = picking.pick(garment, (0.1, 0.0), 0.01)
        everything = {i for p in garment.pieces for i in (p.id, *p.points)} | {s.id for s in garment.seams}
        drawing = pattern_editor.build(garment, everything | {e.id for e in oval.outline}, hit)
        self.assertEqual([text for _, text in drawing.labels], [p.name for p in garment.pieces])

        def area(corners):
            a, b, c = (corners[i::3, :2] for i in range(3))
            u, v = b - a, c - a
            return np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2

        self.assertAlmostEqual(area(drawing.fills[0][0]), 0.3, places=6)
        self.assertAlmostEqual(area(drawing.fills[2][0]), np.pi * 0.01, places=4)

        ids = [garment.new_id("point") for _ in range(3)]
        piece.points.update(zip(ids, [(0.1, 0.1), (0.2, 0.1), (0.1, 0.2)]))
        edges = [Edge(garment.new_id("edge"), ids[i], ids[(i + 1) % 3]) for i in range(3)]
        piece.lines.append(InternalLine(garment.new_id("line"), edges, closed=True, hole=True))
        drawing = pattern_editor.build(garment, set(), None)
        self.assertAlmostEqual(area(drawing.fills[0][0]), 0.3 - 0.005, places=6)

    def test_fabric_fill_converts_linear_rgb_and_resolves_default_and_off(self):
        garment = two_panels()
        garment.fabrics[0].color = (0.0, 0.0031308, 1.0)
        other = fabrics.add_fabric(garment, "Denim")
        other.color = (0.21404114, 0.21404114, 0.21404114)
        garment.pieces[1].fabric = other.id
        colors = [color for _, color in pattern_editor.build(garment, set(), None).fills]
        np.testing.assert_allclose(colors[0], (0, 0.04045, 1, 0.35), atol=1e-5)
        np.testing.assert_allclose(colors[1], (0.5, 0.5, 0.5, 0.35), atol=1e-5)
        garment.pieces[1].state = "off"
        self.assertEqual(pattern_editor.build(garment, set(), None).fills[1][1], pattern_editor._FILL_OFF)

    def test_frame_pattern_clear_rect_and_zoom_math(self):
        class _Region:
            def __init__(self, rtype, alignment, x, y, w, h):
                self.type, self.alignment = rtype, alignment
                self.x, self.y, self.width, self.height = x, y, w, h

        for scale in (1.0, 1.5, 2.0):
            win = _Region("WINDOW", "NONE", 0, 0, 1000, 700)
            tools = _Region("TOOLS", "LEFT", 0, 0, int(56 * scale), 700)
            ui = _Region("UI", "RIGHT", 1000 - int(280 * scale), 0, int(280 * scale), 700)
            header = _Region("HEADER", "TOP", 0, 700 - int(26 * scale), 1000, int(26 * scale))
            hidden = _Region("ASSET_SHELF", "BOTTOM", 0, 0, 1, 1)
            area = type("_Area", (), {"regions": [win, tools, ui, header, hidden]})()
            margin = 36.0 * scale
            left, bottom, right, top = pattern_editor._clear_rect(area, win, margin)
            self.assertAlmostEqual(left, tools.width + margin)
            self.assertAlmostEqual(right, win.width - ui.width - margin)
            self.assertAlmostEqual(bottom, margin)
            self.assertAlmostEqual(top, win.height - header.height - margin)

            # Simulate Blender's uniform zoom_border transform and verify framing stays inside clear rect.
            x0, y0, x1, y1 = 100.0, 50.0, 500.0, 350.0
            xmin, xmax, ymin, ymax = pattern_editor._zoom_border_rect(
                win.width, win.height, (x0, y0, x1, y1), (left, bottom, right, top))
            zscale = min(win.width / (xmax - xmin), win.height / (ymax - ymin))
            zcx, zcy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
            nx0 = win.width / 2.0 + (x0 - zcx) * zscale
            nx1 = win.width / 2.0 + (x1 - zcx) * zscale
            ny0 = win.height / 2.0 + (y0 - zcy) * zscale
            ny1 = win.height / 2.0 + (y1 - zcy) * zscale
            self.assertGreaterEqual(nx0, left - 1.0)
            self.assertLessEqual(nx1, right + 1.0)
            self.assertGreaterEqual(ny0, bottom - 1.0)
            self.assertLessEqual(ny1, top + 1.0)
