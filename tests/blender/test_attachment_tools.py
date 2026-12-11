# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np

import designblender
from designblender.blender import attachment_tools, edit_tools, fabric_panels, pattern_editor, state, store
from designblender.core import attachments, document, editing, lines, picking, shaping


class AttachmentToolsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.g = document.new_garment("Attachments")
        self.p = editing.add_rectangle(self.g, "Panel", (0, 0), (.5, .6))
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root

    def context(self):
        region = next(r for r in self.area.regions if r.type == "WINDOW")
        return bpy.context.temp_override(area=self.area, region=region)

    def add(self):
        state.selection.add(self.p.outline[0].id)
        with self.context():
            self.assertEqual(bpy.ops.designblender.add_attachment(region="waist"), {"FINISHED"})
        return store.load(self.root).attachments[0]

    def test_commands_properties_selection_and_delete(self):
        a = self.add()
        self.assertEqual(state.selection, {a.id})
        settings = bpy.context.scene.designblender_attachment
        self.assertAlmostEqual(settings.width, 30)
        self.assertTrue(settings.automatic)
        settings.region = "hips"
        settings.width = 45
        settings.automatic = False
        settings.stiffness = 12345
        settings.enabled = False
        a = store.load(self.root).attachments[0]
        self.assertEqual((a.region, a.stiffness, a.enabled), ("hips", 12345, False))
        self.assertAlmostEqual(a.width, .045)
        settings.automatic = True
        self.assertIsNone(store.load(self.root).attachments[0].stiffness)
        with self.context():
            self.assertEqual(bpy.ops.designblender.delete_attachments(), {"FINISHED"})
        self.assertFalse(store.load(self.root).attachments)
        self.assertFalse(state.selection)
        self.add()
        with self.context():
            self.assertEqual(bpy.ops.designblender.delete(), {"FINISHED"})
        self.assertFalse(store.load(self.root).attachments)

    def test_field_esc_snapshot_and_external_edit(self):
        self.add()
        settings = bpy.context.scene.designblender_attachment
        for field, value in (("width", 72.125), ("stiffness", 4321.25)):
            before = self.root[store.PROPERTY]
            original = getattr(settings, field)
            setattr(settings, field, value)
            self.assertNotEqual(self.root[store.PROPERTY], before)
            setattr(settings, field, original)
            self.assertEqual(self.root[store.PROPERTY], before)
        settings.width = 20
        g = store.load(self.root)
        g.name = "External edit"
        store.save(self.root, g)
        settings.width = 30
        self.assertEqual(store.load(self.root).name, "External edit")
        before = self.root[store.PROPERTY]
        settings.width = math.nan
        self.assertEqual(self.root[store.PROPERTY], before)
        settings.stiffness = math.inf
        self.assertEqual(self.root[store.PROPERTY], before)

    def test_selection_modes_keep_piece_edge_line_and_seam_targets(self):
        a = self.add()
        g = store.load(self.root)
        edge = g.pieces[0].outline[0]
        point, band = (.25, 0), (.25, .02)
        self.assertEqual(edit_tools._pick(g, point, .005, "SHAPE").id, edge.id)
        self.assertEqual(edit_tools._pick(g, band, .005, "SHAPE").id, a.id)
        self.assertEqual(edit_tools._pick(g, band, .005, "ATTACHMENT").id, a.id)
        self.assertEqual(edit_tools._pick(g, band, .005, "PIECE").id, self.p.id)
        from designblender.core import sewing
        g.seams.append(document.Seam(g.new_id("seam"), [document.Span(edge.id)],
                                     [document.Span(g.pieces[0].outline[2].id)]))
        self.assertEqual(edit_tools._pick(g, point, .005, "SEAM").id, g.seams[0].id)
        self.assertEqual(sewing.pick_seam(g, point, .005).id, g.seams[0].id)

    def test_store_undo_selection_ids_and_version_1_blend_load(self):
        self.add()
        data = json.loads(self.root[store.PROPERTY])
        data["schema_version"] = 1
        del data["garment"]["attachments"]
        self.root[store.PROPERTY] = json.dumps(data)
        self.assertFalse(store.load(self.root).attachments)
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = str(Path(folder, "old.blend").resolve())
            bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
            bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
        root = state.root(bpy.context)
        g = store.load(root)
        self.assertFalse(g.attachments)
        held = attachments.add_attachment(g, [g.pieces[0].outline[0].id], "neck")
        store.save(root, g)
        state.selection.add(held.id)
        self.assertIn(held.id, state._ids(state.garment(bpy.context)))

    def test_band_geometry_width_clipping_holes_and_disabled_color(self):
        g = self.g
        lid = lines.add_line(g, self.p.id, [(.1, .2), (.4, .2)])
        internal = self.p.lines[0].edges[0]
        held = attachments.add_attachment(g, [internal.id], "chest")
        hole = lines.add_rectangle(g, self.p.id, (.2, .21), (.3, .3))
        lines.set_hole(g, [hole], True)
        before = document.dumps(g)
        base = pattern_editor.build(g, set(), None)
        self.assertTrue(any(text == "Chest" for _, text in base.labels))
        bands = [positions for positions, color in base.fills if color[:3] == pattern_editor._BAND[:3]]
        self.assertTrue(bands)
        vertices = np.concatenate(bands)
        self.assertAlmostEqual(vertices[:, 1].min(), .17)
        self.assertAlmostEqual(vertices[:, 1].max(), .23)
        # Triangle interiors must stay out of holes; boundaries themselves are cloth edges.
        centers = vertices.reshape(-1, 3, 2).mean(axis=1)
        self.assertFalse(any(.2 + 1e-8 < x < .3 - 1e-8 and .21 + 1e-8 < y < .3 - 1e-8 for x, y in centers))
        held.enabled = False
        dim = pattern_editor.build(g, set(), None)
        self.assertTrue(any(color == pattern_editor._BAND_OFF for _, color in dim.fills))
        self.assertEqual(document.loads(before).attachments[0].spans[0].edge, internal.id)
        self.assertIsNotNone(lid)

    def test_outline_band_stops_at_piece_and_follows_mirrored_winding(self):
        for mirrored in (False, True):
            g = copy.deepcopy(self.g)
            p = g.pieces[0]
            if mirrored:
                p.points = {pid: (-x, y) for pid, (x, y) in p.points.items()}
                p.layout.position = (-p.layout.position[0], p.layout.position[1])
            held = attachments.add_attachment(g, [p.outline[0].id], "waist")
            before = document.dumps(g)
            drawing = pattern_editor.build(g, {held.id}, None)
            bands = [v for v, c in drawing.fills if c[:3] == pattern_editor._BAND[:3]]
            vertices = np.concatenate(bands)
            self.assertGreaterEqual(vertices[:, 1].min(), -1e-9)
            self.assertAlmostEqual(vertices[:, 1].max(), held.width)
            self.assertGreaterEqual(vertices[:, 0].min(), -.5 - 1e-9 if mirrored else -1e-9)
            self.assertLessEqual(vertices[:, 0].max(), 1e-9 if mirrored else .5 + 1e-9)
            self.assertEqual(document.dumps(g), before)

    def test_panel_is_last_closed_and_drawing_is_read_only(self):
        self.add()
        self.assertEqual(attachment_tools.DESIGNBLENDER_PT_attachment.bl_options, {"DEFAULT_CLOSED"})
        self.assertGreater(attachment_tools.DESIGNBLENDER_PT_attachment.bl_order, getattr(fabric_panels.DESIGNBLENDER_PT_fabric, "bl_order", 0))
        from test_fabric_panels import _FakeLayout
        class Layout(_FakeLayout):
            def __init__(self):
                super().__init__()
                self.fields = []
            def prop(self, obj, name, **kwargs):
                self.fields.append((name, obj.bl_rna.properties[name].name))
        fake = Layout()
        before = self.root[store.PROPERTY]
        with self.context():
            self.assertTrue(attachment_tools.DESIGNBLENDER_PT_attachment.poll(bpy.context))
            attachment_tools.DESIGNBLENDER_PT_attachment.draw(type("Panel", (), {"layout": fake})(), bpy.context)
        self.assertIn(("width", "Width (mm)"), fake.fields)
        self.assertEqual(self.root[store.PROPERTY], before)


if __name__ == "__main__":
    unittest.main()
