# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import pattern_editor, state, store
from designblender.core import editing, fabrics, picking
from designblender.core.document import Edge, InternalLine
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
