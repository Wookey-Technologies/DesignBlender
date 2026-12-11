# SPDX-License-Identifier: Apache-2.0
"""Shape commands and refused previews inside Blender."""
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import pattern_editor, shape_object, shape_tools, state, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing, shaping
from samples import pair_up, two_panels


class ShapeToolTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE

    def save(self, garment):
        root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = root
        return root

    def cut(self):
        region = next(r for r in self.area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(area=self.area, region=region):
            return bpy.ops.designblender.cut()

    def test_cut_gap_keeps_the_same_drape_and_seams_as_a_cut_without_gap(self):
        garment = document.new_garment('Draped cut')
        piece = editing.add_rectangle(garment, 'Panel', (0, 0), (.4, .6))
        garment.particle_distance = .04
        lid = lines.add_line(garment, piece.id, [(piece.outline[0].id, .3), (piece.outline[2].id, .7)])
        root = self.save(garment)
        mesh = meshing.build(garment, cdt)
        positions = np.column_stack((mesh.rest, .1 * np.sin(mesh.rest[:, 0] * 10)))
        shape_object.show(root, mesh, positions)
        ids = shaping.cut(garment, lid)
        expected, draped = shape_object.cut_shape(root, garment, [(ids[1], ids[0])])
        state.selection.add(lid)
        self.assertEqual(self.cut(), {'FINISHED'})
        result = store.load(root)
        shape = shape_object.read(shape_object.find(root))
        self.assertEqual(result.seams, garment.seams)
        self.assertTrue(any(p.layout != q.layout for p, q in zip(result.pieces, garment.pieces)))
        for p, q in zip(result.pieces, garment.pieces):
            p.layout = q.layout
        self.assertEqual(result, garment)
        np.testing.assert_array_equal(shape.rest, expected.rest.astype(np.float32))
        np.testing.assert_array_equal(shape.triangles, expected.triangles)
        np.testing.assert_allclose(shape.positions, draped, atol=1e-7)

    def test_both_selected_closed_linked_lines_are_cut_once(self):
        garment = two_panels()
        pair_up(garment)
        piece = garment.pieces[0]
        editing._mirror_geometry(garment, piece)
        lid = lines.add_rectangle(garment, piece.id, (.1, .1), (.4, .5))
        root = self.save(garment)
        state.selection.update(line.id for p in garment.pieces for line in p.lines)
        self.assertEqual(self.cut(), {"FINISHED"})
        result = store.load(root)
        self.assertEqual(len(result.pieces), 4)
        self.assertEqual(len(result.pairs), 2)
        self.assertEqual(len(result.seams), 4)  # two existing, two cut seams
        document.validate(result)

    def test_multi_cut_refusal_leaves_saved_document_unchanged(self):
        garment = document.new_garment("Cut refusal")
        p = editing.add_rectangle(garment, "Panel", (0, 0), (.4, .4))
        good = lines.add_line(garment, p.id, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
        bad = lines.add_line(garment, p.id, [(.05, .1), (.1, .3)])
        root = self.save(garment)
        state.selection.update((good, bad))
        before = root[store.PROPERTY]
        self.assertEqual(self.cut(), {"CANCELLED"})
        self.assertEqual(root[store.PROPERTY], before)

    def test_sew_cut_toggle_can_leave_both_boundaries_unsewn(self):
        garment = document.new_garment("Unsewn cut")
        p = editing.add_rectangle(garment, "Panel", (0, 0), (.4, .4))
        lid = lines.add_line(garment, p.id, [(p.outline[0].id, .5), (p.outline[2].id, .5)])
        root = self.save(garment)
        state.selection.add(lid)
        bpy.context.scene.designblender_shape.sew_cut = False
        self.assertEqual(self.cut(), {"FINISHED"})
        result = store.load(root)
        self.assertEqual(len(result.pieces), 2)
        self.assertEqual(result.seams, [])

    def test_preview_handles_unexpected_errors_and_does_not_mutate(self):
        garment = document.new_garment("Preview refusal")
        editing.add_rectangle(garment, "Panel", (0, 0), (.4, .4))
        root = self.save(garment)
        before = root[store.PROPERTY]
        tool = shape_tools._ShapeEdit()
        tool.base = garment
        tool.start, tool.pointer = np.array([.1, .1]), np.array([.2, .2])
        def broken(garment, context):
            garment.pieces.clear()
            raise RuntimeError("Cannot fit this curve")
        tool.change = broken
        drawing = tool.preview(bpy.context)
        self.assertIsNone(state._preview)
        self.assertIn("Cannot fit", drawing.labels[0][1])
        self.assertEqual(root[store.PROPERTY], before)
        self.assertEqual(len(garment.pieces), 1)
