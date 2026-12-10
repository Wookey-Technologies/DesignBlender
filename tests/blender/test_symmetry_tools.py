# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy
import numpy as np

import designblender
from designblender.blender import edit_tools, mirror_tools, pattern_editor, shape_object, state, store
from designblender.core import document, editing, lines, picking, placement, symmetry


class SymmetryToolsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = bpy.context.screen.areas[0]
        self.area.ui_type = pattern_editor.TREE_TYPE
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        self.g = document.new_garment("Symmetry")
        self.p = editing.add_rectangle(self.g, "Back", (-.2, -.3), (.2, .3))
        self.p.placement = document.Placement(location=(0, 0, 1))

    def save(self):
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        state.selection.clear()
        state.selection.add(self.p.id)
        obj = shape_object.sync(self.root, self.g)
        shape_object.move(obj, shape_object.read(obj).positions + (0, 0, .2))
        return shape_object.read(obj)

    def test_toggle_keeps_drape_in_same_frame_resets_changed_frame(self):
        for angle in (0, .4):
            with self.subTest(angle=angle):
                if angle:
                    turn = editing._rotation(angle)
                    self.p.points = {i: editing._vec(turn @ xy) for i, xy in self.p.points.items()}
                    self.p.symmetry = None
                before = self.save()
                with bpy.context.temp_override(area=self.area, region=self.region):
                    settings = bpy.context.scene.designblender_mirror
                    self.assertFalse(settings.symmetry)
                    settings.symmetry = True
                    self.assertTrue(settings.symmetry)
                    g = store.load(self.root)
                    after = shape_object.read(shape_object.find(self.root))
                    if angle:
                        expected = placement.positions(g, g.pieces[0], after.rest)
                    else:
                        expected = before.positions
                    np.testing.assert_allclose(after.positions, expected, atol=1e-7)
                    settings.symmetry = False
                    self.assertIsNone(store.load(self.root).pieces[0].symmetry)

    def test_refused_toggle_keeps_document_and_shape(self):
        self.p.points[self.p.outline[0].start] = (-.1, -.2)
        before_shape = self.save()
        before = self.root[store.PROPERTY]
        with bpy.context.temp_override(area=self.area, region=self.region):
            bpy.context.scene.designblender_mirror.symmetry = True
        self.assertEqual(self.root[store.PROPERTY], before)
        np.testing.assert_array_equal(shape_object.read(shape_object.find(self.root)).positions, before_shape.positions)

    def test_unfold_edge_panel_and_restart(self):
        self.save()
        edge = self.p.outline[-1]
        state.selection.clear()
        state.selection.add(edge.id)
        with bpy.context.temp_override(area=self.area, region=self.region):
            self.assertTrue(mirror_tools.DESIGNBLENDER_PT_mirror.poll(bpy.context))
            self.assertEqual(bpy.ops.designblender.unfold(), {"FINISHED"})
        g = store.load(self.root)
        self.assertIsNotNone(g.pieces[0].symmetry)
        self.assertEqual(state.selection, {self.p.id})
        after = shape_object.read(shape_object.find(self.root))
        np.testing.assert_allclose(after.positions, placement.positions(g, g.pieces[0], after.rest), atol=1e-7)

    def test_axis_clipped_to_cloth_and_faint_images(self):
        symmetry.make_symmetric(self.g, self.p.id)
        lid = lines.add_ellipse(self.g, self.p.id, (-.06, -.09), (.06, .09))
        lines.set_hole(self.g, [lid], True)
        pid = self.p.outline[0].start
        hover = picking.Hit("point", pid, self.p.id, editing.to_table(self.p, self.p.points[pid]))
        drawing = pattern_editor.build(self.g, set(), hover)
        axis = [segments for segments, _, color in drawing.lines if color == pattern_editor._AXIS]
        self.assertEqual(len(axis), 1)
        self.assertGreater(len(axis[0]), 2)
        for segment in axis[0]:
            midpoint = editing.to_local(self.p, np.mean(segment, axis=0))
            self.assertAlmostEqual(midpoint[0], 0)
            self.assertGreater(abs(midpoint[1]), .085)
        self.assertTrue(any(color == pattern_editor._IMAGE for _, _, color in drawing.points))

    def test_snapping_omits_moving_image(self):
        symmetry.make_symmetric(self.g, self.p.id)
        pid = self.p.outline[0].start
        state.selection.clear()
        state.selection.add(pid)
        action = edit_tools.Transform(self.g, "MOVE", np.zeros(2))
        image = editing.to_table(self.p, self.p.points[self.p.symmetry[pid]])
        for target in action.targets + action.guides:
            self.assertGreater(np.linalg.norm(target - image), 1e-9)

        g = document.new_garment("Triangle")
        p = editing.add_polygon(g, "Back", [(-.2, -.3), (.2, -.3), (0, .3)])
        symmetry.make_symmetric(g, p.id)
        edge = p.outline[1]
        editing.set_curved(g, edge.id, True)
        hit = picking.Hit("end_handle", edge.id, p.id, (0, 0))
        drag = edit_tools.HandleDrag(g, hit, np.zeros(2))
        self.assertEqual(len(drag.directions), 4)
