# SPDX-License-Identifier: Apache-2.0
"""Pick and preview sewing on real cloth meshes in controlled views."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bpy
import numpy as np
from mathutils import Matrix

import designblender
from designblender.blender import animation, cloth_drag, cloth_view, sew_cloth, sew_tools, shape_object, store
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, lines, meshing, sewing
from samples import add_rectangle


class SewClothTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        self.area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
        self.enterContext(bpy.context.temp_override(area=self.area))
        # Background Blender has no window and reports a UI scale of zero.
        self.context = SimpleNamespace(area=self.area, scene=bpy.context.scene, space_data=self.area.spaces.active,
                                       evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get,
                                       preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=1.)))
        self.region = SimpleNamespace(width=1000, height=1000, x=0, y=0)
        self.view = SimpleNamespace(is_perspective=False, view_perspective="ORTHO", view_matrix=Matrix.Identity(4),
                                    perspective_matrix=Matrix.Diagonal((2, 2, -.001, 1)))
        self.enterContext(patch.object(cloth_drag, "view_at", return_value=(self.area, self.region, self.view)))
        self.g = document.new_garment("Panel")

    def build(self):
        self.root = store.create(bpy.context, self.g)
        bpy.context.scene.designblender.garment = self.root
        self.mesh = meshing.build(self.g, cdt)
        return self.mesh.rest.T

    def show(self, x, y, z):
        shape_object.show(self.root, self.mesh, np.column_stack((x, y, z)))
        bpy.context.view_layer.update()

    def pick(self, x, y, start=None):
        event = SimpleNamespace(mouse_x=500 + x, mouse_y=500 + y)
        return cloth_view.EdgePick(self.context, self.root, event, start)

    def perspective(self):
        near, far = .01, 1.
        self.view.is_perspective = True
        self.view.view_perspective = "PERSP"
        self.view.perspective_matrix = Matrix(((1, 0, 0, 0), (0, 1, 0, 0),
            (0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)), (0, 0, -1, 0)))

    def test_hem_folded_under_its_own_piece(self):
        piece = add_rectangle(self.g, "Wrap", .5, .3)
        x, y = self.build()
        for gap in (.002, .004):
            self.show(np.minimum(x, .6 - x), y, np.where(x > .3, -gap, 0))
            self.assertIsNone(self.pick(100, 154).place)
            self.assertEqual(self.pick(0, 154).place[0], piece.outline[3].id)

    def test_snap_cannot_cross_a_fold(self):
        piece = add_rectangle(self.g, "Wrap", .5, .3)
        lines.add_line(self.g, piece.id, [(.03, .15), (.103, .15)])
        edge = piece.lines[0].edges[0].id
        x, y = self.build()
        self.show(np.minimum(x, .6 - x), y, np.where(x > .3, .002, 0))
        hit = self.pick(98, 150, (edge, .25))
        self.assertEqual(hit.place[0], edge)
        self.assertLess(hit.distance((edge, 1)), hit.reach)
        self.assertEqual(hit.snap((edge, 1)), (hit.place, False))

    def test_pick_and_snap_follow_the_surface_between_samples(self):
        piece = add_rectangle(self.g, "Curved panel", .215, .2)
        lines.add_line(self.g, piece.id, [(.01, .1), (.205, .1)])
        edge = piece.lines[0].edges[0].id
        x, y = self.build()
        # An odd number of sample intervals puts the crest between two samples.
        self.show(x, y, -.5 * np.abs(x - .1075))
        hit = self.pick(107.5, 100)
        self.assertEqual(hit.place[0], edge)
        self.assertAlmostEqual(hit.place[1], .5, places=5)
        self.assertEqual(hit.snap((edge, .5)), ((edge, .5), True))

    def test_visible_return_of_same_edge_is_still_pickable(self):
        piece = add_rectangle(self.g, "Wrap", .5, .3)
        lines.add_line(self.g, piece.id, [(.03, .15), (.47, .15)])
        x, y = self.build()
        radius = .02 / np.pi
        angle = np.clip((x - .29) / radius, 0, np.pi)
        self.show(np.minimum(np.minimum(x, .6 - x), .29) + radius * np.sin(angle), y, radius * (1 - np.cos(angle)))
        edge, fraction = self.pick(150, 150).place
        self.assertEqual(edge, piece.lines[0].edges[0].id)
        self.assertAlmostEqual(fraction, (.45 - .03) / .44, places=5)

    def test_tiny_layer_gap_in_deep_orthographic_view(self):
        self.g.particle_distance = .0002
        lower = add_rectangle(self.g, "Under", .01, .01)
        add_rectangle(self.g, "Top", .01, .01)
        x, y = self.build()
        under = self.mesh.vertex_piece == 0
        self.show(x - np.where(under, .008, .003), y - .005, np.where(under, 0, .00001))
        for far in (1000, 500, 2):
            self.view.perspective_matrix = Matrix.Diagonal((100, 100, -1 / far, 1))
            self.assertIsNone(self.pick(100, 1).place)
            self.assertEqual(self.pick(-400, 1).place[0], lower.outline[3].id)

    def test_clipped_layer_neither_takes_nor_blocks_click(self):
        self.perspective()
        first = add_rectangle(self.g, "Near", .1, .1)
        second = add_rectangle(self.g, "Far", .1, .1)
        x, y = self.build()
        front = self.mesh.vertex_piece == 0
        self.show(x - .1 + front * .00004, y - .05, np.where(front, -.005, -.2))
        self.assertEqual(self.pick(0, 0).place[0], second.outline[1].id)
        self.show(x - .1, y - .05, np.where(front, -.025, -.2))
        self.assertEqual(self.pick(0, 0).place[0], first.outline[1].id)
        self.show(x - .1, y - .05, np.where(front, -.005, -2))
        self.assertIsNone(self.pick(0, 0).place)

    def test_tilted_span_keeps_arrow_and_only_its_visible_end(self):
        self.perspective()
        add_rectangle(self.g, "Sleeve", .5, .2)
        x, y = self.build()
        self.show(.6 * (x - .25), y, .8 * (x - .25) - .1)
        hit = self.pick(0, 0)
        span = sewing.edge_span(hit.place[0], 0.)
        context = SimpleNamespace(region=self.region, region_data=self.view)
        with patch.object(sew_cloth, "_stroke") as stroke, patch.object(sew_cloth, "_dot") as dot:
            sew_cloth._sides(context, hit.shown, [[span]], 1)
        path, arrow = [call.args[0] for call in stroke.call_args_list]
        self.assertAlmostEqual(path[0, 0], 250, places=3)
        self.assertAlmostEqual(path[-1, 0], 1000, places=3)
        self.assertEqual(len(arrow), 3)
        self.assertGreater(arrow[1][0], arrow[0][0])
        dot.assert_called_once()
        np.testing.assert_allclose(dot.call_args.args[0], path[0])

    def test_3d_only_preview_reuses_lengths_and_skips_pattern_drawing(self):
        piece = add_rectangle(self.g, "Panel", .25, .25)
        edge = piece.outline[1].id
        editing.bend_edge(self.g, edge, .5, (.02, 0))
        self.build()
        path = sewing.Path(self.g, edge)
        sides = [[document.Span(edge, 0., .25)], [document.Span(edge, .5, .75)]]
        lengths = [path.length(side) for side in sides]
        with patch.object(sewing.curves, "length", wraps=sewing.curves.length) as measure:
            preview = sew_tools.Preview(bpy.context, sides, lengths=lengths)
            label = sew_cloth._label(bpy.context, self.g, preview.sides, None, "", False, preview.lengths)
            measure.assert_not_called()
        self.assertFalse(preview.lines)
        self.assertIn("Equal length", label)

    def test_zero_scale_refuses_pick(self):
        add_rectangle(self.g, "Panel", .25, .25)
        x, y = self.build()
        self.show(x, y, x * 0)
        self.assertIsNotNone(self.pick(125, 0).place)
        self.root.scale.z = 0
        bpy.context.view_layer.update()
        hit = self.pick(125, 0)
        self.assertIsNone(hit.place)
        self.assertIn("scale", hit.error)

    def test_recording_prevents_new_and_pending_seams(self):
        piece = add_rectangle(self.g, "Panel", .25, .25)
        self.build()
        before = self.root[store.PROPERTY]
        op = sew_tools._Sew()
        sides = [[document.Span(piece.outline[i].id)] for i in (0, 2)]
        self.assertTrue(bpy.ops.designblender.sew.poll())
        with patch.object(animation, "_job", object()):
            self.assertFalse(bpy.ops.designblender.sew.poll())
            self.assertFalse(bpy.ops.designblender.sew_part.poll())
            self.assertFalse(bpy.ops.designblender.hover_sew_cloth.poll())
            self.assertEqual(op._sew(bpy.context, *sides), {"CANCELLED"})
        self.assertEqual(self.root[store.PROPERTY], before)


if __name__ == "__main__":
    unittest.main()
