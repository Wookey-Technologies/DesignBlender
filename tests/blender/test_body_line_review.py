# SPDX-License-Identifier: Apache-2.0
"""Regression cases for drawing edits and coarse drawn seams."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bpy
import numpy as np

import designblender
from designblender.blender import body_draw, body_line_view as view, body_lines as store
from designblender.core import body_lines as lines, body_pattern, body_surface, surface_pattern
from surface_samples import lowpoly


class BodyLineReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        designblender.register()

    @classmethod
    def tearDownClass(cls):
        designblender.unregister()

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        store._forget()

    def tool(self):
        bpy.ops.mesh.primitive_plane_add(size=2)
        obj = store.create(bpy.context, bpy.context.object)
        drawing = lines.Drawing()
        tool = SimpleNamespace(obj=obj, drawing=drawing, surface=store.surface(bpy.context, obj[store.BODY]),
                               plane=store.plane(obj), mirror=True, steps=[], line_id='new')
        tool.line = lines.Line([])
        drawing.lines[tool.line_id] = tool.line
        tool.show = lambda context: None
        tool.end = lambda context, save: store.save(obj, tool.drawing) if save else None
        return tool

    def test_backspace_and_undo_restore_curve_before_snapping_then_finish(self):
        for key in ('BACK_SPACE', 'Z'):
            with self.subTest(key=key):
                tool = self.tool()
                tool.mirror = False
                ids = [lines.add_point(tool.drawing, tool.surface, tool.surface.nearest(p))
                       for p in ((-.7, -.3, 0), (0, .4, 0), (.7, -.3, 0))]
                tool.drawing.lines['curve'] = lines.Line(ids.copy())
                before = lines.traces(tool.drawing, tool.surface)['curve']
                cursor = [tool.surface.nearest((-.6, -.7, 0))]
                with patch.object(view, 'hit', side_effect=lambda *args: cursor[0]), \
                        patch.object(view, 'screen', side_effect=lambda context, point: point[:2]*1000), \
                        patch.object(view, 'visible', return_value=True):
                    def click(at):
                        cursor[0] = tool.surface.nearest(at)
                        event = SimpleNamespace(ctrl=False, shift=False, mouse_region_x=at[0]*1000,
                                                mouse_region_y=at[1]*1000)
                        body_draw.DESIGNBLENDER_OT_body_line.point(tool, bpy.context, event)
                    click(cursor[0][1])
                    at = before[0].trace.points[3]
                    click(at)
                    self.assertEqual(len(tool.drawing.lines['curve'].points), 4)
                    event = SimpleNamespace(type=key, value='PRESS', ctrl=key == 'Z', oskey=False)
                    body_draw.DESIGNBLENDER_OT_body_line.modal(tool, bpy.context, event)
                    click((.6, -.7, 0))
                    event.type, event.ctrl = 'RET', False
                    body_draw.DESIGNBLENDER_OT_body_line.modal(tool, bpy.context, event)
                saved = store.load(tool.obj)
                self.assertEqual(saved.lines['curve'].points, ids)
                np.testing.assert_allclose(lines.traces(saved, tool.surface)['curve'][0].trace.points,
                                           before[0].trace.points)
                self.assertEqual(len(saved.lines[tool.line_id].points), 2)

    def test_ctrl_click_keeps_point_off_mirror_plane(self):
        tool = self.tool()
        at = tool.surface.nearest((.01, .3, 0))
        for ctrl in (True, False):
            with self.subTest(ctrl=ctrl), patch.object(view, 'hit', return_value=at), \
                    patch.object(view, 'screen', return_value=None):
                tool.line.points.clear()
                body_draw.DESIGNBLENDER_OT_body_line.point(tool, bpy.context, SimpleNamespace(
                    ctrl=ctrl, shift=False, mouse_region_x=0, mouse_region_y=0))
                point = tool.drawing.points[tool.line.points[-1]]
                self.assertEqual(point.middle, not ctrl)
                self.assertAlmostEqual(lines.spot(tool.surface, point.place)[1][0], .01 if ctrl else 0, places=6)

    def test_drawing_uses_body_collection_in_current_scene(self):
        bpy.ops.mesh.primitive_cube_add()
        body = bpy.context.object
        original = bpy.context.scene
        original.name = 'A source scene'
        first = bpy.data.collections.new('A source bodies')
        original.collection.children.link(first)
        first.objects.link(body)
        original.collection.objects.unlink(body)
        other = bpy.data.scenes.new('Z second scene')
        collection = bpy.data.collections.new('Z second bodies')
        other.collection.children.link(collection)
        collection.objects.link(body)
        bpy.context.window.scene = other
        self.addCleanup(setattr, bpy.context.window, 'scene', original)
        obj = store.create(bpy.context, body)
        self.assertIn(obj.name, collection.objects)
        self.assertNotIn(obj.name, original.objects)
        self.assertIs(store.current(bpy.context), obj)

    def test_rounded_adjacent_regions_keep_one_sewn_component(self):
        vertices, faces, all_faces, _ = lowpoly()
        mesh = bpy.data.meshes.new('Coarse body')
        mesh.from_pydata(vertices.tolist(), [], all_faces.tolist())
        body = bpy.data.objects.new('Coarse body', mesh)
        bpy.context.scene.collection.objects.link(body)
        surface = store.surface(bpy.context, body)
        side = vertices[faces].mean(axis=1)[:, 2] > np.median(vertices[faces].mean(axis=1)[:, 2])
        cuts = {e for e, owners in surface_pattern._edges(faces).items()
                if len(owners) == 1 or side[owners[0][0]] != side[owners[1][0]]}
        labels = body_surface.label_faces(faces, cuts)
        for region in np.unique(labels):
            for _ in range(10):
                chart = surface_pattern._open(faces, np.flatnonzero(labels == region), cuts)
                if len(chart.boundary) < 2:
                    break
                cuts.update(surface_pattern._bridge(chart, vertices))
        drawing, ids = lines.Drawing(), {}
        for a, b in sorted(cuts):
            for vertex in (a, b):
                if vertex not in ids:
                    face = int(np.flatnonzero((surface.triangles == vertex).any(axis=1))[0])
                    ids[vertex] = lines.add_point(drawing, surface, (face, vertices[vertex]), corner=True)
            drawing.lines[drawing.new_id()] = lines.Line([ids[a], ids[b]])
        for tri in faces:
            drawing.picks.append(lines.Pick(lines.place(surface, surface.nearest(vertices[tri].mean(axis=0)))))
        pattern = body_pattern.make(surface, drawing, None, store.cdt, .0163, .1)
        self.assertTrue(pattern.rounded)
        groups = [{i} for i in range(len(pattern.charts))]
        for a, b in pattern.seams:
            left, right = [next(group for group in groups if side[0] in group) for side in (a, b)]
            if left is not right:
                left.update(right)
                groups.remove(right)
        self.assertEqual(len(groups), 1, 'Every adjacent chosen region must be sewn across its drawn cuts')
        obj = store.create(bpy.context, body)
        store.save(obj, drawing)
        self.assertEqual(bpy.ops.designblender.body_make_pattern(), {'FINISHED'})
