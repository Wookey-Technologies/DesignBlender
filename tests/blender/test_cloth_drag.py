# SPDX-License-Identifier: Apache-2.0
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import bpy
import numpy as np
from mathutils import Matrix, Vector

from designblender.blender import cloth_drag, shape_object, store
from designblender.core.document import new_garment


def grid(side=114):
    x, y = np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side))
    rest = np.column_stack([x.ravel(), y.ravel()])
    a = (np.arange(side - 1)[:, None] * side + np.arange(side - 1)).ravel()
    triangles = np.concatenate([np.column_stack([a, a + 1, a + side]),
                                np.column_stack([a + 1, a + side + 1, a + side])])
    return SimpleNamespace(rest=rest, triangles=triangles, pieces=["sheet"],
                           vertex_piece=np.zeros(len(rest), int))


class PatchTest(unittest.TestCase):
    def test_pattern_radius_same_piece_and_starting_offsets(self):
        mesh = grid(101)
        # A second piece overlaps in both pattern space and 3D.
        n = len(mesh.rest)
        mesh.rest = np.tile(mesh.rest, (2, 1))
        mesh.vertex_piece = np.repeat([0, 1], n)
        positions = np.column_stack([mesh.rest * (3, 0.1), np.ones(2 * n)])
        triangle = 5049
        point = positions[mesh.triangles[triangle]].mean(axis=0)
        locked = np.zeros(2 * n, bool)
        vertices, offsets = cloth_drag.patch(mesh, locked, triangle, positions, point)
        center = mesh.rest[mesh.triangles[triangle]].mean(axis=0)
        expected = np.flatnonzero((mesh.vertex_piece == 0)
                                  & (np.linalg.norm(mesh.rest - center, axis=1) <= 0.02))
        np.testing.assert_array_equal(vertices, expected)
        self.assertGreater(len(vertices), 8)
        np.testing.assert_allclose(offsets + point, positions[vertices])
        locked[:] = True
        self.assertEqual(len(cloth_drag.patch(mesh, locked, triangle, positions, point)[0]), 0)

    def test_coarse_cloth_holds_the_nearest_corner(self):
        mesh = grid(2)
        positions = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
        vertices, _ = cloth_drag.patch(mesh, np.zeros(4, bool), 0, positions, (0.3, 0.3, 1))
        np.testing.assert_array_equal(vertices, [0])

    def test_body_outside_local_view_does_not_block_displayed_cloth(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = grid(11)
        root = store.create(bpy.context, new_garment("Sheet"))
        positions = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
        obj = shape_object.show(root, mesh, positions)
        bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.5, 0.5, 2))
        body = bpy.context.object
        context = bpy.context
        area = next(a for a in context.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        view = area.spaces.active.region_3d
        drag = cloth_drag.Drag(mock.Mock(), mesh, np.zeros(len(positions), bool), positions)
        event = SimpleNamespace(mouse_x=0, mouse_y=0)
        with mock.patch.object(cloth_drag, "view_at", return_value=(area, region, view)), \
             mock.patch.object(cloth_drag, "ray", return_value=(Vector((0.503, 0.503, 3)), Vector((0, 0, -1)))), \
             context.temp_override(area=area, region=region):
            self.assertFalse(drag.press(context, event, obj))
            body.select_set(False)
            obj.select_set(True)
            bpy.ops.view3d.localview(frame_selected=False)
            try:
                self.assertFalse(body.visible_in_viewport_get(area.spaces.active))
                self.assertTrue(drag.press(context, event, obj))
            finally:
                drag.release()
                bpy.ops.view3d.localview(frame_selected=False)

    def test_collection_instances_follow_view_visibility(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = grid(11)
        root = store.create(bpy.context, new_garment("Sheet"))
        positions = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
        obj = shape_object.show(root, mesh, positions)
        bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.5, 0.5, 2))
        body = bpy.context.object
        collection = bpy.data.collections.new("Body")
        collection.objects.link(body)
        for parent in list(body.users_collection):
            if parent != collection:
                parent.objects.unlink(body)
        instance = bpy.data.objects.new("Body instance", None)
        instance.instance_type, instance.instance_collection = "COLLECTION", collection
        bpy.context.scene.collection.objects.link(instance)
        context = bpy.context
        area = next(a for a in context.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        view = area.spaces.active.region_3d
        drag = cloth_drag.Drag(mock.Mock(), mesh, np.zeros(len(positions), bool), positions)
        with mock.patch.object(cloth_drag, "view_at", return_value=(area, region, view)), \
             mock.patch.object(cloth_drag, "ray", return_value=(Vector((0.503, 0.503, 3)), Vector((0, 0, -1)))), \
             context.temp_override(area=area, region=region):
            self.assertFalse(drag.press(context, SimpleNamespace(mouse_x=0, mouse_y=0), obj))
            obj.select_set(True)
            instance.select_set(True)
            bpy.ops.view3d.localview(frame_selected=False)
            try:
                self.assertFalse(drag.press(context, SimpleNamespace(mouse_x=0, mouse_y=0), obj))
            finally:
                bpy.ops.view3d.localview(frame_selected=False)
            # The source is visible elsewhere; its instance in front is excluded.
            context.scene.collection.children.link(collection)
            body.location.x += 2
            instance.location.x -= 2
            instance.select_set(False)
            body.select_set(True)
            bpy.ops.view3d.localview(frame_selected=False)
            try:
                self.assertFalse(instance.visible_in_viewport_get(area.spaces.active))
                self.assertTrue(drag.press(context, SimpleNamespace(mouse_x=0, mouse_y=0), obj))
            finally:
                drag.release()
                bpy.ops.view3d.localview(frame_selected=False)

    def test_picking_25000_displayed_triangles_is_fast_and_respects_occlusion(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = grid()
        root = store.create(bpy.context, new_garment("Sheet"))
        root.matrix_world = Matrix.Translation((2, 3, 4))
        bpy.context.view_layer.update()
        positions = np.column_stack([mesh.rest, np.ones(len(mesh.rest))])
        obj = shape_object.show(root, mesh, positions)
        context = bpy.context
        area = next(a for a in context.screen.areas if a.type == "VIEW_3D")
        region = next(r for r in area.regions if r.type == "WINDOW")
        view = area.spaces.active.region_3d
        runner = mock.Mock()
        drag = cloth_drag.Drag(runner, mesh, np.zeros(len(positions), bool), positions)
        event = SimpleNamespace(mouse_x=0, mouse_y=0)
        seconds = []
        with mock.patch.object(cloth_drag, "view_at", return_value=(area, region, view)), \
             mock.patch.object(cloth_drag, "ray", return_value=(Vector((0.503, 0.503, 3)), Vector((0, 0, -1)))):
            for i in range(10):
                current = positions + (0, 0, 0.05 * i)
                shape_object.move(obj, current)
                drag.positions = current
                began = time.perf_counter()
                self.assertTrue(drag.press(context, event, obj))
                seconds.append(time.perf_counter() - began)
                vertices, targets = runner.grab.call_args.args
                self.assertGreater(len(vertices), 8)
                np.testing.assert_allclose(targets, current[vertices])
                self.assertAlmostEqual(drag.point.z, 1 + 0.05 * i, places=5)
                drag.release()
            bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.5, 0.5, 2))
            self.assertFalse(drag.press(context, event, obj))
            context.object.hide_set(True)
            self.assertTrue(drag.press(context, event, obj))
            drag.release()
            obj.hide_set(True)
            self.assertFalse(drag.press(context, event, obj))
        print(f"{len(mesh.triangles)} triangles picked in {max(seconds) * 1000:.1f} ms at most ", end="")
        self.assertLess(max(seconds), 0.05)
