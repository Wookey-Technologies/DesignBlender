# SPDX-License-Identifier: Apache-2.0
import unittest

import bpy

import designblender
from designblender.blender import finished_mesh, game_asset, game_mesh, pattern_editor, shape_object, state, store, workspace_tools
from designblender.core import document, editing


class WorkspaceToolsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)
        bpy.context.preferences.view.smooth_view = 0
        garment = document.new_garment('Frame test')
        piece = editing.add_rectangle(garment, 'Panel', (0, 0), (.1, .1))
        self.root = store.create(bpy.context, garment)
        bpy.context.scene.designblender.garment = self.root
        state.selection.clear()
        state.selection.add(piece.id)
        self.pattern_selection = set(state.selection)
        self.cloth = self._cube('Working cloth', 2)
        self.cloth.data[shape_object._MARK] = [piece.id]
        self.finish = self._cube('Finished cloth', 6)
        self.finish[finished_mesh.MARK] = True
        self.view = next(area for area in bpy.context.screen.areas if area.type == 'VIEW_3D')
        self.canvas = next(area for area in bpy.context.screen.areas if area.type == 'PROPERTIES')
        self.canvas.ui_type = pattern_editor.TREE_TYPE
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        self.root.select_set(True)
        bpy.context.view_layer.objects.active = self.root
        bpy.context.view_layer.update()

    def _cube(self, name, x):
        bpy.ops.mesh.primitive_cube_add(location=(x, 0, 0))
        obj = bpy.context.object
        obj.name = name
        obj.parent = self.root
        return obj

    def _context(self, area):
        return bpy.context.temp_override(area=area,
                                        region=next(r for r in area.regions if r.type == 'WINDOW'))

    def _frame(self):
        with self._context(self.canvas):
            self.assertTrue(bpy.ops.designblender.frame_garment.poll())
            self.assertEqual(bpy.ops.designblender.frame_garment(), {'FINISHED'})
        self.assertEqual(list(bpy.context.selected_objects), [self.root])
        self.assertEqual(bpy.context.view_layer.objects.active, self.root)
        self.assertEqual(state.selection, self.pattern_selection)

    def test_frame_locked_cloth_restores_lock_and_selection(self):
        self.cloth.hide_select = True
        self.view.spaces.active.region_3d.view_location = (0, 0, 0)
        self._frame()
        self.assertLess((self.view.spaces.active.region_3d.view_location - self.cloth.location).length, 1e-5)
        self.assertTrue(self.cloth.hide_select)
        self.assertFalse(self.cloth.select_get())

    def test_frame_chooses_the_visible_game_level(self):
        levels = bpy.data.collections.new('Game levels')
        bpy.context.scene.collection.children.link(levels)
        self.root[game_asset._COLLECTION] = levels
        levels[game_asset._ROOT] = self.root
        for index in range(2):
            level = self._cube('Game mesh', 10 + index)
            level[game_mesh.MARK] = index
            levels.objects.link(level)
            level.select_set(False)
        game_asset.show(self.root, 2)
        self.root.select_set(True)
        bpy.context.view_layer.objects.active = self.root
        bpy.context.view_layer.update()
        self._frame()
        self.assertLess((self.view.spaces.active.region_3d.view_location - level.location).length, 1e-5)

    def test_frame_chooses_visible_garment_for_each_local_view(self):
        other = next(area for area in bpy.context.screen.areas if area.type == 'OUTLINER')
        other.ui_type = 'VIEW_3D'
        # Only the finished cloth belongs to the second viewport's Local View.
        self.root.select_set(False)
        self.finish.select_set(True)
        bpy.context.view_layer.objects.active = self.finish
        with self._context(other):
            bpy.ops.view3d.localview(frame_selected=False)
        self.finish.select_set(False)
        self.root.select_set(True)
        bpy.context.view_layer.objects.active = self.root
        for area in (self.view, other):
            area.spaces.active.region_3d.view_location = (0, 0, 0)
        self.assertTrue(self.cloth.visible_get(view_layer=bpy.context.view_layer))
        with self._context(self.canvas):
            self.assertEqual(workspace_tools._frame_object(bpy.context, other.spaces.active), self.finish)
        self._frame()
        for area, obj in ((self.view, self.cloth), (other, self.finish)):
            self.assertLess((area.spaces.active.region_3d.view_location - obj.location).length, 1e-5)


if __name__ == '__main__':
    unittest.main()
