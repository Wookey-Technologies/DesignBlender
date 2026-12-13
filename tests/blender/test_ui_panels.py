# SPDX-License-Identifier: Apache-2.0
"""The drape workflow stays ahead of secondary forms after registration."""
import unittest
from types import SimpleNamespace

import bpy

import designblender
from designblender.blender import (
    body_draw, check_tools, colorway_tools, fabric_panels, finished_mesh, fit_map, game_asset,
    graphic_tools, hardware_tools, pin_tools, placement_tools, sansar_export,
    select_panels, simulate, starter_tools, state, steam, stitch_tools, store, tack_tools,
)
from designblender.core import document, editing


class WorkflowPanelsTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        designblender.register()
        self.addCleanup(designblender.unregister)

    def test_registered_drape_workflow_order_and_optional_forms(self):
        workflow = (
            starter_tools.DESIGNBLENDER_PT_starters, simulate.DESIGNBLENDER_PT_simulate,
            placement_tools.DESIGNBLENDER_PT_placement, pin_tools.DESIGNBLENDER_PT_pins,
            fit_map.DESIGNBLENDER_PT_fit_map, check_tools.DESIGNBLENDER_PT_checks,
            finished_mesh.DESIGNBLENDER_PT_finished_mesh, sansar_export.DESIGNBLENDER_PT_sansar_export,
            game_asset.DESIGNBLENDER_PT_game_asset,
        )
        orders = [panel.bl_order for panel in workflow]
        self.assertEqual(orders, sorted(set(orders)))
        self.assertGreaterEqual(min(orders), 0)  # Blender clamps negative panel orders.
        for panel in workflow:
            self.assertIs(getattr(bpy.types, panel.__name__), panel)
        for panel in (steam.DESIGNBLENDER_PT_steam, colorway_tools.DESIGNBLENDER_PT_colorways_3d,
                      body_draw.DESIGNBLENDER_PT_body_lines, hardware_tools.DESIGNBLENDER_PT_hardware_3d):
            self.assertGreater(panel.bl_order, orders[-1])
        for panel in (*workflow[3:], steam.DESIGNBLENDER_PT_steam, colorway_tools.DESIGNBLENDER_PT_colorways_3d,
                      tack_tools.DESIGNBLENDER_PT_tacks, fabric_panels.DESIGNBLENDER_PT_fabric_behavior):
            self.assertIn('DEFAULT_CLOSED', panel.bl_options)

    def test_fixed_inspector_and_separate_fabric_details(self):
        self.assertEqual(fabric_panels.DESIGNBLENDER_PT_selected_item.bl_parent_id, 'DESIGNBLENDER_PT_garment')
        for old in ('DESIGNBLENDER_PT_piece', 'DESIGNBLENDER_PT_point', 'DESIGNBLENDER_PT_edge', 'DESIGNBLENDER_PT_seam'):
            self.assertFalse(hasattr(bpy.types, old), old)
        self.assertEqual(fabric_panels.DESIGNBLENDER_PT_fabric.bl_category, 'Fabric')
        self.assertEqual(colorway_tools.DESIGNBLENDER_PT_colorways.bl_category, 'Fabric')
        for panel in (graphic_tools.DESIGNBLENDER_PT_graphics, stitch_tools.DESIGNBLENDER_PT_stitches):
            self.assertEqual(panel.bl_category, 'Details')

    def test_3d_fabric_behavior_is_a_closed_child_with_all_physics_fields(self):
        garment = document.new_garment('Fabric selection')
        piece = editing.add_rectangle(garment, 'Front', (0, 0), (.3, .4))
        bpy.context.scene.designblender.garment = store.create(bpy.context, garment)
        state.garment(bpy.context)
        state.selection.add(piece.id)
        self.addCleanup(state.selection.clear)
        panel = bpy.types.DESIGNBLENDER_PT_fabric_behavior_3d
        self.assertIn(panel, select_panels._CLASSES)
        self.assertEqual(panel.bl_parent_id, 'DESIGNBLENDER_PT_fabric_3d')
        self.assertEqual(panel.bl_space_type, 'VIEW_3D')
        self.assertIn('DEFAULT_CLOSED', panel.bl_options)
        self.assertTrue(panel.poll(bpy.context))
        props = []
        layout = SimpleNamespace(prop=lambda data, field, **kw: props.append(field))
        panel.draw(SimpleNamespace(layout=layout), bpy.context)
        self.assertEqual(set(props), {'fabric_density', 'fabric_stretch_warp', 'fabric_stretch_weft',
                                    'fabric_shear', 'fabric_bend_warp', 'fabric_bend_weft',
                                    'fabric_buckling', 'fabric_friction', 'fabric_thickness'})
        state.selection.clear()
        self.assertFalse(panel.poll(bpy.context))


if __name__ == '__main__':
    unittest.main()
