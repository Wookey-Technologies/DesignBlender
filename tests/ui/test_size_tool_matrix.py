# SPDX-License-Identifier: Apache-2.0
"""Exercise ordinary mouse tools in the base and another of three sizes."""
import importlib
from unittest.mock import patch

from designblender.blender import store
from designblender.core import sizes

CASES = {
    'test_draw_tools': ('draw_piece_with_clicks', 'rectangle_by_dragging_then_undo', 'circle_from_center'),
    'test_edit_tools': ('rotate_scale_and_duplicate', 'drag_point_and_edge', 'add_points', 'bend_edge_then_drag_handle', 'shape_box_select_and_delete'),
    'test_graphics': ('graphics_drag_handles_cancel_duplicate_handoff_and_undo',),
    'test_line_tools': ('draw_open_internal_line_attach_and_enter', 'internal_rectangle_and_ellipse_tools',
                        'select_internal_line_panel_and_make_piece', 'notch_hover_place_drag_and_delete'),
    'test_shape_tools': ('shape_dart_hover_preview_typed_undo_redo_escape',
                         'shape_diamond_preview_result_undo_redo_escape',
                         'shape_spread_end_middle_typed_undo_redo_escape',
                         'shape_offset_hem_outline_and_line_preview_undo_redo_escape',),
    'test_sew_tools': ('sew_several_edges_to_one', 'select_reverse_toggle_and_delete_seam', 'drag_seam_end_esc_and_undo'),
    'test_zipper_tools': ('zipper_controls_drag_undo_redo_escape_and_flip',),
    'test_placement_tools': ('place_piece_drag_turn_escape_and_undo', 'panel_slider_drag_is_one_undo_step'),
    'test_seam_allowance': ('seam_allowance_sliders_mixed_units_reset_undo_redo_reload',),
    'test_fabric_panels': ('fabric_operators_undo_and_keep_simulated_shape', 'exact_drafting_point_and_edge_sidebar_undo_redo_and_esc'),
    'test_pins': ('pins_stopped_p_key_move_kind_remove_and_undo',),
    'test_starters': ('starters_panel_add_save_and_undo', 'starters_around_body_click_drag_and_escape'),
    'test_pattern_files': ('pattern_files_round_trip_and_undo',),
    'test_mirror_tools': ('mirror_copy_alt_d_linked_edits_undo_redo',),
    'test_pleats': ('pleat_menu_kinds_flip_repeats_seams_undo_and_redo',),
    'test_stitches': ('stitch_add_click_delete_undo_and_panel_fields',),
    'test_buttons': ('buttons_place_select_move_box_duplicate_rotate_undo',),
}


def _case(module, name, current):
    def test(ui):
        original = store.create
        def create(context, garment):
            if len(garment.sizes) == 1:
                sizes.from_percent(garment, {'smaller': 90, 'other': 100})
                sizes.switch(garment, garment.base_size if current == 'base' else 'other')
            return original(context, garment)
        function = getattr(importlib.import_module(module), 'test_' + name)
        with patch.object(store, 'create', create):
            yield from function(ui)
        garment = ui.garment()
        if garment is not None:
            assert len(garment.sizes) >= 3, 'A tool dropped the garment sizes'
            for size in garment.sizes:
                sizes._check_view(sizes.at_size(garment, size.name), size.name)
    return test


for _module, _names in CASES.items():
    for _name in _names:
        for _current in ('base', 'other'):
            globals()[f'test_sizes_matrix_{_name}_{_current}'] = _case(_module, _name, _current)
