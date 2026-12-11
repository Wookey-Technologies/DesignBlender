# SPDX-License-Identifier: Apache-2.0
"""Run existing tool assertions with three sizes, in base and another size."""
import importlib
import unittest
from unittest.mock import patch

from designblender.blender import store
from designblender.core import sizes

# Reuse the operator and field assertions, including refusal and Esc behavior.
# The current shape matches the fixture; S is smaller in both runs. This lets
# each original test retain its exact picking positions and expected lengths.
CASES = {
    ('test_attachment_tools', 'AttachmentToolsTest'): (
        'commands_properties_selection_and_delete', 'field_esc_snapshot_and_external_edit'),
    ('test_stitches', 'StitchTest'): (
        'commands_fields_picking_and_delete', 'all_numeric_and_color_fields_restore_exact_snapshot',
        'seam_partial_both_sides_and_internal_line_selection'),
    ('test_trims', 'TrimBlenderTest'): (
        'controls_picking_pattern_width_material_and_delete', 'slider_and_color_cancel_restore_exact_document',
        'seam_once_and_binding_refusal'),
    ('test_buttons', 'ButtonMeshTest'): (
        'fields_multi_selection_exact_color_and_commands', 'buttonhole_fields_restore_exact_values_and_color_precision'),
    ('test_shape_tools', 'ShapeToolTest'): (
        'both_selected_closed_linked_lines_are_cut_once', 'multi_cut_refusal_leaves_saved_document_unchanged',
        'sew_cut_toggle_can_leave_both_boundaries_unsewn', 'preview_handles_unexpected_errors_and_does_not_mutate'),
    ('test_mirror_tools', 'MirrorToolsTest'): (
        'copy_placement_selection_and_drape', 'fields_rematch_selected_source_and_copy_placement', 'refusal_and_unpair'),
    ('test_line_tools', 'LinePanelAndDrawingTest'): (
        'line_properties_do_not_mutate_on_read_and_update_document',),
    ('test_elastic', 'TreatmentToolsTest'): (
        'fields_save_and_draw_elastic_and_remove_it', 'internal_line_and_seam_selections_mark_their_edges',
        'field_edit_keeps_partial_spans_and_both_sewn_elastic_layers'),
}


class SizeToolMatrixTest(unittest.TestCase):
    pass


def _case(module, class_name, method, current):
    def test(self):
        original = store.create
        roots = []
        def create(context, garment):
            sizes.from_percent(garment, {'S': 90, 'L': 100})
            sizes.switch(garment, garment.base_size if current == 'base' else 'L')
            root = original(context, garment)
            roots.append(root)
            return root
        case = getattr(importlib.import_module(module), class_name)('test_' + method)
        result = unittest.TestResult()
        with patch.object(store, 'create', create):
            case.run(result)
        failures = [text for _, text in result.failures + result.errors]
        self.assertFalse(failures, '\n'.join(failures))
        self.assertTrue(roots, 'This tool case must create a three-size garment')
        for root in roots:
            # Some cases delete objects or open another blend file.
            try:
                g = store.load(root)
            except ReferenceError:
                continue
            self.assertEqual(len(g.sizes), 3, 'The operator lost the other sizes')
            for size in g.sizes:
                sizes._check_view(sizes.at_size(g, size.name), size.name)
    return test


for (module, class_name), methods in CASES.items():
    for method in methods:
        for current in ('base', 'other'):
            setattr(SizeToolMatrixTest, f'test_{module}_{method}_{current}',
                    _case(module, class_name, method, current))
