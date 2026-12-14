# SPDX-License-Identifier: Apache-2.0
"""Every public function accepting garment data must declare its size policy."""
import ast
import importlib
from pathlib import Path
import unittest

from designblender.core import sizes

# Readers and builders do not mutate the supplied garment. Lists are explicit:
# a new public function must choose a boundary or explain its exemption here.
_READERS = {
    'cloth_strokes': 'pattern_paths',
    'colorways': 'color_items find at_colorway image_keys physical_key',
    'attachments': '',
    'buttons': 'on_cloth items anchors find image_ids fastened_pairs pick material_keys material_items hardware',
    'checks': 'check_seam_lengths run_all',
    'document': 'piece_edges validate piece_treatment_problems dumps',
    'draft_edits': 'largest_radius extension trimming flip_plan',
    'editing': 'edge_curve to_table to_local linked_partner copy_pieces check_edges',
    'elastic': 'related_edges drawing',
    'fabric_layout': 'layout_garment',
    'fabric_metric': 'rest_metric',
    'steam': 'grid base_points vertex_values triangle_values',
    'fabrics': 'find_fabric print_frame',
    'finish': 'build',
    'folding': 'hinges clearance find signed with_images refold',
    'graphics': 'find on_cloth top_piece pick overlaps',
    'held_points': 'attachment_points',
    'hardware': 'find problems is_image frames',
    'layers': 'contact_layers turned_pieces oriented_triangles',
    'lines': 'check_line check_curved_line expand_selection',
    'meshing': 'build',
    'mirror_sewing': 'image side_image with_images mirrors_itself',
    'mirroring': 'find_pair',
    'pattern_dxf': 'dumps',
    'pattern_files': 'chosen',
    'pattern_sizes': 'svg dxf',
    'pattern_svg': 'dumps',
    'picking': 'path_polyline piece_bounds garment_bounds pick pick_box pick_attachment',
    'puckering': 'targets bands',
    'pins': 'problems pins path_edges frame vertices',
    'placement': 'positions',
    'print_pattern': 'halve_symmetric_piece collect_piece_markings prepare_printable_pieces plan_print export_pattern_pdf',
    'quads': 'mesh build pair carry',
    'seam_allowance': 'amount has_allowance cutting_line notch_position',
    'sewing': 'path_spans walk_path max_walk_distance path_distance place_position nearest_on_path path_points side_path continue_side side_length sewn_runs seam_locations pick_seam check_cut crowded_pieces',
    'starter_jacket': 'starting_positions jacket_guides shoulder_groups is_band_gather',
    'starter_shirt': 'collar_seam folds starting_sleeves',
    'starters': 'prepare_for_save renew_ids placement_problems tshirt_bodices trouser_panels',
    'stitches': 'find segments pick',
    'surface_mesh': 'coarsen even',
    'surface_pattern': 'build',
    'body_lines': 'add_point remove_point clean',
    'surface_seams': 'supports separate placements rigid_frame',
    'symmetry': 'require_asymmetric image_fraction snap_axis',
    'tacks': 'point_problems link_problems find ends',
    'trims': 'problems find check_seam paths geometry_problem pick on_surface',
    'zippers': 'side_points hardware',
    'sizes': 'capture at_size seam_differences',
    'drape': 'pattern',
}
_HELPERS = {
    'buttons': 'mirror reconcile reframe transform symmetrize split',
    'pins': 'reframe',
    'graphics': 'reframe transform split',
    'steam': 'transform mirror symmetrize rebase clip join',
    'hardware': 'reflect mirror symmetrize',
    'tacks': 'reconcile',
    'pattern_files': 'add_path build_piece recover_allowance',
    'placement': 'move_origin',
    'stitches': 'flip_offsets cut_spans closed_cut_spans join_spans',
    'symmetry': 'rematch exact',
}
_SETTINGS = {
    'draft_edits': 'align_pieces distribute_pieces',
    'editing': 'move_pieces rotate_pieces',
    'fabrics': 'add_fabric add_saved_fabric duplicate_fabric apply_preset delete_fabric set_default_fabric set_fabric set_garment_particle_distance set_piece match_print',
    'graphics': 'reorder_graphic',
    'puckering': 'set_puckering',
    'seam_allowance': 'set_pieces set_edges',
    'starter_jacket': 'place close_shoulders',
    'starter_shirt': 'place seat_collar',
    'starters': 'place_on_human_guides clear_pieces_from_body transform_garment_placement move_guides scale_manual_guides',
}
EXEMPT = {}
for modules, reason in (
        (_READERS, 'Reads the source or builds an independent result; no source geometry changes.'),
        (_HELPERS, 'Piece-level helper inside a wrapped edit or single-size importer; tools must use the enclosing edit.'),
        (_SETTINGS, 'Changes common settings or placement, shared by all sizes; save validates the resulting document.')):
    for module, names in modules.items():
        EXEMPT.update((f'{module}.{name}', reason) for name in names.split())
EXEMPT.update((f'sizes.{name}', 'Size manager: explicitly records and validates named geometry.') for name in
              'switch add rename reorder set_base remove validate set_changes copy_changes from_percent change_length even_seam merge'.split())


EXEMPT['body_seams.synchronize'] = 'Changes an independent surface pattern before any garment is written.'

EXEMPT.update((f'mirror_sewing.{name}', 'Decides in the shown size what the image is, then calls shared edits.') for name in
              'sew slide align_zippers add_stitch set_stitch add_attachment mirror_copy'.split())
EXEMPT['draft_edits.extend_line'] = 'Checks that every size meets the same edge, then makes one shared edit.'
EXEMPT['layers.add_layer'] = 'Chooses one layout across all sizes, then makes one shared edit.'
EXEMPT['starters.merge_garment'] = 'Dispatches the complete merge to colorways.merge and sizes.merge.'
EXEMPT.update((f'colorways.{name}', 'Look-only edit: never writes geometry or size records.') for name in
              'sync switch add duplicate rename reorder remove use_fabric_in_all validate'.split())

EXEMPT['colorways.copy_looks'] = 'Refreshes every size from the saved document, retaining live pins and their size positions.'
EXEMPT['colorways.merge'] = 'Combines looks around the structure and size merge boundary in starters.'


class SizePolicyTest(unittest.TestCase):
    def test_public_core_functions_have_a_size_policy(self):
        folder = Path(sizes.__file__).parent
        seen = set()
        missing = []
        for path in sorted(folder.glob('*.py')):
            module = importlib.import_module('designblender.core.' + path.stem)
            for node in ast.parse(path.read_text()).body:
                if not isinstance(node, ast.FunctionDef) or node.name.startswith('_'):
                    continue
                args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                geometry = {'pieces', 'points', 'outline', 'lines', 'position', 'spans',
                            'start_handle', 'end_handle', 'graphics', 'buttons', 'pins', 'notches', 'buttonholes', 'hardware'}
                writes_geometry = any(
                    isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign))
                    and any(isinstance(part, ast.Attribute) and part.attr in geometry
                            for target in (n.targets if isinstance(n, ast.Assign) else [n.target])
                            for part in ast.walk(target))
                    or isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr in {'append', 'extend', 'remove', 'clear', 'pop', 'update'}
                    and isinstance(n.func.value, ast.Attribute) and n.func.value.attr in geometry
                    for n in ast.walk(node))
                if not writes_geometry and not any(arg.arg in {'garment', 'piece', 'target', 'source'} for arg in args):
                    continue
                name = f'{path.stem}.{node.name}'
                seen.add(name)
                function = getattr(module, node.name)
                if not getattr(function, 'size_edit', None) and not EXEMPT.get(name, '').strip():
                    missing.append(name)
        self.assertEqual(missing, [], 'Choose a size policy for these public core functions: '
            + ', '.join(missing) + '. Register them with sizes.bind(geometry=... or shared=...), '
            'or add an explicit exemption with a reason to test_size_policy.py. See CONTRIBUTING.md.')
        self.assertFalse(EXEMPT.keys() - seen, f'Remove stale size exemptions: {EXEMPT.keys() - seen}')
