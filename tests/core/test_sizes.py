# SPDX-License-Identifier: Apache-2.0
import copy
import json
import unittest

import numpy as np

from designblender.core import (attachments, buttons, curves, document as doc, editing, elastic,
    graphics, lines, mirroring, pattern_dxf, pattern_svg, pins, sewing, shaping, sizes, starters,
    stitches, symmetry, trims)


def box():
    garment = doc.new_garment('Sizes')
    piece = editing.add_rectangle(garment, 'Panel', (-.2, -.3), (.2, .3))
    sizes.rename(garment, 'Base', 'M')
    sizes.from_percent(garment, {'S': 90, 'L': 110})
    sizes.reorder(garment, 'S', 0)
    return garment, piece.id


class SizesTest(unittest.TestCase):
    def close(self, a, b):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    def geometry_close(self, a, b):
        for attr in ('points', 'handles', 'positions', 'notches'):
            self.assertEqual(getattr(a, attr).keys(), getattr(b, attr).keys())
            for key in getattr(a, attr):
                self.close(getattr(a, attr)[key], getattr(b, attr)[key])
        self.assertEqual(a.spans, b.spans)

    def test_sparse_changes_use_base_arc_length_and_one_key_translates(self):
        g, pid = box()
        piece = g.piece(pid)
        ids = [e.start for e in piece.outline]
        sizes._size(g, 'L').changes = doc.SizeGeometry()
        sizes.set_changes(g, [ids[0]], .02, .01, name='L')
        large = sizes.at_size(g, 'L').piece(pid)
        for key in ids:
            self.close(np.subtract(large.points[key], piece.points[key]), (.02, .01))
        sizes.set_changes(g, [ids[2]], -.02, -.01, name='L')
        large = sizes.at_size(g, 'L').piece(pid)
        # The first unchosen corner is .4 along a 1.0 meter half perimeter.
        self.close(np.subtract(large.points[ids[1]], piece.points[ids[1]]), (.004, .002))
        self.close(np.subtract(large.points[ids[3]], piece.points[ids[3]]), (-.004, -.002))
        self.assertEqual(set(sizes._size(g, 'L').changes.points), {ids[0], ids[2]})

    def test_step_order_rename_duplicate_remove_and_rebase_preserve_geometry(self):
        g, pid = box()
        ids = [g.piece(pid).outline[1].start]
        sizes.set_changes(g, ids, .01, .02, each_step=True)
        for name, step in [('S', -1), ('M', 0), ('L', 1)]:
            self.close(np.subtract(sizes.at_size(g, name).piece(pid).points[ids[0]], g.piece(pid).points[ids[0]]),
                       np.array([.01, .02]) * step)
        sizes.add(g, 'dog', source='L')
        sizes.rename(g, 'dog', 'horse')
        before = {s.name: sizes.capture(sizes.at_size(g, s.name)) for s in g.sizes}
        sizes.set_base(g, 'S')
        for name, geometry in before.items():
            self.assertEqual(sizes.capture(sizes.at_size(g, name)), geometry)
        sizes.remove(g, 'S')
        sizes.remove(g, 'M')
        sizes.remove(g, 'L')
        self.assertEqual((g.current_size, g.base_size), ('horse', 'horse'))
        with self.assertRaises(doc.DocumentError):
            sizes.remove(g, 'horse')
        doc.validate(g)

    def test_normal_point_and_handle_edits_record_only_current_size(self):
        g = doc.new_garment('Curves')
        p = editing.add_ellipse(g, 'Curve', (-.3, -.3), (.3, .3))
        sizes.add(g, 'dog')
        base = sizes.capture(g)
        sizes.switch(g, 'dog')
        point = p.outline[0].start
        editing.set_point_position(g, point, (.34, .01))
        self.assertEqual(sizes.capture(sizes.at_size(g, 'Base')), base)
        self.assertEqual(set(sizes._size(g, 'dog').changes.points), {point})
        eid = p.outline[0].id
        editing.set_handles(g, eid, start_handle=(.01, .2), end_handle=(.18, .01))
        expected = sizes.capture(g)
        sizes.switch(g, 'Base')
        sizes.switch(g, 'dog')
        self.assertEqual(sizes.capture(g), expected)
        self.assertEqual(sizes.capture(sizes.at_size(g, 'Base')), base)
        doc.validate(g)

    def test_smooth_tangents_and_square_corners_under_percent(self):
        g = starters.draft_tshirt()
        sizes.from_percent(g, {'tiny': 60, 'big': 160})
        for name, factor in [('tiny', .6), ('big', 1.6)]:
            view = sizes.at_size(g, name)
            for original, changed in zip(g.pieces, view.pieces):
                for e, other in zip(doc.piece_edges(original), doc.piece_edges(changed)):
                    self.close(editing.edge_curve(changed, other), editing.edge_curve(original, e) * factor)
            doc.validate(view)

    def test_interior_points_and_all_marks_follow_affine_growth(self):
        g = doc.new_garment('Marks')
        p = editing.add_rectangle(g, 'Panel', (-.3, -.3), (.3, .3))
        line = lines.add_line(g, p.id, [(-.1, 0), (.1, 0)])
        buttons.add(g, p.id, (.05, .1))
        buttons.add(g, p.id, (-.05, .1), buttonhole=True)
        pins.add(g, p.id, (0, -.1))
        art = graphics.add_graphic(g, p.id)
        graphics.set_graphic(g, art.id, position=(.1, -.1))
        lines.add_notch(g, p.outline[0].id, .35)
        stitches.add_stitch(g, [p.outline[0].id])
        elastic.set_edges(g, [p.outline[1].id])
        trims.add_trim(g, [p.outline[2].id])
        attachments.add_attachment(g, [p.outline[3].id], 'other')
        before = sizes.capture(g)
        sizes.from_percent(g, {'dog': 150})
        after = sizes.capture(sizes.at_size(g, 'dog'))
        for attr in ('points', 'positions'):
            for key, value in getattr(before, attr).items():
                self.close(getattr(after, attr)[key], np.array(value) * 1.5)
        self.assertEqual(before.notches, after.notches)
        self.assertEqual(before.spans, after.spans)
        self.assertEqual(sizes.at_size(g, 'dog').pieces[0].buttons[0].diameter, .015)
        self.assertEqual(sizes.at_size(g, 'dog').pieces[0].graphics[0].width, art.width)
        doc.validate(g)

    def test_structural_edits_replay_in_base_and_other_size(self):
        def seed(kind):
            g, pid = box()
            if kind in {'cut', 'spread', 'pleat', 'delete_line'}:
                line = lines.add_line(g, pid, [g.piece(pid).outline[0].start, g.piece(pid).outline[2].start])
                return g, (line,)
            if kind == 'join':
                line = lines.add_line(g, pid, [g.piece(pid).outline[0].start, g.piece(pid).outline[2].start])
                shaping.cut(g, line)
                return g, (g.seams[0].id,)
            if kind == 'delete_point':
                point, _ = editing.split_edge(g, g.piece(pid).outline[0].id, .4)
                return g, (point,)
            if kind == 'split_edge':
                return g, (g.piece(pid).outline[0].id, .4)
            if kind == 'set_curved':
                return g, (g.piece(pid).outline[0].id, True)
            if kind == 'add_dart':
                return g, (g.piece(pid).outline[0].id, .5, .04, .08)
            if kind == 'add_diamond_dart':
                return g, (pid, (0, 0), .03, .1)
            if kind == 'duplicate_pieces':
                return g, ([pid], (.6, 0))
            if kind in {'delete_pieces', 'mirror_copy'}:
                return g, ([pid],)
            if kind == 'offset_outline':
                return g, (pid, .01)
            return g, ()
        operations = [editing.split_edge, editing.delete_point, editing.set_curved, editing.duplicate_pieces,
                      editing.delete_pieces, mirroring.mirror_copy, shaping.cut, shaping.join,
                      editing.delete_line, shaping.add_dart, shaping.add_diamond_dart, shaping.offset_outline]
        for operation in operations:
            for name in ('M', 'L'):
                with self.subTest(operation=operation.__name__, size=name):
                    g, args = seed(operation.__name__)
                    sizes.switch(g, name)
                    expected = {s.name: sizes.at_size(g, s.name) for s in g.sizes}
                    for view in expected.values():
                        operation(view, *args)
                    operation(g, *args)
                    for size, view in expected.items():
                        self.geometry_close(sizes.capture(sizes.at_size(g, size)), sizes.capture(view))
                    doc.validate(g)

    def test_split_and_merge_carry_spans_notches_and_curves_without_jumps(self):
        g = doc.new_garment('Features')
        a = editing.add_ellipse(g, 'A', (-.3, -.4), (.3, .4))
        b = editing.add_ellipse(g, 'B', (.5, -.4), (1.1, .4))
        edge = a.outline[0].id
        sewing.add_seam(g, [doc.Span(edge, .1, .9)], [doc.Span(b.outline[0].id, .1, .9)])
        lines.add_notch(g, edge, .8)
        stitches.add_stitch(g, [edge])
        elastic.set_edges(g, [edge])
        trims.add_trim(g, [edge])
        attachments.add_attachment(g, [edge], 'other')
        sizes.from_percent(g, {'S': 80, 'L': 130})
        snapshots = {s.name: sizes.at_size(g, s.name) for s in g.sizes}
        point, new = editing.split_edge(g, edge, .4)
        for name, old in snapshots.items():
            view = sizes.at_size(g, name)
            self.assertEqual(len(view.stitches[0].spans), 2)
            self.assertEqual(view.pieces[0].notches[0].edge, new)
            self.assertAlmostEqual(sewing.side_length(view, view.seams[0].a), sewing.side_length(old, old.seams[0].a), places=8)
        editing.delete_point(g, point)
        doc.validate(g)

    def test_symmetry_and_linked_mirrors_follow_each_size(self):
        g, pid = box()
        symmetry.make_symmetric(g, pid)
        sizes.switch(g, 'L')
        p = g.piece(pid)
        point = next(i for i, pos in p.points.items() if pos[0] > 0)
        editing.set_point_position(g, point, (.25, p.points[point][1]))
        for size in g.sizes:
            doc.validate(sizes.at_size(g, size.name))
        symmetry.clear_symmetry(g, [pid])
        mirror = mirroring.mirror_copy(g, [pid])[0]
        for size in g.sizes:
            view = sizes.at_size(g, size.name)
            doc.validate(view)
            pair = view.pairs[0]
            for key, value in view.piece(pid).points.items():
                self.close(view.piece(mirror.id).points[pair.match[key]], np.array(value) * (-1, 1))

    def test_seam_differences_and_even_action(self):
        g = doc.new_garment('Seams')
        a = editing.add_rectangle(g, 'A', (0, 0), (.3, .5))
        b = editing.add_rectangle(g, 'B', (.5, 0), (.8, .5))
        seam = sewing.add_seam(g, [doc.Span(a.outline[1].id)], [doc.Span(b.outline[1].id)])
        sizes.from_percent(g, {'L': 110})
        sizes.switch(g, 'L')
        editing.set_edge_length(g, b.outline[1].id, .6)
        differences = sizes.seam_differences(g)
        self.assertEqual(len(differences), 1)
        self.assertEqual(differences[0][:2], ('L', seam.id))
        self.assertAlmostEqual(differences[0][2], .05)
        sizes.even_seam(g, 'L', seam.id)
        self.assertEqual(sizes.seam_differences(g), [])

    def test_edge_and_measured_chain_change_and_mirrored_copy(self):
        g, pid = box()
        edge = g.piece(pid).outline[0]
        sizes.change_length(g, [doc.Span(edge.id)], .02, each_step=True)
        for name, length in [('S', .38), ('M', .4), ('L', .42)]:
            self.assertAlmostEqual(sewing.side_length(sizes.at_size(g, name), [doc.Span(edge.id)]), length)
        sizes.switch(g, 'L')
        sizes.copy_changes(g, edge.end, [edge.start], mirror_x=True)
        delta = sizes._size(g, 'L').changes.points
        self.close(delta[edge.start], np.array(delta[edge.end]) * (-1, 1))

    def test_invalid_size_refused_atomically_and_named(self):
        g, pid = box()
        sizes.switch(g, 'L')
        before = doc.dumps(g)
        p = g.piece(pid)
        with self.assertRaisesRegex(ValueError, 'L'):
            editing.set_point_position(g, p.outline[0].start, p.points[p.outline[2].start])
        self.assertEqual(doc.dumps(g), before)
        with self.assertRaisesRegex(doc.DocumentError, 'L'):
            sizes.from_percent(g, {'L': .00001})
        self.assertEqual(doc.dumps(g), before)

    def test_old_migration_newer_rejection_and_size_round_trip(self):
        g, _ = box()
        sizes.switch(g, 'L')
        self.assertEqual(doc.loads(doc.dumps(g)), g)
        data = json.loads(doc.dumps(sizes.at_size(g, 'M')))
        data['schema_version'] = 12
        for key in ('sizes', 'base_size', 'current_size', 'size_base'):
            del data['garment'][key]
        old = doc.loads(json.dumps(data))
        self.assertEqual([s.name for s in old.sizes], ['Base'])
        self.assertEqual(old.pieces, sizes.at_size(g, 'M').pieces)
        data['schema_version'] = 14
        with self.assertRaises(doc.DocumentError):
            doc.loads(json.dumps(data))

    def test_union_merge_and_renewal_keep_all_size_geometry_and_source(self):
        a, _ = box()
        b, _ = box()
        sizes.rename(b, 'S', 'cat')
        sizes.rename(b, 'L', 'horse')
        sizes.switch(b, 'horse')
        before = doc.dumps(b)
        ids, mapping = starters.merge_garment(a, b)
        self.assertEqual([s.name for s in a.sizes], ['S', 'M', 'L', 'cat', 'horse'])
        for name in ('M', 'cat', 'horse'):
            source = sizes.capture(sizes.at_size(b, name))
            merged = sizes.capture(sizes.at_size(a, name))
            for key, point in source.points.items():
                self.close(merged.points[mapping[key]], point)
        self.assertEqual(doc.dumps(b), before)
        renewed = starters.renew_ids(a)
        self.assertEqual([s.name for s in renewed.sizes], [s.name for s in a.sizes])
        doc.validate(renewed)

    def test_current_and_all_size_exports_restore_named_sizes_and_selected_pieces(self):
        g, pid = box()
        sizes.switch(g, 'L')
        before = doc.dumps(g)
        for codec in (pattern_dxf, pattern_svg):
            current = codec.loads(codec.dumps(g))
            self.assertEqual(len(current.pieces), 1)
            self.assertIsNone(current.garment)
            text = codec.dumps(g, [pid], all_sizes=True)
            result = codec.loads(text)
            self.assertEqual(doc.dumps(result.garment), before)
            self.assertIn('L', text if codec is pattern_svg else codec.dumps(g, all_sizes=True))
        self.assertEqual(doc.dumps(g), before)

    def test_print_view_is_independent_and_starters_have_five_valid_sizes(self):
        for kind in ('tshirt', 'trousers', 'skirt'):
            g = starters.draft(kind)
            sizes.rename(g, 'Base', 'M')
            sizes.from_percent(g, {'XS': 90, 'S': 95, 'L': 105, 'XL': 110})
            for name in ('XS', 'S', 'M', 'L', 'XL'):
                view = sizes.at_size(g, name)
                sizes._check_view(view, name)
                self.assertEqual(len(view.sizes), 1)
            text = doc.dumps(g)
            sizes.at_size(g, 'XS').pieces[0].points.clear()
            self.assertEqual(doc.dumps(g), text)
        tube = starters.draft_tube(start_girth=.25, end_girth=.3, length=.12)
        sizes.rename(tube, 'Base', 'dog')
        sizes.from_percent(tube, {'cat': 50, 'horse': 250})
        doc.validate(tube)

    def test_zero_change_is_an_explicit_anchor(self):
        g = doc.new_garment('Zero key')
        p = editing.add_rectangle(g, 'Box', (0, 0), (.4, .6))
        ids = [e.start for e in p.outline]
        sizes.add(g, 'L')
        sizes.set_changes(g, [ids[0]], 0, 0, name='L')
        sizes.set_changes(g, [ids[2]], .02, .02, name='L')
        self.close(sizes.at_size(g, 'L').piece(p.id).points[ids[0]], p.points[ids[0]])
        self.assertEqual(set(sizes._size(g, 'L').changes.points), {ids[0], ids[2]})

    def test_pleat_spread_internal_offsets_and_unfold_in_both_sizes(self):
        from pleat_samples import panel
        for operation in ('pleat', 'spread', 'offset_line', 'unfold'):
            for current in ('Base', 'L'):
                with self.subTest(operation=operation, current=current):
                    if operation == 'unfold':
                        g = doc.new_garment('Half')
                        p = editing.add_rectangle(g, 'Half', (0, 0), (.2, .4))
                        # Its left edge is the fold line.
                        args, fn = (p.id, p.outline[-1].id), symmetry.unfold
                    else:
                        g, p, lid = panel()
                        if operation == 'pleat':
                            args, fn = (lid, .01), shaping.pleat
                        elif operation == 'spread':
                            args, fn = (lid, .01, .02), shaping.spread
                        else:
                            args, fn = (lid, .01), shaping.offset_line
                    sizes.from_percent(g, {'L': 120})
                    sizes.switch(g, current)
                    expected = {s.name: sizes.at_size(g, s.name) for s in g.sizes}
                    for view in expected.values():
                        fn(view, *args)
                    fn(g, *args)
                    for name, view in expected.items():
                        self.geometry_close(sizes.capture(sizes.at_size(g, name)), sizes.capture(view))
                    doc.validate(g)

    def test_base_edit_that_breaks_another_size_is_refused(self):
        g = doc.new_garment('Cross size validation')
        p = editing.add_rectangle(g, 'Box', (0, 0), (.4, .6))
        sizes.from_percent(g, {'tiny': 10})
        before = doc.dumps(g)
        # Valid in Base, but it moves tiny's corner past the opposite side.
        with self.assertRaisesRegex(ValueError, 'tiny'):
            editing.set_point_position(g, p.outline[0].start, (-.18, -.2))
        self.assertEqual(doc.dumps(g), before)

    def test_bad_size_records_and_duplicate_names_are_rejected(self):
        g, pid = box()
        text = doc.dumps(g)
        for mutate in (lambda w: w.sizes.append(copy.deepcopy(w.sizes[0])),
                       lambda w: setattr(w, 'current_size', 'missing'),
                       lambda w: w.sizes[0].changes.points.update({'point-999': (0, 0)}),
                       lambda w: w.size_base.points.clear()):
            work = copy.deepcopy(g)
            mutate(work)
            with self.assertRaises(doc.DocumentError):
                doc.dumps(work)
        self.assertEqual(doc.dumps(g), text)

    def test_sparse_curve_handles_keep_shared_tangents_smooth(self):
        g = doc.new_garment('Smooth')
        p = editing.add_ellipse(g, 'Ellipse', (-.3, -.2), (.3, .2))
        sizes.add(g, 'L')
        ids = [e.start for e in p.outline]
        sizes.set_changes(g, [ids[0]], .04, .02, name='L')
        sizes.set_changes(g, [ids[2]], -.02, 0, name='L')
        view = sizes.at_size(g, 'L').pieces[0]
        for before, after in zip(view.outline, view.outline[1:] + view.outline[:1]):
            a = -np.array(before.end_handle)
            b = np.array(after.start_handle)
            self.assertAlmostEqual(a[0] * b[1] - a[1] * b[0], 0, places=12)
            self.assertGreater(a @ b, 0)
        doc.validate(g)

    def test_measurement_total_for_a_chain(self):
        g, pid = box()
        edges = g.piece(pid).outline[:2]
        spans = [doc.Span(e.id) for e in edges]
        sizes.change_length(g, spans, .04, each_step=True)
        for name, total in [('S', .96), ('M', 1.), ('L', 1.04)]:
            self.assertAlmostEqual(sewing.side_length(sizes.at_size(g, name), spans), total)
        doc.validate(g)

    def test_single_named_size_merge_keeps_its_name(self):
        source = doc.new_garment('Cat')
        editing.add_rectangle(source, 'Collar', (0, 0), (.2, .1))
        sizes.rename(source, 'Base', 'cat')
        target = doc.new_garment('Target')
        starters.merge_garment(target, source)
        self.assertEqual([s.name for s in target.sizes], ['cat'])
        self.assertEqual(target.base_size, 'cat')
        doc.validate(target)


class SizeReviewTest(unittest.TestCase):
    def test_damaged_outline_loads_for_repair_like_a_single_size_file(self):
        g, pid = box()
        p = g.piece(pid)
        point = p.outline[0].start
        opposite = p.points[p.outline[2].start]
        data = json.loads(doc.dumps(g))
        large = next(s for s in data['garment']['sizes'] if s['name'] == 'L')
        large['changes']['points'][point] = list(np.subtract(np.array(opposite) * 1.1, g.size_base.points[point]))
        damaged = doc.loads(json.dumps(data))
        self.assertEqual(len(damaged.sizes), 3)
        with self.assertRaisesRegex(ValueError, 'L'):
            doc.dumps(damaged)
        sizes.from_percent(damaged, {'L': 110})
        doc.dumps(damaged)
        single = json.loads(doc.dumps(sizes.at_size(g, 'M')))
        single['garment']['pieces'][0]['points'][point] = list(opposite)
        self.assertEqual(len(doc.loads(json.dumps(single)).pieces), 1)

    def test_unchanged_piece_checks_are_reused_and_direct_edits_invalidate_them(self):
        from unittest.mock import patch
        g, pid = box()
        editing.add_rectangle(g, 'Other', (.7, 0), (1, .4))
        sizes._piece_checks.clear()
        doc.validate(g)
        sizes.switch(g, 'L')
        p = g.piece(pid)
        point = p.outline[0].start
        original = shaping._check_piece_geometry
        with patch.object(shaping, '_check_piece_geometry', wraps=original) as check:
            editing.set_point_position(g, point, np.add(p.points[point], (.001, 0)))
            self.assertEqual(len(check.call_args_list), 1)
            doc.dumps(g)
            self.assertEqual(len(check.call_args_list), 1)
        # A direct change to a saved size cannot hide behind a previous check.
        sizes._size(g, 'S').changes.points[point] = (10, -10)
        with self.assertRaisesRegex(ValueError, 'S'):
            doc.dumps(g)

    def test_drag_defers_other_sizes_but_release_refuses_the_whole_edit(self):
        from unittest.mock import patch
        g = doc.new_garment('Drag')
        p = editing.add_rectangle(g, 'Box', (0, 0), (.4, .6))
        sizes.from_percent(g, {'tiny': 10, 'L': 110, 'XL': 120, 'XXL': 130})
        before = doc.dumps(g)
        point = p.outline[0].start
        preview = editing.copy_pieces(g, [p.id])
        with patch.object(sizes, '_check_view', side_effect=AssertionError('Checked another size during drag')):
            with sizes.preview():
                editing.set_point_position(preview, point, (-.18, -.2))
        self.assertEqual(doc.dumps(g), before)
        with self.assertRaisesRegex(ValueError, 'tiny'):
            editing.set_point_position(g, point, (-.18, -.2))
        self.assertEqual(doc.dumps(g), before)

    def test_names_escaping_and_non_latin_round_trip(self):
        g, pid = box()
        for name in (' m ', 'l', ' L ', 'M'):
            with self.assertRaisesRegex(ValueError, 'already exists'):
                sizes.add(g, name)
        for name in ('猫', '大型犬', 'XL <&> "雪" /:*?\\', 'é'):
            sizes.add(g, name, source='L')
        text = doc.dumps(g)
        for codec in (pattern_dxf, pattern_svg):
            restored = codec.loads(codec.dumps(g, all_sizes=True)).garment
            self.assertEqual(doc.dumps(restored), text)
        for name in [s.name for s in g.sizes] * 2:
            before = sizes.capture(sizes.at_size(g, name))
            sizes.switch(g, name)
            self.assertEqual(sizes.capture(g), before)

    def test_features_together_nonuniform_and_animal_growth(self):
        g = doc.new_garment('Features')
        p = editing.add_rectangle(g, 'Panel', (-.5, -.5), (.5, .5))
        line = lines.add_rectangle(g, p.id, (-.1, -.1), (.1, .1))
        lines.set_hole(g, [line], True)
        shaping.add_dart(g, p.outline[0].id, .5, .04, .06)
        pleat_line = lines.add_line(g, p.id, [(p.outline[-1].id, .3), (p.outline[1].id, .7)])
        shaping.pleat(g, pleat_line, .01)
        p = g.piece(p.id)
        buttons.add(g, p.id, (.25, .25))
        buttons.add(g, p.id, (.3, .25), buttonhole=True)
        pins.add(g, p.id, (-.3, .3))
        graphics.add_graphic(g, p.id)
        lines.add_notch(g, p.outline[1].id, .5)
        stitches.add_stitch(g, [p.outline[1].id])
        elastic.set_edges(g, [p.outline[1].id])
        trims.add_trim(g, [p.outline[1].id])
        attachments.add_attachment(g, [p.outline[1].id], 'other')
        q = editing.add_rectangle(g, 'Symmetric', (-.3, .8), (.3, 1.2))
        symmetry.make_symmetric(g, q.id)
        mirrored = mirroring.mirror_copy(g, [p.id])[0]
        seam = sewing.add_seam(g, [doc.Span(p.outline[1].id)], [doc.Span(mirrored.outline[1].id)])
        sewing.set_zipper(g, [seam.id], True)
        sizes.from_percent(g, {'cat': 50, 'horse': 250})
        # A zero anchor and a far different movement give nonuniform growth.
        sizes.set_changes(g, [q.outline[0].start], 0, -.1, name='horse')
        for name in ('Base', 'cat', 'horse'):
            sizes.switch(g, name)
            own = g.piece(p.id)
            editing.transform_points(g, [own.outline[-1].start], offset=(.0001, 0))
            own = g.piece(p.id)
            graphics.set_graphic(g, own.graphics[0].id, position=np.add(own.graphics[0].position, (.0001, 0)))
            own = g.piece(p.id)
            pins.set(g, [own.pins[0].id], position=np.add(own.pins[0].position, (.0001, 0)))
            doc.validate(g)
            before = doc.dumps(g)
            for codec in (pattern_dxf, pattern_svg):
                self.assertEqual(doc.dumps(codec.loads(codec.dumps(g, all_sizes=True)).garment), before)

    def test_first_bend_promotes_straight_edges_without_bending_other_sizes(self):
        for current in ('M', 'L'):
            with self.subTest(size=current):
                g, pid = box()
                edge = g.piece(pid).outline[0].id
                sizes.switch(g, current)
                expected = {s.name: editing.edge_curve(sizes.at_size(g, s.name).piece(pid),
                            sizes.at_size(g, s.name).edge_owners()[edge][1]) for s in g.sizes}
                editing.bend_edge(g, edge, .5, (0, .01))
                for size in g.sizes:
                    p, e = sizes.at_size(g, size.name).edge_owners()[edge]
                    curve = editing.edge_curve(p, e)
                    if size.name == current:
                        self.assertGreater(np.linalg.norm(curves.evaluate(curve, .5)
                            - curves.evaluate(expected[size.name], .5)), .009)
                    else:
                        np.testing.assert_allclose(curve, curves.line_to_cubic(expected[size.name]), atol=1e-9)
                doc.dumps(g)

    def test_ambiguous_merge_names_refuse_before_changing_the_target(self):
        a, _ = box()
        b, _ = box()
        sizes.rename(b, 'M', ' m ')
        before = doc.dumps(a)
        with self.assertRaisesRegex(ValueError, 'spaces or case'):
            starters.merge_garment(a, b)
        self.assertEqual(doc.dumps(a), before)
