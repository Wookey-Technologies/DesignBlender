# SPDX-License-Identifier: Apache-2.0
import copy
import json
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from designblender.core import curves, document as d, editing, lines, mirroring, pattern_dxf, pattern_svg, polylines, seam_allowance as sa, shaping, symmetry
from designblender.core.pattern_files import PatternError, recover_allowance
from small_details import CASES, pattern
from stitch_samples import tank
from test_join import cut_fixture, two_rectangles
from pleat_samples import panel


class AllowanceTest(unittest.TestCase):
    def rectangle(self):
        g = d.new_garment('Allowance')
        return g, editing.add_rectangle(g, 'Front', (0, 0), (.4, .6))

    def clean(self, p):
        before = copy.deepcopy(p)
        path = sa.cutting_line(p)
        self.assertEqual(p, before)
        np.testing.assert_array_equal(path[0], path[-1])
        a, b = path[:-1], path[1:]
        i, j = polylines.candidates(a, b, a, b)
        keep = (j > i + 1) & ~((i == 0) & (j == len(a) - 1))
        self.assertTrue((polylines.segment_distance(a[i[keep]], b[i[keep]], a[j[keep]], b[j[keep]]) > 1e-12).all())
        sew = np.vstack([curves.flatten(editing.edge_curve(p, e), 2e-6)[:-1] for e in p.outline])
        outside = ~polylines.contains(path, sew)
        if outside.any():
            self.assertLessEqual(polylines.distance_to_segments(sew[outside], path[:-1], path[1:]).max(), .00005)
        return path

    def test_defaults_validation_and_every_older_version(self):
        g, p = self.rectangle()
        self.assertEqual(p.seam_allowance, 0)
        self.assertTrue(all(e.seam_allowance is None for e in p.outline))
        for version in range(1, 8):
            data = json.loads(d.dumps(g)); data['schema_version'] = version
            for piece in data['garment']['pieces']:
                del piece['seam_allowance']
                for e in piece['outline']:
                    del e['seam_allowance']
            old = d.loads(json.dumps(data))
            self.assertEqual(old, g)
        sa.set_pieces(g, [p.id], .01)
        sa.set_edges(g, [p.outline[0].id], 0)
        self.assertEqual(d.loads(d.dumps(g)), g)
        self.assertEqual(json.loads(d.dumps(g))['schema_version'], d.SCHEMA_VERSION)
        for bad in (-.001, float('nan'), float('inf'), True, '1'):
            for target in (p, p.outline[0]):
                original = target.seam_allowance
                target.seam_allowance = bad
                with self.assertRaises(d.DocumentError):
                    d.validate(g)
                target.seam_allowance = original

    def test_internal_and_hole_overrides_rejected_even_zero(self):
        g, p = self.rectangle()
        lid = lines.add_rectangle(g, p.id, (.1, .1), (.2, .2))
        line = next(l for l in p.lines if l.id == lid)
        for hole in (False, True):
            line.hole = hole
            for value in (0, .01):
                line.edges[0].seam_allowance = value
                with self.assertRaisesRegex(d.DocumentError, 'only allowed on outline edges'):
                    d.validate(g)
                line.edges[0].seam_allowance = None
                before = d.dumps(g)
                with self.assertRaisesRegex(editing.EditError, 'only allowed on outline edges'):
                    sa.set_edges(g, [p.outline[0].id, line.edges[0].id], value)
                self.assertEqual(d.dumps(g), before)

    def test_repeated_lines_follow_every_change(self):
        g, p = self.rectangle()
        p.seam_allowance = .01
        first = sa.cutting_line(p)
        self.assertIs(sa.cutting_line(p), first)
        p.outline[0].seam_allowance = .03
        self.assertAlmostEqual(float(np.ptp(sa.cutting_line(p)[:, 1])), .64)
        editing.transform_points(g, [p.outline[0].start], offset=(-.1, 0))
        self.assertGreater(float(np.ptp(sa.cutting_line(p)[:, 0])), .5)
        p.seam_allowance, p.outline[0].seam_allowance = .01, None
        for k in range(sa._KEPT + 1):
            sa.cutting_line(editing.add_rectangle(g, f'P{k}', (0, 0), (.1, .1)))
        self.assertEqual(len(sa._recent), sa._KEPT)

    def test_mixed_miters_zero_and_parallel_step_both_windings(self):
        for reverse in (False, True):
            g, p = self.rectangle()
            p.seam_allowance = .01
            p.outline[0].seam_allowance = 0
            p.outline[1].seam_allowance = .02
            if reverse:
                mirroring._reverse_path(g, p, p.outline)
            path = self.clean(p)
            np.testing.assert_allclose(path.min(axis=0), [-.21, -.3])
            np.testing.assert_allclose(path.max(axis=0), [.22, .31])
        g = d.new_garment('Step')
        p = editing.add_polygon(g, 'Step', [(0, 0), (.2, 0), (.4, 0), (.4, .4), (0, .4)])
        p.seam_allowance = .01; p.outline[1].seam_allowance = .02
        path = self.clean(p)
        self.assertTrue(any(np.isclose(np.linalg.norm(a - b), .01) for a, b in zip(path, path[1:])))

    def test_miter_limit_on_sharp_point(self):
        g = d.new_garment('Sharp')
        p = editing.add_polygon(g, 'Sharp', [(0, 0), (.5, 0), (.001, .003)])
        p.seam_allowance = .01
        path = self.clean(p)
        sew = np.array(list(p.points.values()))
        self.assertLessEqual(np.linalg.norm(path[:, None] - sew[None], axis=2).min(axis=1).max(), .051)

    def test_curves_with_endpoint_zero_speed_stay_within_fifty_microns(self):
        for zero_speed in (False, True):
            g = d.new_garment('Curves')
            p = editing.add_ellipse(g, 'Oval', (-.3, -.4), (.3, .4))
            if zero_speed:
                p.outline[0].start_handle = (0, 0)
            for reverse in (False, True):
                if reverse:
                    mirroring._reverse_path(g, p, p.outline)
                for amount in (1e-7, .001, .02, .2):
                    p.seam_allowance = amount
                    path = self.clean(p)
                    winding = np.sign(shaping._path_signed_area(p, p.outline))
                    for e in p.outline:
                        c = editing.edge_curve(p, e)
                        _, points, _ = curves.offset_samples(c, amount, winding, 2001)
                        # Corner miters may trim or extend the very ends.
                        error = polylines.distance_to_segments(points[200:-200], path[:-1], path[1:]).max()
                        self.assertLess(error, .00005)

    def test_existing_small_detail_shapes_tank_pleats_and_cuts(self):
        garments = [pattern(case, .01) for case in CASES] + [tank()]
        for kind in ('straight', 'multi', 'curved'):
            g, p, lid = cut_fixture(kind=kind)
            shaping.cut(g, lid)
            garments.append(g)
        for kind in ('knife', 'box'):
            g, p, lid = panel()
            shaping.pleat(g, lid, .01, kind)
            garments.append(g)
        refused = 0
        for g in garments:
            for p in g.pieces:
                for reverse in (False, True):
                    if reverse:
                        mirroring._reverse_path(None, p, p.outline)
                    for amount in (0, 1e-7, .001, .01, .1):
                        p.seam_allowance = amount
                        try:
                            self.clean(p)
                        except editing.EditError as error:
                            refused += 1
                            self.assertRegex(str(error), r'edge-\d+: seam allowance is too large')
                            self.assertGreater(amount, .001)
        self.assertGreater(refused, 0)

    def test_seeded_random_pieces_mixed_allowances_and_extremes(self):
        rng = np.random.default_rng(7507)
        accepted = refused = 0
        for seed in range(100):
            n = int(rng.integers(3, 14))
            angles = np.linspace(0, np.pi * 2, n, endpoint=False) + rng.uniform(-.1, .1, n)
            radii = rng.uniform(.15, .6, n)
            g = d.new_garment('Random')
            p = editing.add_polygon(g, 'Random', np.column_stack([np.cos(angles), np.sin(angles)]) * radii[:, None])
            if seed % 2:
                mirroring._reverse_path(g, p, p.outline)
            p.seam_allowance = float(rng.choice([1e-9, .001, .01, .2, 10.]))
            for e in p.outline:
                e.seam_allowance = [None, 0, .005, .02][int(rng.integers(4))]
            try:
                self.clean(p); accepted += 1
            except editing.EditError as error:
                refused += 1
                self.assertRegex(str(error), r'edge-\d+: seam allowance is too large')
        self.assertGreater(accepted, 20)
        self.assertGreater(refused, 0)
        g, p = self.rectangle()
        p.seam_allowance = 1e300
        with self.assertRaisesRegex(editing.EditError, 'cannot be drawn accurately'):
            sa.cutting_line(p)
        for value in (1e-12, 1000):
            p.seam_allowance = value
            path = self.clean(p)
            np.testing.assert_allclose(np.ptp(path, axis=0), [.4 + 2 * value, .6 + 2 * value])

    def test_random_curves_and_linked_edits(self):
        rng = np.random.default_rng(7542)
        for index in range(40):
            g, p = self.rectangle()
            for edge in p.outline:
                offset = rng.uniform(-.04, .04, 2)
                editing.bend_edge(g, edge.id, float(rng.uniform(.3, .7)), offset)
            if index % 2:
                mirroring._reverse_path(g, p, p.outline)
            p.seam_allowance = [.001, .01, .1, 1.][index % 4]
            p.outline[index % 4].seam_allowance = 0
            try:
                self.clean(p)
            except editing.EditError as error:
                self.assertGreater(p.seam_allowance, .01)
                self.assertRegex(str(error), r'edge-\d+: seam allowance is too large')
        g, p = self.rectangle(); p.seam_allowance = .01
        q = mirroring.mirror_copy(g, [p.id])[0]
        sa.set_edges(g, [q.outline[0].id], .012)
        shaping.add_dart(g, q.outline[0].id, .5, .05, .1)
        d.validate(g)
        self.assertEqual([e.seam_allowance for e in p.outline[:4]], [.012] * 4)
        q.outline[0].seam_allowance = 0
        with self.assertRaisesRegex(d.DocumentError, 'linked edge seam allowances'):
            d.validate(g)
        g, p = self.rectangle(); p.outline[1].seam_allowance = .012
        before = d.dumps(g)
        with self.assertRaisesRegex(editing.EditError, 'different seam allowances'):
            symmetry.make_symmetric(g, p.id)
        self.assertEqual(d.dumps(g), before)

    def test_unsafe_offsets_name_edge_and_never_mutate(self):
        for case, amount, reason in [('step', .01, 'crosses itself'), ('dart10', .1, 'crosses itself'),
                                      ('curves', .1, 'inside curve folds back')]:
            g = pattern(case, .01); p = g.pieces[0]; p.seam_allowance = amount
            before = d.dumps(g)
            with self.assertRaisesRegex(editing.EditError, r'edge-\d+.*' + reason):
                sa.cutting_line(p)
            self.assertEqual(d.dumps(g), before)
            for codec in (pattern_dxf, pattern_svg):
                with self.assertRaisesRegex(PatternError, r'edge-\d+.*' + reason):
                    codec.dumps(g)

    def test_duplicate_mirror_link_symmetry_unfold_and_resize(self):
        g, p = self.rectangle()
        sa.set_pieces(g, [p.id], .01); sa.set_edges(g, [p.outline[0].id], 0)
        q = mirroring.mirror_copy(g, [p.id])[0]
        before = [copy.deepcopy(piece.points) for piece in g.pieces]
        sa.set_pieces(g, [q.id], .012)
        sa.set_edges(g, [q.outline[2].id], .02)
        self.assertEqual([piece.points for piece in g.pieces], before)
        self.assertEqual(q.seam_allowance, p.seam_allowance)
        self.assertEqual(q.outline[2].seam_allowance, .02)
        self.assertEqual(p.outline[2].seam_allowance, .02)
        duplicate = editing.duplicate_pieces(g, [p.id], (1, 0))[0]
        self.assertEqual([e.seam_allowance for e in duplicate.outline], [e.seam_allowance for e in p.outline])
        editing.scale_garment(g, 1.5)
        self.assertEqual(p.seam_allowance, .012)
        self.assertEqual(p.outline[2].seam_allowance, .02)
        d.validate(g)
        g, p = self.rectangle()
        p.seam_allowance = .01
        symmetry.make_symmetric(g, p.id)
        eid = p.outline[1].id
        sa.set_edges(g, [eid], 0)
        self.assertEqual(next(e for e in p.outline if e.id == p.symmetry[eid]).seam_allowance, 0)
        editing.split_edge(g, eid, .3)
        d.validate(g)
        g, p = self.rectangle(); p.seam_allowance = .01; p.outline[0].seam_allowance = .02
        symmetry.unfold(g, p.id, p.outline[3].id)
        self.assertEqual(sum(e.seam_allowance == .02 for e in p.outline), 2)
        self.assertEqual(p.seam_allowance, .01)
        d.validate(g)

    def test_split_merge_and_dart_inherit_source(self):
        g, p = self.rectangle(); p.seam_allowance = .01
        e = p.outline[0]; e.seam_allowance = .025
        pid, eid = editing.split_edge(g, e.id, .4)
        self.assertEqual(next(e for e in p.outline if e.id == eid).seam_allowance, .025)
        editing.delete_point(g, pid)
        self.assertEqual(e.seam_allowance, .025)
        pid, eid = editing.split_edge(g, e.id, .4)
        sa.set_edges(g, [eid], 0)
        before = d.dumps(g)
        with self.assertRaisesRegex(editing.EditError, 'Cannot merge edges with different seam allowances'):
            editing.delete_point(g, pid)
        self.assertEqual(d.dumps(g), before)
        sa.set_edges(g, [eid], .025); editing.delete_point(g, pid)
        shaping.add_dart(g, e.id, .5, .05, .1)
        self.assertEqual([edge.seam_allowance for edge in p.outline[:4]], [.025] * 4)
        self.clean(p)

    def test_cuts_spreads_and_pleats_preserve_edges_and_new_defaults(self):
        for operation in ('cut', 'closed_cut', 'spread', 'pleat'):
            g, p, lid = panel()
            p.seam_allowance = .01
            for i, edge in enumerate(p.outline):
                edge.seam_allowance = i * .001
            old = {e.id: e.seam_allowance for e in p.outline}
            if operation == 'cut':
                shaping.cut(g, lid)
            elif operation == 'closed_cut':
                inner = lines.add_rectangle(g, p.id, (.01, .02), (.04, .04))
                shaping.cut(g, inner)
            elif operation == 'spread':
                shaping.spread(g, lid, .02, .03)
            else:
                shaping.pleat(g, lid, .01)
            for piece in g.pieces:
                self.assertEqual(piece.seam_allowance, .01)
                for edge in piece.outline:
                    self.assertEqual(edge.seam_allowance, old.get(edge.id))
            d.validate(g)

    def test_join_keeps_effective_values_and_clears_internal_override(self):
        for keep in (False, True):
            g, a, b, seam = two_rectangles()
            a.seam_allowance = .01; b.seam_allowance = .02
            b.outline[0].seam_allowance = 0
            expected = {e.id: sa.amount(p, e) for p in (a, b) for e in p.outline}
            shaping.join(g, seam.id, keep)
            p = g.pieces[0]
            self.assertEqual(p.seam_allowance, .01)
            for e in p.outline:
                self.assertEqual(sa.amount(p, e), expected[e.id])
            self.assertEqual(len(p.outline), 6)  # different allowances keep the two join corners
            self.assertTrue(all(e.seam_allowance is None for line in p.lines for e in line.edges))
            d.validate(g)


class FileAllowanceTest(unittest.TestCase):
    def test_mixed_curves_darts_mirrors_and_zero_round_trip(self):
        fixtures = [tank(), pattern('dart15', .01)]
        for g in fixtures:
            p = g.pieces[0]; p.seam_allowance = .01
            p.outline[0].seam_allowance = 0; p.outline[-1].seam_allowance = .015
            for index, edge in enumerate(p.outline):
                p.notches.append(d.Notch(g.new_id('notch'), edge.id, .37))
            mirroring.mirror_copy(g, [p.id])
            for codec in (pattern_dxf, pattern_svg):
                result = codec.loads(codec.dumps(g))
                self.assertEqual(result.warnings, [])
                self.assertEqual(len(result.pieces), 2)
                for p, q in zip(g.pieces, result.pieces):
                    self.assertAlmostEqual(p.seam_allowance, q.seam_allowance, places=12)
                    self.assertEqual([e.seam_allowance for e in p.outline], [e.seam_allowance for e in q.outline])
                    delta = editing.edge_curve(q, q.outline[0])[0] - editing.to_table(p, editing.edge_curve(p, p.outline[0]))[0]
                    for a, b in zip(p.outline, q.outline):
                        np.testing.assert_allclose(editing.to_table(p, editing.edge_curve(p, a)) + delta, editing.edge_curve(q, b), atol=1e-12)
                    self.assertEqual([n.position for n in p.notches], [n.position for n in q.notches])
                    self.assertEqual([next(i for i, e in enumerate(p.outline) if e.id == n.edge) for n in p.notches],
                                     [next(i for i, e in enumerate(q.outline) if e.id == n.edge) for n in q.notches])

    def test_explicit_zeroes_and_unused_piece_default_round_trip(self):
        g = pattern('plain', .01); p = g.pieces[0]; p.seam_allowance = .0123
        for e in p.outline:
            e.seam_allowance = 0
        for codec in (pattern_dxf, pattern_svg):
            text = codec.dumps(g); q = codec.loads(text).pieces[0]
            self.assertEqual(q.seam_allowance, .0123)
            self.assertEqual([e.seam_allowance for e in q.outline], [0] * 4)
            if codec is pattern_dxf:
                self.assertNotIn('0\nPOLYLINE\n8\n14\n', text)

    def test_export_layers_paths_and_notches_are_on_cutting_line(self):
        g = tank(); p = g.pieces[0]; p.seam_allowance = .01
        p.notches.append(d.Notch(g.new_id('notch'), p.outline[0].id, .3))
        cut = sa.cutting_line(p)
        text = pattern_dxf.dumps(g)
        self.assertIn('0\nPOLYLINE\n8\n1\n', text); self.assertIn('0\nPOLYLINE\n8\n14\n', text)
        _, blocks, _ = pattern_dxf._read(text)
        tick = next(e for e in next(iter(blocks.values()))[1] if e.kind == 'LINE' and e.get(8) == '4')
        expected = sa.notch_position(p, p.outline[0], .3, cut)
        np.testing.assert_allclose(tick.point() / 1000, expected)
        root = ET.fromstring(pattern_svg.dumps(g))
        paths = list(root.iter('{http://www.w3.org/2000/svg}path'))
        self.assertEqual([n.get('data-kind') for n in paths[:2]], ['boundary', 'sew'])
        mark = next(n for n in paths if n.get('data-kind') == 'notch')
        position = pattern_svg._path(mark.get('d'))[0].curves[0][0] / [1000, -1000]
        np.testing.assert_allclose(position, editing.to_table(p, expected))

    def test_external_dxf_and_svg_infer_uniform_mixed_and_nonconstant(self):
        from test_pattern_files import dxf, lw
        for values in ([.01] * 4, [0, .02, .01, 0]):
            g = pattern('plain', .01); p = g.pieces[0]
            for e, value in zip(p.outline, values):
                e.seam_allowance = value
            cut = sa.cutting_line(p)
            sew = [p.points[e.start] for e in p.outline]
            text = dxf(lw(np.array(sew) * 1000, '14') + lw(cut[:-1] * 1000, '1'))
            result = pattern_dxf.loads(text); q = result.pieces[0]
            self.assertFalse(result.warnings)
            np.testing.assert_allclose([sa.amount(q, e) for e in q.outline], values, atol=1e-8)
            svg = ET.fromstring(pattern_svg.dumps(g))
            for node in svg.iter():
                node.attrib.pop('data-seam-allowance', None); node.attrib.pop('data-edge-allowances', None)
            result = pattern_svg.loads(ET.tostring(svg, encoding='unicode')); q = result.pieces[0]
            self.assertFalse(result.warnings)
            np.testing.assert_allclose([sa.amount(q, e) for e in q.outline], values, atol=1e-8)
        g = pattern('plain', .01); p = g.pieces[0]
        cut = [np.array([a, b]) for a, b in zip([(-.01, -.01), (.32, -.02), (.32, .41), (-.01, .41)],
                                               [(.32, -.02), (.32, .41), (-.01, .41), (-.01, -.01)])]
        warnings = []; recover_allowance(p, cut, warnings)
        self.assertTrue(any('not a constant distance' in w and 'edge-' in w for w in warnings))

    def test_external_svg_classes_and_stale_allowance_metadata(self):
        text = '<svg width="120mm" height="220mm" viewBox="-10 -10 120 220">' \
               '<path class="cutting-line" d="M-10 -10 L110 -10 L110 210 L-10 210 Z"/>' \
               '<path class="sew-line" d="M0 0 L100 0 L100 200 L0 200 Z"/></svg>'
        result = pattern_svg.loads(text)
        self.assertEqual(result.warnings, [])
        self.assertAlmostEqual(result.pieces[0].seam_allowance, .01)
        g = pattern('plain', .01); p = g.pieces[0]; p.seam_allowance = .01
        for codec in (pattern_svg, pattern_dxf):
            text = codec.dumps(g)
            if codec is pattern_svg:
                text = text.replace('data-seam-allowance="0.01"', 'data-seam-allowance="0.02"')
            else:
                text = text.replace('DBALLOW 0.01 ', 'DBALLOW 0.02 ')
            result = codec.loads(text)
            self.assertTrue(any('saved allowance does not match' in w for w in result.warnings))
            self.assertAlmostEqual(result.pieces[0].seam_allowance, .01)
