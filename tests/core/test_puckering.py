# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from designblender.core import (colorways, curves, document as d, drape, editing, lines, mirror_sewing,
                                mirroring, puckering, sewing, shaping, sizes)
from designblender.export import texture_bake


class PuckeringTest(unittest.TestCase):
    def setUp(self):
        self.g = d.new_garment('Placket')
        self.a = editing.add_rectangle(self.g, 'Left', (0, 0), (.12, .24))
        self.b = editing.add_rectangle(self.g, 'Right', (.14, 0), (.26, .30))
        self.seam = sewing.add_seam(self.g, [d.Span(self.a.outline[1].id)],
                                   [d.Span(self.b.outline[3].id, .9, .1)])

    def test_round_trip_and_old_files(self):
        line = lines.add_line(self.g, self.a.id, [(.02, .02), (.02, .20)])
        settings = dict(width=.011, strength=.36, density=130., variation=.8)
        ids = [self.seam.id, line, self.b.outline[0].id]
        puckering.set_puckering(self.g, ids, **settings)
        data = json.loads(d.dumps(self.g))
        self.assertEqual(data['schema_version'], 23)
        opened = d.loads(json.dumps(data))
        self.assertEqual(opened, self.g)
        self.assertEqual([i.pucker for i in puckering.targets(opened, ids)], [d.Pucker(**settings)] * 3)
        for seam in data['garment']['seams']:
            del seam['pucker']
        for p in data['garment']['pieces']:
            for path in [p['outline'], *(line['edges'] for line in p['lines'])]:
                for e in path:
                    del e['pucker']
        with self.assertRaises(d.DocumentError):
            d.loads(json.dumps(data))
        for version in range(1, 22):
            data['schema_version'] = version
            self.assertFalse(puckering.bands(d.loads(json.dumps(data))))

    def test_invalid_settings_and_multiple_targets(self):
        before = d.dumps(self.g)
        for key, value in [('width', 0), ('width', math.inf), ('density', -1), ('strength', 1.01),
                           ('strength', True), ('variation', math.nan), ('variation', -.01)]:
            with self.subTest(key=key, value=value):
                changes = {key: value}
                with self.assertRaises(editing.EditError):
                    puckering.set_puckering(self.g, [self.a.outline[0].id, self.seam.id], **changes)
                self.assertEqual(before, d.dumps(self.g))
                bad = copy.deepcopy(self.g)
                bad.seams[0].pucker = d.Pucker(**changes)
                with self.assertRaises(d.DocumentError):
                    d.validate(bad)

    def test_pure_look_on_every_size_and_live_cloth(self):
        sizes.add(self.g, 'Longer')
        live = copy.deepcopy(self.g)
        puckering.set_puckering(self.g, [self.seam.id, self.b.outline[0].id])
        self.assertEqual(colorways.physical_key(live), colorways.physical_key(self.g))
        self.assertEqual(colorways.physical_key(live, finished=True), colorways.physical_key(self.g, finished=True))
        self.assertEqual(drape.pattern(live), drape.pattern(self.g))
        colorways.copy_looks(live, self.g)
        self.assertEqual(live, self.g)
        sizes.switch(self.g, 'Longer')
        self.assertEqual(self.g.seams[0].pucker, d.Pucker())
        self.assertEqual(self.g.pieces[1].outline[0].pucker, d.Pucker())
        d.validate(self.g)

    def test_seam_uses_length_on_curves_partial_reversed_unequal_and_split(self):
        edge = self.a.outline[1]
        editing.set_curved(self.g, edge.id, True)
        editing.set_handles(self.g, edge.id, (.06, .02), (-.04, -.12))
        self.seam.b[0].end = .3
        puckering.set_puckering(self.g, [self.seam.id])
        before = puckering.bands(self.g)
        a, b = [list(puckering._folds(before[p.id][0])) for p in (self.a, self.b)]
        self.assertGreater(len(a), 10)
        self.assertEqual(len(a), len(b))
        curve = editing.edge_curve(self.a, edge)
        y0 = self.b.points[self.b.outline[3].start][1]
        for (x, _, jitter), (y, tangent, other) in zip(a, b):
            f = ((y[1] - y0) / -.30 - .9) / -.60
            np.testing.assert_allclose(x, curves.evaluate(curve, curves.fraction_to_t(curve, f)), atol=1e-10)
            np.testing.assert_array_equal(jitter, other)
            np.testing.assert_allclose(tangent, (0, 1))
        editing.split_edge(self.g, edge.id, .38)
        split = puckering.bands(self.g)[self.a.id]
        np.testing.assert_allclose([x for band in split for x, _, _ in puckering._folds(band)],
                                   [x for x, _, _ in a], atol=1e-9)
        sewing.reverse_seam(self.g, self.seam.id)
        reverse = puckering.bands(self.g)[self.b.id][0]
        self.assertTrue(all(t[1] < 0 for _, t, _ in puckering._folds(reverse)))

    def test_rebuild_placement_and_reopen_are_stable_and_width_is_in_meters(self):
        edge = self.a.outline[0]
        puckering.set_puckering(self.g, [edge.id], width=.009)
        def field(g):
            return puckering.relief(puckering.bands(g)[self.a.id])
        low, extent, values = field(self.g)
        self.g.particle_distance *= 2
        self.a.layout = d.Layout((20., 7.), 1.)
        self.a.placement = d.Placement(location=(14., 1., -3.))
        np.testing.assert_array_equal(values, field(d.loads(d.dumps(self.g)))[2])
        y = low[1] + (np.arange(len(values)) + .5) * extent[1] / len(values) + .12
        signal = np.linalg.norm(values[..., :2], axis=2).max(axis=1)
        self.assertGreater(signal.max(), .1)
        self.assertEqual(signal[abs(y) > .0095].max(), 0)
        self.assertLess(signal[abs(y) > .007].mean(), signal[abs(y) < .004].mean())
        for factor in (.001, 100.):
            scaled = copy.deepcopy(self.g)
            p = scaled.pieces[0]
            p.points = {k: tuple(np.multiply(v, factor)) for k, v in p.points.items()}
            p.outline[0].pucker = replace(edge.pucker, width=.009 * factor, density=85 / factor)
            self.assertAlmostEqual(field(scaled)[1][1] / factor, extent[1], delta=.0004)
        puckering.set_puckering(self.g, [edge.id], strength=0)
        self.assertFalse(puckering.bands(self.g))

    def test_closed_line_corners_and_short_edges_have_bounded_normals(self):
        line = lines.add_rectangle(self.g, self.a.id, (.02, .025), (.10, .21))
        puckering.set_puckering(self.g, [line, self.a.outline[0].id, self.a.outline[-1].id], strength=1.)
        paths = puckering.bands(self.g)[self.a.id]
        self.assertEqual(len({b.seed for b in paths}), 2)
        self.assertEqual(len({b.seed for b in paths if b.span.edge in {e.id for e in self.a.lines[0].edges}}), 1)
        image = puckering.relief(paths)[2]
        np.testing.assert_allclose(np.linalg.norm(image, axis=2), 1, atol=2e-7)
        self.assertGreater(image[..., 2].min(), .55)
        edge = self.b.outline[1]
        editing.split_edge(self.g, edge.id, .001)
        puckering.set_puckering(self.g, [edge.id])
        self.assertTrue(np.isfinite(puckering.relief(puckering.bands(self.g)[self.b.id])[2]).all())

    def test_copy_mirror_cut_join(self):
        line = lines.add_line(self.g, self.a.id, [(self.a.outline[0].id, .5), (self.a.outline[2].id, .5)])
        puckering.set_puckering(self.g, [line], width=.013)
        duplicate = editing.duplicate_pieces(self.g, [self.a.id], (1, 0))[0]
        mirror = mirroring.mirror_copy(self.g, [duplicate.id])[0]
        self.assertEqual(mirror.lines[0].edges[0].pucker.width, .013)
        puckering.set_puckering(self.g, [duplicate.lines[0].id], mirror=True, density=30.)
        self.assertEqual(mirror.lines[0].edges[0].pucker.density, 30.)
        shaping.cut(self.g, line)
        cut = self.g.seams[-1]
        self.assertTrue(all(self.g.edge_owners()[s.edge][1].pucker.width == .013 for s in cut.a + cut.b))
        self.assertEqual({band.seed for bands in puckering.bands(self.g).values() for band in bands
                          if band.span.edge in {s.edge for s in cut.a + cut.b}}, {cut.id})
        puckering.set_puckering(self.g, [cut.id], strength=.28)
        shaping.join(self.g, cut.id, keep_line=True)
        self.assertAlmostEqual(self.g.piece(self.a.id).lines[-1].edges[0].pucker.strength, .28)
        d.validate(self.g)

    def test_mixed_mirror_selection_keeps_the_seam_independent(self):
        line = lines.add_line(self.g, self.a.id, [(.02, .02), (.05, .1), (.02, .20)])
        mirror_sewing.mirror_copy(self.g, [self.a.id, self.b.id])
        ids = [line, self.a.outline[0].id, self.seam.id]
        with patch.object(mirror_sewing, '_edge_images', wraps=mirror_sewing._edge_images) as images:
            chosen = puckering.targets(self.g, ids, mirror=True)
            images.assert_called_once()
        expected = {s.id for s in self.g.seams}
        for p in self.g.pieces:
            if p.lines:
                expected.add(p.outline[0].id)
                expected.update(e.id for e in p.lines[0].edges)
        self.assertEqual({item.id for item in chosen}, expected)

    def test_disabled_seam_does_not_match_or_cover_edges(self):
        self.seam.enabled = False
        self.a.outline[1].pucker = d.Pucker(width=.005)
        for strength in (0., .8):
            self.seam.pucker = d.Pucker(width=.02, strength=strength)
            bands = puckering.bands(self.g)
            self.assertEqual(list(bands), [self.a.id])
            self.assertEqual(bands[self.a.id][0].settings.width, .005)
        self.b.outline[3].pucker = self.a.outline[1].pucker
        self.assertEqual({b.seed for bands in puckering.bands(self.g).values() for b in bands},
                         {self.a.outline[1].id, self.b.outline[3].id})

    def panels(self, height=.30):
        g = d.new_garment('Panels')
        a = editing.add_rectangle(g, 'A', (0, 0), (.2, height))
        b = editing.add_rectangle(g, 'B', (.2, 0), (.4, height))
        s = sewing.add_seam(g, [d.Span(a.outline[1].id)], [d.Span(b.outline[3].id, 1., 0.)])
        return g, a, b, s

    def test_split_at_half_fold_count(self):
        for sewn in (True, False):
            g, a, b, seam = self.panels(.9)
            eid = a.outline[1].id
            puckering.set_puckering(g, [seam.id if sewn else eid])
            def centers(doc):
                return [x for band in puckering.bands(doc)[a.id] for x, _, _ in puckering._folds(band)]
            before = centers(g)
            self.assertEqual(len(before), 76)
            editing.split_edge(g, eid, .08)
            np.testing.assert_allclose(centers(d.loads(d.dumps(g))), before, atol=1e-12)

    def test_join_keeps_hem_settings_on_each_side(self):
        for first in (None, d.Pucker(width=.007)):
            g, a, b, seam = self.panels()
            a.outline[0].pucker = first
            b.outline[0].pucker = d.Pucker(width=.011)
            shaping.join(g, seam.id)
            joined = d.loads(d.dumps(g)).pieces[0]
            hem = [e for e in joined.outline if joined.points[e.start][1] == joined.points[e.end][1] == -.15]
            self.assertEqual([e.pucker for e in hem], [first, d.Pucker(width=.011)])

    def test_join_keeps_partial_puckering_from_reversed_side(self):
        for i, length in enumerate((.075, .225)):
            g, a, b, seam = self.panels()
            editing.split_edge(g, b.outline[3].id, .25)
            puckering.set_puckering(g, [b.outline[3 + i].id])
            shaping.join(g, seam.id, keep_line=True)
            joined = d.loads(d.dumps(g))
            band, = puckering.bands(joined)[a.id]
            self.assertAlmostEqual(band.length, length)
            self.assertEqual(band.span.edge, joined.pieces[0].lines[-1].edges[1 - i].id)

    def test_a_fold_cannot_jump_a_slit_or_hole(self):
        for hole in (False, True):
            g = d.new_garment('Vent')
            if hole:
                p = editing.add_rectangle(g, 'Panel', (-.1, -.15), (.1, .15))
                line = lines.add_rectangle(g, p.id, (-.002, -.05), (.002, .14))
                lines.set_hole(g, [line], True)
                edge = p.lines[0].edges[1]
            else:
                p = editing.add_polygon(g, 'Panel', [(-.1, -.15), (.1, -.15), (.1, .15), (.002, .15),
                                        (.002, -.05), (-.002, -.05), (-.002, .15), (-.1, .15)])
                edge = p.outline[3]
            puckering.set_puckering(g, [edge.id], strength=.8)
            relief = texture_bake._relief(puckering.bands(g)[p.id])
            def sample(x):
                points = np.array([(x, y) for y in np.linspace(0, .12, 400)])
                return texture_bake._normals(texture_bake.Look((0, 0, 0)), p, None, relief, points, .0003)
            self.assertGreater(np.ptp(sample(.003)[:, :2]), 30)
            np.testing.assert_array_equal(sample(-.003)[:, :2], 128)

    def test_distant_edges_keep_fine_folds_at_export(self):
        for size, width, density in ((1.1, .001, 200), (2.8, .018, 400)):
            g = d.new_garment('Long edges')
            p = editing.add_rectangle(g, 'Panel', (0, 0), (size, size))
            puckering.set_puckering(g, [e.id for e in p.outline[::2]], width=width, density=density)
            relief = texture_bake._relief(puckering.bands(g)[p.id])
            step = size / (.98 * 4096)
            for side in (-1, 1):
                points = np.array([(x, side * (size - step) / 2) for x in np.arange(-.2, .2, step)])
                values = texture_bake._normals(texture_bake.Look((0, 0, 0)), p, None, relief, points, step)
                self.assertGreater(np.ptp(values[:, :2]), 5)

    def test_atlas_combines_grain_rotated_map_and_relief_without_painting_color(self):
        p = self.a
        p.grain = math.pi / 2
        puckering.set_puckering(self.g, [p.outline[0].id])
        paths = puckering.bands(self.g)[p.id]
        local = np.array([[p.points[e.start] for e in p.outline]])[:, (0, 1, 3)]
        uv = local * 2 + .5
        pixels = texture_bake.Image(np.array([[[.6, .5, 1, 1]]]))
        look = texture_bake.Look((.15, .3, .6), normal=pixels)
        def bake():
            return texture_bake.bake_maps([p], local, np.array([0]), uv, [look], 1024)
        flat = bake()
        look.puckers = paths
        both = bake()
        look.normal = None
        folds = bake()
        np.testing.assert_array_equal(flat['color'], both['color'])
        np.testing.assert_array_equal(folds['color'], both['color'])
        for data in (both, folds):
            self.assertGreater(np.ptp(data['normal'][270:290, 410:560, 0]), 20)
        np.testing.assert_array_equal(both['normal'][340, 430], flat['normal'][340, 430])
        self.assertGreater(both['normal'][340, 430, 1], 140)
        np.testing.assert_array_equal(folds['normal'][340, 430], [128, 128, 255])
