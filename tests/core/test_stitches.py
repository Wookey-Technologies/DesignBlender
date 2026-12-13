# SPDX-License-Identifier: Apache-2.0
import copy
import json
import math
import time
import unittest

import numpy as np

from designblender.core import document as doc, editing, lines, mirroring, pattern_dxf, pattern_svg, polylines, shaping, stitches, symmetry
from designblender.core.pattern_files import append_pieces
from stitch_samples import tank


class StitchesTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment('Thread')
        self.p = editing.add_rectangle(self.g, 'Panel', (0, 0), (.5, .6))

    def add(self, indices=(0,), **values):
        return stitches.add_stitch(self.g, [self.p.outline[i].id for i in indices], **values)

    def test_margin_skips_dashes_clipped_to_a_point(self):
        boundary = np.array([[0., 0.], [1., 0.]])
        dashes = np.array([[[.3, .001], [.3, .001]], [[.2, .01], [.4, .01]]])
        with np.errstate(divide='raise', invalid='raise'):
            trimmed = stitches._trim_margin(dashes, boundary[:1], boundary[1:], .002)
        np.testing.assert_array_equal(trimmed, dashes[1:])

    def test_schema_and_every_old_version(self):
        self.add()
        self.assertEqual(doc.loads(doc.dumps(self.g)), self.g)
        data = json.loads(doc.dumps(self.g))
        self.assertEqual(data['schema_version'], doc.SCHEMA_VERSION)
        for version in range(1, 5):
            old = copy.deepcopy(data)
            old['schema_version'] = version
            if version < 5:
                del old['garment']['stitches']
            if version == 1:
                del old['garment']['attachments']
            for p in old['garment']['pieces']:
                if version < 3:
                    del p['symmetry']
                if version < 4:
                    del p['graphics']
            self.assertEqual(doc.loads(json.dumps(old)).stitches, [] if version < 5 else self.g.stitches)
        data['schema_version'] = doc.SCHEMA_VERSION + 1
        with self.assertRaises(doc.DocumentError):
            doc.loads(json.dumps(data))

    def test_validation_every_field_and_atomic_edits(self):
        a = self.add()
        for field, value in [('rows', 0), ('rows', 17), ('rows', True), ('rows', 1.5),
            ('offset', math.inf), ('offset', -.001), ('spacing', 0), ('length', -1),
            ('gap', math.nan), ('thickness', 0), ('color', (1, 2, 0)),
            ('color', (0, 0)), ('color', (math.nan, 0, 0)), ('name', 3)]:
            before = doc.dumps(self.g)
            with self.subTest(field=field, value=value):
                with self.assertRaises(editing.EditError):
                    stitches.set_stitch(self.g, a.id, **{field: value})
                self.assertEqual(doc.dumps(self.g), before)
                bad = copy.deepcopy(self.g)
                setattr(bad.stitches[0], field, value)
                with self.assertRaises(doc.DocumentError):
                    doc.validate(bad)
        for spans in ([], [doc.Span('edge-999')], [doc.Span(a.spans[0].edge, -.1, .5)],
                      [doc.Span(a.spans[0].edge, .5, .5)]):
            bad = copy.deepcopy(self.g)
            bad.stitches[0].spans = spans
            with self.assertRaises(doc.DocumentError):
                doc.validate(bad)
        bad = copy.deepcopy(self.g)
        bad.stitches.append(copy.deepcopy(a))
        with self.assertRaisesRegex(doc.DocumentError, 'used by both'):
            doc.validate(bad)
        with self.assertRaises(editing.EditError):
            stitches.delete_stitches(self.g, [a.id, 'stitch-999'])
        self.assertEqual(len(self.g.stitches), 1)
        stitches.delete_stitches(self.g, [a.id])
        self.assertEqual(self.g.stitches, [])

    def test_defaults_lengths_rows_and_frame(self):
        a = self.add(rows=3)
        data = stitches.segments(self.g, self.p.id)
        self.assertEqual(set(np.round(data.positions[:, :, 1].ravel(), 6)), {-.294, -.291, -.288})
        sizes = np.linalg.norm(np.diff(data.positions, axis=1)[:, 0], axis=1)
        self.assertLess(abs(np.median(sizes) - .003), .00005)
        self.assertTrue(np.all(data.thickness == .0005))
        self.assertTrue(np.all(data.color == a.color))
        self.p.layout.position = (123, -456)
        self.p.layout.rotation = 1.2
        np.testing.assert_array_equal(stitches.segments(self.g, self.p.id).positions, data.positions)

    def test_inside_and_outside_corners_share_one_row_and_phase(self):
        self.g.pieces.clear()
        p = editing.add_polygon(self.g, 'L', [(0, 0), (.3, 0), (.3, .1), (.1, .1), (.1, .3), (0, .3)])
        a = stitches.add_stitch(self.g, [e.id for e in p.outline], length=.013, gap=.001)
        data = stitches.segments(self.g, p.id)
        loop = stitches._path(p, p.outline, .00001)
        for fraction in (0, .25, .5, .75, 1):
            self.assertTrue(polylines.contains(loop, data.positions[:, 0] * fraction + data.positions[:, 1] * (1 - fraction)).all())
        paths = stitches._offset(loop, a.offset)
        self.assertEqual(len(paths), 1)
        np.testing.assert_allclose(paths[0][3], editing.to_local(p, (.094, .094)))
        np.testing.assert_allclose(paths[0][1], editing.to_local(p, (.294, .006)))
        self.assertGreater(len(data.positions), 50)

    def test_internal_signed_offsets_reverse_and_mirror_copy(self):
        lid = lines.add_line(self.g, self.p.id, [(.1, .2), (.4, .2)])
        edge = self.p.lines[0].edges[0]
        a = stitches.add_stitch(self.g, [edge.id], offset=-.01, rows=2)
        original = stitches.segments(self.g, self.p.id).positions
        self.assertEqual(set(np.round(original[..., 1].ravel(), 3)), {-.11, -.113})
        other = mirroring.mirror_copy(self.g, [self.p.id])[0]
        reflected = stitches.segments(self.g, other.id).positions
        np.testing.assert_allclose(np.sort(reflected.reshape(-1, 2), axis=0), np.sort((original * (-1, 1)).reshape(-1, 2), axis=0))
        mirroring.unpair(self.g, [self.p.id])
        mirroring._reverse_path(self.g, self.p, self.p.lines[0].edges)
        self.assertEqual(a.offset, .01)
        after = stitches.segments(self.g, self.p.id).positions
        np.testing.assert_allclose(np.sort(after.reshape(-1, 2), axis=0), np.sort(original.reshape(-1, 2), axis=0), atol=2e-5)
        doc.validate(self.g)

    def test_mixed_internal_and_outline_mirror_keeps_sides(self):
        lines.add_line(self.g, self.p.id, [(.1, .2), (.4, .2)])
        a = stitches.add_stitch(self.g, [self.p.outline[0].id, self.p.lines[0].edges[0].id])
        old = stitches.segments(self.g, self.p.id).positions
        other = mirroring.mirror_copy(self.g, [self.p.id])[0]
        new = stitches.segments(self.g, other.id).positions
        np.testing.assert_allclose(np.sort(new.reshape(-1, 2), axis=0), np.sort((old * (-1, 1)).reshape(-1, 2), axis=0))
        self.assertEqual(a.offset, .006)
        doc.validate(self.g)

    def test_hole_crossing_and_tight_rows_are_clipped(self):
        lines.add_line(self.g, self.p.id, [(.05, .2), (.45, .2)])
        a = stitches.add_stitch(self.g, [self.p.lines[0].edges[0].id], offset=.006, length=.03)
        hole = lines.add_rectangle(self.g, self.p.id, (.2, .202), (.3, .3))
        lines.set_hole(self.g, [hole], True)
        data = stitches.segments(self.g, self.p.id)
        for t in np.linspace(0, 1, 11):
            pts = data.positions[:, 0] * t + data.positions[:, 1] * (1-t)
            self.assertFalse(((pts[:, 0] > -.05) & (pts[:, 0] < .05)).any())
        a.offset = .5
        self.assertEqual(len(stitches.segments(self.g, self.p.id).positions), 0)
        a.offset = 1e200
        self.assertEqual(len(stitches.segments(self.g, self.p.id).positions), 0)
        self.g.pieces.clear(); self.g.stitches.clear()
        p = editing.add_ellipse(self.g, 'Small', (0, 0), (.03, .03))
        stitches.add_stitch(self.g, [e.id for e in p.outline], rows=8, spacing=.01)
        data = stitches.segments(self.g, p.id)
        self.assertGreater(len(data.positions), 0)
        self.assertLess(np.linalg.norm(data.positions, axis=2).max(), .016)

    def test_split_merge_delete_line_piece_and_dart(self):
        a = self.add()
        a.spans[0].start, a.spans[0].end = .8, .2
        point, edge = editing.split_edge(self.g, a.spans[0].edge, .4)
        self.assertEqual(len(a.spans), 2)
        editing.delete_point(self.g, point)
        np.testing.assert_allclose((a.spans[0].start, a.spans[0].end), (.8, .2))
        shaping.add_dart(self.g, self.p.outline[0].id, .5, .05, .1)
        self.assertEqual(len(a.spans), 2)
        self.assertGreater(len(stitches.segments(self.g, self.p.id).positions), 0)
        doc.validate(self.g)
        lid = lines.add_line(self.g, self.p.id, [(.1, .3), (.2, .3), (.3, .3)])
        b = stitches.add_stitch(self.g, [e.id for e in self.p.lines[0].edges])
        editing.delete_point(self.g, self.p.lines[0].edges[0].start)
        self.assertEqual(len(b.spans), 1)
        editing.delete_line(self.g, lid)
        self.assertNotIn(b, self.g.stitches)
        editing.delete_pieces(self.g, [self.p.id])
        self.assertEqual(self.g.stitches, [])

    def test_cut_preserves_each_signed_side(self):
        lid = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        edge = self.p.lines[0].edges[0]
        for amount in (-.01, .01):
            stitches.add_stitch(self.g, [edge.id], offset=amount)
        before = stitches.segments(self.g, self.p.id).positions
        shaping.cut(self.g, lid)
        after = np.concatenate([stitches.segments(self.g, p.id).positions for p in self.g.pieces])
        np.testing.assert_allclose(np.sort(after.reshape(-1, 2), axis=0), np.sort(before.reshape(-1, 2), axis=0), atol=1e-8)
        doc.validate(self.g)

    def test_spread_offset_duplicate_linked_edits(self):
        a = self.add((0, 1, 2, 3))
        lid = lines.add_line(self.g, self.p.id, [(self.p.outline[0].id, .5), (self.p.outline[2].id, .5)])
        n = len(a.spans)
        shaping.spread(self.g, lid, .02, .02)
        self.assertEqual(len(a.spans), n+2)
        shaping.offset_outline(self.g, self.p.id, .01)
        other = mirroring.mirror_copy(self.g, [self.p.id])[0]
        editing.split_edge(self.g, self.p.outline[0].id, .5)
        self.assertEqual(len(self.g.stitches[0].spans), len(self.g.stitches[1].spans))
        copies = editing.duplicate_pieces(self.g, [self.p.id, other.id], (2, 0))
        self.assertEqual(len(self.g.stitches), 4)
        self.assertEqual(len(copies), 2)
        doc.validate(self.g)

    def test_unfold_and_symmetric_topology(self):
        self.g.pieces.clear()
        p = editing.add_rectangle(self.g, 'Half', (0, 0), (.2, .5))
        a = stitches.add_stitch(self.g, [p.outline[0].id])
        symmetry.unfold(self.g, p.id, p.outline[3].id)
        self.assertEqual(len(a.spans), 2)
        editing.split_edge(self.g, a.spans[0].edge, .3)
        self.assertEqual(len(a.spans), 4)
        doc.validate(self.g)
        self.assertGreater(len(stitches.segments(self.g, p.id).positions), 50)

    def test_scale_changes_only_offset_and_spacing(self):
        a = self.add(rows=3)
        original = copy.deepcopy(a)
        editing.scale_garment(self.g, 2.5)
        self.assertEqual((a.offset, a.spacing), (original.offset*2.5, original.spacing*2.5))
        self.assertEqual((a.length, a.gap, a.thickness, a.color), (original.length, original.gap, original.thickness, original.color))

    def test_closed_cut_keeps_stitching_on_both_original_sides(self):
        lid = lines.add_rectangle(self.g, self.p.id, (.1, .1), (.4, .5))
        line = self.p.lines[0]
        for amount in (-.01, .01):
            stitches.add_stitch(self.g, [e.id for e in line.edges], offset=amount)
        before = stitches.segments(self.g, self.p.id).positions
        shaping.cut(self.g, lid)
        after = np.concatenate([stitches.segments(self.g, p.id).positions for p in self.g.pieces])
        np.testing.assert_allclose(np.sort(after.reshape(-1, 2), axis=0), np.sort(before.reshape(-1, 2), axis=0))
        doc.validate(self.g)

    def test_mirror_zero_offset_with_multiple_rows(self):
        lines.add_line(self.g, self.p.id, [(.1, .2), (.4, .2)])
        stitches.add_stitch(self.g, [self.p.lines[0].edges[0].id], offset=0, rows=3)
        old = stitches.segments(self.g, self.p.id).positions
        other = mirroring.mirror_copy(self.g, [self.p.id])[0]
        new = stitches.segments(self.g, other.id).positions
        np.testing.assert_allclose(np.sort(new.reshape(-1, 2), axis=0), np.sort((old * (-1, 1)).reshape(-1, 2), axis=0))
        doc.validate(self.g)

    def test_thread_radius_and_hole_endpoints_are_trimmed(self):
        lines.add_line(self.g, self.p.id, [(.05, .2), (.45, .2)])
        stitches.add_stitch(self.g, [self.p.lines[0].edges[0].id], offset=.006, length=.03)
        lid = lines.add_rectangle(self.g, self.p.id, (.2, .202), (.3, .3))
        lines.set_hole(self.g, [lid], True)
        data = stitches.segments(self.g, self.p.id)
        boundary = stitches._path(self.p, self.p.lines[1].edges, .00001)
        a, b = data.positions[:, 0], data.positions[:, 1]
        i, j = polylines.candidates(a, b, boundary[:-1], boundary[1:], .001)
        distances = polylines.segment_distance(a[i], b[i], boundary[:-1][j], boundary[1:][j])
        self.assertTrue((distances >= .00025 - 1e-9).all())

    def test_partial_curved_span_split_keeps_rows_on_the_same_cloth(self):
        editing.set_curved(self.g, self.p.outline[0].id, True)
        editing.set_handles(self.g, self.p.outline[0].id, (.1, .05), (-.1, .05))
        a = self.add(rows=2)
        a.spans[0].start, a.spans[0].end = .8, .2
        before = stitches.segments(self.g, self.p.id).positions
        editing.split_edge(self.g, a.spans[0].edge, .4)
        after = stitches.segments(self.g, self.p.id).positions
        self.assertEqual(len(before), len(after))
        np.testing.assert_allclose(before, after, atol=.00008)

    def test_imports_preserve_existing_stitch_ids_and_can_be_stitched(self):
        a = self.add()
        for codec in (pattern_dxf, pattern_svg):
            data = codec.loads(codec.dumps(self.g))
            imported = append_pieces(self.g, data.pieces)
            stitches.add_stitch(self.g, [imported[0].outline[0].id])
            self.assertEqual(self.g.stitches[0], a)
            doc.validate(self.g)

    def test_tank_neck_armholes_hem_and_limit(self):
        g = tank()
        self.assertEqual(len(g.stitches), 4)
        self.assertGreater(len(stitches.segments(g, g.pieces[0].id).positions), 500)
        self.g.pieces.clear()
        p = editing.add_rectangle(self.g, 'Large', (0, 0), (1.5, 1.5))
        stitches.add_stitch(self.g, [e.id for e in p.outline], rows=4)
        start = time.perf_counter()
        data = stitches.segments(self.g, p.id)
        elapsed = time.perf_counter()-start
        print(f'STITCH CORE: {len(data.positions)} segments in {elapsed*1000:.2f} ms')
        self.assertGreater(len(data.positions), 5000)
        self.assertLess(elapsed, 3)


if __name__ == '__main__':
    unittest.main()
