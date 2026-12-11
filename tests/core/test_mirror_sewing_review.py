# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import document as d, editing, lines, mirror_sewing, mirroring, sewing, sizes, stitches, symmetry


def graded_seam():
    g = d.new_garment('Graded front')
    front = editing.add_polygon(g, 'Front', [(0, 0), (.25, 0), (.25, .3), (.25, .6), (0, .6)])
    point = front.outline[1].end
    back = editing.add_rectangle(g, 'Back', (1, 0), (1.5, .6))
    symmetry.make_symmetric(g, back.id)
    seam = sewing.add_seam(g, [d.Span(back.outline[1].id, 1, 0)], [d.Span(front.outline[1].id)])
    sizes.add(g, 'L')
    sizes.set_changes(g, list(front.points), 0, 0, name='L')
    sizes.set_changes(g, [point], 0, .1, name='L')
    editing.delete_point(g, point)
    return g, front.id, seam.id


class GradedSewingTest(unittest.TestCase):
    def test_slide_keeps_the_other_sides_span_in_each_size(self):
        g, _, seam_id = graded_seam()
        side = g.seams[0].a[0].edge
        mirror_sewing.slide(g, seam_id, 'a', [d.Span(side, .9, 0)])
        sizes.validate(g)
        for name, expected in [('Base', .3), ('L', .4)]:
            view = sizes.at_size(g, name)
            self.assertAlmostEqual(sewing.side_length(view, view.seams[0].b), expected)

    def test_mirror_copy_uses_each_sizes_seam_spans(self):
        g, front, seam_id = graded_seam()
        mirror_sewing.mirror_copy(g, [front])
        sizes.validate(g)
        for name, expected in [('Base', .3), ('L', .4)]:
            view = sizes.at_size(g, name)
            self.assertEqual(len(mirror_sewing.with_images(view, [seam_id])), 2)
            self.assertAlmostEqual(sewing.side_length(view, view.seams[1].b), expected)


class MirroredRowsTest(unittest.TestCase):
    def setUp(self):
        self.g = d.new_garment('Topstitching')
        self.left = editing.add_rectangle(self.g, 'Left', (0, 0), (.4, .6))
        line_id = lines.add_line(self.g, self.left.id, [(.1, .1), (.1, .5)])
        self.edge = next(line for line in self.left.lines if line.id == line_id).edges[0].id
        self.right = mirroring.mirror_copy(self.g, [self.left.id])[0]

    def assertImages(self):
        a, b = [stitches.segments(self.g, p.id).positions for p in (self.left, self.right)]
        self.assertGreater(len(a), 0)
        np.testing.assert_allclose(np.sort(-a[..., 0], axis=None), np.sort(b[..., 0], axis=None), atol=1e-9)

    def test_mixed_outline_and_internal_rows_edit_from_either_image(self):
        mirror_sewing.add_stitch(self.g, [self.left.outline[0].id, self.edge])
        other_edge = self.g.pairs[0].match[self.edge]
        other = next(s for s in self.g.stitches if any(span.edge == other_edge for span in s.spans))
        mirror_sewing.set_stitch(self.g, other.id, length=.004)
        own = next(s for s in self.g.stitches if any(span.edge == self.edge for span in s.spans))
        self.assertEqual(own.length, .004)
        self.assertEqual(set(mirror_sewing.with_images(self.g, [own.id])), {own.id, other.id})
        self.assertImages()

    def test_center_line_has_both_offset_rows(self):
        self.g = d.new_garment('Center line')
        panel = editing.add_rectangle(self.g, 'Panel', (0, 0), (.4, .6))
        symmetry.make_symmetric(self.g, panel.id)
        line_id = lines.add_line(self.g, panel.id, editing.to_table(panel, [(0, -.2), (0, .2)]))
        edge = next(line for line in panel.lines if line.id == line_id).edges[0].id
        mirror_sewing.add_stitch(self.g, [edge])
        segments = stitches.segments(self.g, panel.id).positions
        self.assertGreater(len(segments), 0)
        np.testing.assert_allclose(np.unique(np.round(segments[..., 0], 9)), [-.006, .006])

    def test_zero_offset_multiple_rows_are_images_after_saving(self):
        row = mirror_sewing.add_stitch(self.g, [self.edge])
        mirror_sewing.set_stitch(self.g, row.id, offset=0, rows=3)
        self.g = d.loads(d.dumps(self.g))
        self.assertImages()
        for row in self.g.stitches:
            self.assertEqual(len(mirror_sewing.with_images(self.g, [row.id])), 2)
        extra = next(row for row in self.g.stitches if row.offset < 0)
        mirror_sewing.set_stitch(self.g, extra.id, spacing=.004, length=.005)
        self.assertImages()
        d.validate(self.g)

    def test_copy_mixed_marks_keeps_reciprocal_images_and_zero_offset_rows(self):
        g = d.new_garment('Sewn topstitching')
        front = editing.add_rectangle(g, 'Front', (0, 0), (.4, .6))
        back = editing.add_rectangle(g, 'Back', (1, 0), (1.4, .6))
        line_id = lines.add_line(g, front.id, [(.1, .1), (.1, .5)])
        edge = next(line for line in front.lines if line.id == line_id).edges[0].id
        stitches.add_stitch(g, [edge, back.outline[0].id], offset=0, rows=3)
        (other,), messages = mirror_sewing.mirror_copy(g, [front.id])
        self.assertEqual(messages, [])
        for row in g.stitches:
            if any(s.edge == back.outline[0].id for s in row.spans):
                continue
            self.assertEqual(len(mirror_sewing.with_images(g, [row.id])), 2)
        a, b = [stitches.segments(g, p.id).positions for p in (front, other)]
        np.testing.assert_allclose(np.sort(-a[..., 0], axis=None), np.sort(b[..., 0], axis=None), atol=1e-9)


if __name__ == '__main__':
    unittest.main()
