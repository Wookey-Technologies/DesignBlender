# SPDX-License-Identifier: Apache-2.0
import copy
import dataclasses
import unittest

import numpy as np

from designblender.core import document as doc, editing, graphics
from resize_samples import FACTORS, garment


class ResizeTest(unittest.TestCase):
    def test_all_document_lengths(self):
        original = garment()
        center = np.array((.1, -.3, 1.2))
        for factor in FACTORS:
            with self.subTest(factor=factor):
                g = copy.deepcopy(original)
                editing.scale_garment(g, factor, center)
                doc.validate(g)
                self.assertEqual(g.fabrics, original.fabrics)
                self.assertEqual(g.guides, original.guides)
                self.assertEqual(g.pairs, original.pairs)
                self.assertEqual(g.seams, original.seams)
                self.assertEqual(g.next_id, original.next_id)
                self.assertAlmostEqual(g.particle_distance, original.particle_distance * factor)
                for a, b in zip(original.attachments, g.attachments):
                    self.assertEqual(b, dataclasses.replace(a, width=a.width * factor))
                for a, b in zip(original.pieces, g.pieces):
                    np.testing.assert_allclose(list(b.points.values()), np.array(list(a.points.values())) * factor, atol=1e-14)
                    np.testing.assert_allclose(editing.to_table(b, list(b.points.values())),
                                               editing.to_table(a, list(a.points.values())) * factor, atol=1e-14)
                    for x, y in zip(doc.piece_edges(a), doc.piece_edges(b)):
                        np.testing.assert_allclose(editing.edge_curve(b, y), editing.edge_curve(a, x) * factor, atol=1e-14)
                    self.assertEqual(a.notches, b.notches)
                    self.assertEqual((a.grain, a.state, a.fabric, a.symmetry, a.layout.rotation),
                                     (b.grain, b.state, b.fabric, b.symmetry, b.layout.rotation))
                    self.assertEqual(b.particle_distance, None if a.particle_distance is None else a.particle_distance * factor)
                    if a.placement.guide is None:
                        expected = dataclasses.replace(a.placement, location=tuple(center + (a.placement.location - center) * factor))
                        self.assertEqual(b.placement, expected)
                    else:
                        self.assertEqual(b.placement, a.placement)
                    for x, y in zip(a.graphics, b.graphics):
                        np.testing.assert_allclose(graphics.corners(y), graphics.corners(x) * factor, atol=1e-14)
                        np.testing.assert_allclose(graphics.uv(y, graphics.corners(y)), graphics.uv(x, graphics.corners(x)), atol=1e-14)
                        self.assertEqual((x.rotation, x.image, x.id), (y.rotation, y.image, y.id))

    def test_invalid_factor_and_center_change_nothing(self):
        g = garment()
        before = doc.dumps(g)
        for factor in (0, -1, float('nan'), float('inf'), -float('inf'), (1, 1), [1], None, True, '2'):
            with self.subTest(factor=factor), self.assertRaises(editing.EditError):
                editing.scale_garment(g, factor)
            self.assertEqual(doc.dumps(g), before)
        for center in ((0, 0), (0, 0, float('nan'))):
            with self.assertRaises(editing.EditError):
                editing.scale_garment(g, 2, center)
            self.assertEqual(doc.dumps(g), before)

    def test_inverse_and_mirror_tolerance(self):
        g = garment()
        before = copy.deepcopy(g)
        editing.scale_garment(g, .97)
        editing.scale_garment(g, 1 / .97)
        for a, b in zip(before.pieces, g.pieces):
            np.testing.assert_allclose(list(a.points.values()), list(b.points.values()), atol=1e-15)
        # An allowed discrepancy must not grow past the schema's absolute tolerance.
        symmetric = next(p for p in g.pieces if p.symmetry)
        point = next(i for i in symmetric.points if symmetric.symmetry[i] != i)
        x, y = symmetric.points[point]
        symmetric.points[point] = (x + doc.SYMMETRY_TOLERANCE * .4, y)
        for factor in (100, .0001):
            editing.scale_garment(g, factor)
            doc.validate(g)
