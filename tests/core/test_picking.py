# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import document as doc, editing, picking


class PickingTest(unittest.TestCase):
    def setUp(self):
        self.g = doc.new_garment("g")
        self.box = editing.add_rectangle(self.g, "Box", (0, 0), (0.4, 0.6))
        self.oval = editing.add_ellipse(self.g, "Oval", (1.0, 0.0), (1.4, 0.2))

    def pick(self, x, y, **options):
        return picking.pick(self.g, (x, y), 0.01, **options)

    def test_point_edge_piece_and_nothing(self):
        bottom = self.box.outline[0]
        hit = self.pick(0.003, 0.004)
        self.assertEqual((hit.kind, hit.id, hit.position), ("point", bottom.start, (0.0, 0.0)))
        hit = self.pick(0.1, 0.005)
        self.assertEqual((hit.kind, hit.id), ("edge", bottom.id))
        self.assertAlmostEqual(hit.fraction, 0.25)
        np.testing.assert_allclose(hit.position, (0.1, 0.0), atol=1e-12)
        hit = self.pick(0.2, 0.3)
        self.assertEqual((hit.kind, hit.id, hit.piece), ("piece", self.box.id, self.box.id))
        self.assertIsNone(self.pick(0.2, -0.02))
        self.assertIsNone(self.pick(1.01, 0.01))  # inside the oval's box, outside its curve

    def test_rotated_piece(self):
        editing.rotate_pieces(self.g, [self.box.id], 0.7, (0.2, 0.1))
        corner = self.box.outline[0].start
        where = editing.to_table(self.box, self.box.points[corner])
        self.assertEqual(self.pick(*where).id, corner)

    def test_handles_only_when_selected(self):
        edge = self.oval.outline[0]
        x, y = editing.to_table(self.oval, editing.edge_curve(self.oval, edge))[1]
        self.assertEqual(self.pick(x, y, selected={edge.id}).kind, "start_handle")
        self.assertIsNone(self.pick(x, y))

    def test_notch(self):
        notch = doc.Notch(self.g.new_id("notch"), self.box.outline[0].id, 0.5)
        self.box.notches.append(notch)
        self.assertEqual(self.pick(0.2, 0.0).id, notch.id)

    def test_top_piece_wins(self):
        top = editing.add_rectangle(self.g, "Top", (0.1, 0.1), (0.3, 0.3))
        self.assertEqual(self.pick(0.2, 0.2).id, top.id)

    def test_box(self):
        found = picking.pick_box(self.g, (0.5, 0.1), (-0.1, -0.1))
        bottom = self.box.outline[0]
        self.assertEqual(found, {bottom.id, bottom.start, bottom.end})
        found = picking.pick_box(self.g, (0.9, -0.1), (1.5, 0.3), kinds=("piece",))
        self.assertEqual(found, {self.oval.id})

    def test_bounds(self):
        low, high = picking.garment_bounds(self.g)
        np.testing.assert_allclose([low, high], [(0, 0), (1.4, 0.6)], atol=1e-9)
        self.assertIsNone(picking.garment_bounds(self.g, []))


if __name__ == "__main__":
    unittest.main()
