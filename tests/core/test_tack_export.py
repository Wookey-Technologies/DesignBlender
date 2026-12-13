# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import tacks
from designblender.core.document import BodyPoint
from designblender.export import sansar, sansar_v2
from core.test_sansar_v2_export import garment


class TackExportTest(unittest.TestCase):
    def test_v1_keeps_shape_and_reports_a_tack_too_far_apart_to_close(self):
        g, mesh, points = garment()
        before = sansar.prepare(g, mesh, points)
        a, b = g.pieces
        tack = tacks.add(g, a.id, (.05, .05), b.id, (.1, .4))
        result = sansar.prepare(g, mesh, points)
        np.testing.assert_array_equal(result.positions, before.positions)
        np.testing.assert_array_equal(result.triangles, before.triangles)
        self.assertEqual(result.warnings, [
            f'{tack.id} (Front and Back): Sansar v1 left out a tack that could not close safely.'])

    def test_v2_short_tacks_become_stitches_and_thread_length_is_reported(self):
        g, mesh, points = garment()
        a, b = g.pieces
        short = tacks.add(g, a.id, (.05, .05), b.id, (.1, .4))
        long = tacks.add(g, a.id, (.1, .1), b.id, (.1, .3), length=.02)
        body = tacks.add(g, a.id, (.2, .2), body=BodyPoint('body', (0, 1, 2), (1., 0., 0.), (0., 0., 0.)), length=.01)
        result = sansar_v2.prepare(g, mesh, points)
        stitches = {s['name'] for s in result.extension['seams']}
        self.assertIn(short.id, stitches)
        self.assertNotIn(long.id, stitches)
        self.assertTrue(any(a['name'] == body.id and a['kind'] == 'body' for a in result.extension['attachments']))
        self.assertTrue(any(long.id in w and 'left out' in w for w in result.warnings))
        self.assertTrue(any(body.id in w and 'no thread length' in w for w in result.warnings))
        self.assertFalse(any(short.id in w for w in result.warnings))


if __name__ == '__main__':
    unittest.main()
