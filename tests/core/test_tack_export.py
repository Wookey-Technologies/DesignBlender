# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from designblender.core import tacks
from designblender.core.document import BodyPoint
from designblender.export import sansar_v3
from core.test_sansar_v3_export import garment, listing


class TackExportTest(unittest.TestCase):
    def test_cloth_stitches_keep_thread_length_and_body_attachments_lose_slack(self):
        g, mesh, points = garment()
        before = sansar_v3.prepare(g, mesh, points)
        a, b = g.pieces
        short = tacks.add(g, a.id, (.05, .05), b.id, (.1, .4))
        long = tacks.add(g, a.id, (.1, .1), b.id, (.2, .3), length=.02)
        body = tacks.add(g, a.id, (.2, .2), body=BodyPoint('body', (0, 1, 2), (1., 0., 0.), (0., 0., 0.)), length=.01)
        result = sansar_v3.prepare(g, mesh, points)
        np.testing.assert_array_equal(result.positions, before.positions)
        np.testing.assert_array_equal(result.triangles, before.triangles)
        stitches = {s['name']: s for s in result.extension['seams'] if s['kind'] == 'stitched'}
        self.assertNotIn('restLength', stitches[short.id])
        np.testing.assert_allclose(listing(result, stitches[long.id], 'restLength'), [.02])
        self.assertTrue(any(a['name'] == body.id and a['kind'] == 'body' for a in result.extension['attachments']))
        self.assertTrue(any('current client' in w for w in result.warnings))
        self.assertTrue(any(body.id in w and 'no thread length' in w for w in result.warnings))
        self.assertFalse(any(short.id in w for w in result.warnings))
        # Thread and body holds are the same without stitches elsewhere.
        shared = sansar_v3.prepare(g, mesh, points, hold_without_stitches=True)
        self.assertEqual([a['name'] for a in shared.extension['attachments']],
                         [a['name'] for a in result.extension['attachments']])
        thread = next(s for s in shared.extension['seams'] if s['name'] == long.id)
        np.testing.assert_allclose(listing(shared, thread, 'restLength'), [.02])

    def test_duplicate_threaded_tack_is_named_without_a_client_warning(self):
        g, mesh, points = garment()
        a, b = g.pieces
        first = tacks.add(g, a.id, (.05, .05), b.id, (.1, .4))
        repeated = tacks.add(g, b.id, (.1, .3), a.id, (.1, .1), length=.004)
        result = sansar_v3.prepare(g, mesh, points)
        self.assertEqual([s['name'] for s in result.extension['seams'] if s['kind'] == 'stitched'], [first.id])
        warning, = result.warnings
        self.assertIn(repeated.id, warning)
        self.assertIn('already joined', warning)


if __name__ == '__main__':
    unittest.main()
