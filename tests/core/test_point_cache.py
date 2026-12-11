# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from designblender.export import point_cache


class PointCacheTest(unittest.TestCase):
    def test_incremental_header_playback_and_subframes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'cloth.pc2'
            cache = point_cache.Writer(path, 2)
            try:
                first = np.array(((1, 2, 3), (4, 5, 6)), float)
                cache.append(first)
                np.testing.assert_array_equal(point_cache.sample(path, 100), first)
                cache.append(first+2)
                self.assertEqual(path.stat().st_size, 32+2*2*12)
                self.assertEqual(struct.unpack('<i', path.read_bytes()[28:32]), (2,))
                np.testing.assert_array_equal(point_cache.sample(path, .25), first+.5)
                np.testing.assert_array_equal(point_cache.sample(path, -1), first)
                with self.assertRaisesRegex(ValueError, 'invalid cloth points'):
                    cache.append(np.full((2, 3), np.nan))
                self.assertEqual(cache.count, 2)
            finally:
                cache.close()
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                point_cache.sample(path, 1)
            path.write_bytes(path.read_bytes()[:20])
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                point_cache.sample(path, 0)
