# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from designblender.solver import sansar_clothfit
from held_bands import STEP, skirt
import measure_threads


@unittest.skipIf(sansar_clothfit.library_missing(), "solver library not built")
class ThreadResultsTest(unittest.TestCase):
    def test_measurement_phases_keep_seam_information_with_their_seams(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(measure_threads, 'ROOT', Path(folder)):
            (Path(folder) / 'build').mkdir()
            output = Path(folder) / 'measurements.json'
            measure_threads.main(['--sizes', '64', '--threads', '1', '--repeats', '1',
                                  '--steps', '1', '--output', str(output)])
            records = json.loads(output.read_text())['records']
        self.assertEqual([r['phase'] for r in records], ['falling', 'sewing', 'draped'])
        self.assertTrue(all(len(r['ms']) == 1 for r in records))

    def test_coarse_measurements_reopen_the_same_cloth_and_drape(self):
        library = sansar_clothfit._load()
        create = library["dbs_create"]
        create.restype, create.argtypes = ct.c_void_p, [ct.c_uint32]
        with tempfile.TemporaryDirectory() as folder, patch.object(measure_threads, "ROOT", Path(folder)):
            (Path(folder) / "build").mkdir()
            first, draped = measure_threads.fixture(64, create)
            reopened, cached = measure_threads.fixture(64, create)
        for name in ("rest", "triangles", "positions", "metric"):
            np.testing.assert_array_equal(getattr(first, name), getattr(reopened, name))
        np.testing.assert_array_equal(draped.positions, cached.positions)

    def test_sewing_and_draping_on_a_body_are_bitwise_identical(self):
        _, _, data, body = skirt(distance=.03, height=.3, flare=.1)
        library = sansar_clothfit._load()
        # Fetch the native symbol even when the test runner requests a count.
        create = library["dbs_create"]
        create.restype, create.argtypes = ct.c_void_p, [ct.c_uint32]
        reference = []
        for threads in (1, 2, 3, 4, 6, 8, 10, 0):
            with self.subTest(threads=threads):
                with patch.object(library, "dbs_create", lambda _: create(threads)):
                    sim = sansar_clothfit.start(data, [body])
                try:
                    self.assertFalse(sim.sewn())
                    draped = 0
                    for step in range(601 if threads == 1 else len(reference)):
                        if step:
                            sim.step(STEP)
                        bits = sim.positions().view(np.uint64)
                        state = sim.sewn(), float(sim.motion()).hex()
                        if threads == 1:
                            reference.append((bits, state))
                            draped = draped + 1 if state[0] else 0
                            if draped == 120:
                                break
                        else:
                            np.testing.assert_array_equal(bits, reference[step][0],
                                                          err_msg=f"threads={threads}, step={step}")
                            self.assertEqual(state, reference[step][1])
                    self.assertTrue(sim.sewn())
                    if threads == 1:
                        self.assertEqual(draped, 120)
                finally:
                    sim.close()
