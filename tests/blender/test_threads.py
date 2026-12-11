# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from designblender.solver import sansar_clothfit
from held_bands import STEP, skirt
import measure_threads


class MeasurementTest(unittest.TestCase):
    def test_failed_competing_work_stops_the_measurement_and_cleans_up(self):
        worker = Mock()
        worker.stdout.readline.return_value = ""
        with patch.object(measure_threads.subprocess, "Popen", return_value=worker):
            with self.assertRaisesRegex(RuntimeError, "did not start"):
                measure_threads.cpu_worker()
        worker.terminate.assert_called_once()
        worker.wait.assert_called_once()

    def test_competing_work_uses_bundled_python_and_confirms_startup(self):
        worker = Mock()
        worker.stdout.readline.return_value = "ready\n"
        with patch.object(measure_threads.subprocess, "Popen", return_value=worker) as start:
            self.assertIs(measure_threads.cpu_worker(), worker)
        command = start.call_args.args[0]
        self.assertEqual(Path(command[0]), Path(sys.prefix) / "bin" /
                         f"python{sys.version_info.major}.{sys.version_info.minor}")
        worker.stdout.readline.assert_called_once()
        worker.stdout.close.assert_called_once()
        worker.terminate.assert_not_called()

    def test_sewing_records_wall_time_only_while_the_seam_is_open(self):
        sim = Mock()
        sim.sewn.side_effect = [False, False, True]
        library = Mock()
        with patch.object(sansar_clothfit, "_load", return_value=library), \
             patch.object(sansar_clothfit, "start", return_value=sim), \
             patch.object(measure_threads.os, "getloadavg", return_value=(1, 2, 3), create=True), \
             patch.object(measure_threads.time, "perf_counter", side_effect=[1, 1.002, 2, 2.004]), \
             patch.object(measure_threads.time, "process_time", side_effect=[10, 11]):
            record = measure_threads.measure(None, [], "sewing", 1, 30, Mock())
        np.testing.assert_allclose(record["ms"], [2, 4], rtol=0, atol=1e-9)
        self.assertAlmostEqual(record["median_ms"], 3)
        self.assertAlmostEqual(record["p90_ms"], 3.8)
        self.assertEqual(record["load"], (1, 2, 3))
        self.assertEqual(sim.step.call_count, 2)
        sim.close.assert_called_once()


@unittest.skipIf(sansar_clothfit.unavailable(), "solver library not built")
class ThreadResultsTest(unittest.TestCase):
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
