# SPDX-License-Identifier: Apache-2.0
"""Run tests/blender inside Blender. Started by scripts/test.sh."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

suite = unittest.defaultTestLoader.discover(os.path.join(ROOT, "tests", "blender"))
result = unittest.TextTestRunner(verbosity=2).run(suite)
# An empty run means discovery broke, so it is a failure.
sys.exit(0 if result.wasSuccessful() and result.testsRun else 1)
