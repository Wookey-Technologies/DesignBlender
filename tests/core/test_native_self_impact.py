# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import subprocess
import sys
import unittest


EXECUTABLE = Path(__file__).resolve().parents[2] / "build/native/test_self_impact"
if sys.platform == "win32":
    EXECUTABLE = EXECUTABLE.with_suffix(".exe")


@unittest.skipUnless(EXECUTABLE.exists(), "native tests not built; run scripts/build_native.sh")
class NativeSelfImpactTest(unittest.TestCase):
    def test_motion_bounds(self):
        subprocess.run([str(EXECUTABLE)], check=True, env={**os.environ, "SANSAR_CLOTH_PROFILE": "1"})
