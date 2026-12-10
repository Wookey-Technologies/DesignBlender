# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys
import unittest

EXECUTABLE = Path(__file__).resolve().parents[2] / "build/native/test_holds"
if sys.platform == "win32":
    EXECUTABLE = EXECUTABLE.with_suffix(".exe")


@unittest.skipUnless(EXECUTABLE.exists(), "native tests not built; run scripts/build_native.sh")
class NativeHoldsTest(unittest.TestCase):
    def test_spring_force_welding_freezing_and_hand_priority(self):
        subprocess.run([str(EXECUTABLE)], check=True)
