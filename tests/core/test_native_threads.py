# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys
import unittest

EXECUTABLE = Path(__file__).resolve().parents[2] / "build/native/test_threads"
if sys.platform == "win32":
    EXECUTABLE = EXECUTABLE.with_suffix(".exe")


@unittest.skipUnless(EXECUTABLE.exists(), "native tests not built; run scripts/build_native.sh")
class NativeThreadsTest(unittest.TestCase):
    def test_size_rule_core_budget_and_automatic_start(self):
        subprocess.run([str(EXECUTABLE)], check=True)
