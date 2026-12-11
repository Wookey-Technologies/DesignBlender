# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys
import unittest

EXECUTABLE = Path(__file__).resolve().parents[2] / 'build/native/test_pockets'
if sys.platform == 'win32':
    EXECUTABLE = EXECUTABLE.with_suffix('.exe')


class NativePocketTest(unittest.TestCase):
    def test_permanent_stitches_and_derivatives(self):
        self.assertTrue(EXECUTABLE.exists(), 'Run scripts/build_native.sh first')
        subprocess.run([str(EXECUTABLE)], check=True)
