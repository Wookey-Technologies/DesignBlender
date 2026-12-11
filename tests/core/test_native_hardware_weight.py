# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys
import unittest

EXECUTABLE = Path(__file__).resolve().parents[2] / 'build/native/test_hardware_weight'
if sys.platform == 'win32':
    EXECUTABLE = EXECUTABLE.with_suffix('.exe')


@unittest.skipUnless(EXECUTABLE.exists(), 'native tests not built; run scripts/build_native.sh')
class NativeHardwareWeightTest(unittest.TestCase):
    def test_mass_force_inertia_fit_sewing_hanging_strip_and_zero_weight(self):
        subprocess.run([str(EXECUTABLE)], check=True)
