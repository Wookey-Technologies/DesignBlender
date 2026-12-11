# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os
import subprocess
import sys
import unittest

EXECUTABLE = Path(__file__).resolve().parents[2] / 'build/native/test_piece_loads'
if sys.platform == 'win32':
    EXECUTABLE = EXECUTABLE.with_suffix('.exe')


@unittest.skipUnless(EXECUTABLE.exists(), "native tests not built; run scripts/build_native.sh")
class NativePieceLoadTest(unittest.TestCase):
    def test_pressure_area_direction_energy_and_temporary_layer_springs(self):
        subprocess.run([str(EXECUTABLE)], check=True, env=dict(os.environ, SANSAR_CLOTH_PROFILE='1'))
