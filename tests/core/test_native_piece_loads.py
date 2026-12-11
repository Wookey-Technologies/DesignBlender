# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys
import unittest


class NativePieceLoadTest(unittest.TestCase):
    def test_pressure_area_direction_energy_and_temporary_layer_springs(self):
        executable = Path(__file__).resolve().parents[2] / 'build/native/test_piece_loads'
        if sys.platform == 'win32':
            executable = executable.with_suffix('.exe')
        self.assertTrue(executable.exists(), 'Build the native solver before testing layers and pressure')
        subprocess.run([str(executable)], check=True)
