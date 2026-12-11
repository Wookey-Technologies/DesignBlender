# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys
import unittest

EXECUTABLE = Path(__file__).resolve().parents[2] / 'build/native/test_elastic'
if sys.platform == 'win32':
    EXECUTABLE = EXECUTABLE.with_suffix('.exe')


@unittest.skipUnless(EXECUTABLE.exists(), "native tests not built; run scripts/build_native.sh")
class NativeElasticTest(unittest.TestCase):
    def test_loaded_length_at_three_particle_distances_and_tension_only_force(self):
        subprocess.run([str(EXECUTABLE)], check=True)
