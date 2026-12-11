# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
import unittest
from pathlib import Path

GENERATOR = Path(__file__).resolve().parents[1] / "fixtures/sansar_v2/generate.py"


class SansarV2FixturesTest(unittest.TestCase):
    def test_saved_files_match_the_generator_and_the_spec_rules(self):
        result = subprocess.run([sys.executable, str(GENERATOR), "--check"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
