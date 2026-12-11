# SPDX-License-Identifier: Apache-2.0
"""Include the body-free sample pattern test in the normal suite."""
import importlib.util
from pathlib import Path

source = Path(__file__).resolve().parents[2] / 'test-garments/test_pattern.py'
spec = importlib.util.spec_from_file_location('test_garment_pattern', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
TestGarmentsPatternTest = module.TestGarmentsPatternTest
