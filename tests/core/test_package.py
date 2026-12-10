# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
import unittest


class PackageTest(unittest.TestCase):
    def test_non_blender_packages_do_not_import_bpy(self):
        code = (
            "import importlib, pkgutil, sys\n"
            "sys.modules['bpy'] = None\n"  # makes any 'import bpy' fail
            "for name in ('core', 'solver', 'export'):\n"
            "    pkg = importlib.import_module('designblender.' + name)\n"
            "    for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + '.'):\n"
            "        importlib.import_module(m.name)\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
