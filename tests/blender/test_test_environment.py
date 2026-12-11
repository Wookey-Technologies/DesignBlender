# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import tempfile
import unittest

import bpy


class TestEnvironmentTest(unittest.TestCase):
    def test_blender_settings_and_temporary_files_stay_in_the_process_folder(self):
        folder = Path.cwd().resolve()
        self.assertTrue((folder / "build").is_dir())
        for kind in ("CONFIG", "DATAFILES", "SCRIPTS", "EXTENSIONS"):
            with self.subTest(kind=kind):
                self.assertTrue(Path(bpy.utils.user_resource(kind)).resolve().is_relative_to(folder))
        self.assertTrue(Path(bpy.app.tempdir).resolve().is_relative_to(folder))
        self.assertTrue(Path(tempfile.gettempdir()).resolve().is_relative_to(folder))
