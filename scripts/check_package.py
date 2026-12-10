# SPDX-License-Identifier: Apache-2.0
"""Install and exercise an archive without using the designer's profile."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def profile_environment(folder):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("BLENDER_USER_") and key not in ("PYTHONPATH", "PYTHONHOME")}
    env["BLENDER_USER_RESOURCES"] = str(folder)
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    return env


def verify(blender, archive):
    smoke = Path(__file__).resolve().parent.parent / "tests/package/smoke.py"
    with tempfile.TemporaryDirectory(prefix="designblender-profile-") as temporary:
        folder = Path(temporary)
        env = profile_environment(folder)
        downloaded = folder / archive.name
        shutil.copyfile(archive, downloaded)
        subprocess.run(["/usr/bin/xattr", "-w", "com.apple.quarantine",
                        f"0081;{int(time.time()):x};DesignBlender test;", str(downloaded)], check=True)

        def run(*args):
            result = subprocess.run([blender, "-b", *map(str, args)], cwd=folder, env=env,
                                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
            print(result.stdout, end="", flush=True)
            result.check_returncode()
            if "Traceback (most recent call last)" in result.stdout:
                raise RuntimeError("Blender reported an error while checking the package")
            return result.stdout

        run("--factory-startup", "--command", "extension", "repo-add", "--clear-all",
            "--directory", folder / "extensions/package_test", "package_test")
        run("--command", "extension", "install-file", "-r", "package_test", "-e", downloaded)
        output = run("--python-exit-code", "1", "--python", smoke, "--", folder)
        if "PACKAGE SMOKE PASSED" not in output or "Blender quit" not in output:
            raise RuntimeError("The installed garment test did not finish and quit cleanly")
    print("Package install, garment export, disable and clean exit passed", flush=True)
