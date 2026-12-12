# SPDX-License-Identifier: Apache-2.0
"""Install and exercise an archive without using the designer's profile."""

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile

LIBRARIES = {
    "macos-arm64": Path("solver/bin/designblender_solver.dylib"),
    "windows-x64": Path("solver/bin/designblender_solver.dll"),
    "linux-x64": Path("solver/bin/designblender_solver.so"),
}


def arguments(check=False):
    parser = argparse.ArgumentParser(description="Check a package" if check else "Build a package")
    parser.add_argument("platform", choices=LIBRARIES)
    if check:
        parser.add_argument("archive", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    host = {"darwin": "macos-arm64", "win32": "windows-x64", "linux": "linux-x64"}.get(sys.platform)
    machines = ("arm64",) if host == "macos-arm64" else ("amd64", "x86_64")
    if args.platform != host or platform.machine().lower() not in machines:
        parser.error(f"Run the {args.platform} package on that system with its own Blender.")
    return args


def check_archive(archive, target):
    library = LIBRARIES[target].as_posix()
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        if library not in names:
            raise ValueError(f"Missing {target} solver in {archive.name}: {library}")
        binaries = [name for name in names if name.lower().endswith((".dll", ".so", ".dylib"))]
        if binaries != [library]:
            raise ValueError(f"Expected just the {target} solver, found {binaries}")
        manifest = tomllib.loads(zipped.read("blender_manifest.toml").decode("utf-8"))
        if manifest.get("platforms") != [target]:
            raise ValueError(f"The archive manifest must declare only {target}")


def profile_environment(folder, target):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("BLENDER_USER_") and key not in (
               "PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH")}
    env["BLENDER_USER_RESOURCES"] = str(folder)
    if target == "windows-x64":
        windows = Path(env["SYSTEMROOT"])
        env["PATH"] = os.pathsep.join(map(str, (windows / "System32", windows)))
    else:
        env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    return env


def verify(blender, archive, target):
    check_archive(archive, target)
    smoke = Path(__file__).resolve().parent.parent / "tests/package/smoke.py"
    with tempfile.TemporaryDirectory(prefix="designblender-profile-") as temporary:
        folder = Path(temporary)
        env = profile_environment(folder, target)
        downloaded = folder / archive.name
        shutil.copyfile(archive, downloaded)
        if target == "macos-arm64":
            subprocess.run(["/usr/bin/xattr", "-w", "com.apple.quarantine",
                            f"0081;{int(time.time()):x};DesignBlender test;", str(downloaded)], check=True)

        def run(*args):
            result = subprocess.run([blender, "-b", *map(str, args)], cwd=folder, env=env,
                                    encoding="utf-8", errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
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


if __name__ == "__main__":
    import bpy

    args = arguments(check=True)
    verify(bpy.app.binary_path, args.archive, args.platform)
