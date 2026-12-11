# SPDX-License-Identifier: Apache-2.0
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

from scripts import check_package, package

EIGEN_LICENSES = {"COPYING.MPL2", "COPYING.BSD", "COPYING.MINPACK", "COPYING.APACHE", "COPYING.README"}


class StagingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "source with spaces"
        self.folder = Path(temporary.name) / "extension"
        self.folder.mkdir()
        self.eigen = self.root / "build/native/_deps/eigen-src"
        self.write("designblender/blender_manifest.toml",
                   'id = "designblender"\nversion = "1.2.3"\nplatforms = ["macos-arm64"]\n')
        for name in ("LICENSE", "NOTICE"):
            self.write(name, "Our " + name)
            self.write("native/SansarClothFit/" + name, "Solver " + name)
        for name in EIGEN_LICENSES:
            self.write("build/native/_deps/eigen-src/" + name, "Eigen " + name)
        self.header = self.write("build/native/_deps/eigen-src/Eigen/Core",
                                 "// Copyright Eigen authors\n/* License notice */\n#define SOURCE_CODE\n")
        escaped = str(self.header).replace(" ", "\\ ")
        self.write("build/native/solver.cpp.o.d", "solver.o: \\\n  " + escaped + "\n")
        self.write("designblender/__init__.py", "# add-on")
        self.write("designblender/solver/backend.py", "# backend")
        self.write("designblender/blender/fabric_pictures/denim.jpg", "picture")
        self.write("designblender/" + str(package.LIBRARY), "native library")

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_versioned_platform_package_contains_runtime_and_all_notices(self):
        name = package.stage(self.root, self.folder, self.eigen)
        self.assertEqual(name, "designblender-1.2.3-macos-arm64.zip")
        self.assertEqual((self.folder / package.LIBRARY).read_text(), "native library")
        self.assertEqual((self.folder / "solver/backend.py").read_text(), "# backend")
        self.assertEqual((self.folder / "blender/fabric_pictures/denim.jpg").read_text(), "picture")
        for name in ("LICENSE", "NOTICE"):
            self.assertEqual((self.folder / name).read_text(), "Our " + name)
            self.assertEqual((self.folder / "licenses/SansarClothFit" / name).read_text(), "Solver " + name)
        for name in EIGEN_LICENSES:
            self.assertEqual((self.folder / "licenses/Eigen" / name).read_text(), "Eigen " + name)
        notice = (self.folder / "licenses/Eigen/NOTICE").read_text()
        self.assertIn("Copyright Eigen authors", notice)
        self.assertIn("License notice", notice)
        self.assertNotIn("SOURCE_CODE", notice)
        self.assertNotIn(str(self.root), notice)

    def test_stale_binaries_tests_caches_and_native_sources_are_left_out(self):
        for name in ("solver/bin/stale.dll", "solver/bin/stale.py", "tests/test_old.py",
                     "__pycache__/cached.py", ".hidden/tool.py", "core/cache.pyc", "solver/native.cpp",
                     "blender/fabric_pictures/notes.txt", "blender/drawing.jpg"):
            self.write("designblender/" + name, "leave out")
        package.stage(self.root, self.folder, self.eigen)
        files = {str(p.relative_to(self.folder)) for p in self.folder.rglob("*") if p.is_file()}
        self.assertEqual(files, {"__init__.py", "solver/backend.py", str(package.LIBRARY),
                                 "blender/fabric_pictures/denim.jpg",
                                 "blender_manifest.toml", "LICENSE", "NOTICE",
                                 "licenses/SansarClothFit/LICENSE", "licenses/SansarClothFit/NOTICE",
                                 "licenses/Eigen/NOTICE"}
                         | {"licenses/Eigen/" + name for name in EIGEN_LICENSES})

    def test_manifest_cannot_claim_other_platforms(self):
        for platforms in ('["macos-arm64", "windows-x64"]', '[]'):
            with self.subTest(platforms=platforms):
                self.write("designblender/blender_manifest.toml", "platforms = " + platforms)
                with self.assertRaisesRegex(ValueError, "only macos-arm64"):
                    package.stage(self.root, self.folder, self.eigen)

    def test_missing_required_library_or_license_fails(self):
        for path in (self.eigen / "COPYING.MPL2", self.root / "designblender" / package.LIBRARY):
            with self.subTest(path=path):
                saved = path.read_bytes()
                path.unlink()
                with tempfile.TemporaryDirectory() as folder:
                    with self.assertRaises(FileNotFoundError):
                        package.stage(self.root, Path(folder), self.eigen)
                path.write_bytes(saved)

    def test_eigen_notices_require_the_build_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "No Eigen header notices"):
                package.eigen_notices(Path(folder), self.eigen)

    def test_archive_cannot_contain_missing_extra_or_duplicate_files(self):
        (self.folder / "__init__.py").write_text("runtime")
        archive = self.folder.parent / "package.zip"
        for contents in (["__init__.py"], [], ["__init__.py", "native.cpp"], ["__init__.py", "__init__.py"]):
            with self.subTest(contents=contents):
                with warnings.catch_warnings(), zipfile.ZipFile(archive, "w") as zipped:
                    warnings.filterwarnings("ignore", message="Duplicate name:", category=UserWarning)
                    for name in contents:
                        zipped.writestr(name, "runtime")
                if contents == ["__init__.py"]:
                    package.check_contents(archive, self.folder)
                else:
                    with self.assertRaises(ValueError):
                        package.check_contents(archive, self.folder)


COMMANDS = """cmd LC_BUILD_VERSION
platform 1
minos 13.0
cmd LC_LOAD_DYLIB
cmdsize 48
name /usr/lib/libc++.1.dylib (offset 24)
cmd LC_LOAD_DYLIB
cmdsize 56
name /usr/lib/libSystem.B.dylib (offset 24)
"""


class NativeAuditTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def audit(self, arch="arm64", commands=COMMANDS, signature="Signature=adhoc"):
        with mock.patch.object(package.subprocess, "check_output", side_effect=[arch, commands, signature]), \
             mock.patch.object(package.subprocess, "run") as run:
            package.audit_macos(Path("solver.dylib"))
            run.assert_called_once_with(["codesign", "--verify", "--strict", "solver.dylib"], check=True)

    def test_compatible_library_and_signature_are_verified(self):
        self.audit()

    def test_wrong_architecture_minimum_os_and_platform_are_refused(self):
        for kwargs in ({"arch": "x86_64 arm64"}, {"commands": COMMANDS.replace("13.0", "15.5")},
                       {"commands": COMMANDS.replace("platform 1", "platform 2")},
                       {"commands": COMMANDS + "cmd LC_RPATH\npath /opt/homebrew/lib"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.audit(**kwargs)

    def test_developer_or_extra_libraries_are_refused(self):
        for dependency in ("/opt/homebrew/lib/libomp.dylib", "@rpath/libc++.1.dylib", "/Library/Developer/lib.dylib"):
            with self.subTest(dependency=dependency), self.assertRaisesRegex(ValueError, "Unexpected solver libraries"):
                self.audit(commands=COMMANDS.replace("/usr/lib/libc++.1.dylib", dependency))

    def test_every_kind_of_dylib_dependency_is_checked(self):
        for command in ("LC_LOAD_DYLIB", "LC_LOAD_WEAK_DYLIB", "LC_LOAD_UPWARD_DYLIB",
                        "LC_REEXPORT_DYLIB", "LC_LAZY_LOAD_DYLIB"):
            extra = f"cmd {command}\ncmdsize 48\nname /opt/homebrew/lib/libextra.dylib (offset 24)\n"
            with self.subTest(command=command), self.assertRaisesRegex(ValueError, "Unexpected solver libraries"):
                self.audit(commands=COMMANDS + extra)

    def test_invalid_or_absent_signature_is_refused(self):
        with self.assertRaisesRegex(ValueError, "ad hoc"):
            self.audit(signature="code object is not signed at all")
        with mock.patch.object(package.subprocess, "check_output", side_effect=["arm64", COMMANDS]), \
             mock.patch.object(package.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "codesign")):
            with self.assertRaises(subprocess.CalledProcessError):
                package.audit_macos(Path("solver.dylib"))


class InstalledPackageTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_profile_overrides_and_source_import_paths_are_removed(self):
        with mock.patch.dict("os.environ", {"BLENDER_USER_RESOURCES": "/real", "BLENDER_USER_CONFIG": "/real/config",
                                           "BLENDER_USER_SCRIPTS": "/real/scripts", "PYTHONPATH": "/source",
                                           "PYTHONHOME": "/python", "PATH": "/bin"}, clear=True):
            env = check_package.profile_environment(Path("/throwaway"))
        self.assertEqual(env, {"BLENDER_USER_RESOURCES": "/throwaway", "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"})

    def test_exit_failures_and_incomplete_smoke_runs_fail_the_package(self):
        good = subprocess.CompletedProcess([], 0, "")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        archive = Path(temporary.name) / "package.zip"
        archive.write_bytes(b"zip")
        for code, output in ((1, "PACKAGE SMOKE PASSED\nBlender quit"), (0, "Blender quit"),
                             (0, "PACKAGE SMOKE PASSED"), (0, "Traceback (most recent call last)")):
            with self.subTest(code=code, output=output):
                smoke = subprocess.CompletedProcess([], code, output)
                with mock.patch.object(check_package.subprocess, "run", side_effect=[good, good, good, smoke]) as run:
                    with self.assertRaises((RuntimeError, subprocess.CalledProcessError)):
                        check_package.verify("blender", archive)
                    self.assertEqual(run.call_args_list[0].args[0][:3],
                                     ["/usr/bin/xattr", "-w", "com.apple.quarantine"])
