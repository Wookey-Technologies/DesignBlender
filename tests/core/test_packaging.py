# SPDX-License-Identifier: Apache-2.0
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

from scripts import check_package, package

MAC_LIBRARY = Path("solver/bin/designblender_solver.dylib")
EIGEN_LICENSES = {"COPYING.MPL2", "COPYING.BSD", "COPYING.MINPACK", "COPYING.APACHE", "COPYING.README"}


class AttributionTest(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parents[2] / "native" / "SansarClothFit"
        sources = json.loads((folder / "port-map.json").read_text())
        self.references = sources["reference_files"]
        self.notice = (folder / "NOTICE").read_text()
        self.pins = {"AnkaChan/Gaia": sources["gaia_sha"], "newton-physics/newton": sources["newton_sha"]}

    def test_gaia_and_newton_commits_are_credited_and_used(self):
        self.assertNotIn(".tmp", self.notice)
        for repo, sha in self.pins.items():
            with self.subTest(repo=repo):
                self.assertRegex(sha, r"^[0-9a-f]{40}$")
                self.assertIn(sha, self.notice)
                prefix = f"https://github.com/{repo}/blob/{sha}/"
                self.assertTrue(any(entry["upstream_url"].startswith(prefix) for entry in self.references))

    def test_every_reference_uses_a_pinned_upstream_path(self):
        prefixes = [f"https://github.com/{repo}/blob/{sha}/" for repo, sha in self.pins.items()]
        for entry in self.references:
            with self.subTest(path=entry["path"]):
                self.assertIn(entry["upstream_url"], [prefix + entry["path"] for prefix in prefixes])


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
        self.write("licenses/CC0-1.0.txt", "CC0 dedication")
        for name in EIGEN_LICENSES:
            self.write("build/native/_deps/eigen-src/" + name, "Eigen " + name)
        self.header = self.write("build/native/_deps/eigen-src/Eigen/Core",
                                 "// Copyright Eigen authors\n/* License notice */\n#define SOURCE_CODE\n")
        escaped = self.header.as_posix().replace(" ", "\\ ")
        self.write("build/native/solver.cpp.o.d", "solver.o: \\\n  " + escaped + "\n")
        self.write("designblender/__init__.py", "# add-on")
        self.write("designblender/solver/backend.py", "# backend")
        self.write("designblender/blender/fabric_pictures/denim.jpg", "picture")
        self.write("designblender/blender/mannequins.blend", "bodies")
        self.write("designblender/" + MAC_LIBRARY.as_posix(), "native library")

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_versioned_platform_package_contains_runtime_and_all_notices(self):
        self.write("docs/guide/agents.md", "# Make clothes")
        name = package.stage(self.root, self.folder, self.eigen)
        self.assertEqual(name, "designblender-1.2.3-macos-arm64.zip")
        self.assertEqual((self.folder / MAC_LIBRARY).read_text(), "native library")
        self.assertEqual((self.folder / "solver/backend.py").read_text(), "# backend")
        self.assertEqual((self.folder / "blender/fabric_pictures/denim.jpg").read_text(), "picture")
        self.assertEqual((self.folder / "blender/mannequins.blend").read_text(), "bodies")
        self.assertEqual((self.folder / "guide/agents.md").read_text(), "# Make clothes")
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

    def gcc_files(self):
        texts = {"COPYING3": "Test license", "COPYING.RUNTIME": "Test exception"}
        digests = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()}
        for name, text in texts.items():
            self.write("gcc/" + name, text + "\n")
        self.enterContext(mock.patch.dict(os.environ, GCC_LICENSE_DIR=str(self.root / "gcc")))
        self.enterContext(mock.patch.dict(package.GCC_LICENSES, digests))
        return self.root / "gcc"

    def test_single_target_manifest_binary_licenses_and_zip_paths(self):
        for platform, library in package.LIBRARIES.items():
            self.write("designblender/" + library.as_posix(), platform)
        gcc = self.gcc_files()
        for platform, library in package.LIBRARIES.items():
            with self.subTest(platform=platform):
                folder = self.folder / platform
                name = package.stage(self.root, folder, self.eigen, platform)
                self.assertEqual(name, f"designblender-1.2.3-{platform}.zip")
                self.assertEqual(list((folder / "solver/bin").iterdir()), [folder / library])
                self.assertEqual((folder / library).read_text(), platform)
                self.assertEqual((folder / "licenses/CC0-1.0.txt").read_text(), "CC0 dedication")
                for notice in ("COPYING3", "COPYING.RUNTIME"):
                    staged = folder / "licenses/GCC" / notice
                    self.assertEqual(staged.exists(), platform == "linux-x64")
                    if staged.exists():
                        self.assertEqual(staged.read_bytes(), (gcc / notice).read_bytes())
                archive = self.root / name
                with zipfile.ZipFile(archive, "w") as zipped:
                    for path in folder.rglob("*"):
                        if path.is_file():
                            zipped.write(path, path.relative_to(folder))
                package.check_contents(archive, folder)
                check_package.check_archive(archive, platform)
        self.assertIn('platforms = ["macos-arm64"]', (self.root / "designblender/blender_manifest.toml").read_text())

    def test_missing_platform_solver_names_the_file(self):
        for platform in ("linux-x64", "windows-x64"):
            with self.subTest(platform=platform), self.assertRaisesRegex(FileNotFoundError, platform) as failure:
                package.stage(self.root, self.folder, platform=platform)
            self.assertIn(package.LIBRARIES[platform].name, str(failure.exception))

    def test_msvc_dependencies_with_spaces_and_non_ascii_names(self):
        folder = self.root / "msvc"
        (folder / "includes").mkdir(parents=True)
        path = self.eigen / "Eigen/日本語"
        path.write_text("// Copyright Müller\n#pragma once\n", encoding="utf-8")
        dep = {"Data": {"Includes": [str(path), str(self.header), str(self.root / "LICENSE")]}}
        (folder / "includes/moving_frame.cpp.json").write_text(json.dumps(dep), encoding="utf-8-sig")
        notice = package.eigen_notices(folder, self.eigen)
        self.assertIn("Eigen/日本語\n// Copyright Müller", notice)
        self.assertIn("Copyright Eigen authors", notice)
        self.assertNotIn("Our LICENSE", notice)

    def test_linux_needs_both_gcc_notices(self):
        self.write("designblender/solver/bin/designblender_solver.so", "Linux")
        (self.gcc_files() / "COPYING.RUNTIME").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "COPYING.RUNTIME"):
            package.stage(self.root, self.folder, self.eigen, "linux-x64")

    def test_gcc_headings_without_the_license_or_exception_are_rejected(self):
        source = self.gcc_files()
        for name, header in (("COPYING3", "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007"),
                             ("COPYING.RUNTIME", "GCC RUNTIME LIBRARY EXCEPTION\nVersion 3.1, 31 March 2009")):
            with self.subTest(name=name):
                original = (source / name).read_bytes()
                (source / name).write_text(header)
                with self.assertRaisesRegex(ValueError, name):
                    package.gcc_licenses(self.folder / name)
                (source / name).write_bytes(original)

    @unittest.skipUnless(os.name == "posix", "Unix build launcher")
    def test_release_subfolder_cannot_override_a_fresh_build(self):
        launcher = self.root / "scripts/build_native.sh"
        launcher.parent.mkdir()
        shutil.copy2(package.ROOT / "scripts/build_native.sh", launcher)
        library = "designblender_solver" + (".dylib" if sys.platform == "darwin" else ".so")
        self.write("build/native/Release/" + library, "old")
        cmake = self.write("tools/cmake", '#!/bin/sh\nif [ "$1" = --build ]; then\n'
                           f'  printf fresh > build/native/{library}\nfi\n')
        cmake.chmod(0o755)
        env = os.environ | {"PATH": str(cmake.parent) + os.pathsep + os.environ["PATH"]}
        subprocess.run([str(launcher)], cwd=self.root, env=env, check=True, capture_output=True)
        self.assertEqual((self.root / "designblender/solver/bin" / library).read_text(), "fresh")

    def test_stale_binaries_tests_caches_and_native_sources_are_left_out(self):
        for name in ("solver/bin/stale.dll", "solver/bin/stale.py", "tests/test_old.py",
                     "__pycache__/cached.py", ".hidden/tool.py", "core/cache.pyc", "solver/native.cpp",
                     "blender/fabric_pictures/notes.txt", "blender/drawing.jpg", "blender/other.blend"):
            self.write("designblender/" + name, "leave out")
        package.stage(self.root, self.folder, self.eigen)
        files = {p.relative_to(self.folder).as_posix() for p in self.folder.rglob("*") if p.is_file()}
        self.assertEqual(files, {"__init__.py", "solver/backend.py", MAC_LIBRARY.as_posix(),
                                 "blender/fabric_pictures/denim.jpg", "blender/mannequins.blend",
                                 "blender_manifest.toml", "LICENSE", "NOTICE", "licenses/CC0-1.0.txt",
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
        for path in (self.eigen / "COPYING.MPL2", self.root / "licenses/CC0-1.0.txt",
                     self.root / "designblender" / MAC_LIBRARY):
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


    def test_windows_rejects_wrong_machine_unexported_api_and_extra_dlls(self):
        header = "File Type: DLL\n  8664 machine (x64)"
        deps = "Dump of file solver.dll\n    KERNEL32.dll\n    api-ms-win-core-synch-l1-2-0.dll\n"
        exports = "  1 0 00001ABC dbs_version"
        def audit(h=header, d=deps, e=exports):
            with mock.patch.object(package.subprocess, "check_output", side_effect=[h, d, e]):
                package.audit_windows(Path("solver.dll"))
        audit()
        for overrides in (dict(h=header.replace("8664", "AA64")), dict(h=header.replace("DLL", "EXECUTABLE")),
                          dict(d=""), dict(e="dbs_other"),
                          dict(d=deps + "    MSVCP140.dll\n"), dict(d=deps + "    test/extra.dll\n")):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                audit(**overrides)

    def test_linux_rejects_wrong_machine_paths_runtime_and_new_glibc(self):
        header = "Class: ELF64\nType: DYN (Shared object file)\nMachine: Advanced Micro Devices X86-64"
        deps = " (NEEDED) Shared library: [libc.so.6]\n"
        versions = " Name: GLIBC_2.2.5  Flags: none\n Name: GLIBC_2.28  Flags: none"
        linked = "linux-vdso.so.1 (0x1)\nlibc.so.6 => lib/libc.so.6 (0x2)\nlib64/ld-linux-x86-64.so.2 (0x3)"
        def audit(h=header, d=deps, v=versions, l=linked):
            with mock.patch.object(package.subprocess, "check_output", side_effect=[h, d, v, l]):
                package.audit_linux(Path("solver.so"))
        audit()
        for overrides in (dict(h=header.replace("X86-64", "AArch64")), dict(d=deps + "(RUNPATH)"),
                          dict(d=deps + "(RPATH)"), dict(d=deps + "(NEEDED) Shared library: [libstdc++.so.6]"),
                          dict(v=""), dict(v=versions + "\n Name: GLIBC_2.34"), dict(v="Name: GLIBC_PRIVATE"),
                          dict(l="libc.so.6 => not found"), dict(l=linked + "\nlibgcc_s.so.1 => libgcc_s.so.1")):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                audit(**overrides)


class InstalledPackageTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))

    def blender(self, code=0, output=""):
        process = mock.MagicMock(returncode=code)
        process.__enter__.return_value = process
        process.communicate.return_value = (output, None)
        return process

    def test_only_advancing_steps_extend_the_smoke_check(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            child = self.blender()
            steps = iter(("panels 189", "panels 787", "comparison 210", "Add 600"))

            def communicate(timeout):
                self.assertGreater(timeout, 0)
                progress = next(steps, None)
                if progress is None:
                    return "finished", None
                (path / "steps").write_text(progress)
                raise subprocess.TimeoutExpired(["blender"], timeout)

            child.communicate.side_effect = communicate
            with mock.patch.object(check_package.subprocess, "Popen", return_value=child):
                self.assertEqual(check_package.run_blender(["blender"], path, {}, watch_steps=True), "finished")
            child.kill.assert_not_called()

    def test_stalled_install_drape_and_shutdown_are_stopped(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "steps").write_text("Add 900")
            for watch in (False, True):
                with self.subTest(watch=watch):
                    child = self.blender()
                    timeout = subprocess.TimeoutExpired(["blender"], 180)
                    child.communicate.side_effect = [timeout] * (2 if watch else 1) + [("stalled", None)]
                    with mock.patch.object(check_package.subprocess, "Popen", return_value=child):
                        with self.assertRaises(subprocess.TimeoutExpired):
                            check_package.run_blender(["blender"], path, {}, watch_steps=watch)
                    child.kill.assert_called_once_with()
                    self.assertEqual(child.communicate.call_args, mock.call())

    def test_profile_overrides_and_source_import_paths_are_removed(self):
        with mock.patch.dict("os.environ", {"BLENDER_USER_RESOURCES": "/real", "BLENDER_USER_CONFIG": "/real/config",
                                           "BLENDER_USER_SCRIPTS": "/real/scripts", "PYTHONPATH": "/source",
                                           "PYTHONHOME": "/python", "PATH": "/bin"}, clear=True):
            env = check_package.profile_environment(Path("/throwaway"), "macos-arm64")
        self.assertEqual(env, {"BLENDER_USER_RESOURCES": str(Path("/throwaway")), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"})

    def test_wrong_platform_library_and_manifest_rejected_before_install(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "test.zip"
            for platform, files in (("linux-x64", ["solver.dll"]), ("windows-x64", ["designblender_solver.so"]),
                                    ("linux-x64", ["designblender_solver.so", "stale.dll"])):
                with self.subTest(platform=platform, files=files):
                    with zipfile.ZipFile(archive, "w") as zipped:
                        zipped.writestr("blender_manifest.toml", f'platforms = ["{platform}"]')
                        for name in files:
                            zipped.writestr("solver/bin/" + name, "library")
                    with self.assertRaisesRegex(ValueError, "linux-x64"):
                        check_package.check_archive(archive, "linux-x64")

    def test_standalone_check_refuses_any_extra_solver_file(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "test.zip"
            for target, extra in (("linux-x64", "libstdc++.so.6"), ("windows-x64", "old.pyd"),
                                  ("macos-arm64", "subfolder/old")):
                with self.subTest(extra=extra):
                    with zipfile.ZipFile(archive, "w") as zipped:
                        zipped.writestr("blender_manifest.toml", f'platforms = ["{target}"]')
                        zipped.writestr(package.LIBRARIES[target].as_posix(), "library")
                        zipped.writestr("solver/bin/" + extra, "old")
                    with self.assertRaisesRegex(ValueError, target):
                        check_package.check_archive(archive, target)

    def test_windows_and_linux_use_system_paths_and_skip_quarantine(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "test.zip"
            for target in ("windows-x64", "linux-x64"):
                with self.subTest(target=target), zipfile.ZipFile(archive, "w") as zipped:
                    zipped.writestr("blender_manifest.toml", f'platforms = ["{target}"]')
                    zipped.writestr(package.LIBRARIES[target].as_posix(), "library")
                done = self.blender(output="PACKAGE SMOKE PASSED\nBlender quit")
                with mock.patch.dict("os.environ", SYSTEMROOT="Windows", LD_LIBRARY_PATH="developer"), \
                        mock.patch.object(check_package.subprocess, "Popen", return_value=done) as run:
                    check_package.verify("blender", archive, target)
                self.assertEqual(run.call_count, 3)
                self.assertEqual(done.communicate.call_args_list, [mock.call(timeout=180)] * 3)
                for call in run.call_args_list:
                    self.assertEqual(call.args[0][0], "blender")
                    env = call.kwargs["env"]
                    self.assertNotIn("LD_LIBRARY_PATH", env)
                    if target == "windows-x64":
                        self.assertEqual(env["PATH"].split(os.pathsep), [str(Path("Windows/System32")), "Windows"])
                    else:
                        self.assertEqual(env["PATH"], "/usr/bin:/bin:/usr/sbin:/sbin")

    def test_exit_failures_and_incomplete_smoke_runs_fail_the_package(self):
        good = self.blender()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        archive = Path(temporary.name) / "package.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("blender_manifest.toml", 'platforms = ["macos-arm64"]')
            zipped.writestr(MAC_LIBRARY.as_posix(), "library")
        for code, output in ((1, "PACKAGE SMOKE PASSED\nBlender quit"), (0, "Blender quit"),
                             (0, "PACKAGE SMOKE PASSED"), (0, "Traceback (most recent call last)")):
            with self.subTest(code=code, output=output):
                smoke = self.blender(code, output)
                with mock.patch.object(check_package.subprocess, "run") as run, \
                        mock.patch.object(check_package.subprocess, "Popen", side_effect=[good, good, smoke]):
                    with self.assertRaises((RuntimeError, subprocess.CalledProcessError)):
                        check_package.verify("blender", archive, "macos-arm64")
                    self.assertEqual(run.call_args_list[0].args[0][:3],
                                     ["/usr/bin/xattr", "-w", "com.apple.quarantine"])
