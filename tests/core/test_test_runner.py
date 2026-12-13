# SPDX-License-Identifier: Apache-2.0
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from scripts import run_tests
import run_blender_tests as worker


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.addCleanup(sys.modules.pop, "test_coupon", None)

    def write(self, source):
        (self.folder / "test_coupon.py").write_text(source)

    def test_inventory_and_completed_tests_include_skips_and_timings(self):
        self.write("import unittest\nclass Coupon(unittest.TestCase):\n"
                   " def test_good(self): pass\n"
                   " @unittest.skip('unavailable')\n def test_skipped(self): pass\n")
        suite, found = worker.discover(self.folder, ["test_coupon.py"])
        self.assertEqual(len(found["test_coupon.py"]), 2)
        result = unittest.TextTestRunner(stream=io.StringIO(), resultclass=worker.TimedResult).run(suite)
        self.assertEqual(sorted(result.times), found["test_coupon.py"])
        self.assertTrue(all(seconds >= 0 for seconds in result.times.values()))
        self.assertEqual((result.testsRun, len(result.skipped)), (2, 1))

    def test_empty_file_and_import_error_are_failures(self):
        for source, message in (("", "No tests"), ("raise RuntimeError('broken import')", "broken import")):
            with self.subTest(source=source):
                self.write(source)
                sys.modules.pop("test_coupon", None)
                with self.assertRaisesRegex(ValueError, message):
                    worker.discover(self.folder, ["test_coupon.py"])

    def test_solver_thread_override_leaves_auto_alone_and_restores_create(self):
        create = mock.Mock(return_value="session")
        library = type("Library", (), {})()
        library.dbs_create = create
        backend = type("Backend", (), {"unavailable": lambda: None, "_load": lambda: library})
        with mock.patch.dict(sys.modules, {"designblender.solver.sansar_clothfit": backend}), \
             mock.patch("designblender.solver.sansar_clothfit", backend, create=True):
            with worker.solver_threads("auto"):
                self.assertIs(library.dbs_create, create)
            for count in (1, 2, 4):
                with worker.solver_threads(str(count)):
                    self.assertEqual(library.dbs_create(0), "session")
                    create.assert_called_with(count)
                self.assertIs(library.dbs_create, create)


def fake_blender(script):
    if sys.platform == "win32":
        launcher = script.with_suffix(".bat")
        launcher.write_text(f'@echo off\n"{sys.executable}" "{script}" %*\nexit /b %errorlevel%\n')
        return launcher
    script.chmod(0o755)
    return script


class RunnerTest(unittest.TestCase):
    def test_ui_launcher_preserves_recovery_and_uses_the_chosen_blender(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recovery = root / "quit.blend"
            recovery.write_text("previous session")
            report = root / "profile.json"
            blender = root / "custom blender"
            blender.write_text("#!" + sys.executable + "\n"
                               "import json, os, pathlib\n"
                               "temp = pathlib.Path(os.environ['TEMP'])\n"
                               "(temp / 'quit.blend').write_text('test scene')\n"
                               "keys = ('TEMP', 'TMP', 'TMPDIR', 'BLENDER_USER_RESOURCES', 'BLENDER_USER_CONFIG')\n"
                               "paths = [os.getenv(k) for k in keys]\n"
                               "pathlib.Path(os.environ['PROFILE_LOG']).write_text(json.dumps(paths))\n"
                               "print('UI TESTS PASSED')\n")
            env = os.environ | dict(BLENDER=str(fake_blender(blender)), PROFILE_LOG=str(report),
                                    TEMP=folder, TMP=folder, TMPDIR=folder, BLENDER_USER_RESOURCES=folder,
                                    BLENDER_USER_CONFIG=folder)
            if sys.platform == "win32":
                command = [str(run_tests.ROOT / "scripts/test_ui.bat")]
            else:
                guide = (run_tests.ROOT / "native/PACKAGING.md").read_text(encoding="utf-8")
                recipe = guide.split("```sh\n")[1].split("```")[0]
                selection = next(line for line in recipe.splitlines() if line.startswith("export BLENDER="))
                launcher = next(line for line in recipe.splitlines() if line.endswith("scripts/test_ui.sh"))
                command = ["sh", "-ec", selection + "\n" + launcher]
            result = subprocess.run(command, cwd=run_tests.ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(recovery.read_text(), "previous session")
            temp, tmp, tmpdir, resources, config = json.loads(report.read_text())
            self.assertEqual(temp, tmp)
            self.assertEqual(temp, tmpdir)
            self.assertTrue(Path(resources).is_relative_to(temp))
            self.assertTrue(config is None or Path(config).is_relative_to(temp))
            self.assertFalse(Path(temp).exists())

    @unittest.skipUnless(sys.platform == "win32", "Windows UI launcher")
    def test_windows_ui_launcher_keeps_only_failed_logs(self):
        cases = (
            ("print('UI TESTS PASSED')", 0, "UI TESTS PASSED"),
            ("print('UI TESTS PASSED'); sys.exit(1)", 1, "UI TESTS PASSED"),
            ("raise RuntimeError('early error')", 1, "RuntimeError: early error"),
            ("print('no completion marker')", 1, "no completion marker"),
            ("print('Traceback'); print('UI TESTS PASSED')", 1, "Traceback"),
        )
        for code, status, message in cases:
            with self.subTest(code=code), tempfile.TemporaryDirectory() as folder:
                root = Path(folder) / "checkout with spaces"
                launcher = root / "scripts/test_ui.bat"
                launcher.parent.mkdir(parents=True)
                launcher.write_bytes((run_tests.ROOT / "scripts/test_ui.bat").read_bytes())
                blender = root / "fake blender"
                blender.write_text("import sys\nprint(' '.join(sys.argv[1:]), flush=True)\n" + code + "\n")
                env = os.environ | {"BLENDER": str(fake_blender(blender))}
                result = subprocess.run([str(launcher)], cwd=root, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                self.assertIn("--python-exit-code 1 --python tests/ui/run.py", result.stdout)
                remaining = list((root / "build").iterdir())
                if status:
                    log, = remaining
                    self.assertIn(str(log), result.stdout)
                    self.assertIn(message, log.read_text())
                else:
                    self.assertEqual(remaining, [])

    @unittest.skipUnless(os.name == "posix", "Linux install command")
    def test_linux_standalone_command_respects_blender_outside_path(self):
        guide = (run_tests.ROOT / "native/PACKAGING.md").read_text(encoding="utf-8")
        command = guide.split("```sh\n")[2].split("```")[0]
        with tempfile.TemporaryDirectory() as folder:
            blender = Path(folder) / "custom blender"
            blender.write_text('#!/bin/sh\nprintf "%s " "$@"\n')
            blender.chmod(0o755)
            output = subprocess.check_output(["sh", "-ec", command], env=os.environ | {"BLENDER": str(blender)},
                                             text=True)
            self.assertIn("--python scripts/check_package.py -- linux-x64", output)

    def test_python_probe_must_finish_successfully_before_running_tests(self):
        with tempfile.TemporaryDirectory() as folder:
            blender = Path(folder) / "blender"
            blender.write_text("#!" + sys.executable + "\n"
                               "import sys\nprint('PYTHON_PREFIX=' + sys.prefix)\n"
                               "print('Python probe crashed')\nsys.exit(7)\n")
            blender = fake_blender(blender)
            runner = "test.bat" if sys.platform == "win32" else "test.sh"
            process = subprocess.run([str(run_tests.ROOT / "scripts" / runner), "tests/core/test_document.py"],
                                     env=os.environ | {"BLENDER": str(blender)}, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0, process.stdout)
            self.assertIn("Python probe crashed", process.stdout + process.stderr)

    def test_small_coupons_and_large_cloth_use_measured_counts_with_an_override(self):
        self.assertEqual(run_tests.solver_threads("test_folds.py", ""), "1")
        self.assertEqual(run_tests.solver_threads("test_self_impact.py", ""), "auto")
        self.assertEqual(run_tests.solver_threads("test_solver.py", ""), "4")
        for count in ("1", "2", "4", "auto"):
            self.assertEqual(run_tests.solver_threads("test_solver.py", count), count)
            self.assertEqual(run_tests.solver_threads("test_folds.py", count), count)

    def test_longest_files_start_first_and_new_files_are_included(self):
        files = ["test_short.py", "test_new.py", "test_long.py"]
        self.assertEqual(run_tests.longest_first(files, {"test_short.py": 1, "test_long.py": 12}),
                         ["test_long.py", "test_new.py", "test_short.py"])

    def test_completed_ids_and_count_must_match_independent_inventory(self):
        expected = ["Coupon.test_a", "Coupon.test_b"]
        good = dict(successful=True, ran=2, tests=dict.fromkeys(expected, 0.01), skipped=0)
        self.assertIsNone(run_tests.check_result(good, expected))
        for changes in (dict(ran=1), dict(ran=0, tests={}), dict(tests={"Coupon.test_a": 0.01}),
                        dict(tests={"Coupon.test_a": 0.01, "Coupon.test_wrong": 0.01}),
                        dict(successful=False)):
            with self.subTest(changes=changes):
                self.assertIsNotNone(run_tests.check_result(good | changes, expected))

    def test_invalid_settings_and_missing_file_do_not_fall_back_to_full_suite(self):
        for settings in ({"DESIGNBLENDER_TEST_JOBS": "0"}, {"DESIGNBLENDER_TEST_JOBS": "many"},
                         {"DESIGNBLENDER_TEST_THREADS": "-1"}, {"DESIGNBLENDER_TEST_THREADS": "257"}):
            with self.subTest(settings=settings), mock.patch.dict(os.environ, settings):
                with self.assertRaises(ValueError):
                    run_tests.settings()
        with self.assertRaises(ValueError):
            run_tests.select_files(["tests/blender/test_typo.py"])

    def test_processes_have_private_work_build_temp_and_blender_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            with run_tests.workspace(Path(folder), "first") as first, \
                 run_tests.workspace(Path(folder), "second") as second:
                for cwd, env in (first, second):
                    self.assertTrue((cwd / "build").is_dir())
                    for name in ("TMPDIR", "TMP", "TEMP", "BLENDER_USER_RESOURCES", "BLENDER_USER_CONFIG",
                                 "BLENDER_USER_DATAFILES", "BLENDER_USER_SCRIPTS", "BLENDER_USER_EXTENSIONS",
                                 "XDG_CACHE_HOME"):
                        self.assertTrue(Path(env[name]).is_relative_to(cwd), name)
                        self.assertTrue(Path(env[name]).is_dir(), name)
                self.assertNotEqual(first[0], second[0])

    def test_failures_crashes_missing_reports_and_bad_reports_print_full_output(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            script = base / "process.py"
            script.write_text("import pathlib, sys\n"
                              "print('full failure detail', flush=True)\n"
                              "pathlib.Path(sys.argv[1]).write_text(sys.argv[2])\n"
                              "sys.exit(int(sys.argv[3]))\n")
            good = dict(successful=True, ran=1, tests={"Coupon.test_a": .01}, skipped=0)
            for report, code in ((good, 0), (good, 1), (good, -9), ({}, 0), ("invalid", 0)):
                with self.subTest(report=report, code=code):
                    output = base / "result.json"
                    command = [sys.executable, str(script), str(output), json.dumps(report), str(code)]
                    result = run_tests.execute(command, base, output, ["Coupon.test_a"])
                    self.assertEqual(result.error is None, report == good and code == 0)
                    self.assertIn("full failure detail", result.output)
            result = run_tests.execute([sys.executable, "-c", "print('crashed')"], base,
                                       base / "missing.json", ["Coupon.test_a"])
            self.assertIsNotNone(result.error)
            self.assertIn("crashed", result.output)

    def test_timeouts_and_unavailable_executable_are_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            timeout = subprocess.TimeoutExpired(["blender"], 600, output=b"unfinished failure detail")
            with mock.patch.object(run_tests.subprocess, "run", side_effect=timeout):
                result = run_tests.execute(["blender"], path, path / "report.json", ["Coupon.test_a"])
            self.assertIsNotNone(result.error)
            self.assertEqual(result.output, "unfinished failure detail")
            result = run_tests.execute([str(path / "missing-blender")], path, path / "report.json")
            self.assertIsNotNone(result.error)

    def test_summary_reports_all_failures_and_manifest_process_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            tests = root / "tests/blender"
            tests.mkdir(parents=True)
            for name in ("test_a.py", "test_b.py"):
                (tests / name).touch()
            times = root / "times.json"
            times.write_text('{}')
            blender = root / "blender"
            blender.write_text("#!" + sys.executable + "\n"
                               "import json, os, pathlib, sys\n"
                               "args = sys.argv[1:]\n"
                               "if '--command' in args:\n"
                               " print('manifest detail'); sys.exit(int(os.environ['MANIFEST_EXIT']))\n"
                               "path = pathlib.Path(args[args.index('--report') + 1])\n"
                               "files = [a for a in args if a.startswith('test_') and a.endswith('.py')]\n"
                               "if '--list' in args:\n"
                               " report = dict(files={f: [f + '.test'] for f in files})\n"
                               "else:\n"
                               " print(files[0] + ' full failure detail')\n"
                               " report = dict(successful=False, ran=1, skipped=0, tests={files[0] + '.test': .01})\n"
                               "path.write_text(json.dumps(report))\n")
            blender = fake_blender(blender)
            with mock.patch.object(run_tests, "ROOT", root), mock.patch.object(run_tests, "TIMINGS", times), \
                 mock.patch.dict(os.environ, {"BLENDER": str(blender), "DESIGNBLENDER_TEST_JOBS": "2",
                                              "MANIFEST_EXIT": "1", "DESIGNBLENDER_TEST_TIMINGS": ""}):
                output = io.StringIO()
                with mock.patch("sys.stdout", output):
                    self.assertEqual(run_tests.main([]), 1)
                self.assertIn("manifest detail", output.getvalue())
                self.assertIn("FAILED: 2 tests, 0 skipped, 3 failed jobs", output.getvalue())
                for name in ("test_a.py", "test_b.py"):
                    self.assertIn(name + " full failure detail", output.getvalue())
                self.assertEqual(output.getvalue().count("FAILED:"), 1)

    def test_parallel_runs_do_not_reuse_reports_or_mix_failure_logs(self):
        # Exercise the scheduler with real overlapping child processes.
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            markers = base / "ready"
            markers.mkdir()
            script = base / "process.py"
            script.write_text("import json, pathlib, sys, time\n"
                              "key = sys.argv[2]\n"
                              "pathlib.Path(sys.argv[1], key).touch()\n"
                              "end = time.monotonic() + 5\n"
                              "while len(list(pathlib.Path(sys.argv[1]).glob('job-*'))) < 2:\n"
                              " if time.monotonic() > end: raise RuntimeError('did not overlap')\n"
                              " time.sleep(.005)\n"
                              "print(key + ' first\\n' + key + ' last')\n"
                              "pathlib.Path('result.json').write_text(json.dumps(dict(\n"
                              " successful=True, ran=1, tests={key: .01}, skipped=0)))\n")
            def job(key):
                with run_tests.workspace(base, key) as (cwd, env):
                    return run_tests.execute([sys.executable, str(script), str(markers), key], cwd,
                                             cwd / "result.json", [key], env=env)
            results = list(run_tests.parallel(["job-a", "job-b"], job, 2))
            self.assertEqual(len(results), 2)
            for key, result in results:
                self.assertIsNone(result.error, result.output)
                self.assertEqual(result.output.strip(), key + " first\n" + key + " last")


if __name__ == "__main__":
    unittest.main()
