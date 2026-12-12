# SPDX-License-Identifier: Apache-2.0
"""Run the core suite and schedule Blender files, longest first."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "tests/run_blender_tests.py"
TIMINGS = ROOT / "tests/blender_times.json"
SOLVER_THREADS = {"test_self_impact.py": "auto", "test_solver.py": "4"}


@dataclass
class JobResult:
    report: dict
    output: str
    error: str | None


def settings():
    jobs = int(os.environ.get("DESIGNBLENDER_TEST_JOBS", min(4, os.cpu_count() or 1)))
    threads = os.environ.get("DESIGNBLENDER_TEST_THREADS", "")
    if jobs < 1:
        raise ValueError("DESIGNBLENDER_TEST_JOBS must be at least 1")
    if threads not in ("", "auto") and not 1 <= int(threads) <= 256:
        raise ValueError("DESIGNBLENDER_TEST_THREADS must be auto or 1..256")
    return jobs, threads


def solver_threads(name, override):
    return override or SOLVER_THREADS.get(name, "1")


def select_files(arguments):
    selected = {"core": [], "blender": []}
    paths = [Path(name) for name in arguments] if arguments else sorted((ROOT / "tests").glob("*/test_*.py"))
    for path in paths:
        path = (ROOT / path).resolve()
        kind = path.parent.name
        if kind not in selected or path.parent != ROOT / "tests" / kind:
            if arguments:
                raise ValueError(f"Choose a test file in tests/core or tests/blender: {path}")
            continue
        if not path.is_file() or not path.match("test_*.py"):
            raise ValueError(f"Test file not found: {path}")
        if path.name not in selected[kind]:
            selected[kind].append(path.name)
    if not any(selected.values()):
        raise ValueError("No test files found")
    return selected


def longest_first(files, times):
    return sorted(files, key=lambda name: (-times.get(name, max(times.values(), default=0)), name))


@contextmanager
def workspace(parent, name):
    with tempfile.TemporaryDirectory(prefix=name + "-", dir=parent) as folder:
        cwd = Path(folder)
        env = os.environ.copy()
        for variable, directory in (
            ("TMPDIR", "tmp"), ("TMP", "tmp"), ("TEMP", "tmp"),
            ("BLENDER_USER_RESOURCES", "blender"), ("BLENDER_USER_CONFIG", "blender/config"),
            ("BLENDER_USER_DATAFILES", "blender/datafiles"), ("BLENDER_USER_SCRIPTS", "blender/scripts"),
            ("BLENDER_USER_EXTENSIONS", "blender/extensions"), ("XDG_CACHE_HOME", "cache"),
        ):
            path = cwd / directory
            path.mkdir(parents=True, exist_ok=True)
            env[variable] = str(path)
        (cwd / "build").mkdir()
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "tests")))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        yield cwd, env


def check_result(report, expected):
    if not expected:
        return "No tests found"
    if not report.get("successful"):
        return "Tests failed or the result is incomplete"
    if report.get("ran") != len(expected) or sorted(report.get("tests", {})) != sorted(expected):
        return f"Expected {len(expected)} tests; the completed tests do not match discovery"
    return None


def read_report(path, expected):
    report = json.loads(path.read_text())
    if not isinstance(report, dict):
        raise ValueError("The test report is not an object")
    if expected is None:
        files = report.get("files")
        if not isinstance(files, dict) or not all(
            isinstance(name, str) and isinstance(tests, list) and all(isinstance(t, str) for t in tests)
            for name, tests in files.items()
        ):
            raise ValueError("The discovery report has no test inventory")
    else:
        tests = report.get("tests")
        if (not isinstance(tests, dict)
                or not all(isinstance(name, str) and isinstance(seconds, (int, float))
                           and math.isfinite(seconds) and seconds >= 0 for name, seconds in tests.items())
                or not isinstance(report.get("successful"), bool)
                or not isinstance(report.get("ran"), int) or report["ran"] < 0
                or not isinstance(report.get("skipped"), int) or not 0 <= report["skipped"] <= report["ran"]):
            raise ValueError("The test report has no valid counts and timings")
    return report


def execute(command, cwd, report_path, expected=None, env=None):
    log = cwd / "output.log"
    try:
        with log.open("w") as stream:
            process = subprocess.run(command, cwd=cwd, env=env, stdout=stream,
                                     stderr=subprocess.STDOUT, timeout=1800)
    except subprocess.TimeoutExpired as error:
        output = log.read_text(errors="replace") or error.stdout or b""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        return JobResult({}, output, "Test process exceeded 30 minutes")
    except OSError as error:
        return JobResult({}, "", str(error))
    output = log.read_text(errors="replace")
    status = f"Process exited with status {process.returncode}" if process.returncode else None
    try:
        report = read_report(report_path, expected) if report_path else {}
    except (OSError, ValueError) as error:
        return JobResult({}, output, status or f"Missing or invalid test report: {error}")
    error = status
    if error is None and expected is not None:
        error = check_result(report, expected)
    return JobResult(report, output, error)


def parallel(items, job, count):
    with ThreadPoolExecutor(max_workers=count) as pool:
        pending = {pool.submit(job, item): item for item in items}
        for future in as_completed(pending):
            yield pending[future], future.result()


def main(arguments):
    began = time.perf_counter()
    jobs, threads = settings()
    selected = select_files(arguments)
    blender = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
    command = [blender, "-b", "--factory-startup", "-t", "1", "--python-exit-code", "1",
               "--python", str(WORKER), "--"]
    total = skipped = failed = 0
    measured = {"files": {}, "tests": {}}

    def record(name, result):
        nonlocal total, skipped, failed
        total += result.report.get("ran", 0)
        skipped += result.report.get("skipped", 0)
        tests = result.report.get("tests", {})
        measured["tests"].update({name.split("/")[0] + "/" + key: value for key, value in tests.items()})
        for test, seconds in tests.items():
            file = name.split("/")[0] + "/" + test.split(".")[0] + ".py"
            measured["files"][file] = measured["files"].get(file, 0) + seconds
        if result.error:
            failed += 1
            print(f"== {name}: {result.error}", flush=True)
            print(result.output, end="" if result.output.endswith("\n") else "\n", flush=True)

    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tests-", dir=ROOT / "build") as folder:
        parent = Path(folder)
        inventories = {}
        for kind, files in selected.items():
            if not files:
                continue
            with workspace(parent, "discover-" + kind) as (cwd, env):
                prefix = command if kind == "blender" else [sys.executable, str(WORKER)]
                result = execute([*prefix, "--kind", kind, "--list", "--report", str(cwd / "result.json"), *files],
                                 cwd, cwd / "result.json", env=env)
                found = result.report.get("files", {})
                if not result.error and (sorted(found) != sorted(files) or not all(found.values())):
                    result.error = "Discovery did not find tests in every selected file"
                if result.error:
                    record("discovery/" + kind, result)
                else:
                    inventories[kind] = found
        if not failed:
            if not arguments:
                with workspace(parent, "manifest") as (cwd, env):
                    record("manifest", execute([blender, "--factory-startup", "--command", "extension", "validate",
                                                str(ROOT / "designblender")], cwd, None, env=env))
            def job(name):
                with workspace(parent, name.replace("/", "-")) as (cwd, env):
                    if name == "core/all":
                        found = inventories["core"]
                        expected = [test for tests in found.values() for test in tests]
                        args = [sys.executable, str(WORKER), "--kind", "core", *found]
                    else:
                        file = name.split("/")[1]
                        expected = inventories["blender"][file]
                        args = [*command, file]
                    count = solver_threads(name.split("/")[1], threads)
                    return execute([*args, "--threads", count, "--report", str(cwd / "result.json")],
                                   cwd, cwd / "result.json", expected, env=env)
            times = json.loads(TIMINGS.read_text())
            files = longest_first(inventories.get("blender", {}), times)
            work = (["core/all"] if "core" in inventories else []) + ["blender/" + name for name in files]
            for name, result in parallel(work, job, jobs):
                record(name, result)
    elapsed = time.perf_counter() - began
    destination = os.environ.get("DESIGNBLENDER_TEST_TIMINGS")
    if destination:
        measured.update(elapsed=elapsed, ran=total, skipped=skipped, failed=failed, jobs=jobs,
                        threads=threads or {name: solver_threads(name, "") for name in selected["blender"]})
        Path(destination).write_text(json.dumps(measured, indent=2) + "\n")
    print(f"{'FAILED' if failed else 'PASSED'}: {total} tests, {skipped} skipped, {failed} failed jobs, {elapsed:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except ValueError as error:
        sys.exit(str(error))
