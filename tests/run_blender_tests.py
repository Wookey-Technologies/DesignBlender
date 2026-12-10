# SPDX-License-Identifier: Apache-2.0
"""Discover or run tests in one isolated process. Started by scripts/test.sh."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def cases(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from cases(test)
        else:
            yield test


def discover(folder, files):
    loader = unittest.TestLoader()
    suite, found = unittest.TestSuite(), {}
    for name in files:
        tests = loader.discover(str(folder), pattern=name)
        if loader.errors:
            raise ValueError("\n".join(loader.errors))
        found[name] = sorted(test.id() for test in cases(tests))
        if not found[name]:
            raise ValueError(f"No tests found in {name}")
        suite.addTests(tests)
    return suite, found


@contextmanager
def solver_threads(count):
    if count == "auto":
        yield
        return
    from designblender.solver import sansar_clothfit
    if sansar_clothfit.unavailable():
        yield
        return
    library = sansar_clothfit._load()
    create = library.dbs_create
    # Only the tests request this count; the add-on keeps its own default.
    with mock.patch.object(library, "dbs_create", lambda ignored: create(int(count))):
        yield


class TimedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.times = {}

    def startTest(self, test):
        super().startTest(test)
        self.began = time.perf_counter()

    def stopTest(self, test):
        self.times[test.id()] = time.perf_counter() - self.began
        super().stopTest(test)


def main(arguments):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("core", "blender"), default="blender")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--threads", default="1")
    parser.add_argument("files", nargs="*")
    args = parser.parse_args(arguments)
    folder = ROOT / "tests" / args.kind
    files = args.files or sorted(path.name for path in folder.glob("test_*.py"))
    suite, found = discover(folder, files)
    report = dict(files=found)
    success = bool(found)
    if not args.list:
        with solver_threads(args.threads):
            result = unittest.TextTestRunner(verbosity=2, resultclass=TimedResult).run(suite)
        expected = sum(map(len, found.values()))
        success = result.wasSuccessful() and result.testsRun == expected and expected > 0
        report.update(successful=success, ran=result.testsRun, skipped=len(result.skipped), tests=result.times)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if success else 1


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(arguments))
