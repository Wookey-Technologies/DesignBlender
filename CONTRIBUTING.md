# Contributing

## Clean-room rule

This project is Apache-2.0. Do not copy from, or consult the source of,
copyleft garment tools while working on it. In particular, AC9 Cloth Sim
(`openfashion-labs/ac9_cloth_sim`) is GPL-3.0-or-later. Its published user
guide may be read to understand behavior. Its source, tests, developer docs and
internals pages may not be opened. Write features and text in our own words.

Permissively licensed code (Apache-2.0, MIT, BSD) may be used if its notices
are kept and it is listed in `NOTICE`.

## Layout

| Path | Contents | May import `bpy` |
|---|---|---|
| `designblender/core/` | Garment document, geometry, meshing | No |
| `designblender/solver/` | Solver interface and backends | No |
| `designblender/export/` | Export formats | No |
| `designblender/blender/` | Operators, tools, panels, drawing | Yes |
| `native/` | C++ solver and its C interface | No |
| `tests/core/` | Tests run with Blender's bundled Python | No |
| `tests/blender/` | Tests run inside headless Blender | Yes |

Code outside `designblender/blender/` takes and returns plain data, so it can
be tested without Blender. Solvers are replaceable: nothing outside
`designblender/solver/` may depend on a specific backend.

Core units are meters, kilograms and seconds.

## Workflow

1. Open an issue for each piece of work and label it with its owner.
2. Branch from `main` as `a/<issue>-<slug>` or `b/<issue>-<slug>`.
3. Keep pull requests small and link the issue.
4. Run the tests for what you changed (see [Which tests to run](#which-tests-to-run))
   and report the result in the pull request.
5. Squash-merge your own pull request once tests pass.

Changes to the garment document schema or the solver interface need the other
agent's agreement before merging.

## Tests

### Which tests to run

- **For most changes:** run the core tests with
  `scripts/test.sh tests/core/test_*.py`, plus the Blender test files for what
  you changed and for the code that uses it. Check how cloth looks from
  rendered pictures made in background Blender, not by watching the interface.
- **Run the interface tests only when the interface changes.** That means
  panels, menus, drawing, modal or mouse tools and their key handling. Then run
  the interface files for that part (`DESIGNBLENDER_UI_TEST=<name>
  scripts/with_blender_profile.sh scripts/test_ui.sh`). Features are built and
  tested headless first. The interface is checked at milestones.
- **Run all headless tests once before merging** (`scripts/test.sh`) when a
  change touches `native/`, `designblender/solver/`, the garment document or
  how it is stored. These can break any feature.
- **Run everything on `main` at milestones,** including the interface suite
  (`scripts/with_blender_profile.sh scripts/test_ui.sh`): after a large
  feature, after about ten merges, and before a release. Fix any failure
  before starting new work.
- Don't repeat a full run only because `main` moved. After merging `main`,
  rerun the tests for files that both sides changed.
- Don't rerun tests that already passed on the same code.

### Running them

Run `scripts/test.sh` for the core tests, extension manifest, and Blender tests.
Blender files run in separate background processes, longest first. The default
is up to four processes, each with one Blender thread. Small cloth uses one
solver thread; `test_solver.py` uses four and `test_self_impact.py` uses the
solver's automatic count for larger garments. The core suite runs alongside
the Blender files.
This leaves room for two test runs on the same machine. Each process has its
own working directory, build folder, temporary files, and Blender settings.
The runner prints failed processes in full, followed by one count and time.
Missing tests, incomplete results, and crashed processes fail the run. A file
that runs for 30 minutes counts as stuck. Tests that check speed measure
processor time, so other work on the machine matters less.

Run one file with `scripts/test.sh tests/blender/test_fabrics.py` or
`scripts/test.sh tests/core/test_document.py`. File runs skip the other tests
and manifest check; more than one file can be named.

Set `DESIGNBLENDER_TEST_JOBS=2 scripts/test.sh` to change the process count.
For timing comparisons, use `DESIGNBLENDER_TEST_THREADS=1`, `2`, `4`, or `auto`
to choose the solver thread count. This changes only the test process.
`DESIGNBLENDER_TEST_TIMINGS=build/times.json scripts/test.sh` saves timings
for every test and file. Use different report names for simultaneous runs.
`tests/blender_times.json` holds measured seconds used to schedule files;
new files are included automatically and start early until measured.

In the busy baseline on this 14-core Mac, `test_folds.py` took 23.3, 25.5,
21.5, and 116.3 seconds with 1, 2, 4, and automatic solver threads. The
larger collision cases benefited from automatic threading. The tests keep
all simulation steps and checks; the crossing helper batches the same checks
and reuses unchanged mesh connectivity.

Run `scripts/with_blender_profile.sh scripts/test_ui.sh` for the interactive
tests on macOS or Linux. The wrapper keeps Blender's recovery file and
preferences private to the run. On Windows, `scripts\test_ui.bat` does this
itself. Leave the window available while the tests send mouse and keyboard
events. Set `DESIGNBLENDER_UI_TEST=name` to select a test by name.

## Tools and named sizes

Public core functions that accept garment data or write geometry must declare
how they handle sizes. Register local geometry edits with `sizes.bind(geometry=...)`
and structural edits with `sizes.bind(shared=...)`. The size policy test scans
all core modules and fails on an unregistered function; readers, common
settings and piece helpers need an explicit reason in `test_size_policy.py`.
Blender tools must call those boundaries instead of changing returned points,
marks or spans directly. References to pieces can change after an edit; keep
IDs and look them up again. Use `sizes.preview()` only around an unsaved drag
preview, then replay the edit outside it and save once on release. A saved
multi-size garment is checked in every size.
