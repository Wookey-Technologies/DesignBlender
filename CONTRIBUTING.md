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
4. Run `scripts/test.sh` and report the result in the pull request.
5. Squash-merge your own pull request once tests pass.

Changes to the garment document schema or the solver interface need the other
agent's agreement before merging.
