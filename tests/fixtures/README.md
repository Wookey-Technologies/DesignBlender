# Any-avatar reference

`male_cut.npz` was cut from Sansar's male avatar collision body and released
by Sansar under [CC0-1.0](../../licenses/CC0-1.0.txt). It contains only
positions and triangle indices for 18,859 vertices and 37,630 triangles.
Tests use this fixture directly.

To measure body preparation, run this from the repository root. Replace
`body.obj` after `--` with the path to a triangulated OBJ in meters, Z up.

```sh
Blender --background -t 1 --python-exit-code 1 --python tests/measure_any_avatar.py -- body.obj
```

The script saves timings for the full mesh and a generated sphere in
`build/any-avatar-times.json`. Check the exit status before reading the file.
A failed run can leave the previous results in place.

Only the original male T-pose OBJ also produces `build/male_cut.npz`. The
script removes vertices above Z = 1.53 m or beyond X = ±0.70 m to cut off
the head and hands. Other inputs leave this file alone. The checked-in
fixture is never overwritten. The original OBJ is not included. Its SHA-256
is `1804c423bab4a4acb168e93b34fb0d585becac2a2a67358e09e1b051711652df`.
