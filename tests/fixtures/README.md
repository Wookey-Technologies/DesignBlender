# Any-avatar reference

`male_cut.npz` was cut from Sansar's male avatar collision body and released
by Sansar under [CC0-1.0](../../licenses/CC0-1.0.txt). It contains only
positions and triangle indices for 18,859 vertices and 37,630 triangles.
Tests use this fixture directly.

To measure body preparation, run this from the repository root. Replace
`body.obj` after `--` with the path to a triangulated OBJ in meters, Z up.

```sh
Blender --background -t 1 --python tests/measure_any_avatar.py -- body.obj
```

The script times the full mesh and a generated sphere. It also cuts off the
head and hands of the reference T-pose by removing vertices above Z = 1.53 m
or beyond X = ±0.70 m. It writes `build/any-avatar-times.json` and
`build/male_cut.npz`, leaving the checked-in fixture untouched.

The original OBJ is not included. Its SHA-256 is
`1804c423bab4a4acb168e93b34fb0d585becac2a2a67358e09e1b051711652df`.
