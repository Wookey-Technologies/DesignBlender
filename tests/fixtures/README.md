# Any-avatar reference

`male_cut.npz` contains only positions and triangle indices from the male
collision OBJ in `sansar`, branch `origin/codex/blender-clothing`, at
`Plans/BlenderClothing/fixtures/any-avatar/male_body_collision.obj`.
The source SHA-256 is
`1804c423bab4a4acb168e93b34fb0d585becac2a2a67358e09e1b051711652df`.

`tests/measure_any_avatar.py` reads that Git object without changing the Sansar
checkout, deletes vertices above Z = 1.53 m or beyond X = ±0.70 m (head and
hands), and writes this compressed fixture. It has 18,859 vertices and 37,630
triangles. Tests need no access to the Sansar checkout.

The branch's other tracked any-avatar fixtures are a case manifest and two
waist measurement JSON files. Its referenced long-neck and gorilla GLBs are
not tracked there; the tests construct a four-legged, long-necked mesh.
