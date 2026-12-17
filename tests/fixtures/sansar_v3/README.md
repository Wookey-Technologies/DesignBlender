# SANSAR_cloth v3 fixtures

These are synthetic meshes written from scratch by `generate.py` using only
Python's standard library. They contain no Sansar body meshes, source code or
data files. The format is defined in [the draft spec](../../../docs/sansar-cloth-v3.md).

Run from the repository root with normal Python 3 or Blender's bundled Python:

```sh
python tests/fixtures/sansar_v3/generate.py
python tests/fixtures/sansar_v3/generate.py --check
```

The first command regenerates all eight GLBs and checks the saved bytes. The
second checks the existing files without writing, including byte-for-byte
agreement with the deterministic generator. Failures exit nonzero. No package
installation, Blender API, network access or external resources are needed.

| File | Expected result |
|---|---|
| `minimal.glb` | Pass. One 10 cm square, four particles, two triangles, one piece and one fabric; required fields only. |
| `full.glb` | Pass. Two adjacent 10 cm squares, eight cloth vertices, six particles, four cloth triangles, two fabrics and a rigid stud without UVs. Every optional extension field and `NORMAL` is present at least once. |
| `patch.glb` | Pass. The same squares with the diagonal fold removed. The enlarged stud takes its rotation from all four corners of the first square and its position from the original triangle. |
| `diamond_dart.glb` | Pass. The minimal square with its two sides sewn together as a dart with a shared tip at each end. |
| `invalid_unknown_field.glb` | `SANSAR_cloth: unknown field 'particleCounnt'` |
| `invalid_fractional_particle.glb` | `_SANSAR_PARTICLE[1]: expected an exact integer` |
| `invalid_seam_path.glb` | `seams[0].particles: 1 -> 3 is not a mesh edge` |
| `invalid_dart_tip.glb` | `seams[0]: only the first or last pair may be a dart tip, with rest length 0` |

The full example includes a welded seam with separate rest charts, folded
boundary stitches, an unordered fastening with a final shared dart tip, an
internal fold, body supports covering an area, user pins, a closed elastic
path, signed pressure, piece and garment layers, physical material values,
local rest scaling and exporter metadata. Its body ID is deliberately unknown
(`fixture-only-not-a-sansar-body`); its hash describes a synthetic square,
not a Sansar reference body. No body mesh is embedded.

The structural self-check decodes the actual saved GLB, checks the exercised
field sets and defaults, accessor types/counts/bounds, integer attributes,
particle topology and welding, decoded rest/draped triangles, material ranges,
seam/fold/elastic paths, dart tips, attachment weights and entry limits. It
checks optional-field coverage and required-only minimal fields. Each invalid
file has one intentional defect: an added unknown field, one float changed
from 1 to 1.5, a seam using the absent square diagonal (1, 3), or a diamond
dart whose middle pair joins a particle to itself. Repairing only that defect must pass the same check.

The self-check covers only the rules exercised by these examples.
The add-on checks these same files with its v3 reader. The stud in
`full.glb` supplies the [worked example](../../../docs/sansar-cloth-v3.md#worked-example).
Blender 5.3.1 imported all four valid files. It showed two triangles each
for the minimal square and dart, and four cloth triangles plus the separate
stud triangle for the full and patch examples. We haven't tested these files in the
Sansar client. The neural mesh builder
may still need its shared-edge agreement restriction relaxed to accept the
full example's different neighboring rest scales, which the spec permits.
