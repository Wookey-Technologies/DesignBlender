# Held bands (issue #62)

Enabled spans select points by flat distance in their own pattern piece. Each
point carries one third of its incident triangles’ flat area. Its spring
coefficient is that area times stiffness in N/m³. Welded and overlapping
contributions add; density changes mass independently of support area.

## Geometry and continuation

Python maps the nearest span’s tangent through its starting mesh triangle into
3D, then crosses it with the cloth normal to get a transverse direction per
point. Targets follow the nearest body section in the plane through the
original point perpendicular to that direction. Clearance stays in the plane;
a missing section falls back to the nearest surface. Gravity is not consulted.

During sewing, springs damp transverse movement and allow sliding along the
band. Open seams use 16 local sweeps and at least 9.5 mm clearance for their
joining chord. Closed seams use the ordinary skin gap. Each free point anchors
to its surface target when within 3 mm and slower than 10 mm/s after closure;
a moving seam point cannot block quiet neighbors. Anchored springs damp all
axes. Frozen cloth keeps its locks and hand dragging takes priority.

Full starting positions and transverse directions are saved on the finished
mesh, keyed by garment, body and visible drape, including undo/redo. Height-only
records are not reused. There is no document schema change. Native ABI 7 adds
3D hold frames and vector gravity; the existing scalar gravity along Z remains.
Without a body, simulation follows the ordinary path with one warning.
Unmarked garments allocate no band buffers and bypass the added solves.

## Load balance and default

The former 52 mm skirt displacement was not a static spring calibration.
Pin force is exactly stiffness times area times displacement, without clamping
or rescaling. Four local Newton sweeps do not transfer the stiff garment’s
load into the soft band, especially near a joined seam. Closed marked garments
now receive a coupled Gauss–Newton refinement of the same energy after those
sweeps, including frozen boundaries and the existing movement certificates.
A spectral positive block shift makes marked solves and contact projection
independent of coordinate axes. Fine held meshes pay for the coupled solve.

Construction keeps its certified local path. Its seam springs are 100 times
the cloth membrane stiffness over 1 mm; closing and body contact add loads and
local solver error beyond hanging weight. The default is **3,000,000 N/m³**
(**675 N/m per 15 mm square**): 3.75 times the quoted upper value and one tenth
of the former default. This is a six-second construction/fit margin.

Controls on zero-ease reference denim at 800,000 N/m³ give 26.4 mm worst height
loss with gravity, 5.2 mm without gravity, and 3.8 mm without gravity or seams.
At 3,000,000, loaded 20/10 mm meshes finish around 4.2/4.1 mm. Height loss also
includes moving inward on a sloping starting panel, rather than just spring
extension. These are finite-time fits, not an equilibrium material calibration.

The isolated coupon is 45 cm long, density 0.4 kg/m², with exactly 3 cm of
support area, no body and no seams. Spring-weighted static sag must agree with
weight / total stiffness within 0.5%, with support speed below 0.01 mm/s:

| Stiffness (N/m³) | Expected | 20 mm spacing | 10 mm spacing |
| ---: | ---: | ---: | ---: |
| 300,000 | 0.1962 mm | 0.1962 mm | 0.1962 mm |
| 3,000,000 | 0.01962 mm | 0.01962 mm | 0.01962 mm |

Pattern sampling changes total support area; use the actual sum of spring
coefficients when checking balance.

## Checks and limits

`tests/native/holds.cpp` checks load balance, exact force, rotated targets,
damping and block shifts, anchoring, welding, frozen cloth and hand priority.
Small Blender fixtures cover 0/45/90/180-degree skirts with rotated gravity,
a single wrapped cuff on a horizontal arm, curved neckline, four-legged body’s
horizontal neck, distant bodies and continuation. Run `scripts/test.sh` and
`scripts/test_ui.sh` for the regular and GUI suites.

`tests/measure_held_bands.py` separately checks all 18 reference skirts at six
seconds: three fabrics, two spacings, three ease values, final sag below 5 mm
and no inside points at any sampled pose. It reads `build/male_body_collision.obj`
from Sansar’s `origin/codex/blender-clothing` branch, path
`Plans/BlenderClothing/fixtures/any-avatar/male_body_collision.obj`.
Final validation: all 18 closed, worst final sag 4.202 mm, and all 234 sampled
poses had zero inside points (minimum clearance 2.143 mm). Unmarked 10,071-point
fall and body-contact scenes remain bitwise identical to main. Measurement
output stays in `build/`; the CSV is not tracked.

Validation on 2026-12-10 passed 355 core tests, 273 Blender tests, manifest
validation and 96 GUI tests.

Only static bodies on macOS arm64 are exercised. Moving bodies, other platforms
and long-term wear are not established. Sansar v1 export still omits attachments,
keeps zero pin weights and warns for enabled exported bands.
