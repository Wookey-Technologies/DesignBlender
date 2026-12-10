# Small pattern details: issue #38

Measured on macOS arm64, Blender 5.3.1, with the existing native solver library.
The baseline was `5bfb960`. No solver settings or native sources were changed.

## Patterns and method

`tests/small_details.py` defines 30 by 40 cm panels: a plain rectangle, a corner
clipped 3 mm along each side, 12 cm deep open darts at 10/15/20 degrees, a bodice
with curved armhole and neckline, a 3 mm straight edge beside a long edge, and
a 4 mm wide by 3 mm deep notch-like step. Darts are left unsewn to isolate the
collision limit from sewing motion. Fabric is the document's default.

Free fall starts flat, without a body, floor or pins. Every vertex's fall after
60 steps of 1/120 s is compared with `test_free_fall`'s drag recurrence:
`speed = speed * 0.985 + 9.81 / 120`. Its exact accumulated fall is
**0.946937145155 m**. The table gives the mean; the machine-readable report
also includes the minimum and maximum, since these panels bend during falling.

For body drape, the 20 mm mesh hangs from its upper 10 mm, initially tilted
0.35 radians away from an ellipsoid with radii (160, 120, 350) mm. The same
mesh, body, pins and initial pose are run at 1/120 s and at 1/480 s. Each run
ends after three consecutive one-second intervals with every vertex moving
less than 0.5 mm per interval, with a 120 s limit. All reported runs reached
that condition. This measures a stable result, not a unique physical solution.
RMS and maximum differences compare corresponding vertices in 3D.

## Results

| Pattern | Fall at 20 mm (m) | Fall at 10 mm (m) | Drape RMS / max difference (mm) | Steps: normal / reference |
|---|---:|---:|---:|---:|
| Plain | 0.946937 | 0.946937 | 4.792 / 12.689 | 2400 / 10080 |
| Clipped corner | 0.305640 | 0.218804 | 9.539 / 23.428 | 2880 / 10560 |
| 10 degree dart | 0.260024 | 0.170804 | 2.210 / 5.819 | 6360 / 10080 |
| 15 degree dart | 0.282932 | 0.173153 | 1.445 / 4.410 | 6960 / 10080 |
| 20 degree dart | 0.275297 | 0.173552 | 1.133 / 3.461 | 4440 / 10080 |
| Armhole and neckline | 0.946937 | 0.946937 | 34.026 / 107.076 | 5040 / 15840 |
| Short edge beside long edge | 0.309507 | 0.220176 | 8.543 / 20.483 | 2640 / 10560 |
| Notch-like step | 0.270718 | 0.200073 | 22.768 / 53.989 | 1680 / 16800 |

The small-detail fall values were identical before and after the change. The
curved bodice previously could not start: float rounding made an almost
collinear shoulder triangle with a height of only about 0.00001 mm. Its result
in the table is after filtering that artifact, including the body comparison.

The darts mainly need more steps in this setup; their drapes agree more closely
than the plain panel. The clipped corner, short edge and step do not establish
that only settling time changes. The curved bodice falls freely yet has the
largest drape difference, so free fall alone is not a test of final fit. Friction,
fold history and time-step sensitivity remain possible causes; the slower run
is a comparison, not ground truth.

## Decision

Remove only faces thinner than the triangulator's existing 0.0001 mm tolerance
in the Blender triangulation adapter. No samples or outline points are moved.
The core still checks that every outline segment survives. Tests cover the
shoulder's mesh quality, free fall, unchanged seam samples and drape transfer
after remeshing. The quality and free-fall regressions fail without this fix.

Do not simplify real details to hide the collision limit. The clipped corner's
required endpoints are 4.243 mm apart, inside the 8.485 mm search radius at
20 mm spacing and the 4.922 mm radius at 10 mm spacing. The short edge is only
3 mm long. Keeping those endpoints cannot give them normal mesh spacing.

The first samples across the 10/15/20 degree dart openings are respectively
3.500/5.266/7.053 mm apart at 20 mm spacing, and 1.750/2.633/3.527 mm at 10 mm.
Their search radii are about 8.0–8.2 mm and 4.7 mm. Even though the triangles
have minimum heights of 9.5–10.8 mm and 4.9–5.3 mm, opposing dart samples still
limit motion. Improving triangle angles will not remove that proximity. No
special dart sampling, seam changes or solver-radius changes were added.

This is a limited meshing fix and a recorded solver limitation, not a general
resolution of slow small details or time-step-dependent drape.

## Reproduce

Run from the worktree, with the native library built:

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
  --python-exit-code 1 --python tests/measure_small_details.py
```

It writes `build/small-details/measurements.json` and both drapes for each case
as `.npz` files. Free-fall values can vary slightly with the initial placement;
the benchmark uses the same centered pose as the baseline measurements.
The body comparison uses 20 mm spacing only. Sewn narrow darts, other fabrics,
real scanned bodies and other solver backends were not measured.
