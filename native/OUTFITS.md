# Several garments together

Measured on 2026-12-11, Apple M4 Max, macOS arm64, Blender 5.3.1,
Release build with strict floating point. Only one benchmark ran at a time.

## What the profile found

The supplied `build/reviewer_outfit.py` was profiled before changing the
solver. `build/outfit-profile.txt` retains that run; `build/outfit-sample.txt`
contains the CPU sample. Contact searches dominated. A 360-step diagnostic
of Keep Still rebuilt its broad search 9,564 times and reused it once.
It also searched the same geometry separately for rest-near self bounds.

Combined outfits now retain a 2q broad band while each primitive travels at
most q/2. A missing pair cannot enter the q narrow band before a refresh.
The same 360 steps rebuild 1,232 times and reuse 8,333 times. Rest-near pairs
share that search, retaining their original vertex-then-edge constraint order.
Inclusive gather time fell from 42.8 to 21.0 seconds, and the separate
16.0-second rest-near search disappeared. These diagnostic times include
instrumentation and changing host load; the quiet timings below are separate.

Fully locked triangles are fixed BVH primitives. A fixed source visits only
moving targets, so fixed/fixed pairs create no candidates, forces, movement
constraints or crossing tests. The automatic worker budget counts movable
points. Layer placement queries prune whole branches without a lower layer,
instead of finding and rejecting their triangles afterward.

These changes opt in for combined garments through C API version 15.
Single garments retain their contact band, frozen-panel behavior and worker
budget. Reference comparisons cover untreated cloth and equal layers for
600 steps, plus a frozen-panel trajectory compared at every step.

## Real outfit

The original review fixture supplies a 1,204-point shirt and a 1,362-point
jacket at 25 mm spacing, with the same body and inputs for each comparison.
Automatic threads; shirt: 360 steps (gravity starts at 240); jacket runs:
1,100 steps (gravity starts at 700). Each call to `step` is timed separately;
checks and diagnostic getters are outside that interval.

| Run | Moving points | Mean ms/step | Last 120 ms/step | Mean endpoint contacts |
| --- | ---: | ---: | ---: | ---: |
| Shirt alone | 1,204 | 35.05 | 5.09 | 1,763 |
| Jacket alone | 1,362 | 93.38 | 110.05 | 1,534 |
| Jacket, shirt kept | 1,362 | 49.99 | 55.47 | 1,344 |
| Both moving | 2,566 | 100.72 | 107.63 | 5,065 |

Keep Still costs 0.54 times this jacket alone, meeting the 1.5-times target
with comparable contact density. Simulate Too costs 2.87 times the shirt
for 2.13 times the moving points, or 0.78 times the sum of separate runs.
Its mean endpoint contact count is 1.54 times the separate runs' sum. Geometry
and sewing trajectories differ when the shirt supports the jacket.

All final poses have zero body penetrations and zero crossings. The moving
shirt's largest displacement remains 57.8 mm: Simulate Too permits it to move.
The previously reported inside point was exterior by winding number. A folded,
zero-volume remesh sliver made its nearest pseudonormal point inward. Closed
body penetration findings now confirm the side by winding; a regression
checks both exterior roundoff and a real interior point.

The original review draft does not close all its seams, including when the
jacket runs alone. Its inputs were retained for the timing comparison. The
sewn examples below test completion separately.

## Dense parallel sheets

`tests/measure_outfit.py` uses 5,000-point sheets, 9 mm spacing, 4 mm initial
separation and a held top row. One solver thread, ten warm-up steps, three
repeats of 60 timed steps; medians of repeat means:

| Run | Points | Moving points | ms/step | Relative to one |
| --- | ---: | ---: | ---: | ---: |
| One sheet | 5,000 | 4,950 | 86.63 | 1.00 |
| Lower sheet kept | 10,000 | 4,950 | 100.40 | 1.16 |
| Both moving | 10,000 | 9,900 | 418.91 | 4.84 |

The earlier result was 97 to 1,026 ms. The two-moving-sheet cost fell by
2.45 times, but this deliberately close pair still costs more than twice one
sheet. A separate 70-step diagnostic counts 70 contact epochs for one sheet,
71 for Keep Still and 302 for both moving. Keep Still evaluates 23.6 million
closest-feature geometries; both moving evaluates 90.3 million. Relative cloth motion spends
separation certificates and requires more epochs; it cannot reuse the
one-moving-side fixed-cloth proof. Endpoint force counts alone do not measure
that work. This is a remaining dense-contact cost, not a promise that every
two-garment scene scales linearly.

## Worn examples

`tests/blender/test_worn_outfit.py` sews front and back panels at shoulders
and sides on a body with arms. Deep armholes let the seams close; the cropped
jacket and wider neckline expose the shirt. The same helper drapes a scarf
over a blanket on a four-legged body. Both Keep Still and Simulate Too must
close every seam, settle under gravity, remain outside the body, avoid
crossings and retain the authored outside material side wherever they touch.
Keep Still must preserve the lower garment's positions exactly.

Run `tests/render_outfit.py` in background Blender to reproduce front and back
views and `.blend` files under `build/outfit-*`. All eight views were inspected
at 25 mm top spacing and 40 mm blanket spacing.

Final verification: `scripts/test.sh` passed 1,527 tests, zero skipped, zero
failed jobs in 487.8 seconds, including both 600-step bitwise reference checks.
`scripts/test_ui.sh` passed all 242 tests (`UI TESTS PASSED`). Native build and
the separate frozen-panel 120-frame bitwise comparison also passed.
Other platforms and finer spacings were not benchmarked.
