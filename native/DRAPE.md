# Fabric drape

## Check the bending first

Build with `scripts/build_native.sh` and run
`build/native/test_fabrics --cantilever`. The normal native test runs a
short subset. The sweep rotates the grain by 0° (weft along the strip),
45° and 90° (warp). This control uses equal bending rigidities and zero
buckling, so grain changes only the membrane response. The directional
and buckling comparisons in `tests/blender/test_fabrics.py` use the same
40 mm overhang on a square grid.

Two fixed rows clamp a 40 mm overhang. The small-deflection tip sag under
weight per area q is qL⁴/(8D), with bending rigidity D. Each root hinge
represents a full row of spacing h. A hinge i rows from the tip carries a
moment per width q(ih)²/2. Multiplying its rotation by the lever arm ih
and summing gives qL²(L+h)²/(8D). The table shows sag divided by this
discrete prediction. Gravity is 0.5 m/s² and qL³/D is 0.25 for both
weights to keep angles small. Stretch is 3000/4500 N/m and shear 30 N/m.

The continuum prediction is 1.25 mm. At 10, 5 and 4 mm spacing the full
root hinge raises the prediction to 1.95, 1.58 and 1.51 mm. The settled
light weft strip sagged 2.13, 1.70 and 1.62 mm. The heavy strip sagged
2.14, 1.71 and 1.62 mm. The clamp matters on such a short strip.

| g/m² | Row mm | Two seconds at 60 Hz | 120 Hz | 240 Hz | Static |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 85 | 10 | 1.14 | 1.08 | 1.09 | 1.09 |
| 85 | 5 | 1.23 | 0.60 | 0.64 | 1.08 |
| 85 | 4 | 1.26 | 0.48 | 0.37 | 1.07 |
| 700 | 10 | 1.11 | 1.09 | 1.09 | 1.09 |
| 700 | 5 | 1.36 | 0.61 | 0.64 | 1.08 |
| 700 | 4 | 1.43 | 0.49 | 0.37 | 1.07 |

These are weft results with four sweeps and the early exit disabled.
Across all three directions the static ratios were 1.07–1.10. At 5 mm
and 120 Hz, one, four and sixteen sweeps gave 0.41, 0.60 and 0.94 for
light cloth and 0.43, 0.61 and 0.95 for heavy cloth. Removing friction
had no effect. Reducing stretch tenfold or increasing shear thirtyfold
changed the four-sweep ratios by less than 0.02. Disabling settling
damping gave ratios above 24 as the gravity guess kept moving the sheet.

The strip bends a little too easily after accounting for the clamp. The
two-second results also depend strongly on how many local vertex updates
have propagated the bend along the strip. Motion can become small while
forces are still out of balance.
Scaling all bending values would give the wrong correction on another mesh.

## Settling a garment

Library 30 keeps ordinary steps through sewing and the first rest check.
With **Stop When Settled** on, the runner then calls `dbs_hang` on the same
scene. It holds the fitted pattern, steam, band targets and friction reference
at rest. It solves the free points together, with fresh contacts, loads and
thread pulls. Cloth can slide on the body and on other cloth. A blocked point
can take a shorter step than a free hem. Every proposal still has to fit the
contact and element bounds and lower the energy.

The runner compares the largest point movement over four iterations with
0.5 mm in working coordinates. It allows at most 36 iterations through
2,000 moving cloth points and 12 above that. Frozen points and Keep Still
garments do not count toward the limit. For larger garments it returns a shape
every iteration. The sparse factor helps choose three successive directions,
with fresh forces and matrix products each time. The cap limits the wait on
fine meshes and while contacts are still sliding. A garment can hit this cap
well before reaching force balance.

With Floor on, the search limits downward moves before checking contacts.
The energy and curvature include the floor band, with friction based on the
load at the start of each iteration. The floor force is applied once.

Only checked batches reach the display. Opening a seam, a crossing, a point
inside the body or below the floor, or a solver refusal restores the sewn
rest shape. The panel reports when this happens, including when the mesh
exceeds the memory budget for static rows.
`dbs_end_hang` restores the stepping state so an edit can wake
the cloth. A successful pass resumes at the last checked positions with zero
velocity. Wind skips the pass. Recording uses timed steps throughout.

On a flared skirt with a held waistband, these are the hem width and
front-to-back depth in mm before and after the pass. The same mannequin,
pattern and starting placement were used throughout.

| Particle distance | Steps/s | Crepe de Chine | Denim | Leather |
| --- | ---: | --- | --- | --- |
| 28.3 mm | 120 | 581 × 289 → 519 × 341 | 599 × 323 → 570 × 367 | 436 × 409 → 542 × 476 |
| 28.3 mm | 60 | 688 × 312 → 629 × 370 | 643 × 368 → 612 × 411 | 461 × 451 → 516 × 492 |
| 14.15 mm | 120 | 593 × 453 → 573 × 509 | 552 × 484 → 551 × 519 | 524 × 553 → 530 × 544 |

The leather skirt regained its flare. At 120 steps/s the pass took about
1 s at 1,166 points and 1.8 s at 4,520 points on an M4. Folds can still
land in different places. Comparing 720 equally spaced points along each
hem, the RMS distance between the two meshes fell from 61 to 55 mm for
crepe, 64 to 53 mm for denim and 82 to 36 mm for leather. Between the two
step rates it rose from 21 to 24 mm for crepe, barely changed for denim
(22 to 21 mm) and fell from 43 to 23 mm for leather.

## A stationary sample

Library 24 exposes the existing coupled static solve through
`dbs_settle_swatch`. A sample has its own session, with a fixed center,
no body and no sewing. Each batch takes ten iterations. The largest move
over a batch must fall below 0.05 mm and the norm of all free-point
forces below 0.5% of the norm of their weights. After 100 batches the
call reports failure.

The circle also has to shear as it folds. On the ordinary triangular
mesh even the static solve gave about 41% for crepe and 31% for jersey
from shallow waves. A fold crossing triangles obliquely can stretch
their yarns. This costs much more for crepe than jersey. The swatch
follows both yarn directions and alternates the diagonals. The yarns
meet a ring of fixed edges at the plate. Without that ring the cloth
can sag between the last fixed points inside the plate.

Different folds can satisfy both stopping checks and still reverse the
order of canvas and leather. For a repeatable drop, hold the hem at its
flat coordinates and let the rest of the cloth settle under gravity.
Start the second solve from those positions, holding only the plate.
Each solve must pass both checks. The released crepe and jersey gave
30% and 35% outside the disk. See the
[five starting shapes and lab checks](../docs/fabrics.md#drape-and-stretch-checks).
