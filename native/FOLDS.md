# Fold measurements: issue #50

Measured in this worktree on macOS arm64 with Blender 5.3.1. Rebuild with
`scripts/build_native.sh`; `scripts/test.sh` runs `tests/blender/test_folds.py`.

The strip is 8 by 6 cm, split along its middle, with 10 mm particle distance.
The left half is fixed. The seam version uses two 4 by 6 cm panels, initially
meeting along their sewn edges. Both start flat, front toward +Z, without a
body or floor. Fabric is the document default: 0.15 kg/m² and bending rigidity
6e-6 N m. Simulation steps are 1/120 s. Angles below are the mean signed angle
between front normals across the crease: positive mountain, negative valley.

| Case | Target | Measured after 60 s, gravity off |
|---|---:|---:|
| Internal line, mountain | +90° | +89.99999952° |
| Internal line, valley | -90° | -89.99999952° |
| Seam, mountain | +90° | +89.99999959° |
| Seam, valley | -90° | -89.99999959° |
| Reversed internal line and triangle order | +90° | within 0.001° |
| Reversed seam spans and triangle order, starting 25 mm apart | +90° | within 0.001° |

The default fabric bends slowly: after 10 s the straight coupons reach only
about 29°. The tests require settling within 1° of the requested angle and
check that the free half moves to opposite sides of the original front for
mountain and valley. Another test uses 1000 times the bending rigidity to
observe a seam bending while it is still open: after 1 s, its 100 mm initial
gap has not closed and its fold has reached about 11.75°. This isolates the
seam hinge force from the ordinary hinge used after welding.

## Gravity and limits

With gravity -9.81 m/s² and the default fabric, an upward valley of -90° does
**not** hold this 4 cm flap up. After 240 s the internal crease measures
+171.08° and the seam +171.07°: both have collapsed toward the back. Motion
in the last step is below 0.0001 mm. These are flexible rest angles using the
fabric's existing bending rigidity; no extra crease strength or angle lock
was added. They cannot be relied on to hold a loaded pleat at its target.

A curved internal fold and a folded 20° dart both run without failure, and the
dart finishes sewing. These tests check finite positions and actual bending,
not convergence to a uniform 90° along curved or tapered folds. That accuracy,
180° folds with self-contact, full garments on bodies, other fabrics, and
other platforms were not measured.

## Zero-angle comparison

The zero-angle tests stay flat without gravity and give exactly equal vertex
positions for explicit zero angles and omitted folds, including free fall.
An additional comparison rebuilt the unmodified native bridge and seam model
from `87be7b8`, entirely under `build/folds/baseline/`. The new and original
libraries produced exactly equal positions at steps 1, 30, 120 and 600 for
both coupons, gravity on and off, and seams initially closed or 25 mm apart:
maximum difference 0 m in all six runs. Running the new right-angle,
reversed-direction and open-seam tests against that original bridge produced
the expected eight failing angle assertions; it left every coupon flat.
