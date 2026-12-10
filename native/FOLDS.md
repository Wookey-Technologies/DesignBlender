# Fold measurements: issue #50

Measured in this worktree on macOS arm64 with Blender 5.3.1. Rebuild with
`scripts/build_native.sh`; `scripts/test.sh` runs `tests/blender/test_folds.py`.

The strip is 8 by 6 cm, split along its middle.
The left half is fixed. The seam version uses two 4 by 6 cm panels, initially
meeting along their sewn edges. Both start flat, front toward +Z, without a
body or floor. Fabric is the document default: 0.15 kg/m² and bending rigidity
6e-6 N m. Simulation steps are 1/120 s. Angles below are the circular mean
signed angle between front normals across the crease: positive mountain,
negative valley.

## Crease strength

Nonzero authored fold angles add **0.01 N per unit crease length** to the
angular stiffness inside Sansar. An edge of rest length `L` metres gets an
extra `0.01 * L` N m of stiffness per radian, added to its fabric bending
weight. A 10 mm segment gets 0.0001 N m/rad. Splitting a crease into twice as
many segments halves the addition on each segment; the total stays the same.
A constant multiplier on fabric bending weights would instead strengthen the
whole crease as the mesh is refined.

Internal hinges and sewn hinges use intrinsic rest lengths. Open seam hinges
use the geometric mean of their two rest lengths, then keep the same rule
after welding. The constant lives in `FabricModel.h`; `VbdScene.cpp` and
`SeamModel.cpp` apply it when preparing bending weights. No per-step work,
angle lock, document field, setting, or solver input field was added. Zero
angles receive no addition.

Without gravity, both directions of the 10 mm internal and seam coupons reach
their requested ±90° within 1° after 60 s. Reversed spans and triangle order
also reach +90°, including a seam starting 25 mm apart. After 10 s the internal
coupon reaches 50.19°, versus about 29° without added strength. A reversed seam
starting 100 mm apart reaches ±0.376° after 1 s with the default fabric, while
still open; without added strength it reaches only ±0.0234°. The tests cover
the added strength before and after sewing, not just the authored rest angle.

## Gravity: safe fallback, not a guaranteed pressed fold

No tested fixed strength met every requested limit. The chosen 0.01 N is the
safe fallback: all six flap coupons and the loaded knife pleat remain below
1.08 principal stretch, with less than 0.001 mm movement per step throughout
the final second. They do **not** all retain the requested angle.

These runs start flat with gravity -9.81 m/s² already on and last 120 s
(14,400 steps). Stretch is the largest principal stretch across every triangle
and every step, not just an edge-length ratio or the final frame.

| Crease | Spacing | Mean angle, target -90° | Peak stretch | Largest step in final second |
|---|---:|---:|---:|---:|
| Internal | 20 mm | -89.10° | 1.0553 | 0.000418 mm |
| Seam | 20 mm | -89.11° | 1.0374 | 0.000387 mm |
| Internal | 10 mm | +178.39° | 1.0562 | 0.000001 mm |
| Seam | 10 mm | +178.39° | 1.0505 | 0.000001 mm |
| Internal | 5 mm | -56.24° | 1.0794 | 0.000476 mm |
| Seam | 5 mm | -56.85° | 1.0783 | 0.000470 mm |

The 20 mm creases stay within 1° at every segment; the 10 mm flaps collapse
against the fixed half, and the 5 mm creases sag by as much as 41°. The tests
require the 15° bound on the coarse coupons and safety on all six. They do not
claim that the finer coupons meet the angle target.

Larger additions were tested with the same geometry and duration. Peak stretch
and final-second motion below are maxima across the six flaps and loaded pleat.

| Addition | Peak stretch | Largest tail step | Result |
|---:|---:|---:|---|
| 0.02 N | 1.10164 | 0.0121 mm | Internal 20 mm and both 10 mm flaps collapse |
| 0.025 N | 1.10166 | 0.0193 mm | 20 and 10 mm flaps collapse; 5 mm misses by 20° |
| 0.03 N | 1.10038 | 0.00190 mm | 10 mm collapses; 5 mm misses by 17° |
| 0.04 N | 1.10113 | 0.00236 mm | 10 mm collapses |
| 0.05 N | 1.10271 | 0.00429 mm | Internal 10 mm collapses |
| 0.075 N | 1.10475 | 0.00117 mm | All flap segments meet 15°, but exceed stretch limit |
| 0.1 N | 1.10820 | 0.0836 mm | All flap segments meet 15°, but stretch and jitter |

At 0.2 N, a shorter 30 s trial already reaches 1.1077 stretch. Starting the
0.025 N coupons at 90° instead of flat does not solve the problem: the 20 mm
flap still collapses, while the 5 mm seam coupon reaches 1.1245 stretch.
Increasing the crease coefficient alone is not a reliable cure for these
deformations and contact traps. This sweep does not prove that every possible
coefficient fails; 0.01 N is the strongest tested value satisfying the safety
limits across all the loaded coupons.

## Step cost

Three alternating runs per library timed 2,000 steps after 100 warmup steps,
with gravity on, using the same coupons. Medians exclude measurement of
stretch and normals but include the different moving cloth shapes.

| Crease | Spacing | Without added strength | 0.01 N addition |
|---|---:|---:|---:|
| Internal | 20 mm | 0.252 ms | 0.231 ms |
| Internal | 10 mm | 0.318 ms | 0.375 ms |
| Internal | 5 mm | 0.363 ms | 0.386 ms |
| Seam | 20 mm | 0.226 ms | 0.295 ms |
| Seam | 10 mm | 0.358 ms | 0.375 ms |
| Seam | 5 mm | 0.381 ms | 0.432 ms |

The largest observed increase is 0.069 ms per step (31% on the small 20 mm
seam coupon); these runs do not establish equal CPU cost. No additional
per-step kernel or iteration was introduced. Larger folded garments were
not benchmarked.

## Knife pleat and other shapes

The knife coupon is 10 by 6 cm with +180° mountain and -180° valley lines 3 cm
apart, at 10 mm spacing. The first 3 cm is fixed. It runs for 120 s both with
and without gravity, including self-contact. The circular means are +155.67°
and +165.75° under gravity; near a half-turn, +180° and -180° are equivalent.
Without gravity the means are +128.98° and -155.78°. Peak stretch is 1.0790
loaded and 1.0475 unloaded; final-second motion is below 0.000486 and 0.001528
mm per step respectively. The unloaded pleat is still moving. Neither run
produces exact 180° closure. The test reports both angles and checks finite
motion and stretch rather than asserting a completed knife pleat. A separate
regression checks that averaging +179° and -179° gives a half-turn, not 0°.

A curved internal fold and a folded 20° dart also run without failure, and
the dart finishes sewing. Uniform angle accuracy along curves and darts,
loaded full garments on bodies, other fabrics, other platforms, and longer
runs were not established.

## Zero-angle comparison

The zero-angle tests stay flat without gravity and give exactly equal vertex
positions for explicit zero angles and omitted folds, including free fall and
a bent unpressed coupon. The latter guards against stiffening flat edges too.
An additional comparison rebuilt the unmodified native bridge and seam model
from `87be7b8`, entirely under `build/folds/baseline/`. The new and original
libraries produced exactly equal positions at steps 1, 30, 120 and 600 for
both coupons, gravity on and off, and seams initially closed or 25 mm apart:
maximum difference 0 m in all six runs, also after adding crease strength.
Running the original right-angle, reversed-direction and open-seam tests
against that original bridge produced
the expected eight failing angle assertions; it left every coupon flat.
