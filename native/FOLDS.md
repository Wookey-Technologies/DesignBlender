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

Nonzero authored fold angles add **0.075 N per unit crease length** to the
angular stiffness inside Sansar. An edge of rest length `L` metres gets an
extra `0.075 * L` N m of stiffness per radian, added to its fabric bending
weight. A 10 mm segment gets 0.00075 N m/rad. Splitting a crease into twice as
many segments halves the addition on each segment; the total stays the same.
A constant multiplier on fabric bending weights would instead strengthen the
whole crease as the mesh is refined.

Internal hinges and sewn hinges use intrinsic rest lengths. Open seam hinges
use the geometric mean of their two rest lengths, then keep the same rule
after welding. The constant lives in `FabricModel.h`; `VbdScene.cpp` and
`SeamModel.cpp` apply it when preparing bending weights. No per-step work,
angle lock, document field, setting, or solver input field was added. Zero
angles receive no addition.

Without gravity, internal and seam folds reach their requested angle in both
directions, also with reversed spans. The tests cover the added strength before
and after sewing.

## Against gravity

A 4 cm flap starts flat and folds to -90° with gravity on. Angles after 120 s;
stretch is the largest over every triangle and step.

| Crease | Spacing | Mean angle | Peak stretch |
|---|---:|---:|---:|
| Internal | 20 mm | -89.95° | 1.071 |
| Internal | 10 mm | -89.81° | 1.103 |
| Internal | 5 mm | -86.40° | 1.103 |
| Seam | 20 mm | -89.95° | 1.048 |
| Seam | 10 mm | -89.81° | 1.102 |
| Seam | 5 mm | -86.32° | 1.103 |

## Choosing the value

Weaker creases let the flap fall over, most often at 10 mm spacing. Stronger
ones start to jitter. Peak stretch and motion are the largest over the six
flaps and a knife pleat.

| Addition | Peak stretch | Largest step in final second | Result |
|---:|---:|---:|---|
| 0.01 N | 1.079 | 0.0005 mm | 10 mm flaps collapse, 5 mm ones sag 34° |
| 0.02 N | 1.10164 | 0.0121 mm | Internal 20 mm and both 10 mm flaps collapse |
| 0.025 N | 1.10166 | 0.0193 mm | 20 and 10 mm flaps collapse; 5 mm misses by 20° |
| 0.03 N | 1.10038 | 0.00190 mm | 10 mm collapses; 5 mm misses by 17° |
| 0.04 N | 1.10113 | 0.00236 mm | 10 mm collapses |
| 0.05 N | 1.10271 | 0.00429 mm | Internal 10 mm collapses |
| 0.075 N | 1.10475 | 0.00117 mm | **Chosen.** Every flap stays within 15° |
| 0.1 N | 1.10820 | 0.0836 mm | All flap segments meet 15°, but stretch and jitter |

At 0.2 N, stretch reached 1.108 within 30 s.

## Step cost

Measured at 0.01 N, the largest increase was 0.07 ms per step on a coupon of a
few dozen points. The strength changes only a prepared value, so no work is
added per step. Large folded garments were not measured.

## Knife pleat and other shapes

A 10 by 6 cm strip has a +180° mountain and a -180° valley line 3 cm apart, at
10 mm spacing. After 120 s it closes to 168° and 178° with gravity, and 171°
and 178° without. Peak stretch is 1.105. It does not close to exactly 180°.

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
