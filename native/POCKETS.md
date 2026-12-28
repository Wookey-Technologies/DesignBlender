# Sewing onto internal lines

Issue #156's four steps are a regression in `tests/blender/test_pockets.py`:
a 400 × 400 mm panel, a 100 × 100 mm patch, a 100 mm internal line, free
starting placements and gravity off. The test lets the physically separate
pieces close over 20 seconds of cloth time, then checks closure, front side
and crossings.

## Construction

An unbroken sewing path containing an interior mesh edge is permanent. The
normal edge-to-edge admission, springs, hinges and welding stay on their
original path. A saved HEAD library and the changed library produced bitwise
equal positions over 360 steps of ordinary edge sewing under gravity.

Permanent stitches keep two particle sets. Their three residuals are
`A - B - side * gap * normal` after sewing closes. The gap is the garment's
conservative cloth thickness plus 1.5 mm: the 0.5 mm cloth contact clearance
and another 1 mm of space. The supporting frame averages the normals of the
two triangles beside the line, without adding a hinge between the sheets.
Meeting seams share one frame at their common supporting point. The sewn-on
sheet remains free to hinge. Its supporting sheet retains its original
triangles, bending and authored folds. A seam fold is ignored; the Python
adapter names the pieces and directs the designer to the internal line fold.

`surface_stitches.cpp` differentiates the moving normalized frame, including
both supporting triangles. The same residuals and Jacobians enter vertex
blocks, the dynamic line search, static rows and closure measurements. The
native regression checks them against finite differences. Sheet contacts
retain their normal collision distance and geometric separation checks;
permanent stitches do not add the welded seam's rest-contact shortcuts.
Hand pulls on these garments use sixteen vertex sweeps instead of four to
reduce lag under the moving stitch constraints. Other garments keep four.

Different layers choose the front/back side. Equal layers use the initial
signed separation, falling back to the supporting front at coincidence.
Coincident or reversed layered starting sheets are separated privately before
collision admission. The constraint frame follows subsequent cloth motion.
Normal body, cloth and element path checks continue to guard the solve.

Construction completes at the gap without a weld. Native `sewn()`, settling
and quality use the permanent residual. Designer seam feedback checks the
distance from the designed gap, independently for each attachment; two
pockets sharing a supporting line do not become a three-sheet point group.
Finished meshes, quad interpolation and saved mesh topology retain the gap.

### Lines that close when their ends are sewn

A turned-back cuff has one run around the sleeve. It starts as an open line,
because the cuff's short ends and the sleeve's long sides are still apart.
When those seams weld, the run's first and last points become one point on
each side. Library 48 then turns the run into a closed line and keeps that
point once, as it already does for a line drawn as a loop. Before, the solver
refused the repeated point and stopped. The adapter cannot do this earlier,
since the ends only meet at the weld.

A welded point keeps the flat position of its first panel edge. Measured
from there, the last segment would be as long as the whole cuff and its
stitches many times too strong. These lines therefore measure each segment
within one cloth triangle. Every other line keeps its original arithmetic.
Two half runs still end at the weld and still get stronger end stitches.

A cuff that is already sewn starts with both ends in one place. Its two end
stitches then share the supporting frame of the first edge, as in the closed
line. With a frame each, heavy cloth bent round an arm left the last stitch
2 mm off, so a restart stalled even though the cuff was sewn. `SeamGaps`
shares the frame in the same way for Check Garment and for gravity in
animations. This applies only when ordinary seams join the ends on both
sides and the ends lie within 0.2 µm of each other.

Both sides must close together, with at least three different points each.
Other repeated points, inactive points and lines that shrink to one point
are refused as before. If the cuff is a loop but the sleeve's long sides are
not sewn, only one side closes and the run is still refused.

On a level arm (`cuffed_sleeve` in `tests/pockets.py`), after 5 seconds of
sewing and 15 seconds under gravity, Windows x64, eight solver threads:

| Spacing | Inner seam | Stretch at the join | Largest stitch error (mm) | Crossings |
| ---: | --- | ---: | ---: | ---: |
| 15 mm | one run | 1.054 | 0.00015 | 0 |
| 15 mm | two halves | 1.088 | 0.00011 | 0 |
| 8 mm | one run | 1.086 | 0.00009 | 0 |
| 8 mm | two halves | 1.103 | 0.00010 | 0 |

The half runs gave bitwise equal positions in libraries 47 and 48. At 10, 12,
15 and 20 mm, after 4 seconds of sewing and 6 under gravity, the join of the
one run stretched 1.065–1.081 at most and that of the half runs 1.101–1.106.

## Checks and artifacts

Run `scripts/build_native.sh`, then `scripts/test.sh`. `test_pockets` checks
native derivatives, unequal sampling, shared corners, separate topology,
preserved fold data, closure, snapshot restoration and static settling.
Blender tests cover the issue reproduction, three-sided and closed pockets,
ease, both sides, layers, coincidence, internal-to-internal lining sewing,
two pockets, a nearby edge and dart, and a pocket across two joined panels.
They also exercise named sizes, mirrors, Fit, Steam, fastened buttons,
combined garments, placement, topstitching, finished quads and armature weights.
The fold coupon allows 60 seconds of cloth time; its attached flap increases
the settling time relative to the bare coupon. There is no separate Press
operator in this branch; authored Line folds are the existing pressing control.

`tests/measure_pockets.py` writes PNGs, Blender files, mesh arrays and
`build/pockets.json`. It measures gravity on a mannequin leg and a four-legged
coat, a loop sewn at both ends and a lining sewn between internal lines.
It also moves the body and pulls the pocket with the same grab used by the
interactive hand tool. Side measurements use the supporting surface's
oriented face, edge and vertex normals; crossings and body penetration are
checked independently. The returned hand target is 156 mm from its start;
cloth contact and stitch forces limit its actual travel.

The timing comparison keeps each supporting garment and its internal lines,
with only the attached piece switched off. Each run uses one solver thread,
600 warm-up steps and 120 timed steps at 1/120 s. These small fixtures measure
the additional sewing and cloth-contact work; they are not a benchmark for
large production garments or other machines. The JSON contains measured
step times, ratios and geometry counts for the recorded run.

Recorded on this machine, with the other test jobs running:

| Case | Points | Maximum stitch gap (mm) | Minimum front-side distance (mm) | Step with / without attachment (ms) |
| --- | ---: | ---: | ---: | ---: |
| Pocket on leg | 641 | 2.1022 | 0.6182 | 7.358 / 3.293 |
| Pocket on four-legged coat | 330 | 2.1013 | 2.0469 | 3.838 / 1.000 |
| Belt loop | 631 | 2.1001 | 0.9699 | 6.390 / 3.349 |
| Lining | 683 | 2.1000 | 0.0929 | 7.432 / 3.314 |

Every case had zero cloth crossings and zero points inside the body at the
sampled steps and endpoint. The moving-body pull had zero animation refusals,
zero crossings and zero inside points, with 40.82 mm actual hand-patch travel.
Its largest stitch-gap error was 1.8782 mm during the pull and 0.6046 mm after
release; the closest front-side distance during the pull remained positive
(0.00119 mm). Cloth contact limits this deliberately strong 156 mm hand target.

The same pull on an arm64 Mac with Blender 5.3.1 measured 2.793433 mm during
the pull and 0.627407 mm after release, with 43.1165 mm actual travel and a
minimum front-side distance of 0.001553 mm. Rebuilding the original pocket
commit `859ce88` (library 17) and the wind/tack commit `b52fd44` (library 20)
produced exactly the same result as `6dbebdf` (library 21). Thus the former
2 mm transient test bound did not hold even at the original pocket commit
on this machine. Five one-thread runs and five automatic-thread runs agreed
exactly on every reported measurement. Automatic selection uses eight threads
for this 641-point mesh on the 14-core Mac. Across the original measurements
and this machine, the observed transient range is 1.8782–2.793433 mm. The test
allows less than 3 mm only while the hard hand target is held; after release
it still requires less than 1 mm, zero body penetrations, zero crossings and
the pocket on the chosen side. The 2 mm open-seam check is unchanged.

The coupon starts its generated IDs at 1000 so sorting equal-width point IDs
when reading a saved document keeps the original mesh. Sorting mixed-width
IDs as text changed this 641-point fixture's triangulation and raised the held-pull error to
4.163369 mm. Equal-width IDs restore the original points and triangles exactly;
the pull, simulation steps, material and bounds stay the same. The production
mesher keeps its stable saved-document order, including existing sample caches.

`tests/measure_lining_inside.py` also puts the lining on layer -1 between the
leg and the trousers. It checks the lining directly against the outer cloth,
then renders a transparent cutaway into `build/lining-inside-cutaway.png`.
After six seconds under gravity, maximum stitch gap was 2.10015 mm, minimum
inside-side distance 0.01218 mm, and crossings and inside-body counts were zero.

The boundary-sewing comparison in `tests/measure_pockets.py` uses native version
16, the parent of `e829780`. Put that snapshot's `native/`, `tests/native/` and
`designblender/solver/sansar_clothfit.py` under `build/pocket-reference/`, then
build its library in `build/pocket-reference/build/`. The comparison loads each
library with its own Python wrapper and uses one solver thread.

## Limits

[Sansar export](../docs/guide/reference.md#pockets-loops-and-linings) keeps
the two surfaces separate and
writes each join as stitched pairs without a fold, with the designed gap as each
pair's rest length. A corner shared by two seams is listed once.
A path must stay on cloth: split sewing at a panel join or dart opening
instead of drawing a line across missing material. Messages name the pieces.
The placement control computes one rigid flat frame; simulation conforms it
to curved cloth rather than storing a new type of placement.

Combined garments share one conservative collision thickness, so the thickest
garment, moving or kept still, sets the gap under every sewn-on piece. Permanent
joins of a kept-still garment are left out of the run, because nothing in them
can move. Seam checks on the garment alone allow 2 mm from its own designed gap.
Garments whose thickest fabrics differ by up to 1 mm therefore still pass those
checks; a larger difference is refused before simulation, with the affected
pieces named. Mixed fabrics within one garment retain the documented
maximum-thickness rule.
