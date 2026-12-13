# Local cloth impacts (#57)

The impact guard prevents fast cloth from crossing another layer without
slowing distant cloth, including the far edge of the same connected sheet.
The solver bridge and C ABI are unchanged. No AC9 source was consulted.

## Implementation

`fast_cloth.cpp` uses conservative advancement for swept vertex/triangle and
edge/edge pairs outside the ordinary query ball. Fractions belong to vertices.
Each round reduces only offending feature corners. Every face touching a
changed vertex is queried again, including pairs that passed earlier: unequal
fractions change relative motion. Both ends of each sweep determine whether
it leaves the ordinary ball. Broad-phase queries account for the tree's gather
anchor, then use actual swept leaf boxes.

After eight rounds an unresolved pair stops its two triangles and rechecks
neighbors. After sixteen rounds the whole proposal stops. A distant contact
chain regression exercises both fallbacks. Ordinary translations and moves
inside the query balls keep their existing fast paths.

The guess, contact color corrections and whole-step move use this limiter.
Triangle backtracking also stays local and rechecks contact after changing
fractions. When every color was checked, its certified piecewise path needs
no additional straight-chord clamp; this preserves twisted seam closure.
The old whole-step trial and `stepChecked` recursion are deleted. There is no
discarded solve to replay trajectory, pin, metric, recovery-budget or EMA
changes. A native 80-step impact test checks one guess per step, at most four
solver iterations, one EMA advance, unchanged pin targets and exact-body
trajectory, and unchanged recovery work. Source review confirms the single
step/finish path; recovery budgets remain charged outside ordinary rollback.

The translation correction remains necessary: deleting it stalls the released
curved-sheet regression near 1 m and the 10 m/s hand patch 17 mm above its
layer. Free translation is now restricted to isolated connected cloth. Held
corrections apply only to stalled groups, using fresh contacts before use.
Body/floor fractions, the same local cloth limiter and an element-path check
certify its actual move. Sewn groups identify this internal force mode; they
do not define the impact limiter's scope.

## Regression coverage

`tests/blender/test_self_impact.py` checks every published pose for transverse
crossings during overlapping layer height ranges, and rejects complete layer
swaps. Its frozen/free drops, 5–20 mm spacings, body/no-body cases, hand pulls,
mixed fabrics, released curved cloth, two meeting folds, restart and free-fall
checks remain required. `tests/tangles.py` excludes shared vertices, touching
and coplanar overlap; it counts intersections, not knots.

The locality fixtures use 5 and 10 mm spacing. A tilted 12 cm panel falls
toward a 16 cm panel while a third panel falls 1 m away. Each case runs for
80 steps with the lower panel frozen or held at two edges. The connected fixture tilts
a 240 by 12 cm sheet without stretching it and lands one corner on the lower
panel. It compares 40 steps, before later garment tension changes the fall,
and checks an 80-step 5 mm run for crossings and element validity. Every far
vertex at every compared step must stay within 0.1 mm of the identical scene
with the lower panel moved aside. Unobstructed controls must keep free fall.
Both regressions fail with the previous global limiter.

Native tests cover vertex/face and edge/edge impacts, a previously safe pair
becoming unsafe after its neighbor slows, traversal-order independence,
returning into the query ball, fallback chains, and retained body-safe bounds.
The skirt seam regression requires 181 steps.

## Validation and cost

Measured on macOS arm64, Blender 5.3.1, timestep 1/120 s, against `origin/main`
`0952363`, rebuilt inside this worktree. Timings run sequentially in
main/local/local/main order with no other tests running. Falling and hanging
use 10,071 points, 120 warm-up steps and three 30-step blocks. The hanging
panel is pinned over an ellipsoid. Dragging uses the same point count at
5 mm spacing, gravity off, a 2 cm hand patch moving at 0.5 m/s, 30 resting
steps, 30 moving warm-up steps and 60 timed steps. Only `step()` is timed.

| Case | Main ms/step | Local ms/step | Largest paired increase |
|---|---:|---:|---:|
| Falling | 8.885–9.190 | 9.171–9.202 | 3.57% |
| Hanging | 16.106–16.121 | 16.128–16.314 | 1.29% |
| Dragging | 16.982–17.058 | 18.800–18.807 | 10.75% |

Reproduce the focused tests with background Blender and
`unittest.defaultTestLoader.loadTestsFromName("blender.test_self_impact")`,
putting the worktree and `tests` first on `sys.path`. Build with
`scripts/build_native.sh`. Timing fixtures are `benchmark()` in
`tests/measure_self_impact.py` and `dragging_cost()` in
`tests/measure_self_review.py`; select `sansar_clothfit.LIBRARY` before loading
fixtures to compare saved libraries. Run `scripts/test.sh` and
`scripts/test_ui.sh` for final validation.

`scripts/test.sh` passed 278 core tests (16.496 s), manifest validation, and
214 Blender tests (660.122 s). `scripts/test_ui.sh` passed all 83 interactive
tests. The mirror undo UI fixture explicitly captures its completed hand-edited mesh as an undo baseline
before the placement toggle; document and exact restored-position assertions
remain in place.

The bystander check measured 1.541 m of fall in all 12 combinations of
5/10/20 mm spacing, 50/200 mm drop and frozen/loose cloth, matching main.
The automated locality tests additionally compare every far vertex against
its no-impact control and the analytic air-drag recurrence.

These are finite regressions, not a universal collision guarantee. The full
original height/onset sweep, other platforms, scanned bodies, already
intersecting cloth, other timesteps and hand targets above 10 m/s were not
retested. Repeated fast impacts on large garments are not benchmarked.
