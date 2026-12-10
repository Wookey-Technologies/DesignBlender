# Fast cloth meeting cloth: issue #57

Measured on macOS arm64, Blender 5.3.1, at 1/120 s with the default fabric
unless noted. The review below compares ABI 5 libraries after merging main
at `07ac14d`.
The original library was rebuilt from `ff177c5` in this worktree and saved
before changing the solver. No AC9 source was consulted.

## Method

`tests/tangles.py` counts unique edge/triangle pairs that cross transversely,
excluding shared vertex IDs. Touching and coplanar overlap do not count. A
crossing on a shared triangle boundary can count twice. Analytic unit tests
cover the count, winding, incidence, touching, empty input and broad-phase
coverage. This is an intersection check, not a count of knots.

`tests/self_impact.py` uses normally meshed, separate 16 cm and 8 cm panels.
The smaller one falls onto the larger one, with a slight horizontal offset so
their samples do not line up. Spacings are 5, 10, 15 and 20 mm. Drop heights
are 10, 25, 50, 100, 200, 400 and 800 mm. Each combination runs with and
without an ellipsoid below the cloth and with a frozen or free lower panel.
The free panel is held with `Simulation.grab` until the upper panel is within
4 cm, then released. Small starting gaps release both immediately; those
free layers fall together rather than collide.

Every published step is checked for crossings when the layers' height ranges
overlap. The test also checks whether the upper panel passes below the whole
lower panel: a flat sheet can tunnel completely between frames and leave no
edge crossings. Runs continue 60 steps after first coming within 5 mm, with
a 240-step limit. A free lower panel can bend around the upper one or bounce;
overlapping height ranges alone are not a failure.

Other cases pull the upper panel downward through `Simulation.grab` at target
speeds 0.1, 0.5, 1, 2, 5 and 10 m/s, both as a whole panel and as a 2 cm
radius hand patch; drop a bent upper layer; and let two
75-degree flaps of a single strip fall toward each other over a fixed middle.
The last case has two authored closing folds and runs for 240 steps, checking
every step. Separate active pieces also retain exact unobstructed free fall.

## Original failures

The 140 layer/drop/grab cases produced **72 failures**: a crossing, swapped
layer order, or both. A body did not remove the problem. Frozen and free
lower layers both failed. These are the failure counts out of seven flat
drop heights per cell:

| Spacing | Frozen, no body | Frozen, body | Free, no body | Free, body |
|---:|---:|---:|---:|---:|
| 20 mm | 2 | 2 | 4 | 3 |
| 15 mm | 3 | 3 | 3 | 4 |
| 10 mm | 3 | 3 | 4 | 4 |
| 5 mm | 6 | 6 | 5 | 7 |

An additional increasing-height sweep refined the first observed flat,
frozen-layer tunnel without a body. Speed is the last published cloth move
divided by the timestep, including the crossing step:

| Spacing | First failing tested gap | Speed |
|---:|---:|---:|
| 5 mm | 9 mm | 0.397 m/s |
| 10 mm | 40 mm | 0.835 m/s |
| 15 mm | 50 mm | 0.904 m/s |
| 20 mm | 150 mm | 1.542 m/s |

This is phase dependent, not a universal threshold: some higher drops pass.
The sweep used gaps 3–10 mm in 1 mm increments, then 15, 20, 30, 40, 50,
80, 100 and 150 mm until each spacing failed. Ordinary drops from these
heights reach the listed speeds; no unusual hand motion is required.

The first failing grab targets in the six-speed sweep were 2 m/s at 20 and
15 mm, 1 m/s at 10 mm, and 0.5 m/s at 5 mm. Actual peak cloth speeds in
those runs were 2.51, 2.27, 1.33 and 0.83 m/s respectively. A mouse drag
of 4 mm per simulation step already requests about 0.5 m/s. Grabs are soft
pulls, so target speed and cloth speed differ. The bent layer crossed at
10 and 5 mm. The two meeting folds stayed clear at every spacing in the
original solver, with peak speeds 0.62–0.96 m/s.

The additional 24 hand-patch cases crossed at a 5 m/s target for 20 and
10 mm cloth and at 10 m/s for 15 mm cloth, with peak cloth speeds 2.12,
2.07 and 2.38 m/s. The 5 mm patch did not cross in this sweep.

## Fix and limits

The query radius follows triangle size so fine cloth can fall freely. The
lazy free-point shortcut enlarged its movement ball using only the distance
to inactive colliders, or infinity without one. Other cloth could therefore
be skipped. Later color updates could also approach cloth that had already
left the original query ball.

The extra swept check protects the fast guess and whole-step motion. Possible
contact retries the step with checked color corrections. Free points keep
their larger body-safe movement balls. Fresh contact bounds protect nearby
cloth, and conservative advancement protects travel outside the ordinary
query ball. It can shorten other parts of the guess or current color when
cloth meets cloth.
No speed setting or fixed speed cutoff was added. Fast grabs can lag behind
the hand at contact. Tests require that cloth actually moves toward the
layer, and that a longer 2 m/s grab exceeds 1.5 m/s before being stopped.

In the first implementation, all **140 layer/drop/whole-panel-grab cases**, **24 hand-patch cases** and
**84 refined-gap cases** stayed clear after the fix. All four meeting-fold
cases stayed clear too. The original library failed 22 assertions in the
seven targeted regression tests (excluding the already passing meeting
folds). The full suite also checks avatar drapes and the original folds.

That implementation limited the 5 mm coupon's 2 cm hand patch to about
**0.39 m/s** for targets of 0.5–10 m/s. Continuously moving targets of 5 and
10 m/s left it 13 and 27 mm above the lower sheet after two seconds.
Clearing the enlarged bounds before the color solves caused this restriction.
The review fix retains those bounds, checks each color's actual swept motion,
and refreshes contact bounds as their margin is spent. The 5 mm patch now
reaches the lower layer at all four tested target speeds, without crossing it.

Unobstructed fall at 20, 10 and 4 mm matches the existing air-drag recurrence
to 1e-9 m after 60 steps: **0.946937145155 m**. The original free-fall tests,
avatar sewing/drape tests and authored-fold tests remain required.

## Step cost

Two runs per library were timed in original/fixed/fixed/original order, with
the warm-up and three 30-step blocks described below. Ranges are the two
run medians; the increase is the larger of the two adjacent comparisons.

| 10,071 points | Original (ms/step) | Fixed (ms/step) | Largest paired increase |
|---|---:|---:|---:|
| Free fall | 11.94–12.44 | 12.32–12.45 | 4.3% |
| Hanging on body | 21.79–27.73 | 21.28–21.97 | 0.8% |

Both are within the requested roughly 15% budget. The body timings vary
substantially between runs; they do not establish a speedup. Large garments
under repeated fast impacts were not timed by this comparison.

## Reproduce

Build with `scripts/build_native.sh`, then run:

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
  --python-exit-code 1 --python tests/measure_self_impact.py
```

Results go to `build/self-impact/current.json`. `SELF_IMPACT_LABEL` changes
the filename; `SELF_IMPACT_LIBRARY` selects a saved library for comparison.
The report includes all impacts, meeting folds and step costs on a 10,071
point garment: free fall and a pinned hanging panel on an ellipsoid, each
with 120 warm-up steps and three timed blocks of 30 steps. Timing excludes
meshing, preparation, Python position reads and intersection counting.

The original sweep did not map other platforms or fabrics, real scanned
bodies, already intersecting starting cloth, timesteps other than 1/120 s or
targets faster than 10 m/s. These finite tests do not establish a universal
maximum safe speed.

## Review after the mixed-fabric merge

`tests/measure_self_review.py` pulls a 2 cm patch of 5 mm cloth down 120 mm,
starting 400 mm above a frozen layer, with gravity off. Once the hand stops,
it sends no further grab requests. Each run lasts 600 steps (five simulated
seconds). The same fixture runs with and without the distant ellipsoid.
This isolates dragging from contact; the impact regressions separately pull
the patch into the lower layer. Values below are for the no-body run.

| Target (m/s) | Main peak (m/s) | Merged branch peak (m/s) | Reviewed peak (m/s) | Reviewed final target error (mm) |
|---:|---:|---:|---:|---:|
| 0.5 | 0.553 | 0.390 | 0.553 | 0.35 |
| 1 | 1.017 | 0.390 | 1.017 | 0.69 |
| 5 | 2.189 | 0.348 | 2.190 | 0.57 |
| 10 | 11.075* | 0.283 | 2.207 | 0.42 |

*Main returns to the exact starting positions during this run and leaves
the stationary target 120 mm away. Its peak includes that backward jump.
The reviewed solver reaches the target without that jump.

With a body, reviewed peaks agree to the shown precision and all final
target errors are below 0.82 mm. At ordinary 0.5 and 1 m/s targets, maximum
patch error when the hand stops is 68.1 and 76.3 mm, versus main's 67.9 and
76.4 mm: the existing soft grab still lags on these short strokes. The merged
branch's errors were 90.9 and 103.6 mm. A permanent stall at a reachable
stationary target was not reproduced on the merged branch: after five
seconds it was within 2.75 mm, despite moving too slowly.

The mixed-layer regression uses densities 0.08/0.4 kg/m², thicknesses
0.2/0.8 mm, and lower/upper spacings of 5/20 and 20/5 mm. All eight
400 mm drops reach contact without crossings or exchanging layer order:
frozen/released lower cloth, with/without a body. Before the review fix,
the coarse upper layer stopped making useful progress, remaining 333–341 mm
above the lower layer after 240 steps. Main reproduces this too. Frozen or
hand-held fine points dominated the global settling percentile. Excluding
them from that estimate lets the free layer fall. Entirely held panels still
need contact damping; body-attached pins retain their existing behavior.

The 3,108-point skirt closes its seams in **181 steps** on main, the merged
branch and the reviewed solver. A regression allows at most 185 steps.
Release/regrab, release under gravity, restart from the original positions,
and restart with a changed body are checked against actual cloth positions.
The UI suite also exercises stop, undo, and body changes. A native test checks
that translating a reference never enlarges its body-safe ball: references
can be recentered only without a body. It caught an error while developing
the color correction fix; the final solver keeps finite body bounds anchored.

A released curved sheet also reproduced a stall depending on the release
pose. A deterministic regression lifts a 2 cm patch of a 100 mm sheet for
123 steps, releases it, then enables gravity. Local point constraints could
leave it near its original height. The coupled translation correction now
keeps internal contacts from suppressing its fall; after 60 steps the held
patch is below 200 mm, starting near 1 m. The analytic flat free-fall check
still agrees within 1e-9 m. Strong whole-panel pulls and 10 m/s hand patches
also reach the lower layer, rather than freezing above it.

The review repeats the focused impact tests, adds the drag, mixed-layer and
state regressions, and runs both complete test scripts. It does not repeat
the original full height/onset sweep or map other fabrics and platforms.

### Reviewed step cost

Four sequential runs in main/reviewed/reviewed/main order use the same
10,071-point fixture, 120 warm-up steps and three 30-step timed blocks.
No other test suite ran during this comparison. Values are the range of the
two run medians; the increase is the largest adjacent paired comparison.

| Case | Main (ms/step) | Reviewed (ms/step) | Largest paired increase |
|---|---:|---:|---:|
| Free fall | 8.799–8.915 | 9.163–9.306 | 4.38% |
| Hanging on body | 16.060–16.208 | 16.226–16.272 | 1.03% |
| Active hand drag | 17.039–17.112 | 18.042–18.123 | 5.91% |

All three are below the 15% limit. The active drag uses a 465 mm square panel
at 5 mm spacing, gravity off, and a 2 cm patch moving upward at 0.5 m/s. It
warms up for 30 resting steps and 30 moving steps, then times 60 moving steps.
Only `step()` is timed. Large garments undergoing repeated fast impacts, body
contact while dragging, and other hand speeds were not timed by this comparison.

Run `tests/measure_self_review.py` in background Blender for the drag table,
skirt closure and step cost, using `SELF_IMPACT_LIBRARY` and
`SELF_IMPACT_LABEL` as above. For timing alone, run `benchmark()` from
`tests/measure_self_impact.py` and `dragging_cost()` from
`tests/measure_self_review.py` with each library in main/reviewed/reviewed/main
order; the library must be selected before importing solver test fixtures.

Final validation: `scripts/test.sh` passed 240 core tests (13.512 s), manifest
validation, and 179 Blender tests (317.051 s). `scripts/test_ui.sh` passed all
73 interactive tests. The UI log also contains two Checks-panel redraw
exceptions while temporary mesh attributes are incomplete; that panel is
unchanged by this issue and was left outside the native solver review.
