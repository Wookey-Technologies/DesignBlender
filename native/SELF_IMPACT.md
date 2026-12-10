# Fast cloth meeting cloth: issue #57

Measured on macOS arm64, Blender 5.3.1, at 1/120 s with the default fabric.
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

The extra swept check protects the fast guess, then fresh, ordinary contact
bounds protect the corrections. Conservative advancement can shorten a
guess when cloth meets cloth; the next contact solve responds to that layer.
It can temporarily shorten other parts of the garment's inertial guess too.
No speed setting or fixed speed cutoff was added. Fast grabs can lag behind
the hand at contact. Tests require that cloth actually moves toward the
layer, and that a longer 2 m/s grab exceeds 1.5 m/s before being stopped.

All **140 layer/drop/whole-panel-grab cases**, **24 hand-patch cases** and
**84 refined-gap cases** stayed clear after the fix. All four meeting-fold
cases stayed clear too. The original library failed 22 assertions in the
seven targeted regression tests (excluding the already passing meeting
folds). The full suite also checks avatar drapes and the original folds.

There is a remaining hand-drag limit: in this 5 mm coupon, the 2 cm patch
peaks near **0.39 m/s** for targets of 0.5–10 m/s. A hand moving 4 mm per
1/120 s step reaches that limit. Targets of 5 and 10 m/s stall 13 and
27 mm above the lower sheet after two seconds. This is a contact-ball
restriction on corrections, not a universal safe speed for all garments.
Fast falls and whole-panel grabs have the additional swept check; no
tunneling threshold was found in their tested range. Larger patches,
longer drops and other fabrics can have different drag limits.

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

Other platforms, fabrics, real scanned bodies, already intersecting starting
cloth, timesteps other than 1/120 s and targets faster than 10 m/s were not
mapped. These finite tests do not establish a universal maximum safe speed.
