# Moving bodies

Animation is an additive Runner mode; ordinary draping follows its original
code path. Animation adds no garment document fields. The combined native ABI is 22,
with wind and tacks retained from main and garment schema 19. The
600-step comparison against the local `main` library remains bitwise equal.

Blender evaluates one mesh per frame on its main thread. `AnimationBody` keeps
the initial face indices, cap triangulation, winding and sheet extrusion recipe.
Separate shells remain separate, including while intersecting; animation never
uses Boolean unions or voxel remeshing. Changed evaluated connectivity stops the
run, discards its pending range and preserves the earlier recordings. No bones or body axes are read.

The worker separates a best rigid transform from the evaluated surface's
remaining deformation. It interpolates rotation on the rotation group, rather
than shrinking a turning body along vertex chords. Frame duration remains
`fps_base / fps`. Steps are at most 1/120 second. Extra steps depend on remaining
surface travel and changes in all three triangle edge lengths and local
tangent/normal frames near the cloth, after removing the rigid transform,
rather than distance travelled. Separately supplied body meshes share the
frame used for this budget, so an arm moving relative to a torso still counts.
The angular budget targets about one degree of local turning per substep.
There are at most 256 steps per frame. Runner revisions, cancellation and the
one-completed-frame handoff keep their original behavior.

Each substep carries cloth before solving. A closest body triangle supplies a
barycentric surface displacement and rotates the point's offset in its local
frame. Within the contact band plus a query radius this transfer is exact.
A smooth 100 mm transition releases the local constraint; Jacobi diffusion over
cloth edges and seam links extends its nonrigid part. A weighted proper rigid
fit supplies the rest of each connected garment's motion. Disconnected cloth
more than 250 mm from the body receives no carry. Shared rigid body motion has
a separate common-transform path: it preserves the whole contacting garment,
including its distant hem and other layers, without a transport refusal.
No body axes, anatomy or rig information enter these rules.

Velocity stays in world space. Before the ordinary VBD solve, subtract the
carried displacement divided by the substep duration. The inertial target is
therefore still the old world position plus world velocity times duration.
Publication adds the carried velocity back before applying the existing
velocity retention. Animation scales the chosen retention by elapsed time,
using its 120 Hz value to avoid multiplying drag when a frame needs extra
body steps. With settling damping disabled in the native test, one full step
and two half steps both retain 0.985 of a free panel's velocity; previously the
half steps retained 0.970225. Static damping keeps its original calculation.
Contacts start from the carried surface while free hems can lag and swing.
The native free-fall test compares distant moving and still
bodies bitwise for 120 steps; a nearby receding body agrees within 1 nm.
Ordinary static simulation does not enter any of these branches.

Nonrigid carry checks cloth endpoints, swept vertex/face and edge/edge paths,
and element bounds. On refusal it tries 32 more diffusion passes, up to three
levels of smaller pose steps, then the nearby body's proper rigid fit for the
connected garment. A common rigid fit also handles conflicting component
endpoints. Timed body poses always advance; a refused solve retains the carried
cloth, rather than the old world pose. Prescribed intersecting shells can
still enclose cloth. Bounded outward relief remains capped at half a query
radius per substep. Four passes spread the correction to nearby cloth, subject
to body clearance and the swept, element and endpoint checks. Count trapped
points across each group connected by cloth edges, seams or coupled pins,
including points separated by clear cloth. If the total is at most three
points or 2% of the group, whichever is larger, aim for clearance outside
every shell. Larger totals use local relief. Inertia compensation leaves
this position correction in place.

Both diffusion attempts keep contact rows exact; extra smoothing extends the
motion through the rest of the garment.

Held bands and body pin patches bind barycentrically to evaluated triangles,
with offsets in the triangle's tangent frame. Animated held bands add fabric
thickness plus 1.5 mm for each lower layer, so upper waistbands are not pulled
through lower ones toward the same skin target. Space pins and frozen cloth use
the evaluated Empty's relative transform. Buttons, elastic, shrinkage and the
saved fitted rest size still use their original force and rest-data paths.

Playback uses an incremental PC2 file and Blender's Mesh Cache modifier.
PC2 is simple, streaming and supported by native viewport/render evaluation;
shape keys would put every frame into the .blend and require thousands of keys
for long runs. Samples are float32, like Blender mesh coordinates. The header
counts only complete samples. Cache coordinates precede the submitted garment
transform, even if the designer scrubs while a frame is running.

Saved files keep UUID-named caches in `<blend stem>_cache/`, with relative paths.
Unsaved files use a temporary directory. First Save and Save As copy caches
beside the destination and save the relocated modifier path. Old files are
retained for Undo. Geometry/document changes disable playback and label it out
of date. Use Frame as Drape copies the chosen frame into the base mesh and
records that pose's body, in one Undo step. Finished Mesh shows the drape;
creating a new finished mesh requires choosing a drape frame first. Its saved
clearance copy is never treated as an animated collider.

Surface parts now share a `frame_change_post` handler. Scrubbing refreshes every
kind synchronously; renders pass their evaluated dependency graph through to
the cloth read, so parts use the rendered frame rather than a timer's previous
frame. Play refreshes LIVE kinds (trims and hardware), hides the heavier kinds,
and marks them for the shared timer to rebuild after Stop. This also replaces
the hardware-only armature frame handler. Capture and Clear refresh parts before
returning, including when no sidebar timer runs.

Fit Map snapshots the evaluated cloth on each changed playback frame. Its
unchanged rest metric and Stretch mapping are reused, while the distance worker
receives the current body's evaluated collision surface. Changing frame cancels
the previous distance job and hides its colors, so an old pose's distances can
never color a new pose. Stored drapes and ordinary Simulate retain their existing
display behavior. Frame capture copies the cloth mesh's rest coordinates,
pattern, generated connectivity and artwork attributes along with the positions.
Size changes use the existing document invalidation and starting-shape transfer;
animation starts from the current size. The other garments are not rebuilt.

`tests/blender/test_animation_features.py` covers every part kind during scrub,
Play/Stop and a three-frame background render, evaluated fit maps, pending distance
results, deformation, body shape keys, size changes, drape capture/Clear, graphics
and two garments with only one animated. The UI suite also drives actual Play.
`tests/render_animation_parts.py` writes a walking garment with a brass buckle,
three buttons and piping at frames 1, 13 and 25 to `build/walking-parts-*.png`.
All three images were inspected: the details remain on the changing cloth.
Rigid button caps can still be partly occluded at sharp folds. Part/cloth
collision is left for follow-up rather than changing the accepted motion solver.

`tests/measure_animation_parts.py` measures frame changes on exactly 10,000
cloth points (two 50 × 100 grids), after warming up, over 15 changes. Each row
isolates one kind; the last parts row combines them, sharing the cloth read.
The small fixture has 1,300 stitch vertices, 3,000 zipper vertices, 1,113 button
vertices, 6,416 piping vertices and one four-vertex buckle instance. It measures
updates before image rendering, with one Blender thread on this M4 Max.

| Kind | Full median ms/frame | Play median ms/frame |
| --- | ---: | ---: |
| Stitches | 11.88 | Hidden |
| Zippers | 25.00 | Hidden |
| Buttons | 10.52 | Hidden |
| Trims | 13.55 | 6.52 |
| Hardware | 8.02 | 1.20 |
| All parts | 38.09 | 6.99 |

Combined Play peaked at 16.15 ms, versus 39.18 ms for the full update. Fit Map's
frame snapshot plus stretch median was 10.16 ms; the simple body's distance
worker median was 6.93 ms. Reusing the unchanged Stretch mapping reduced the
snapshot/stretch cost from 52.02 ms. The body is a prepared plane collision
shell, not a production character. These timings shared the machine with the
test suites; `build/animation-parts.json` retains the exact values and counts.
Longer paths, more buttons/hardware and complex colliders need their own timing.

Final integration validation: `scripts/test.sh` passed 1,465 tests, zero skipped
and zero failed jobs in 255.3 seconds. `scripts/test_ui.sh` passed all 236 tests
with no logged errors in 500.15 seconds. Its unchanged 10,000-point pointer
budget passed at 3.87 ms; an earlier concurrent run measured 5.26 ms against
the 5 ms limit. The motion stress grid below was not rerun for this pass.

## Measurements

Measured with Blender 5.3.1, Apple Clang 17, macOS arm64, automatic solver
threads on the 14-core Apple M4 Max, December 11, 2026. The full grid is in
`tests/measure_moving_body.py`; it writes per-frame data and summaries to
`build/moving-body.json`. Preparation and independent diagnostics are outside
the simulation timings. Each case starts from a 240-step static drape, then
uses gravity. The normal ranges last 1.5 seconds; pinch and jerk ranges include
half a second of recovery. Both 24/60 fps and 10/20/40 mm spacing are measured.

The generated runner has five real Blender bones, smooth knee weights,
a two-step run cycle and a complete 360-degree turn. A separate two-bone rig
bends 90 degrees in half a second. Walking tests use a held skirt and two sewn
trouser legs; the legs reach about 3.25 m/s including 1.5 m/s whole-body travel.
The trot blanket has two body pins. Pinches and jerks use each requested spacing.

The 90-case grid covers 5,670 animated frames, followed by two timing cases.
All cases finish with finite cloth. There are zero independently measured
transverse crossings on every frame. Row maxima can come from different
spacings or frame rates.

| Case | Runs | Input points | Inside, maximum → maximum final | Pair warnings, maximum | Refusals, maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tube sway 0.5/1/2/4 m/s, walk 1/3 m/s, turn 1 Hz | 42 | 210–3,054 | 0 → 0 | 2 | 0 |
| Held skirt over walking legs | 6 | 316–4,702 | 0 → 0 | 1 | 0 |
| Two sewn trouser legs | 6 | 534–8,334 | 0 → 0 | 4 | 0 |
| Pinned blanket, four-legged trot | 6 | 558–8,646 | 0 → 0 | 29 | 0 |
| Weighted Blender runner and 360-degree turn | 6 | 316–4,702 | 7 → 7 | 1 | 181 |
| Weighted 90-degree bend in half a second | 6 | 210–3,054 | 0 → 0 | 1 | 0 |
| Two moving layers | 6 | 420–6,108 | 0 → 0 | 10 | 0 |
| Pressed arm and half-second recovery | 6 | 42–571 | 555 → 1 | 5 | 1,356 |
| 45 cm one-frame jerk and half-second recovery | 6 | 210–3,054 | 0 → 0 | 1 | 0 |

Reports retain the existing conservative crossing-pair warnings and also count
independent transverse edge/triangle crossings after merging welded points.
These are different measures: a near-coplanar warning can occur without a
transverse crossing. Do not silently treat warnings as clean frames.

The solver portion of #79 is accepted. These earlier stress-grid findings remain
for follow-up work; this integration pass does not change motion code:

- The weighted runner at 40 mm/60 fps has seven of 316 points inside at the
  end, 28.27 mm deep. There are 17 affected frames, including 12 consecutive
  frames. Its other five spacing/frame-rate combinations stay outside on
  every frame. The runner's measured peak limb speed is 2.89/3.01 m/s at
  24/60 fps, including its whole-body travel and turn.
- After the arm releases, the 40 mm, 24 fps pinch still has one point 4.74 mm
  inside after half a second. The other five pinch runs recover within that
  interval. During the prescribed enclosure, up to 555 of 571 points are
  inside; the maximum refusal count is 1,356. There are no transverse crossings.
- Moving layers have no body penetration or transverse crossings. Their
  closest-surface signed-order minimum is positive at 40 and 20 mm, but reaches
  -0.251 mm at 10 mm/24 fps and -4.306 mm at 10 mm/60 fps. Exact layer order at
  fine spacing is therefore not established by this implementation.
- Conservative pair warnings reach two on fine tubes and 29 on the fine
  trotting blanket, despite zero transverse crossings in those cases. Some
  warnings are already present in the initial static drape; others appear
  during motion. The zero-warning target remains unmet.

For these tube fixtures, smooth 3 m/s travel, 4 m/s sway and one turn per
second are measured usable speeds: all 42 combinations stay outside, with
zero transverse crossings and refusals, and at most 12.9 mm horizontal drift
from the rigidly carried reference. They use five steps at 24 fps and two at
60 fps, independent of rigid travel. This common-transform path also avoids
per-point frame fitting and transport validation for rigid motion.
There is no demonstrated universal safe character speed. A 20 mm first check
around 1.5 m/s body travel and 2–3 m/s limbs is supported by the generated
runner; coarse running cloth, fine layers and pinches still need inspection.

The standalone timing run uses 12 frames at 24 fps, reaching 3 m/s after a
smooth start, with automatic threads. It runs after the other measurement and
test jobs finish. The frame timer includes frame setup, surface bindings and
all native animation steps; Blender mesh evaluation, initial draping, final
readback and independent diagnostics are outside it.

| Rigid tube | Automatic threads | Mean wall seconds/frame | Mean CPU seconds/frame |
| --- | ---: | ---: | ---: |
| 1,534 input points | 8 | 0.061 | 0.471 |
| 9,932 input points | 10 | 0.407 | 3.913 |

Articulated motion remains slower: the grid's 8,334-point trouser legs take
8.36/2.90 seconds per frame at 24/60 fps, averaging 106.6/43.3 substeps.
The 4,702-point walking skirt at 24 fps improved from 960/81 maximum/final
inside points and 5,648 refusals before time-scaled retention to zero for all
three measures. Its contended mean wall time changed from 47.21 to 4.73
seconds/frame, and CPU time from 213.94 to 28.60. These runs shared host
resources; they are not a controlled speedup guarantee. The before data is
retained in `build/moving-original-grid-before-retention.json`.

Run the full grid with Blender in the background, using one Blender thread:

```sh
Blender -b --factory-startup -t 1 --python-exit-code 1 --python tests/measure_moving_body.py
```

The solver still selects its automatic thread budget. `-- --case layers`,
`-- --case performance` and `-- --spacing .01 --fps 60` select smaller runs.
The optional `-- --case armature-stress` uses a faster, roughly 9 m/s limb
cycle; it is outside the normal runner's roughly 3 m/s envelope.

Validation: `scripts/test.sh` passed 1,115 tests, zero skipped and zero failed
jobs in 189.0 seconds. `scripts/test_ui.sh` passed all 149 tests in 9 minutes
15 seconds. Native tests cover arbitrary rigid carry, connected distant hems,
stale cloth rows in recursive targets, world momentum and overlapping-shell
relief, plus time-scaled animation damping and unchanged static damping.
The small Blender regressions cover fast tubes, articulated surfaces,
pinch recovery, loose hems and layer order. Existing PC2, save/reopen, rendering,
Undo, evaluated-body and playback tests remain in place.

Static tube and layered garments each matched the reference `main` library
bitwise for 600 paired steps at each of 1/60, 1/120 and 1/240 second, with one
solver thread. The comparison checks the coordinate bits, including signed
zero. The reference native and backend sources are from `cc285c9`; they
remained unchanged through `f682b03`. Other platforms, production character
animations, long animation ranges and moving pressurized garments have not
been measured. The optional fast runner is outside the reported grid.

## Animated outfits (#155)

Animation uses the same inside-to-outside garment choices as Simulate. Each
Simulate Too garment contributes its own cloth, hardware weight, saved Steam,
pins, held bands, elastic, fabrics and current size to one solve. Each receives
its own PC2 file in its own object coordinates. A single garment still takes
the original solver path. The origin/main (`efadba6`) tube and walking-skirt
comparisons match all coordinate bits and float32 cache bits over 37 frames
apiece, with one solver thread; maximum difference is 0 m.

Keep Still means follow the existing animation. Before starting, Blender checks
that its recording is current, readable and covers the full requested range.
It submits each frame's cached cloth along with the evaluated body, and locks
that garment's points. The cache itself is never rewritten. Native ABI 21 opts
only these outfits into carrying against fixed cloth as well as skin. The
cached targets enter the carry before contact searches; linear intermediate
poses use the same samples as PC2 playback. Their travel contributes to the
step budget. Element, endpoint and swept cloth checks guard the carried path;
an unsafe cached motion refuses the run instead of teleporting an obstacle
through moving cloth. Fully locked connected groups need no carry of their own.

Frame samples are staged until completion or Stop. Publishing keeps copies of
all earlier mesh and modifier records until every new cache is attached. A
write, solve or attachment failure restores the earlier outfit. Undo, file load
and deletion discard the pending range before any playback is replaced. Stop
keeps only the common completed range. Existing save relocation, stale-cache,
frame-to-drape, surface-part and evaluated Fit Map handlers apply separately
to every garment.

`test_animation_outfit.py` checks staged publication, disk/worker/attachment
failures, missing/stale/short/damaged recordings, deletion and independent
Clear/drape behavior. `test_animated_worn_outfit.py` checks every stored frame
of sewn tops on a walking body with arms and a band over a walking four-legged
blanket with both garments moving, then again over the recording of the lower
one. `test_animated_outfit_trials.py` records the lower garment alone and adds
a loose jacket, or a band at a fast walk; `test_animated_fine_blanket.py` uses
15 mm cloth. See "Following cached cloth" below for how they stay apart.
`render_animated_outfit.py` reproduces three views of each mode under `build/`.

The earlier runs with both garments moving each stored 13 frames at 12 fps over
one second.
All 26 frames have zero body penetrations, conservative cloth crossing warnings,
independent transverse crossings and reversed touching points. The tops have
1,096 shirt points and 903 jacket points at 25 mm; the blanket and band have
945 and 211 points at 40 mm. Mean completed-frame times are 10.242 s for the
tops and 0.613 s for the blanket and band. These include evaluated-body reads,
worker diagnostics and the main-thread handoff, but exclude initial draping,
publication, rendering and the independent final checks. The machine was shared
with a trousers profile, so these are not quiet performance comparisons.

Frames 1, 4 and 10 were rendered to `build/animated-outfit-*-simulate-*.png`
and inspected. The blue cropped jacket is visibly outside the gold shirt at
the neckline and hem; the red band lies over the teal blanket while the legs
move.

### Following cached cloth

Worn cached garments were refused at frame 2 until the carry kept layers apart.
Replaying the refused steps showed why. Soft contact lets a few points of two
touching layers settle 0.001 to 0.05 mm apart, inside a 1 mm contact band. This
happens in every outfit; when both garments move, the solve moves both. Over a
cached garment each upper point followed its own nearest surface, and triangles
between those points moved 0.005 to 0.1 mm differently from the cloth under
them. That is enough to cross. Halving the pose step could not help, because
the target itself was on the wrong side, and neither could a rigid fit.

`cloth_separation.cpp` now adjusts that target. Nearby point/triangle and
edge/edge pairs become linear constraints along their closest direction at the
start, projected one at a time over the free cloth. Pairs whose path still
meets add a constraint at the time they meet, for up to 16 rounds. This follows
published contact methods (Bridson, Fedkiw and Anderson 2002; Harmon, Vouga,
Tamstorf and Grinspun 2008). The pass only proposes a path. The endpoint,
element and swept checks above still decide, then the step is halved up to five
times, and then the run refuses. It runs only with cached cloth and only when
the plain carry fails a check.

Against cached cloth, a contact with the full contact band available keeps its
previous gap, capped at a quarter band with a 0.01 mm floor. Opening wider gaps
each step unloads the tightest contacts and lets the upper garment slip.

Settling damping also needed a frame. It judges motion against the carried
pose but slowed the cloth in the world, so a light garment resting on a moving
cached one was dragged backward. The same drag affected layers simulated
together. With Cotton Poplin on both walking tops, their jacket differed
from the cached run by a median 13.8 mm in the worst frame. For both live
and cached layers, settling now slows only motion relative to the carry.
Ordinary velocity retention still applies in the world. This brought the
worst frame down to 6.5 mm. Single garments keep their earlier damping.

The small native regressions fail independently without separation and without
relative settling damping. A rising cached tent must lift a triangle resting
3 microns above its peak; adding a fixed triangle above it must refuse. Another
test catches settling damping slowing a carried garment in world space. The
Blender refusal test traps a jacket between crossing shirt and coat recordings
and checks that all three earlier cache files remain byte-identical.

The default shirt/jacket and blanket/band now each record all 13 frames in both
modes: 52 frames with zero body points inside, conservative crossings,
independent transverse crossings or reversed touching points. Frames 1, 4 and
10 were rendered in both modes and inspected. The jacket stays outside the
shirt at its neck and hem, and the band follows the blanket without changing
sides. The same fast blanket gait also passes 49 frames at 24 fps over two
seconds (1.2 m/s travel, twice the original gait frequency and 1.5 times the
stride), as does a 7-frame 15 mm blanket/band run. A jacket with 150 mm extra
chest and hem circumference follows a shirt recorded alone for 7 frames.

The 15 mm sewn jacket exposed a separate startup problem. Its input was valid,
but one collar-face centroid was 0.603 mm behind its nearest shirt facet. Layer
arrangement moved the jacket up to 2.743 mm and introduced a self-crossing.
Over cached cloth, a valid outfit whose corners already follow the layer order
keeps a checked path during that arrangement too, using the same separation
pass when needed. Unarranged pieces first receive ordinary layer arrangement;
preserving their wrong starting side would invert the chosen order. A 16-point,
7-face native regression fails without this fix. The dense shirt (2,978 points)
and jacket (2,452) then pass all seven frames at 24 fps, including both crossing
checks and contact order. Frames 1, 4 and 7 were rendered and inspected under
`build/animated-fine-jacket-*`. `tests/measure_animated_jacket.py` reproduces
this longer check; its sewing and draping alone exceed the runner's ten-minute
file limit on this machine.

Full validation passed 1,697 core/Blender tests (0 skipped, 1,668.2 seconds,
two jobs) and 253 UI tests. The final worn-corner guard then passed 18 focused
core/Blender tests and six animation UI tests; the dense starting pose remained
bitwise equal to its checked seven-frame run. Each of the four new native
regressions was confirmed to fail without its corresponding fix. Single and
simultaneous animation comparisons remained bitwise equal, and legacy boundary
sewing matched version 16 for all 360 compared steps.

## Limited moving-body follow-up (#141)

Timed body poses deliberately use cloth-only endpoint validation, so an
intersecting arm can continue through a pinch. That validation does not prove
that cloth is outside a solid body. The existing outward relief ran before the
cloth solve; world inertia and a coarse surface could leave points inside again
at the completed frame. Later rejected solves retained that carried pose.

Completed frames now receive a volume check before recording. Only a frame with
inside points asks the backend for bounded relief: one application
of the existing half-query-radius correction.
Each application keeps the existing smoothing, swept cloth, element and endpoint
checks. No body pose, frame time, damping or query radius changes. Frames with
no inside points skip this pass. Remaining inside points produce a
plain per-garment warning with affected frame and point counts and advice to
use a smaller particle distance.

The original 40 mm runner at 60 fps was reproduced: seven of 316 points remained
inside, 28.274 mm deep, across 17 frames. Simply doubling the pose steps made
this worse: 38 final points, 35.311 mm deep, 28 affected frames and 2,933 refusals.
It was not adopted. Bounded completed-frame relief leaves all 90 stored frames
outside, with zero conservative crossing warnings, independent transverse
crossings or refusals. The ordinary step budget remains 8.478 steps/frame.
The 40 mm/24 fps pressed-arm example changes from one final inside point to
zero, with its last inside frame at 21 of 36 instead of 36. The prescribed
pinch still encloses up to 31 points on 18 frames; those frames remain warned.
Its conservative and transverse crossing counts are both zero after this pass.
`build/issue-141-*.json` retains the before, doubled-step and relief results.
Eight repeated corrections were also tried, but regressed a faster 25 mm pinch
at 60 fps. The single correction clears that pinch and keeps the 40 mm runner
clean, so the repeated correction was rejected.

The 8,334-point trousers profile covered the original 36 frames at 24 fps.
It made 6,157 separate rest-near searches, including the initial static drape;
these took 22.662 seconds of the instrumented run. Ordinary contact gathering
also searched the same geometry (45.574 seconds). Animation now uses the
outfit's existing combined search and keeps the original vertex-then-edge
constraint order. Static single garments retain their old search path.
The one-thread tube and walking-skirt comparisons still match every native
coordinate bit and float32 cache bit over 37 frames each (maximum difference
0 m). The native regression verifies that animation no longer calls the extra
search and that static simulation still does.

A separate paired trousers comparison alternates main and this branch for
12 frames at 24 fps, without profile timers. It measures 8.594 versus 8.315
seconds/frame, with maximum coordinate difference 0 m and identical float32
cache bits on every frame. Every checked frame is outside the body with zero
cloth crossing warnings. This removes clear repeated work; it does not solve
the remaining articulated-motion cost. The 36-frame profile shared the machine
with rendering, and the paired run overlapped a small motion experiment.
`tests/measure_trousers.py` and `build/trousers-comparison.json` retain the check.

The 10 mm layer-order issue is documented only: the earlier measured reversals
of 0.251 mm at 24 fps and 4.306 mm at 60 fps remain unresolved. No layer-order
solver change or full spacing/frame-rate stress grid was made for #141.

Final validation for #155 and #141: `DESIGNBLENDER_TEST_JOBS=2 scripts/test.sh`
passed 1,612 tests, zero skipped and zero failed jobs in 1,057.7 seconds.
`scripts/test_ui.sh` passed all 249 tests with no logged tracebacks; Blender's
elapsed time was 468.37 seconds. The unchanged 10,000-point Fit Map pointer
check passed at 3.59 ms. The main reference libraries were built locally so the
three optional static bitwise checks ran too. Native checks pass with and
without profile counters. Other platforms, production character animations,
long ranges and the complete moving-body stress grid were not rerun.

## Keeping neighboring points clear (#214)

On the 40 mm runner at 24 fps, one point lay 0.166 mm inside the leg at the
end of frame 32. The completed-frame correction added in #196 freed that
point. Smoothing also moved a neighbor that had only 0.0024 mm of clearance.
It ended up 0.161 mm inside and stayed inside through frame 33.

For an outside point, relief now limits the smoothed displacement to half
the distance to the nearest body triangle. Even a partial step in any
direction keeps at least half the gap. World-locked points stay fixed.
When the pose holds still and the group's total is within the threshold above,
each trapped point keeps its own clear target through smoothing if the target
is within the movement limit.

A clear target can lie beyond a thin body part. Check each trapped point's
path against solid faces, allowing outward crossings. If the path enters
another surface, stop midway between the last exit and the first entry.
When there is no earlier exit, take half the distance to the entry. With
Floor enabled, downward relief can use at most 85% of the height above the
floor, including at clear neighbors. Apply these limits before checking
cloth motion so a fold or an element check can only shorten the path.

All 37 sampled poses of that run now keep the cloth points outside, with a
minimum gap of 0.0365 mm after float32 conversion. This checks points only.
The leg still shows through the interiors of coarse triangles at the hem.

## Layer order at 10 mm (#261)

The reversals recorded for #141 (0.251 mm at 24 fps, 4.306 mm at 60 fps)
came from the measure, not from cloth changing order. On main 1be7442,
`--case layers --spacing .01` over starts 0�7 reached -0.17 to -0.62 mm at
24 fps and -0.003 to -0.30 mm at 60 fps, plus -6.52 mm on start 4 at 60 fps.
A ray from the body axis through each reversed outer point, at its height,
met the inner layer an odd number of times before reaching the point in
every case. The outer point was outside each time: no real swaps in 16 runs.

Two faults in `layer_sides` in `tests/moving_body.py` produced the readings:

- It turned each inner face's normal away from the body, one face at a
  time. On the flank of a fold the face can be almost side-on to the body.
  On start 4 at 60 fps, the nearest inner face had normal (-0.13, 0.98, 0.17)
  with the body 46 mm away along -x. The sign came out wrong, so a point
  6.5 mm outside read 6.5 mm inside. The inner layer is now oriented per
  consistently wound patch, by an area-weighted vote of which way the patch
  faces relative to the body.
- The other readings were outer hem points just past the inner hem. The
  inner hem flares out and stops about 2 mm above the outer one. The outer
  hem curls in beneath it, up to 0.6 mm inside the inner hem's line
  continued past its edge. Nothing shows through, and the solver already
  lets cloth past an open hem hang freely. Such a point is now left out
  when all three hold: its nearest inner feature is an open edge or corner;
  it lies farther past that edge, in the edge's face plane, than it lies
  behind the layer; and a line through it along the inner normal meets no
  inner cloth within 5 mm. A point under the layer next to its edge still
  counts. Reports give the number left out as `layer_past_edge`.

With the corrected measure, all 16 runs keep their order in every frame. The
smallest separation is 0.003 to 0.010 mm at 24 fps and 0.002 to 0.011 mm at
60 fps. At most 8 to 19 of about 3,020 outer points are left out in any frame.
At 40 and 20 mm, starts 0 and 4 at both frame rates stay positive too,
from 0.007 to 0.076 mm, with at most 4 to 12 points left out.

The measure still catches swaps. Outer points moved 0.5, 2 and 5 mm under
their inner neighbors, anywhere, at the top edge, in the hem row and in the
rows just above the hem, read -0.50, -2.0 and -5.0 mm, to within 0.08 mm, in
every case, with none left out. A Blender test checks this at 40 mm, along
with a hem point past the edge that is left out.

The solver's layer guide, `LayerSurface::target` in `native/piece_loads.cpp`,
orients faces the same way, so it can tug a point the wrong way at a fold
flank. That affects about one point per frame and doesn't show, so it is
recorded on #269 and the solver is unchanged.
