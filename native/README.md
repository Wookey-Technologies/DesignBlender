# Native solver

`SansarClothFit/` is a CPU cloth solver in C++17. `capi.cpp` gives it a small C
interface, which `designblender/solver/sansar_clothfit.py` calls.

Build it with `scripts/build_native.sh` on macOS or Linux, or
`scripts\build_native.bat` in a Windows x64 developer prompt. Run
`ctest --test-dir build/native -C Release --output-on-failure` for the native
tests. See [packaging](PACKAGING.md) for the platform checks and release steps.
Building needs CMake 3.24 or newer and a
C++17 compiler, and downloads Eigen 3.4.0 the first time. The library goes to
`designblender/solver/bin/`, which is not committed. Without it, the rest of
the add-on still works and the solver reports that it is unavailable.

### Very small garments

Library version 26 still takes meters. Below 31.25 mm the Python adapter
uses a power of two that brings the largest flat panel into the 50–100 cm
range. Between 31.25 and 50 mm, enlargement falls exponentially from 32
to 1 so Fit can cross 31.25 mm without a sudden change in clearance.
One scale covers the whole outfit and all frames of a run. The local outline
includes curve extrema and excludes layout spacing and unplaced pieces.
Cloth supplied directly without a pattern uses the original 31.25 mm cutoff.
Distances from the first point of each connected component guard against
small charts describing full-size surfaces, regardless of facing.

If one working meter covers `u` scene meters, lengths entering the solver
are divided by `u`. Areas, point masses and area-weighted grip stiffnesses
are divided by `u²`. Elastic stiffness in N/m is multiplied by `u` because
the specified force acts over a longer segment. The enlarged character
uses the same seconds, gravity, wind, pressure, fabric density, stretch and
bending settings. Returned positions and step motion are multiplied by
`u`. This keeps the native triangle area bounds, contact band, welding
and settling tests in the same units as a full-size solve.

The minimum search radius includes thickness, 0.5 mm clearance, 0.5 mm
for body contact and 0.002 mm of headroom, all in working units. It must
fit within 80% of the fifth percentile of triangle heights for each
connected piece. Report the implied height in scene units. Particle
distance only estimates that height, particularly near short edges.

### Measurements

See [solver time](SPEED.md) for sewing and settling times and residual forces on garments.
See [small-detail measurements](SMALL_DETAILS.md) for the measured effects of
clipped corners, darts and other short edges on falling and settled drape.
See [fold measurements](FOLDS.md) for fold accuracy, sewing and gravity limits.
See [fabric drape](DRAPE.md) for cantilever measurements and the static swatch solve.
See [self-impact measurements](SELF_IMPACT.md) for fast falls, layering and grabs.
See [held-band measurements](HELD_BANDS.md) for body support, spacing and restart behavior.
See [live Fit](FIT.md) for rest-size updates, stretch limits and reference measurements.
See [layers and pressure](LAYERS.md) for outside selection, recovery and inflation measurements.
See [hardware weight](HARDWARE_WEIGHT.md) for added mass, limits and measurements.
See [thread measurements](THREADS.md) for automatic thread counts and Blender's core budget.
See [outfit measurements](OUTFITS.md) for kept cloth, moving layers and worn examples.
See [interior sewing](POCKETS.md) for patch pockets, lining joins, side selection and measurements.
See [wind and tacks](WIND_AND_TACKS.md) for air forces, closing threads and checks.

## Fast cloth motion

`fast_cloth.cpp` checks swept vertex/triangle and edge/edge distances when
cloth leaves the ordinary contact ball. It limits only the offending feature
vertices, then rechecks every face touching a changed vertex using the actual
new moves. After eight rounds unresolved contacts stop their two triangles;
after sixteen rounds the proposed move stops. Shared points and rest neighbor
exclusions remain excluded.

The guess, contact color corrections and whole-step move use the same local
check. There is no discarded trial or recursive retry. Invalid guess triangles
also reduce only their own corners, followed by another contact check. Queries reuse the face
tree at its gather anchor, expanded by all intervening travel, and check leaves
against their actual swept boxes.

Free points retain their larger body-safe bounds. Contact bounds refresh as
their margin is spent; body bounds keep their original center. Frozen or held
points cannot settle free cloth. `cloth_translation.cpp` still repairs a stalled
hand pull or free internal fold. Free translation requires one isolated
connected group; held groups must have a stalled center of mass. Fresh contacts,
local swept limits and the element path check guard these corrections. No timestep,
gravity, air drag or user speed setting changes.

## Collision body order

Blender can enumerate the same polygons in a different order each time it
creates a mesh. Face IDs break ties in the bounding volume hierarchy, and
vertex normals accumulate contributions in face order. The Blender reader
records a permutation by the three vertex indices of each triangle, sorted
from lowest to highest. The adapter applies it to the rows sent to the
solver. Winding, vertex indices and the mesh used for saved fingerprints
stay unchanged.

## Sewing straight edges

Version 31 shares the pull when sewing straight edges around a stationary
body. For matching stitch points, each free end of a long stitch takes
half the change in length in the inertial guess. Splitting a seam
still gives the shared pair just one correction.
This keeps neighboring stitches from pulling alternate panels first and
folding an edge over the next stitch. The correction is limited to 1 mm
per end per step and stops at the end of the shortening phase.
If any pair starts within half the average stitch spacing on either edge,
the whole run keeps its ordinary motion so close layers can slide.
Runs held at both ends by these close pairs also move with their layers.
A band holding both sides of an end steers the whole run.
The correction skips pinned pairs and guided folds. A seam with a curve, designed
gap or angle keeps its own path, as do runs that share its corners,
even when the angled seam has only two samples.
The usual contact and strain limits apply to the whole move.

Version 39 draws a band and its panel together early when the side seams
pull them across a lining. Otherwise the free edge of the lining beside
a zipper can slip through the opening and block the weld.

The opening must be narrow along the whole straight join, at most a tenth
of its length. Measuring against the full span keeps this check independent
of stitch spacing. At one end, straight side seams of at least three pairs
must pull both corners. Their far ends must reach narrow joins between
layers. If the side pull exceeds the span of a layer join, the cloth needs
room to slide and keeps its usual timing.

With both ends of a layer join pulled, the solver counts the combined
pull up to the length of that join. With one end open, as on a partly
closed zipper, it counts only the moving edge's half of the pull. The
band closes over the fraction of sewing time needed to cover its widest
gap at that pace, taking at least 5% of the time. The stitches between
layers keep their usual timing.

On a side pulling such a join, the interior stitches share the pull even
when both corners slide with the lining. If both corners at the other end
of the join have no side stitches, the solver guides each along the pull
from its attached end. It takes up half the lag behind that end's share
of the motion, leaving sideways motion free. The per-step limit falls
from 1 mm to zero as sewing finishes. Contact, stretch and crossing checks
still apply before welding.

## Sewing under a fold

Version 28 keeps the original construction limits. A visible gap below 2 mm
can still hide an unjoined seam. The solver must reach the exact body, close
the seam to within 1 mm, certify the entire move, and pass the stretch,
crossing and containment checks before replacing two edges with one.

A straight stitch can run through the free side of a return fold, even if
it started clear. During sewing the solver watches for this and opens the
flap when needed. A flat, extended flap follows its signed crease. The lift
pulls equally on the flap and its hinge and eases off as the edges meet.
Only connected panels get help straightening their seam edges. A corner
sewn to several different points can move opposite the next stitch to
keep the edge from doubling back. Two corners beside the same stitch
share that correction. Splitting a seam repeats the same pair of points
and adds no corner correction.

Version 34 draws a flexible flap back toward its crease as it opens.
This helps the incoming panel pass under the free edge. The guide needs
a straight hinge and a point beyond the first row across the sewn span.
A tab past the end of the seam adds no depth. Single-row flaps and
curved collars keep their original swing.

The guide measures how far each point lifted from its starting direction
relative to the hinge. It leads that lift by at most a fifth of the
point's original distance from the hinge. If contact limits the lift,
the spring pulls farther out along the flap. The guide ends at the join.
Contact and gravity can still leave a bend after landing.

Version 46 counts a corner within half the cloth thickness of a hinge
end when measuring flap depth. This keeps small placement changes from
making a second row look like an unsewn tab. The flap draws back in
the first sixth of sewing so a close incoming edge can pass underneath.
As the flap comes down, the guide eases its target toward the current
offset from the hinge. This damps the kick as the crease takes over.

On a narrow stand, a plain seam with just two stitches can twist
under the returning flap. If a stitch passes through the flap and a
seam endpoint shares a triangle with the hinge, temporary springs
keep each edge and its first row of neighbors moving together.
They pull on both ends at 0.4% of the stitch stiffness and ease off
as the seam closes. The solver skips seams with shared endpoints.

For a guided fold in free space or a guided garment with seam junctions,
reaching the edge of a contact bound schedules a refresh after a full
solver sweep. This gives the stitches a turn under the same limits.
For independent seams over a body or floor, the solver refreshes before
the next group of points moves so the cloth can slide as it lands.
Each move stays inside its bound. Fast motion can still trigger an
immediate refresh.

If a step would leave the panels crossed, the solver retries a shorter move
from the previous surface with both edges and their contacts still present.
The checks reuse the same surface tree as the other collision tests.

If the usual weld stays blocked, a second proposal moves each set of joined
points together. It shares the required correction with movable cloth at the
contact, within the original movement bounds. Both proposals must respect
the floor bound for every original cloth point, including nearby layers.
An obstructed seam can still refuse to close.

## Origin of SansarClothFit

Sansar releases SansarClothFit under Apache-2.0. See the
[credits](SansarClothFit/NOTICE) and [source map](SansarClothFit/port-map.json)
for the Gaia and Newton references. DesignBlender makes the following
changes to the library.

- `VbdScene.cpp` includes Eigen as `<Eigen/...>` instead of by relative path.
- `SeamConstruction.cpp` and `SeamModel.h` add the temporary guides described
  above. `SeamModel.cpp` clears them when rebuilding the seam model.
  `VbdScene.cpp` applies the guides, guards the step and retries blocked welds.
- `CpuExecutor.h` exposes its participant count for native regression checks.
- `CpuExecutor.cpp` scopes macOS workers to user-initiated priority through
  `thread_priority.h`. C API calls use the same scope. Previous priorities
  return afterward, and higher drawing priorities stay unchanged.
- `SeamModel.cpp` and `VbdScene.cpp` no longer average the rest positions of
  two panels at their seam. That gave wrong fold stiffness for most layouts and
  refused seams between mirrored edges, such as shoulders. Lengths and areas
  are measured within each panel, and joined particles keep the rest position
  of the first panel. A seam whose sides cross has no fold stiffness where they
  meet; before, it stopped the simulation.
- `SeamModel.h` and `SeamModel.cpp` add a signed rest angle to seam hinges,
  using the existing dihedral energy and force with a wrapped angle difference.
  The default remains zero. This small change is needed while seams are still
  closing; the original seam model only supports flat hinges. `capi.cpp` also
  writes the angle onto both boundary edges in `MeshInput::foldAngles`, so the
  existing weld keeps the fold after the seam closes. It converts mountain and
  valley signs using triangle winding, independently of edge or seam direction.
- `FabricModel.h` defines one added stiffness per metre of nonzero authored
  crease. `VbdScene.cpp` and `SeamModel.cpp` add it to internal, welded, and
  open seam hinges, scaled by rest edge length. Zero-angle edges keep their
  original stiffness. See `FOLDS.md` for the chosen value and measured limits.
- Interior sewing paths keep distinct particles and permanent surface stitches.
  Their offset follows the bisector of the two supporting faces; its normal
  derivatives participate in both vertex blocks and the static solve. The
  dynamic line search includes this same energy. No hinge is added between
  the sheets, and the supporting mesh's bending and authored folds remain.
  `VbdScene` closes these joins without welding them. C API behavior version 21
  admits interior mesh edges, derives their thickness/contact gap, selects a
  side using layers or arrangement, and measures `dbs_sewn` at that gap.
  Version 48 closes such a path on itself when its ends weld, as around a
  cuff. See `POCKETS.md` for the scope and reproducible checks.
- `VbdScene.cpp` applies settling damping relative to the carried pose when an
  animated outfit follows cached cloth. `cloth_separation.cpp` keeps that cloth
  apart during the carry and during startup layer arrangement; see `MOVING_BODY.md`.
- `VbdScene.cpp` calls the DesignBlender fast-motion check for guesses and
  color corrections, guards a stalled translation correction, and excludes
  frozen and hand-held points from the free cloth settling estimate, as described above.
- `Topology.h` adds optional `MeshInput::triangleFabrics`. `VbdScene.cpp`
  cooks each triangle's membrane, mass and hinge rigidity from it. Materials
  remain attached to source triangles through seam welding and snapshot
  restoration. `VbdScene.h` adds derived vertex rest areas: contact and settle
  calculations cannot divide mixed mass by one mesh density. `FabricModel.h`
  adds the shared harmonic-mean rule for hinges between fabrics. Mixed-cloth
  welds combine velocity by incident mass to conserve momentum at the join.
- `MeshInput::pointMasses` adds kilograms at original cloth points. The
  DesignBlender `hardware_weight.cpp` accumulates them after fabric areas are
  cooked; Fit and welds retain the original point mapping. Weighted seam welds
  conserve momentum. The existing moving-body carry and contact certificates
  stay unchanged; the subsequent solve uses full mass. See `HARDWARE_WEIGHT.md`.
- Combined outfits opt in through C API version 16. `Topology`, `Bvh`, contact
  gathering and surface validation omit pairs with no movable cloth. Kept
  garments also leave the automatic worker budget unchanged. The single-garment
  path retains its original pin, contact-area and search behavior.
- Outfit broad searches retain a 2q band until either side travels q/2. Rest-near
  self bounds share the contact search and keep their vertex/edge order.
  `piece_loads.cpp` skips triangles outside the requested lower layers.
- Left out: the importer for Sansar garment files (`V1Conversion`), which needs
  a file outside the library, `DynamicReplay.h`, and the project files.
- `VbdScene` includes tension-only elastic in its vertex blocks and energy
  checks, rebuilding neighbors through seam welding. Changed triangle metrics
  supply bending corner rest too; Fit scales elastic and those corners. See
  `ELASTIC.md` for the force law and measurements.

Make changes in `capi.cpp` where possible, so the copy stays easy to update.
When a C function signature, public struct layout or behavior contract in `capi.cpp` changes, raise `dbs_version()` there
and `_VERSION` in the Python backend.

## Mixed fabrics

Upstream grain coordinates are per triangle (`TriangleChart`); membrane
coefficients are cooked per triangle (`RestTriangle`), mass is accumulated at
vertices, bending is per hinge, and an open sewing chain has its own stiffness
and bending. Upstream supplies their physical parameters per mesh. Collision
friction, half-thickness and body clearance are mesh properties throughout
topology, detection, recovery, floor contact and the movement certificates.

The adapter passes a fabric table and one fabric index per triangle (introduced in C ABI 5).
Every triangle selects its piece's fabric, including the garment default.
Density, warp and weft stretch, shear, and bending use those local values.
A vertex shared by sewn pieces carries the sum of
all incident triangle masses, each density times rest area divided by three.
When an open seam closes, mixed-cloth velocities are combined by those
masses. A light piece cannot give a heavy piece an equal share of its speed.

We considered three ways to handle collision properties:

| Approach | Consequence |
| --- | --- |
| Separate meshes for each fabric | Needs cross-mesh sewing and welding changes; the existing weld operates within one source mesh. |
| Local collision properties in the vendor | Must change all primitive contact gaps, body recovery, floor terms and movement certificates, plus material ownership after welding. |
| One conservative collision value | Uses the existing collision and sewing paths without changing their topology or certificates. |

We use the last approach: the **largest thickness and highest friction among
assigned triangles** apply to the whole garment. Designers receive a warning
for each differing property. Thin cloth can stand farther from a body and
slide less readily in a mixed garment. The shared search radius checks this
actual thickness against every piece's spacing; even a small thick piece
raises the requirement for the garment. Clearance, Poisson contraction
(`nuWeftWarp = .2`), gravity, air drag and settle damping also remain shared.

Library 42 uses the bend across each edge. For a unit edge (x, y) in the
triangle's (weft, warp) chart, the bend direction is (−y, x). We use
`bendWarp x² + bendWeft y²`. Equal moduli use the original scalar directly.
Each side uses its own chart before and after welding. Fit and Steam
rebuild the weights from the updated rest lengths and areas.

Buckling reduces the slope of the bending moment beyond 32 m⁻¹. The
angular threshold t is that curvature times the two rest triangle areas
summed and divided by hinge length. For signed angle change d from rest,
cloth angular stiffness K and buckling b in [0, 1], the energy is

```
K / 2 × (d² − 0.98 b max(0, |d| − t)²).
```

The moment stays continuous with at least 2% of the original slope. Local
steps and settling use the same positive secant stiffness. Buckling is
reversible. It never reduces the extra stiffness of an authored fold.
At a join, b is the mean of the two sides.

At a boundary between fabrics, physical bending rigidity is the harmonic mean
`2 Da Db / (Da + Db)`, treating the two half-width supports as springs in
series. Either zero rigidity makes the join freely bendable. Equal fabrics
keep exactly their original rigidity. This rule applies both before sewing
closes and after welding; the existing rest-length and area factors remain.
Each sewing chain stays in one piece on each side. Its closing stiffness uses
the larger of the two fabrics' geometric-mean membrane stiffnesses. Authored
folds retain their signed angle and existing extra crease stiffness.

Equal bend values with zero buckling keep the original arithmetic. A saved
pre-change reference gave exactly equal positions (maximum difference 0 m)
for a hanging panel after 240 steps and internal/seam folds after 120 steps.

`scripts/build_native.sh` also builds `test_fabrics`; `scripts/test.sh` runs it
through the core tests. It checks triangle masses, warp/weft/shear energies,
mixed seam rigidity before and after welding, restored material, and collision
values, plus momentum when an open mixed seam welds. Blender tests compare
hanging panels with their separate runs in both grain directions, clamp stiff
and limp strips, sew a denim waistband to a light skirt on a body, and
exercise mixed frozen cloth, grabbing and folds.
The hanging length ratios match separate runs within 0.0001; whole-scene
settle damping and vertex coloring can change the small sideways drift.
After 30 simulated seconds, the stiff and limp strips' tips sag 28.4 mm and
77.0 mm respectively. These are finite-time measurements, not an equilibrium
calibration of the solver.

Run `tests/measure_fabrics.py` with Blender for a repeatable 10,918-point sewn
garment benchmark on an ellipsoid. It alternates one default fabric and a
default/denim pair, with equal collision properties, for three runs of 30
warm-up and 120 timed steps each. This includes physical sewing; differences
in material response can change contact work. Only material cooking does
additional work for assigning fabrics; stepping uses the prepared values.
On an Apple M4 Max, macOS arm64, Blender 5.3.1, median step times were
17.610 ms for one fabric and 17.570 ms for two (0.998 times the single-fabric
cost). Preparation took 0.096–0.100 s. This short sewing benchmark does not
establish long-run performance on deeply folded garments or other platforms.

The mixed self-contact regression verifies the conservative thickness and
frozen lower sheet. The self-impact tests also drop mixed layers from 400 mm,
with 5 and 20 mm particle distances in both orders, frozen and released lower
layers, and with and without a body. See `SELF_IMPACT.md` for the fast-motion
checks and their measured limits.
