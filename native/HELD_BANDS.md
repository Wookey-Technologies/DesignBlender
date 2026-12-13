# Held bands (issue #62)

Enabled spans select points by flat distance within their pattern piece. Each
spring uses one third of its incident triangles' flat area times stiffness in
N/m³. Welded and overlapping contributions add. Density changes mass without
changing support area. Force is exactly coefficient × displacement.

The default is **30,000,000 N/m³** (6,750 N/m for a 15 mm square). With few
local passes per step, a soft band sags more than garment weight divided by
spring stiffness. The default is a firm hold chosen to compensate for that
limited convergence, **not a material value**. Once sewing and motion stop,
[the final coupled solve](DRAPE.md#settling-a-garment) keeps the band springs
at their reached targets.

Each point keeps the cloth direction transverse to its nearest span. Targets
follow the nearest body section in the starting plane perpendicular to that
direction; clearance remains in that plane. A missing section uses the nearest
surface. Gravity and body orientation do not choose the direction.

Marked garments use one sewing pass and four draping passes. Open seams keep
at least 1.6 times the collision search radius clear for their joining chord,
then use ordinary skin clearance. A point anchors within half the radius of
its target below 5/3 times the radius per second. Springs
damp transverse motion while sewing and all motion once anchored. Frozen
cloth and hand dragging take priority. Marked collision searches use half
the unmarked radius, retaining the fabric's required clearance;
this avoids unnecessary nearby-cloth bounds. All movement checks remain.

Finished meshes save starting positions and directions, keyed by garment,
body and visible drape, through undo/redo. Height-only records are not reused.
ABI 8 retains scalar Z gravity. Without a body, simulation takes the ordinary
path with one warning. Unmarked garments allocate no band buffers.

`tests/native/holds.cpp` checks exact force, rotated targets and damping,
sewing, welding, collision clearance, frozen cloth and hand priority. Blender
regressions cover 0/30/60/90 degrees with gravity off, a horizontal cuff and
neck with real gravity, curved necklines, continuation and a heavy skirt.
Run `scripts/test.sh` and `scripts/test_ui.sh` for the regular and GUI suites.

`tests/measure_held_bands.py` checks six-second fits against the read-only
`build/male_body_collision.obj` fixture from Sansar's `origin/codex/blender-clothing`,
`Plans/BlenderClothing/fixtures/any-avatar/`. All 18 reference skirts closed;
worst final mean sag was **2.143 mm**. Denim at 6/4 mm also completed, with
mean sag **2.231/2.463 mm** and worst points **6.631/7.683 mm**. All 260 sampled
poses had no inside points. Limits are 5 mm final mean sag and 10 mm at an
individual point for fine meshes.

`tests/measure_hold_step.py` alternates variants with one solver thread and
process CPU time. At 20/10/6 mm spacing, held/unmarked draping ratios were
**0.825/0.750/0.692**, sewing **1.484/1.710/1.698** (limits 1.2×/2×).
One, four and eight passes all closed on step 181 with similar sag; one was
sufficient. Unmarked 10,071-point fall and contact runs were bitwise identical
to main. Measurement output stays in `build/`.

Only static bodies on macOS arm64 are exercised. Moving bodies, other platforms
and long-term wear remain untested. Sansar export records enabled bands
as body attachments with particle weights based on covered rest area. An
explicit stiffness travels with the band. If unset, the [v2 format](../docs/sansar-cloth-v2.md)
defaults to 500,000 N/m³.
