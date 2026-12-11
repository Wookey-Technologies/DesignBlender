# Wind and tacks

C API version 21 keeps `dbs_set_wind` and `dbs_add_tack` from version 20 alongside
cached animated outfit separation. Garment schema 19 stores tack ends in flat
piece coordinates. Wind changes velocities before the existing step, and tacks
use the existing area-weighted point-hold forces and safe movement checks.

`wind.cpp` integrates a two-sided plate force over incident triangle area,
using the current normal and air velocity relative to cloth. Air density is
1.225 kg/m³, normal drag is 1.2 and tangential drag is 0.05. The area force is
divided by vertex mass, so particle refinement does not amplify it. A bounded
impulse keeps extremely light cloth from accelerating past the wind in one
step. Wind ramps with sewing. Changes wake the existing dynamic warm start.
Seeded smooth lattice noise supplies spatial eddies advected by mean wind and
1.2-second gusts; no random generator or wall clock participates.

`tacks.cpp` draws a tension-only thread in at 0.5 m/s, at most 10 mm ahead of
cloth that cannot follow. It waits for sewing and raises the freer cloth end
on the chosen side to fold level cloth. Grips cover a 10 mm pattern radius and
their total stiffness is normalized by area. Touching cloth ends leave two
half-thicknesses plus 1 mm; body targets use body clearance, half-thickness
and 0.5 mm. Frozen cloth stays fixed. Body ends use barycentric places on the
collision surface at every pose. Combined outfits offset cloth grips and keep
body places in world coordinates. The library retains the existing combined
mesh convention of using its thickest fabric's collision thickness.

Empty wind and tack lists take the previous path without changing solver
arithmetic. The native and Python versions must both remain 21.

`tests/blender/test_wind_solver.py` checks particle refinement, deterministic
gusts, plate orientation, a gale on light cloth, waking and stopping wind.
`tests/blender/test_tack_solver.py` checks a folded corner at 20/10 mm, smooth
closing, thread length, frozen cloth and body motion, with zero crossings and
positive body clearance. `tests/render_wind_tacks.py` writes the four inspected
examples and their measured crossings and clearance to `build/`.

`test_animation_outfit.py` combines animated wind, a body tack and a jacket
over a recorded shirt for 16 frames. Calm and untacked runs check that wind
and the tack affect the cloth. Every frame checks body penetration, cloth
crossings and layer order; the shirt's recording stays byte-for-byte unchanged.

The inspected 10/20 mm examples had zero cloth crossings and zero inside-body
samples (vertices, edge midpoints and face centers). The corner closed to
2.17 mm, the swag and moving swag kept at least 2.50 mm body clearance, and
the side-wind skirt kept 2.37 mm clearance with a 65.67 mm mean hem shift.
`tests/measure_wind_baseline.py` compared twelve snapshots each of buttoned
panels and a body-held skirt against pre-feature commit `cc01014`: every
coordinate was bitwise identical. These are geometry checks, not speed claims.
