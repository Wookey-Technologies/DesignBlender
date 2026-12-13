# Wind and tacks

Library 45 keeps the `dbs_set_wind` and `dbs_add_tack` calls introduced in
version 20. Garment schema 19 added tack ends in flat piece coordinates.
Wind changes velocities before each solve. Tacks use the area-weighted
point-hold forces and safe movement checks.

`wind.cpp` applies drag along the air velocity relative to the cloth.
Each corner gets one third of its triangle's area. The drag coefficient
is 0.05 over that area, plus 1.15 over the area projected across the flow.
Either side facing the air gives 1.2. Air density is 1.225 kg/m³. The model
omits lift. Previously the force followed each triangle's normal, so a small
fold could steer a gust sideways and twist the cloth differently on each mesh.

Dividing by vertex mass keeps the initial acceleration independent of particle
spacing. A bounded impulse keeps light cloth from accelerating past the wind in
one step. Wind ramps with sewing. A change of 5 cm/s in the air at the cloth,
averaged by mass, wakes the cloth. A swing through steady air can die away.
The solver measures motion and eases into rest on the same time scale as
at 120 Hz. Each free panel keeps its world momentum and uses the translation
correction, even with gravity off or another garment or body in the scene.
Once the cloth touches the floor the local solve handles floor friction.
Seeded smooth lattice noise supplies spatial eddies carried by the mean wind
and 1.2-second gusts. Only simulation time advances the gusts.

With wind, `dbs_step` aims for 600 solves per second. It carries fractional
counts over to the next call. For example, 119 calls take 114 sets of five
and five sets of six solves. Each call divides its time equally among those
solves. Faster animation samples always get at least one solve. A pose
already moved the cloth once, so each solve uses its share of that motion
to recover the body velocity. If the cloth update fails, the animation keeps
the carried pose and advances the gusts and eddies for the full interval.
Empty and zero-speed winds keep one solve.

At 3 m/s, a flat 150 g/m² panel facing the wind starts at 44.1 m/s² at
both 10 and 20 mm spacing. At 120 Hz the wind alone predicts 3.06 mm of
travel from rest. Near a fixed edge the strain limit cuts this motion back
more often on fine cloth. At 600 Hz the first push is 0.12 mm.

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
arithmetic. The native and Python versions must match.

`tests/blender/test_wind_solver.py` compares mean shape, flutter and the last
frame at 24 matching pattern points over seconds 2–4 for clean and noisy
starts at 10, 15 and 20 mm. Two space pins check the presets and 119 versus
120 Hz. Free panels check falling to the floor, moving bodies and distant
garments. `tests/native/moving_body.cpp` checks the solve count and gust
timing after a refused update.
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
