# Open seams (#108)

The hanging arms obstruct the side seams on the rebuilt guide form. Its
12 mm voxel remesh joins the nearly touching arms and torso into solid bridges
at side-seam height. The joining chords enter the body. Cloth cannot close
there while keeping contact. No solver settings or welding rules were changed.
The current guide uses an armless form; this recreates the failure, not the
historical scene's exact 32 mm gap.

After 1,139 steps, right-side points 47/905 remain 65.0 mm apart and left-side
points 106/851 remain 68.2 mm apart; their chords enter the form by 25.1/20.0 mm.
The shoulders are 2.93/0.49 mm apart. Welding waits for all seams, so neither
shoulder is welded while the sides are obstructed.

The reduction uses two 54 × 5 cm bands (40 cloth points), a rectangular torso
and one joined arm (20 body points). The band fits the torso alone. With the
arm, points 2/23 stop 135 mm apart on opposite arm faces; their joining chord
passes more than 6 mm inside it. The other seam reaches 0.21 mm. Zero friction
gives the same obstruction; removing the arm welds both seams at step 181.
Coarsening to 20 cloth points no longer preserved the failure.

The 1.5 s construction ramp and later 16× closing-force continuation finish
long before 1,139 steps. The blocked gaps exceed the 10 mm weld admission
band; the subsequent 1 mm closure and contact checks are not the cause.
Waiting or increasing seam force cannot open a passage through this form.

For this top, move each arm 75 mm outward before remeshing and sewing:
arm centers X = ±360 mm instead of ±285 mm, radii 65 mm, torso half-width
215 mm. The nominal arm/torso gap becomes 80 mm. Keep the panels at Y = ±180 mm,
center Z = 1230 mm. All four seams weld at step 312. This is a checked working
pose, not a minimum clearance for other avatars. Keep real space under the arms;
placing cloth inside a solid bridge cannot help.

With the same clearance, all four seams also weld with the entire top and body
turned 90° about Z (step 274), or lying 90° about X (step 192). World gravity
stays downward; the guide sequence enables it after 150 steps and Fit 104%
after 250.

The reference held skirt and sample two-panel garment still weld at step 181.
Trousers start with 24 mm openings on a simple four-legged form, turned 40°
about Z and tilted 23°: both inseams and both outside seams weld on the front
pair at step 182 and the hind pair at step 181. These are separate fits on each
leg pair, with gravity enabled after sewing. With gravity on from the first
step, both pairs sew too. Two or three cloth crossings appear next to the open
seams at step 87 (front) and 58 (hind) and are gone by step 100; the sewn cloth
has none after 400 steps.

Run from the checkout with Blender 5.3.1 (macOS arm64 measured):

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -t 1 \
  --python-exit-code 1 --python tests/measure_open_seams.py
```

Case names after `--` select individual measurements. JSON and final NPZ
geometry in `build/` include seam pairs, endpoints, chord penetration, first
weld step and 22 checked poses per 1,139-step run. Checks reject inside points,
body/cloth triangle intersections and transverse cloth crossings. This is not
a continuous-time proof or a test of moving bodies, other platforms or exports.
The Simulation panel and elastic work are outside this change.
