# Hardware weight

Hardware stores grams; `ClothInput.point_masses` and C ABI 14's additive
`dbs_add_point_masses` carry kilograms per original cloth point. Empty and
all-zero inputs retain the original arithmetic. Mass is added after cooking
fabric areas, so membrane, bending, contact area and elastic stiffness stay
unchanged. Original point mappings retain mass through Fit, snapshots and
immediate or delayed seam welds; weighted weld velocities conserve momentum.
Moving-body admission and its geometric carry are unchanged. The subsequent
world-space inertial solve uses the full mass, including on animated bodies.

The projected mesh's convex footprint selects cloth points, with the holding
triangle included. Positive area weights are balanced about the fastening,
conserving total mass and its first moment. Degenerate or missing footprints
use the holding triangle's barycentric weights. Footprint searches stay within
the source piece.
The initial added/cloth mass ratio is limited to 10,000 at each point. All
loads on a piece receive one reduction, preserving their individual centers
and relative weights; the warning gives the actual total used. Authored grams
stay saved. This is a conservative conditioning guard, not a rupture model.

On macOS arm64, Blender 5.3.1, strict native floating point, `test_hardware_weight`
settles an 80 × 240 mm hanging coupon for 2,400 steps at 1/120 s. Its membrane
modulus is 150 N/m and density 0.04 kg/m². The small-strain estimate is
`extension = MgL/(Ew) + density*g*L²/(2E)`.

| Spacing | 5 g extension | 10 g extension |
| --- | --- | --- |
| 10 mm | 1.0384 mm | 2.0086 mm |
| 20 mm | 1.0515 mm | 2.0102 mm |
| 40 mm | 1.0447 mm | 2.0031 mm |

Analytic extensions are 1.0563 and 2.0373 mm: error below 1.8%, spacing spread
below 1.3%. Separate native checks verify added gravity force (20 g = 0.1962 N),
free-fall momentum, unchanged stretched/bent energy, Fit and seam conservation.

`tests/measure_hardware_weight.py` also runs two 160 × 240 mm chiffon layers
over an ellipsoid, at 10/20/40 mm spacing, with 0.1/10/2,000 g and static or
translating/deforming bodies: 18 cases, each 240 steps. The 80 mm square
footprint carries 1,721.7/1,659.2/2,000 g for the requested 2 kg; smaller loads
are retained. Every case stays finite with zero sampled cloth crossings,
minimum body clearance 1.639 mm and maximum step motion 13.201 mm. Animated
carry reports 0–833 refused moves per case to protect contact; the existing
frame report exposes those limits. These two-second
cases do not establish unrestricted animation or long-term heavy-load accuracy.

Against the pre-weight `fb61e30` library, 240 static and 240 moving-body steps
without weights are bitwise identical. Save that backend/library as
`build/main_backend.py` and `build/main_solver.dylib` to repeat this comparison
with the measurement script. Native tests also compare omitted and explicit
zero masses for 240 steps. No Windows or Linux measurements were made.
