# Layers and pressure

Schema 11 adds an integer layer (default 0, −1000 to 1000) and signed pressure
in Pa (default 0) to each piece. Old documents migrate to zero. The existing
piece-treatment edit carries both fields through linked edits, copies, mirrors,
cuts, cutouts and resizing. Joining different settings keeps the first piece's
values and reports the difference. The Cloth tab uses the existing field undo
and Escape snapshots.

## Outside and recovery

Find the nearest lower-layer surface within 25 cm. Its front normal is averaged
over the incident faces when the closest feature is an edge or vertex. Within
25 cm of a solid body, choose its sign to point away from the body's nearest
surface at that feature. Otherwise keep the lower cloth's authored front.
There is no body center, body axis, world up or human anatomy in this rule.
Cloth beyond an open edge, such as the chest of a shirt above a waistband,
normally hangs freely.

Before admission, repair the private starting shape from low layers to high
layers. Vertices, edge midpoints and face centers propose outward corrections
toward a gap of cloth thickness plus 1.5 mm. Neighbor averaging spreads the
correction; each pass moves at most 5 mm, with at most 128 passes per layer.
The welded particle map keeps initially closed seams together. Frozen points
and boundaries shared by different layers receive no correction. Self-crossing
or body-penetrating endpoints are refused before publication; an arbitrary
knotted fold is not promised a solution.

During sewing and draping, wrong-side vertices receive temporary springs with
1000 N/m³ times their rest area and targets at most 5 mm away. Targets and
coefficients freeze for one outer step. Their energy and tangent enter the
ordinary solve and line search. Once a point is on the outside, ordinary
cloth contact usually keeps it there without a spring.

While sewing an outfit, a closing seam can pull the outer cloth around a
fixed opening such as a shirt armhole. The guide covers moving stitch points
and their immediate mesh neighbors on the same layer. It aims for the starting
gap only where the closest feature is an open edge within the contact search
radius. Coincident edges stitched together count as closed even before welding.

The guide freezes the surface normal for one step and acts only along it,
so the cloth can slide along the edge. It stops when the stitch reaches weld
tolerance or its target stops shrinking. Frozen seams and prescribed animation
cannot activate it. All body, frozen cloth, swept contact and element checks
remain in force. Equal layers bypass the entire treatment path.

## Pressure work

For each triangle, each corner receives `p cross(b-a,c-a) / 6`. This is pressure
times current area times the current front normal, divided equally among its
corners. Welding accumulates both panels' contributions. Frozen pieces supply
no pressure. Forces refresh each outer step and remain fixed through its
Newton colors and line searches. The step potential is the linear work
`−sum f dot (x-reference)`, with a reference frozen for the step. This lagged
follower load also enters the physical residual and settling check; it is not
an origin-dependent open-surface volume.

On closed cloth, oriented area vectors sum to zero. The existing certified
translation correction includes the pressure resultant for each connected
garment, preventing internal inflation from creating numerical drift while
allowing open cloth's actual net load. Pins, held bands, elastic and membrane
forces still participate normally. Fit changes rest lengths and mass, while
pressure continues to use current area. The ordinary stretch recovery and
collision bounds handle large loads. Values outside ±100,000 Pa (about one
atmosphere of pressure difference), or nonfinite values, are refused at both
the document and solver boundary.

## Measurements

Blender 5.3.1, macOS arm64, one solver thread:

| Check | Result |
| --- | ---: |
| Two sewn 100 mm square panels, 100 Pa, fixed perimeter, half-height | 5.108730 mm |
| Analytical half-height for the same eight-triangle membrane | 5.108730 mm |
| Free closed cushion at 100,000 Pa, maximum material stretch after 600 steps | 1.164632 |
| Layered tube starts, sewing and gravity, 21 runs: sampled burial / crossings | 0 / 0 |
| Frozen lower tube, maximum movement | 0 m, bitwise still |
| Untreated garment against local main, 600 paired steps | bitwise identical |

For the cushion, each square has four triangles meeting at its free center.
With half-width `a`, zero bending, warp/weft stiffness `E` and Poisson ratio
`nu=.2`, center equilibrium gives `h³=2 p a⁴ / (3 E/(1-nu²))`.
The test compares the measured height to this value within 1.5%.

Tube tests dress a second garment over a retained drape from inside, crossing
and outside starts on upright, tilted and four-legged bodies, with free and
frozen lower cloth. Open upper seams are also closed on the upright body.
Recovery cases isolate order with gravity off; a held upper tube also settles
under gravity over a frozen lower tube.
Every run checks body burial and transverse cloth crossings at admission and
every 30 steps. Other tests cover a pocket on a frozen panel without a body,
pressure signs, follower rotation and area, energy derivatives, pins, held
bands, elastic, shrinkage, Fit, settling, document operations and UI undo.

The local `SCLTHP01` v1 codec in `sansar_payload.py` has fixed particle,
triangle, seam and fabric records, with no layer, collision-order or pressure
field. Export retains the drape and warns once for these two settings. Sansar
client wear, other operating systems and general knot recovery are untested.

Build with `scripts/build_native.sh`; run `scripts/test.sh` and
`scripts/test_ui.sh`. The optional local main comparison uses the archive and
build commands in [ELASTIC.md](ELASTIC.md).
