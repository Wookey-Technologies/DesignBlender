# Held bands: issue #62

Measured 2026-12-10 on an Apple M4 Max, macOS arm64, Blender 5.3.1. Units are meters,
kilograms and seconds. No AC9 source was consulted.

## Holding a band

`core/held_points.py:attachment_points` returns enabled attachment IDs and
sorted, unique indices into the garment mesh. It measures straight-line
pattern distance to the authored spans, including partial and reversed spans,
curves and internal lines. A span affects only its own piece. Off and absent
pieces are skipped; frozen pieces remain in this list for future export.

Each triangle contributes one third of its flat area to each corner. The
spring coefficient at a point is that area times the attachment's stiffness
in N/m³. Contributions add when seams weld or attachments overlap. Fabric
density affects mass, independently of spring area.

The existing grab spring supplies the force. A small adapter in
`native/body_holds.cpp` follows the nearest horizontal slice of the static
body at each point's original height while sewing. It leaves tangential
velocity free and damps height motion. Open seams get 16 solver iterations
and at least 9.5 mm of target clearance, leaving room for the certified joining
chord. Closed seams return to four iterations and the ordinary cloth/body
clearance. Once every held point is within 15 mm of its surface target, that
attachment keeps its surface positions and damps spring motion in all axes.
The rest of the cloth keeps its ordinary dynamics and damping.

Frozen points keep their world locks. The hand replaces band springs on its
grabbed points until release. Original held heights are saved on the finished
mesh with the body, document and visible-shape identity. Repeating Simulate
reuses these heights; a changed placement, body or garment starts new targets.
The mesh properties take part in Blender undo and redo. There is no garment
schema change. The C interface is version 6.

No body: Simulate runs without holding and reports one warning. A band 13 cm
away is pulled in by the regression test. A band at a height outside the body
asks the designer to place it beside the body at its intended height.

## Default stiffness

The default is **30,000,000 N/m³**, shared by all fabrics. Trials use a 45 cm
flared denim skirt, 3 cm of waist ease, and the reference body below. Values
are the worst held point's downward displacement after six simulated seconds.

| Stiffness (N/m³) | 20 mm points | 10 mm points |
| ---: | ---: | ---: |
| 300,000 | 52.494 mm | — |
| 3,000,000 | 3.195 mm | 6.578 mm |
| 30,000,000 | 2.259 mm | 3.312 mm |

The weaker candidate misses the 5 mm requirement at fine spacing. The chosen
value uses area scaling, rather than changing strength with particle distance.
The regression bounds final band motion below 0.5 mm per step and below 1 mm
over half a second. The automated Blender view on a cylindrical body shows
the supported band and a normally draping hem without a localized indentation.
Three restarts from a five-second drape changed mean held height by 0.060 mm;
the largest held-point movement was 0.777 mm in 3D.

## Reference-body measurements

The body is read only from the Sansar repository:

```
git -C /Users/joecallahan/localDev/sansar show \
  origin/codex/blender-clothing:Plans/BlenderClothing/fixtures/any-avatar/male_body_collision.obj \
  > build/male_body_collision.obj
```

Run `tests/measure_held_bands.py` in background Blender after building the
library. The skirt is two flared panels, 45 cm long, with 0, 3 or 6 cm of
waist ease. It starts around the body with open side seams and its waist at
1.050 m. The actual torso slice sets the waist length; separate arm slices
are excluded. Silk Satin is 90 g/m², Cotton Poplin 120 g/m² and Denim 400 g/m²,
using the repository presets without altered thickness or collision settings.

[The accompanying CSV](held_bands_measurements.csv) records waistline and
whole-band height every half second, mean and worst sag, signed clearance and
the number of points inside the body. Whole-band mean height varies with the sampled rows; sag is always
relative to those same points' original heights. Clearance uses closest
features and angle-weighted pseudonormals, with an independent core inside-body
check at the final pose. These are finite-time measurements, not an equilibrium
calibration or a continuous intersection proof.

| Fabric | Spacing (mm) | Ease (cm) | Waist at 6 s (m) | Mean sag (mm) | Worst sag (mm) | Peak sag, 0–6 s (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Silk Satin | 20 | 0 | 1.049656 | 0.080 | 2.279 | 7.638 |
| Silk Satin | 20 | 3 | 1.049719 | 0.064 | 1.984 | 6.639 |
| Silk Satin | 20 | 6 | 1.049775 | 0.043 | 1.888 | 6.708 |
| Silk Satin | 10 | 0 | 1.049529 | 0.144 | 3.254 | 9.021 |
| Silk Satin | 10 | 3 | 1.049621 | 0.133 | 2.850 | 9.976 |
| Silk Satin | 10 | 6 | 1.049679 | 0.123 | 2.686 | 9.185 |
| Cotton Poplin | 20 | 0 | 1.049622 | 0.095 | 2.408 | 8.688 |
| Cotton Poplin | 20 | 3 | 1.049690 | 0.074 | 2.037 | 7.690 |
| Cotton Poplin | 20 | 6 | 1.049775 | 0.051 | 1.831 | 7.863 |
| Cotton Poplin | 10 | 0 | 1.049494 | 0.153 | 3.386 | 8.803 |
| Cotton Poplin | 10 | 3 | 1.049592 | 0.143 | 3.026 | 10.278 |
| Cotton Poplin | 10 | 6 | 1.049661 | 0.121 | 2.672 | 9.608 |
| Denim | 20 | 0 | 1.049500 | 0.166 | 2.913 | 9.337 |
| Denim | 20 | 3 | 1.049610 | 0.119 | 2.259 | 9.215 |
| Denim | 20 | 6 | 1.049703 | 0.089 | 1.978 | 9.296 |
| Denim | 10 | 0 | 1.049347 | 0.221 | 3.920 | 12.028 |
| Denim | 10 | 3 | 1.049494 | 0.190 | 3.312 | 14.277 |
| Denim | 10 | 6 | 1.049572 | 0.171 | 2.822 | 12.654 |

All 18 skirts closed. All 234 snapshots had zero cloth points inside the body.
The smallest sampled clearance was 2.143 mm. The largest final held-point sag
was 3.920 mm. Sewing can briefly move individual band points farther than their
final sag; the last column includes those transients.
Across all samples, mean waistband sag stayed below 3.822 mm and mean waistline
sag below 2.916 mm.

## Step cost

`tests/measure_hold_step.py` compares main (`cee79df`) with this branch on the
same 10,071-point mesh, with and without a body. It alternates individual
steps and their order after 120 warm-up steps, then measures three windows of
90 steps. The main bridge and library are saved in `build/` before rebuilding.
Every comparison requires bitwise-identical positions.

| Unmarked case | Points | Main ms/step | This branch ms/step | Difference |
| --- | ---: | ---: | ---: | ---: |
| fall | 10,071 | 9.726 | 9.835 | +1.12% |
| body | 10,071 | 16.816 | 16.834 | +0.11% |

Timing windows overlap. Both unmarked cases have bitwise-identical positions.
A separate 9,642-point held denim skirt on the male body measured
20.439 ms/step during seconds 4–6. That scene has a different body and
contact pattern, so this is a supported-garment cost, not a pure spring overhead.
It closed, had no inside-body points in the snapshots, and finished with
4.785 mm maximum held-point sag.


No attachment allocates no band buffers and performs no body target queries
per step. Marked garments spend extra work while sewing, then return to the
ordinary four solver iterations with spring updates only at held points.

## Export and limits

Sansar v1 output omits attachments and keeps all pin weights zero. It warns
only for enabled attachments on exported pieces. The existing v1 verifier
accepts the result. This change adds no v2 exporter.

Tests cover exact spring force, area and welded contributions, flat-panel
sliding, both spacings, heavy drape, repeated runs, dragging, frozen and mixed
cloth, missing and distant bodies, saved heights, settling, undo and redo.
The small fold coupons now use one worker: all 13 fold tests take 26.1 s in
the measured run, with bitwise-equal line and open-seam poses against the
automatic worker count after 1,200 steps.
Only a static body and macOS arm64 were exercised. Moving bodies, other
platforms, other shapes and long-term motion were not established.

## Validation

- `scripts/test.sh`: 309 core tests (17.412 s), manifest validation and 247
  Blender tests (717.153 s), all passed.
- `scripts/test_ui.sh`: 93 GUI tests, all passed, including held-band settling,
  continuing the drape, undo and redo.
