# Loose cloth samples for Sansar

Eight plain, original reference fits for [issue #152](https://github.com/Wookey-Technologies/DesignBlender/issues/152). There are six male samples and female versions of the short skirt and sash top. Every GLB contains cloth only. Every Blender file contains one garment Empty and its cloth mesh, with no body, armature, animation or linked library. These fits were draped with solver library 16, then rechecked on main through library 21 and its stricter cloth crossing check. Their vertex labels now follow JSON's canonical point order. Every original point position and triangle is preserved; no fit needed redraping.

Each `<name>.v2.glb` uses the [v2 format](../docs/sansar-cloth-v2.md).
The file stores physical fabrics, flat pattern coordinates for each piece,
welded seam paths and body bands. The render vertices carry
`_SANSAR_PARTICLE` bindings to welded particles. Each GLB passes the
exporter's format checks. Sansar client support has not been tested.

## Files

For each garment, `.jpg` shows the flat pattern and front, side and back
views. Open `.blend` to edit the garment. The `.garment.json` contains the
same garment document in plain text. The `.metrics.json` records the measured
fit and decoded export values. The `.holds.json` records the support points
used by the Blender simulation.

The Blender files are scene-only library writes. They omit screens, workspaces and saved file browsers; FileGlobal has an empty filename. Verification decompresses every Blender frame and scans all delivered assets for home, user and temporary paths. It then reopens each Blender scene and checks its document, cloth and export.

The skirts and cape also keep their original band reference positions and directions in the Blender mesh. Selecting the same reference body and continuing the saved drape reuses those frames. The verifier checks them against the original placement and the saved support points.

The reference bodies are the published `av2-high-male.fbx` and `av2-high-female.fbx`, using `def_male_fullbody` and `def_female_fullbody` in their imported poses. Units are meters, with no rescaling or posing of the bodies. Body geometry is never saved. The saved drape record uses the prepared body's hash; the current add-on's stock-body ID registry is empty.

## Rebuild

Use the checkout's add-on and Blender 5.3.1. Put `blender` on your command path. Set `BODIES` to a folder containing the two reference FBX files and `OUT` to an empty working folder outside the checkout. Run from the repository root:

```sh
for kind in short-skirt midi-skirt hoodie scarf tie-top cape; do
  blender -b -t 1 --python-exit-code 1 --python test-garments/build.py -- \
    --bodies "$BODIES" --output "$OUT" --garment "$kind"
done
for kind in short-skirt tie-top; do
  blender -b -t 1 --python-exit-code 1 --python test-garments/build.py -- \
    --bodies "$BODIES" --output "$OUT" --garment "$kind" --body female
done
```

`recipes.py` contains the pattern functions. They use the add-on's drawing, starter, sewing, fabric, guide and attachment features. `build.py` imports the requested skin, places the pattern, runs the add-on solver, measures the result and exports one GLB. It fails if the finished garment or continuation fails its checks, or the exporter refuses the garment, preserving the exact refusal in metrics. It also saves cloth-only Blender documents and temporary cloth arrays for inspection. No body array is written. The input adapter is for these named Sansar reference rigs. To fit a pattern to another body, use the add-on's placement and fit tools.

The hoodie starts with its rounded panels wrapped around a crosswise cylinder. Their back and crown edges meet on the middle plane, with the move spread through 12 cm of each panel. The reference assembly starts 60 mm higher for clearance. This is an arranged cloth edit, equivalent to joining those edges with proportional editing; the cylinder alone does not describe the whole start.

Hoodie construction runs with gravity off. A native sewing stall remains at some pullover seams. The builder uses the supported cloth grab on those body pieces only, over 30 mm patches moved 35 mm outward. It tries at steps 180, 300, 420, 540 and 660 when needed, releases within 60 steps, and releases before gravity starts. During sewing it never selects hood vertices for a grab. Once fully sewn and settled, it restarts that sewn cloth, lifts the hood clear of the head, moves it back and lowers it onto the upper back. A second released cloth grab averages the two panels with their reflected shapes. Each posing stage settles freely before continuing. No grab, pin, pressure or attachment supports the delivered hood. Hood folds are sensitive to the arrangement; the builder rejects results outside its settling and balance limits. See the sewing limitation below.

The skirt waists use tape measurements over the full band height, rather than the largest body radius. Their shorter band patterns start on a larger clearance circle with gaps to sew; the gores start 6 mm below the band. They also sew with gravity off before settling. The three rebuilt bands have no hard center-back pinch in the inspected close views.

Create a picture after a build, for example:

```sh
blender -b -t 1 --python-exit-code 1 --python test-garments/picture.py -- "$OUT/short-skirt-male"
```

The short pattern test needs no body, Blender scene or network:

```sh
scripts/test.sh tests/core/test_test_garments.py
```

Read every delivered GLB and inspect every saved Blender document, without a body file:

```sh
blender -b -t 1 --python-exit-code 1 --python test-garments/verify.py
```

The package staging script starts inside `designblender/`; it does not include this folder. A staging probe checked that no sample assets enter the package.

## Fabrics

These are the add-on's physical starting presets, not measurements of a particular bolt of cloth. Warp/weft stiffness and shear are N/m. Bending values are in micro-N m; thickness is the draping thickness.

- **Chiffon**, short skirts: 40 g/m², 0.3 mm; warp/weft 1500/1500, shear 6, bending 1/1, friction 0.25.
- **Denim**, midi skirt: 400 g/m², 1 mm; warp/weft 6000/4500, shear 80, bending 45/30, friction 0.40.
- **Cotton jersey**, hoodie: 180 g/m², 0.6 mm; warp/weft 400/250, shear 60, bending 3/2.5, friction 0.35.
- **Wool suiting**, scarf and cape: 260 g/m², 0.6 mm; warp/weft 3000/2500, shear 30, bending 12/9, friction 0.35.
- **Cotton poplin**, sash tops: 120 g/m², 0.4 mm; warp/weft 3000/3000, shear 25, bending 6/5, friction 0.30.

V2 keeps the physical values listed above. All eight files now store `damping` of **1.81364 s⁻¹** (rounded here). This matches the [free motion measured in DesignBlender](../docs/sansar-cloth-v2.md#material-model-and-conversion), where cloth retains 98.5% of its speed every 1/120 s.

## Support in Sansar

In `*.holds.json`, **`particle` is the zero-based welded particle ID from
`_SANSAR_PARTICLE`**. Several render vertices can use the same ID.
The coordinates are Sansar Z up and +Y forward, in meters. For each point the file gives the fitted held position, body anchor, offset, reference position, across-band direction and stiffness in N/m. Bind the held position to the reference body, or use the anchor and offset to make the same body-relative target.

Each point's `stiffness_N_per_m` is **30,000,000 N/m³ times that source point's flat cloth area in m²**. At welded corners, several source points can share one particle: **add their stiffness values** to obtain that particle's spring stiffness. Triangle indices and barycentric coordinates refer to the add-on's prepared collision mesh, identified by its saved hash. `body_anchor_m` also lets an importer locate the anchor on its own copy of the reference skin.

V2 includes the three skirt waist bands and the cape shoulder band, with unique welded particle IDs and covered-area weights. These bands have no explicitly authored stiffness, so the exported v2 default is **500,000 N/m³**, softer than the Blender support recorded in `.holds.json`. The exporter clips triangles against each band's flat area to calculate weights. This can select different particles from the source points in `.holds.json`. The decoded support counts, areas and effective stiffness are in `export_v2.supports` in each metrics file. The native `.blend` and `.garment.json` retain the attachment spans, width and unset stiffness. The hoodie, scarf and tops have no body-held particles in the GLB. Only the short upper ends of the sashes are sewn. Their other edges remain free.

## Samples and measured fits

All listed counts come from reading the exported GLB. Each fit and its continuation passed Inside Body, cloth crossings, open seams, seam lengths and seam orientation checks. The independent measurements also cast cloth edges against the body and body edges against cloth, and find the minimum distance between the triangle surfaces. Stretch is the largest singular value of each triangle's deformation from its flat rest shape, expressed below as extension. Remaining speed is the largest particle speed in the last step.

A settled fit uses the add-on runner's per-piece 95th-percentile movement rule over 60 steps, with an added 5 mm maximum movement limit and a 0.01 m/s maximum remaining speed limit. The continuation is another 60 steps at 1/120 s, with the same running solver state and support. The export uses the fitted shape before that continuation.

Those settling and continuation numbers come from the original library 16 runs. Both saved stages pass current checks. A separate fresh restart of each fully sewn fit on library 20 stayed sewn and passed all five checks after 60 steps, but moved 32.1–65.1 mm. Those restarted states are not settled under the 5 mm rule; their measurements are recorded under `restart_library20`. The files keep the accepted reference shapes; their saved settled flag does not establish equilibrium after a fresh solver restart.

### Short flared skirt, male

Four flared chiffon gores with a separate 35 mm waistband. Tests swing, folds and flare. Waist body band across the four waistband pieces. Estimated dry cloth mass: 22.5 g.

**3,412 particles.** Minimum surface gap 1.111 mm; largest local extension 12.50%; remaining maximum speed 0.00540 m/s. All seams are welded, with 0 mm paired gap. After another 60 steps, maximum movement is 2.140 mm.

[V2 GLB](short-skirt-male.v2.glb) · [Picture](short-skirt-male.jpg) · [Editable cloth](short-skirt-male.blend) · [Measurements](short-skirt-male.metrics.json) · [Support points](short-skirt-male.holds.json)

### Midi skirt, male

Four denim gores to mid calf, with a separate 35 mm waistband and extra room at the hem. Tests heavier cloth and leg contact. Waist body band across the four waistband pieces. Estimated dry cloth mass: 358.2 g.

**3,392 particles.** Minimum surface gap 0.501 mm; largest local extension 10.97%; remaining maximum speed 0.00313 m/s. All seams are welded, with 0 mm paired gap. After another 60 steps, maximum movement is 1.411 mm.

[V2 GLB](midi-skirt-male.v2.glb) · [Picture](midi-skirt-male.jpg) · [Editable cloth](midi-skirt-male.blend) · [Measurements](midi-skirt-male.metrics.json) · [Support points](midi-skirt-male.holds.json)

### Hoodie, male

Cotton jersey pullover with two-piece sleeves and a rounded two-panel hood, worn down on the upper back. Tests shoulder support, sleeve contact and hood folding. No body holds; the pullover rests on the shoulders. The hood and cuffs are free. Estimated dry cloth mass: 217.5 g.

The back has a centered hanging fold rather than the old knot at one side. The opening is clear and the two sides are roughly even, with visible folds and coarse facets near the neck and crown. The worn-up trial still folded unevenly and was rejected. This is a hood-down reference fit, not a demonstrated smooth worn-up hood.

**3,389 particles.** Minimum surface gap 2.500 mm; largest local extension 12.27%; remaining maximum speed 0.00363 m/s. All seams are welded, with 0 mm paired gap. After another 60 steps, maximum movement is 3.872 mm.

The hood's center seam stays within 12.58 mm of the middle plane. The largest difference between the two panels' X/Y/Z extents is 13.31 mm. Verification checks both measures against 25 mm, including after continuation.

[V2 GLB](hoodie-male.v2.glb) · [Picture](hoodie-male.jpg) · [Editable cloth](hoodie-male.blend) · [Measurements](hoodie-male.metrics.json) · [Support points](hoodie-male.holds.json)

### Long scarf, male

A loose wool neck wrap with two long ends, joined near the neck and hanging freely down the front. Tests trailing strips without body pins. No body holds; neck and shoulder contact support the wrap. Estimated dry cloth mass: 48.9 g.

**3,391 particles.** Minimum surface gap 1.825 mm; largest local extension 11.21%; remaining maximum speed 0.00812 m/s. All seams are welded, with 0 mm paired gap. After another 60 steps, maximum movement is 2.260 mm.

[V2 GLB](scarf-male.v2.glb) · [Picture](scarf-male.jpg) · [Editable cloth](scarf-male.blend) · [Measurements](scarf-male.metrics.json) · [Support points](scarf-male.holds.json)

### Sash top, male

Loose sleeveless cotton top with two unequal front sashes. Tests narrow free strips. No body holds. Each sash is sewn to a short part of the front hem at one end only. Estimated dry cloth mass: 71.9 g.

**3,373 particles.** Minimum surface gap 2.500 mm; largest local extension 11.09%; remaining maximum speed 0.00351 m/s. All seams are welded, with 0 mm paired gap. After another 60 steps, maximum movement is 3.639 mm.

[V2 GLB](tie-top-male.v2.glb) · [Picture](tie-top-male.jpg) · [Editable cloth](tie-top-male.blend) · [Measurements](tie-top-male.metrics.json) · [Support points](tie-top-male.holds.json)

### Short cape, male

Three wool gores with a wide open front and a flared hem. Tests a broad trailing surface. 35 mm shoulder body band along the inner neckline. Estimated dry cloth mass: 179.9 g.

**3,295 particles.** Minimum surface gap 1.945 mm; largest local extension 12.23%; remaining maximum speed 0.00647 m/s. All seams are welded, with 0 mm paired gap. After another 60 steps, maximum movement is 4.622 mm.

[V2 GLB](cape-male.v2.glb) · [Picture](cape-male.jpg) · [Editable cloth](cape-male.blend) · [Measurements](cape-male.metrics.json) · [Support points](cape-male.holds.json)

### Short flared skirt, female

The chiffon skirt remeasured and draped on the female reference skin. Waist body band across the four waistband pieces. Estimated dry cloth mass: 21.0 g.

**3,396 particles.** Minimum surface gap 1.057 mm; largest local extension 11.90%; remaining maximum speed 0.00782 m/s. All seams are welded, with 0 mm paired gap. After another 60 steps, maximum movement is 1.985 mm.

[V2 GLB](short-skirt-female.v2.glb) · [Picture](short-skirt-female.jpg) · [Editable cloth](short-skirt-female.blend) · [Measurements](short-skirt-female.metrics.json) · [Support points](short-skirt-female.holds.json)

### Sash top, female

The cotton sash top remeasured and draped on the female reference skin. No body holds. Each sash is sewn at its short upper end only. Estimated dry cloth mass: 59.8 g.

**3,363 particles.** Minimum surface gap 2.500 mm; largest local extension 12.59%; remaining maximum speed 0.00230 m/s. All seams are welded, with 0 mm paired gap. After another 60 steps, maximum movement is 1.137 mm.

[V2 GLB](tie-top-female.v2.glb) · [Picture](tie-top-female.jpg) · [Editable cloth](tie-top-female.blend) · [Measurements](tie-top-female.metrics.json) · [Support points](tie-top-female.holds.json)

## Known limits

These files have not been tried in the Sansar client. Local stretch peaks are visible in the measurements, even for the woven fabrics; the presets are plausible starting values rather than calibrated material tests. Settled means the stated finite movement rule, not zero velocity.

The original hood sewing reproduction still fails on solver library 20, matching the earlier library 16 result. After 720 gravity-free steps without grabs, sewing remained incomplete with a 1.411603 mm largest gap. Restart reported sewn, but its first step failed with `surface checkpoint refused: seed crossing faces 52251 / 55251`. Replaying that saved checkpoint through the direct solver API on library 21 gives the same sewn flag and first-step refusal. The full 720-step sewing pass was not repeated on 21. Do not restart that unfinished construction pass. The builder requires the same running solver to weld every seam, using the restricted pullover grabs described above, before releasing and settling. Hood posing restarts only fully sewn cloth; these restarts succeeded. These workarounds are confined to the sample builder. The solver, runner, simulation operator, schema and production exporter are unchanged.

The scarf keeps its collarbone turnovers; they look like a folded scarf. The cape neck has broad folds with small mesh facets. The midi skirt has only 0.501 mm minimum surface clearance in this reference fit, despite passing both body crossing tests. All eight need in-world assessment in Sansar.

The pictures show the simulated cloth, with brighter preview lighting for dark fabrics. They contain no body and do not show a separate smoothed or thickened finished mesh. Refit and drape again for another avatar or pose; these GLBs are the requested reference fits.
