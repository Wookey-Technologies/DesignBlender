# Cat lounge set

Use Blender 5.3 and a checkout of DesignBlender. Build the solver in that
checkout first. Factory startup imports the local package, so installing
the extension in Blender alone won't supply the solver.

From the repository root, run `scripts/build_native.sh` on macOS or Linux,
or `scripts\build_native.bat` on Windows. Then choose a new or empty output
directory outside the checkout and run

```sh
blender -b --factory-startup --python-exit-code 1 \
  -P examples/cat-lounge-set/build.py -- --output "../cat-lounge-set"
```

Open `cat-lounge-set.blend` with DesignBlender enabled to edit the patterns on
the Female mannequin. The scene includes the knit maps and cat graphics drawn
by `art.py`. The output folder also has the source PNGs and three 800 px views
named `front.png`, `side.png` and `back.png`. New animation renders go into
`renders` beside the scene. The build reopens the file and simulates
**Side tie** again at **Normal** with the other three garments on **Keep
Still**. It also runs **Cat shrug** for two steps, saves a separate copy,
reopens it and runs two more steps to check the underarm folds. The
original file keeps the exported pose.

To see how much fullness comes from the cut, use a second empty directory
and add `--sansar-preview` after the output path. This removes pressure and
elastic before sewing. It keeps the body attachments. In this preview the
shrug settles over just the bodice to keep its folds clear during placement.
The script then checks all four garments together and renders the three
views. Use the normal build for the editable scene and GLBs.

The script cuts these patterns for the supplied Female mannequin. To adapt
the starters to a pose or body without human guides, put the 3D cursor in
clear space. With the extension enabled, run these lines in Blender's
Python Console, using the path to this example in your checkout.

```python
import runpy
example = runpy.run_path("examples/cat-lounge-set/build.py")
example["apply"](example["shrug"](placement="cursor"))
```

Replace `"shrug"` with `"trousers"`, `"corset"` or `"sash"` to draft another
garment. All four cursor drafts scale to the selected body's overall size.
The bodice and sash wrap around the cursor's local Z axis. Turn the cursor
to aim the wrap along the body. The trousers include waist and ankle holds
even without fitted guides. Use **Place Piece** and adjust the patterns,
openings and holds to fit before simulating. Grading alone won't turn these
trousers into a four-legged pattern.

With the default guide placement, the bodice and sash use the measured torso
length and position. Applying the mannequin's scale leaves the fit unchanged.
If Blender cannot find the torso, use the cursor method above.

## Wear the set in Sansar

The mannequin faces −Y in Blender. The exporter turns the garments to Sansar
+Y (glTF −Z). Import these four Sansar v2 files with 2048 px textures on the
base female avatar in order, from skin to outside.

1. `01-trousers.glb` uses wide, bowed legs in firmer fleece. Extra length
   folds over the ankles. Body attachments and elastic hold the waist and
   ankles. For more or less puff in Blender, adjust **Pressure** on all four
   panels from 1.5 Pa and simulate again.
2. `02-corset.glb` has eight interfaced panels ending just above the trousers.
3. `03-sash.glb` bridges the small waist gap. A curved loop over a gathered
   strip forms the knot. Two uneven tails hang from slanted stitch lines
   under the loop on the wearer's left.
4. `04-shrug.glb` has a raised, lined hood. The center panel widens over the
   crown. The fronts join above and below a wide oval that frames the cat
   on the bodice. The sleeves get their fullness from the fabric and cut
   without pressure. Body attachments and elastic hold the rib cuffs to both
   wrists.

The exporter runs **Check Garment** with all four garments visible. Check
the fit again in the client, especially the gathers at the ankles and wrists
and the two loose tails. The [Sansar neural solver](../../docs/sansar-cloth-v2.md#how-sansar-uses-each-part)
ignores pressure, elastic and layer order. The preview isolates the first
two effects in Blender. It still uses Blender's sewing order, collisions
and fabric settings. The client refits the cloth and can give a different
result, especially where garments overlap.
