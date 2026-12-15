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
Still**. It leaves the exported pose saved in the file.

The script cuts these patterns for the supplied Female mannequin. To adapt
the starters to a pose or body without human guides, put the 3D cursor in
clear space. In Blender's Python, use `apply(trousers(placement="cursor"))`
or `apply(shrug(placement="cursor"))` from the example. Use **Place Piece**
and adjust the patterns and openings to fit before simulating. Grading alone
won't turn these trousers into a four-legged pattern.

## Wear the set in Sansar

The mannequin faces −Y in Blender. The exporter turns the garments to Sansar
+Y (glTF −Z). Import these four Sansar v2 files with 2048 px textures on the
base female avatar in order, from skin to outside.

1. `01-trousers.glb` has bowed leg seams, ankle and waist elastic and 3.5 Pa
   of outward pressure. To change the leg volume, adjust **Pressure** on all
   four panels in Blender, simulate and export again.
2. `02-corset.glb` has eight interfaced panels ending just above the trousers.
3. `03-sash.glb` bridges the small waist gap. A short wrap sewn over the two
   tails forms the knot on the wearer's left.
4. `04-shrug.glb` covers the upper bodice. Its lined hood, curved front
   opening, full sleeves and rib cuffs come from the Hooded Jacket pattern.

The exporter runs **Check Garment** with all four garments visible. Check
the fit again in the client, especially the gathers at the ankles and wrists
and the two loose tails. The Sansar neural solver ignores pressure, elastic
and layer order.
