# Cat lounge set

From the repository root, run Blender 5.3 with the DesignBlender solver installed.
Choose an empty output directory outside the checkout.

```sh
blender -b --factory-startup --python-exit-code 1 \
  -P examples/cat-lounge-set/build.py -- --output "$HOME/cat-lounge-set"
```

Open `cat-lounge-set.blend` with DesignBlender enabled to edit the patterns on
the Female mannequin. The file includes the knit maps and cat graphics drawn
by `art.py`. The output folder also has the source PNGs and three 800 px views
named `front.png`, `side.png` and `back.png`.

Import the four Sansar v2 files on the base female avatar in this order,
from skin to outside. Each faces −Y and carries 2048 px textures.

1. `01-trousers.glb` has bowed leg seams, ankle and waist elastic and 3.5 Pa
   of outward pressure. Adjust **Pressure** on all four panels to change
   how far the legs stand out.
2. `02-corset.glb` has eight interfaced panels over the trouser waist.
3. `03-sash.glb` covers both waist edges. A short wrap sewn over the two
   tails forms the knot on the wearer's left.
4. `04-shrug.glb` covers the upper bodice. Its lined hood, curved front
   opening, full sleeves and rib cuffs come from the Hooded Jacket pattern.

The build drapes each garment in turn and runs **Check Garment** with all
four visible before exporting each one. Check the fit again in the client,
especially the gathers at the ankles and wrists and the two loose tails.
