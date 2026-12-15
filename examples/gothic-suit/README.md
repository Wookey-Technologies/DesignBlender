# Gothic suit

Use Blender 5.3 and a checkout with the DesignBlender solver built. Run
`scripts/build_native.sh` on macOS or Linux, or `scripts\build_native.bat` on
Windows. From the repository root, choose a new or empty output directory
outside the checkout and run

```sh
blender -b --factory-startup --python-exit-code 1 \
  -P examples/gothic-suit/build.py -- --output "../gothic-suit"
```

Open `gothic-suit.blend` with DesignBlender enabled to edit the five garments
on the Male mannequin. The build packs the fabric maps drawn by `weave.py`
and keeps the original meshes made by `silver.py`. It also writes 800 px
front, side, back and portrait views and details of the collar, cuffs and
frogs. It reopens the scene and starts the coat again over the four inner
garments on **Keep Still**.

The cuts and starting arrangements fit this mannequin in this pose.
During placement the high shirt stand and the long cuffs just touch the
body. Blender may warn about them at the start. The script requires each
garment to settle and checks it again against the complete outfit before
exporting. A full run can take several minutes.

The shirt and waistcoat use the Shirt starter without the sleeves. The
waistcoat has a deeper neckline and a double overlap with twelve working
fasteners. The open coat starts with Hooded Jacket. Its two turned lapels
have pad stitches near the points. Its high stand flares because the top
of the pattern is longer than the neckline. The coat hangs free for the
first fitting. The second adds the shoulder strap weight and ten pins that
follow the body. They hold the fronts open and export as body attachments.
To change the opening, adjust the pins in `support`. **Reset** returns
the pockets to their own thighs and reapplies the lapel turns.

## Starting a cut on another body

The five cuts follow the fitted guides when you move, turn or resize the
mannequin before cutting. For another pose or anatomy, choose the body in
DesignBlender. Place the 3D Cursor at the waist and rotate it so local +Z
points towards the neck and local -Y points forwards. With Blender started
from the checkout root and the add-on enabled, run these lines in the
Python Console.

```python
import runpy
suit = runpy.run_path("examples/gothic-suit/build.py")
coat = suit["apply"](suit["jacket"](placement="cursor"))
suit["fittings"](coat, suit["silver"].make())
```

Use `shirt`, `trousers`, `waistcoat` or `belt` in place of `jacket` for the
other garments. The last line adds the metalwork and is optional. The
cursor cuts use the body's size and keep the sample proportions. Adjust
the pattern and arrange the pieces around your body before sewing.
The pin targets in `support` are specific to the sample pose.

## Wearing the set

Set **Garment Faces** to **-Y** and **Texture Size** to **2048** for a fresh
Sansar v2 export. Wear the files in order.

1. `01-shirt.glb`
2. `02-trousers.glb`
3. `03-waistcoat.glb`
4. `04-belt.glb`
5. `05-jacket.glb`

The GLBs keep stitches at the fastened buttons and cloth tacks. Metalwork
and leather edging show in the baked images. They have no separate geometry
or weight there. Details outside a cut edge are clipped. Each pocket chain
is a row of small rigid groups of links anchored to the trousers and pocket.
It follows the cloth and cannot swing freely. Check the fit in the client,
especially around the turned lapels and the belt. The Sansar solver ignores
layer order.
