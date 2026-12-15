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
first fitting. The second adds the shoulder strap weight and pins the open
fronts on the mannequin. To change the opening, adjust the pins in
`support`. To see how each fold works, look at the seams in the Pattern
Editor and the saved drape in the 3D View.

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
