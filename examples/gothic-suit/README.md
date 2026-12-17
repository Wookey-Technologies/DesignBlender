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
front, side, back and portrait views and details of the collar, lapels,
cuffs, frogs and side waist. It reopens the scene, resumes the coat over
the four inner garments on **Keep Still**, refits the frogs and checks
them and the belt piping against the coat. It then checks that the coat,
waistcoat and trousers can each be reset and start sewing again.

The cuts and starting arrangements fit this mannequin in this pose.
Blender may warn that the high shirt stand starts inside the body.
It clears the neck as the shirt settles. The script requires each garment
to settle and checks it again against the complete outfit before exporting.
A full run can take several minutes.

The shirt and waistcoat use the Shirt starter without the sleeves. The
waistcoat has a deeper neckline, notched satin lapels and a double overlap
with twelve working silver buttons. Each shank stays on the button side
when you unfasten the fronts. The open coat starts with Hooded Jacket.
Its two turned lapels have stiff interfacing and pad stitches near the
points. The turned-up collar is one piece of interfaced broadcloth,
74.4 mm deep on the grain at center back. The neck edge drops 5.2 mm
to each shoulder and then runs straight to the lapel roll. This shallow
curve gives the rim a little extra length. The short ends stay free
so each lapel can turn independently. A 6 mm calfskin binding follows
the open edges of the collar and lapels.

Match the double notch at center back and the single marks at the
shoulders. On each front, match the neck notch 20 mm from the top of
the roll to the collar and the notch 25 mm down the roll to the lapel.
The collar and lapel meet only at the corner between these two marks.

The straight front edges carry the frogs. Each pair shares one casting.
After settling, the braid bends up at either end to clear the folds on
both fronts. The middle stays close to the coat. **Lift** moves the whole
pair, including the bends. Below the last pair the leather
binding curves away over the hips. Each front gathers 12 mm of extra
length into the back at the side waist. Puckering adds fine horizontal
ridges there. The side seams match below the gathers so the hem hangs
smoothly. The sleeves have lengthwise ribs in the fabric maps. The last
90 mm of each cuff turns back over the wrist. The three clasps sit on
the exposed back of that fold. The leather straps are drawn in the maps.

The coat hangs free for the first fitting. The second firms up the fronts,
adds the shoulder strap weight and moves the clasps onto the three bands
clear of the rolled cuff binding. Four pins on each front hold the coat
open. All eight follow the body and export as body attachments. To change
the opening, adjust the front pins in `support`. The collar stands on
its own. Its cylindrical guide only places it for cutting and Reset.

## Sewing again after Reset

Work on a copy. To refit the coat, run `build.py` again: it cuts and
sews a fresh coat over the inner garments.

Resetting the finished coat in place also works as a start. Leave its
four inner garments on **Keep Still**, select all the coat pieces,
choose **Reset** in Placement and simulate on **Normal**. The lapels and
cuffs fold again. But over the fitted inner layers the back currently
bunches under the right arm. Sewing then stops with the right side seam
about 13 mm open, so rebuild instead when you want a clean coat.

A flat cut needs space outside the body. Resetting an inner garment
inside the fitted coat can put the pieces through each other. To refit
the saved outfit, start with the innermost garment you want to change.
With Blender started from the checkout root, choose that garment in
DesignBlender and run this in the Python Console.

```python
import runpy
suit = runpy.run_path("examples/gothic-suit/build.py")
suit["reset_layer"]()
```

This resets all pieces of the active garment, sets inner garments to
**Keep Still** and outer garments to **Ignore**, and opens the trouser
waist around the tucked shirt. Simulate on **Normal** until settled.
Work outwards in the wear order below, choosing each garment and running
`suit["reset_layer"]()` before sewing it. To resume the whole outfit later,
set the other garments back to **Keep Still** for each layer you reset.

## Refitting the frogs

After you resume or resew the saved coat, the folds can move through the
rigid frogs. Once the coat settles, run these lines in the Python Console
from the checkout root before saving or exporting again.

```python
import bpy, runpy
suit = runpy.run_path("examples/gothic-suit/build.py")
suit["fit_frogs"](bpy.data.objects["Cutaway coat"], bpy.data.objects["Girdle"])
```

This reshapes each pair from the original braid and checks the frogs
and belt piping against the whole coat. It leaves the pattern and the
settled cloth alone. If a sleeve or another piece is in the way, move it
clear, settle the coat and run the fit again.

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
cut = suit["jacket"](placement="cursor")
coat = suit["apply"](cut)
suit["fittings"](coat, suit["silver"].make())
```

Use `shirt`, `trousers`, `waistcoat` or `belt` in place of `jacket` for the
other garments. The last line adds the metalwork and is optional. The
cursor cuts use the body's size and keep the sample proportions when
you turn it. Keep the new garment active until you apply the cut.
You can inspect its pattern in `cut.garment` before applying it. Adjust
the pattern and arrange the pieces around your body before sewing.
The pin targets in `support` are specific to the sample pose.

## Wearing the set

If the coat has moved, refit the frogs first as described above.
For a fresh Sansar v3 export set **Garment Faces** to **-Y**, **Texture Size**
to **2048** and **Buttons and hardware default** to **3D part**. Wear the files in order.

1. `01-shirt.glb`
2. `02-trousers.glb`
3. `03-waistcoat.glb`
4. `04-belt.glb`
5. `05-jacket.glb`

The GLBs keep stitches at the fastened buttons and cloth tacks. The buckle,
studs, buttons and frog toggles are rigid meshes. All 167 parts together
use **4,956 triangles**. In **Sansar Export**, keep **Button Sides** at 10
for the shirt and waistcoat. Check **Worn together** for the outfit total.

| Garment | Part triangles |
| --- | ---: |
| Shirt | 640 |
| Trousers | 540 |
| Waistcoat | 1,248 |
| Belt | 500 |
| Jacket | 2,028 |

The scene keeps the full castings for the studio views. Each source links
to a **Light Mesh** for export. The chain links tilt in alternating directions.
A shared set of color, normal and metallic-roughness maps carries the chasing
and the openings in the metalwork. Refitting a frog bends both meshes.
To see the light versions, import the GLBs together in a new Blender scene.

Leather edging, thread and buttonholes are baked. The fittings carry no extra weight in the GLB.
To bake an individual fitting, select it in **Hardware** and choose **Baked**
under **Sansar · Export as**. The chains run
around the pockets on the trouser fronts. The short groups of links follow
the cloth and cannot swing freely.

The belt sits across the waist with the eyelets below the waistcoat points.
The build checks for folds across the settled band at the buckle and each
eyelet. The waist attachment reaches 21 mm in from both belt edges so the
lower edge follows a wider waist too.
Raised belt piping ends beside the buckle so the rest of the band can
sit flat under the coat. Check the fit
in the client, especially around the turned lapels and the belt. The Sansar
solver ignores layer order.
