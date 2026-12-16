# Button-front shirt

[Guide contents](README.md)

The **Shirt** starter makes a long-sleeved shirt in Cotton
Poplin. The wearer's left front overlaps the right at the placket, the
band that carries the buttons and buttonholes. A yoke joins the shoulders
across the upper back. The short spread collar turns down over a separate
band around the neck called the stand.

![The collar is already folded over the stand before the shoulders join.](images/shirt-collar.jpg)

During sewing a collar point can turn up or catch under the front. The
button band can also pucker and stand away from the waist. Check these
areas even if **Check Garment** is clear.

The straight cut starts with equal bending in both directions and
**Buckling** at zero. This helps the side seams close in Preview.
For sharper folds, choose **Cotton Poplin** in **Fabric Library** and
click **Replace**. Check the side seams again after sewing. The shaped
cut already uses that preset.

## Fit the shirt

1. [Check the scale and choose a body](../../README.md#use-your-own-body)
   with a neck and two arms held away from its sides. Choose **Shirt**
   in **Starters**. For a topstitched patch pocket
   on the wearer's left, turn on **Chest Pocket**. Click **Add**. You can
   also change the pocket setting in **Adjust Last Operation** (F9).
   [Sansar export](reference.md#pockets-loops-and-linings) keeps the pocket.
   The pocket's outer corner starts a little higher on sloping shoulders to help
   the opening hang level.
   The body can face any direction around the vertical axis. For a different
   shape or pose, use **Manual at Cursor** and
   [place the pieces yourself](any-body.md). The manual shirt keeps its
   curved guides and folded collar. Move the garment parent to position
   the whole shirt before checking for body intersections.
2. Press **F9** to adjust the measurements. The fitted shirt samples the
   upper chest, waist and shoulder slope. If a slice includes the arms, the
   shirt uses a lower chest measurement. On a narrow waist the plain shirt
   curves inward at the sides. It keeps more room for wide hips and
   leaves the sides straight if it can't trace a clear waist.
   The sleeves taper only where both forearms have room.
   The pocket shirt keeps a relaxed cut so the extra layer on one side
   doesn't pull the button band sideways.
   Check **Chest Girth** against the fullest part of the chest.
   **Ease** adds room around the chest and half as much around the hem.
   **Length** runs from the neck at the shoulder to the front hem.
   **Neck Girth** sets the finished neckline.
3. Check that both sleeves surround the arms. As both arms rise toward a
   T-pose, the starter brings the shoulder seams in toward the joints and
   lowers the sleeve caps to give the underarms more length. The cuffs can
   start over the hands and move back as the shoulders sew. If only one
   arm is raised, both caps stay taller. Raising either arm toward
   horizontal relaxes the waist and sleeves. Check for folds at the raised
   shoulder after sewing.
   **Sleeve Length** includes the cuff. When the arms differ in length,
   the field shows the average.
   Changing it adjusts both sleeves by the same amount. **Cuff Girth**
   includes room around the larger forearm just above the wrist. The cuffs
   sew closed around the arms and their buttons are decorative. If a cuff
   hangs over the hand, shorten **Sleeve Length**. If the cuffs need to
   slip over the hands, increase **Cuff Girth** to clear them.
4. Keep **Gravity** and **Stop When Settled** on and press **Simulate**.
   Once the shirt settles, orbit around it. Check that both collar points
   lie outside the fronts, the button row hangs straight and the two
   fronts still overlap at the hem. Run
   **Checks > Check Garment** before **Create Finished Mesh**.

![Finished shirt on a broad form, with topstitching and buttons.](images/shirt-front.jpg)

On this form the collar sits high and the top of the button band
bends. Check the fit from both sides. Increase **Hem Girth** if the front
pulls tight at the waist.

## Edit the details

The seam between the collar and its stand carries a [3D fold](folding.md).
Four short tacks attach the underside of the collar to the stand near
the front and back. The collar, stand and cuffs have firm interfacing.
Lighter interfacing helps the fronts, yoke, back and optional pocket hold
their shape. Match the single front and double back notches when sewing
the sleeves.

To return to the starting arrangement, select all the shirt pieces and
use **Placement > Reset**.

The waist and sleeve shapes are set when you add the shirt. Saved shirts
keep their cut. To use the new fit or the lower caps for a T-pose, add
a new **Shirt** on that body.
On an older shirt saved before sewing, **Simulate** can move an untouched
sleeve and cuff closer to the wrist so the underarm closes. Your saved
placement stays the same. If you already moved the sleeve or cuff by hand,
check its position before sewing.

The six front buttons and the neck button start fastened. To open the
neck, select its button and choose **Unfasten** in **Buttons and Buttonholes**.
Simulate again to let the fronts move apart. Topstitching marks the placket,
hem, yoke, collar and cuffs.

Before [exporting to Sansar](reference.md#sansar-export), check the overlap.
Each fastened button joins the nearest cloth points with one stitch. The
placket can still fold between buttons. The file keeps all four collar
tacks with 4 mm of thread each. Sansar's current client pulls them fully
closed, so check the collar again if you simulate the exported shirt.
The buttons, including the decorative cuff buttons, appear in the exported
textures. Their separate meshes stay in Blender.
