# First garment: a sleeveless top

[Guide contents](README.md) · [Next: dress any body](any-body.md)

Make a loose top with a scoop neck: a rounded, low neck opening. A pattern is the flat shape of cloth before
sewing. A seam joins cloth edges. The neckline is the opening for the neck;
armholes are the openings for the arms. The hem is the bottom edge.

This example uses a simple dress form made from Blender spheres. Use this form
for the first pass: another body needs its own pattern size and placement.
Keep **Scene Properties > Units > Unit Scale** at **1.0**. Blender coordinates
below are in meters. Pattern lengths are in centimeters unless a field says mm.

For a quick drape with a ready-made body, open **Starters > Add Mannequin**
and click **Male** or **Female**. Then add a **T-shirt** and click **Simulate**.

## Make the body in an empty scene

Delete the starting objects. Add UV spheres with Radius **1 m**, **32** segments
and **20** rings. For each sphere, use the scale and location below. Apply its
scale with **Object > Apply > Scale** before joining.

| Part | Location X, Y, Z (m) | Scale X, Y, Z |
| --- | --- | --- |
| Torso | 0, 0, 1.20 | 0.215, 0.13, 0.33 |
| Shoulders | 0, 0, 1.44 | 0.255, 0.125, 0.09 |
| Neck | 0, 0, 1.56 | 0.075, 0.075, 0.15 |

Select these spheres and use **Object > Join**. Name the object **Dress form**.
In the mesh's Remesh settings, set **Voxel Size** to **0.012 m** and run
**Voxel Remesh**. Add a **Smooth** modifier with **Factor 1** and **Repeat 5**,
then apply it. Use **Shade Smooth**. This rounds the joins between the spheres.
The form is only a support for the top; it needs no rig or body guides.

In the 3D sidebar, open **DesignBlender > Starters**. Choose **Dress form**
as **Body**. Save your Blender file. Once you create the garment, the **Body**
picker moves to **Simulation**.

![The armless dress form has a rounded torso, broad shoulders and a neck.](images/top-body.jpg)

## Make the flat front and back

Change the large area to **Pattern Editor**. Press **N**, choose **Pattern**,
and click **Garment > New Garment**. Set **Unit** to **Centimeters**. Press **T**
if the toolbar is hidden. You can close the sidebar with N while drawing.

1. Choose **Rectangle Piece**. Click a lower-left corner in the canvas. Move up
   and right, type **54x66**, then press **Enter**. This makes a rectangle
   **54 cm** wide and **66 cm** tall. Pan or zoom out so there is room beside it.
2. Choose **Add Point**. On the top edge, press near the left end, type **8**
   while holding the mouse button, then release. This adds a point **8 cm**
   from that end. Repeat near the right end with **8**.
3. The long middle segment now lies between the new points. Press on it near
   its right end, type **9**, and release. On the remaining middle segment,
   press near its left end, type **9**, and release. You now have four added
   points along the top. The middle edge will become the neck opening.
4. Choose **Edit Shape**. Press **N**, open **Pattern**, and find **Selected Item**.
   It shows where the selected point is, counted from the piece's center.
   Click the rectangle's original top-right corner and set **X (cm)** to **22**
   and **Y (cm)** to **5**. It is now the underarm point.
5. Click the original top-left corner and set **X (cm)** to **-22** and
   **Y (cm)** to **5**. Keep the added top points where they are.
6. Choose **Select Piece** and click inside the shape. In **Selected Item**, set
   **Name** to **Front**. With the pointer over the canvas, press **Shift D**.
   Move right, press X, type **72**, and press Enter. Name this copy **Back**.

For the typed move in step 6, point in the direction of travel before entering
the distance. The back is an independent copy, so its neck can differ from the front.

![Front and Back each have a wide hem, narrower underarm points and four extra points along the top edge.](images/top-outline.jpg)

## Shape the neckline and armholes

Choose **Edit Curve**. On Front, drag the middle neck edge down **12 cm**.
Use the grid and the shape below as your drawing targets. This is a mouse
bend, so you can refine its handles after releasing. On Back, bend the same
edge down **4.5 cm** for a higher back neck.

For each armhole, drag the middle of the slanted upper side inward **4 cm**.
Do this on both sides of both pieces. Leave the short top shoulder edges and
the lower side edges straight. A curve should make room for the arm without
narrowing the shoulder strip to a point.

These bends are the freehand part of the tutorial. Match the shape shown and
keep the two armholes alike. Do not try to type a curve depth: Edit Curve uses
the mouse and handles.

![The front has a deep scoop neck, the back a shallow one, and both pieces have curved arm openings.](images/top-curves.jpg)

## Sew shoulders and sides

Choose **Sew Edges**. Each pair of clicks makes a seam. The end nearest each
click is paired with the end nearest the other click. In 3D we will turn the
back over, so pair opposite sides of the flat drawings:

1. Click near the bottom of Front's right side edge, then near the bottom of
   Back's left side edge.
2. Click near the bottom of Front's left side edge, then near the bottom of
   Back's right side edge.
3. Click near the outer end of Front's right shoulder, then near the outer
   end of Back's left shoulder.
4. Sew Front's left shoulder to Back's right shoulder in the same way.

You should have **4** seams. Leave the hem, neckline and armholes unsewn.
Their openings are intentional. The colored ticks should pair bottom with
bottom on sides and outer end with outer end on shoulders. If a pairing is
wrong, use **Select Seam**, select it, and press **F** to reverse it.

![Four colored seam pairs join opposite sides and shoulders; the neck, armholes and hems remain open.](images/top-seams.jpg)

## Choose fabric and place the pieces

In **Fabric**, open **Fabric Library**, click the picture, choose **Cotton
Poplin** and click **Replace**. This sets how the cloth behaves. Set **Color** to
a teal like the pictures. Under **Garment**, set
**Particle Distance (mm)** to **20**. This is the spacing between simulation
points. It keeps this first drape manageable; the finished surface will be smoothed.

Choose **Select Piece** and click Front. Switch to **3D Viewport** and open
**DesignBlender > Placement**. Click **Place Free**. Set the fields below.
Repeat for Back by selecting it in the Pattern Editor, or click **Choose Piece**
in Placement to clear whole-piece selection and use its list.

| Piece | Position in Garment X, Y, Z (m) | Rotation in Garment X, Y, Z |
| --- | --- | --- |
| Front | 0, −0.18, 1.23 | 90°, 0°, 0° |
| Back | 0, 0.18, 1.23 | 90°, 0°, 180° |

These positions locate each piece's center. The cloth should stand vertically
in front of and behind the form, with its shoulder edges above the body's
shoulders and space between cloth and skin. Orbit the
view to check both pieces. Choose **Body: Dress form** in Simulation if needed.
We do not use **Create / Fit Human Guides** for this example.

![Front is placed outside the dress form; the Placement panel shows free position and rotation fields.](images/top-placed.jpg)

## Drape and adjust Fit

In **Simulation**, leave **Gravity** on and **Floor** off. Turn off **Stop
When Settled** so you have time to fit the top. Click **Simulate** once.
Watch **Sewing before gravity** and the colored lines across open seams.
This top has four seams to close. The neck and arm openings do not count.
When the panel says **All seams are closed**, the top begins to hang.

Let the shoulders settle on the form. Double-click the **Fit** number below
**Stop**, type **104**, and press Enter. This grows the whole pattern to
**104%** of its starting size. Wait for the cloth to respond. Fit changes the
size gradually; the typed target is not an instant new drape.
The panel shows the reached and requested percentages while they differ.

![The running cloth sits around the form; the Simulation popover shows the typed 104% Fit target.](images/top-fit.jpg)

When Fit reaches **104%** and the folds look steady, click **Stop**. Inspect it from the
front, sides and back. The neck should sit below the base of the neck; the
shoulder strips should rest on top of the shoulders. No skin should poke through
the cloth. Use **Checks > Check Garment** and read the results.
Open **Fit Map** in the same sidebar to inspect **Stretch**, **Along Grain**,
**Across Grain** or **Distance to Body**. Point at the cloth for a reading.
Stretch starts with a 10% range. The maps also work on the saved drape after
opening a file, without running Simulate again.

Use this armless form for the first pass. Flat panels placed beside hanging
arms can catch there while sewing; they need more careful placement on a
complete body.
If **Stopped closing at …** names Front and Back, inspect the remaining colored
gaps. Move the pieces or pull the cloth by hand if something is in the way.
If every remaining seam stalls, simulation ends even with **Stop When Settled**
off. Check the named seam and its paired ends before restarting.

The example stops manually. You do not need to wait for the stricter automatic
settling test. If your sketch trapped a fold, stop, use Placement > Reset on
the affected pieces, and correct their placement before trying again. If a
seam twists, correct its pairing first. Do not smooth or hide a collision.

![The stopped top hangs from the shoulders with a loose body and a softly folded lower edge.](images/top-draped.jpg)

Fit now reads **100%** again. This is expected: stopping kept the reached size
in the flat pattern. The next simulation starts from that new size. Save again.

## Add visible thread and make the finished mesh

Topstitching is a row of visible thread on the face of the fabric. It is a
surface detail, separate from the seams that hold the top together.

1. Return to Pattern Editor. Press **Home** to frame the resized pattern.
2. Choose **Edit Shape**. Select the hem edge, both curved armhole edges and
   the neck edge on Front and Back. Use **Shift-click** to add each edge.
   Click edge middles, away from their points and handles.
3. Open **Details > Topstitching** and click **Add Topstitching**. Keep its
   defaults: **Offset (mm) 6**, **Rows 1**, **Spacing (mm) 3**, **Stitch Length
   (mm) 3**, **Gap (mm) 1**, and **Thickness (mm) 0.5**. This adds a single
   contrasting row around the open borders. Spacing matters when you add more rows.

![A thread row follows the neck, armholes and bottom edge of both flat pieces.](images/top-stitch-pattern.jpg)

In the 3D View, use **Material Preview** to inspect the fabric and thread.
Open **Finished Mesh**. Leave **Thickness** on, set **Density** to **2**, then
click **Create Finished Mesh**. The finished mesh joins closed sewn edges and
adds a smooth surface and a thin rim at the open borders. Read the result's
open-seam count before continuing.

![The finished teal top has smooth cloth and contrasting stitching around its openings and hem.](images/top-finished.jpg)

![A close view of the finished scoop neckline shows the thread row inset from its thin cloth rim.](images/top-neck-detail.jpg)

Use **Show > Simulated / Finished** to switch surfaces. If you drape again,
click **Update Finished Mesh** afterward. Save the .blend file so the editable
patterns and simulated shape remain available.

## Export a Sansar garment file

Open **Sansar Export** in the 3D sidebar, or choose **File > Export > Sansar
Garment (.glb)**. For this form and placement, set **Garment Faces** to **-Y**
and **Texture Size** to **2048** for the baked thread color. The export uses
the Cotton Poplin you assigned earlier. Choose a location and export
`sleeveless-top.glb`.

Check the simulated garment first. Finished Mesh smoothing and thickness
stay in Blender. A seam with a gap over **2 mm** on this top exports as
stitch pairs. If you want a welded seam, simulate until it closes. Read
any messages about missing images or omitted details.

For garments with buttons or hardware, keep **Buttons and hardware default**
at **3D part** for rigid fittings. Choose **Baked** for details that bend
with the cloth. You can [change individual items](reference.md#sansar-export).
Thread and buttonholes always bake into the cloth. Check **Worn together**
for the whole outfit. **Part Budget** warns above 4,000 triangles per
garment by default. Reduce **Button Sides** in **Sansar Export**. For a stud
that costs 148 triangles per copy, try setting **Triangle Target** in
**Hardware** to 80. Zero chooses the detail by size. To stay within 256
parts, bake or remove some copies.

**The export has not been tried in the Sansar client.** This walkthrough
checks the GLB in Blender.
