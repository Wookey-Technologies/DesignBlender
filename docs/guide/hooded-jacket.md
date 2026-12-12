# Hooded jacket

[Guide contents](README.md)

Make a zipped jacket with set-in sleeves, rib cuffs and a shaped three-panel
hood. A set-in sleeve has a curved cap sewn into the armhole. Rib bands are
shorter than the openings they join, so they draw the sleeve ends and hem in.

## Add the starter

1. Choose your body's mesh in **DesignBlender > Starters > Body**. Start with
   a standing body with its arms away from its sides. Set Scene **Unit Scale**
   to **1.0**. The body can face any direction about the vertical axis.
2. Choose **Hooded Jacket**. Turn on **Patch Pockets** for two lower front
   pockets, then click **Add**. Human guides measure and place the
   jacket on the chosen body. If the guides or openings do not fit, Add
   leaves your work unchanged. Choose **Manual at Cursor** to arrange the
   pieces yourself with **Place Piece** and pins. See [Dress any body](any-body.md).
3. Open **Adjust Last Operation** with **F9** to change the draft measurements.
   **Length** includes the hem band; **Sleeve Length** includes the cuff.
   **Ease** is extra room around the chest and hem. The cuffs have their own
   girth. Adding ease to the body does not enlarge the rib bands.
4. Open the **Pattern Editor** and frame the pattern. The eleven base pieces
   are two fronts, a back, two sleeves, two cuffs, a hem band and three hood panels.
   The left and right pieces are linked mirrors. The fronts have a zipper
   already sewn from the bottom of the band to the neckline.

**Patch Pockets** adds two linked pieces. Each pocket has a topstitched open
top. Its sides and bottom sew to an internal line on the front.
The pockets shrink to clear the zipper, side seams and hem band. On the printed
pattern, transfer that line to both fronts and cut a mirrored pair of pockets.
To add a pocket by hand, see [Pockets, loops and linings](reference.md#pockets-loops-and-linings).

![The jacket pattern has curved sleeve caps and hood sides, a center hood strip, and three narrow rib bands.](images/jacket-pattern.jpg)

The starter uses **Sweatshirt Fleece** for the body and hood, and **Rib Knit**
for the cuffs and hem band. Change their colors in the **Fabric** tab.
Keep their stretch settings for the first drape. A stiff woven fabric needs a
larger band and different sleeve ease.

## Sew and settle

Orbit the starting jacket before simulating. The cloth must clear the body and
other pieces. In particular, cuffs belong at the wrists, rather than over the
hands. The hood sides must stand outside the head and above the shoulders.
To start the drape again, select the jacket pieces and use **Placement > Reset**.
The starter sleeves and cuffs return to their nearly closed arrangement around
the arms. You can reset just the cuffs without moving the other cloth.
If you change their Placement controls, Reset follows those settings instead.

![The separate panels start clear of the body, with cuffs at the wrists and the crown strip above the head.](images/jacket-start.jpg)

With **Patch Pockets**, the shoulders start closer together when there is
room. This helps them sew before the jacket drops. To restore this bend,
keep the body selected in **Body** and reset the jacket pieces together.
Leave **Gravity** and
**Stop When Settled** on and **Floor** off. Press **Simulate** once. When
it settles, check that both pockets lie flat outside the fronts and that
the tops stay open.

For the base jacket, turn **Gravity** off, leave **Floor** off, and enable
**Stop When Settled**. Click **Simulate** and let this first run stop by itself.
The panels sew together while staying near their starting height. This can
take several minutes on a detailed body. Wait for **Settled** even if the
gap lines have disappeared. Gravity can pull a nearly closed seam against
the body before the sewing finishes.

If the run stops and names a blocked seam, keep **Gravity** off. Inspect
the paired ends, placement and clearance at that seam. Correct the problem
before trying again. See [Troubleshooting](troubleshooting.md).

Once the base jacket says **Settled**, turn **Gravity** on and click **Simulate**
again. Let the sewn jacket hang and settle.

Run **Checks > Check Garment** with **Show > Simulated**. Require no body
penetrations, crossing cloth, open seams, flipped seams or seam length errors.
Check Garment recognizes the starter's shorter rib cuffs and hem band as
gathers. If you change their proportions or the ease, check any reported
length difference against the amount you want to gather.

Inspect the front, both sides, back and above. Sleeves should hang from the
shoulders, cuffs should draw in at the wrists, and the hem band should sit
against the lower body. The hood should have a rounded crown and an unobstructed
face opening. A clean check report does not judge the silhouette for you.

![The sewn jacket viewed from the front, side and back.](images/jacket-draped.jpg)

## Finish the jacket

Stop simulation before adding details. Return to **Pattern Editor** and choose
**Edit Shape**. Shift-click the outer face curve of each side hood and the short
top edge of **Center Hood**. In **Details > Topstitching**, click **Add
Topstitching**. Set **Offset (mm)** to **3** and **Stitch Length (mm)** to **3**. Select the center-front seam with **Select Seam**.
In **Selected Item**, change **Width**, **Color** and **Closed**. Keep **Closed 1** for this
first finished jacket. Opening it changes which part is sewn during the next
simulation; it does not cut a second opening.

Return to **3D Viewport > DesignBlender > Finished Mesh**. For a jacket
with pockets, set **Density** to **0** and turn off **Thickness** before
clicking **Create Finished Mesh**. This keeps the simulated surfaces.
Smoothing or adding thickness can push a pocket through its front. Inspect
the layers from both sides. **Check Garment** checks the finished mesh
against the body but does not check one finished layer against another.

For a jacket without pockets, try **Density 2** to smooth the sewn drape.
Check the neckline, underarms, cuffs and hood again.
Turn off **Placement > Human placement guides (optional) > Show Guides** for a clear final view.
Save the .blend file to keep both the editable pattern and drape.

![The finished jacket retains its front zipper, contrasting rib bands and rounded hood.](images/jacket-finished.jpg)

### Sew a patch pocket

Once the jacket fits, you can [sew a pocket](reference.md#pockets-loops-and-linings)
on the lower front. For a single pocket, select that front and turn off
**Pattern > Mirror > Mirror Shape** before drawing. Turn off **Mirror Sewing** too.

1. Draw a rectangular patch and a matching internal U on the front. A 14 cm
   wide, 16 cm tall patch needs 46 cm of sewing. Leave the top open.
2. Choose **Sew Edges**. Start near the patch's top left corner. **Shift-click**
   the left edge, bottom and right edge in order, then press **Enter**.
3. **Shift-click all three segments** of the internal U in the same order,
   starting at the matching corner. Check that both lengths are close to
   46 cm and press **Enter**. A single click takes only one segment.
4. Select the patch. Set **Layer** one higher than the front, click
   **Placement > On Sewn Lines**, then **Simulate**. Update the finished mesh.

## Draft a hood to match a neckline

Measure the sewn front and back neck paths with the seam lengths in **Selected Item**,
excluding the front opening. Their total is the hood's neck-edge length.
Draw a hood side from neck front to neck back, then up a curved back and over a
rounded crown to the face opening. Give the front room for the forehead and
chin. Mirror it for the other side.

For a two-panel hood, each lower edge takes half the neckline; sew the back
and crown edges together. For a three-panel hood, subtract the center strip's
neck width from the total before dividing the rest between the two sides.
Match each long side of the strip to the curved back-and-crown run. The starter
uses this construction. A square corner above the head makes a box, not a
rounded crown. Check both flat lengths and the starting shape in 3D.

## Add cuffs and a hem band

Measure the sleeve opening and body hem. Draw rectangular bands of the wanted
finished height, with their long edges shorter than those openings. Use a
stretch fabric. The starter's cuffs are about 69% of the sleeve openings;
the hem band is less strongly gathered. These are starting choices for fleece
and rib, not measurements for every fabric or body.

Sew one long band edge to the opening. Close the cuff's short ends together.
Keep the jacket hem band's short ends in the center-front zipper, so the band
opens with the jacket. Use **Shift-click** in **Sew Edges** to collect a path
across several pieces. Pair sleeve underarms with cuff underarms and match
center-back marks. Place the band clear of the main cloth before simulating.
Do not sew two exactly overlapping cut surfaces and expect contact to choose
which side each should occupy.

## Make a side opening

Decide the opening's length before sewing the side. Use **Sew Part** to sew the
closed section below it and make a separate seam along the opening. Select
that second seam and choose **Selected Item > Add Zipper**. Set **Closed** to the amount
wanted, measured from the seam's starting end. Use the zipper's **Flip** control if the stop
belongs at the other end. Leave the hem and waistband ends open at that side
as well if the opening must pass through them. Inspect the seam ticks, place
both sides clear of the body, and simulate again.
See [Sew a skirt zipper through the waistband](skirt-zipper.md) for the click order.

This gives a side zip without drafting an overlapping fly flap. A fly also
needs an outside overlap and an inner facing; a zipper's visible width does
not add those pieces to the flat pattern.
