# Sew a skirt zipper through the waistband

[Guide contents](README.md) · [Sew a lining](reference.md#sew-a-lining-or-a-padded-panel)

Make one opening from the side of an A-line skirt to the top of the waist.
The two short band ends belong to the zipper. Sewing them together separately
would leave a closed ring even with the zipper open.

## Draw four pieces

For this example, add a UV sphere with **32 segments**, **20 rings** and
**1 m** radius. Set its location to **0, 0, 0.92 m** and scale to
**0.18, 0.128, 0.38**. Apply **Scale**. Choose the sphere as **Body**.
These dimensions and placements fit this form.

1. In the Pattern Editor, click **New Garment**. Choose **Centimeters**
   and set **Particle Distance (mm)** to **40** for this first drape.
2. With **Rectangle Piece**, draw a **72x54** rectangle for Front.
   In **Edit Shape**, select each top corner and set **X (cm)** to **−22.5**
   on the left and **22.5** on the right. The top now measures 45 cm.
3. With **Add Point**, press near the top of each sloping side, type **18.3**
   and release. Use **Select Piece** and **Shift D** to duplicate Front to
   the right. Name the copy Back.
4. Draw a **45x5** rectangle above each panel for its band.

## Sew up from the split

With **Sew Edges**, join the bottom of each band to the top of its panel.
Click near the left end of both edges. Below dots **1** and **3**, sew
the lower side edges together, starting at the hem. On the opposite side,
pair Front's left edges with Back's right edges. Make a separate seam for
each pair of lower edges, upper edges and band ends. Start each pair at
the bottom. You should have six seams.

![The numbered dots mark the four clicks. Both paths run up the slope, then up the short band edge.](images/skirt-zip-paths.png)

1. **Shift-click** near dot **1** on Front, then **Shift-click** near **2**
   at the bottom of its band end. Press **Enter**.
2. **Shift-click** near **3** on Back, then **Shift-click** near **4**
   on its band. Press **Enter**. Both sides should read **23.3 cm**.
3. With this seam selected, choose **Selected Item > Add Zipper**.
   Leave **Closed** at **1**. The slider will finish at the top. The
   pictures use a gold zipper **7 mm** wide.

## Leave room for a lining

Select each piece and use **Placement > Place Free** in the 3D View.
Set the center and rotation of each piece as shown.

| Piece | Position X, Y, Z (m) | Rotation X, Y, Z |
| --- | --- | --- |
| Front | 0, −0.17, 0.80 | 90°, 0°, 0° |
| Front band | 0, −0.17, 1.115 | 90°, 0°, 0° |
| Back | 0, 0.17, 0.80 | 90°, 0°, 180° |
| Back band | 0, 0.17, 1.115 | 90°, 0°, 180° |

![Side view before sewing. The bands sit above their panels. There is daylight between the form and the lining on both sides.](images/skirt-zip-room.png)

For an unlined skirt, go straight to Simulate. **For a lining, add it before
draping.** With **Select Piece**, select all four pieces. Choose **Cloth >
Elastic and Piece Treatments > Add Layer Inside**. Look for four new pieces
below the originals. The layers join at the waist and hem. The lining stays
open behind the zipper so it can open with the skirt.

If you see **Layer not added**, check the named piece from the side. Move
the panel and its band together away from the body and try again. A lining
needs space even where the outer cloth just clears the body.

## Check the opening

Turn **Gravity** off and click **Simulate** once. Expect seven seams without
a lining or seventeen with one. Wait for **All seams are closed**. If the
hem keeps moving, click **Stop** to inspect the zipper. The teeth and pull
reappear when simulation stops. Follow the teeth across the waist seam to
the pull at the top.

![The closed zipper crosses the waist seam and reaches the top edge of the dark band.](images/skirt-zip-closed.png)
