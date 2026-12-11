# Trace a paper pattern

[Guide contents](README.md) · [Tool reference](reference.md#reference-pictures)

Photograph a paper pattern, bring the photo to real size and draw over it. A
scan or a sketch works the same way. You need one length you know in the
picture, such as a ruler, a printed test square or the pattern's own grain line.

Lay the pattern flat. Hold the camera straight above its middle, as far away
as the room allows, and zoom in. Put a ruler beside the pattern. If you can't
get above it, see [Photos taken at an angle](#photos-taken-at-an-angle).

## Bring the picture to real size

1. Open the **Pattern Editor**. Press **N**, choose **Pattern** and open
   **Reference Pictures**. Click **Add Picture** and choose the photo. The photo
   appears on the table. Without a garment, this also starts one.
2. Click **Set Real Size**. Click one end of the length you know, then the
   other. Here it is the lower side of the 10 cm test square.
3. Zoom in with the wheel over one end and click the exact place. The mark
   moves there. Zoom out, then do the same at the other end.
4. Type the real length, `10`, and press **Enter**. The length is in the
   garment's **Unit**; you can also type a unit, such as `4in`.

![Both marks sit on the corners of the test square, with 10 typed](images/trace-size.jpg)

A longer length gives a better result: one millimeter off matters ten times
less on a meter than on 10 cm. To check, click **Set Real Size** again and mark
another length you know. Read the distance, then press **Esc**.

5. Click **Straighten**. Click both ends of the grain line, then press
   **Enter**. The picture turns until the line is upright.
6. Click the lock beside the picture's name. Now nothing can move it.

## Draw over it

1. Choose **Draw Piece**. Click each corner of the pattern, going around once.
   Draw curved edges as straight lines for now. Click the first corner again to
   close the piece.

![Straight lines between the corners of the front](images/trace-outline.jpg)

2. Choose **Edit Curve**. Drag the middle of a straight line onto the curve in
   the picture. Then drag its two handles until it follows the curve. Hold
   **Ctrl** to stop the handles from snapping.

![The neckline and armhole follow the picture](images/trace-curves.jpg)

3. Click an edge to see its length and compare it with the paper.

The picture shows through the cloth. Lower **Opacity** if it is too strong, or
click the eye to hide it. Add more pictures for the other pieces; each has its
own size, place and lock. If the paper includes seam allowance, trace the sewing
line and add the allowance in [Seam allowance](reference.md#seam-allowance).

## Photos taken at an angle

In such a photo, the far end of the pattern looks smaller. One length can't put
that right, but a rectangle can: the page itself, a cutting mat, or a sheet of
A4 laid on the pattern. Larger is better.

1. Add the picture and click **Correct Perspective**.
2. Click the four corners of the rectangle in any order. Zoom in and click
   again to put each mark right.
3. Type its real `width x height` and press **Enter**. This page is A2, so type
   `42x59.4`. The numbers appear on the sides they belong to. If they are the
   wrong way around, type them the other way.

![Marks on the four corners of the page](images/trace-angle.jpg)

The photo is now flat, level and at real size, so you can skip **Set Real Size**.
Lock it and trace as before.

![The corrected photo, with a square test square](images/trace-corrected.jpg)

The rectangle must lie flat in the same plane as the pattern. Folds and
curled edges stay wrong, and so does the bulge of a wide-angle lens.

The picture is saved with the garment, but it is never printed, exported or
used as fabric. To keep the photo inside the Blender file, use **File > External
Data > Pack Resources**.
