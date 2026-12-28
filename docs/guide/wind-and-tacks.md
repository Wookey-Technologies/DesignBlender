# Wind and tacks

## Catch a corner or drape a swag

Open **Tacks** in the 3D View's **DesignBlender** sidebar and choose **Add Tack**.
Click the cloth, then the cloth or selected **Body** to hold it to. For cloth
lying over another layer or the body, click the same place twice to choose
what lies beneath. Esc cancels the first click. Both cloth ends must belong to
the current garment.

Run **Simulate**. The thread draws in gradually after sewing closes. Level
cloth folds onto the **Front** of the other end; choose **Back** for the opposite
fold. A zero **Length (mm)** leaves the cloth touching at its thickness; a larger
length leaves thread between the ends. Tacks to the body follow its motion in
**Simulate Animation**. Two body tacks can support a hanging swag.

Tacks stay drawn over the simulated or finished surface. Click a mark or its
line to select it, change its length in **Tacks**, or choose **Delete Tack**.
Alt-click a tack removes it. These edits support Undo. Stop simulation before
changing tacks.

Ends follow pattern edits, named sizes and Fit, independently on each piece.
Mirroring keeps existing tacks without copying them, as with pins. Cutting
moves each end onto its remaining piece; an end cut away, cut through or lost
when deleting a piece removes its whole tack. A tack whose grips overlap at
the chosen particle distance is left out with a message: move its ends apart
or use a smaller particle distance.

On a posed body with the same faces, tacks keep their places. For a body with
different faces, **Simulate** and **Rebuild for Chosen Body** find the nearest
place and report it for checking. A place farther than 5% of the body's largest
dimension is removed with a message. Without a selected body, body tacks are
kept in the garment but do not hold.

## Blow a skirt sideways

In **Simulation**, enable **Wind**, then choose **Add Wind**. This adds a normal
Blender Wind force field, pointing sideways at 3 m/s. Rotate its arrow to aim
it. **Speed (m/s)** sets air speed, **Gusts** adds changing strength and eddies,
and **Seed** repeats the same gusts when you start again. Zero gusts gives
steady wind. Turn **Wind** off for still air; it starts off in new scenes.

Visible Wind force fields add together. Wind starts on all the garments
once every moving seam has closed. The arrow direction, speed, gusts and seed are read during
**Simulate**, and can be keyframed for **Simulate Animation**. Position, object
scale and Falloff do not limit the wind: it blows throughout the scene. The
body and other cloth do not shelter it. With gusts, press **Stop** when you like
the shape. The wind pushes hardest on cloth facing it and slips past cloth
turned edge-on. It uses the area facing the flow and the speed of the air
relative to the cloth, so reducing particle distance does not make it stronger.

Save the .blend file to keep the Wind objects, their animation, the Wind
switch and garment tacks. Wind belongs to the Blender scene, so a pattern-only
starter does not carry it.

## Export

The finished mesh keeps the simulated shape. You can still pick the tack
marks. There is no modeled thread.

Sansar export joins the cloth points nearest the two marks with one stitch.
The file keeps the tack's **Length (mm)** as the stitch's rest length.
Sansar's current client closes the stitch fully even when you leave thread
between the ends. You get one warning per export if the file includes any
cloth tacks with thread.

Even one stitch can tangle a layered garment such as a jacket in Sansar.
Turn on **Hold Without Stitches** in [Sansar Export](reference.md#sansar-export)
to join each tack that has no thread at one shared point of cloth instead.
Tacks with thread keep their stitches, so set their length to **0** and
simulate again if you want them joined this way too.

Check that both pieces are placed and turned on. Export names tacks it
leaves out because a piece is missing, both ends are frozen, the grips
overlap or the nearest points are already joined. If a stitch crosses the
selected body, export stops. Adjust the drape or move the marks and
simulate again.

Body tacks on active pieces become body attachments. A body tack with
thread loses its slack and produces a warning. Export keeps the draped
shape and leaves out wind with a message. Set up wind again in the
destination.
