# Tool and panel reference

[Guide contents](README.md) · [Troubleshooting](troubleshooting.md)

The Pattern Editor has its tools on the left. Press **T** to show them. Its
sidebar is on the right: press **N**, then choose **Pattern**. In the 3D View,
press **N** and choose **DesignBlender**. Some panels appear only when their
kind of item is selected. Expand a panel by clicking its heading.

## Starter garments

The quickest way to start a garment is from a built-in or saved starter. Open
**Starters** in the 3D sidebar (**DesignBlender** tab), use the **Starter**
menu in the Pattern Editor's **Garment** panel, or open **Add > Garment
Starter** in the 3D View (**Shift A**). Adding a starter makes it the active
garment in one undo step, with its measurements available in the **Adjust Last
Operation** redo panel right afterward.

To start without a body mesh, switch to **Object Mode** and select a local
collection in the Outliner, such as **Scene Collection**. In **Starters >
Add Mannequin**, click **Male** or **Female**. With a garment active, use
**Simulation > Add Mannequin**. You can also use **Shift A > Mannequin** in
the 3D View. Each click adds a separate rigged Sansar AV2 body, with its feet
at the 3D cursor and its front facing **-Y**. Move the cursor first to put
two mannequins side by side. The most recent one becomes **Body**.

To pose a mannequin, select **Male Rig** or **Female Rig** in the Outliner
and enter **Pose Mode**. If the rig is locked, allow selection on its
collection and all parent collections. Use **Alt Z** to see the bones through the mesh.
Return to **Object Mode** before simulating. To drape on a different mesh,
choose it in **Body**. Any shape, pose or facing is fine for manual placement.
Human placement guides are optional.

Built-in starters: **Tube** (2 to 6 panels, straight or tapered, for a neck,
leg, arm, tail or trunk), **Scarf**, **Poncho** (round or square with a neck
opening), **Cape**, **Skirt** (flared with a waistband), **Sleeveless Top**,
**Hooded Jacket** (zipped front, three-panel hood, sleeves and rib bands),
**T-shirt**, **Trousers** and [**Shirt**](shirt.md) (button front, turned collar and cuffs).

For a fitted **T-shirt**, choose **Body**, add the shirt and press **Simulate**
with **Gravity** on. The sleeves may start a little way down the arms so the
sides can sew together. For a narrow neck opening, Add turns the cloth over
the shoulders if there is room. To repeat this placement, select the whole
shirt and use **Reset** with the same body selected.

With **Manual at Cursor**, the **T-shirt** starts with a gap between each
sleeve and the bodice. If an older saved placement catches at the underarm,
move both halves of that sleeve outward together until the stitches between
them clear the bodice, then press **Simulate**.

For fitted **Trousers**, choose **Body**, add the trousers and press **Simulate**
with **Gravity** on. The four panels wrap around the legs and meet at the waist.
The hem fits over the calf and ends at the ankle. **Hem Girth** measures one
leg. **Ease** adds room at the hips and thighs and a smaller amount at the
waist. A [Waist attachment](#attaching-to-the-body) keeps the trousers up even
on a straight-sided mannequin. To restore the starting fit, select all four
panels and use **Reset** with the same body selected. Panels you moved with
the guided controls return to your edited placement.

When adding trousers under a top with **Add to Current Garment**, leave
**Gravity** and **Stop When Settled** on and press **Simulate** once.
The pieces sew together before the top's weight pulls on the trousers.
If the waist cannot fit under the top, move the top out a little and try again.

Use the same settings for the [Hooded Jacket](hooded-jacket.md), with or
without **Patch Pockets**. If the run names a blocked seam, correct the
placement or pairing first.

| Control | Use and steps | Keys and limits |
| --- | --- | --- |
| **Add Mannequin** | Click **Male** or **Female** to add a poseable body at the 3D cursor. | **Shift A > Mannequin**. Undo removes the new mesh and rig and restores the previous **Body**. |
| **Body** | Choose a body mesh in **Starters** before adding a garment. | With a garment active, use **Simulation > Body** and expand **Add another garment** in Starters. |
| **Patch Pockets** or **Chest Pocket** | Add a mirrored pair on the **Hooded Jacket** or one left chest pocket on the **Shirt**. | Choose before **Add** or in **Adjust Last Operation** (F9). The printed fronts include the [sewing lines](#pockets-loops-and-linings). |
| **Add** | Creates the chosen starter with seams, notches, grain, symmetry or mirror links, fabric and 3D placement ready to simulate. | For **Sleeveless Top**, **T-shirt**, **Trousers**, **Poncho**, **Cape**, **Shirt** and **Hooded Jacket**, measurements and placements are fitted afresh to the chosen **Body** when human guides fit (**Sleeveless Top** and **T-shirt** use **Hem Girth** sized to clear the widest lower torso girth plus ease). If guides, openings or starting coverage are unsuitable, Add refuses without changing the garment. After automatic placement (and redo-panel tweaks), overlapping pieces are nudged outward; a starter that cannot clear the body or surround its intended section is refused. |
| **Manual at Cursor** | Draft the chosen built-in starter at the 3D cursor for hand placement. | Warns about new pieces inside the body without moving them. Use **Place Piece** for one panel or **Select Whole Garment** before **G/R/S** in the 3D View. Adjust openings and pins. **Simulate** checks again after sewing offsets. **Shirt** keeps curved guides that follow the garment on Reset. |
| **Around Body** | Click a point on the chosen **Body** in the 3D View, then drag along the part to set the length. | Hover to see the closed ring through the click. It can tilt near a joint. **Tube**, **Scarf** and **Skirt** use the ring's girth plus ease and follow the local direction. A **Tube** measures the dragged end on the same part. If a required ring is missing, no cloth is added. Tops, jackets, trousers, capes and ponchos need fitted guides or **Manual at Cursor**. **Esc** or right-click cancels. |
| **Save as Starter** | Saves the active garment's pattern, seams, fabrics, graphic image references, starting placements and 3D fold choices (without the draped shape) under a name in the extension data folder. | Folded starters, fitted T-shirts and fitted trousers keep their curved guide placements. Load them with the same **Body** and the cursor at the original garment origin to repeat the fit. Loading does not measure a new body. Supports any Unicode name without file collisions and writes atomically. Saved starters appear in the same starter menu and dropdown. Loading validates the file, assigns fresh IDs, and can either start a new garment or **Add to Current Garment**. Replacing an existing name or deleting a saved starter asks for confirmation. |

## Drawing

A pattern piece is a flat shape cut from cloth. Its outline is the outside
edge. Draw at real size. **Garment > Unit** controls typed pattern lengths,
graphic coordinates and sizes, and starter measurements:
**Millimeters**, **Centimeters** or **Inches**. You can also type a unit with a
length. In starter measurement boxes, type a number in the chosen unit or a
length such as `5in`, then press **Enter**. Keep **Scene Properties > Units >
Unit Scale** at **1.0** for simulation.

| Tool or panel | Use and steps | Keys and limits |
| --- | --- | --- |
| **Garment** | Choose the garment to edit, click **New Garment** for an empty garment, or open **Starter** to add a built-in or saved starter. Drawing without one also creates it. Set the garment's **Particle Distance (mm)** here. | Save the Blender file to keep the garment, its placement and its drape. Selection is not saved by Undo. |
| **Draw Piece** | Click each corner. Click the first corner again, or press **Enter**, to close the shape. | Type the next edge's length. **Shift** uses 15° directions. **Ctrl** disables snapping. **Backspace** removes typed text, then the last corner. **Esc** cancels. Needs at least three corners and an outline that does not cross itself. |
| **Rectangle Piece** | Drag between opposite corners, or click the first corner and then the opposite one. | Type `width x height`, then **Enter**, in the chosen Unit. **Shift** makes equal sides. **Alt** draws from the center. **Ctrl** disables snapping. **Esc** cancels. |
| **Ellipse Piece** | Draw between corners of the box that will contain the ellipse. | Same controls as Rectangle Piece. **Shift** makes a circle. **Alt** draws from the center. |
| **Frame Pattern** | Fit the selected pieces in the canvas. With no selected pieces, fit all of them. | **Numpad .** frames the selection; **Home** frames everything. Wheel zooms; middle mouse pans. |

The left toolbar has five flyouts: **Select / Edit**, **Draw**, **Sew**,
**Shape** and **Details**. Hold a toolbar button to open its flyout, or open
the named active-tool menu in the header. The header also offers the active
**Garment**, **New Garment**, **Starter**, **Frame** and **Pattern Files**.
It does not create or edit a separate node document.

Choose tools with the number row: **1** Select Piece, **2** Edit Shape,
**3** Draw Piece, **4** Sew Edges, **5** Dart, **6** Graphics. These shortcuts
apply only in the Pattern Editor canvas. Wheel, middle mouse, Home, Numpad .
and Blender's 3D navigation keep their usual behavior.

Smaller **Particle Distance (mm)** adds more cloth points. It captures smaller
curves and folds but takes longer to simulate. The piece can override the
garment's spacing in **Selected Item** with a whole piece selected. The arrow beside it is **Use Garment Default**.

### Very small garments

When every participating piece is under 50 mm wide and high in its own
flat pattern, **Simulate** enlarges the cloth and body together for the
calculation, then shrinks the result back. Above 31.25 mm the enlargement
gradually tapers off, reaching ordinary size at 50 mm. Gravity, wind, pressure and the way the fabric bends act
as on the enlarged character. The result will differ from a physical doll
dressed in full-thickness fabric.

The largest outline sets the scale, including curves. Moving or turning the
pieces, changing Particle Distance or choosing a different Quad Size leaves
that scale alone. Presets and new pins and bands use placed pieces when
available. Before the first placement they use the enabled draft pieces.

For example, a 10 mm piece becomes
640 mm for the calculation. The usual 2 mm seam check then allows
0.03125 mm in the scene. Sewing, pocket and weld distances shrink by the
same factor, as does the extra space left when adding a lining. **Follow
Animation** keeps the first frame's welds throughout the recording.
The pattern, particle distance, fabric thickness,
pin targets, recorded frames and exported geometry all use the actual size.
Starters and fabric presets give you thin fabric. If you type a thickness
yourself, the solver uses that value.

If the solver reports that triangles are too narrow, check the height it
needs in millimeters. Increasing **Particle Distance** often helps. A narrow
tip or a short marked edge may also need editing.

## Select on Cloth

Choose **Select on Cloth** in the 3D toolbar, or in **N > Selection**. Hovering
highlights the piece, edge, internal line or seam a click will select. This is
the same selection as the Pattern Editor's, in both directions. Placed pieces
work before their first drape, and recorded frames can be selected too.

**Shift-click** adds or removes an item. Where sewing covers an edge, a normal
click takes the seam first. Hold **Ctrl** to preview the next item underneath;
keep Ctrl-clicking in the same place to cycle through the edges, piece, pocket,
other garments and far side. The label names the next choice. A normal click
returns to the visible surface. Clicking another garment makes it the garment
being edited. The **Selection** sidebar offers the same fabric, layer, sewing,
elastic and finishing controls as the Pattern Editor for the chosen items.

Select pieces and press **H** to hide them or **Shift H** to isolate them in
their garment. **Alt H**, or **Show All** in the Selection sidebar, restores
every garment's pieces. An amber label lists hidden pieces even with overlays
off. Hiding only affects the working view: all pieces still simulate,
finish and export. Hidden choices survive undo, a new drape and saving the
Blender file. The finished mesh always shows every piece.

## Draw on Cloth

Choose **Draw on Cloth** in the 3D toolbar or **Selection** sidebar. Click the
points of an open style line on the visible garment, then press **Enter**.
The blue preview follows the cloth between clicks, including folds. **Backspace**
removes the last point; **Esc** or right-click cancels. Turning the view or
changing the cloth while drawing cancels the unfinished line.

The result is selected internal lines in the flat pattern, split at sewn seams
into continuous parts on each piece. Their positions are recovered from
the cloth's flat coordinates, within 0.5 mm. Ends at an outline or internal
sewing line attach to it. A line drawn from outside one outline to outside
another is ready for **Cut** in the Selection sidebar or Pattern Editor.
Other sizes and linked pattern pieces follow the existing internal-line rules.
The complete stroke undoes in one step and keeps the drape.
After resizing a pattern, drawing on its retained drape follows the edited
pattern. A matching stroke across linked mirror pieces creates each line once.

Draw across the visible layer. Hide or isolate pieces first to reach covered
cloth. A line cannot jump across an open seam, a body covering the cloth or
the hidden side of a fold. Crossings with existing internal lines are refused;
cancel and draw each part separately, ending on the existing line. A pattern
edit makes a recorded animation older, as with drawing in the Pattern Editor.

## Reference pictures

Open **Reference Pictures** in the Pattern Editor sidebar to draw over a scan,
photo or sketch. [Trace a paper pattern](trace-a-picture.md) shows the whole
job. A garment can have several pictures. They lie behind the pieces, and no
drawing or selecting tool can touch them.

| Control | Use and steps | Keys and limits |
| --- | --- | --- |
| **Add Picture** | Choose an image file. Without a garment, this also creates one. A new picture is 1 m along its longer side until you set its size. | PNG, JPEG, TIFF, TGA, EXR, BMP and WebP. Transparent parts show as white paper. The newest picture lies on top. |
| List | Click a picture to choose it. Double-click to rename it. The eye hides it; the lock keeps it from being moved, resized or removed. **−** removes it. | The controls below the list work on the chosen picture. |
| **Opacity** | How strongly the picture shows. | Also works on a locked picture. |
| **Set Real Size** | Click the two ends of a length you know, type the real distance and press **Enter**. | Distances are in **Garment > Unit**, or type a unit, such as `4in`. Click again to move the nearer mark. The wheel zooms on the pointer. **Backspace** takes back a typed character, then a mark. **Esc** cancels. Without typing, it shows the distance between the marks, so it can also check a size. |
| **Straighten** | Click the two ends of a line that should be level or upright, then press **Enter**. | Uses the nearer direction. **X** makes the line level and **Y** upright. |
| **Correct Perspective** | For a photo taken at an angle. Click the four corners of a flat rectangle in any order, type its `width x height` and press **Enter**. | This also sets the size and makes the rectangle level. The sides show which one gets which number. Parts of the photo much farther from the camera than the rectangle are left out. It can't correct a bent page or a lens that curves straight lines. |
| **Width (mm)**, **Rotation** | Resize or turn the whole picture about its middle. | Use **Set Real Size** for an exact size. |
| **Pictures** tool | Drag a picture to move it, a corner to resize it, or the round handle to turn it. Or use **G**, **R** and **S**. | Type a distance, degrees or a factor. **X** or **Y** moves along one axis. **Shift** uses 15° steps. **Ctrl** resizes from the middle. **X** or **Delete** removes the chosen picture. |

Pictures are saved with the garment in the Blender file and are copied and
appended with it. All sizes and colorways share them. They are ordinary Blender images: use **File > External
Data** to pack them into the file. They never appear in prints, pattern files,
Sansar exports, saved starters or the fabric. **Home** frames them along with
the pieces; hide a picture to leave it out.

## Pattern from a surface

Select mesh faces in **Edit Mode**, then click **3D View > N > DesignBlender >
Pattern from Surface > Pattern from Faces**, or use the mesh **Face** menu.
The pieces start around the evaluated surface, including its pose. The
source stays unchanged. Mark mesh **Seams** to open the selected surface
or divide it into panels. The tool sews those cuts and leaves the selection
boundary free. A short mark inside a panel can leave both sides connected.
If the tool warns that it skipped sewing, extend the mark to a boundary
or another cut and try again.

Use **F9** immediately afterward to change:

| Control | Meaning |
| --- | --- |
| **Ease (mm)** | Outward room, initially **15 mm**, plus a small collision gap. |
| **Max Stretch (%)** | Allowed length change when flattening, initially **10%**. A lower value can require more panels. |
| **Smooth Edges** | Smooth selection steps and the joins between free hems and seams within about one face width, keeping marked corners. On by default. |
| **Outline Detail (mm)** | Curve fitting detail, initially **1 mm**. Smooth Edges also removes small mesh steps. |
| **Start New Garment** | Turn off to add to the current garment. Apply its scale first. Joins to older pieces are manual. |

Select at most **20,000 faces** (**40,000 triangles**). Non-manifold selections,
unopened handles, topology-changing modifiers, excessive stretch or poor panel
shapes, more than **64 pieces**, seam differences over **1%**, and cloth that
cannot start clear of the body are refused before saving. Try simpler marked
seams, a smaller selection, or more Ease. A strip too narrow for the fabric
thickness is also refused.

The plain surface is tried first, including deliberate facets and corners.
Coarse surfaces also get a private rounded plan when the plain plan fails,
has many pieces, or has scraps, complicated outlines or poorly matched sides.
The tool compares the plans by piece count, scrap size, outline turning and
matching sides, and keeps the better valid plan. Exact developments stay plain.
Pattern size is corrected from the original body, and the placed cloth clears
that body with the requested Ease. Moving or turning the body does not set
the rounded plan's axes; its collision gap does not set its cuts.
Poor coarse plans also try broad sides with a seam along the body's middle.
This middle can curve with a turned body. The private cloth is remeshed into
even triangles so small facets do not force extra scraps. Marked panels that
already flatten within the limit keep their cuts, including deliberate narrow
bands. New cuts in other panels subdivide both sides of shared seams together,
so they stay sewn.
Other plans with scraps can try even triangles too, without rounding the surface.

With Smooth Edges on, a stepped selection rim that lies within one face width
of a plane can be cut again as a whole curve on the original body. This removes
broad waves without folding the old tiny boundary triangles. Marked boundaries
and the body's own openings keep their paths. Jagged non-planar rims can also
be replaced by a smooth line on nearby faces, keeping the same openings.
The rounded cloth's free rims can curve with the rest of its surface when
Smooth Edges is on. The source is never subdivided, cut or smoothed. If a coarse plan's
fitted outlines fail validation, other planned cuts are tried before refusing.

Very strict stretch limits can stop the panel search before a pattern is
found. The search counts mesh work, so the same input gives the same result
regardless of machine speed. Mark simpler seams or select a smaller region
when this happens.

Edit the result in the Pattern Editor. Check **Simulation > Body**, leave Edit
Mode, and simulate with gravity. Use pins or a smaller **Fit** if it slides off.
Saving and remeshing keep the fitted shape; **Placement > Reset** discards it.

## Editing

Grain is the direction of the lengthwise threads in woven cloth. The arrow on
the pattern shows it. **Grain** turns that direction without turning the piece.

| Tool or command | Use and steps | Keys and limits |
| --- | --- | --- |
| **Select Piece** | Click inside a piece to select it. Drag it to rearrange the flat pattern. Drag empty canvas for a selection box. | **Shift-click** adds or removes a selection. **A** selects all pieces; **Alt A** clears selection. |
| **Edit Shape** | Click or drag a point or edge. Moving an edge moves its ends. Curve handles appear when you select a curved edge. | **Ctrl-click** an edge adds a point. **Shift-click** extends selection. A box selects points and edges. **A** selects all points. |
| **Edit Curve** | Drag the middle of a straight edge to bend it. Then drag its handles to refine the curve. | While dragging handles, **Shift** uses 15° steps and **Ctrl** disables snapping. **Esc** restores the old curve. |
| **Add Point** | Press on an edge. Slide to the new point's position and release. This preserves the curve's shape. | Type a distance from the nearer end before releasing. The midpoint snaps; **Ctrl** disables that snap. **Esc** cancels. |
| **Straight or Curved** | Select edges with Edit Shape, then switch their curve type. | **V**. Making a curved edge straight removes its bend. |
| Move, rotate, scale | Select pieces or shape points, then use **G**, **R** or **S**. Move the pointer, or type a value, and confirm with a click or **Enter**. | **X/Y** constrain movement or scaling on the pattern table. **Shift** snaps movement directions and rotation to 15° steps, or scaling to steps. **Ctrl** disables movement snapping. With **X/Y**, a typed signed distance moves along that axis regardless of pointer direction. Without an axis constraint, typed movement follows the pointer. **Esc** cancels. |
| Duplicate | Select pieces, press **Shift D**, then place the copies. | These copies are independent. **Esc** cancels the whole duplication. |
| **Delete** | Select pieces, points, lines, notches, seams, held bands, stitching, graphics or buttons, then delete. | **X** or **Delete**. A piece must retain at least three corners. Deleting an edge also removes details that depend on it. |
| **Selected Item: Piece** | With whole pieces selected, edit **Name**, **Fabric**, **Grain**, spacing and state. | Select one piece to rename it or [place its print](#place-a-print-and-match-a-seam). **Active** simulates; **Frozen** stays fixed; **Off** leaves the piece out of simulation and meshing. |
| **Selected Item: Point / Edge** | With one point selected, edit **X** and **Y** (from the piece's center) in the garment's Unit. With one edge selected, edit **Length** (keeps the start point and direction, moves the end point, and scales curve handles). | Uses the same rules as dragging for symmetry, linked pieces, seams, holes, buttons, pins and placed cloth. |

Undo is Blender's usual **Ctrl Z** (**Command Z** on macOS). An undo restores
the edit, but may leave a different selection. Check selection before continuing.

## Symmetry and linked pieces

Use **Pattern > Mirror** for these controls.

| Control | Steps | Limits |
| --- | --- | --- |
| **Edit Symmetrically** | Select one whole piece and enable it. Edits to one half repeat on the other half. | Enabling it can reshape the piece to make its halves match. Turn it off before an edit that needs an asymmetric result. |
| **Unfold at Edge** | Select one straight outline edge with Edit Shape. Click Unfold at Edge. The half pattern becomes a whole symmetric piece across that edge. | The selected edge must be suitable for unfolding without overlapping the cloth. |
| **Mirror Copy** | Select whole pieces and click Mirror Copy, or press **Alt D**. | Makes linked reflected partners. A symmetric piece cannot also receive a mirror partner. |
| **Pair Pieces** | Select two pieces. Under **Pair as mirror images:** choose **Keep …'s Shape** for the source you want. | This replaces the other piece's shape. Read the source name before clicking. |
| **Mirror Shape** | Select one member of a pair and enable this to repeat pattern edits on its partner. | Turning it on copies the selected member's shape. |
| **Mirror Placement** | Enable this to reflect placement changes to the partner. | This uses the body's mirror plane, or the fallback plane without a body. It is an optional convenience for symmetric bodies, not a requirement for dressing them. |
| **Unpair** | Select either member and click Unpair. | Keeps both current shapes but removes the link. |

## Internal lines and notches

An internal line is a path inside a piece. It can mark a fold, a cut or a sewn
detail. A notch is a small matching mark along an edge.

| Tool or control | Steps | Keys and limits |
| --- | --- | --- |
| **Internal Line** | Start inside a piece or on its boundary. Click points. **Enter** or double-click finishes an open line. Click the first point to close it. | Type edge lengths. **Shift** uses 15° directions; **Ctrl** disables snapping; **Backspace** steps back; **Esc** cancels. Keep the path in the cloth. An open path for cutting must end on the outline. |
| **Internal Rectangle**, **Internal Ellipse** | Draw a box inside a piece, as for Rectangle Piece or Ellipse Piece. | The shape must fit inside the piece. Width × height typing, **Shift**, **Alt**, **Ctrl** and **Esc** work as for the corresponding piece tools. |
| **Line > Hole** | Select a closed internal line, then enable Hole to remove its inside. | Open lines cannot be holes. A hole cannot contain another internal line. |
| **Line > Fold Angle**, **Fold Direction** | Select internal lines. **Mountain** makes a ridge on the front of the cloth; **Valley** makes a groove. | A plain, flat line has angle 0°. A pressed flat fold is 180°. These controls are disabled for holes. **Fold in 3D** moves the cloth before simulation; the angle controls alone set its crease for simulation. |
| **Make Piece** | Select a closed internal line and choose Make Piece in Line. | Makes a separate piece from its shape. An open line cannot make a piece. |
| **Notch** | Click an edge to add a notch. Drag an existing notch along its edge. | Type a distance from the nearer end before release. **Esc** cancels; **Delete** removes a selected notch. It marks the pattern; it does not hold cloth together. |

Use Select Piece to select a whole internal line; use Edit Shape for its points
and edges. Use Edit Curve to bend its edges.

## Darts, cutting, spreading and pleats

A dart takes a wedge out of a flat pattern and sews its sides together, making
room for a rounded body. A diamond dart does this inside a piece, with a point
at each end. A pleat adds cloth folded back on itself. These tools
are in the toolbar and **Pattern > Shape**. **Right-click** opens the Shape menu.

| Tool or command | Steps | Keys and limits |
| --- | --- | --- |
| **Dart** | Drag inward from an outline edge for depth and sideways for width. For a diamond dart, start inside the cloth and drag from its center. | Type `width x depth`; a single value sets depth. **Shift** uses 15° directions; **Ctrl** disables snapping. The opening must fit the edge and the tip must remain inside the cloth. |
| **Offset** | Drag an outline or internal line to make a parallel line. | Type the distance. **O** toggles **Move outline**, which changes the boundary instead of adding an internal line. **Esc** cancels. Excessive offsets can fail at tight corners. This is different from seam allowance. |
| **Cut** | Select internal lines and click Cut. **Sew the cut** adds a seam between the new edges. New pieces get an unused numbered name. The smaller side moves a little away on the pattern table, so you can pick either new edge; a piece cut from the middle moves beside the old one. Seams and placed or draped cloth stay where they are. | Open cuts must attach to the outline at both ends and only there. A closed line can cut out a separate piece. Existing holes and crossing details can block a cut. A pocket or other edge sewn to the line also blocks a sewn cut: see [Pockets, loops and linings](#pockets-loops-and-linings). |
| **Slash and Spread** | Draw an open internal line from outline to outline. Drag near one end to open that end, or near the middle to open both. | Type the opening distance; **Ctrl** disables snapping; **Esc** cancels. The new cloth must not overlap itself. |
| **Join Pieces** | Select one seam, or its two outline edges, then click Join Pieces. **Keep join line** retains the old join as an internal line and preserves its fold. | Stop simulation first. Needs one continuous run of whole outline edges per side, on different pieces. Enable the seam and remove its zipper. Edge lengths and shapes must match within 0.1 mm after alignment. It cannot close a ring or make the pieces overlap elsewhere. |
| **Pleat** | Select one straight open internal line attached to the outline at both ends. Set **Kind**, **Depth**, **Flip**, **Count** and **Spacing**, then click Pleat. | Turn off Edit Symmetrically first. Shape-linked partners follow. **Count** is at most 100. Stop simulation first. A repeat that leaves the cloth or touches a line or hole cancels the whole operation. |

**Knife** makes one facing fold and adds twice Depth in cloth. **Box** makes
two folds with a central front panel and adds four times Depth. **Flip** reverses
a knife's direction or makes an inverted box. Looking from the selected line's
start toward its arrow, added cloth opens to the right; Flip opens to the left.

**Spacing** is the finished distance between pleats. For repeats, it must be at
least Depth plus 3 mm for Knife, or twice Depth plus 3 mm for Box. The flat
pattern includes the extra cloth as well as this spacing.

**Sew pleat ends** closes **Start** by default. **Close** also offers **End** and
**Both**. The displayed Start coordinates and line arrow identify the ends.
Existing seams and held bands skip the extra folded cloth. Slanted or curved
outlines currently get straight edges across the added gaps. Inspect these
ends before using the result as a cutting pattern.

Placed pieces retain their drape as pleats are added. The extra cloth starts
folded with small gaps between its layers. Contacts with other cloth can block
the edit. Undo restores the pattern and its prior 3D shape together.

## Everyday drafting

**Right-click > Drafting** has these everyday edits. Round Corner, Extend Line
and Trim Line also have toolbar tools. **Esc** cancels a preview or dialog;
Blender's **Undo** restores a completed edit. Shape edits repeat in every named
size and on symmetric halves and shape-linked partners.

| Tool | Use | Result |
|---|---|---|
| **Round Corner** | Drag from a corner or type a radius. Select several corner points with Edit Shape first to round them together. | Straight and curved edges meet the new arc smoothly. The radius stops at what fits in the smallest size, with a message. A button, pin or other detail in the cloth being removed can require a smaller radius. |
| **Divide Edge** | Select edges with Edit Shape, then choose the number of **Equal Parts**. | Divides by length along the curve. Sewing, notches and allowance follow the new edges. |
| **Extend Line** | Click near the end of an open internal line. | Continues straight from its end to the nearest outline or internal line and joins it there. A curved end keeps its curve and gets a straight continuation. |
| **Trim Line** | Click near the end to shorten. Another line must already end on this line. | Removes the end back to that junction. Sewing and details on the remaining run stay; move a detail first if trimming would remove it entirely. |
| **Flip Horizontally / Vertically** | Select pieces, stop simulation and choose a direction. | Flips each piece about its center on the table, or its symmetry axis. Grain and print direction turn with it; image lettering stays readable. Linked partners flip too. A sewn selection mirrors together across the body's middle in 3D; select its sewn neighbors if requested. Existing drapes, pin targets and body tacks follow the flip. Choose the tacks' body first; their new ends must lie on its surface, within rounding tolerance. If a tack would miss, nothing changes: remove that tack, flip, then place it again. Stationary body ends keep their original attachment, including at touching body parts. On a symmetric piece, tacks to unflipped cloth stay on their side. Both directions keep the cloth upright in 3D; Vertical turns its view on the table. |
| **Align Left / Center / Right / Bottom / Middle / Top** | Select two or more pieces. | Lines up their bounds or centers inside the selection's overall bounds. |
| **Distribute Horizontally / Vertically** | Select three or more pieces. | Makes the gaps equal and keeps the outer two pieces in place. |

Align and Distribute only arrange the pattern table. They leave the cloth's
shape, placement and drape in 3D unchanged. Negative gaps mean the pieces
overlap; spread the outer pieces farther apart before distributing to add room.

## Sewing

A seam joins two paths in cloth. Sewing brings them together during simulation;
internal joins leave room for cloth thickness. Use Topstitching to add a visible thread row.

| Tool or panel | Steps | Keys and limits |
| --- | --- | --- |
| **Sew Edges** | Click the first edge, then the edge to join it to. Click near the ends that should meet. Colored ticks show the paired direction. | **Shift-click** collects several connected edges on one side; **Enter** advances to the other side. **Backspace** removes an edge; **Esc** cancels. Already sewn paths cannot simply receive duplicate seams. |
| **Sew Part** | Click the start and end of the first path, then the start and end of the other. It can follow outlines or internal lines. | Type a path length. The second side can snap to the first side's length. **Ctrl** disables snapping. **Backspace** steps back; **Esc** cancels. |
| **Select Seam** | Click a seam's colored path. Drag an end handle to slide its end along the cloth boundary. | **Shift-click** extends selection. **F** reverses the second side. **X/Delete** removes the seam. **Esc** cancels a handle drag. |
| **Selected Item: Seam** | Shows **First side**, **Second side** and **Difference** for one seam. | **Reverse Seam** changes which ends meet. **Turn Off** excludes selected seams from sewing; **Turn On** enables them again. **Delete** removes them. |
| **Selected Item > Fold Angle**, **Fold Direction** | Set the crease on every selected seam, from 0° (flat) to 180° (pressed flat). | **Fold in 3D** folds the placed cloth now and matches its simulation angle. Both sides of the seam must be placed and the seam must be on. |

**Mirror Sewing** in the Pattern Editor header and the 3D sewing tools is on by default. Sew one side
of linked mirror pairs or symmetric pieces and its image is sewn too, including
partial paths, gathers and sewing onto internal lines. Both paths highlight
while you choose them. Press **M** during Sew Edges or Sew Part to switch it.
Turn it off to sew or edit just the selected side.

Reverse, sliding an end, on/off, delete, **Fold Angle**, **Fold Direction** and
zippers also follow an existing image. Topstitching, puckering and body attachments
follow the same mirror links. **Mirror Copy** adds a copied piece's sewing to symmetric
neighbors; it names any neighbor that still needs sewing. Center seams are
created once. Cloth without an image, or already sewn differently on the other
side, stays independent. Editing a lone seam leaves it alone; turning the
switch on does not add missing seams to an existing garment.

Mixed outline and internal-line topstitching creates separate rows, so either
mirror image can be selected and edited. A row on a symmetric panel's center
line has an offset image on the other side. With zero offset and several rows,
the center row and further rows become separately editable on both pieces.
Sliding leaves the other seam side unchanged in every size; Mirror Copy uses
each size's own sewing spans.

Set a seam's **Fold Angle** from 0° (flat) to 180° (pressed flat). **Mountain**
creases toward the front of the cloth; **Valley** creases away from it.

Different flat lengths make the longer side gather, or the shorter side stretch.
A gather is extra cloth drawn into a shorter seam. Check the length difference
before assuming a lumpy seam is a simulation failure.

### Sew on the garment

Stop simulation or animation recording. Choose **Sew Edges** in the 3D View toolbar or
**N > Selection**. Work in Object Mode on the active garment. You can sew
placed pieces or use the shape left by a drape.

1. On an open armhole, click the front edge near the underarm.
2. Hover over the front of the sleeve cap near its underarm. The green line
   pairs the starts and the orange line pairs the ends. Both white arrows
   should run toward the shoulder. To reverse the sleeve arrow, hover near
   the other end of the sleeve edge. To reverse the first arrow, press
   **Backspace** and click the armhole edge again near the intended start.
   Check the flat lengths at the bottom of the view.
3. Click to sew. Orbit to the back to join the rest of the cap. If the
   armhole runs across the back and a yoke, **Shift-click** the back edge,
   click the yoke edge, then click the matching sleeve edge.

![Preview of a sleeve on a synthetic form. Both arrows run from the underarm toward the shoulder.](images/sew-on-cloth.png)

For a collar, collect the neckline in order from the front opening to the
center back. **Shift-click** each edge and press **Enter** to finish that
side. Repeat along the bottom of the collar stand, starting at the same
opening. A plain click on the last edge also finishes a side.

Only visible edges and internal lines can be picked. Where two edges touch,
zoom in and aim just inside the piece you want. Orbit to see around the body
or use [Select on Cloth](#select-on-cloth) and **H** to hide a covering layer.
**Show All** brings it back.

Use **Sew Part** for a shorter run. Click the start, move along the edge in
the sewing direction, then click the end or type a length and press **Enter**.
Repeat for the other side. Endpoints snap to corners and the second side
can snap to the first side's flat length. Hold **Ctrl** to skip snapping.

**M** switches Mirror Sewing during a seam. **Backspace** steps back and
**Esc** cancels. The new seam is selected in both views whichever one you
used to sew it. **Undo** removes the seam and its mirror together. Run
**Simulate** to pull the sewn edges together.

## Attaching to the body

An attachment holds a narrow band of cloth near the body. It is useful for a
waistband that would otherwise slide off. In **Pattern > Attachment**, select
edges, choose **Region**, and click **Attach to Body**. **Select Attachment**
clicks the shaded band for editing. Set **Width (mm)**, **Automatic Stiffness**,
or a manual **Stiffness (N/m³)**. **Enabled** turns the hold on or off;
**Delete Attachment** removes it.

Region names are intended for human garments. Free placement and ordinary body
collision work without them. Place the band near the surface it should hold.
With no Body chosen, marked bands do not hold anything. [Pins](#pins) can
hold spots, edges, lines or areas with or without a body.

The Region choices are **Neck**, **Shoulders**, **Chest**, **Waist**, **Hips**,
**Wrists**, **Ankles** and **Other**. They label the hold; they do not reposition
the garment for you.

## Sizes

The Pattern Editor's **Sizes** panel keeps an ordered list of named sizes.
The header and panel show the current size. Add, rename, duplicate, reorder or
remove sizes there; **Use Current as Base** keeps every shape while choosing a
new base. The last size cannot be removed. Size names must differ beyond leading/trailing spaces and case.
Non-Latin names are supported. Old garments start with one size.

Edit the current size with the normal point and curve tools. In the base size,
edits change the drawn pattern and the other sizes keep their changes from it.
In another size, edits record changes from the base. Unchosen outline points
interpolate by distance along the base edge loop between chosen points; one
chosen point translates the loop. Interior points and marks follow an affine
map with local correction from the outline. Curve handles share a local map at
each corner, so smooth tangents stay smooth. A structural edit records the
result at all points to preserve existing shapes. Invalid edits are refused
with the affected size's name.

**Set Selected Points** sets X and Y changes from the base in each piece's local
axes, independent of its table layout. **Each Size Step**
multiplies them by the signed number of places from the base in the list.
Select one point and click **Copy Selected Point Change**, then select the
receiving points and click **Paste Change to Selected Points**. The copied
change can be reflected in X or Y before pasting. **Set Selected Edge Length Change**
sets the growth of a whole edge or connected chain by scaling that chain about
its start. Its shared end points and neighboring edges move too. **Make Sizes
from Percent** scales each piece about its own origin as a starting point.

Notches retain fractions along edges. Seam, attachment, stitch, elastic,
zipper and trim spans follow their edges; their physical widths stay fixed.
Graphics, buttons, buttonholes and pins move with the cloth; image dimensions,
hardware dimensions, pin radii and hold targets stay fixed. Internal lines,
darts and pleats use the same moved points and handles as the outline. Linked
mirrors and symmetric editing remain mirrored in each size. Adding, deleting,
splitting, cutting and joining apply to every size in one transaction.

**Show All Sizes** draws thin colored outlines behind the current pattern.
Seam differences name the pieces on both sides and show the signed difference
(side B minus A), above 1 mm. Click a difference to select that seam in its size. **Even Side B** scales its whole piece, keeping the first seam point
fixed (the origin for a symmetric piece); side B must be on a separate piece.
Check other seams afterward. Size
switches carry the existing drape to the new cloth mesh and take one undo step;
press **Simulate** to let it settle on a matching body. Matching outlines and
interior points carry material positions. If new triangles cut across old
folds, unchanged pattern structure can keep the existing cloth triangles and
sewn edges. This retains the previous sampling density; use **Placement >
Reset** to build fresh cloth after large growth. Placement is shared.

A switch that would leave crossing cloth is refused before changing the
pattern or drape. Select all affected pieces and click **Reset** in the
**Placement** panel, then switch and simulate again. Adjust placement if the
starting pieces overlap. A file with a damaged outline still opens for repair;
saving checks all sizes. If another size is damaged, **Make Sizes from Percent**
can replace that size's changes from a valid base. Drag previews check the
current edit; release checks every affected size before saving.

DXF and SVG export the current size, or **All Sizes**. Our all-size files keep
a document record for restoring the size list on import. Other software sees
named DXF size layers and piece annotations or SVG size groups. Finished mesh and Sansar export use the
current size. When merging garments, size names are combined in order; a name
missing from either garment uses that garment's base. An empty garment adopts
the imported size list. See [Three sizes of a T-shirt](three-sizes.md).

## Placement

Use **3D View > DesignBlender > Placement**. The target above the placement
actions shows **Selected pieces (count): names** when whole pieces are selected
in the Pattern Editor. Click **Choose Piece** to clear whole-piece selection
and use the list. Point and edge selection does not override that list.
Open **Human placement guides (optional)** for guide creation, facing,
visibility, region buttons and the selected piece's guided coordinates.

Press **Esc** while dragging a piece or a placement field to put the cloth
back as it was, including its folds and any recorded drape.

Use **Fold** in the 3D toolbar to turn placed cloth along an internal line or
seam before draping. See [Fold cloth in 3D](folding.md) for steps and keys.

| Control or tool | Steps | Limits |
| --- | --- | --- |
| **Place Free** | Put selected pieces into 3D at their pattern-table positions. Select one piece and edit **Position in Garment** and **Rotation in Garment**. | These coordinates are relative to the garment object. The initial plane is XY. Rotate it to face the body and leave a gap outside the body. |
| **Place Piece** | In the 3D toolbar, drag a placed piece to move it. Hold **Shift** to turn it. | Works on free pieces as well as guided ones. It moves cloth pieces, rather than the whole garment object. |
| **Select Whole Garment** | Select the garment's parent object. Use Blender **G/R/S** to move, rotate and uniformly scale the entire garment. If disabled, include its collection in the view layer, show it and allow selection in the Outliner. | Do this before simulation. Use equal positive scale values. Avoid scaled parents and shear. **Apply Size to Pattern** keeps this size in the flat pattern; Simulate also applies it. Do not use Blender's Apply Scale as a substitute for this garment control. |
| **Create / Fit Human Guides** | Choose Body, then fit optional placement guides. For a human, choose **Facing** if **Automatic** chooses incorrectly. | These guides are for standing human forms. They are not needed for other poses, species or free placement. |
| **Front**, **Back** | Click the appropriate button beside a fitted guide's name. | Each guide places selected pieces. Mirror Placement may also move a partner. |
| **Guide** and guided controls | For a guided piece, adjust **Around**, **Height**, **Tilt**, **Wrap** and **Distance**. **Wrap** goes from flat at 0 to fully bent around the guide at 1. | **Distance** moves outward from the guide. Choose **None** for free placement. |
| **Show Guides** | Show or hide the guide outlines. | Hiding them does not remove the placement. |
| **Reset** | Return the targeted pieces to their stored starting placement. | Discards those pieces' simulated shapes and restores their 3D folds when the complete sewn fold assembly is reset together. |
| **On Sewn Lines** | Bring selected pockets, loops or linings to their internal sewing on a placed garment. | Gives one flat starting frame; Simulate conforms it to curved cloth. |
| **On Sewn Surface** | [Fit one piece to its sewn partner](#place-on-a-sewn-surface) on the current 3D cloth. | Choose **Over**, **Under** or **Beside** and a small starting gap. |
| **Remove** | Take the targeted pieces out of 3D. | Keeps their flat patterns. Unplaced pieces are left out of simulation. |

The body may face any direction. Choose the mesh object in **Simulation > Body**.
For a body made from several primitives, join them into one mesh object first.
The current pose, modifiers and object transforms are used for collision.
Open volumetric parts receive collision caps; overlaps are combined; flat sheets
receive a thin collision shell. This leaves the visible body unchanged. See
[Dressing any avatar](../any-avatar.md) for how each kind of mesh is prepared. A repair
message may appear on the first simulation. Keep the body still during the run.

### Move to Body

Keep the original body in the scene with the draped garment. In Object Mode,
select the second mesh and click **Simulation > Move to Body**. Check **From**
and **To** in the dialog. If you just used **Add Mannequin**, the new mannequin
is already **Body**. The tool looks up the original body from the last drape.
Keep that body in its original pose and position. If the cloth itself has
shape keys, apply or remove them first. A linked duplicate gets its own
cloth mesh when moved.

Leave **Grade Pattern** off to try the same size. Turn it on to scale the
whole pattern by the new body girth divided by the old one. This also changes
lengths and particle spacing. A wider body may still need shorter sleeves.

Pins, attachments, tacks and buttons go with the cloth. Grading also scales
the space between cloth and skin. A rotated or uniformly scaled copy with
matching vertices can carry the drape even after applying the rotation.
For different meshes the tool matches body sections where possible. It can
follow bent knees on a seated body. When the arms merge into the torso,
the cloth wraps the combined surface and the sleeves may hang empty.
Use a pose with space under each arm to fit sleeves.

No guides need to be created. When sections cannot be matched, the tool
uses the bodies' local bounds and surfaces. Keep similar parts along the
same local axes for this kind of move.

Inspect the result, especially openings near a tail or extra limbs. The tool
runs **Check Garment** and selects the new **Body**. Resolve any crossings,
then press **Simulate** and check again. A different number of limbs may
require changing the pattern. **Undo** reverses the move in one step.
**Reset** uses the pattern's starting placements. Free placements follow
the garment frame. Stored body guides stay where they were fitted. For
recorded cloth, use **Use Frame as Drape** first.

### Place on a sewn surface

To add a pocket to a draped shirt, sew the sides and bottom to internal lines
on the front. Leave the top open. You can leave the pocket on the pattern
table until the shirt is in place.

1. Stop **Simulate** or **Simulate Animation**. For a recorded shirt,
   choose a pose and click **Use Frame as Drape** first.
   Select just the pocket in the Pattern Editor or use
   **Choose Piece** in **Placement**. If the pocket is already in 3D, you
   can click it with [Select on Cloth](#select-on-cloth).
2. In **Placement**, click **On Sewn Surface**. Choose **Over**, set
   **Offset** and click **OK**. Press **F9** to change either setting.
3. Look along the open edge. The pocket should follow the folds with a
   little space between the two pieces. Click **Simulate** to close the
   stitches and let the cloth settle, then run **Check Garment**.

![An orange pocket follows the diagonal fold in a blue wrap on a four-legged form before sewing.](images/sewn-surface.jpg)

| Side | Where the piece starts | Example |
| --- | --- | --- |
| **Over** | On the front of the supporting cloth | A patch pocket on a curved panel |
| **Under** | Against its back, with room for the body | A facing turned inside a neckline |
| **Beside** | Past the sewn outline, continuing the curve of the edge | A cuff below a sleeve or a waistband above a skirt |

The longest stretch of sewing to a placed piece sets the reference.
**Over** and **Under** follow that one panel. **Beside** can follow a
continuous seam across both halves of a tapered sleeve.

**Offset** leaves a gap from the edge for **Beside** or from the surface for
**Over** and **Under**. Start with the suggested gap. It is usually 3 mm
and smaller for miniatures, including garments scaled in 3D. A sharp fold
can need more space, while a facing next to the body may need less.
For internal sewing, check that any different **Layer** numbers agree with
the chosen side. Leave room for the fabric thickness too. **Simulate** can
widen a small gap at those stitches.

Placement checks the proposed fit and the gap for sewing against the body
and other cloth, including the current frame of recorded garments. Adding a
piece can change the triangles on its support. If that panel hits the body,
make room under it first. Place new pieces before painting weights or adding
custom attributes or UV maps. Placement stops if a rebuild would lose them.

**Undo** restores the previous shape. The curved start is saved with the 3D
cloth. **Reset** starts from a flat placement and reapplies saved folds.
Use **On Sewn Surface** again to fit the piece to the current drape.

## Pockets, loops and linings

Sew an outline to an internal line for a patch pocket, flap or belt-loop end.
You can also sew two internal lines together for a lining or a stitched pleat.
The line must follow cloth throughout its length. It may end inside a piece,
turn corners or close into a loop. For a pocket, sew the sides and bottom and
leave the top unsewn. Unequal lengths keep their usual ease or gathering.

Place the supporting garment first. To follow a curve or fold, use
[On Sewn Surface](#place-on-a-sewn-surface). For a flat start, select the pocket and click **Placement >
On Sewn Lines** to bring it to its sewing. This also works after fitting
the garment to a body. It gives the pocket one flat starting placement; use
Simulate to conform it to a curved garment. A loop can use two separate seams
for its ends. For a pocket across a panel join or a dart, end each internal
line at the joined outline and sew the corresponding parts of the pocket edge.
Do not draw a line across the empty opening of an unsewn dart.
Across a join, **Over** and **Under** extend one panel past its edge.
Check the stitches on the other panel and adjust the pocket by hand if the
cloth turns there.

Different piece **Layers** decide the side: the higher layer goes toward the
supporting cloth's front, and the lower layer toward its back. With equal
layers, the pocket keeps the side it starts on. If both sides coincide, it
starts on the supporting cloth's front. Use the layer to choose an inside
pocket when the starting position is unclear. The choice follows the cloth
as it moves. Several pockets can share one supporting piece.

To sew two internal lines together, select the piece that should move before
clicking **On Sewn Lines**; an inside lining on a lower layer goes behind its
coat. If one of two joined pieces is frozen, the other moves to make room.

Only two cloth edges can be sewn together in one place. **Cut** therefore
refuses a line with a pocket edge sewn to it while **Sew the cut** is on, and
names the pocket. Remove the pocket's seam first, or turn off **Sew the cut**:
the pocket then stays on one of the new edges. Simulate names the pieces if
other seams bring three edges together. Remove one of those seams, or sew one
piece to an internal line beside the edge.

These joins keep separate cloth surfaces with permanent stitches, including
at corners. The supporting piece retains its own bending and any fold drawn
on the internal line. The pocket can hinge at the stitching. This join ignores
the seam's **Selected Item > Fold Angle** setting and names the pieces in a
message. Put the fold on the supporting **Line** instead.

For a pocket, try **Finished Mesh > Density 1** or **2** with **Thickness** on.
The patch and its supporting panel stay separate at the stitches. Check the
opening from above. **Check Garment** measures closure from the simulated
stitch gap and checks for crossings between finished layers.
Topstitching, buttons and transferred armature weights follow their own piece.

[Sansar export](#sansar-export) keeps the two surfaces separate and records
the stitch pairs and the gap between layers. **Hold Without Stitches**
joins them at shared points instead. A pocket sewn along its sides
and bottom stays open at the top.

You can simulate garments with pockets together with other garments. If a
moving garment has these joins, the thickest fabric used by each garment must be
within **1 mm** of the others at ordinary size. For [very small garments](#very-small-garments),
the largest piece in the outfit sets this limit. With a 10 mm largest piece
the allowed difference is **0.015625 mm**. Match thicknesses or simulate
separately if the difference is larger. Simulate a pocket garment separately
if the outfit changes its stitch clearance. Joins on a garment set
to **Keep Still** do not move, so they set no limit.

## Simulating and fitting

**Simulation** contains **Garment**, **Body**, [**Move to Body**](#move-to-body), **Quality**, **Simulate**, **Fit**, **Gravity**,
**Floor** and **Stop When Settled**. Use Object Mode. Place pieces before starting.

Click **Simulate** to sew and drape. The same **Simulate/Stop** action is at the
start of the 3D View header, including when the sidebar is scrolled. This is separate from Blender's timeline
Play button. Leave **Gravity** on. During **Sewing before gravity**, gravity
and wind stay off for the whole outfit until every moving seam has closed.
Then **Draping** begins. Wind can blow and gravity builds to full strength
over half a second of cloth time. Cloth with no open seams hangs right away,
including when you continue a sewn drape after **Stop**.

### Simulation quality

Choose **Quality** before clicking **Simulate**. Try **Preview** while adjusting
the cut and placement. Use **Normal** for the garment's usual drape or **Final**
to see finer folds. The scene remembers the settings for the next run, including
any garments set to **Simulate Too**. Earlier files open at **Normal** with
their original particle distances.

| Quality | Particle Spacing | Substeps per Second | Contact Iterations | Settle Motion |
| --- | ---: | ---: | ---: | ---: |
| Preview | 110% | 110 | 3 | 0.25% |
| Normal | 100% | 120 | 4 | 0.15% |
| Final | 90% | 150 | 5 | 0.12% |

Open **Advanced** to adjust individual values. The selector shows **Custom**
when the values differ from all three presets. Choosing a preset resets all four.

- **Particle Spacing** scales the garment's **Particle Distance** for this run.
  At 20 mm, Preview uses 22 mm and Final uses 18 mm. A piece with its own
  distance keeps it. Changing quality leaves the pattern and visible cloth
  alone until the first step appears. If you stop or the solver cannot start
  before then, you keep the previous drape and its body record.
- **Substeps per Second** sets how many steps advance one second of cloth
  motion. More steps give the cloth less distance to travel at once.
  While [wind](wind-and-tacks.md#blow-a-skirt-sideways) blows, the solver
  divides those steps into 600 smaller steps per second at every quality.
  This takes more time and keeps the drape more consistent when you change
  particle spacing.
  Air drag on freely moving cloth matches the damping exported to
  Sansar v3 at every substep rate.
- **Contact Iterations** sets how many times each step solves the fabric and
  its contacts together. This also applies to each shorter wind step.
  Held bands and pulled surface stitches use special counts while sewing.
- **Settle Motion** sets how little the cloth must move over half a second.
  The percentage refers to the largest piece's diagonal. At least 95% of the
  moving points on each piece must be under that limit. Smaller values wait
  for more movement to die away.

When a garment has frozen cloth, the whole garment keeps its current spacing
so the seam points still match. Simulate also keeps the old spacing if new
triangles would cut across a fold in an otherwise clear drape. A warning
shows the spacing used. The other quality settings still apply. To start
fresh at the new spacing, unfreeze the pieces and reset their placement.
Changing spacing on a close fit can put points inside the body. If you see
a warning, inspect the area with **Check Garment** after settling.

During sewing and draping, **ms per step** shows the average time spent
stepping the cloth and reading its positions. Setup and the last hanging pass
are separate. Total time also depends on how many steps the cloth takes to
settle. **Simulate Animation** uses the current drape and its own timing.

### Running the simulation

Garments set to **Simulate Too** sew and drape together. **Keep Still** cloth
stays fixed. An open seam on fixed cloth can still stop the run, but it
does not delay gravity on already sewn cloth. If two **Frozen** edges would
have to move to join, align them or unfreeze a piece before trying again.
You can pull cloth, adjust
**Fit** or change pins while the seams close. Change **Gravity** or **Wind**
at any time. If you change either during
sewing, the latest setting applies when draping begins. **Floor** stops
cloth at world height 0 and takes effect at the next start.

With **Stop When Settled** on, once the seams close and the cloth rests, the
panel says **Letting the fabric hang**. Watch the folds and hem as the fabric
takes its final shape. Stiff cloth can flare out a little more. Pulling the
cloth or changing Fit, pins, fabric, Steam or Gravity resumes simulation.
Release a fabric slider to try the new fabric at the current Fit. Changing
fabric keeps Fit relative to the pattern at the start of this run.
Wind blowing on the cloth skips this last pass. Turn **Stop When Settled**
off to keep working after the cloth rests. In that case **Stop** checks
the final pose. Saving during simulation keeps the visible pose as an
unfinished drape, even if the cloth is resting.

If the last pass would open a seam, let cloth pass through a surface or
exceed the solver's memory limit, Simulate keeps the first resting shape.
If the panel says **Mesh too dense for the final pass**, increase Particle
Distance and simulate again to try the last pass with fewer points.

Click **Stop** or press **Esc** to keep the latest shape, even while the
fabric hangs. Click **Simulate** again to continue, even after saving and
reopening the file. A fold may shift or one stitch may open a little to
give the seam room to close. A stopped lining stays with its shell. If you
stop before the first step, the next run still starts from the same placement.
Undo restores the shape before that run.

The panel separates seams **waiting to join** from gaps **too wide to weld**.
**Gaps within finish limit** means each directly sewn pair is within **5 mm**
of its target distance for **Create Finished Mesh**. Internal seams keep their
intended gap. The sewing overlay also checks the distance across several
layers and sideways slip at internal seams.
Both the finish and sewing distances shrink for [very small garments](#very-small-garments).
**All seams are closed** means ordinary edges have joined. A gap even smaller
than **2 mm** can still be waiting for a safe join. Sewing onto an internal
line leaves room for cloth contact, with a target gap equal to the thickest
assigned fabric plus **1.5 mm** and a **2 mm** tolerance. Disabled seams,
unplaced pieces and the open part of a zipper do not count. Thin lines in
each seam's Pattern Editor color show only gaps over **2 mm**, the same
limit used by Check Garment. The result stays after Stop. Editing, moving,
rotating or scaling that shape clears the old feedback.

If sewing stops making progress for several seconds of simulated cloth time,
the panel names the pieces and says **Stopped closing at …**. For a small
gap it also gives the seam ID. Look for a fold or another layer across the
stitches. Move the pieces, pull the cloth by hand, or leave real space
between body parts such as an arm and the torso. Cloth cannot pass where they
touch. One blocked seam also keeps the others from locking together. The message
clears when sewing moves again. Pulling the cloth, changing **Gravity**,
adjusting **Fit**, steaming or editing pins starts a fresh wait.

After five seconds of cloth time, if every gap is within the **5 mm** welding
limit (less on very small garments), the solver tries to join the edges
directly. It checks that the move keeps the cloth clear of the body and
other layers. Gravity and wind stay off throughout the attempt.

If all remaining seams stop closing and the gaps are too wide or the join
is blocked, **Simulate** stops and keeps the current shape.
Its message identifies a seam by its piece
names and seam ID, and includes its pattern lengths if they differ by more
than 5%. An open seam with different lengths is named first. Check those
lengths or any intended gathering before trying again.
Progress is checked separately for each seam.
If a seam on another garment stops the run,
the **Garment** picker switches to that garment. Check its piece names and
seam ID in the message. **Check Current Cloth** checks that same garment.
It can also stop when the gaps are already within 2 mm but contact or a fold
prevents the solver from safely completing the final join. Small displayed
gaps alone do not certify that join. Move the pieces or pull the cloth, then
Simulate again. A stopped sewing run is not saved as settled.

Before marking the drape **Settled**, Simulate checks the moving cloth for
crossings. If rounding the mesh closes a tiny gap, Simulate tries to reopen
it just enough to keep the cloth on the same side. For a small crossing in
the simulation itself, it eases the fold apart and lets just that area settle
again. If the cloth still crosses, Simulate keeps the last pose for inspection
and names the garment, pieces and any seams the crossing touches. Use
**Show Crossing** to find the fold. If the picker switches garments,
the check still includes the garments from the failed run. This leaves
the new garment's **Other Garments** choices unchanged. Move the pieces
apart or adjust the fold direction, then simulate again.

While running, drag visible cloth with the left mouse button to hold and pull
it. Release to let go. **Esc** releases a hold; middle mouse releases it for
navigation. This is temporary. Press **P** while holding the cloth to leave a
[pin](#pins) there.

**Fit** changes the whole pattern's size gradually during simulation. Double-click
its number to type a percentage, or drag the slider. **100%** is the size at the
start of this run. Below it shrinks; above it grows. The range is **30–150%**.
Shrinking stops if cloth reaches the stretch limit of **20%**. Read
**The garment is tight at …** if it cannot reach the requested size.
While the size is changing, **Fit: at 97%, going to 104%**, for example, shows
both the reached size and your request. Wait for them to match before judging
the new fit, unless the tight message says shrinking has reached its limit.

When you stop, the reached size is saved into the pattern. Fit returns to 100%
for the next run. Frozen cloth stays fixed while running, but its pattern also
resizes when stopping. Fit is a global size change; use Edit Shape to change
only a neckline, armhole or other local fit.

You can save the Blender file while the cloth is moving. The file holds what
**Stop** would keep at that moment: the cloth as shown, the size Fit has reached
and any new pins. The simulation goes on. After reopening the file, Fit starts
at 100% of that size; type the rest of the change again if Fit had not finished.

Open **3D View > DesignBlender > Fit Map** to color any saved drape. Choose **Off**,
**Stretch**, **Along Grain**, **Across Grain** or **Distance to Body**.
Each map remembers one **Range**, initially **10%** for stretch or **20 mm**
for distance. The legend shows the units and the ends of that range; values
beyond it keep the end color. Point at visible cloth to read its value in the
legend. Viewport Overlays must be on.

**Stretch** shows the largest extension in any direction. **Along Grain** and
**Across Grain** follow each piece's grain. Blue means no extension or
compression; green through yellow means increasing extension. Folds and ease
are not colored as tightness. Measurements use the simulation's fabric rest
size saved with the drape, including the reached Fit size, and the document's
current grain, Shrinkage and Steam settings. Later pattern edits leave the saved
drape's rest coordinates in use until the cloth is rebuilt. Elastic pulls the cloth
with its own relaxed length; gathered fabric can remain neutral while its
stretched neighbors light up. Values are averaged by rest area within each
piece, keeping the two sides of a sewn join separate. These are fabric
extension measurements, not pressure readings.

**Distance to Body** measures to the currently chosen body's collision surface,
including any openings closed or sheets thickened for collision. Purple is
negative distance inside a closed surface, pale is zero, and orange is a
positive gap in millimeters. Open or inconsistently wound surfaces have an
unsigned gap: the legend says that the side is unknown. This works with
nonhuman shapes and separate body parts too.

Maps work after opening a file, Undo or Redo, and when chosen later, without
starting Simulate. Maps update during Simulate and remain on the stopped drape.
During Simulate, Distance says **Updating fit map…** only before its first
result. While a new measurement runs, its last colors follow the current cloth;
after Stop it catches up to the final shape. Gentle shading keeps folds visible;
cloth facing the view matches the legend. **Off** stops measurements. Changes to the cloth,
document or body refresh the measurements. Leave Edit Mode to see the map.
Maps change only the view, leaving the garment's materials and colors intact.

### Wear several garments together

Choose the garment you are working on in **Simulation > Garment**. **Other
Garments** lists the other 3D garments in this scene, from inside to outside.
Each keeps its own Empty, pattern, named sizes and fabrics.
Collision thickness and friction use the largest assigned values across the
outfit, as they do for mixed fabrics within one garment.

- **Ignore** leaves a garment out of this run.
- **Keep Still** makes its current drape an obstacle. Its mesh, pattern, fabrics
  and saved drape remain unchanged.
- **Simulate Too** sews and drapes it in the same run, using its own pins,
  held bands, elastic, pressure and fabrics. Stop saves each garment's drape;
  one Undo restores them all.

Visible garments whose bounds overlap or come within **25 mm** start as **Keep
Still**, under the active garment. Hidden garments are ignored. Choose **Under**
or **Over** to move a garment beside the active one; use the arrows to order
three or more garments. This order applies before each garment's piece layers.
The order is shared across the scene; participation choices belong to the active
garment. Choices are saved on the Empties, including through renaming and
save/reopen. A deleted garment is simply left out.

When one garment settles over another, Blender remembers the fit. On the
next **Simulate** or **Simulate Animation**, neighboring garments that
still fit together can stay in contact without opening a new gap. This
also works after **Stop**, after keeping a recording, with **Simulate Too**,
or after moving the outfit and body together. For three or more garments
to move on one layer, each must have settled over every garment below it
on that layer. Otherwise the outermost matching pair takes priority.
A pocket keeps its own layer.
Moving one garment separately or changing the body or its pose makes the
solver arrange the pair again. A garment with frozen pieces has to settle
with all its panels active before it can remember how it fits over another.

The solver tries to separate crossed starting layers. If a fold cannot be
untangled, the message names the garments: move them apart and try again.
The same controls work with any body, including non-human bodies, or no body.
You can pull any **Simulate Too** garment by hand, add or move its pins, and
see its seams and fit colors. Check Garment also checks crossings against the
chosen other garments. Live buttons and details follow their own cloth.
Steam changes only the frontmost garment you brush; it must be moving in this
run. Each garment keeps its own Steam when you brush another one.

**Fit resizes all Simulate Too garments together**, so the outfit keeps its
relative sizes while fitting. Each saves the reached change into its own
pattern and sizes on Stop. **Keep Still** garments never resize.

**Simulate Animation** writes a separate playback cache for each **Simulate
Too** garment, in that garment's own coordinates. For animation, **Keep Still**
follows that garment's existing playback as a moving obstacle. Animate a shirt
once, then keep it while trying different jackets. Its recording must be current
and cover the whole requested range; otherwise choose **Simulate Too** or animate
it first. A kept garment pushes the others but is never pushed back, so a tight
jacket does not squeeze the shirt below it; choose **Simulate Too** for that.
If a safe motion cannot be found, such as cloth caught between two recordings
that cross, the run stops, keeps every earlier recording and asks you to choose
**Simulate Too**.

Stop keeps the same completed frames for every moving garment. A failed run,
changed garment, Undo or file load leaves previous recordings untouched. New
recordings replace the outfit's playback together when the run finishes or you
press Stop. Each garment can then play, clear its animation, change size or use
a frame as its own drape without changing the others.

## Moving bodies

Animate the **Body** with Blender's usual tools: an armature, shape keys,
object keys or constraints. Animals, robots and bodies made of several shells
work the same way. First use **Simulate** to sew and drape the garment.

In **Simulation > Animation**, **Start Frame** and **End Frame** follow the
scene range until you edit either one. Both values then stay with the file.
Cancel the first edit with **Esc** to keep following the scene.
Click **Simulate Animation**. The current drape starts at Start Frame. Gravity and
Floor use the settings at the start of the run. Animation keeps the initial
welds. A pocket sewn to an internal line keeps the same clearance tolerance
as in the drape. If a moving seam is still open at startup, gravity and wind stay off
for the recording. Use **Simulate** to finish sewing first.
Progress shows the frame being
worked on and how many frames are kept. The view stays at the start pose while
recording, then shows the last completed frame. **Stop** or **Esc** keeps complete
frames and leaves the unfinished frame out. Blender stays available while
the cloth is calculated.

Play and scrub with Blender's timeline, or render the animation normally.
Stitches, zippers, buttons, piping, binding and hardware follow the cloth when
scrubbing and on every rendered frame. During **Play**, piping, binding and
hardware follow each frame; stitches, zippers and buttons hide to keep playback
responsive, then return on the current cloth when playback stops.

Fit Map measures the current cloth against the body's current pose. Each frame
gets new measurements. Distance runs in the background and shows **Updating fit
map…** until that frame's result is ready; colors from an earlier pose are hidden.
Turn Fit Map **Off** for the quickest playback.

Save the .blend file to keep it. Playback uses a standard Mesh Cache modifier
and a `.pc2` file in a folder beside the .blend. Keep that folder when moving
the project. Before the first Save, the cache is temporary; saving copies it
beside the .blend. **Save As** copies it beside the new file too.

**Clear Animation** shows the saved drape and its details again. Switching size,
changing cloth or seams, editing the mesh by hand and starting another drape
mark playback **out of date** and disable it.
Simulate the animation again after those changes, or after editing body motion.
Old cache files remain available for Undo; Clear does not delete them from disk.

Editing graphics or colors keeps playback. If you change the shape of a baked
detail, use **Follow Animation** again to update the finished mesh.

To move the garment to another pose, go to a completed animation frame and
click **Use Frame as Drape**. One Undo restores playback and the previous drape.
The chosen shape is ready for simulation, finishing or export. To continue an
animation there, set Start Frame to that frame and simulate a new range.
The pattern, graphics, trims and hardware remain with the chosen drape.
Simulate Animation uses each participating garment's current size. **Simulate
Too** garments move together; **Keep Still** follows its existing animation;
**Ignore** keeps its own drape or playback. To play the finished garment
with all its details, use [Follow Animation](#follow-animation).

Held bands and body pins follow the body surface. Space pins and frozen cloth
follow the garment's Empty when it is animated. Fastened buttons, elastic,
shrinkage and the size saved by Fit continue to work.

Keep the body's evaluated points and faces the same throughout the range.
A modifier that changes their number or order stops the run and leaves previous
recordings unchanged. Openings keep the same closing triangles throughout the run;
intersecting shells are not joined together for animation.

After a run, a warning names any garment left inside the body and gives the
number of affected frames and the largest point count in a frame. Use a smaller
particle distance for coarse cloth on fast limbs or a released pinch. Inspect
close layers too: at 10 mm, layers can briefly reverse order even without a
cloth crossing warning.

A smaller **Particle Distance (mm)** makes each frame take much longer. Try the
motion at 20 mm, which runs about 8 times faster than 10 mm, or block it out at
40 mm. Set 10 mm and click **Simulate** again only for the final run. A scene at
60 fps costs about the same per second of animation as one at 24 fps, because
each frame needs fewer steps.

Detailed parts can slow playback of the simulated cloth. On a 10,000-point
garment with one of each treatment, measured frame updates took the times
below on an Apple M4 Max with Blender 5.3.1. These include cloth evaluation
and updating the parts, before rendering the image. More treatments and
longer stitch runs cost more.

| Treatment | Scrub or render update | Play update |
| --- | ---: | ---: |
| Topstitching | 11.9 ms | Hidden until Stop |
| Zipper | 25.0 ms | Hidden until Stop |
| Button | 10.5 ms | Hidden until Stop |
| Piping | 13.6 ms | 6.5 ms |
| Buckle | 8.0 ms | 1.2 ms |
| All five together | 38.1 ms | 7.0 ms |

The full update takes most of a 24 fps frame budget before drawing the viewport.
The smaller Play update keeps the timeline more responsive. Fit Map adds about
10 ms per frame for a new snapshot and stretch; distance took another 7 ms in
the background against a simple body. Complex bodies can take longer.

Use smooth starts and stops. The tube tests now cover **3 m/s body travel**,
**4 m/s sway**, and **one turn per second** at 24 and 60 fps. Cloth moves with
the body before each solve; a loose hem can still lag and swing. For a first
character check, use **20 mm spacing**, around **1.5 m/s body travel** and
**2–3 m/s at hands and feet**, then inspect the completed range. Folds, close
layers and body shape still matter, especially at fine spacing. In the 40 mm
running test at 24 fps, the leg showed through the hem between cloth points
even though every point stayed outside the body. Inspect fast limbs from
several angles and try a smaller particle distance if you see clipping.

An arm pressed firmly into the body can leave cloth trapped after release.
The range reports inside points, cloth crossing warnings and limited movement;
inspect those frames before using the drape. The measured 45 cm jerk is a
stress test, not a useful animation key. Release pinches and use gradual keys
when preparing motion for a garment.

### Follow Animation

1. After **Simulate Animation**, open **Finished Mesh** and choose the faces,
   density, thickness and colorway. Leave the body you animated selected under
   **Simulation**.
2. Click **Follow Animation**. This creates or updates the finish for the
   recorded range and returns to your current frame. Allow time to process
   each pose. One Undo restores the previous finish and recording.
3. Play, scrub or render. **Show > Simulated** switches back to the cloth.
   **Finished** brings the moving finish back. All finished details stay
   visible during Play, including stitches, buttons and zippers.

The first recorded pose determines which seams close and where the quads go.
Check for **Partial finish** before rendering. The same points move through
every pose. The finish checks thickness and smoothing against the moving body,
then carries sculpting and the animated shape key mix with the cloth. Body
clearance has travel limits. Inspect tight folds and hand edits. If the
finish was attached to an avatar, the recording supplies its motion during
playback.

**Update Finished Mesh** can change just the colorway without baking again.
After changing the finish geometry, density, thickness, shape keys or modifier
animation, click **Follow Animation** again. After changing the pattern, drape
or body motion, simulate again first. **Use Frame as Drape** keeps a single pose.

**Check Garment** uses the current recorded pose. To check for crossings
between garments, show each one and choose **Keep Still** or **Simulate Too**
under **Other Garments**. Both views use the recorded cloth for this check.

Save the file and keep its cache folder with it. Blender reads one PC2 file
for the finish before subdivision and thickness, plus one for each detail
mesh. Each costs 12 bytes per vertex per frame plus a small header. Dense
stitching can take more space than the garment. If a file for the finish
or a detail goes missing, click **Follow Animation** to rebuild it. If the
cloth recording itself is missing or damaged, restore its original file
or simulate again first. **Clear Animation** removes playback for both
surfaces and leaves the files on disk for Undo.

To export the motion, show **Finished** and set the scene range to the
recorded frames. Use Blender's **File > Export** with **Alembic** (apply
subdivision) or **USD** (enable animation and use tessellated meshes).
Export evaluated geometry with instancing and custom properties off. For
USD, turn off armature and shape key export. Leave **Selected Objects Only**
off so locked details go with the surface. Hide unrelated objects from
renders. Match the scene frame rate when reading the result back.
**Sansar Export** still writes the saved simulated drape.

## Steam small areas

Open **3D View > DesignBlender > Steam** and choose **Steam**, or choose it in
the 3D toolbar. Drag on the front of the cloth to shrink a small area. Hold
**Ctrl** to stretch it, or **Shift** to smooth its Steam back toward none.
Try short strokes around a flared hem, a loose neckline, collar or sleeve cap.
The brush follows the cloth across sewn edges and leaves nearby layers alone.
Make frozen cloth **Active** before steaming it.

With several garments in **Simulate**, brush the frontmost cloth under the
pointer, even if another garment is active. Only the garment you brush changes.
A nearer garment blocks the ones behind it. Cloth set to **Keep Still** cannot
be steamed during that run; choose **Simulate Too** before starting if you want
to steam it. Each garment keeps its own Steam and its own Fit Map colors.

**Radius** is the reach along the cloth. Zero chooses a radius from the garment
size; the panel shows that automatic radius. **Strength (%)** controls each
brush dab. **Limit (%)** caps the result: shrinkage stops at 40% and stretching
at −20%, or at your smaller Limit. Use a finer particle distance if a small
brush looks uneven on coarse triangles.

During **Simulate**, the cloth responds gradually as you brush. On a stopped
drape the stroke is saved immediately, and the cloth responds at the next
**Simulate**. Choose **Fit Map > Steam** to see the saved areas: positive values
shrink and negative values stretch. Fit Map's stretch measurements use the
steamed rest size, including Shrinkage and Fit.

Adding or removing a line, dart, point or seam leaves the stopped cloth on the
old pattern. **Simulate** once before steaming it. Until then the Steam panel
says **Simulate the edited pattern before steaming it**, and so does the status
bar while you hold the Steam tool. Moving points or bending edges can keep using
the old cloth if its triangles remain valid. A larger move can invalidate that
mapping even with a valid outline; the same warning then asks for **Simulate**.

One **Undo** removes one stroke. Undo during Simulate also stops the simulation.
**Clear Selected** clears the pieces selected in the Pattern Editor; **Clear All**
clears the active garment, including when several garments are running.
Clear can be undone. Save the .blend file to keep Steam with
the pieces. Copies, cuts, joins, mirror pairs, symmetry, starters and named
sizes retain it; sizes share one field in the base size's frame. Animation uses
the saved Steam, and Sansar export includes its changed cloth rest size.

## Pins

To fit a skirt, place it around the body with **G/R/S**. In the Pattern
Editor, choose **Edit Shape** and Shift-click the front and back waist edges.
Open **Pins** in the editor header, choose **On Body** and click
**Pin Selected Edges**.
Start **Simulate**, then reduce **Fit**. The entire waist stays supported.
For a cape, select its neck edge the same way.

Choose **In Place** to keep the cloth where it starts (**S**, red) or
**On Body** to follow the nearest body surface (**B**, blue). Each point
of a pinned edge, line or area finds its own place on the body at the start
and follows it during animation. Place the cloth close to the intended
surface first. Without a Body, both choices hold in place.

Use **3D View > DesignBlender > Pins** for the following controls. The
**New Pins** setting also applies to the Pattern Editor.

| To do this | Steps |
| --- | --- |
| Pin an area | With simulation stopped, choose **Box** or **Lasso** and drag around visible cloth points. You can select either side of a Finished Mesh. **X-Ray** includes points behind other surfaces. **Esc** cancels. Each affected piece gets one pin. |
| Pin a spot | Point at the cloth and press **P**, or choose **Spot** and click. Set **Radius (mm)** for the selected spot. During simulation, drag the cloth and press **P** before releasing. |
| Move a spot | Drag its round mark. During simulation the cloth follows. **Esc** puts it back. When stopped, the cloth moves at the next **Simulate**. |
| Change a pin | Choose it from the pin menu, or click its mark with the normal selection tool. The selected mark is yellow. Switch between **In Place** and **On Body**, or click **Enabled** to turn it off. The menu also lists disabled pins so you can turn them back on. |
| Remove pins | **Alt-click** a mark or use the trash icon. **Clear All** removes every pin on this garment, including disabled ones. |

During simulation, press **Esc** while dragging **Radius** to restore the
spot's original grip. The cloth keeps moving as it settles back.

For a whole internal line, click the line with **Select Piece** in the
Pattern Editor and use **Pins > Pin Selected Lines** in the header. You can
also use **Select on Cloth** and the **Selection** tab in 3D. Pinning the
same edge or line again updates its hold and enables it. Splitting a pinned
edge pins both halves. A dart keeps both sections pinned and leaves the dart
legs free. Deleting an edge or line removes its pin.

**Join Pieces** keeps a corner where a pinned edge ends. If the seam itself
is pinned, turn on **Keep join line**. If the pinned edge would cover only
part of a new edge, match the splits on both sides before joining.
For a box or lasso pin, Join Pieces keeps the corners at the ends of the
join so the area follows its original panel in each size. Turn on **Keep
join line** if you need to change the curve between those corners in another
size.

Area outlines follow the flat pattern through Fit, grading and bends. Changing
the mesh spacing samples the area again. Cutting through a pinned area gives
each piece its own pin for the part it keeps. Cutting out an unpinned hole
leaves that piece free. To change an area's outline, remove the pin and draw
it again.

Pins are saved with the garment. Pins added or moved while simulating are saved
when you stop or save the Blender file, and one Undo removes them with that
drape. Frozen cloth ignores pins. A pin cannot pull cloth through the body.
Sansar export includes enabled pins on active cloth. Pins in space and
pins on the body keep their respective types of support.

## Fabric and graphics

With a piece selected, use **Selected Item > Fabric**, or leave **Default (…)**
so it follows the garment's default. In the **Fabric** tab, click the fabric to edit. The copy icon is
**Duplicate Fabric**. The trash icon is **Delete Fabric**. **Make Default**
assigns it to pieces without their own fabric. You cannot delete the default;
make another fabric default first. Deleted fabric assignments return to the default.

**Fabric Library** has 30 built-in fabrics and any you save. Click the large
picture to see them all, then click one. To narrow the pictures, choose a group
or type part of a name in **Search**. New pictures show a 30 cm circle of
cloth settled over an 18 cm plate. Compare how far the hem stands out,
the folds and the shine. A moving garment can look different. To refresh
an older picture in **My Fabrics**, save that fabric again. If the picture
fails, Blender warns you and saves the fabric. It keeps the old picture
when the physical values and color match. That picture may show an older
texture or finish.

| Fabric Library button | Meaning |
| --- | --- |
| **Add** | Add the pictured fabric to the garment. |
| **Replace** | Turn the fabric you chose in the Fabric panel into the pictured one. Its name and pieces stay. A built-in fabric also keeps the **Fabric Print** you chose; a saved fabric brings its own. |
| **Save '…'** | Save the chosen fabric to **My Fabrics**, with its values, color, images and material, for use in any file. Making the picture takes a few seconds. To update a saved fabric, use its name and turn on **Replace Saved Fabric**. |
| Pencil and trash icons | Rename or delete the pictured fabric of yours. Garments that already use it do not change. |

Color, texture and material change only in the colorway you are editing;
choose **Use in All Colorways** to copy them. How the cloth behaves is the same
in every colorway. A saved fabric holds its own copy of each image, so you can
move or delete the image file. If an image was already missing, the fabric still
loads and says so. For open lace or mesh, add an **Opacity** image.

Saving includes unsaved texture paint and every UDIM tile. The original image
and its files stay as they were. Rename and Delete keep the fabric named in
their dialog, even if another window changes the library selection.

| Fabric control | Meaning |
| --- | --- |
| **Name**, **Color**, **Roughness** | Name, tint and surface shine. Use Material Preview to inspect the look. |
| **Metallic** | Tints the reflections with the fabric's color. Use 0 for most cloth, about 0.5 for satin and 1 for foil. Adding **Silk Satin**, or choosing it with **Replace**, sets 0.5. It covers both sides, including with **Different Back**. The slider is off while other nodes drive Metallic in the Shader Editor. |
| **Fabric Print** | Choose a loaded image, use the folder to open one, or X to clear it. Color multiplies the image; white leaves it unchanged. |
| **Texture Width (mm)** | Physical width of one repeat, shared by all images on both sides. |
| **Density (kg/m²)** | Weight per area. |
| **Warp Stretch (N/m)**, **Weft Stretch (N/m)** | Resistance to stretching along and across the grain. Higher values stretch less. Warp means lengthwise threads; weft means crosswise threads. |
| **Shear (N/m)** | Resistance to the threads skewing diagonally. |
| **Warp Bend (µN·m)**, **Weft Bend (µN·m)** | Resistance to bending along and across the grain. Increase **Warp Bend** to make the lengthwise threads harder to bend. Turn **Grain** on a piece to cut it on the bias. |
| **Buckling** | How readily a tight bend forms a sharp crease. Use 0 for round folds like jersey or silk. Move toward 1 for crisp folds like denim or taffeta. |
| **Friction**, **Thickness (mm)** | Sliding resistance and physical cloth thickness. Used pieces share the highest friction and thickness in the garment for contact. |

Older files open with both bend values set to their old average and buckling at
zero. The **Sleeveless Top** uses equal bend values and round folds for
layering. The straight **Shirt** also starts with round folds to help the
side seams close in Preview. The shaped shirt uses directional bending.
The **Skirt** uses **Linen** to hold its flare. To try different warp and
weft bends on either top, apply **Cotton Poplin**. Buckling acts
while the cloth bends. To keep a fold in a particular place, draw a fold line.

Density, stretch, shear, bending, buckling, friction and thickness are in the closed
**Fabric behavior** section in both the Pattern Editor's **Fabric** tab and
the 3D View's **Selection > Fabric** panel. The print and its width stay above it. Artwork
and thread controls are in the **Details** tab; the selected graphic's fields
come before its closed **Artwork on …** list.

### Scanned fabrics and linings

Choose a fabric and colorway. Open **Surface Images and Back** under **Fabric**.
Choose an image already in Blender or use the folder to open a file. The **X**
clears just that image. You can use any of the three maps without a color print.

| Image | Use |
| --- | --- |
| **Normal** | Raise the weave in the light. Use a tangent-space map with green up (OpenGL). Lower **Normal Strength** for a softer effect. |
| **Roughness** | Black is shiny and white is matte. Lower **Roughness Strength** to blend with the fabric's plain **Roughness** setting. The plain setting appears below full strength. |
| **Opacity** | Black opens holes and white keeps cloth. Gray is partly transparent. Lower **Opacity Strength** to fill in the holes. |

The three maps use **Non-Color**. Use grayscale images for roughness and
opacity. Blender reads their red channel. A print's own alpha does not cut holes.
These controls change the appearance only. The solver still sees continuous cloth.

Turn on **Different Back** for a lining, a brushed inside or a contrasting cuff.
Choose **Back Color**, **Back Print**, roughness and any maps for the inside.
Turning it off keeps your choices for later. The inside follows folds, and a
thick cut edge blends between the faces. A lining with its own pattern and
movement still needs a separate piece.

Use images of the same repeat. **Fabric Print** sets its proportions. With no
print, the first available image sets them, starting with the front maps.
**Print X**, **Print Y**, **Print Angle** and **Place Print** move all the maps
together. The flat pattern shows the front color and print.

Use **Material Preview** or render to check the weave, shine, transparency and
inside. For a quick check of lace on the 3D cloth, click **Preview Cutouts in
Solid** under **Opacity**. It switches this window's 3D views to Solid with
Texture color. Leave one UV map slot free on the cloth and finished mesh for
the preview. The swatch clips holes at half opacity and shows the front on
both sides. Placement follows the piece. Click the button again after changing
the tint, print, mask or **Opacity Strength**.

In **Texture Paint**, check the image slot before painting. If the Solid swatch
was active, painting starts on the front print, or on the opacity image when
there is no print. Choose the map you want to edit. Refresh the preview after
painting or reloading. Edits to the Solid swatch itself do not change the
fabric. If you painted that swatch, you can still find the edited image in the
Image Editor after refreshing.

Save or pack painted and generated images in the Image Editor. When you use
one as both a print and a map, the map gets a separate packed copy of the
current pixels. Further edits to the print do not change that copy.
Use **File > External Data > Pack Resources** to include linked files in the
Blender file. To repair a missing link, use the folder beside the image or **File >
External Data > Find Missing Files**. **My Fabrics** saves both sides and packs
the images in the companion material file. Keep it beside the fabric JSON when
sharing.

Built-in fabrics are starting points, not measured samples;
[their sources](../fabrics.md) are listed. Simulate again after changing
physical settings. A custom Blender material can replace the generated material,
but some appearance controls then become unavailable. Check export warnings for
unsupported material effects. Pack or keep source images available with the file.

### Place a print and match a seam

1. Choose a **Fabric Print** and set **Texture Width (mm)** for one repeat.
   For a plaid shirt, use the same fabric on both fronts.
2. Select one whole piece. In **Pattern > Selected Item**, click **Place Print**.
   Drag the print to move it. **Shift-drag** around the center of the piece to
   turn it. Hold **Ctrl** while turning for 15° steps. Release to keep the change
   in one undo step, or press **Esc** to cancel.
3. For precise placement, set **Print X** and **Print Y** in the garment's unit.
   These move the repeat origin along the piece's own axes. **Print Angle** turns
   the image counterclockwise about that origin, measured from the grain.
   **Reset** zeros all three fields. Changing the print leaves the grain, stretch,
   drape and logos alone.
4. Use **Select Seam**, click the seam, then choose **Match at Seam** in
   **Selected Item**. Choose the side to move. Check the names of the moving
   and fixed pieces before confirming. Only the named print moves, even on a
   linked pair.
5. **Middle** lines up the repeats halfway along each sewing line. Choose
   **Start** (the end nearer the small tick) or **End** to prioritize a hem or
   neckline. The print turns to follow the sewing direction at that point.
   Equal straight edges match along their length. Curves and ease can shift
   stripes farther away because the image keeps its repeat size. Check the
   result in **Material Preview**.

Matching is a one-time adjustment. Repeat it after changing the seam or size
if needed. A copy or a cut keeps its print. **Join Pieces** keeps the first
side's placement and warns if a placed print would change on the other side.
A mirrored copy reflects the origin
and angle and keeps lettering readable. All sizes and colorways share the
placement, so check each look when using different repeats. Paper patterns and
cutting layouts omit the repeating image and its placement. Allow extra cloth for matching.

### Graphics and logos

A graphic is a placed image, such as a logo, rather than a repeating fabric
print. Rename a selected graphic in **Pattern > Selected Item**.
You can add, change or remove artwork, adjust a print and change colors while
sewing. The look updates immediately in Material Preview. Changes to the cut,
seams or fabric behavior still stop the run.
Select a piece and use **Details > Graphics / Logos > Add Graphic** to open an
image. The image list and plus button add one already loaded. Select it with the **Graphics**
tool or its panel row. Adding an image or choosing its row activates **Graphics**.
Its manipulation handles appear only under that tool. Drag to move; corner
handles resize. **Shift** frees the proportions; **Ctrl** resizes around the center or snaps rotation to 15° steps.
**G/R/S** move, rotate and scale; **Shift D** duplicates; **Delete** removes.

The panel has **Name**, **Image**, **X**, **Y**, **Width**, **Height** (in
**Garment > Unit**), **Rotation (°)** and **Keep Proportions**, plus order buttons.
The up and down arrows change the stacking order; the copy and trash icons
duplicate and delete the selected graphic. Coordinates are local to the piece.
Drag onto another piece to transfer it.
Graphics are clipped to the cloth. The panel warns when only some images can
show in 3D: the limit is 40 distinct images per fabric material. It also warns
when a custom material has no Fabric Surface node. Keep originals
available for baking.

In a Solid or Wireframe paired 3D view, the graphic panel and fabric print
controls offer **Preview Materials** and **Frame Garment**. Preview is opt-in;
adding artwork keeps your current shading. Frame Garment fits the working
cloth or displayed finished mesh in the paired 3D views and preserves your
selection and selection locks. Each view uses its visible garment, including
in Local View. The framing action remains available after previewing materials.

## Topstitching

Topstitching is visible thread sewn on the face of cloth. Select outline edges,
internal lines or a seam. Open **Details > Topstitching** and click **Add
Topstitching**. A seam gets thread on both sides. Use **Select Topstitching**
to click a row and edit it. **Delete Topstitching** or **Delete** removes it.

Set **Name**, **Offset (mm)**, **Rows**, **Spacing (mm)**, **Stitch Length (mm)**,
**Gap (mm)**, **Thickness (mm)** and **Color**. The material field lets you use
another thread material. Outline offsets go inward. Internal-line offsets go
left of its direction when positive, right when negative. Additional rows
continue on the same side. Rows range from 1 to 16 and stop at boundaries and holes.

Thread follows the draped and finished surfaces and hides during simulation.
Sizing the garment scales offset and row spacing but keeps thread dimensions.
Sansar export bakes its flat color over the other artwork; Texture Size controls
the available detail. It does not export separate thread geometry.

## Seam puckering

Select a seam, outline edges or internal lines in the Pattern Editor. Open
**Details > Seam Puckering** and turn on **Puckering**. Use **Material Preview**
or **Rendered** to see the small folds in the cloth. Release a slider to
update the surface. **Esc** cancels the drag.

* **Width (mm)** sets how far the folds reach on each side of the sewing.
* **Strength** controls how deeply the sewing appears to pinch the cloth.
* **Density / 10 cm** sets the average number of folds along 10 cm of sewing.
* **Variation** changes the spacing, direction and depth from fold to fold.

For a shirt placket, start with 14 mm, strength 0.4 and 11 folds per 10 cm.
For denim, try 22 mm, strength 0.6 and 7 folds per 10 cm. Add topstitching
separately for visible thread. Select a whole seam to match the folds across
both pieces, including eased or reversed sewing. Seam settings take priority
over edge settings along the sewn part. Turning off the seam restores the
edge settings until you turn it back on. Turn off **Puckering** on the seam
to remove its settings. Folds stop at vents and holes. **Join Pieces** keeps
changes along the hem. With **Keep join line**, the seam takes priority,
then the edge of the piece you keep, then the other edge.

Puckering starts off and is shared across sizes and colorways. It combines
with the fabric normal map on simulated cloth and the finished mesh. It
leaves the simulation, mesh and outline unchanged. **Make Game Asset** and
Sansar export bake the folds into the normal map.

Blender and **Make Game Asset** need a **Fabric Surface** material. Fabric
images and artwork get the first slots in the 40-image limit. The remaining
slots hold maps shared by several pieces. The panel warns if they do not fit.
If Blender offers **Seam Puckering** in Texture Paint, paint the fabric image
instead. Editing a generated map keeps the painted image in the file, but the
next refresh uses a fresh map for the folds.

If the panel says the folds are too fine, increase **Width** or reduce
**Density**. If the folds show in Blender but disappear at export, try a
larger **Texture Size**.

## Piping and binding

Piping is a round cord on the front of an edge or seam. Binding is a thick
fabric strip folded over an open edge, covering both faces. These are decorative
mesh parts: they follow the cloth and do not change the simulation.

Select edges or a seam in the Pattern Editor. Open **Trim > Piping and
Binding**. Set **Width (mm)** before adding a trim to a small edge, then click
**Add Piping** or **Add Binding**. Binding refuses sewn
spans; remove it before sewing that part of the edge. A seam gets one cord.
Piping already on both sides of a newly sewn seam is drawn once, using the
first trim's settings. Connected edges continue through corners and sewn joins. A closed neckline or
hem has no end caps; open runs have closed ends.

Use **Select Piping and Binding** to click a trim. Set **Name**, **Diameter
(mm)** for piping or **Coverage (mm)** for binding, **Color**, and **Fabric**.
Coverage is the width on each face. **Piece Fabric** uses each piece's fabric
and the chosen trim color. Other choices use a fabric from this garment.
For a single edge, **Start (%)** and **End (%)** limit the trim to part of it;
reversed fractions walk it backward. Sliders update live and undo as one edit.
The pattern shows the physical width. **Delete** removes selected trims.
If a curve or corner has too little room, choose a smaller width or thinner
binding fabric. The panel reports it; a trim that no longer fits after an
edge edit is kept in the document and hidden until it fits again.

Trims follow the cloth front in any pose, including mirrored pieces and
horizontal collars. They remain visible during simulation. The finished view
uses its evaluated thickness and both faces, including finish clearance against
the saved body. Smooth pattern edges use smooth curves through the cloth's edge
points. Binding's inner lips follow the cloth too. Square binding corners keep
their shape under subdivision and have a diagonal mitre; prints meet at that
fold. Very sharp binding turns round off to avoid long spikes.
Fabric images repeat along the trim in meters, with their
fabric repeat size. A continuous run keeps its texture phase across pieces.

Both triangle and quad finishes carry trims. **Attach to Avatar** also gives
the trim mesh the cloth's bone weights and an Armature modifier. Include that
mesh when exporting or rendering a posed garment. Saved starters keep trims,
including their spans and fabric choices, when loaded or added to a garment.

The separate **Piping and Binding** mesh has its own material slots and can be
selected in 3D. Include it with the finished cloth when using Blender's GLB or
FBX exporter. Sansar's cloth export bakes the trim color, relief and the fabric's
roughness and metallic onto the cloth. Piping on a sewn edge spans both panels. On a zipper,
it covers both panels only as far as the last closed stitch. A free edge clips the trim
at the cut line. DXF and SVG keep the pattern outlines and omit trims;
save the garment or Blender file to keep them. Garment schema 14 stores trims, sizes and colorways;
older documents load with one Base colorway, and with no trims when saved before schema 12.

## Zippers

Select a seam, then click **Selected Item > Add Zipper**. **Closed** runs from 0 (open)
to 1 (closed), starting at the seam's start. **Flip** starts from the other end.
When both sides change pieces at nearly the same place, the mesh pairs the
two joins together. See [Sew a skirt zipper through the waistband](skirt-zipper.md).
Set **Width (mm)** and **Color**, or replace the zipper's material.
To replace it, select the separate zipper object in the Outliner and use
Blender's Material Properties.

Simulate again after changing Closed. Only the zipped part is sewn. The closure
ends at the nearest cloth point, so smaller particle spacing gives finer control.
At a join between pieces, the slider stays on the last sewn pair of points.
Teeth and pull follow the drape and finished mesh and hide during simulation.
**Remove Zipper** returns it to a plain seam. Remove it before Join Pieces.
Sansar export omits the teeth and pull.

## Buttons and buttonholes

A buttonhole is the stitched opening a button passes through. Choose **Add
Button** or **Add Buttonhole** in the toolbar or **Buttons and Buttonholes**
panel. Click inside cloth. **Select Buttons** selects with click, Shift-click
or a box. Drag or **G** moves; **R** turns a buttonhole; **Shift D** duplicates;
**Delete Selected** or **Delete** removes. **Esc** cancels a placement or move.

**Mirror Sewing** does not control buttons or buttonholes. For one row,
select the piece and open **Pattern > Mirror** before placing the first part.
On a linked pair, turn off **Mirror Shape**. On a single symmetric piece,
turn off **Edit Symmetrically** for an off-center row. A click on the center
line already places just one part. Both switches also affect future shape edits.

The panel edits **X (mm)**, **Y (mm)**, **Diameter (mm)** for buttons,
**Length (mm)** and **Rotation (°)** for buttonholes, and **Color**. Select at
least three on one piece for **Space Evenly**.

Select buttons and holes, then **Fasten**. Pairing follows piece order, then
bottom to top within each piece. Read the message for parts left unpaired.
**Unfasten** removes the pairing. A fastened button displays on its hole when
they are within 3 cm, less for [very small garments](#very-small-garments).
Farther away it displays on its own piece. **Follow Animation** keeps the
first frame's choice. During simulation,
a fastened button pulls its spot of cloth to its buttonhole and holds it there.
Unfasten it to let the front open. Place the two pieces close together before
simulating, with the buttonhole side on the outside.

Parts retain their physical size when the garment resizes. Parts that leave a
piece during shape editing are removed. Deleting or turning a piece Off
unfastens its buttons. Parts of one color share a material. Select the separate
parts object in the Outliner to replace it in Material Properties.
[Sansar export](#sansar-export) stitches each fastened pair at the nearest
cloth points. A fastened button takes its position and rotation from the hole
on the receiving piece. An open button stays at its mark. Select one or more
buttons in the Pattern Editor and use **Sansar · Export as** in **Buttons and
Buttonholes** to choose how they look in the GLB.

## Hardware

Hardware is any mesh you modeled: a buckle, badge, stud, D-ring or charm.
Piping and binding remain **Trims**. Hardware stays rigid and can weigh the
cloth down. It has no separate collision shape.

In the Pattern Editor, select the **Hardware** tool to show its panel. In 3D,
open **Hardware** in the DesignBlender sidebar. Choose the source **Mesh**, then **Place on Cloth**
and click the garment in the 3D view or a piece in the Pattern Editor. The
source object's local XY plane is its mounting face; local +Z points away
from the cloth. Its origin is the fastening point. Its object scale is kept;
its location and object rotation are not copied. Modifiers enabled for rendering
are included, using the render subdivision level. Orient the mesh
in Edit Mode when choosing a different mounting face. The original object is
left untouched.

Use **Select Hardware** in the Pattern Editor, or **Select / Move** in 3D.
Drag to move, Shift drag to turn, or Ctrl drag to scale. **Rotate** and **Scale**
also start mouse tools: press away from the fastening point and drag around
it or toward it. The panel has precise X, Y, Rotation and Lift fields, Larger
and Smaller buttons, **Flip Side**, **Duplicate**, and **Delete**. Lift is the
gap from the selected cloth face. Esc cancels a drag. Undo and redo include
placement, edits, rows and deletion. A small turned square marks each anchor
in the Pattern Editor.
Clicking the visible inside of the garment places hardware on that side.
**Duplicate** places the copy about one part width away, finding room on the
cloth if an edge, hole or another part blocks that position.

Set **Weight (g)** to the weight of one part in grams. At zero you can turn,
resize, flip or replace the part while sewing and keep cloth playback.
Moving the fastening still changes the cloth. Copies, rows and mirror images
keep the weight. Simulation spreads the load under
the part's projected mesh footprint, keeping its center at the fastening;
a small or missing mesh loads at least the triangle holding the fastening.
Weight changes inertia and gravity without stiffening the fabric. Very heavy
parts on light cloth are limited for stability: a warning gives the weight
actually used for that piece. Lighter parts or a wider fastening footprint
allow more weight. The entered weights remain saved. Overlapping parts on
one piece are reduced together, keeping their relative weights and centers.
Restart simulation after editing the source mesh to refresh the weight
footprint.

Set **Copies** and **Offset**, then choose **Row Between Two Picks** and click
two positions on the hardware's piece. The new copies include both picked
positions. For **Row Along Selected Edge / Line**, first select one outline
edge or internal line, then select the hardware in its panel list. Offset is
to the left as you walk the path. Open paths leave half a spacing at each end;
closed paths go around once. The original hardware stays in place. A row that
would put an anchor outside the cloth or in a hole is refused as a whole.

Without rendered modifiers, each copy shares the source mesh datablock,
including its materials, UVs and custom normals. Mesh edits appear on every copy.
With rendered modifiers, hardware uses a mesh snapshot that keeps those details.
Placing the unchanged source again reuses that snapshot. After editing such a
source, choose **Use Mesh for Selected** to update the selected part.
Refreshing the same modified source keeps its **Light Mesh** and **Triangle Target**.
If you turn off all rendered modifiers, the part shares the live mesh's
settings again. Blender warns if they differ.
Sources can be used while in Edit Mode. Renaming the source is safe;
deleting its object keeps the mesh used by the garment. If the mesh datablock
itself is deleted, a message names the missing hardware and it is skipped.
Choose a replacement Mesh and **Use Mesh for Selected** to restore it. Save
the .blend file to keep the mesh links. A saved JSON starter keeps the anchors
but does not package mesh assets; choose their meshes again after loading it.

Hardware follows the displayed cloth during simulation and the finished
Triangles or Quads mesh, including density and thickness. Each fastening uses
a surface point and a frame in the piece's flat directions; the mesh never
bends with the cloth. On an attached armature, four frame points share one
blended bone weight set. Only the frame's rotation and position are used, so
the hardware keeps its size without shearing. Animation frames and renders
update it too.

Pattern shape edits carry the anchor. Resizing a piece keeps the modeled
hardware size; resizing the whole garment scales its hardware and lift too.
Named garment sizes keep separate fastening positions and the same modeled
part size. Moving a part changes its position in the selected size; mesh,
rotation, scale, side, lift and weight changes apply to every size. Resizing
cloth or hardware keeps the weight in grams; change it explicitly when needed.
Mirror pairs and symmetry reflect the mesh and its placement. Cuts transfer
each anchor to its remaining cloth; joins keep it. Cutting a hole under an
anchor removes it and reports its ID. Printed PDF patterns mark each fastening
with a small cross and its name, including on-fold patterns. DXF and SVG omit
hardware. In **Hardware**, select an item and use **Sansar · Export as**
to choose a rigid mesh or a baked image for [Sansar export](#sansar-export).

## Seam allowance

Seam allowance is extra cloth outside the line you sew along, used when cutting real
fabric. In **Pattern > Seam Allowance**, select whole pieces and set
**Pieces (…)**, in the garment's Unit. The dashed boundary is the cutting line.
Select outline edges to set **Edges (…)**. Zero explicitly gives that edge no
allowance, useful on a fold. The arrow **Use Piece Allowance** removes the override.

The panel reports an edge when its allowance will not fit the shape. Reduce
that allowance or simplify the corner. A narrow dart may have a straight
cutting line across its opening. Allowance keeps its physical width on resizing.
It affects cutting patterns only, not draping, Finished Mesh or Sansar export.

## Elastic, shrinkage and interfacing

In the Pattern Editor's **Cloth** sidebar tab, select sewing edges or internal
lines and turn on **Elastic**. Purple dashes mark the elastic. **Relaxed Length
(%)** is a percentage of the pattern length, initially 80%. **Strength (N)** is
the pull when stretched to that pattern length, initially 5 N. Change either
field or turn Elastic off to remove it. Elastic only pulls along its line;
it can gather a waistband or tighten a cuff around the chosen body's shape.
Both sides of a sewn elastic edge pull. Frozen pieces supply no elastic pull.

Select whole pieces for **Warp Shrinkage (%)** and **Weft Shrinkage (%)**.
Positive values shorten the cloth along or across its grain; negative values
stretch it. The drawn outline stays the same. Sewn points still match, so a
shrunk piece gathers its neighbor. These settings work together with Fit.

Turn on **Interfacing** to stiffen selected pieces using their current fabric.
**Stretch Stiffness** and **Bending Stiffness** are multipliers, initially 2 and
10. Mirror-linked pieces follow these edits. Copies and cuts keep treatments;
joining different treatments keeps the first piece's settings with a message.

Sansar export keeps the drape and the shrunk pattern dimensions. It includes
the effect of interfacing in the fabric's stretch and bending values. Elastic
keeps its strength and relaxed length down to 50%. Shorter lengths export at
50% with a warning.

## Layers and pressure

Select pieces in the Pattern Editor's **Cloth** sidebar tab. **Layer** starts
at 0. Give a jacket a higher number than its shirt, or a pocket a higher number
than its panel, then **Simulate**. This also works when the first garment is
already draped: freeze it to keep its shape while the second garment settles.
Higher layers recover toward the outside; ordinary cloth contact keeps the
order after that. Equal numbers use ordinary cloth contact throughout.

Near the body, outside means away from its nearest surface, in any pose.
Beyond 25 cm from the body, the lower piece's front sets the outside.
This distance shrinks for [very small garments](#very-small-garments).
Recovery never overrides body or cloth checks. If the starting shape cannot
be separated, spread the pieces apart and simulate again.

**Pressure (Pa)** inflates toward the cloth's front. Use negative values to
push toward its back. Pressure turns with the cloth and acts over its current
area; sew panels around their edges to make a cushion or puffer chamber.
Pins, held bands and Fit still work. Frozen pieces ignore pressure. Values
outside −100,000 to 100,000 Pa are refused. Ordinary duplicates, cuts and
mirror-linked edits keep both settings. Joining different settings keeps the first piece's
values with a message. Sansar export includes each piece's layer and pressure.

### Sew a lining or a padded panel

Place the pieces in 3D and stop simulation. Select the front and back of a
sleeveless top, then choose **Cloth > Elastic and Piece Treatments > Add Layer
Inside**. The lining starts just inside the cloth, one layer lower. **Add Layer
Outside** puts a shell one layer higher. The new pieces are selected below the
pattern so you can change their fabric.

By default the two layers join along every free part of the outline, including
the neck, armholes and hem. To leave the hem open, use **Edit Shape** to select
just the neck and armhole edges on both pieces instead. Already sewn or bound
sections stay reserved. Each piece without selected edges uses its full free
outline. **Mirror Sewing** also joins the matching free edge on mirrored cloth.

For a third layer, select a free edge on the layer nearest the new one.
With matching outlines you can also select that edge on the original.
The new seam always goes to the neighboring layer. If you see **Layer not
added**, read the reason just below the two **Add Layer** buttons. If there
is no room, move the named piece away from the body or open tight folds
and try again before draping.
Give each layer a different number before adding another.
You can move vertices by hand. Add the layer before changing the mesh's faces
or vertex count. Select folded layers together when using **Reset**.

The copy keeps the fabric and its repeating print, darts, internal lines,
folds, pleats and seams entirely within the selection. Include a pocket to
copy its sewing. Seams to other pieces stay on the originals, as do zippers
(the opening stays open), buttons, buttonholes, hardware, logos, trims,
topstitching, elastic, held bands, pins and tacks.

For padding, close the whole perimeter. With cloth fronts facing out, set
**Pressure** to **10 Pa** before **Add Layer Inside**, or **−10 Pa** before
**Add Layer Outside**. Reverse the signs if the fronts face in. The copy gets
the opposite pressure so the two faces inflate apart. Leave **Gravity**
on and press **Simulate** once. If
pressure keeps a seam open, sew at zero pressure first. Then select each
layer in turn, set equal and opposite pressures and simulate again.

While separate panels come together, layer numbers help keep the lining
inside. Once the panels meet, sewing and cloth contact keep the layers apart.
You can save the drape and resume with different pressure. **Finished Mesh**
and Sansar export turn the lining faces inward to weld the closed edges.

## Checks and measuring

In **3D View > DesignBlender > Checks**, click **Check Garment** before or after draping.
Read every result. **Inside body**, **Cloth crossings**, **Open seams**,
**Seam lengths** and **Inside-out seams** check different problems. The checks
show gaps in millimeters. They flag gaps above the sewing limit (normally
2 mm, less for [very small garments](#very-small-garments)) and flat length
differences over 5%. Check Garment allows the Hooded Jacket's rib gathers
when the sewn edges still match the starter's cuff and hem proportions.
No body chosen means the body check is skipped. A skipped check has not passed.

**Body crossings** appears when cloth triangles pass through the body, including
between cloth points. **Cloth crossings** includes crossings beside sewn corners.
Checks read the current cloth without moving its points to prepare a new run.
After a pattern edit that cannot be matched to the existing cloth, update the
cloth before checking again. With no cloth yet, checks use the placed pieces.
They include other garments set to **Simulate Too** or **Keep Still**. Surface contact
alone is allowed. Crossings are marked in orange in the 3D view.

Check Garment also checks the finished mesh in the current pose, including
smoothing, thickness and hand edits. **Finished layers** names pieces that
cross and marks both sides in orange, even without a body. It checks between
separate sheets of cloth, including a lining joined to its shell. Panels
welded side by side on the same layer count as one sheet.

Choose **Show > Finished** before running **Check Garment** to see the marks.
If you switch views, run the check again. With a body selected, Check
Garment also checks the mesh and its visible details against that body,
including piping and binding.
**Finished triangles** names the object and body, gives a nearby point in
world coordinates and marks the affected triangles in orange. Use the marks
to inspect the finished surface. The selection icons switch to the simulated
cloth and select its vertices. Check again after a change of frame or pose.

A dart, pleat or cut can leave sewn neighbours overlapping by a fraction of a
millimeter along their shared seam. Check Garment lists these overlaps, but you
can simulate: Simulate draws the cloth back from the seam, by no more than a
tenth of a cloth triangle's edge, and sewing closes the gap. Your pattern and
placement stay as they are. Where three or more sewn corners meet, a touching
edge can stop an open seam from closing. Simulate tries to ease the touching
stitches apart, even if you sewed the edge in sections. Frozen cloth stays
put. A patch sewn to an internal line keeps room for the fabric underneath.
Check again on the finished drape.
Simulate and animation use the active garment's **Other Garments** list for
this clearance. Ignored garments do not block it; participating cloth and
the chosen body do.

If Simulate refuses a starting crossing, it names the pieces or the piece and
body. With several garments it also names the garment. Click **Show Crossing**
below the message, or the selection icon in Checks, to select and frame the
marked cloth. Move it apart in 3D or place the pieces again, then simulate.
If the message starts with **When the seam closes**, the marked cloth gets
in the way as the edges meet. **Check Garment** shows where this would happen.
If the mark spans two garments, check their **Under** and **Over** order.
Both pieces are marked. **Show Crossing** selects the active garment's side.
If the solver's crossing cannot be located on the submitted cloth, the message
says so. Run Check Garment and inspect the placement.

Click the selection icon beside a finding to select its cloth vertices in Edit
Mode and frame them in a 3D view. Return to Object Mode before simulation.
**Checks out of date** means run **Check Garment** again. Old results stay hidden
under **Previous Check**, where they are dimmed and cannot select cloth. The
same reminder appears beside Create/Update Finished Mesh.
Use the separate **Fit Map** panel for stretch, grain
extension and distance colors on the drape. Its **Range** sets the legend's
end color and does not set Fit's stopping limit. The former **Show Stretch**
controls have been replaced by Fit Map.

Choose **Measure** in the 3D toolbar. Click the body for a **Girth**, meaning
distance around a section. Drag to tilt the section. When cloth crosses the
section, it can also show garment length and ease. Ease is garment circumference
minus body circumference; positive ease leaves extra room. Incomplete sections
are labeled. In the tool settings choose **Length**, or use **Shift-click**, then
click two body points for surface and straight distances. **Esc** clears the
measurement. It creates no saved measuring object.

## Pattern files: DXF and SVG

Use **Pattern Files** in the Pattern Editor header, or **File > Import/Export**:
**Import DXF Pattern**, **Import SVG Pattern**, **Export DXF Pattern** and
**Export SVG Pattern**. Import adds pieces to the current garment; it does not
replace them. Export offers **Selected Pieces Only** and **All Sizes**. Check imported size before
sewing. **Fallback Unit (m)** supplies meters per DXF drawing unit when units
are missing. **Pixel Size (m)** supplies meters per SVG pixel.

Ordinary flat pattern exchanges do not preserve seams, fabrics, mirror pairs,
symmetry or 3D placement. Our **All Sizes** files include a document record to
restore these along with sizes. Keep the .blend file as the editable master.
DXF export uses an R12 drawing with separate piece blocks; curves are sampled.
SVG export uses physical millimeter dimensions. Internal lines, holes, grain,
notches and suitable seam allowances are supported. DXF cutting lines use
layer 1 and sew lines layer 14; SVG uses separate paths. A constant-width pair
of lines can be read back as allowance. An unfamiliar file may import only some
entities; read its message. Input text is limited to 8 MB.

**DXF files from other garment programs are untested.** Try a copy, measure it,
and inspect every outline and internal line. These tools do not guarantee a
complete exchange of another program's pattern format.

## Printable patterns and fabric layout

Open **Paper Patterns > Print & Fabric Layout** in the Pattern Editor sidebar, or use
**Pattern Files** and **File > Export** for **Export PDF Pattern**, **Export
Fabric Layout PDF** and **Export Fabric Layout SVG**. The panel shows the sheet
count and required cloth length after editing pauses. During edits, previous
results say **Out of date**. Exports always read the current garment. Settings are saved with your
Blender file and do not change your pattern pieces or their positions on the
pattern table.

| Control | Use and notes |
| --- | --- |
| **Sizes** (PDF pattern) | With several named sizes, choose **Current Size** or **All Sizes Nested**. The first page has the line-style key and true-size test square. Each piece carries all cutting lines in the same local frame; fold pieces share the fold axis. |
| **Sizes** (Fabric Layout) | Choose **Current Size** or **All Sizes Separately**. The panel gives cloth to buy for each size. PDF has a titled page set per size; SVG writes one file per size with a safe, distinct size suffix. Layouts update after edits pause. |
| **Page**, **Roll Width** | Choose **A4**, **US Letter**, **A3**, **A0**, or a custom **Roll Width**. Portrait or landscape is chosen automatically for fewer sheets, and blank sheets are skipped. |
| **Margin (mm)**, **Overlap (mm)** | Set printer border and tape overlap for tiled pages. Tiled sheets include trim lines, matching join marks (such as `A1-B1`), row/column labels, and page numbers. |
| **Seam Letters**, **Symmetric Pieces on Fold**, **Selected Pieces Only** | Show matching letters on both sides of each seam, print symmetric pieces as halves marked **ON FOLD** (with zero seam allowance on the fold), or export only selected pieces. |
| **Cloth Width**, **Gap (mm)**, **Tilt (°)** | Compute one non-overlapping cutting layout per fabric using the true cut outlines (including seam allowance). Set width to `0` to clear it; pieces wider than the cloth or without a fabric width are reported plainly. |
| **Folded Cloth**, **One-Way / Nap** | Folded cloth cuts linked mirror pairs together and places symmetric pieces on the fold. One-Way keeps all pieces facing the same direction along the grain instead of turning 180°. |
| **Preview Layout** | Draws the fabric layout beside the pattern table without moving your pieces. Export as a scaled PDF overview per fabric, a 1:1 roll PDF, or a true-size SVG. PDFs add note sheets when needed. |

An **Incomplete layout** lists the missing pieces. Its length covers only the
placed pieces; it is not enough to buy for the whole garment. Set each fabric's
width and resolve missing pieces before using the purchase estimate. On folded
cloth, symmetric pieces share the fold and can need more length. When simple
rows on open cloth would fit in clearly less length, the panel shows that option.

Printed pieces mark piping and binding as well as zippers and elastic. Trim
labels give the whole trim's length along the edges, counting sewn piping once.
Add length for joins and ends; this is not a strip width or a final cutting length.

Nested PDFs use black-and-white line styles and repeated size names. Shared
edges are solid and name every size that uses them; long names use numbered
callouts and the key. Common markings appear once. Holes, darts, notches, pleats,
button positions and fold lines that move are marked by size. Sewing lines
and assembly details are omitted, as stated on the key. Missing or unprintable
pieces name the affected size and piece. The Sizes controls are hidden for
one size. Export choices never switch the garment's size or alter cloth or
recorded animation.

**Printing at true size (100%):**

1. Open the exported PDF in Preview, Acrobat, or your system PDF reader.
2. In the print dialog, choose **100% scale** or **Actual Size** (turn off *Fit to Page* or *Shrink to Fit*).
3. Print **Page 1** first and measure the test square with a ruler (`10 cm × 10 cm`, or `4 in × 4 in` when **Garment > Unit** is Inches).
4. Once the square measures accurately, print the remaining pages, trim along the dashed border, align the matching crosshair circles (such as `A1-B1`), and tape the sheets together using the sheet map (after the key for nested sizes).

Standard PDF fonts handle Latin text with accents; scripts outside standard PDF
fonts are drawn as vector outlines from Blender's built-in font.

## Colorways

Open **Colorways** beside **Fabric** in the Pattern Editor, or in the 3D sidebar.
The **Editing** label names the current look. Click a name to switch; the small
swatches show its fabric colors. **New** and **Duplicate** copy the current look.
Rename, move or remove looks with the buttons below the list. Keep at least one.

Each look has its own fabric colors and editable Blender materials, including
surface images, texture widths, roughness, metallic, back settings and Shader Editor changes. Graphics keep
their image and **Show in this Colorway** setting per look. Buttons, buttonholes,
zippers, stitches and piping or binding keep their colors per look. Names,
physical fabric settings, fabric assignments, print and graphic placement, and geometry
are shared. Switching keeps the exact drape and lets a running simulation continue.
Sizes and colorways can be chosen independently.

**Use in All Colorways** copies the active fabric's color and complete material
to every look. Each copy remains editable on its own. New parts start with the
same look in every colorway; deleting a part removes it from every colorway.
Save the Blender file to keep the material and image links. Saved starters keep
a companion `.looks.blend` file for their materials; keep it beside the JSON
file when moving a starter. Older files open with one colorway named **Base**.
See [Make three colorways](colorways.md) for a short example.

## Finished mesh

After stopping simulation, open **Finished Mesh** in the 3D sidebar. Set
**Thickness**, **Density** and **Colorway**, then click **Create Finished Mesh**. Density runs
from 0 to 3 and controls smoothing detail. Thickness uses the fabrics' thickness
and gives open borders a rim. Closed sewn borders are welded, meaning their
duplicate points are joined into one surface. Open seams are left unwelded;
the count stays beside Update/Show as a **Partial finish** warning. Use its
**Check Garment** button, close the seams in the simulated cloth, then update.

**Colorway** defaults to the current look. A finished mesh keeps the chosen
colorway when you switch the editing look. Edits to that colorway's material
still appear on the finished mesh. Choose another colorway and update to change
its look. If you remove its colorway, its existing materials remain on the mesh.
Look changes alone do not make the mesh older than its drape.
Changing only the colorway updates material links, including graphic looks,
without rebuilding geometry or bone weights. This also works with a recorded
animation at any frame and keeps the recording. Hand-replaced material slots
and face assignments stay as they are. With a recording, use
[Follow Animation](#follow-animation) for the full range or **Use Frame as
Drape** and update for one pose.

Choose **Quads** for cells that follow each piece's grain. **Quad Size** is in
scene units and starts at the particle distance. Corners, holes, internal lines
and zipper openings stay as edges; a few triangles may remain beside them.
The panel reports the percentage of quads. Quads start at **Density 0** unless
you have already chosen a density. Finishing takes positions from the current
drape without smoothing them; Density adds smoothing afterward. Updates keep
the face choice and quad size.

With the garment's weighted body chosen, **Attach to Avatar** copies its bone
weights and makes the finished mesh follow poses and animation. It keeps the
current drape even when the avatar is already posed. The body needs one active
Armature modifier. Separate body meshes and shells using that armature are
included. The body's current shape keys and
Preserve Volume setting are respected. Restore collapsed bone scales if
attachment is refused. Attachment and mesh creation each undo in one step.
After a new drape, updating copies the body's weights again, keeping weights
you painted on the garment. Changing
the body's shape keys calls for another drape and update.

To fit another body, choose it under **Simulation > Body**, place and drape the
cloth around it, then click **Rebuild for Chosen Body**. This replaces Update
and Attach when the existing finish follows a different body. The confirmation
explains that geometry and bone weights are replaced from the current drape.
Materials and their edits, the name, collections, thickness, density, face
choice, quad size, finished colorway and visibility are kept. The new finish
follows the chosen rig, including a different rig or a non-human rig. With an
unrigged body, the dialog says that the rebuilt finish will stay unattached.
The old body and rig need not still exist.

The old finished object and surface details remain hidden in their collections
as **Before Body Change** copies. These keep sculpting, shape keys, painted
weights, extra UV layers and other hand work that cannot be carried to new
geometry. Reveal a copy in the Outliner to recover that work. The current
simulated cloth remains editable. Other garments and both bodies keep their
data and poses. The rebuild and attachment undo together in one step; a failed
rebuild keeps the old result.

**Show > Simulated / Finished** switches the visible surface. Starting Simulate
returns to Simulated. After changing the drape or pattern, click **Update
Finished Mesh**. **Older than the simulated shape** means the existing result
needs that update. Updates retain material replacements where possible. Keep
the simulated garment so you can continue editing and draping.

Updates keep sculpted or moved vertices and shape keys, including their values,
relative keys, absolute key times, custom driver controls and animation.
On the same mesh layout, each change turns
with its point's own surface direction so it follows the new drape. When mesh
density, face choice or the pattern changes, updates fit the changes by pattern
piece and flat position. Welded seams stay joined. Fine details can soften on
a coarser mesh; inspect the result before continuing.

Extra vertex groups, painted bone and thickness weights, UV maps, color
attributes and face material choices also carry over where the pattern still
has matching cloth. Material replacements and your modifier stack keep their
settings and order. On the same layout, UV cuts and sharp or creased edges stay
exactly as you set them. With another layout, edge marks, custom normals,
Multiresolution sculpting, UV cuts inside a piece and modifier bindings stay
only in the copy; those modifiers are disabled. Bind them again before use.
Shape key NLA action strips transfer, including animated influence and strip
time and their curve modifiers; transition and meta strips and modifiers on
the strips themselves stay in the copy when the layout changes.
Faces added or deleted by hand
stay only in the copy. Changes on removed pattern pieces cannot transfer.
Modifiers that refer to particular face or vertex numbers may need adjusting
after a layout change. Shape keys do not guarantee clearance from the body
at every value.

An update with hand changes keeps one hidden **Before Update** copy of the
mesh as you last edited it, with its keys and other mesh data. Updates without
new hand work reuse that copy. The next hand edit replaces it on update;
rename, move or edit the copy to keep it as a separate object. The Finished Mesh
panel can reveal the copy and lists anything left there. Both the update and
its copy undo in one step. A failed update keeps the old result.

An untouched mesh needs no copy. For a mesh made before change tracking was
added, the first update keeps a copy: its old sculpting and edge marks cannot
be distinguished safely from the automatic drape. Shape keys and other known
layers can still transfer. Return to Object Mode before updating.
Material or modifier changes alone need no copy when the mesh layout stays
the same: they remain on the existing object.

When a body is chosen, finishing uses the same closed collision surface as
simulation to keep smoothing and thickness clear of it. Small corrections are
baked into the mesh and checked again when you change Density or Thickness in
this panel. The saved result keeps a collision copy, so the body can be removed.
Material, modifier and vertex group edits are kept when these controls change.
Tight folded seams use a normal shell to avoid long thickness spikes.

Corrections are limited by fabric thickness, edge size and nearby cloth layers.
They do not repair cloth that was already inside the body, or fit a new pose.
Sculpting goes back on after these corrections. If a hand edit reaches into
the body, **Check Garment** shows where to adjust it.
After hand changes to the mesh layout, or on an older mesh without edit
tracking, changing Density or Thickness leaves the control points in place.
Simulate again after moving or reposing the body, then update the finished mesh.

Finishing also checks the smoothed cloth and its rims against neighboring
layers, even without a body. It lifts the cloth locally where the layers
cross. At a turned lining edge the thickness tapers to the shared seam.
Run **Check Garment** to find crossings that remain in tight folds.

## Game asset

After finishing the garment, open **Game Asset** in the 3D sidebar. Choose
**Texture Size**, whether to bake **Ambient Occlusion**, and the number of
**Detail Levels**. Set a triangle budget for each level, from most to least
detailed, then click **Make Game Asset**. Attach the finished mesh to its body
first if the asset should follow an armature.

The result is a separate collection with objects named **LOD0**, **LOD1** and
so on. They share one material and packed image textures. The garment and its
finished mesh remain available for editing. **Update Game Asset** replaces
the previous result only after the new meshes and textures are ready.
Hand edits to the game objects are replaced on update; copy an object out of
the collection first to keep it.

The **UVMap** layer packs all pieces inside one texture square at a shared
scale. Grain stays upright unless quarter turns give appreciably more detail.
Fronts, backs and thickness have their own space. The **Pattern** layer keeps
the fabric mapping. The gap between pieces scales with texture size: 8 pixels
at 1024, 16 at 2048 and 32 at 4096. The panel reports pixels per centimeter
and the actual triangle count of each level. Borders, sewn joins, body fit,
layer clearance and solid details can require more triangles than a very
small budget allows.
Budgets that need the same geometry produce one level, with a warning.

Turn on **Thickness** on the finished mesh to bake a different back. A
single surface uses the front on both sides. Baking includes fabric colors,
prints, graphics, topstitching, normal, roughness, metallic and opacity where
used. The normal map combines the turned weave with folds and sewn details. Buttons,
trims and hardware keep solid geometry; thread and zipper teeth are baked
onto the cloth. Use the add-on's Principled materials when baking. A background
copy of the scene handles baking while the main window shows progress.
Unsaved paint in print images is included; the original images are left as they are.
**Stop** or **Esc** cancels the background build and keeps the previous game
asset. Making or updating the result undoes in one step.

Use **Show** to inspect a level beside the original finished garment, then
**Export glTF** or **Export FBX**. Both include the baked images and armature
when present. By default each level gets its own file. Turning off **One File
per Level** puts all levels in one file; they overlap until the engine's LOD
system is configured. Export checks every destination before writing any level.
It warns if the finished mesh or an exported level crosses the chosen body
or has crossing cloth layers in the current pose. Rebuild older game assets
to include layer checks. Inspect the named object before using the files.
For glTF, apply any extra modifiers you want to keep on a level before
exporting. The check and the file include skinning and leave out other
unapplied modifiers.
Choose a new name or move older exports first; existing files are kept.
Exports include the current rig and skin weights,
without animation clips. Check the pose and material in your destination
engine, especially FBX opacity, roughness and metallic, whose support varies.
All pieces of one hardware item share its anchor weights. Blending bones can
still shear the whole item at a joint; inspect it in the poses you will use.

Change the pattern or finished look, update the finished mesh, then update the
game asset. **Older than the garment** flags changed garment settings and
fabric maps, including those on piping and binding. Export also checks the
image pixels for edits such as reloading a file with the same name. Manual
material-node edits and artwork edits also need a new bake, even if that
message does not appear.

## Sansar export

Use **File > Export > Sansar Garment (.glb)**, or **Sansar Export > Sansar
Garment (.glb)** in the 3D sidebar. Choose **Garment Faces** for the direction
the garment's front actually faces in Blender. Choose **+Y** for
the [practice T-shirt](../../README.md#try-it-on-a-simple-form).
**-Y** turns the export half a turn around Z to face Sansar's +Y.
**-X** and **+X** turn it a quarter turn to face +Y.
**+Y** keeps the original facing.

Choose **Current Colorway**, a named look, or **All Colorways**. All Colorways
writes numbered files beside the chosen path and reports each file it saves.
If any of those names already exists, choose another base name or folder.
Completed files remain if a later file fails. Export keeps the editing
colorway, selection and undo history, including on failure.

The sidebar and file chooser both state **Source: simulated cloth**.
Export writes a [Sansar v3 GLB](../sansar-cloth-v3.md) using the fabric
assigned to each piece. It carries both bend values and the grain direction.
Buckling is saved as extra information. Sansar v3 ignores it when refitting.
Finished Mesh smoothing and thickness stay in Blender. If the separate finish crosses the chosen body or its layers
cross each other, export warns you. You can still export the drape and
adjust the finish later.

Simulate on the intended body and run **Check Garment** first. Closed
seams weld within the sewing limit, normally **2 mm** and less for
[very small garments](#very-small-garments). If the welded cloth crosses
another layer, export stops and names the pieces. Sewing that is still open
keeps its stitch pairs. [Pockets sewn to internal lines](#pockets-loops-and-linings)
keep the gap between the layers. Two seams can share a stitch at a corner.
Export gives a fold priority there and warns if it cannot keep the full fold.

Two settings near the top of **Sansar Export** control how the garment behaves
in Sansar. They belong to the active garment and are saved in the `.blend`.
You don't need to simulate again after changing them.

- **Body Gap (mm)** is how far the cloth stays from the body, normally **2 mm**.
  Raise it if skin shows through at the bust, shoulders or forearms. When
  people wear several garments together, give each layer more room than the one
  under it. Try 4 mm for a shirt and 8 mm for a jacket. The same distance keeps
  the garment's own layers apart, so a large gap can puff out lapels and pockets.
  At 2 mm the file leaves the setting out and Sansar uses its own 2 mm default.
- **Hold Without Stitches** is for jackets and other layered garments. Even one
  stitch makes Sansar push the whole garment away from the body, which can
  tangle the layers. With this option on, two kinds of joins share points of
  cloth instead:
  - A facing, hem, lining or pocket sewn to an internal line shares about every
    second point with the cloth beneath it. The cloth with the line stays in
    place. The sewn edge moves onto it at those points and can lift slightly
    between them, which may show on a patch pocket.
  - A cloth tack with no thread length shares one point near its marks. Either
    layer can move there by a few millimeters, which can leave a small dent.
    If no point is free, a closed seam that joins the same two layers within
    15 mm of both marks holds them instead.

  Fastened buttons, tacks with thread and open sewing keep their stitches. So
  does a tack whose marks lie more than 15 mm apart in the drape, or one with
  neither a free point nor such a seam close by. A join also stays stitched if
  sharing points would fold the cloth, cross it or the body, or leave part of
  an edge loose. A tightly folded French cuff is one example.
  More room between the layers or a smaller **Particle Distance** can help.
  Look at the messages after export, which list everything that still has
  stitches. The option starts off.

Each fastened button uses the nearest cloth points for a stitch, and so does a
[cloth tack](wind-and-tacks.md#export) unless **Hold Without Stitches** joins
it. The placket can still fold between buttons. If two closures need the same
stitch, export names the one left out. Reduce **Particle Distance** or move the
marks apart and simulate again. Export stops if a stitch for a button or tack
goes through the selected body. To leave a button open, choose **Unfasten** and
simulate again before export.

The file keeps each cloth tack's thread length. Sansar's current client
pulls these stitches fully closed, so export warns once if any have thread.
Body tacks on active cloth become body attachments without slack.

The file keeps grain, shrinkage, layer, pressure, seam folds, internal folds,
held bands, enabled pins and elastic. Each fabric includes the measured rate
at which freely moving cloth slows down in Blender. Steam changes local rest
size separately from the flat pattern. Held bands keep their covered area
and use the receiving program's default stiffness unless you set one.
Frozen pieces do not become pins. The recorded drape body, when available,
is a starting hint. You can also export without it. Mirrored 3D objects
keep their front faces. Object scale changes the drape while the pattern
keeps its own rest size.

Fabric tint, prints, graphics and topstitching bake to one color image.
Opacity goes into its alpha channel. Sansar clips at 50%, so fine lace can
lose detail and soft transparency becomes a cutout. Normal and roughness
images bake separately when used. Both sides show the front fabric and artwork.
**Texture Size** offers 1024, 2048 or 4096 for images, stitching and puckering.
Check the reported pixels per centimeter for small details. Missing images
are skipped with a message. Unsupported materials use the plain fabric color.

**Buttons and hardware default** in the sidebar and the file chooser applies to
the active garment. It starts at **3D part**. To mix the two looks, select a
fitting in **Hardware** or a set of buttons in **Buttons and Buttonholes**.
Under **Sansar · Export as**, choose **3D part** for a buckle and **Baked**
for small studs, for example. Choose **Default** to follow the garment setting
again. Save the `.blend` to keep these choices across all colorways.

- **3D part** keeps a rigid mesh that follows the moving cloth. A large
  buckle takes its tilt from a patch of cloth underneath it so a single
  crease has less effect. Small studs follow the triangle at their mark.
  Export measures the faces of the mesh it writes. Loose edges and isolated
  vertices don't affect the tilt or the automatic triangle target.
  Hardware keeps its side, rotation, lift and scale. Copies share geometry. Buttons
  use a light mesh with four dimples. The cloth carries no baked image of the
  part. Weight can shape the Blender drape, but parts add no mass or collision
  in the file. Export names any missing mesh or material it has to simplify.
- **Baked** puts the detail into the color, normal and metallic-roughness
  images. It bends with the cloth. Check small details at the intended viewing
  distance. Anything beyond an edge is clipped and inside details also show
  outside. Baked hardware and buttons use constant Base Color, Roughness and
  Metallic from the active Principled shader or the material's viewport values.
  Images and shader effects on those baked details are lost.

**Part Budget** starts at **4,000 triangles per garment**. The panel and
file chooser count each 3D copy and group matching items, heaviest first.
**Worn together** adds the active garment and the visible garments set
to **Keep Still** or **Simulate Too**, including those showing a Finished Mesh.
Aim for a few thousand triangles across the outfit. For automatic reductions
the panel estimates the count from the targets until export measures the
meshes. Edits can bring back the estimate. Going over your budget gives a
warning naming the heaviest items. You can still export within the file limits below.

To cut the count, reduce **Button Sides** in **Sansar Export** or select a fitting
in **Hardware**. The following settings apply to every copy of its source mesh.

- Leave **Light Mesh** empty to simplify a copy at export. **Triangle Target**
  sets the count per copy. At zero, the longest dimension after scaling sets
  the target. Parts under 10, 20 and 40 mm aim for 100, 148 and 256 triangles
  respectively. Larger parts aim for 512. To reduce a 148-triangle stud, try
  entering 80. The exporter warns if keeping the shape, shading or UV seams
  needs more triangles.
- To supply your own version, choose a **Light Mesh** with the same local
  origin, orientation and size. This replaces automatic reduction. Give it
  its own materials, UVs and normal map for fine detail. Apply modifiers to
  the light mesh first. If it loses all its faces, export warns and uses
  **Triangle Target** again. The original stays in the scene and still supplies
  the detail if you switch to **Baked**.

Each fabric keeps its **Roughness** and **Metallic** values, including fabrics
that share one image or color. Baked buttons and hardware keep their own, and thread takes the
fabric's. If other nodes drive a fabric's Metallic, export uses 0 and warns you.

Buttonholes, thread, piping and binding always bake into the cloth.
Trim prints are lost. Piping and binding follow their fabric's **Roughness**
and **Metallic**. A value you change on the trim's own material stays, also in
exports of other colorways. A named colorway changes the button color and keeps
the slot's roughness and metallic finish. Zipper parts stay in Blender.

Export reports the omitted hardware weight by name. It also reports any
adjustments to elastic below 50% relaxed length or to fabric Poisson ratios
outside the format's limits.

DesignBlender checks the GLB before writing. An invalid export leaves an
existing file alone. The limits are **50,000 simulation points** and
**100,000 cloth triangles**. Increase particle spacing if the garment exceeds
them. A separate limit allows **256 parts** and **10,000 part triangles**
in total. Each copy counts. Bake or remove copies to reduce the number of
parts. Simplifying a mesh reduces its triangles only. All images share the
same budget of eight images and 64 megapixels.
Each flat triangle needs at least **0.015812 mm²** and each fabric
must be at least **0.1 mm** thick. For a smaller character, check the
pattern and fabric thickness or keep the Finished Mesh.

You can reimport the GLB in Blender to check the fit of the parts at the
drape. We haven't tested v3 garments in the Sansar client.
