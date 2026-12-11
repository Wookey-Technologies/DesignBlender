# Dress any body: an animal neck tube

[Guide contents](README.md) · [First garment](first-garment.md) · [Placement reference](reference.md#placement)

## Start directly from selected faces

For a quicker fitted start on your own creature or garment mesh:

1. Select its mesh, enter **Edit Mode**, switch to face selection, and select
   the region to cover. For a trouser leg, leave its top and cuff open.
2. Optionally mark mesh edges as **Seam** where you want cuts. Automatic cuts
   use the surface's shape and do not assume a human facing or inner side.
3. Open **3D View > N > DesignBlender > Pattern from Surface** and click
   **Pattern from Faces**. The posed surface stays unchanged.
   Coarse surfaces get a private rounded alternative when the plain plan fails
   or makes too many awkward pieces. The tool keeps the better valid plan;
   the starting cloth still clears the original body.
4. Press **F9** for **Ease (mm)**, **Max Stretch (%)**, **Smooth Edges**,
   **Outline Detail (mm)**, and **Start New Garment**. Start with **15 mm** Ease and **10%**
   stretch; smaller bodies may need less ease. Turn off Start New Garment to
   add to your current garment.
5. Inspect the flat pieces in **Pattern Editor**. Added cuts already have
   matching sewing; the 3D cloth starts curved around the selected surface.
   Leave Edit Mode, check **Simulation > Body**, simulate, then **Check Garment**.

Save the .blend file to keep both patterns and fitted cloth. **Reset** replaces
the curved fitted shape with rigid free placements, so use Undo to return to
the fitted start. Topology-changing modifiers need to be applied on a duplicate
first. See [Pattern from a surface](reference.md#pattern-from-a-surface) for limits
and refusal messages. The manual example below remains useful when you want
to draw and place the pieces yourself.

## Draw and place the neck tube yourself

Make an orange cloth tube around a four-legged form's neck. Use four rectangles,
one on each side of the neck, and join them into a ring. Its open top and bottom stay unsewn. This
example uses free placement, ordinary Blender transforms and Fit. No human
body guides or attachment regions are needed.

For your own body, first find the part to cover and the direction around it.
Measure that part, make cloth with some room to spare, and place it outside
the surface. The example coordinates below describe only this generated form.
They are not a size or facing rule for other bodies.

## Make the four-legged form

Start in an empty scene with Unit Scale **1.0**. As in the first tutorial, use
UV spheres with Radius **1 m**, **32** segments and **20** rings. Apply each
sphere's scale before joining.

| Part | Location X, Y, Z (m) | Scale X, Y, Z |
| --- | --- | --- |
| Trunk | 0, 0, 0.5 | 0.5, 0.18, 0.23 |
| Head | 0.5, 0, 1.12 | 0.23, 0.13, 0.13 |
| Front near leg | 0.3, −0.12, 0.25 | 0.07, 0.07, 0.3 |
| Front far leg | 0.3, 0.12, 0.25 | 0.07, 0.07, 0.3 |
| Back near leg | −0.3, −0.12, 0.25 | 0.07, 0.07, 0.3 |
| Back far leg | −0.3, 0.12, 0.25 | 0.07, 0.07, 0.3 |

For the neck, add a cone with **64** vertices, **Radius 1: 0.17 m**,
**Radius 2: 0.09 m**, **Depth: 0.65 m**, at **Location 0.4, 0, 0.8 m**.
The wider end goes down. This taper supports the collar above the trunk.
Join the cone and spheres into **Four-legged form**. Use **Voxel Size 0.012 m** and
**Voxel Remesh**. Apply a **Smooth** modifier with **Factor 1**, **Repeat 5**,
then Shade Smooth.

Put the 3D cursor at the world origin, then set the object's origin to the
3D cursor. Give this body **Rotation Z 37°**, uniform **Scale 0.75**, and
**Location 0.15, −0.1, 0 m**. This makes it smaller and turns it away from the
world axes. Leave that object scale in place. Set **Simulation > Body** to
**Four-legged form**.

![The form has four legs and a tapered neck, and stands at an angle to the world axes.](images/animal-body.jpg)

## Make and sew the tube

1. Open **Pattern Editor**, click **New Garment**, and use **Unit: Centimeters**.
2. With **Rectangle Piece**, click a lower-left corner, point up and right,
   type **20x12**, and press Enter. Name the piece **A** in Piece.
3. Draw three more **20x12** rectangles beside it. Name them **B**, **C** and
   **D**, from left to right. In the pictured layout their centers are **32 cm**
   apart horizontally, with lower edges level. The table gap does not set their 3D spacing.
4. Choose **Sew Edges**. Join A's right edge to B's left, B's right to C's left,
   C's right to D's left, and D's right to A's left. Click near the bottom of
   both edges for every seam. Keep the horizontal edges open.
5. Use **Fabric > Apply Preset > Cotton Poplin** and choose an orange Color.
   Set the garment's **Particle Distance (mm)** to **10** and the fabric's
   **Thickness (mm)** to **1**.

![Four orange rectangles labeled A through D have paired vertical edges that sew into a ring.](images/animal-pattern.jpg)

Four small panels leave short gaps to close in 3D. A trial with two wider flat
panels left an open seam on this form. Use this four-panel recipe for the example.

## Place freely, then move the whole garment

Select A with **Select Piece**. In the 3D **Placement** panel, click **Place
Free** and enter its position and rotation. Repeat for the other pieces. These are free
positions in the garment, before moving its parent object.

| Piece | Position in Garment X, Y, Z (m) | Rotation in Garment X, Y, Z |
| --- | --- | --- |
| A | 0.4, −0.14, 0.90 | 90°, 0°, 0° |
| B | 0.54, 0, 0.90 | 90°, 0°, 90° |
| C | 0.4, 0.14, 0.90 | 90°, 0°, 180° |
| D | 0.26, 0, 0.90 | 90°, 0°, 270° |

In the Outliner, select the garment's parent object, **Garment**, rather than
its cloth child. In the 3D View, use ordinary Blender transforms: scale it
uniformly to **0.75**, rotate it **37°** around Z, and move it **0.15 m** in X
and **−0.1 m** in Y. These match the example body's transform. Simulate will
keep the scaled size in the pattern.

Orbit around the neck. All panels must be outside the skin, with their
vertical edges facing the edges they will meet. For another creature, use
G, R and uniform S to find that placement by its actual shape. There is no
required forward direction or human pose. Keep the body still once simulation starts.

![The free panels surround the angled neck as an open box after scaling, rotating and moving the garment parent.](images/animal-placed.jpg)

## Sew, drape and use Fit

Leave **Floor** off. Turn **Gravity** off and **Stop When Settled** off, then **Simulate**. Give
the side seams about **150** steps to start closing. Turn Gravity on, even
if gaps remain, and give the tube another **100** steps to hang around the neck.

Double-click **Fit**, type **104**, and press Enter. This grows the tube to
**104%** of its size at the start of this run. It adds a little room without
changing the body's scale. For a different body, choose Fit by the cloth's
actual response. A smaller number shrinks; a larger one grows.
While fitting, the panel shows the reached size beside the request. Watch
**Sewing** too: colored lines span remaining sewn gaps over 2 mm. If a seam
stops closing, inspect the named pieces and try moving them or pulling the
cloth by hand. The feedback works in any body pose or facing.

![The running neck tube surrounds the animal neck while the Fit control shows the 104% target.](images/animal-fit.jpg)

At about **700** total steps, click **Stop**. Fit returns to **100%** because
the new size is now in the pattern. Run **Check Garment**. Inspect the far
side too. A tube that slips needs a supporting shape below it, a different
pattern or a [pin](reference.md#pins); a tighter Fit alone is not a substitute
for support.

Save the .blend file with the draped cloth. The result is a small cloth neck tube on a body with
four legs and an arbitrary facing. The same free-placement approach also
works for bodies that do not resemble this one.

![The draped orange collar surrounds the tapered neck, above the four-legged form's trunk.](images/animal-draped.jpg)
