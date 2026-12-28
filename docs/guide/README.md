# DesignBlender user guide

DesignBlender is an Apache-2.0 garment design add-on for Blender. Before
trying a shirt, check **Scene Properties > Units > Unit Scale**. Simulation
needs **1.0** even in an empty scene. If your body uses another scale,
[convert a copy first](../../README.md#use-your-own-body).

In **Object Mode**, open **3D View > N > DesignBlender > Starters**.
Under **Add Mannequin**, click **Male** or **Female**. The mannequin stands
at the 3D cursor and becomes the **Body**. You can also choose your own mesh
as **Body**. Pick **T-shirt**, click **Add**, then click **Simulate**.

To design a pattern from scratch, draw flat cloth pieces, sew their edges,
arrange them around a body and simulate the cloth so it drapes over the body.
Then add surface details and make a finished mesh. You can also exchange flat
patterns, print true-size PDF patterns with fabric cutting layouts, and export
a garment GLB for Sansar.

You need basic Blender selection, movement and scaling. The tutorials explain
the sewing terms as you meet them. They use bodies made from Blender primitives.

## Contents

- [First garment: a sleeveless top](first-garment.md) — from an empty scene to a finished mesh and export.
- [Trace a paper pattern](trace-a-picture.md) — bring a photo or scan to real size and draw over it.
- [Button-front shirt](shirt.md) — fit a collared shirt with a back yoke and cuffs.
- [Hooded jacket](hooded-jacket.md) — a zipped starter with a shaped hood and rib bands.
- [Sew a skirt zipper through the waistband](skirt-zipper.md) — pair the opening across four pieces and make room for a lining.
- [Dress any body](any-body.md) — a neck tube on a four-legged form, with free placement.
- [Make clothes in background Blender](agents.md) — script a T-shirt and a tail band, check the fit and export.
- [Make three colorways](colorways.md) — compare looks on one drape and choose them for export.
- [Loose Sansar test garments](../../test-garments/README.md) — sample patterns, cloth-only v3 files and rebuild steps for the published reference bodies.
- [Three sizes of a T-shirt](three-sizes.md) — make and check a set of named sizes.
- [Wind and tacks](wind-and-tacks.md) — catch a corner, hang a swag and blow a skirt sideways.
- [Fold cloth in 3D](folding.md) — turn collars, cuffs and hems before draping.
- [Tool and panel reference](reference.md) — controls, steps, keys and limits, grouped by task.
- [Troubleshooting](troubleshooting.md) — messages, fit problems and recovery steps.

## Install and find the controls

Follow [Install from Disk](../../README.md#install-from-disk) in the project
README. Each zip includes both mannequins and the solver for that computer.
You can also [drape a T-shirt on a simple form](../../README.md#try-it-on-a-simple-form).

For a ready two-view layout, open **3D View > N > DesignBlender > Starters**
and click **Open Garment Workspace**. The **Garment** workspace opens with the
Pattern Editor on the left and 3D View on the right, toolbars and garment
sidebars visible, and existing contents framed. Your current workspace stays
as it was, including its camera view and clipping settings. The new 3D view
uses navigation outside the camera and adjusts clipping to the garment's size.
Use the workspace tabs to return. Opening again returns to the Garment workspace
and keeps your layout and tool choices there. You can remove it with Blender's
workspace tab menu.

To set up your own layout, in any area's editor-type menu, choose **Pattern Editor**. Its left toolbar has
five flyouts: **Select / Edit**, **Draw**, **Sew**, **Shape** and **Details**.
Press **T** if it is hidden. Hold a button for its flyout; the header names the
active tool. Number-row keys **1–6** choose the main tools (see the reference).
A new editor starts with **Select Piece**. Click to select a piece or
Shift-click to add or remove it. The right sidebar opens with **N**; choose **Pattern**
for **Garment** and its fixed **Selected Item** inspector. Select a piece, point,
edge, seam or graphic to change what that inspector edits. Use **Fabric** for
presets, color, textures, roughness and metallic. Open **Surface Images and Back** for
[scanned fabrics and linings](reference.md#scanned-fabrics-and-linings) or
**Fabric behavior** for physical settings. **Details** holds **Graphics / Logos** and **Topstitching**.
**Pattern Files** is in the editor header.
Use **Paper Patterns** for paper PDFs and cutting layouts and **Fabric > Fabric Print**
for repeating fabric images. In **Pattern > Selected Item**, select a piece to
**Place Print** or select a seam to [match stripes and plaids](reference.md#place-a-print-and-match-a-seam).

Return another area to **3D Viewport**. Press **N** and choose **DesignBlender**
for **Starters**, **Simulation**, **Placement**, **Pins**, **Fit Map**, **Checks**,
**Finished Mesh** and **Sansar Export**, in that workflow order. **Game Asset**
appears after making a finished mesh. Optional panels
start closed. In **Simulation**, choose [Quality](reference.md#simulation-quality)
before starting. **Preview** is for a quick fit, **Normal** uses the pattern's
spacing and **Final** adds detail. **Fit**, **Gravity** and **Floor** stay above
the changing run feedback. The 3D View header also has
**Simulate / Stop**, available while the sidebar is scrolled. Starters compact
to **Add another garment** once a garment exists. Starters are also available from the Pattern
Editor's **Garment** panel and the 3D View **Add > Garment Starter** menu.
Use the 3D View for **Around Body**, placement, measuring and handling cloth.
Draw and sew in the Pattern Editor, or use **N > Selection** in the 3D View
to [draw on cloth](reference.md#draw-on-cloth) and
[sew on the garment](reference.md#sew-on-the-garment).

Keep the **Garment** field set to the garment you are editing. **Add Mannequin**
and the **Body** picker move from **Starters** to **Simulation** once a
garment is active. The body can have any size, shape, pose
or facing. Human guides are optional. **Simulate** is the add-on's drape button;
Blender's timeline Play button does not start it.

In **Placement**, use **Select Whole Garment**, then ordinary **G**, **R** and
uniform **S** to move, rotate and size the whole garment. The target summary
above the placement actions shows selected pattern pieces or **Choose piece**.
Click **Choose Piece** to clear whole-piece selection and use the list.
**Place Free** and **Place Piece** work without guides. Human guide creation,
facing, visibility and region buttons are in the closed **Human placement
guides (optional)** section.

Save your .blend file to keep the editable garment. DXF, SVG and Sansar GLB
exports are separate deliverables. **Sansar export has not been tried in the
Sansar client. DXF files from other programs are untested.**

The screenshots are from Blender 5.3.1 on macOS. To rebuild the first garment
and four-legged form pictures, see the run
comment in [make_images.py](../../tests/guide/make_images.py). That script is
separate from the test suites and writes its working Blender files to the
temporary folder you give it.
