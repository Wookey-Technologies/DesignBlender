# DesignBlender user guide

DesignBlender is an Apache-2.0 garment design add-on for Blender. The quickest
way to begin is with **Starter garments**: choose a **Body**, pick a garment
such as a T-shirt, skirt, cape or tube in the **Starters** panel, and click
**Add** to get a sewn pattern placed in 3D ready to simulate. You can also draw
flat cloth pieces from scratch, sew their edges, arrange them around a body and
simulate the cloth so it drapes, or hangs over the body.
Then add surface details and make a finished mesh. You can also exchange flat
patterns, print true-size PDF patterns with fabric cutting layouts, and export
a garment GLB for Sansar.

You need basic Blender selection, movement and scaling. The tutorials explain
the sewing terms as you meet them. They use bodies made from Blender primitives.

## Contents

- [First garment: a sleeveless top](first-garment.md) — from an empty scene to a finished mesh and export.
- [Trace a paper pattern](trace-a-picture.md) — bring a photo or scan to real size and draw over it.
- [Hooded jacket](hooded-jacket.md) — a zipped starter with a shaped hood and rib bands.
- [Dress any body](any-body.md) — a neck tube on a four-legged form, with free placement.
- [Make three colorways](colorways.md) — compare looks on one drape and choose them for export.
- [Loose Sansar test garments](../../test-garments/README.md) — sample patterns, cloth-only v1 and v2 files and rebuild steps for the published reference bodies.
- [Three sizes of a T-shirt](three-sizes.md) — make and check a set of named sizes.
- [Wind and tacks](wind-and-tacks.md) — catch a corner, hang a swag and blow a skirt sideways.
- [Fold cloth in 3D](folding.md) — turn collars, cuffs and hems before draping.
- [Tool and panel reference](reference.md) — controls, steps, keys and limits, grouped by task.
- [Troubleshooting](troubleshooting.md) — messages, fit problems and recovery steps.

## Install and find the controls

Follow [Building and installing](../../README.md#building-and-installing) in the
project README. Choose the zip for your operating system and processor.
Each zip contains one cloth solver. Enable DesignBlender before starting
a tutorial.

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
for **Garment**, **Piece**, **Fabric** and the other pattern panels. Some panels
appear only after selecting the right kind of item. **Pattern Files** is in the
editor header. Use **Paper Patterns** for paper PDFs and cutting layouts,
**Pattern > Graphics / Logos** for placed artwork, and **Fabric > Fabric Print**
for a repeating fabric image.

Return another area to **3D Viewport**. Press **N** and choose **DesignBlender**
for **Steam**, **Fit Map**, **Colorways**, **Placement**, **Starters**, **Simulation**, **Checks**, **Sansar Export**
and **Finished Mesh**. Expand a heading to open a panel. Drag the sidebar's left
edge to make long labels readable. Starters are also available from the Pattern
Editor's **Garment** panel and the 3D View **Add > Garment Starter** menu.
Placement, Starters, Measure and cloth handling use the 3D View;
drawing and sewing use the Pattern Editor.

Keep the **Garment** field set to the garment you are editing. Set **Body** to
the mesh that the cloth should rest on. The body can have any size, shape, pose
or facing. Human guides are optional. **Simulate** is the add-on's drape button;
Blender's timeline Play button does not start it.

Save your .blend file to keep the editable garment. DXF, SVG and Sansar GLB
exports are separate deliverables. **Sansar export has not been tried in the
Sansar client. DXF files from other programs are untested.**

The screenshots are from Blender 5.3.1 on macOS. To rebuild the first garment
and four-legged form pictures, see the run
comment in [make_images.py](../../tests/guide/make_images.py). That script is
separate from the test suites and writes its working Blender files to the
temporary folder you give it.
