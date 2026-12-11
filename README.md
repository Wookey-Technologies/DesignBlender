# DesignBlender

An open-source garment design add-on for Blender. Draft 2D patterns, sew them,
place them on an avatar, drape them with a cloth simulation, and export the
result to Sansar.

**Status: early development. Apple Silicon packages are available to build.**

Simulate accepts open and multi-part avatars in any pose. See
[dressing any avatar](docs/any-avatar.md) for collision repairs and sheet handling.

## Building and installing

On an Apple Silicon Mac, with Blender 5.3+, CMake 3.24+ and Apple's C++ tools,
run `scripts/package.sh`. It builds the solver, checks the library and licenses,
and proves the zip in a temporary Blender profile before saving
`dist/designblender-0.1.0-macos-arm64.zip`. Building downloads Eigen once.
In Blender, choose **Edit > Preferences > Get Extensions > menu > Install from
Disk**, choose that zip and enable DesignBlender. Installation needs no compiler
or CMake; the package targets macOS 13.0+ on Apple Silicon.
The library has an ad hoc signature, without Apple notarization; a quarantined
library can be blocked by Gatekeeper. See [packaging notes](native/PACKAGING.md)
for the tested download behavior and the steps still needed for Windows/Linux.

## Seam allowance

Select pieces in the Pattern Editor and set **Pieces** in the **Seam Allowance**
panel, in the garment's unit. The dashed line shows where to cut. Select outline
edges to give them their own value; 0 means none on that edge, as on a fold, and
the arrow button goes back to the piece's value. If a value is too large for the
shape, the panel names the edge.

The allowance is for cutting real cloth. It does not change the simulation, the
finished mesh or the Sansar export, and it keeps its width when the garment is
resized. DXF files put the cutting line on layer 1 and the sew line on layer 14;
SVG files have a path for each. Notches start at the cutting line. Importing such
a file reads the allowance back where the two lines are a constant distance
apart. Across a dart that is narrower than its allowances, the cutting line runs
straight over the opening.

## Topstitching

Select outline edges, internal lines or a seam in the Pattern Editor, then
open **Pattern > Topstitching** and choose **Add Topstitching**. A seam adds
thread on both sides. Use **Select Topstitching** to click a row and edit its
name, offset, rows, spacing, stitch length, gap, thickness and color. Lengths
in this panel are millimeters. Delete removes the selected stitching.

Outline offsets go into the cloth. Internal offsets are positive to the left
of the edge's direction and negative to its right; additional rows continue
on that side. Rows stop at cloth boundaries and holes. Applying garment size
scales the offset and row spacing while keeping the thread dimensions.

Thread is a separate child mesh on the front of the simulated or finished
cloth. Its material can be replaced in the Topstitching panel and is kept
when geometry updates. Thread hides during simulation and returns when it
stops. Sansar bakes flat topstitching color above prints and graphics; **Texture Size** sets its detail.

## Zippers

Select a seam in the Pattern Editor and choose **Add Zipper** in the **Seam**
panel. **Closed** sets how much of it is zipped, from 0 to 1, starting where the
seam starts. **Flip** zips it from the other end instead. Width and color change
the teeth and the pull. Simulate again after changing **Closed**: the zipped part
is sewn and the rest hangs open. The zipper stops at the nearest cloth point, so
a smaller particle distance follows **Closed** more closely.

The teeth are one separate object that follows the draped cloth and the finished
mesh, and hides while Simulate runs. Its material can be replaced. Sansar export
leaves the teeth and pull out. To join two pieces across a zipper, choose
**Remove Zipper** first.

## Buttons and buttonholes

Choose **Add Button** or **Add Buttonhole** in the Pattern Editor toolbar and
click inside a piece. **Select Buttons** selects with a click, Shift click or a
box. Drag to move, press R to turn a buttonhole, Shift D to duplicate and Delete
to remove. The **Buttons and Buttonholes** panel edits position, size, turn and
color, with lengths in millimeters, and spaces three or more parts on one piece
evenly.

Select buttons and buttonholes and choose **Fasten**. They are paired in piece
order, then from the bottom of each piece to the top, and the result lists parts
that were left out. A fastened button is drawn on its buttonhole when the two are
within 3 cm of each other, and otherwise on its own piece. Fastening only changes
the look so far; it does not hold the cloth together in a simulation yet.

Buttons and buttonholes move with pattern edits and keep their size when the
garment is resized. One that ends up outside its piece is removed. Deleting a
piece or turning it off unfastens its buttons. Parts of one color share a
material, which can be replaced. Sansar export leaves buttons and buttonholes
out and says so.

## Exporting to Sansar

Once a garment has a draped 3D shape with closed seams (within 4 mm), choose
**File > Export > Sansar Garment (.glb)** or use the **Sansar Export** panel in
the 3D View sidebar's **DesignBlender** tab. The exporter welds sewn edges,
packs pattern coordinates into non-overlapping corner rest and UVs, selects a
Sansar fabric preset, rotates `-Y`-facing garments 180 degrees around Z to face
Sansar's `+Y` forward axis, and verifies the resulting GLB before writing it.

Fabric prints, tint and placed graphics are baked into one opaque image shared
by the garment's fabric sections. Each section keeps its fabric roughness.
Choose **Texture Size** (1024, 2048 by default, or 4096) when the garment has
images; export reports pixels per centimeter. Missing images and custom
materials fall back to the fabric color with a message. In v1 the texture
shows on both faces, so graphics also appear inside the garment.

## Pleats

In the Pattern Editor, select one straight open internal line attached to the
outline at both ends. Choose **Pleat** in the **Shape** panel or its right-click
menu. Depth adds twice that much cloth for a knife pleat, four times for a box.
The folds are pressed flat (180 degrees). A box has a front central panel;
Flip makes an inverted box.

Looking from the line's start toward its end, the piece opens to the right;
Flip opens to the left. Repeats run in the same direction. Spacing is the
finished distance between pleats, so pattern pitch includes the added cloth.
Spacing must be at least depth plus 3 mm for knives, or twice depth plus 3 mm
for boxes, so neighboring folded layers have room. Count is limited to 100.
A repeat that leaves the piece or touches another line or hole refuses the whole edit.
Turn off symmetric editing first; shape-linked mirror partners follow the edit.

**Sew pleat ends** closes Start by default, with End and Both also available.
The settings show Start's pattern-table X and Y coordinates; the selected
line's arrow points toward End. Existing seams and held attachments skip the
added cloth and keep their original sewn or held length, even with sewing off.
Graphics keep their rectangular frame and follow the side holding their center.
Slanted and curved outlines currently get straight gap edges, without trimming
for the folded outline.

Placed cloth keeps its existing drape. The new cloth starts folded with up to
3 mm between layers, including at sewn ends; sewing pulls those ends together.
The old front stays in place away from the joining crease. A plain internal
line at a knife pleat's return keeps triangles on each side of that crease.
Narrow folds keep a fine enough mesh even when the particle distance grows;
1 cm sewn pleats work at the default 10 mm. Contacts with other cloth refuse
the edit. Unplaced pieces keep the folds in their pattern and can be placed
later. One undo restores the pattern and its previous 3D shape.

## Development

Requires Blender 5.3 or newer. Run every test with:

```sh
scripts/test.sh
```

Simulation also needs the native solver, built with `scripts/build_native.sh`.
Its tests are skipped without it. See [native/README.md](native/README.md).

The interactive tools have their own tests, which open a Blender window and
send it simulated mouse and key events:

```sh
scripts/test_ui.sh
```

Set `BLENDER` to the Blender executable if it is not in the default macOS
location. See [CONTRIBUTING.md](CONTRIBUTING.md) for the layout, workflow and
clean-room rule.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attributions.
