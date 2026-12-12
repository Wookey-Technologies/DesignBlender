# Fold cloth in 3D

A collar should start turned down before draping. Folding changes the cloth's
current 3D shape and sets the same angle for simulation. The flat pattern stays
available for cutting and editing.

## Fold a placed piece

1. Place the cloth in 3D and stop simulation. Draw an open internal line from
   one outline edge to another, or use a seam between two placed pieces.
2. Choose **Fold** in the 3D View toolbar. Its blue paths are internal lines and
   seams. Click a path to select it; **Shift-click** adds another path.
3. Drag the path, or drag the cloth beyond a selected path. The smaller side
   moves by default. **F** changes sides; grabbing the other side of the cloth
   also chooses that side.
4. Type an angle in degrees while holding the fold. **90** makes a right angle;
   **180** folds the cloth back on itself. A minus sign reverses direction.
   **Ctrl** snaps a drag to 15° steps. Press **Enter** to confirm a typed angle,
   release the mouse to confirm a drag, or **Esc** to cancel.

![A right-angle fold preview in Blender. The highlighted line is the hinge.](images/fold-preview.jpg)

You can also select a line or seam in the Pattern Editor or use the 3D
**Selection** tab. In the line or seam controls, set **Fold Angle** and
**Fold Direction**, and click **Fold in 3D**. Its dialog lets you type an exact
angle or choose **Fold Other Side** before folding. Zero returns
the cloth to flat. Mountain makes a ridge on the front of the cloth; Valley
makes a groove. The angle controls alone set the crease for the next simulation;
**Fold in 3D** moves the cloth now. The button also advances the fold in steps;
**Esc** cancels before committing it. To change a completed fold, run Fold
again. Blender's Adjust Last Operation (**F9**) is unavailable for this tool.

If you edited the cloth mesh's topology in Blender, reset its placement before
using the interactive fold controls. Reset replaces those mesh edits.

Everything sewn beyond the line moves with it. For a two-layer collar, select
both layers' fold lines together. If another piece joins both sides of the
fold, the tool asks for that piece's line too. Closed lines, holes, and lines
that stop inside a piece cannot act as hinges. Fold nested hinges one at a time.

The preview stops when it meets the body or other cloth and names the blocker.
Large folds advance in small steps while Blender stays available. Confirming
waits for those checks to finish; **Esc** cancels while they run.
Move the cloth to make room, then fold again. Clear an existing crossing before
folding. Folded layers keep space for the fabric thickness, including at 180°.
The operation, its angle, and its 3D shape undo together in one step.

Save the Blender file to keep the folded shape. Pattern edits carry the current
shape in the same way as a drape. **Placement > Reset** restores a fold when
both sides of its seam and all the pieces that move with it are reset together.
Resetting only part of a sewn assembly leaves that part on its placement; reset
the whole assembly to restore its fold. Deleting a fold line leaves the current
3D cloth available, without adding an invisible hinge. A saved starter remembers
which lines were folded and which side moved, and folds them again when loaded.
Separate folds replay in the order they were made. Folded starters also keep
their curved guide placements, so a collar stays turned down after loading.
If the body or cloth blocks a restored fold, loading or Reset warns you and
sets its simulation angle to the angle reached. Move the obstacle and fold
again to reach the original angle.

Folding works on free or guided cloth, in any orientation.
