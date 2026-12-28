# Troubleshooting

[Guide contents](README.md) · [Tool reference](reference.md)

Save a copy of the Blender file before trying a large change. Stop simulation
before changing patterns or placing pieces again. Undo can recover a bad edit
or the shape before a simulation run.

## Finding tools and selecting the right thing

| Symptom or message | What to do |
| --- | --- |
| No DesignBlender controls | Enable the add-on. Use Pattern Editor for flat tools and **3D Viewport > N > DesignBlender** for draping. |
| A panel is missing | Press N and open Pattern. Selected Item stays below Garment and edits the selected piece, point, edge or seam. Fabric and Details have their own tabs; physical coefficients are under Fabric behavior. |
| **Create or choose a garment first** | Choose the garment in Garment, or draw a new piece in the Pattern Editor. |
| Clicking a toolbar icon changes nothing | The icon selects a tool. Move onto its canvas and use it there. Watch the status bar for the next step. |
| Placement moves an unexpected piece | Check **Selected pieces (count/names)** above the placement actions. Whole-piece Pattern Editor selection takes precedence. Click **Choose Piece** there to clear it and use the list, or select the pieces you want in the Pattern Editor. Point and edge selection does not override the list. |
| Undo restored the shape but not my selection | Selection is separate. Select the required items again. |
| A typed movement goes the wrong way | With **X** or **Y**, type a signed distance: positive follows the positive pattern-table axis and negative follows the negative axis. Without a constraint, move the pointer toward the intended side before typing. |

## Drawing and shaping messages

| Message or problem | What to do |
| --- | --- |
| **Unlock the picture first** | Click the lock beside the picture's name in Reference Pictures. |
| **Blender can't read this picture** | Save it as PNG or JPEG. Phones often save photos as HEIC, which Blender can't open. |
| **Picture file not found** | The image file was moved or deleted. Click the folder button below the message to find it again; the picture keeps its place and size. Packing images into the Blender file avoids this. |
| A photo comes in sideways | Choose the **Pictures** tool, press **R**, type `90` and press **Enter**. |
| **Mark the four corners of a rectangle** | Two corners are too close together, or three lie on one line. Click near a wrong mark to move it. |
| **A piece needs at least 3 corners** | Add another corner before Enter. Esc discards the unfinished piece. |
| **The outline crosses itself** | Backspace removes the last corner. Continue around the outline in order without crossing an earlier edge. |
| **Two corners are at the same place** or an edge shrinks to nothing | Separate the corners, or cancel the edit. Zoom in before placing short edges. |
| **Both ends of the line must be attached to the piece outline** | For Cut, Slash and Spread or Pleat, draw an open internal line from one outline edge to another. Snap its ends onto those edges. |
| A line touches or crosses another line or hole | Move or delete the conflicting detail, or use a smaller edit. Holes cannot contain other internal lines. |
| **Reduce the particle distance…** | Decrease Particle Distance (mm), then retry. A coarse cloth mesh can miss a tight curve or a narrow gap. Smaller spacing costs more simulation time. |
| A dart tip leaves the piece | Reduce its depth or start farther from a corner. The entire dart must fit in the cloth. |
| Pleat refuses the line | Select one straight open internal line, with both ends on the outline. Disable Edit Symmetrically and stop simulation. |
| Pleat asks for more spacing | Use the minimum in the message, reduce Depth or reduce Count. Spacing is the finished distance, before the extra folded cloth is added. |
| **The folded pleat touches other cloth…** | Reduce Depth or separate the placed cloth. The edit is refused before changing the drape. |
| Join Pieces refuses a seam | Enable it, remove any zipper, and use whole continuous outline edges on separate pieces. Their flat lengths and shapes must match closely. A ring or overlap cannot be joined. |
| Seam allowance names a bad edge | Reduce its allowance or simplify the corner. Zero gives that edge no allowance; the arrow restores the piece value. |

## Placement and simulation

| Message or problem | What to do |
| --- | --- |
| **Switch to Object Mode first** | Leave Blender Edit Mode before Simulate or export. |
| **Set Scene Properties > Units > Unit Scale to 1.0** | [Convert the body and rig in a copy](../../README.md#use-your-own-body) and verify their size in meters. Unit Scale alone leaves the coordinates unchanged. The pattern Unit controls how flat lengths are entered and shown. |
| **Place at least one piece in 3D first** | Select pieces and use Placement > Place Free, or a guide's Front/Back button. |
| **…more than two cloth edges are sewn together in the same place** | Remove one of the named pieces' seams there, or sew one piece to an internal line drawn beside the edge. |
| **Left out because they are not placed: …** | Place the named pieces. If the omission is intentional, read the resulting garment carefully before export. |
| **Choose a body, turn on the floor, or turn off gravity** | Choose the collision mesh in Body. For a body-free experiment, use Floor or turn Gravity off. |
| **No body is selected…without holding its marked bands** | Choose Body before relying on attachments. |
| A body repair message appears | The add-on prepared a collision surface for openings, overlapping parts or sheets. It leaves the visible body alone. Inspect the result. If a named part cannot be repaired, simplify or repair that body mesh. |
| Body cannot enclose a volume, or an older version reports **invalid solid signed volume** | The add-on corrects inward normals on its collision copy. If a part still fails, enter the reported world **XYZ** coordinates in meters under **View > 3D Cursor** in the sidebar to locate it. Work on a duplicate. In **Edit Mode**, use **Select > Select All by Trait > Non-Manifold** to find open or shared edges. A closed part crushed flat can pass that check. Look near the cursor for overlapping faces. Remove duplicates, fill unintended holes and press **A**, then **Shift+N** to recalculate outside. For a sheet, try **Solidify**. |
| **Preparing…** lasts a while | Body preparation and cloth setup can take time. Watch the step counter once running. Start with larger particle spacing while arranging the garment. |
| The garment falls away | Check Body, initial placement and the supporting seams. A top needs joined shoulders; a loose tube needs a wider body part below it or another hold. You can also hold it up with [pins](reference.md#pins). |
| **Cloth inside the body** | **Manual at Cursor** checks the new pieces. **Simulate** checks each moving garment after sewing offsets, so a pocket may need extra space. Stop if running. Use **Place Piece** in the 3D View to drag each named panel outside the skin. To move everything together, use **Select Whole Garment** before **G**. Inspect the placement from several angles with **Check Garment**. |
| A seam twists the cloth | Stop. Use Select Seam and F to reverse the pairing, or delete and sew again. Click near the two ends that should meet. Reset placement if the drape is already tangled. |
| A seam will not close | Check whether it is enabled, whether a zipper leaves it open, whether the flat lengths match and whether cloth must pass through the body to reach it. Place the pieces closer together and outside the body. |
| One side seam stays open next to an arm | Something is in the way. Leave real space between the arms and the body, or move the pieces so the seam can close. Arms that touch or merge with the body block the cloth. One blocked seam also keeps the other seams from locking together. |
| **Stopped closing at …** | The named seam has stopped making measured progress. Its colored gap lines show where. Something may be in the way: move the pieces, pull the cloth by hand, or leave more space between body parts there. The message clears when sewing moves again. Changing Gravity, Fit or a pin gives it time to respond before measuring again. |
| **Failed** with a seam ID and **sewing stopped closing** | Sewing stopped automatically because no remaining join was closing. Inspect the saved cloth at the named seam. Check the paired ends, space around the body and any reported length difference. Correct the placement or pattern before simulating again. This can happen even with **Stop When Settled** off. |
| Gap lines disappeared after editing | Sewing feedback belongs to the shape that was simulated. Simulate again after editing or transforming it. Lines disappear at or below the sewing limit, usually 2 mm and less for [very small garments](reference.md#very-small-garments). The open part of a zipper has no lines. |
| The cloth is coarse or angular | Reduce Particle Distance (mm) and simulate again. Finished Mesh's Density smooths the visible surface but does not add simulation detail. |
| Simulation will not settle | Read Check Garment. Look for open seams, stretched cloth and trapped folds. You may click Stop when the shape looks right; this keeps it, but does not mean it passed checks. |
| **A cloth triangle is too small** | Check for collapsed faces. Try increasing Particle Distance on the affected piece. The message gives the minimum area in mm². |
| **A body triangle is too small** | Repair tiny faces on the body used for collisions or choose a simpler body mesh. Cloth spacing does not change the body. |
| **Failed** after one or more steps | Read the reason in the Simulation panel. The saved cloth is checked automatically. Use **Check Current Cloth** to check again and **Show Crossing** when a crossing is located. **Undo** restores the shape before the run. Or select affected pieces, use **Placement > Reset**, and place them outside the body before simulating again. Check pins and let the seams close before fitting. Face numbers in Blender's log refer to the solver mesh. |
| **Stopped because the body changed** | Finish the body move or pose first, check placement, then start another run. Keep the body still during draping. |
| **Stopped because the garment changed** | A pattern or garment change ended the run. Finish the edit, inspect the starting shape and restart. |
| Garment scale is uneven, negative or has a scaled parent | Use equal positive Scale values on the garment parent object. Remove scaled parents or shear. Use Apply Size to Pattern for garment resizing. |
| No cloth solver is available, or a library cannot load | Check that the installed zip matches your computer. See [Install from Disk](../../README.md#install-from-disk) and the [packaging notes](../../native/PACKAGING.md). |

## Fit and appearance

| Symptom or message | What to do |
| --- | --- |
| Fit is gray | Start Simulate. Disable Stop When Settled beforehand if it ends too quickly for editing. |
| **Fit: at …, going to …** | The first size is the one reached; the second is your request. Wait while they differ. If the tight message appears, give the cloth more room or edit the pattern. |
| Fit returns to 100% after stopping | This is expected. The reached size was saved to the pattern. The next run starts from that size. |
| **The garment is tight at …** | Shrinking reached its stretch limit. Increase Fit for more room, or edit the affected pattern area after stopping. Do not keep shrinking to force trapped cloth through the body. |
| Fit colors are missing | Open **DesignBlender > Fit Map**, choose a map, turn Viewport Overlays on and leave Edit Mode. Any saved drape works, including after opening a file or Undo. Simulate first only if there is no drape. |
| Distance colors lag while the cloth moves | The last completed colors follow the moving cloth while the next measurement runs. Stop and let it catch up before judging the final gap. **Updating fit map…** appears only before the first measurement. |
| Distance asks for a body, or differs from the visible skin | Choose the current **Body**. Distance uses the same repaired collision surface as Simulate, including caps and thin shells. Purple means inside, pale means zero and orange means a gap. |
| Stretch changed after editing the pattern | Fit Map keeps the rest coordinates saved with the drape and applies the document's current grain and Shrinkage. Elastic is a separate pull and does not shorten the fabric rest size. Rebuild or simulate when the drape should follow the new pattern. |
| A frozen piece did not move with Fit | Frozen shapes stay fixed during the run. Their patterns still resize when it stops. Use Active to simulate them. |
| Lace looks solid | Put a grayscale image in **Opacity**. Use **Preview Cutouts in Solid** or switch to Material Preview. Check the back opacity if Thickness is on. |
| Fabric looks gray | Switch the viewport to Material Preview. Check the piece's Fabric assignment and the chosen fabric's Color. |
| A fabric control is disabled | A replacement material may not have the nodes that control needs. Use a generated fabric material if you want the panel to control the look. |
| Images are missing | Restore the image files or select loaded replacements. Pack images when saving a portable .blend. Export warnings identify appearance fallbacks. |
| Thread, teeth or buttons vanish during Simulate | Surface details hide during simulation and return when it stops. |
| Buttons do not hold the front closed | Select each button and its buttonhole and click **Fasten**, then simulate again. Both pieces must be placed and not Off. |
| A pin does not hold | Check that the pin is enabled and its piece is Active. Place the cloth outside the body before simulating. Drag a spot to move its target. For an area, remove the pin and draw it again. Reduce Particle Distance if a narrow patch has too few cloth points. |
| Graphics appear inside the exported garment | Sansar shares the front fabric and artwork between both faces. For a separate lining, use a finished mesh with Thickness and bake a game asset. |

## Checks, finished mesh and files

| Message or problem | What to do |
| --- | --- |
| **Checks out of date** | Run Check Garment again. Old results do not describe the current garment; they are dimmed under **Previous Check**. |
| Finished Mesh says **Partial finish** | The displayed count of open seams was left unwelded when the finish was built. Use **Check Garment**, close those seams in the simulated cloth, then **Update Finished Mesh**. |
| A check says **not checked** | Supply the missing input, such as Body, and check again. It is not a pass. |
| **Inside body**, **Body crossings** or **Cloth crossings** finds vertices | Use its selection icon to inspect the orange mark. Body crossings can occur between cloth points. Return to Object Mode, fix the placement or pattern and simulate again. |
| Simulate names crossing pieces or a crossing with the body | Click **Show Crossing** to select and frame the mark. Move the cloth apart in 3D or place the pieces again, then simulate. This also applies after editing a draped pattern. |
| **Cloth crossings** finds triangles along a seam before the first drape | Simulate anyway. It opens overlaps of a fraction of a millimeter beside seams. If they are deeper, it names the crossing pieces instead. |
| **Open seams** finds gaps | Let sewing finish. Check pairing, enabled state and zipper closure. Unsewn necklines and hems are intentional openings; this check concerns sewn paths. |
| **Seam lengths** finds a difference | Decide whether you intended gathering. Otherwise adjust the longer or shorter flat edge before sewing. |
| **Inside-out seams** finds a problem | Inspect the pairing and which face is outward. Reverse a wrongly paired seam and reset tangled placement. |
| **Older than the simulated shape** | Click Update Finished Mesh after stopping. |
| Finished mesh still follows the previous body | Choose the new Body, place and drape the cloth for it, then use **Rebuild for Chosen Body**. Confirm the replacement; hidden **Before Body Change** copies keep the old finish and hand edits. |
| **This changes the shape. Use Frame as Drape** | Click **Follow Animation** to finish every recorded frame or **Use Frame as Drape** to keep one pose. **Update Finished Mesh** can still change only the colorway. |
| The finished mesh stopped following | Click **Follow Animation** to replace a lost finish or detail. If the cloth recording is missing or damaged, restore its original PC2 in the cache folder beside the .blend first. If the cloth is out of date or you cannot restore the file, simulate again. |
| **Finished triangles** or export reports a crossing on the finish | Choose **Show > Finished** and run **Check Garment**. Look for the orange marks on the named object. Adjust hand edits there. For a new body or pose, drape again before updating or rebuilding the finish. Use closer particle spacing around tight bends. |
| Export reports a crossing on a game level | In **Game Asset > Show**, choose the named level, such as **LOD0**. Inspect the area near the reported world coordinates. Check Garment marks the drape and finish only. For glTF, apply any modifier that corrects the fit on the level before exporting again. |
| Finished mesh reports open seams left unwelded | Fix and close those seams in the simulated garment, then update. Smoothing is not a way to close them. |
| **…is still open (…mm gap, maximum is …mm)** on Sansar export | Watch Sewing and the colored gap lines. Simulate until all seams close, check it, then export again. Open seams export as stitch pairs. A group of points can still be too far apart to weld where several closed seams meet. The limit is normally 2 mm and less for [very small garments](reference.md#very-small-garments). |
| **A pocket looks detached** | [Pockets sewn to internal lines](reference.md#pockets-loops-and-linings) keep a small gap between the layers. Run **Check Garment** and look along the sides and bottom. If the pocket is on the wrong side, set its **Layer** above the panel for an outside pocket or below it for an inside pocket. With equal layers, move the pocket to the intended side first. Then use **On Sewn Lines** and simulate again. Leave the top free. |
| A fastened button pulls the wrong part of the cloth | The stitch joins the nearest cloth points. Check that the fronts overlap with the buttonhole on the outside. Try a smaller particle distance around a tight bend. To leave the button open, choose **Unfasten** and simulate again. |
| **Sansar's current client closes cloth tacks fully** | The file keeps the thread length. To preview a tight join in Blender, set [Length (mm)](wind-and-tacks.md#export) to **0** and simulate again. Body attachments always hold without slack. |
| Skin shows through the garment in Sansar | Raise **Body Gap (mm)** in **Sansar Export** and export again. Give outer layers a larger gap than the ones underneath. See [Sansar export](reference.md#sansar-export). |
| Lapels, hems or pockets tangle in Sansar | Turn on **Hold Without Stitches** in **Sansar Export**. Then check the export messages. One button, tack or seam that still has stitches is enough to bring the tangling back. |
| Too many Sansar parts | The file limit is 256 parts. Each 3D copy counts. Remove copies or set small details to **Baked**. [Check the garment default](reference.md#sansar-export). |
| Too many Sansar part triangles | **Part Budget** warns above 4,000 triangles per garment by default. The file limit is 10,000. Reduce **Button Sides** in **Sansar Export**. In **Hardware**, choose a **Light Mesh** or enter a **Triangle Target** below the cost per copy. Try 80 for a 148-triangle stud. Zero selects automatic detail. |
| **Sansar v3 requires at least 0.1 mm** | Check the named fabric's thickness. If you change it, simulate again. For thinner cloth, keep the Finished Mesh. |
| **This garment has no 3D shape yet…** | Place and simulate it before export. |
| Export reports too many particles or triangles | Increase particle spacing and drape again. Reducing Finished Mesh Density does not reduce the simulated export. |
| Imported pattern has the wrong size | Check DXF Fallback Unit (m) or SVG Pixel Size (m). Measure the result before sewing. DXF files from other programs are untested. |
| Imported pattern lost sewing or materials | DXF/SVG exchange flat geometry, not the complete garment project. Recreate those details, or open the original .blend. |
| **The pattern file exceeds 8 MB** | Export fewer pieces or simplify the source pattern. |

A checked GLB has not yet been tested in the Sansar client. Keep the Blender
source and treat client acceptance and wearing as a separate check.
