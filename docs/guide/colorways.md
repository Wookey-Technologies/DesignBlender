# Make three colorways

1. Drape your garment and open **Colorways** in the Pattern Editor sidebar.
   Rename **Base** to **Ocean**. In **Fabric**, choose a fabric and set its color,
   print, texture width, roughness and metallic. Expand **Surface Images and Back** to
   add a [scanned weave or lining](reference.md#scanned-fabrics-and-linings).
2. Click **New**, name the copy **Rust**, and change its fabric and part colors.
   Select a graphic to choose another image or turn off **Show in this Colorway**.
3. Make another copy named **Winter**. Click the three names to compare them.
   The **Editing** label tells you which look you are changing. The cloth stays
   in exactly the same place. Changing a size keeps your chosen colorway.
4. To give every look the active fabric's current material and color, click
   **Use in All Colorways**. Later edits can still differ between looks.
5. In the 3D sidebar, choose a **Colorway** under **Finished Mesh** and create it.
   This mesh keeps its choice while you compare other looks. Update with another
   choice to change it. Under **Sansar Export**, choose one look or **All Colorways**
   to write a separate GLB for each. Export does not switch the editing look.

A finished mesh can change colorway even after **Simulate Animation**. Choose
the new look and click **Update Finished Mesh** at any frame. This changes
materials without moving vertices, copying bone weights or changing the
recording. To change the faces or quad size for a recording, use
[Follow Animation](reference.md#follow-animation) again. For a single pose,
choose **Use Frame as Drape** before rebuilding. Hand-replaced materials
remain in their slots.

Save the Blender file to keep all looks and their materials. A saved starter
also has a companion `.looks.blend` file; move both files together.
