# Make three colorways

1. Drape your garment and open **Colorways** in the Pattern Editor sidebar.
   Rename **Base** to **Ocean**. In **Fabric**, choose a fabric and set its color,
   texture, texture width and roughness. You can edit its material in the Shader
   Editor too.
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
recording. A changed drape, pattern, face choice or quad size needs **Use Frame
as Drape** before a shape rebuild. Hand-replaced materials remain in their slots.

Save the Blender file to keep all looks and their materials. A saved starter
also has a companion `.looks.blend` file; move both files together.
