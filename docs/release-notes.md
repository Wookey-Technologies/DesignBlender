# DesignBlender 0.1.0 (draft)

Make clothes in Blender, from the first flat pattern to a fitted mesh.
Draw pieces in the Pattern Editor, sew their edges and watch the cloth
drape in the 3D Viewport. Try one of 30 fabrics, check where the cloth
stretches and adjust the pattern. Save your work in the `.blend` file so
you can return to the seams, sizes and fabrics later.

## Install

The first release targets **Apple Silicon Macs running macOS 13 or later**
and **Windows x64**. Use Blender **5.3.0 or newer**. We tested with **5.3.1**.
Choose the zip for your computer and follow [Install from Disk](../README.md#install-from-disk).
Each zip includes the cloth solver.

## Start with a pattern

In the 3D Viewport, press **N** and open **DesignBlender**. Under **Starters >
Add Mannequin**, click **Male** or **Female** to place a body at the 3D cursor.
The Sansar team provides both mannequins made from Sansar's AV2 reference avatars.

To use your own mesh, follow the [T-shirt setup](../README.md#drape-a-t-shirt)
to check its size and choose it in **Starters > Body**. With a garment active, use
**Simulation > Body** and expand **Starters > Add another garment**.
Pick **T-shirt** and click **Add**. Press **Simulate** to sew the pieces
and let the shirt settle. Click **Open Garment Workspace** to see the flat
pieces beside the drape.

There are ten built-in starters.

- Try **Sleeveless Top**, **T-shirt**, **Trousers**, **Poncho**, **Cape**,
  [**Hooded Jacket**](guide/hooded-jacket.md) or the
  [**Shirt**](guide/shirt.md) for an automatic fit on a human figure.
- Use **Around Body** with **Tube**, **Scarf** or **Skirt** to measure a
  section of a mesh by dragging along it. Try a tube on a
  [four-legged form](guide/any-body.md). **Manual at Cursor** lets you
  arrange pieces yourself for other shapes and poses.

Sansar export keeps the Hooded Jacket's **Patch Pockets** and the Shirt's
**Chest Pocket**. The [stitches along the sides and bottom](guide/reference.md#pockets-loops-and-linings)
keep the layers separate and leave the opening free.

Each fastened button on the [Shirt](guide/shirt.md) becomes one stitch.
The cloth can move between buttons. Cloth tacks also become stitches,
including the four that hold the collar down. The file keeps their thread
length, though Sansar's current client pulls them fully closed.

You can also [trace a paper pattern](guide/trace-a-picture.md), make
[several sizes](guide/three-sizes.md), print a full-size PDF or create a
finished mesh with smooth edges and thickness.

## Export to Sansar

Check which way the front faces in Blender. If it faces sideways, align the
body and garment with **+Y** or **-Y** first. Run **Checks > Check Garment**
on the drape, close any open seams and choose **File > Export > Sansar
Garment (.glb)**. Set **Garment Faces** to the direction you checked.
Choose **+Y** for the [practice T-shirt](../README.md#try-it-on-a-simple-form).
The default **-Y** rotates the export half a turn.

DesignBlender writes a Sansar v2 GLB using the simulated cloth. The file
keeps each piece's fabric, folds, layers, pressure, elastic and held bands.
Finished Mesh smoothing and thickness
stay in Blender, along with the visible buttons, buttonholes and zipper parts.
We haven't tested importing or wearing these garments in the Sansar
client. See the [export guide](guide/reference.md#sansar-export)
for limits and [sample garments](../test-garments/README.md) for examples.

## Known limits

- **Fit.** On the Shirt, check the collar and button band even after the
  seams close. Raising just one arm can lift the hem on that side
  ([#269](https://github.com/Wookey-Technologies/DesignBlender/issues/269)).
  Folded bands on very small garments can fail to sew
  ([#230](https://github.com/Wookey-Technologies/DesignBlender/issues/230)).
- **Motion.** Drape can vary between computers, especially with layers or
  moving bodies ([#258](https://github.com/Wookey-Technologies/DesignBlender/issues/258)).
  Watch for a lining flashing through the outer cloth
  ([#261](https://github.com/Wookey-Technologies/DesignBlender/issues/261))
  and cloth caught inside a knee or elbow after a deep bend
  ([#270](https://github.com/Wookey-Technologies/DesignBlender/issues/270)).
  Detailed clothes can be slow to animate. Try a larger **Particle Distance**
  for a first pass ([#260](https://github.com/Wookey-Technologies/DesignBlender/issues/260)).
- **Installation.** macOS may block the [unnotarized solver](../native/PACKAGING.md#macos-distribution-check).
  Installation on a Windows PC without build tools still needs verification
  ([#149](https://github.com/Wookey-Technologies/DesignBlender/issues/149)).
  Linux support ([#262](https://github.com/Wookey-Technologies/DesignBlender/issues/262))
  and a Blender extensions site listing ([#35](https://github.com/Wookey-Technologies/DesignBlender/issues/35))
  are outside this release.
