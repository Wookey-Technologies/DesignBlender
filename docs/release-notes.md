# DesignBlender 0.1.0

DesignBlender's first release lets you draw a flat pattern, sew it and
try it on an avatar in Blender. Save the `.blend` file to keep the pattern,
seams, fabrics and drape editable.

## Install

Use **Blender 5.3 or newer** on an **Apple Silicon Mac** (macOS 13 or later)
or **Windows x64**. Each zip includes the cloth solver for that platform.

Follow [Install from Disk](../README.md#install-from-disk), then
[drape your first T-shirt](../README.md#drape-a-t-shirt).

## Make a pattern

- Choose from ten built-in starters, including a T-shirt, trousers, a
  [button-front shirt](guide/shirt.md) and a [hooded jacket](guide/hooded-jacket.md).
- Click **Open Garment Workspace** to see the **Pattern Editor** beside
  the 3D view. Draw your own pieces or [trace a paper pattern](guide/trace-a-picture.md).
  Shape the pieces with darts and pleats, then pair the edges you want to sew.
- Make [several sizes](guide/three-sizes.md), print a full-size pattern
  or turn the drape into a finished mesh with smooth edges and thickness.

## Sew and try it on

The Sansar team provided the poseable **Male** and **Female** mannequins.
You can also [dress your own avatar](guide/any-body.md), human or otherwise.
Try **Around Body** to wrap a band around a tail, or place pieces by hand.

Click **Simulate** to sew the edges together and let the cloth settle under
gravity. Use **Fit Map** to see where the fabric stretches. To try the
garment on another mesh, select it and use [Move to Body](guide/reference.md#move-to-body).
You can keep the same size or scale the pattern to the new body. Check the
placement and simulate again.

Choose from [30 fabrics](guide/reference.md#fabric-and-graphics). Change
**Grain** on a piece to control which way the fabric stretches and
bends. Adjust **Buckling** for round folds like jersey or crisp creases
like denim.

Add [wind](guide/wind-and-tacks.md) to see a skirt blow sideways. For a
[moving body](guide/reference.md#moving-bodies), drape the garment first,
then use **Simulate Animation**. Scrub the timeline to inspect each pose.
Keep the cache folder beside your `.blend` file when you move the project.

## Check and export

Run **Check Garment** to find open or twisted seams and places where cloth
passes through itself or the body. Inspect the orange marks in the 3D view,
fix the pattern or placement and simulate again.

[Sansar V3 export](guide/reference.md#sansar-export) writes the simulated
cloth to a `.glb` file. It keeps fabrics, grain, folds, layers and elastic.
Buttons and hardware follow the cloth as rigid meshes by default. You can
bake any of them into the cloth textures. Fastened buttons keep their
stitches in both modes. Zipper parts and the finished mesh stay in Blender.
We haven't tested v3 garments in the Sansar client.

The [agent CLI and Python API](guide/agents.md) can build, fit, check and
export garments in background Blender. The zip includes the API. The
command-line launchers are in the repository's `scripts` folder.

## Known limits

- Detailed clothing on moving bodies can take seconds per frame. Try
  **Preview** or increase **Particle Distance** while testing the motion.
- Deep knee or elbow bends can trap cloth inside a limb, even after it
  straightens. Check the frames after a crouch as well as the bend itself.
- In rare poses, raising just one arm can lift the **Shirt** hem on that
  side. On Windows, a jacket fold can slip under a shirt's armhole when
  the shirt is set to **Keep Still**.
- With gravity off, a full lined skirt can stop sewing with a small gap at
  32 mm particle distance. Try the default spacing or 28 mm and check again.
- Arms touching the torso can block a side seam. Leave space under the
  arms and place the pieces outside the body before starting again.
- macOS may block the [unnotarized solver](../native/PACKAGING.md#macos-distribution-check).
- There is no Linux build for 0.1.0.

## Report a problem

Check [Troubleshooting](guide/troubleshooting.md) for the message you saw.
If you're still stuck, open **Issues > New issue** in the DesignBlender
repository on GitHub. Include your operating system, Blender and DesignBlender
versions, the starter or pattern, steps to repeat the problem, what you
expected and what happened. Include the exact message or a screenshot.
For animation, give the frame number. A small `.blend` file you can share
publicly helps us try the same steps.
