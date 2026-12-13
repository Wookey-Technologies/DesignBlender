# DesignBlender

DesignBlender is an open-source garment design add-on for Blender. Start with
a ready-made pattern or draw your own, drape it on a body and adjust the fit.
Save the editable garment in your Blender file, print the pattern or export a
garment for Sansar.

## Install from Disk

Use **Blender 5.3.0 or newer**. We tested with **5.3.1**. The
[first release](docs/release-notes.md) is in preparation. When available,
download the zip for your computer from [Releases](https://github.com/Wookey-Technologies/DesignBlender/releases).
Choose the platform file under **Assets**. Keep it zipped. It includes the
cloth solver, so you can install it without a compiler.

| Computer | Download |
| --- | --- |
| Apple Silicon Mac, macOS 13 or later | `designblender-0.1.0-macos-arm64.zip` |
| Windows x64 | `designblender-0.1.0-windows-x64.zip` |

1. In Blender, open **Edit > Preferences > Get Extensions**.
2. Open the down-arrow menu to the right of **Repositories** and choose
   **Install from Disk**. You can choose **Continue Offline** if prompted.
3. Select the zip, leave **Enable on Install** checked and confirm.
4. In **Preferences > Add-ons**, search for **DesignBlender** and make sure
   its box is checked. Close Preferences.

The Mac solver has an ad hoc signature and lacks Apple notarization.
If macOS blocks it, see the [Mac packaging notes](native/PACKAGING.md#macos-distribution-check).

## Drape a T-shirt

In an empty scene, press **N** in the 3D Viewport and open **DesignBlender >
Starters**. Under **Add Mannequin**, click **Male** or **Female** and skip
to step 3. The mannequin stands at the 3D cursor and becomes the **Body**.

For automatic fit on your own mesh, try a standing human figure with the
arms clear of the torso and the legs apart.

1. Open a scene with a body mesh in **Object Mode**. Check
   **Scene Properties > Units > Unit Scale**. Simulation needs **1.0**, with
   one Blender unit per meter. If the scale differs, save a copy first.
   Changing Unit Scale alone leaves the coordinates unchanged. In the copy,
   set it to **1.0** and resize the body and rig together. Check that both
   keep their original dimensions in meters. For example, a 170-unit body
   at **0.01** should measure **1.70 m** after conversion.
2. In the **3D Viewport**, press **N** and open **DesignBlender**. Choose
   the mesh in **Starters > Body**. If a garment is already active, choose
   **Simulation > Body** instead, then expand **Starters > Add another garment**
   (**Add garment** in a narrow sidebar).
3. In **Starters**, choose **T-shirt** and click **Add**. The front, back
   and four sleeve pieces appear around the body.
4. In **Simulation**, check that **Body** still shows your mesh. Leave
   **Gravity** and **Stop When Settled** on. Click **Simulate** in this panel.
   The timeline Play button is for animation.
5. Wait for **Settled** and **All seams are closed**. Orbit around the shirt,
   run **Checks > Check Garment** and save the `.blend` file.

For a different shape or pose, use **Manual at Cursor** and
[place the pieces yourself](docs/guide/any-body.md). The simulation accepts
open and multi-part bodies. Human guides are optional.

### Try it on a simple form

You can see a shirt sew itself together using just one stretched sphere.

1. In a new **General** scene, delete the cube. Leave the 3D cursor at the
   origin. Choose **Add > Mesh > Ico Sphere**. Press **F9**, set **Subdivisions**
   to **3** and keep **Radius** at **1 m**.
2. Press **N**. Under **Item > Transform**, set **Location Z** to **-0.1 m**
   and **Scale** X, Y, Z to **0.191**, **0.093**, **0.382**. Zoom in.
3. In **DesignBlender > Starters**, leave **Body** empty so the shirt starts
   at the cursor. Choose **T-shirt** and click **Add**.
4. Now set **Simulation > Body** to **Icosphere**. Leave **Floor** off because
   the form extends below zero. Click **Simulate** and watch the sleeves close
   and hang down the sides.
5. Wait for **Settled** and run **Checks > Check Garment**. If you
   [export to Sansar](docs/guide/reference.md#sansar-export), set
   **Garment Faces** to **+Y** for this shirt. The default **-Y** turns it
   backward.

## User guide

Start with the [guide contents](docs/guide/README.md), then make a
[sleeveless top](docs/guide/first-garment.md) or dress a
[non-human body](docs/guide/any-body.md).

The [tool reference](docs/guide/reference.md) covers drawing, shaping, sewing,
placement, simulation, Fit, fabrics, graphics, closures, cutting patterns,
finished meshes and Sansar export. See [troubleshooting](docs/guide/troubleshooting.md)
when a tool refuses an edit or a garment does not drape as expected.

Sansar export has not been tried in the Sansar client. DXF files from other
programs are untested.

## Development

To build a zip from source, use Blender 5.3.1, CMake 3.24+ and a C++ compiler.
The first build downloads Eigen. The builder tests the zip in a temporary
Blender profile before saving it in `dist/`.

| Platform | Build from source |
| --- | --- |
| Apple Silicon Mac | `scripts/package.sh` with Apple's C++ tools |
| Windows x64 | [Windows build and test](native/WINDOWS.md) |

See [packaging notes](native/PACKAGING.md) for the checks on each zip.
On macOS, set `BLENDER` to the Blender executable if it is outside the default
Mac location. Build the [native solver](native/README.md) before running the
core and Blender tests.

```sh
scripts/build_native.sh
scripts/test.sh
```

The interactive tests open a Blender window and send it simulated mouse and
key events. Use a private profile and temporary folder to protect **Recover
Last Session**.

```sh
scripts/with_blender_profile.sh scripts/test_ui.sh
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the layout, workflow and clean-room rule.

## License

DesignBlender is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE)
for the solver, third-party licenses and fabric picture credits.
