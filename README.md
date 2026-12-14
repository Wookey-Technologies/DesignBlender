# DesignBlender

DesignBlender is an open-source garment design add-on for Blender. Start with
a ready-made pattern or draw your own, drape it on a body and adjust the fit.
Save the editable garment in your Blender file, print the pattern or export a
garment for Sansar.

## Install from Disk

Use **Blender 5.3 or newer**. In this repository on GitHub, open
**Releases > 0.1.0 > Assets** and download the zip for your computer.
Keep it zipped. Both downloads include the cloth solver and two mannequins.
Skip GitHub's **Source code** archives.

| Computer | Download |
| --- | --- |
| Apple Silicon Mac, macOS 13 or later | `designblender-0.1.0-macos-arm64.zip` |
| Windows x64 | `designblender-0.1.0-windows-x64.zip` |

1. In Blender, open **Edit > Preferences > Get Extensions**. If prompted,
   you can choose **Continue Offline**.
2. Open the down-arrow menu to the right of **Repositories** and choose
   **Install from Disk**.
3. Select the zip, leave **Enable on Install** checked and confirm.
   Close Preferences.
4. In the **3D Viewport**, press **N** to open the sidebar. Click the
   **DesignBlender** tab to find the panels. If the tab is missing, enable
   **DesignBlender** in **Edit > Preferences > Add-ons**.

See the [0.1.0 release notes](docs/release-notes.md) for features and limits.
Apple hasn't notarized the Mac solver. If macOS blocks it, see the
[Mac packaging notes](native/PACKAGING.md#macos-distribution-check).

## Drape a T-shirt

Start in **Object Mode** in a new scene. Delete the default cube so you can
see the shirt. Check that **Scene Properties > Units > Unit Scale** is
**1.0**. Open **DesignBlender** in the 3D View sidebar.

1. In **Starters > Add Mannequin**, click **Female** or **Male**. The
   mannequin stands at the 3D cursor and becomes the **Body**.
2. In **Starters**, choose **T-shirt** and click **Add**. The front,
   back and four sleeve pieces appear around the body.
3. In **Simulation**, leave **Gravity** and **Stop When Settled** on.
   Click **Simulate**. Wait for **Settled** and **All seams are closed**.
4. Run **Checks > Check Garment**. Orbit around the shirt, inspect any
   [reported problems](docs/guide/troubleshooting.md) and save the editable
   garment in your `.blend` file.
5. Once the seams are closed and any crossings fixed, choose
   **File > Export > Sansar Garment (.glb)**. Set **Garment Faces** to
   **-Y** for either mannequin in its starting pose. Choose a filename
   and click **Export Sansar Garment**.

### Use your own body

If your scene uses a different **Unit Scale**, save a copy first. In the
copy, set it to **1.0** and resize the body and rig together to keep their
original dimensions in meters. Changing Unit Scale alone leaves the coordinates
unchanged. A 170-unit body at **0.01** should measure **1.70 m** after conversion.

Choose your mesh in **Starters > Body**. For automatic fit, try a standing
figure with the arms clear of the torso and the legs apart. With a garment
active, choose **Simulation > Body**, then expand **Starters > Add another
garment** (**Add garment** in a narrow sidebar).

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

Automate draping and export with the [agent CLI and Python API](docs/guide/agents.md).

Sansar export has not been tried in the Sansar client. DXF files from other
programs are untested.

## Development

To build a zip from source, use Blender 5.3.1, CMake 3.24+ and a C++17
compiler. On Apple Silicon, run `scripts/package.sh` from the repository root.
On Windows x64, follow the [Windows build notes](native/WINDOWS.md) to run
`scripts\package.bat`. The first build downloads Eigen. The scripts test the
zip before saving it in `dist/`. See [CONTRIBUTING.md](CONTRIBUTING.md) for
the workflow and tests.

## License

DesignBlender code is licensed under [Apache-2.0](LICENSE). The mannequins,
fabric pictures and male collision test mesh are released under
[CC0-1.0](licenses/CC0-1.0.txt). See [NOTICE](NOTICE) for credits and
third-party licenses.
