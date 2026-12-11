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
