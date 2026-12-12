# DesignBlender

An open-source garment design add-on for Blender. Draft 2D patterns, sew them,
place them on an avatar, drape them with a cloth simulation, and export the
result to Sansar.

**Early development.** The Apple Silicon zip has been tested. Windows x64 and
Linux x64 builds still need verification on those systems.

Simulate accepts open and multi-part bodies in any pose. Body guides are optional.
See the [user guide](docs/guide/README.md).

## Building and installing

Use Blender 5.3 or newer and the zip for your platform. Choose **Edit >
Preferences > Get Extensions > menu > Install from Disk**, select the zip and
enable DesignBlender. Each zip includes its solver. Installation needs no
compiler or CMake.

| Platform | Build from source | Zip name ends in |
| --- | --- | --- |
| Apple Silicon, macOS 13+ | `scripts/package.sh` with Apple's C++ tools | `macos-arm64.zip` |
| Windows x64 | [Windows build and test](native/WINDOWS.md) | `windows-x64.zip` |
| Linux x64 | [Linux build and test](native/PACKAGING.md#linux-x64) | `linux-x64.zip` |

Building needs CMake 3.24+ and downloads Eigen once. The builder tests the
zip in a temporary Blender profile before saving it in `dist/`. The Mac
library has an ad hoc signature without Apple notarization. Gatekeeper can
block a quarantined library. See [packaging notes](native/PACKAGING.md).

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

On Windows follow the [Windows checklist](native/WINDOWS.md). On macOS or
Linux, set `BLENDER` to the Blender executable if it is outside the default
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

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attributions.
