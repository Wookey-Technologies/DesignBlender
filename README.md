# DesignBlender

An open-source garment design add-on for Blender. Draft 2D patterns, sew them,
place them on an avatar, drape them with a cloth simulation, and export the
result to Sansar.

**Status: early development. Apple Silicon packages are available to build.**

Simulate accepts open and multi-part bodies in any pose. Body guides are optional.
See the [user guide](docs/guide/README.md).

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
