# DesignBlender

An open-source garment design add-on for Blender. Draft 2D patterns, sew them,
place them on an avatar, drape them with a cloth simulation, and export the
result to Sansar.

**Status: early development. There is nothing usable to install yet.**

## Exporting to Sansar

Once a garment has a draped 3D shape with closed seams (within 4 mm), choose
**File > Export > Sansar Garment (.glb)** or use the **Sansar Export** panel in
the 3D View sidebar's **DesignBlender** tab. The exporter welds sewn edges,
packs pattern coordinates into non-overlapping corner rest and UVs, selects a
Sansar fabric preset, rotates `-Y`-facing garments 180 degrees around Z to face
Sansar's `+Y` forward axis, and verifies the resulting GLB before writing it.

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
