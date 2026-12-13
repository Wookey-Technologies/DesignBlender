---
name: designblender
description: Draft, simulate, inspect and export garments in background Blender.
---

Start with `designblender help` (from a checkout, `scripts/designblender help`).
Use `search <words>` for tools, measurements and fixes. Add `--json` to either.

1. Read `help bodies` and `catalog measurements <starter>`. Check the mesh,
   scale and facing. For a limb or tail, choose two points on the skin.
2. Save `spec template <starter>` as JSON. Edit it using `help spec`, then
   run `build <file>`. For separate calls use `help session`.
3. Check `ok`, `stage`, `problems` and `warnings`. Search a problem code for
   the fix. Inspect the pictures, fit measurements and seam gaps.
4. Use Preview for trials. Simulate again at the desired spacing and quality
   before delivery. Only deliver a checked GLB listed in `artifacts`.
