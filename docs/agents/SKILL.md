---
name: designblender
description: Draft, simulate, inspect and export garments in background Blender.
---

Start with `designblender help` (from a checkout, `scripts/designblender help`).
Use `search <words>` for tools, measurements and fixes. Add `--json` to either.

1. Read `help bodies` and `catalog measurements <starter>`. Check the mesh,
   scale and facing. For a limb or tail, choose two points on the skin.
2. Save `spec template tshirt` as JSON and run `build <file>`. The template
   uses `"body":"mannequin:female"` without a body file. Try `"mannequin:male"`
   or give a file path. See `catalog mannequins` and `help spec`. For separate
   calls start with `session fit body.use --mannequin female` and see `help session`.
3. Check `ok`, `stage`, `problems` and `warnings`. Search a problem code for
   the fix. Inspect the pictures, fit measurements and seam gaps.
4. Use Preview for trials. Simulate again at the desired spacing and quality
   before delivery. Only deliver a checked GLB listed in `artifacts`.

Use `--json` for full failure details. Read `problems[].message`, the pattern
IDs in `where` and the suggested `fix`. Failed session commands leave the
previous pose on disk. A build saves the reply in `report.json`.

| Drape code | What to check |
| --- | --- |
| `triangle_too_small` | Compare `area_mm2` with `min_area_mm2` when available. For `values.surface` of `body`, repair the collision mesh. For cloth, check each garment and piece in `triangle_pieces` and try coarser spacing. |
| `seam_stalled` | Read `values.gap_mm`. Clear the stitch path and move the named pieces closer. |
| `timeout` | Compare `elapsed_s` with `timeout_s`. Check `steps`, `sewing_finished` and `open_seams` in `values`. |
| `step_limit` | Check progress before raising `max_steps`. |
| `refused`, `failed` | Read the reason and check placement, units and crossings. |

`values.seam_gaps` lists open seams, widest first. If `closing` is true,
more time may help. If false, inspect the join for obstacles. A value of
`null` means it is too early to judge.
