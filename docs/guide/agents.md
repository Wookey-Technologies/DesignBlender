# Make clothes in background Blender

Use `designblender.api` from Blender's Python to go from a body to a checked
Sansar V3 garment. It works on the **current scene and active garment**.
Run on the main thread in Object Mode with Unit Scale 1. Lengths are meters
unless the field says otherwise. World Z is up. The body can have any pose,
size or number of limbs.

For shell commands, searchable help and JSON jobs, see [Command line](#command-line).

## Two examples to run

Build or install the native solver as described in the [README](../../README.md).
From the checkout, save this block as `dress.py` and run
`blender -b --factory-startup --python-exit-code 1 -P dress.py`.
Each example starts with an empty scene. It writes five pictures, a fit
report and a GLB under `build`. The T-shirt uses the shipped Female mannequin.
The tail band uses a four-legged animal made by the checkout's sample script.

```python
from pathlib import Path
import json
import sys
import bpy

sys.path.insert(0, str(Path.cwd()))
import designblender
from designblender import api
from docs.agents import sample_bodies

def require(reply):
    for warning in reply["warnings"]:
        print(warning)
    if not reply["ok"]:
        raise RuntimeError(json.dumps(reply["problems"], indent=2))
    return reply["result"]

def finish(folder, facing):
    run = require(api.simulate("Preview"))
    require(api.check())
    fit = require(api.measure())
    require(api.render(size=800, folder=folder, facing=facing))
    (folder / "fit.json").write_text(json.dumps(fit, indent=2))
    require(api.export_sansar(folder / "cloth.glb", facing=facing))
    return run, fit

def shirt(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    require(api.use_body("mannequin:female"))
    pattern = require(api.new_garment("tshirt", {"cuff_girth": 0.34}, placement="guides"))
    assert pattern["placement_used"] == "guides"
    require(api.edit([{"op": "set_particle_distance", "distance": 0.060}]))
    return finish(folder, "-Y")

def tail(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    animal, parts = sample_bodies.animal()
    require(api.use_body(animal))
    start, end = parts["tail"]
    wrap = {"mode": "around_body", "start": start, "end": end}
    pattern = require(api.new_garment("tube", placement=wrap))
    assert pattern["placement_used"] == "around_body"
    # The first outline edge of each panel runs along the start ring.
    ring = [piece["edges"][0]["id"] for piece in pattern["pieces"]]
    require(api.edit([
        {"op": "attach", "edges": ring, "region": "other"},
        {"op": "set_particle_distance", "distance": 0.024},
    ]))
    return finish(folder, "+X")

if __name__ == "__main__":
    designblender.register()
    try:
        shirt(Path("build/shirt"))
        tail(Path("build/tail"))
    finally:
        designblender.unregister()
```

Use `api.use_body(mannequin="female")` or `api.use_body(mannequin="male")`
to add a fresh body and rig at the 3D cursor. Both face `-Y`. To reuse a
posed mannequin, pass its scene object or name. In Python and CLI sessions
an exact scene name takes priority over a shortcut like `mannequin:female`.
Use `body.use --mannequin female` for a fresh rig in a session.

For your own scene, open it with `blender -b body.blend --python-exit-code 1 -P job.py`.
Leave out the factory resets and sample builders. Register once if
`bpy.context.scene` lacks `designblender`. Pass a scene mesh by name, object
or evaluated object to `use_body`. Blender keeps the original object and
evaluates it at the current frame. To import a static mesh, pass a path to a
single-mesh OBJ or blend file. Supply the source `object_name` to pick one
among several. For an OBJ use the name after `o` in the file.
Check `bounds_m`, visible `closed`, `collision_closed`, `repairs` and
`mesh_sha256`. Collision preparation can cap a hole or thicken a sheet.
No guide fitting is needed to read the body.

## Read a reply

Every call returns a JSON-safe dictionary. `ok` is false for a failed or
skipped required check. Read `problems` even when `result` contains data.
For example, before simulation an open seam is usually expected.

```json
{
  "ok": false, "stage": "check", "result": {"findings": []},
  "problems": [{
    "code": "open_seam", "severity": "error", "message": "1 open seam",
    "where": {"pieces": ["piece-2"], "seams": ["seam-47"], "edges": ["edge-8"]},
    "values": {"count": 1, "max_gap": 0.006},
    "fix": "Check the paired ends and clear the stitch path, then simulate."
  }],
  "warnings": [], "artifacts": []
}
```

The example abbreviates the findings. Warnings are strings. Artifacts are
paths. `check()` returns all rows with their counts, skip flags, details,
piece IDs and indices in this pose. Discard vertex indices after remeshing.

## Choose and edit a pattern

- `catalog()` lists mannequins, starter IDs, reference defaults and units, guide and
  Around Body support, fabric presets, quality levels and finding codes.
- `new_garment("shirt", {"ease": 0.14}, "Linen", "guides")` fits a button-front
  shirt. Overrides take precedence over measured values. `"auto"` uses the
  Add button's policy. Inspect `placement_used` and warnings. Use `"guides"`
  to require a fitted start, `"cursor"` to place by hand or `"around_body"`
  with a start and optional end point as above. Points snap to the visible
  surface in world space. For a slippery limb, attach the first ring.
- `get_garment_json()` returns the same `result.document`, `pieces` and
  `seams` as a new garment. `set_garment_json(document)` accepts a validated
  document dictionary or JSON string. It updates the active pattern or creates
  one if none is selected. Save the blend file to keep the 3D pose, root
  transform, external references and drape history too. Color-only updates
  leave an existing cloth recording playable.
- `edit(ops)` applies a list in order and returns `changes` and the updated
  document and summary. Use IDs across edits. A piece may also be referenced
  by its unique name. An edge can be an ID or a pair such as
  `{"piece":"Front","edge":"Outline 2"}`. The summary numbers outline and
  internal line edges from one, in walk order. These names can change after
  structural edits. Seam names describe the pieces and may repeat. The API
  checks the batch before saving, including active pieces still on the table.

| Operation | Fields after `op` | Effect |
| --- | --- | --- |
| `set_fabric` | `preset`, optional fabric ID `fabric` | Apply a preset to that fabric or the default, with its roughness and metallic. |
| `set_particle_distance` | `distance` | Set the default cloth point spacing. Piece overrides take precedence. |
| `move_point` | `point`, `position: [x,y]` | Set a corner in local pattern coordinates. |
| `set_edge_length` | `edge`, `length` | Resize a straight or curved edge. |
| `delete_pieces` | `pieces` | Remove panels and update dependent seams. |
| `sew` | `a`, `b`, optional `reverse` | Sew whole edges. The second runs backwards by default. The scene's Mirror Sewing switch applies. |
| `attach` | `edges`, optional `region` | Hold a line against the body. The default region is `other`. |
| `place_piece` | `piece`, `location: [x,y,z]`, optional `rotation: [w,x,y,z]` | Set a free placement relative to the garment root. Linked placements follow. |
| `scale_garment` | `factor` | Resize the pattern, spacing, free placements and current cloth about the garment origin. A factor of 1 keeps the exact drape. |

## Move a drape to another body

Keep the source body in its draped pose and position with the active 3D
cloth in the scene. Apply or remove cloth shape keys first. Pass the new mesh,
its scene name or a single-mesh OBJ or blend path directly to
`move_to_body(target, grade=False)`. You can use the same `require` helper
as above.

```python
move = require(api.move_to_body("Male"))
print(move["method"], move["scale"])
require(api.simulate("Preview"))
require(api.check())
require(api.render(["front", "side", "back"], folder="build/moved"))
```

The move sets **Body** and checks the placed cloth. Read `source`, `target`,
`method`, `scale` and `findings`. The `guides` method matches sections on
both bodies. The `seated` method bends cloth at the hips and knees. The
`torso` method fits a shared section when the arms touch the torso. Check
`warnings` for sleeves that need an arms-apart pose. The `shape` method uses
the transform of matching vertices or falls back to local bounds.
Check the pictures for correct coverage, especially
when openings and limbs differ. The API leaves a flagged pose available to
inspect. If checks fail to run after placement, the reply keeps the move
details and includes a `check_error` problem. Read `problems` and the
suggested fixes before simulating.

By default the pattern keeps its size. With `grade=True` the scale is the
ratio of tape girths and the gap to the skin scales with it. A uniform copy
uses its scale directly. With guides the section is taken at the cloth center's
relative torso height, limited to 15–62% from crotch to neck. For other
shapes it cuts across the source's longest local axis at the cloth center
and the corresponding point on the target. It falls back to the body center
if a cut has no loop. See [Move to Body](reference.md#move-to-body).

## Decide whether to deliver

Use **Preview** for coarse trials. Restore the desired particle distance and
simulate at **Normal** or **Final** for delivery. The examples use deliberately
coarse previews. `simulate(quality, max_steps=5000, timeout_s=600)` keeps scene
gravity, wind and floor settings. Gravity and wind wait for every moving
seam in the outfit to close. The run temporarily enables Stop When Settled.
A refused run restores the previous quality settings, including custom values.
Read `state`, `steps`, `settled`, `error` and `hang_warning`. During sewing,
`open_seams` counts seams along ordinary edges until their points meet exactly.
`check()` reports seams whose gaps exceed the garment's tolerance.

When a drape stops, read `problems[0].message` for the reason and `fix` for
what to try. The problem code can be more specific than the run's `state`.
For example, a `triangle_too_small` problem can occur at startup (`refused`)
or after many steps (`failed`). `values.min_area_mm2` is the solver's limit.
When the submitted mesh contains a face below the limit, `area_mm2` gives
the smallest measured area. For a `body` surface, repair the collision mesh
named in `values.body`. For cloth or pattern faces, each entry in
`values.triangle_pieces` gives the garment, piece ID (`piece`) and name.
This includes Keep Still garments. Piece IDs can repeat across garments.
A failure inside a step can leave only the previous pose to inspect.

`where` uses pattern IDs. If a crossing remains after the final pass,
`simulate()` returns `state="failed"` and a `cloth_crossing` problem.
`check()` reports `cloth_crossing` within a garment and `garment_crossing`
between garments. For a crossing on the drape, `where` lists the affected
pieces, sewn seams and joined edges on the garment selected for inspection.
Only sewn edges up to a zipper's slider count. For a final simulation
failure or a check between garments, `values.garment` names the owner of
`where`. Each entry in `values.locations` gives `garment`, `pieces`, `seams`
and `edges` for one affected garment, including Keep Still garments.

For `seam_stalled`, `where` identifies the blocked
join and `values.gap_mm` gives the gap reported by the solver. For a
timeout, `where` covers all open seams. `values.steps`, `sewing_finished`,
`open_seams` and `max_gap_mm` describe the last complete pose. Each entry
in `values.seam_gaps` gives the garment, seam ID, piece names, piece and
edge IDs, largest gap in mm and recent progress, widest gap first. Only
the closed part of a zipper is sewn. A gap alone does not locate a bad face.

A timeout reports `elapsed_s` at the stop request and the `timeout_s`
limit. Setup counts toward the limit. The call waits for any native step
in progress. At step zero the input pose stays visible. If the solver
already joined the seams during setup, `sewing_finished` is true and
those starting gaps are omitted. Check `closing` on the widest seam before
extending the run.
It is true when the maximum or mean gap has shrunk by more than 2% over
the last one to two seconds of cloth motion, or since the start on a
short run. With less progress it is false after one cloth second and
`null` before then. A short pause alone does not prove a seam is blocked.

Use `measure()` for minimum and fifth-percentile vertex clearance in mm,
95th-percentile stretch in percent, widest seam gap in mm and girth ease in
meters. `signed: false` means some distances are unsigned. Negative signed
clearance indicates penetration. The default plane passes through the cloth
center normal to the garment's local Z axis. For specific openings use
`measure(sections=[{"point":[0,0,1.2],"normal":[0,0,1],"seed":[0,-0.1,1.2]}])`.
The seed selects the closest body loop on the visible surface. Clearance
uses the collision surface, including any repairs. Treat incomplete sections
and null ease as inconclusive. During playback, checks, measurements and
3D pictures use the current recorded cloth pose.

Inspect the neckline, hem, folds and coverage. A clean check cannot tell if a
band slipped onto the wrong limb. `render(views, size, folder, facing="-Y")`
makes square PNGs. Choose `front`, `side`, `back`, `three_quarter` or `pattern`.
Workbench shows the cloth and visible body with studio lighting and plain
colors. Use the same front for the views and `export_sansar(path, facing)`.
Choose `-Y`, `+Y`, `-X` or `+X`. The four-legged body faces `+X`, so its tail
band stays behind it when the exporter turns the front to `+Y`. In Python
you can also pass the horizontal direction as an `(x, y)` pair. For example,
`facing=(1, -1)` points halfway between `+X` and `-Y`. The API writes and
validates a v3 GLB. It uses the garment's [button and hardware choices](reference.md#sansar-export)
from the Blender scene. Unset items follow the garment default, initially
**3D part**. Export requires a settled drape on the current collision body
and fresh, passing checks. For a recording, choose
**Use Frame as Drape** and simulate again before export.
The fingerprint includes the whole document, so even a color
change requires a new drape for export. Older files without a fingerprint
also need a new drape.

Read `result.part_triangles` in the export reply. Each entry in `garments`
lists its budget, triangles and items grouped by name and cost per copy.
Each item gives `count`, `each` and `triangles`. The outfit `total` includes
visible garments worn with this one. The active garment warns above **4,000**
part triangles by default. To change the warning for one file, pass
`part_budget=2000` to `export_sansar` or use
`designblender session fit export coat.glb -Y --part-budget 2000`.
In a build, see `result.export_sansar.part_triangles` in the report.

The export follows the garment's **Body Gap** and **Hold Without Stitches**
[settings](reference.md#sansar-export). To choose others for one file, pass
`body_gap_mm=8` or `hold_without_stitches=True` to `export_sansar`, or use
`designblender session fit export coat.glb -Y --body-gap-mm 8 --hold-without-stitches`.
For a garment saved with the option on, `hold_without_stitches=False` or
`--no-hold-without-stitches` turns it off for one file.
Read the reply's `warnings` for seams, tacks and buttons that still have stitches.

| Finding or status | What to try |
| --- | --- |
| `body_penetration`, `body_crossing` | Select a body and move the affected panels and stitch paths outside it. |
| `cloth_crossing`, `garment_crossing` | Separate overlapping panels. Check folds and garment order. |
| `open_seam`, `flipped_seam` | Match endpoints, reverse one side if needed, then clear the sewing path. |
| `seam_length` | Compare the flat lengths and change an edge or sewing span. |
| `finished_crossing`, `finished_layers` | Enable the finished object and check thickness, clearance and layers. |
| `missing_pieces` | Place all active pieces in 3D. |
| `unknown_starter` | Pick an ID from the catalog. |
| `triangle_too_small` | For a body, repair tiny faces on the collision mesh. For cloth, check the named pieces and try a larger Particle Distance. |
| `seam_stalled` | Check the paired ends and stitch path. Move the pieces closer together. |
| `refused`, `failed` | Read the reason and inspect unit scale, placement and crossing marks. |
| `timeout` | Increase `timeout_s` if sewing is progressing or the cloth is settling. Check placement if a gap persists. |
| `step_limit` | Inspect the open seams before raising `max_steps`. |
| `stale_drape`, `unsettled` | Simulate the current pattern and body to rest before exporting. |
| `<stage>_error` | Correct the reported input, scene or file problem and repeat that call. |

## Command line

Start with `designblender help`. From a checkout use `scripts/designblender`
(or `scripts\designblender.cmd` on Windows). Set `BLENDER` to the executable
if needed. With the extension installed you can copy both launchers and
`scripts/designblender_cli.py` together outside the checkout. Put that folder
on PATH. For a direct run use
`blender -b --python-exit-code 1 -P scripts/designblender_cli.py -- help`.
Use the launcher for pipelines so even Blender's startup messages go to stderr.
For a failed simulation or check, the terminal shows a short report for
each problem. Use `--json` for the full reply. Redirected output keeps
the JSON reply on stdout and sends the short report to stderr unless
you pass `--json`. A build also saves the full reply in `report.json`.

Try `help new`, `help spec`, `search --max-steps` or `search open seam`. Add
`--json` to help or search for structured output. Method names also work
as two words. For example, `spec template tshirt` and `spec.template tshirt`
print the same editable JSON. Use `catalog measurements tshirt` to see
reference values. In `new`, leave out measurements to keep the fitted values. Use
JSON booleans for options such as `{"pockets":false}`. For
structured arguments like `edit` operations, use JSON or `@edits.json`.
The help examples use shell quoting. On Windows the file form avoids
quoting the JSON.

Build the solver first. For a first trial, save the output of
`scripts/designblender spec template tshirt` as `shirt.json` and run
`scripts/designblender build shirt.json`. The template uses
`"body":"mannequin:female"` and needs no body file. Change it to
`"mannequin:male"` to try the same pattern on the Male mannequin.
See `catalog mannequins` for the available names.

For a button-front shirt, use `spec template shirt`. Save it as `button.json`
and run `scripts/designblender build button.json` to write `build/button-shirt`.
With no `measurements` field, a shirt job on either shipped mannequin uses
a straight cut and 14 cm of ease so the shoulders and sides can sew.
The straight shirt starts with round folds and the same bend in both
directions. Choosing `"fabric": "Cotton Poplin"` applies the preset's
directional bending and sharper folds, which can catch a side seam in Preview.
Switch to a body file and the guides choose the fit. To use the guides on
a mannequin too, add `"measurements": {}`. Any values you give override
the fit. Shirt `shaping` runs from 0 for straight sides and sleeves to 1
for a fitted cut. Pockets force 0. Raising the arms limits shaping to
`1 - arm_lift`.

The scarf, skirt and tube templates wrap the Female mannequin's neck,
waist and forearm respectively. When changing bodies, replace the
`start` and `end` points with world points near the new body's skin.

### T-shirt

To match the Python example, create `build` and save this as `build/shirt.json`.
Paths in the spec are relative to that file.
Use the 34 cm reference sleeve opening and let the guides fit the rest.
The 60 mm spacing makes this a coarse trial.

```json
{
  "body": "mannequin:female",
  "starter": "tshirt",
  "placement": "guides",
  "measurements": {"cuff_girth":0.34},
  "edits": [{"op":"set_particle_distance","distance":0.060}],
  "simulate": {"quality":"Preview"},
  "facing": "-Y",
  "output": "shirt"
}
```

```sh
scripts/designblender build build/shirt.json
```

### Tail band

Run this once from the checkout to write `build/animal.blend`.

```sh
blender -b --factory-startup --python-exit-code 1 -P docs/agents/sample_bodies.py
```

Save this as `build/tail.json`. The two points follow the sample tail.
The first edge of each panel holds the start ring in place. For your own
animal, choose points on its skin and set its front direction.

```json
{
  "body": "animal.blend",
  "starter": "tube",
  "placement": {"mode":"around_body","start":[-0.56,0,0.68],"end":[-0.68,0,0.62]},
  "edits": [
    {"op":"attach","region":"other","edges":[
      {"piece":"Panel 1","edge":"Outline 1"},
      {"piece":"Panel 2","edge":"Outline 1"},
      {"piece":"Panel 3","edge":"Outline 1"},
      {"piece":"Panel 4","edge":"Outline 1"}
    ]},
    {"op":"set_particle_distance","distance":0.024}
  ],
  "simulate": {"quality":"Preview"},
  "facing": "+X",
  "output": "tail"
}
```

```sh
scripts/designblender build build/tail.json
```

Each job starts fresh, even when Blender already has a file open. By default
it writes `report.json`, five PNGs and `cloth.glb` in its output folder.
Choose outputs separate from the spec, body and pattern. Read
`result.measure` for fit and check the pictures.
A failed job stops at `stage`. Read `problems` and only use files listed in
`artifacts` from this run. Exit 0 means success, 1 means failed simulation
or checks, 2 means bad input or usage and 3 means an internal error.

### Continue a garment

Run `help session` for a sequence of commands. For a fresh draft, run
`designblender session fit body.use --mannequin female` and then
`designblender session fit new tshirt` with a new session folder.
Running `new` a second time keeps the earlier garment, which can block
simulation even though the pictures show only the active garment.

Each successful change saves `scene.blend` with its workspaces, body,
garment placement and drape. A failed simulation leaves the previous pose
on disk. Once there is a garment, `document.json` holds a copy of its pattern.
Use `session fit set @copy.json` to apply a changed copy. Keep exports and
pictures separate from both session files. Run one command at a time per
folder. Command paths outside a spec are relative to the directory where
you run the launcher.

To move the session's draped garment, leave its original body selected.
Give the second body to `move-to-body`. Add `--grade` only to resize the
pattern. Like other changes, a move with failed checks leaves the on-disk
session unchanged.

```shell
scripts/designblender session fit move-to-body second.blend
scripts/designblender session fit simulate
scripts/designblender session fit check
scripts/designblender session fit render --folder moved
```

**Continue a moved drape with the session commands above.** Only
`scene.blend` contains the moved cloth and its folds. Rebuilding starts
from the pattern placements, including any guides fitted to the original
body. Even with the saved garment frame, a rebuild cannot reproduce a bend
at the knees or a change of fit.

To rebuild a session pattern, replace `starter`, `placement`, `measurements`
and `fabric` in the spec with `"document":"fit/document.json"`. Keep the
same body and facing. Remove edits already applied in the session. The
build reads the garment transform from the matching `scene.blend` beside
the snapshot and simulates again. A standalone or inline document starts
at the world origin. For Around Body, keep the two session files together
so a cuff or tail band stays on the intended part.
