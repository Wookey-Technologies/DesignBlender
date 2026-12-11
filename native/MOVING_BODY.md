# Moving bodies

Animation is an additive Runner mode; ordinary draping follows its original
code path. There is no garment document change. The native ABI is 12. The
600-step comparison against the local `main` library remains bitwise equal.

Blender evaluates one mesh per frame on its main thread. `AnimationBody` keeps
the initial face indices, cap triangulation, winding and sheet extrusion recipe.
Separate shells remain separate, including while intersecting; animation never
uses Boolean unions or voxel remeshing. Changed evaluated connectivity stops at
that frame, preserving earlier samples. No bones or body axes are read.

The worker interpolates evaluated vertex positions and Empty targets over the
scene's actual frame duration, `fps_base / fps`. Steps are at most 1/120 second
and aim for at most half a contact radius of collider travel, capped at 256
steps per frame. Runner revisions advance with submitted poses. Stop discards
an incomplete frame; a single completed frame waits for the main thread, so
frames cannot be dropped and a long range does not fill memory.

`BodyTrajectory` and `Adjustable` targets were studied first. The existing
reference-to-target trajectory performs fitting admission and can delay the
collider, which cannot represent prescribed frame times or intersecting arms.
The small timed extension uses the existing trajectory's exact-pose state and
normal VBD solve. It sweeps moving body triangles against cloth points before
each step. Surface corrections use the existing `limitFastCloth` continuous
vertex/face and edge/edge bounds and element bounds. A cloth-only surface gate
also rejects crossing endpoints. Body exclusion is observed rather than used
to roll back the animation clock. Inside cloth receives bounded outward relief;
an impossible pinch or refused update retains finite cloth and continues.

Held bands and body pin patches bind barycentrically to evaluated triangles,
with offsets in the triangle's tangent frame. Space pins and frozen cloth use
the evaluated Empty's relative transform. Buttons, elastic, shrinkage and the
saved fitted rest size still use their original force and rest-data paths.

Playback uses an incremental PC2 file and Blender's Mesh Cache modifier.
PC2 is simple, streaming and supported by native viewport/render evaluation;
shape keys would put every frame into the .blend and require thousands of keys
for long runs. Samples are float32, like Blender mesh coordinates. The header
counts only complete samples. Cache coordinates precede the submitted garment
transform, even if the designer scrubs while a frame is running.

Saved files keep UUID-named caches in `<blend stem>_cache/`, with relative paths.
Unsaved files use a temporary directory. First Save and Save As copy caches
beside the destination and save the relocated modifier path. Old files are
retained for Undo. Geometry/document changes disable playback and label it out
of date. Use Frame as Drape copies the chosen frame into the base mesh and
records that pose's body, in one Undo step. Finished Mesh shows the drape;
creating a new finished mesh requires choosing a drape frame first. Its saved
clearance copy is never treated as an animated collider.

## Measurements

Blender 5.3.1, Apple Clang 17, 14-core Mac, one solver thread, December 11, 2026.
`tests/measure_moving_body.py` writes every sampled frame's inside-point count,
crossing-pair count, depth, refused-update count and timings to
`build/moving-body.json`. Preparation and diagnostic checks are outside the
per-frame simulation timings. Samples start from a 240-step static drape.

| Case | Points | Frames, including start | Inside points, maximum → final | Crossing pairs, maximum |
| --- | ---: | ---: | ---: | ---: |
| Moving, turning, bending tube; 24 / 60 fps | 210 | 19 each | 0 → 0 / 0 → 0 | 0 / 0 |
| Held skirt, walking shells; 24 / 60 fps | 316 | 19 each | 0 → 0 / 0 → 0 | 0 / 0 |
| Four-legged blanket; 24 / 60 fps | 148 | 19 each | 0 → 0 / 0 → 0 | 0 / 0 |
| Arm pressed into side and released; 24 / 60 fps | 96 | 19 each | 39 → 0 / 39 → 0 | 0 / 0 |
| 45 cm jerk in one frame; 24 / 60 fps | 134 | 79 each | 22 → 15 / 27 → 9 | 0 / 0 |

The arm pinch reports inside points on frames 3–15 and recovers on frame 16 at
both frame rates. The jerk reports frames 4–78, including after 60 recovery
frames: it survives but is **not a usable drape**. Its speeds are 10.8 and
27 m/s. It refuses 374 / 58 cloth updates instead of creating crossings.

| Smooth tube, 24 fps | Mean wall seconds/frame | Mean CPU seconds/frame | Inside / crossing findings |
| --- | ---: | ---: | --- |
| 1,534 points | 0.305 | 0.303 | 0 / 0 |
| 9,932 points | 3.918 | 3.746 | 0 / 1 pair on frames 1 and 3 |

Use **0.1 m/s** as the conservative starting speed for contacting surfaces:
about 4 mm/frame at 24 fps or 1.7 mm/frame at 60 fps. The timing cases use this
gentle motion. This is not a universal exclusion guarantee: folds, spacing,
pinches and abrupt turns matter, and the fine case has two conservative
crossing findings to inspect. Read the retained frame warnings. Faster motion
can require slower keys or more frames; the 256-step cap bounds work rather
than promising physically correct teleports.

Tests also cover evaluated armatures, shape keys, object motion and constraints;
fixed caps and sheets; changed topology mid-range; fractional frame rate;
gravity/floor; moving holds; saved Fit; buttons/elastic/shrinkage; stop; scrubbing
while waiting; stale playback; native save/reopen and rendering; frame-to-drape
Undo; and interactive progress/Stop/Escape/Clear. Other platforms and production
character animations have not been measured.
