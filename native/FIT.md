# Live garment size

Fit is a temporary uniform rest size, relative to the pattern at the start of
Simulate. The runner changes it by at most ten percentage points per second of
cloth time. It wakes settled cloth and leaves the native step alone when Fit
has not changed.

`capi.cpp` checks the largest principal triangle stretch before accepting a
smaller rest size. It permits up to 20% stretch, excluding fully frozen
triangles. A 10% limit refused the oversized reference skirt even after it
settled: its local peak was 11.4%. The limit prevents further shrinking;
sewing, hand pulls and subsequent motion can already exceed it. The existing
swept body/self contact checks still guard every movement. Particle spacing
also cannot shrink below the fabric's collision clearance.

`rest_size.cpp` uses the scene's existing snapshot/restore path to rebuild rest
triangles, gradients, areas, masses, hinge lengths, crease stiffness, seam
weights and contact rest gaps. It preserves each panel's metric across a
weld, and keeps the one metre separator between unrelated pattern pieces.
Collision query distance follows the new rest size. Held spring coefficients
follow rest area; their saved body frames and hand targets stay in world space.
Anchored bands refresh their targets if the body clearance changes.
Fabric density, thickness and all other material properties stay unchanged.
Two method declarations were added to `SansarClothFit/VbdScene.h`.

Frozen vertices stay at their original positions. Their rest size follows Fit,
and their patterns resize on stop, like every other piece. The panel and Fit
tooltip say this. Fully frozen triangles cannot prevent other pieces fitting.

On stop, Escape, settling, failure, window cancellation or disabling the add-on, the pattern is
resized with `editing.scale_garment` about the middle of the current drape in
the garment's frame. The mesh's pattern coordinates change in place, preserving
the draped vertices exactly. The body record is written for that drape, and the
held-frame key is rebuilt for the resized document. Fit returns to 100%.
The transient control belongs to WindowManager: a Scene slider would insert
extra undo snapshots during the modal simulation. One undo restores size and
drape together. Undo and loading a file discard the running simulation as before.

`tests/blender/test_fit.py` compares live rest size with a fresh simulation
after `scale_garment`, from the same shape. Cases include mixed grain and
fabrics, masses, folds, open and welded seams, holes, a sewn dart, different
particle distances, frozen pieces, held bands and a hand pull. Held comparisons
reuse the starting frames, as a continued drape does. Tests also cover the
stretch limit, unchanged 100% steps and fitted export. `tests/ui/test_fit.py`
types and drags the actual control and checks one-step undo/redo and stop paths.

## Reference measurement

Run `tests/measure_fit.py` with background Blender and one solver thread. It
reads `build/male_body_collision.obj`, extracted read-only from the Sansar
fixture named in issue #77. For the unchanged comparison it loads the native
library built from local `main` in `build/main-native/` and its Python backend
in `build/main_clothfit.py`. All generated files stay in this worktree.

The skirt has 1,366 points, denim, a marked waist, and starts 30% too large.
It sews for 240 steps, then requests 30% Fit gradually, for 2,400 total steps
at 1/120 second. Penetration and crossing counts are sampled every 60 steps.
The overall stretch peak includes the initial sewing transient. The transverse
crossing check merges identical copies of welded seam particles first. The
sidebar's separate triangle check can flag near contacts within its 100 nm
tolerance: it flagged one pair with all corners strictly on one side of the
other triangle, separated by 31 nm. There was no transverse crossing.
Results, including both counts, are written to `build/fit.json`.

Measured with Blender 5.3.1 on this Mac while the test suites also ran:

| Measurement | Result |
|---|---:|
| Final Fit | 85.13% |
| First stretch limit | step 415; 36.43 s wall time |
| Complete run | 90.81 s wall; 89.42 s process CPU |
| Maximum principal stretch during sewing | 1.55574 (55.57%) |
| Maximum principal stretch while fitting | 1.20150 (20.15%) |
| Sampled points inside / transverse crossings | 0 / 0 |
| Minimum body clearance / waist gap p95 | 2.50 / 4.31 mm |
| Untouched step median, main / Fit branch | 28.60 / 28.51 ms |
| Untouched positions, 600 paired steps | bitwise identical |

The untouched medians differ by 0.3%, within timing noise; `dbs_step` is
unchanged. The sidebar reported one near-contact pair as described above.
