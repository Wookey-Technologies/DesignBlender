# Live garment size

Fit is a temporary uniform rest size, relative to the pattern at the start of
Simulate. The runner changes it by at most ten percentage points per second of
cloth time. It wakes settled cloth and leaves the native step alone when Fit
has not changed.

`capi.cpp` checks the largest principal stretch that 98% of the cloth area
stays below, and accepts a smaller rest size while that is at most 20%. Fully
frozen triangles don't count. Using the most stretched triangle instead stopped
the reference skirt, cut 30% too large, while it was still 12% larger than its
proper size; the 98% rule brings it to 96%. It also keeps one pulled point from
holding up the rest of the garment. The limit prevents further shrinking;
sewing, hand pulls and later motion can already exceed it. The existing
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
reads the full [male collision body](../tests/fixtures/README.md) from
`build/male_body_collision.obj`. For the unchanged comparison it loads the native
library built from local `main` in `build/main-native/` and its Python backend
in `build/main_clothfit.py`. All generated files stay in this worktree.

The skirt has 1,366 points, denim, a marked waist, and starts 30% too large.
It sews for 240 steps, then requests 30% Fit gradually, for 2,400 total steps
at 1/120 second. Penetration and crossing counts are sampled every 60 steps.
Stretch is the value the limit uses; the overall peak includes the initial
sewing. The transverse crossing check merges identical copies of welded seam
particles first. The sidebar's separate triangle check also flags near contacts
within its 100 nm tolerance: it flagged one pair that does not cross.
Results, including both counts, are written to `build/fit.json`.

Measured with Blender 5.3.1 on this Mac:

| Measurement | Result |
|---|---:|
| Final Fit | 74.1% (96% of the proper size) |
| First stretch limit | step 548 |
| Stretch, peak while sewing / while fitting | 27.8% / 20.3% |
| Sampled points inside / transverse crossings | 0 / 0 |
| Minimum body clearance / waist gap p95 | 2.54 / 5.11 mm |
| Untouched step median, main / Fit branch | 32.75 / 32.77 ms |
| Untouched positions, 600 paired steps | bitwise identical |
