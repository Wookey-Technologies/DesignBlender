# Elastic and piece treatments

Schema 10 stores elastic as edge spans, alongside seams and attachments. Each
mark has a relaxed percentage (80% by default) and a pull at pattern length
(5 N by default). Pieces store warp/weft shrinkage percentages (zero by default)
and optional interfacing (2 times stretch stiffness, 10 times bending).
Positive shrinkage shortens the rest cloth; negative values lengthen it.

For a neighboring pair with pattern distance L, relaxed fraction r and strength
S, the energy is k max(0, l-rL)^2 / 2, with k = S / ((1-r)L). The pull is zero
below the relaxed length and S at pattern length, independent of spacing.
Curves use their sampled cloth chords; arc fractions locate partial spans and
the mesher inserts their ends. Each pair contributes equal and opposite forces
and its full positive tangent to the same vertex Newton blocks as the cloth.
The settling line search includes this energy too. All existing contact and
movement checks still apply. No elastic target or body frame is made.

Original vertex IDs survive welding through the scene's particle maps. Both
sewn elastic edges contribute, including after an initially open seam closes.
Frozen pieces supply no elastic. The existing certified translation correction
also runs for elastic: internal forces cannot create a net garment translation.
Each detached cloth group gets its own correction. Editing an elastic field
preserves other fields, partial spans and both layers at a kept join line.

Shrinkage multiplies each triangle's metric in its grain frame. Sampling and
seam correspondence use the original outline. Changed intrinsic lengths also
provide corner rest for bending; unrelated patterns stay separated in contact
rest coordinates. Fit scales that metric, bending rest and elastic relaxed
lengths together, dividing spring stiffness by the size factor to preserve N.
Interfacing creates derived solver materials per piece and keeps density,
thickness, friction and the document's fabric unchanged. Empty treatment paths
leave the original floating-point operations intact. The input explicitly
requests intrinsic bending rest only for shrinkage; rotated grain alone never
selects that path through a floating-point length comparison.

Copies, mirrored edits, cuts, joins, edge splits and resizing use the existing
span helpers. Cut marks follow the kept boundary, like attachments. A join
with its line kept retains both sides' elastic. Removing that line removes its
elastic. When joined pieces have different treatments, the first piece's
settings win with a message, as with fabric and grain.

Sansar export keeps the drape, writes the shrunk grain metric into corner rest,
and leaves UVs on the original pattern. Interfacing changes fabric stretch,
shear and bending. Elastic paths keep their strength and relaxed length,
with a warning and a limit of 50% for shorter relaxed lengths. Client wear
is untested.

## Reference tests

Measured with Blender 5.3.1, one solver thread:

| Test | Result |
|---|---:|
| 100 mm strip, 80% relaxed, 1 N strength, 0.5 N load per elastic edge; 5/10/20 mm spacing | 90.000 / 90.000 / 90.000 mm |
| Upright oval body, waistband before / after 720 steps | 950.10 / 848.62 mm |
| Four-legged body tilted 55 degrees, waistband before / after 720 steps | 3467.16 / 3387.13 mm |
| Waistband sampled penetrations / transverse crossings, both bodies | 0 / 0 |
| Horizontal oval cuff, mean radius relative to body, after 720 gravity steps | 1.0523 |
| 120 by 80 mm panel, grain turned 90 degrees, 20% warp shrink | 96.000 by 80.000 mm |
| 60 mm sewn edge, one piece shrunk 15% along warp, no elastic | 54.60 mm, matched point for point |
| Cantilever tip deflection, plain / 3x stretch and 100x bend interfacing | 75.29 / 28.45 mm |
| Untreated skirt against local main b7ac508, 600 paired steps | bitwise identical |

The load test uses negligible membrane stiffness and lumped end masses to
isolate elastic. The waistband and cuff have no body holds; checks sample every
60 steps. Fit comparisons include folds, open and welded seams, a dart, a hole,
mixed fabrics, frozen cloth and different particle distances. The dart starts
slightly nonplanar to avoid the two equivalent buckling directions of an exactly
flat sewn dart. UI tests drag the real fields, cancel them, and undo/redo changes.

Run `scripts/build_native.sh`, then `scripts/test.sh` and `scripts/test_ui.sh`.
For the optional main comparison, prepare the reference within this worktree:

```sh
mkdir -p build/main-source
git archive main native tests/native | tar -x -C build/main-source
git show main:designblender/solver/sansar_clothfit.py > build/main_clothfit.py
cmake -S build/main-source/native -B build/main-native -DCMAKE_BUILD_TYPE=Release
cmake --build build/main-native --target designblender_solver --parallel 4
```
