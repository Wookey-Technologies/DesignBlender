# Finished quads and avatar attachment

Settings live on the garment's Blender object, outside the document schema.
Triangles remain the default. Selecting Quads starts at Density 0 unless the
designer has already set Density. Sansar export still reads the simulation mesh.

`core/quads.py` reuses `meshing.py`'s curve samples, shared seam cuts and segment
counts, including several-to-one seams. A grain grid, sized to fit
whole cells into the piece's bounds so straight edges continue it, stops half a
cell from constraints. CDT fills that band. After the existing conservative seam
weld, convex neighboring triangles pair in grain order. Outline and internal
edges cannot disappear; folds receive subdivision creases. Triangles remain
where pairing would reverse a corner, make one sharper than about 15 or wider
than about 165 degrees, or cross a sharp draped fold.

New positions use barycentric lookup in each piece's simulated triangles.
Samples outside a curved border's old chords extend the nearest triangle.
Sewn border samples interpolate the old paired chain together, avoiding a gap
between different curved outlines. Welds that reverse a face are refused.
No position smoothing runs here. Corner rest coordinates, UVs and piece and
fabric indices survive pairing, so surface parts use their existing lookup.
Clearance eligibility comes from the simulation triangles: testing the new
coarser triangles would incorrectly exempt penetrations introduced by remeshing.

`blender/finish_armature.py` reads evaluated body surfaces, including shape keys
and other visible meshes on the selected armature. Surface distance is penalized
for opposing normals; the search expands when no facing surface is nearby.
Three 20% cloth-neighbor passes soften weight boundaries, followed by four
normalized influences. No rig names or anatomy enter the calculation.

Attachment probes Blender's own modifier on temporary loose vertices. For
linear skinning this recovers the blended matrix and inverts it; the same
method also covers preserve-volume skinning. Local refinements check the
actual forward deformation in world meters before writing the result.
Small usable scales are retained, not clamped. Singular blends (minimum
singular value below 1e-8), invalid coordinates, or a final error over 0.1 mm
refuse attachment without changing the garment. Very small scales can also
lose too much Blender float precision and are refused by that check.

The Armature modifier precedes subdivision and thickness. Clearance changes
run in the current pose, then invert back to stored coordinates. Its last
displacement is stored in rest space while attached, so pose changes do not
subtract a displacement pointing in an old direction. New drapes recopy weights.

Initial Blender 5.3 measurements: 9,892 points in 1.7 s for the planar quad
benchmark (100% quads); for attachment, the surface search over 10,000 points and
a 50,880-triangle body takes 3.1 s, most of the total. Two-bone 45-degree motion measured maximum
edge stretch ratios of 1.086 with linear skinning and 1.109 with Preserve Volume;
drape errors rounded below 0.0001 mm. These are fixtures, not quality guarantees
for arbitrary garments. `tests/render_quads.py` writes the before/after
comparison to `build/quad-before.png` and `build/quad-after.png`.
