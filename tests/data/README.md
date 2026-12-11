`surface_panels.npz` contains original test surfaces made from Blender
primitives and its voxel remesher. No external mesh or garment asset was used.
Arrays are world positions, selected triangles, and full-source smooth normals.

- `Y`: the trouser selection from `branched()` in the Blender surface tests.
- `neck`: the same tests' long-neck selection.
- `torso`: joined torso, neck and shoulder ellipsoids with four openings.
- `torso-posed`: the torso bent by about 18 degrees and rigidly rotated.
- `blob`: a sphere with unequal, varying radii and an off-center bend.

Keep these meshes fixed so panel count and outline regressions remain visible.
