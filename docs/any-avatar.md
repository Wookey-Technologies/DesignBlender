# Dressing any avatar

Choose the avatar mesh as **Body**, place the garment around the part you want
to dress, and press **Simulate**. The body can face any direction or have any
pose. Body guides are optional and are intended for standing humans.
Garment sizing is separate from preparing the body.

To reuse an already finished garment on another body, choose the new **Body**,
adjust the pattern size and placement for its shape, then simulate and stop.
Use **Finished Mesh > Rebuild for Chosen Body**. The dialog explains the
replacement before applying it. The finish keeps its materials and edits,
name, collections, thickness, density, triangle or quad choice, colorway and
visibility, and follows the new body's rig. A body without a rig gets an
unattached finish. Hidden **Before Body Change** copies keep the previous
finish and its hand-edited geometry and weights. The old body, its rig and
other garments are untouched; the rebuild and attachment undo in one step.
The old body and rig can already be deleted. See the
[finished mesh reference](guide/reference.md#finished-mesh) for recovery details.

The collision surface follows the avatar's current pose, shape keys, modifiers
and object transform. The avatar's mesh, materials and modifiers are never
edited. Clean closed surfaces without overlaps retain exactly their original
collision arrays.

Open necks, wrists and eye sockets get outward-facing caps on the collision
copy. Overlapping parts are joined into one outer surface, so cloth cannot
catch between the head, hands, teeth, hair caps or hooves. Completely enclosed
parts and loose geometry are left out. Duplicate faces are removed and inward
parts are turned outward.

Open parts that enclose volume when capped are treated as solid body parts.
Flat or shallow sheets, including hair cards and cape panels, instead get a
thin solid centered on the visible surface, with thickness 0.1% of the part's
longest dimension. Cloth collides with both sides. An open tube such as a skirt
shell is capped like a cut torso; separate overlapping shells are joined. This
geometric rule avoids guessing whether a part represents skin or clothing.

Damaged parts that cannot be closed simply are rebuilt at a voxel size based
on their own size, with a small outward allowance to cover the skin. This may
smooth small details. A joined surface with nearly zero-area triangles is
also rebuilt; closed edges alone do not make a usable collision surface.
A brief message reports repairs once, without
interrupting draping. An unusable part is identified by
avatar name and part number, with a suggested correction.

The prepared surface is cached until the evaluated mesh or its transform
changes. **Check Garment** uses that same surface. Export's drape record hashes
the collision copy actually used by the solver, including caps and unions.

Collision searches and held-band sewing clearance follow garment particle
spacing. Settling is measured against the size of the garment's largest piece. Fabric thickness,
the solver's 0.5 mm clearance, gravity and the optional floor remain physical
measurements in meters and seconds. Small garments may need thinner fabric.

Measured with Blender 5.3.1 on this Apple Silicon Mac, one Blender thread:

| Body | First preparation | Cached read |
| --- | ---: | ---: |
| Male reference, 26,126 vertices | 0.131 s | 0.026 s |
| Closed sphere, 200,002 vertices | 0.901 s | 0.131 s |

These times include evaluated-mesh extraction and hashing. Open reference
wrists and necks are covered by a checked-in fixture. Generated tests cover
0.3 m and 5 m bodies, trousers, a skirt, a neck loop, overlapping parts, sheets,
and a turned four-legged body with a long neck. They check inside points and
triangle crossings during draping. Timings can be repeated with
`Blender --background --python tests/measure_any_avatar.py`, with `SANSAR_REPO`
set to a Sansar checkout. Moving avatars during draping and
other operating systems are not covered.
