# Steam

Steam is an isotropic local rest-size multiplier: `(1 - percent/100)` after
piece Shrinkage and before live Fit. Positive values shrink. The brush clamps
at −20% stretch and +40% shrink, with a smaller optional Limit.

Schema 18 adds nullable `Piece.steam`, independently of migration 17. A field
contains a cell size in meters, an affine flat frame and sparse `"i,j"` node
percentages. Empty pieces store `null`. Cells are about 10 mm, finer for small
pieces and coarser for large ones. Bilinear node sampling is averaged over a
triangle's corners. JSON keeps each sparse dictionary on one line; the ordinary
document loader reads it. Sizes share the base-frame field; sampling maps a
size's cloth back into that frame. Changing the base reframes the field.

The brush walks visible triangle edges and sewn connections, using their
current world lengths. It never connects nearby unsewn cloth. The first ray
hit must face the view. Smoothstep falloff weights grid nodes in reached
triangles. This is a conservative mesh approximation of surface distance,
so very coarse triangles give a less round brush. Cuts retain nearby support
nodes; joins resample into the retained field. Copies, mirror pairs, symmetry,
frame changes, starters and uniform garment scaling carry the field.

Library 15 adds `dbs_set_triangle_rest_scales(session, scales, count, spacing)`.
Scales are absolute relative to the session's starting rest, which already
includes saved Steam. The call validates the full array, caps each change at
0.001 per cloth step, and returns the accepted values in place. Unchanged
arrays do no scene work. The worker retains only the newest requested field.
The existing rest snapshot rebuild updates membrane and bend lengths, areas,
masses and rest gaps; its body and self-contact motion checks remain in force.
Collision spacing follows the changed metric. Apply local scale before Fit,
in that order, to match the rounding of a freshly loaded field. The empty
path preserves the existing solver arithmetic. Fit Map stretch uses the scales
published with the displayed positions. Steam colors show the authored field.

Each released stroke saves one undo snapshot. Undo during Simulate stops it
and restores that stroke. Stopped strokes leave the drape still until Simulate.
Animation uses the saved field. Sansar exports the changed corner rest lengths,
keeps pattern UVs, and reports that Steam was included.

`tests/blender/test_steam.py` covers live/saved rest equivalence, Fit and
Shrinkage, settled intrinsic dimensions, holds, pins, frozen cloth, animation,
export, body safety and shaping. Core and mouse tests cover the field and edits.
`tests/render_steam.py` writes before/after hem renders and measurements to
`build/`. `tests/measure_steam.py` compares 600 untouched steps with a main
library built in `build/steam-main-native`; the source and Python adapter come
from `git archive main` into `build/steam-main-source`.
