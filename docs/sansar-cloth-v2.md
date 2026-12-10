# SANSAR_cloth v2: garment file format (draft)

Status: **draft for review.** Nothing reads or writes v2 yet. Field names and
rules may change until the exporter (DesignBlender) and the importer (Sansar
client) both implement it.

This document is the single source of truth for the format. The exporter, the
importer and their tests follow it. When code and this document disagree, fix
one of them in the same change.

## Why v2

Version 1 carries enough for one solver to start from a finished drape. It
drops most of what DesignBlender knows about a garment, and what a fitting
solver needs to redo the drape on another body:

| Missing in v1 | Effect |
|---|---|
| Which body the garment was draped on | The importer has to guess the body and its shape. Refitting after a body change needs the starting body. |
| Seams and folds | Seams are welded and forgotten. Fold angles on seams and internal lines are lost, so every crease rests flat. |
| Fabric in physical units, per piece | One preset name for the whole garment, with solver-specific numbers (`stretch 15000` has no stated unit). Warp/weft, shear and grain are lost. |
| How the garment is held up | Only 0..1 pin weights. A skirt or trousers needs its waistband held on the body, not pinned in space. |
| Layering | No layer order or collision thickness, so a jacket over a shirt cannot be ordered. |
| Trims | Belts, buttons and other small parts must be simulated as cloth or left out. |
| The rest shape | Stored as an opaque binary block that only two hand-matched decoders understand. |

## Overview

A v2 garment is an ordinary glTF 2.0 binary (`.glb`). Any glTF viewer shows it.
The cloth data is the garment mesh itself plus a few custom vertex attributes,
and a root `SANSAR_cloth` extension that describes fabrics, pieces, seams,
attachments, layering and the body the garment was draped on. Per-element lists
are ordinary glTF accessors. There is no opaque payload.

```
garment.glb
├─ mesh 0: the garment, one primitive per render material
│   ├─ POSITION, NORMAL, TEXCOORD_0          drape on the reference body (standard glTF)
│   ├─ _SANSAR_PARTICLE                      which cloth particle each vertex belongs to
│   ├─ _SANSAR_REST                          flat pattern position, meters, piece frame
│   └─ _SANSAR_PIECE                         which pattern piece
└─ extensions.SANSAR_cloth
    ├─ body          what the garment was draped on
    ├─ fabrics       physical cloth properties
    ├─ pieces        name, fabric, grain, layer
    ├─ seams         sewn lines and their fold angles
    ├─ folds         internal fold lines
    ├─ attachments   how the garment is held: body bands, pins, elastic
    ├─ trims         parts that follow the cloth without being simulated
    ├─ layer         order and collision thickness
    ├─ drape         quality of the exported drape (optional)
    └─ source        the DesignBlender document, for re-editing (optional)
```

## Conventions

- **Units:** meters, kilograms, seconds, radians, as in the DesignBlender
  document.
- **Frame:** every position in the file, including extension accessors, is in
  the glTF frame (+Y up), the same frame as `POSITION`. The garment faces the
  same way as the Sansar avatar. In glTF axes that is **−Z**, because Sansar's
  forward +Y maps to glTF −Z. A Sansar point (x, y, z) is stored as (x, z, −y).
- **Geometry is world space:** one node instances the mesh, with an identity
  transform.
- **Indices:** particle, piece, fabric and seam indices count from 0. Integer
  vertex attributes are stored as `FLOAT` with exact integer values (all
  limits are far below 2^24), because Blender's glTF exporter writes custom
  attributes as floats.
- **Extension use:** `SANSAR_cloth` is listed in `extensionsUsed` and not in
  `extensionsRequired`, so viewers that do not know it still show the garment.

## The cloth mesh

The simulated cloth is the garment mesh. Particles are not stored separately.

### Vertex attributes

Every vertex of every **cloth primitive** (all primitives except trims, see
[Trims](#trims)) has:

| Attribute | Type | Meaning |
|---|---|---|
| `POSITION` | VEC3 float | Where the cloth sits in the exported drape, on the body in `body`. |
| `TEXCOORD_0` | VEC2 float | The single UV map. |
| `NORMAL` | VEC3 float | Optional, as in glTF. |
| `_SANSAR_PARTICLE` | SCALAR float (integer) | The particle this vertex belongs to, 0..*n*−1. |
| `_SANSAR_REST` | VEC2 float | This corner's position in the flat pattern, in meters, in its piece's own 2D frame (the frame of `Piece.points`). |
| `_SANSAR_PIECE` | SCALAR float (integer) | Index into `pieces`. |

A particle is one simulated point. Vertices are split, sharing a particle,
wherever UV, rest position, piece or material differs across an edge. That
happens at UV seams, at sewn seams (each side keeps its own piece and rest
position) and at material borders.

Rules:

1. Particles are numbered 0..*n*−1 with no gaps, and *n* equals
   `particleCount`.
2. All vertices of one particle have bitwise-identical `POSITION`.
3. The particle triangles are the cloth primitives' triangles, concatenated in
   primitive order, with each corner replaced by its `_SANSAR_PARTICLE`. A
   particle triangle must have three distinct particles. No two triangles may
   use the same particle edge in the same direction: overlapping or
   inconsistently wound faces are rejected, as in v1.
4. The rest triangle of each face is its three `_SANSAR_REST` corners. It must
   not be degenerate: rejected when area² < 1e-15 m⁴ or
   area² < 1e-12 × (longest edge)⁴. That is v1's rule with a 10× float margin.
5. All three corners of a face have the same `_SANSAR_PIECE`.
6. Every particle is used by at least one triangle.

The rest metric comes only from `_SANSAR_REST`. The unstretched length of an
edge is its length in the flat pattern, not in the drape. The rest bending
angle is zero (flat) except along seams and folds that give an angle. The
drape's `POSITION` is the starting state, not a rest shape.

### Grain

A piece's warp runs along `pieces[i].grain` radians counterclockwise from the
piece's local +Y, in `_SANSAR_REST` coordinates. Weft is perpendicular to warp.
That is the DesignBlender `Piece.grain` convention.

## Extension object

Root `extensions.SANSAR_cloth`:

| Field | Required | Type | Meaning |
|---|---|---|---|
| `schemaVersion` | yes | integer | `2` |
| `mesh` | yes | integer | The garment mesh. `0`. |
| `particleCount` | yes | integer | *n*. |
| `body` | yes | object | [Body](#body) |
| `fabrics` | yes | array | [Fabrics](#fabrics), at least one |
| `pieces` | yes | array | [Pieces](#pieces), at least one |
| `seams` | no | array | [Seams](#seams) |
| `folds` | no | array | [Folds](#folds) |
| `attachments` | no | array | [Attachments](#attachments) |
| `trims` | no | array | [Trims](#trims) |
| `layer` | no | object | [Layer](#layer) |
| `drape` | no | object | [Drape quality](#drape-quality) |
| `source` | no | object | [Source document](#source-document) |
| `exporter` | no | object | `{ "name", "version", "blender" }`, for diagnostics only |

Readers reject unknown fields inside `SANSAR_cloth`, so a typo cannot pass
silently. A future minor addition bumps `schemaVersion`.

### Body

The body the drape in `POSITION` was computed on.

```json
"body": {
  "kind": "stock",
  "id": "sansar-male-1",
  "morphs": { "spine1_GRP_MORPH": [1.15, 1.15, 1.15] },
  "pose": "bind",
  "meshSha256": "…",
  "clearance": 0.002
}
```

| Field | Required | Meaning |
|---|---|---|
| `kind` | yes | `"stock"`, a Sansar reference body, or `"custom"`, any other mesh. |
| `id` | for `stock` | Reference body identifier, from the list Sansar publishes (see [Open questions](#open-questions)). |
| `morphs` | no | Sansar body-shape settings applied to the reference body: morph bone name to `[sx, sy, sz]` group scale, as set by the Lookbook Morph tool. Omitted means the unmorphed body. |
| `pose` | yes | `"bind"`. The only pose for now. |
| `meshSha256` | no | SHA-256 of the body mesh as the exporter used it (positions as little-endian float32 xyz, then uint32 triangle indices). It lets the importer tell whether its body matches. |
| `clearance` | no | The smallest cloth-to-body gap the exporter measured, in meters. |

The importer uses `body` to choose its starting state. If the wearer's body
matches, it starts from `POSITION`. If the wearer's body differs (another
shape, or another body type), it first carries the drape from this body to the
wearer's, then settles it. A `custom` body can only be matched by hash, so the
garment is refit from the drape as a best effort.

### Fabrics

Physical properties, with the same fields and meanings as DesignBlender's
`Fabric` (renamed to camelCase). Solvers
convert these to their own parameters. No solver-specific numbers appear in
the file.

| Field | Unit | Meaning |
|---|---|---|
| `name` | | Display name. |
| `preset` | | Optional hint, such as `"cotton"`. Readers must not depend on it. |
| `density` | kg/m² | Mass per area. |
| `stretchWarp`, `stretchWeft` | N/m | Tension per unit strain along warp and weft. |
| `shear` | N/m | In-plane shear stiffness. |
| `bendWarp`, `bendWeft` | N·m | Bending stiffness for the warp and weft directions, as DesignBlender's `Fabric.bend_warp` and `bend_weft`. |
| `friction` | | Coulomb coefficient against the body and other cloth. |
| `thickness` | m | Cloth thickness; also the minimum self-contact distance. |
| `damping` | 1/s | Optional. The importer chooses one if omitted. |

Allowed ranges (inclusive unless noted): `density` > 0 and ≤ 10; stretch and
shear > 0 and ≤ 1e7; bend 0..1; `friction` 0..1; `thickness` 0.0001..0.05;
`damping` 0..100.

### Pieces

```json
"pieces": [
  { "name": "Front", "fabric": 0, "grain": 0.0 },
  { "name": "Back",  "fabric": 0, "grain": 0.0 }
]
```

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Piece name from the document. |
| `fabric` | yes | Index into `fabrics`. |
| `grain` | no | Warp angle, radians, default 0. See [Grain](#grain). |
| `id` | no | DesignBlender piece ID (`"piece-3"`), for round trips. |

### Seams

A sewn line. A seam can be **welded**: both sides share particles, so the
cloth is one connected mesh. Or it can be **stitched**: the sides have
separate particles, held by stitch constraints that a solver closes. Either
way the seam stays in the file, so a solver knows where it is and how it
folds.

```json
"seams": [
  { "name": "Side seam L", "kind": "welded", "particles": 7,
    "fold": { "angle": 0.0, "direction": "mountain" } },
  { "name": "Waistband", "kind": "stitched", "pairs": 8, "restLength": 9 }
]
```

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | |
| `kind` | yes | `"welded"` or `"stitched"`. |
| `particles` | welded | Accessor: SCALAR uint32, the seam's particles in order along the line. |
| `pairs` | stitched | Accessor: VEC2 uint32, particle pairs to sew. |
| `restLength` | no | Accessor: SCALAR float, one rest length per pair in meters. Default 0 (sewn shut). |
| `fold` | no | Rest fold across the seam, as DesignBlender `Fold`: `angle` 0 (flat) to π (folded onto itself), `direction` `"mountain"` or `"valley"` seen from the front of the cloth. Default flat. |
| `id` | no | DesignBlender seam ID. |

The rest bending angle across every particle edge on the seam line is the
seam's fold. Seams of either kind may share particles with other seams, as
where three pieces meet.

### Folds

Internal fold lines (DesignBlender `InternalLine` with a fold). Same fields as
a welded seam: `name`, `particles` (accessor, in order), `fold`, optional `id`.
The particles must lie on mesh edges of one piece.

### Attachments

How the garment is held, other than by resting on the body. Each attachment
names its particles with an accessor (SCALAR uint32) and, where it makes
sense, an optional per-particle `weights` accessor (SCALAR float, 0..1,
default 1).

| `kind` | Extra fields | Meaning |
|---|---|---|
| `"body"` | `region`, optional `stiffness` (N/m³), optional `maxSlide` (m) | Held softly to the nearest body surface: a waistband on the hips, a collar at the neck. `region` names where it sits: `neck`, `shoulders`, `chest`, `waist`, `hips`, `wrists`, `ankles` or `other`, so an importer can match it on another body. `stiffness` is force per meter of displacement per square meter of cloth. The importer chooses one if omitted. |
| `"pin"` | | Held at its `POSITION` in space. The v1 pin. For props and tests, not worn clothing. |
| `"elastic"` | `restScale` | The particles form a band (in order, closed if the first and last are adjacent) whose rest length is scaled by `restScale` (0.5..1), so it grips. For waistbands and cuffs. |

A worn garment should have at least one `body` or `elastic` attachment. An
importer may add a default support band when there is none, and should warn
that it did.

### Trims

Parts that are drawn and follow the cloth but are not simulated: a belt
buckle, buttons, a logo patch, a stiff badge. A trim is a whole primitive of
the garment mesh.

```json
"trims": [ { "name": "Buckle", "primitive": 2, "binding": "follow" } ]
```

A trim primitive's vertices have no `_SANSAR_PARTICLE`, `_SANSAR_REST` or
`_SANSAR_PIECE`. Instead they have:

| Attribute | Type | Meaning |
|---|---|---|
| `_SANSAR_BIND_TRIANGLE` | SCALAR float (integer) | Index of the particle triangle this vertex follows. |
| `_SANSAR_BIND_COORD` | VEC3 float | Barycentric *u*, *v* in that triangle, then the offset along its normal, in meters. |

`binding` is `"follow"`: each vertex follows its triangle and deforms with
the cloth. The alternative, `"rigid"`, moves the whole trim as one rigid body
fitted to its bound triangles. Trims are excluded from cloth collision, and
their mass is ignored. A heavy trim should be modelled as cloth.

### Layer

```json
"layer": { "order": 2, "category": "top", "thickness": 0.003 }
```

| Field | Meaning |
|---|---|
| `order` | 0 is closest to the skin. Higher layers are fitted over lower ones. |
| `category` | `underwear`, `top`, `bottom`, `dress`, `outer`, `accessory`. Used to pick a default order when two garments share one. |
| `thickness` | Collision offset in meters that garments above this one keep from it. |

### Drape quality

Optional measurements the exporter made on its drape, so the importer can
skip work and report regressions.

```json
"drape": { "maxStretch": 1.064, "minBodyGap": 0.0021, "bodyPenetrations": 0, "selfIntersections": 0 }
```

`maxStretch` is the largest drape-to-rest edge length ratio.
`bodyPenetrations` and `selfIntersections` count particles inside the body and
pairs of crossing triangles.

### Source document

```json
"source": { "format": "designblender", "schemaVersion": 1, "bufferView": 9 }
```

The DesignBlender garment document as UTF-8 JSON in a bufferView. It lets
DesignBlender reopen a published garment for editing. Sansar ignores it. Its
size counts toward the file limit.

## Limits

| Item | Limit |
|---|---|
| File size | 256 MB |
| JSON chunk | 16 MB, nesting depth 64 |
| Particles | 50,000 |
| Render vertices | 300,000 |
| Triangles | 100,000 |
| Primitives (materials and trims) | 1..256 |
| Images | 8, PNG or JPEG, each ≤ 8192 × 8192, 64 Mpx total |
| Fabrics, pieces | 256 each |
| Seams, folds, attachments, trims | 4,096 each |

## Container rules (unchanged from v1)

- One buffer, held in the GLB binary chunk, with no URIs anywhere.
- Images are embedded through bufferViews.
- Texture samplers repeat.
- No skins, animations, cameras, lights or morph targets.
- No vertex colors, joints or weights. Sansar computes skinning after fitting.
- Exactly one UV map.
- No glTF extensions other than `SANSAR_cloth`.
- Materials: no alpha blending (opaque or alpha clip only), and normal map
  strength must be 1.

The existing exporter checks (`sansar_glb.check_render_content`) keep their
current messages.

## Validation summary

A reader rejects the file, naming the first problem, when:

- The container breaks a rule in [Container rules](#container-rules-unchanged-from-v1)
  or [Limits](#limits).
- `schemaVersion` is not 2, a required field is missing, or an unknown field
  is present.
- Any index (particle, piece, fabric, primitive, accessor, bufferView,
  triangle) is out of range.
- A vertex of a cloth primitive is missing `_SANSAR_PARTICLE`, `_SANSAR_REST`
  or `_SANSAR_PIECE`, or a trim vertex is missing its binding attributes.
- Any cloth mesh rule 1–6 fails.
- A value is non-finite, a coordinate is more than 100 m from the origin, or a
  fabric value is out of range.
- A seam or fold line is not a connected path of mesh edges. A stitched pair
  joins a particle to itself, or appears twice.
- An attachment weight is outside 0..1, or `restScale` is outside 0.5..1.

## Changes from v1

| v1 | v2 |
|---|---|
| `SCLTHP01` binary payload in `payloadBufferView` | Removed. Particles, rest and topology are vertex attributes on the garment mesh. |
| Payload positions in Sansar Z-up | Everything in the glTF frame, like `POSITION`. |
| Rest: per-particle `rest` plus optional per-corner `corner_rest` (VEC3, z = 0) | Per-corner `_SANSAR_REST` (VEC2) in each piece's own frame, plus `_SANSAR_PIECE`. |
| One `fabricPreset` name; six solver numbers | Physical `fabrics[]` per piece, with warp/weft, shear and grain. |
| Pin weights per particle | `attachments[]`: body bands, pins, elastic. |
| Welded seams disappear; stitched seams are bare pairs | `seams[]` keep welded and stitched seams, with fold angles. `folds[]` for internal lines. |
| No body information | `body` (required). |
| No layering or trims | `layer`, `trims[]`. |
| Separate render and simulation triangle lists, kept parallel | One triangle list; the simulation triangle is derived through `_SANSAR_PARTICLE`. |

There is no compatibility path. v1 was never shipped, so readers implement v2
only and v1 test files are re-exported.

## How Sansar uses each part

| Part | Lookbook fitting (neural and PBD) | In-world cloth |
|---|---|---|
| `POSITION` + `body` | Starting drape. A different wearer body is reached by carrying the drape over from `body`. | Bind-pose shape for skinning. |
| `_SANSAR_REST`, seams, folds | Rest lengths and rest bending angles. | Same. |
| `fabrics`, `pieces.grain` | Material parameters per triangle. | Same. |
| `attachments` | Support bands that hold the garment while it settles. | Same, plus the attachment regions. |
| `layer` | Fitting order over other worn garments. | Collision order. |
| `trims` | Drawn with the cloth, not simulated. | Same. |
| `drape` | Skips start recovery when the body matches and the drape is clean. | Not used. |

## Open questions

1. **Reference bodies.** Sansar should publish its reference bodies (stock
   male and female, bind pose, facing as above) with stable `id`s and hashes,
   so DesignBlender can drape on exactly what the importer uses. Where should
   they live, and in what format?
2. **Morph names.** Should `morphs` use the Lookbook's internal morph bone
   names, or a public set of body-shape parameters that Sansar maps?
3. **Stiffness defaults.** If `stiffness` on a `body` attachment is omitted,
   should the importer's default be part of this spec? Calibrated fits today
   use about 60–180 N/m for each 15 mm × 15 mm of cloth.
4. **Rigid trims.** Is `"rigid"` needed now, or is `"follow"` enough to start?
5. **Several garments in one file** (an outfit). v2 has one garment per file.
6. **Custom bodies.** Embed the body mesh in the file for `custom`, or keep
   the hash only?
