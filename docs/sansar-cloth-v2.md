# SANSAR_cloth v2: garment file format (draft)

Status: **draft, exporter implemented.** DesignBlender exports and validates v2.
The Sansar reader passed the seven [fixture checks](#example-files-and-validation-status).
Field names and rules may change until both sides implement v2.

This document is the single source of truth for the format. The exporter, the
importer and their tests follow it. When code and this document disagree, fix
one of them in the same change.

## Why v2

Version 1 carries enough for one solver to start from a finished drape. It
drops most of what DesignBlender knows about a garment, and what a fitting
solver needs to redo the drape on another body:

| Missing in v1 | Effect |
|---|---|
| Which body the garment was draped on | An optional starting-state hint is lost. Clothes must still work without it, on any avatar. |
| Seams and folds | Seams are welded and forgotten. Fold angles on seams and internal lines are lost, so every crease rests flat. |
| Fabric in physical units, per piece | One preset name for the whole garment, with solver-specific numbers (`stretch 15000` has no stated unit). Warp/weft, shear and grain are lost. |
| How the garment is held up | Only 0..1 pin weights. A waistband can be held softly to the body instead of pinned in space. |
| Layering | No piece or garment order, or separate physical thickness and contact distance. |
| The rest shape | Stored as an opaque binary block that only two hand-matched decoders understand. |

## Overview

A v2 garment is an ordinary glTF 2.0 binary (`.glb`). Any glTF viewer shows it.
The cloth data is the garment mesh itself plus a few custom vertex attributes,
and a root `SANSAR_cloth` extension that describes fabrics, pieces, seams,
attachments, layering and, optionally, the body the garment was draped on.
Per-element lists are ordinary glTF accessors. There is no opaque payload.

```
garment.glb
├─ mesh 0: the garment, one primitive per render material
│   ├─ POSITION, NORMAL, TEXCOORD_0          exported drape (standard glTF)
│   ├─ _SANSAR_PARTICLE                      which cloth particle each vertex belongs to
│   ├─ _SANSAR_REST                          flat pattern position, meters, piece frame
│   └─ _SANSAR_PIECE                         which pattern piece
└─ extensions.SANSAR_cloth
    ├─ body               drape provenance (optional)
    ├─ fabrics            physical cloth properties
    ├─ pieces             name, fabric, grain, layer, pressure
    ├─ triangleRestScale  local rest-size multipliers (optional)
    ├─ seams              sewn lines and their fold angles (optional)
    ├─ folds              internal fold lines (optional)
    ├─ attachments        body areas, user pins, elastic bands (optional)
    ├─ layer              garment order and collision offset (optional)
    └─ exporter           diagnostic version strings (optional)
```

There is one garment per file. Custom body meshes are not embedded.

## Conventions

- **Units:** meters, kilograms, seconds, radians, as in the DesignBlender
  document.
- **Frame:** `POSITION`, and nothing else in the cloth data, uses the glTF
  axes (+Y up). The garment initially faces **−Z**: Sansar's forward +Y maps
  to glTF −Z. A Sansar point (x, y, z) is stored as (x, z, −y). Standard glTF
  normals follow that axis conversion. `_SANSAR_REST` and `grain` stay in
  the piece's own 2D frame; they are not rotated into glTF axes.
- **Placement:** one node instances the mesh, with an identity transform.
  Facing is only a starting orientation. The wearer can be human or nonhuman,
  with any proportions, position, rotation and scale. Users can move, rotate,
  uniformly scale, pin, simulate and shrink the garment to fit.
- **Import scales:** the importer must offer independent positive uniform
  scales for `POSITION` and rest size. Rest size supports 0.1..10 inclusive,
  default 1. This is an import control, not a stored field. It multiplies
  `_SANSAR_REST` in addition to `triangleRestScale`; it does not scale
  `POSITION`. Position scale does not change the rest metric. The file's
  coordinate and triangle checks apply before these user controls.
- **Indices:** particle, piece, fabric and seam indices count from 0.
  `_SANSAR_PARTICLE` and `_SANSAR_PIECE` use non-normalized `FLOAT` with exact
  integer values, because Blender's glTF exporter writes custom attributes
  as floats. Fractions are rejected, never rounded. All limits are below 2^24.
  Particle lists and pairs use non-normalized `UNSIGNED_SHORT`; mesh indices
  use glTF's unsigned index types, including `UNSIGNED_INT` when needed.
- **Extension use:** `SANSAR_cloth` is listed in `extensionsUsed` and not in
  `extensionsRequired`, so viewers that do not know it still show the garment.

## The cloth mesh

The simulated cloth is the garment mesh. Particles are not stored separately.
Every primitive is indexed `TRIANGLES` (mode 4, the glTF default).

### Vertex attributes

Every vertex of every primitive has:

| Attribute | Type | Meaning |
|---|---|---|
| `POSITION` | VEC3 float | Where the cloth sits in the exported drape. `body`, if present, records the body used. |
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
2. All vertices of one particle have bitwise-identical float32 `POSITION`.
3. The particle triangles are the primitives' triangles, concatenated in
   primitive order, with each corner replaced by its `_SANSAR_PARTICLE`.
   A particle triangle must have three distinct particles. No two triangles
   may use the same three particles, regardless of order. No two triangles
   may use the same particle edge in the same direction: overlapping or
   inconsistently wound faces are rejected, as in v1.
4. The rest triangle of each face is its three decoded float32 `_SANSAR_REST`
   corners. Let C be the squared cross product of its two edge vectors, in
   m⁴, and L its longest edge length in meters. Reject when C < 1e-15 m⁴ or
   C < 1e-12 × L⁴. Repeat this check after `triangleRestScale`. This is a
   squared cross product, not squared triangle area (which is C / 4).
5. All three corners of a face have the same `_SANSAR_PIECE`.
6. Every particle is used by at least one triangle.
7. For each draped triangle, the magnitude of the cross product of its
   decoded `POSITION` edge vectors must be at least 1e-10 m².

The rest metric comes only from `_SANSAR_REST` and `triangleRestScale`.
The unstretched length of an edge is its length in that triangle's scaled
flat pattern, not in the drape. Rest bending is flat except where seams or
folds specify an angle. `POSITION` is the starting state, not a rest shape.

### Grain

A piece's warp runs along `pieces[i].grain` radians counterclockwise from the
piece's local +Y, in `_SANSAR_REST` coordinates. Weft is perpendicular to warp.
That is the DesignBlender `Piece.grain` convention.

### Triangle rest scale

`triangleRestScale` is an optional SCALAR `FLOAT` accessor, non-normalized,
with one value per cloth triangle in particle-triangle order. Values are
0.1..10 inclusive. Omitted means 1 for every triangle. A value s multiplies
both rest edge vectors of that triangle by s, so lengths scale by s and
rest area by s². It does not change `POSITION`, UVs or grain.

This permits local shrinking without splitting almost every render vertex.
Neighboring triangles may have different rest lengths for their shared edge;
their rest charts need not fit into one flat layout. Membrane forces and
rest areas use each triangle's own metric. A solver needing one hinge length
uses the arithmetic mean of the two incident rest-edge lengths.

## Extension object

Root `extensions.SANSAR_cloth`:

| Field | Required | Type | Meaning |
|---|---|---|---|
| `schemaVersion` | yes | integer | `2` |
| `mesh` | yes | integer | The garment mesh. `0`. |
| `particleCount` | yes | integer | *n*, 1..50,000. |
| `body` | no | object | [Body](#body), provenance only. |
| `fabrics` | yes | array | [Fabrics](#fabrics), at least one. |
| `pieces` | yes | array | [Pieces](#pieces), at least one. |
| `triangleRestScale` | no | integer | Accessor described in [Triangle rest scale](#triangle-rest-scale). |
| `seams` | no | array | [Seams](#seams). |
| `folds` | no | array | [Folds](#folds). |
| `attachments` | no | array | [Attachments](#attachments). |
| `layer` | no | object | [Layer](#layer). |
| `exporter` | no | object | Required strings `name`, `version`, `blender` when present; diagnostics only. |

Readers reject unknown fields throughout `SANSAR_cloth`, including nested
objects, so a typo cannot pass silently. A future addition bumps
`schemaVersion`. Optional arrays default to empty.

### Body

Optional provenance: the body the drape in `POSITION` was computed on.
Import, manual placement and refitting must work the same without it.

```json
"body": { "kind": "custom", "pose": "bind", "clearance": 0.002 }
```

| Field | Required | Meaning |
|---|---|---|
| `kind` | yes | `"stock"`, a Sansar reference body, or `"custom"`, any other mesh. |
| `id` | for `stock` | Reference body identifier. An unknown ID is a valid, unused hint. |
| `pose` | yes | `"bind"`. The only pose for now. |
| `meshSha256` | no | 64 hexadecimal digits: SHA-256 of the body mesh as the exporter used it (little-endian float32 xyz positions, then uint32 triangle indices). A starting-state hint, not proof of a match. |
| `clearance` | no | Smallest measured cloth-to-body gap, meters; may be negative for penetration. |

Body IDs and hashes may help choose a starting state. A byte hash often
changes after re-export. Compare candidate reference geometry in the same
frame with a position tolerance of 0.1 mm; a hash match alone must not skip
geometric checks. Missing or unmatched provenance must not block importing
or fitting on another wearer. There is no embedded body mesh, including for
`custom`.

**Reference bodies.** Sansar publishes its reference avatars on
docs.sansar.com:

| `id` | File |
|---|---|
| `sansar-av2-male` | https://docs.sansar.com/downloads/av2-high-male.fbx |
| `sansar-av2-female` | https://docs.sansar.com/downloads/av2-high-female.fbx |

An exporter that matches one of these within the tolerance above may write
`kind: "stock"` and its `id`. Garments may still be authored on, and worn
by, any avatar, so `body` stays optional. Body morph naming is undecided;
`morphs` is not a field in this version.

### Fabrics

Physical properties, named like DesignBlender's `Fabric` in camelCase.
Solvers convert these to their own parameters. Interfacing is another fabric
with stiffer values; it needs no separate field.

| Field | Required | Unit | Meaning |
|---|---|---|---|
| `name` | yes | | Display name. |
| `preset` | no | | Hint, such as `"cotton"`. Readers must not depend on it. |
| `density` | yes | kg/m² | Mass per scaled rest area. |
| `stretchWarp`, `stretchWeft` | yes | N/m | Sheet Young moduli along warp and weft. |
| `shear` | yes | N/m | In-plane shear modulus, using engineering shear strain. |
| `bendWarp`, `bendWeft` | yes | N·m | Sheet bending moduli along warp and weft. |
| `poisson` | no | | Warp-to-weft Poisson ratio; default 1/3. |
| `friction` | yes | | Coulomb coefficient against the body and other cloth. |
| `thickness` | yes | m | Physical cloth thickness, independent of collision distance. |
| `contactDistance` | no | m | Contact activation distance for self and body contact; default 0.002. It is a solver radius, not twice that radius or an added physical thickness. |
| `damping` | no | 1/s | Velocity decay rate; default 5. |

Allowed ranges (inclusive unless noted): `density` > 0 and ≤ 10; stretch and
shear > 0 and ≤ 1e7; bend 0..1; `poisson` 0..0.49; `friction` 0..1;
`thickness` and `contactDistance` 0.0001..0.05; `damping` 0..100.

#### Material model and conversion

The sheet model is orthotropic plane stress. Set E_w = `stretchWarp`,
E_f = `stretchWeft`, G = `shear`, ν_w = `poisson`, ν_f = ν_w E_f / E_w,
and D = 1 − ν_w ν_f. Require D > 0. For warp strain ε_w, weft strain ε_f
and engineering shear γ, the small-strain energy per rest area is

```
W = (E_w ε_w² + 2 ν_w E_f ε_w ε_f + E_f ε_f²) / (2 D) + G γ² / 2.
```

Mass is `density` × scaled rest area, divided equally among the triangle's
three particles. For directional curvature κ_w, κ_f, the bending energy per
rest area is (`bendWarp` κ_w² + `bendWeft` κ_f²) / 2. These formulas define
the file's stiffness semantics; they do not claim equivalence to old preset
numbers or any particular PBD solver.

The first Sansar neural implementation will approximate the membrane by its
isotropic stable Neo-Hookean model, using the 2D rest deformation gradient.
The proposed conversion averages the measured extension and shear moduli:

```
E = (E_w + E_f + 2 (1 + ν_w) G) / 3
mu = E / (2 (1 + ν_w))
lambda = E ν_w / (1 − ν_w²)
```

This preserves an already isotropic input where E_w = E_f = E and
G = E / (2 (1 + ν_w)). Otherwise it loses anisotropy. These are sheet Lamé
parameters in N/m; do not multiply them by `thickness` again.

For bending, the first conversion takes B = (`bendWarp` + `bendWeft`) / 2
and uses B numerically as the neural hinge coefficient, whose stored hinge
weight is that coefficient × rest hinge length. This is an approximate
conversion to the current discrete model, not a calibrated match to the
sheet curvature energy. Rest bending in the first version is flat.

Damping means v(t + Δt) = exp(−`damping` × Δt) v(t) before force integration,
with Δt in seconds. Readers use 5 s⁻¹ when the field is absent.

DesignBlender writes **−120 ln(0.985) ≈ 1.81364 s⁻¹** on every fabric,
including interfacing. To measure this, let a free 20 cm square fall for
12 steps of 1/120 s, then turn off gravity. With no wind, holds or contact,
the distance moved each step was 0.985 times the previous step's distance.
After one second the square retained 0.985¹²⁰ ≈ 16.31% of its speed.
The exported rate describes free motion. The extra damping used while
sewing or settling depends on the simulation state and stays in the solver.

The present neural API has one material and one global damping rate per
garment. The proposed importer averages the converted fabric parameters
and damping, weighting each fabric by its scaled rest area. This gives an
approximation for garments with several fabrics.

### Pieces

```json
"pieces": [
  { "name": "Front", "fabric": 0, "grain": 0.0, "layer": 0 },
  { "name": "Back", "fabric": 0, "pressure": 0.0 }
]
```

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Piece name from the document. |
| `fabric` | yes | Index into `fabrics`. |
| `grain` | no | Warp angle, radians, default 0. See [Grain](#grain). |
| `id` | no | DesignBlender piece ID (`"piece-3"`), for round trips. |
| `layer` | no | Integer −1000..1000, default 0; higher is further out within this garment. |
| `pressure` | no | Signed pressure in Pa, default 0; positive along the cloth's front normal, defined by triangle winding. Triangle force is pressure × current triangle area × front unit normal, divided equally among its particles. |

### Seams

A sewn line can be **welded** (both sides share particles) or **stitched**
(separate particles held by sewing constraints). The seam remains in the
file so a solver knows where it is and how it folds.

```json
"seams": [
  { "name": "Side seam L", "kind": "welded", "particles": 7,
    "fold": { "angle": 0.0, "direction": "mountain" } },
  { "name": "Waistband", "kind": "stitched", "pairs": 8, "restLength": 9 }
]
```

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Display name. |
| `kind` | yes | `"welded"` or `"stitched"`. |
| `particles` | welded | Accessor: SCALAR `UNSIGNED_SHORT`, non-normalized, particles in edge-path order; at least two. Not present for stitched seams. |
| `pairs` | stitched | Accessor: VEC2 `UNSIGNED_SHORT`, non-normalized, particle pairs to sew; at least one. Not present for welded seams. |
| `restLength` | no, stitched only | Accessor: SCALAR float, one nonnegative rest length per pair, meters. Default 0 (sewn shut). |
| `fold` | no | Required `angle` 0..π (0 flat, π folded onto itself) and `direction`, `"mountain"` or `"valley"`, seen from the front of the cloth. Omitted means flat. |
| `id` | no | DesignBlender seam ID. |

A welded line is a connected path of mesh edges. Each consecutive particle
pair must be an edge. Its fold applies across each edge with two incident
triangles. Seams may share particles where pieces meet.

A stitched seam **with `fold` present**, even with angle 0, has ordered pairs
(a_i, b_i). Each side must be a connected path of mesh edges. For matching
segments (a_i, a_i+1) and (b_i, b_i+1), require boundary edges, each with one
incident triangle. The fold is the rest dihedral between those triangles
when matching endpoints are sewn together; view the first side's triangle
from its front to choose mountain or valley. Without `fold`, pairs can be
an unordered set, for example fastened buttons; no edge-path check applies.

The first pair, the last pair or both may be (p, p), marking a shared dart
tip. A diamond dart has a tip at each end. A tip adds no sewing force and has
no rest length: its `restLength`, if stored, must be 0. At least one pair must
join two different particles, so a seam made only of tips is rejected. Reject
self-pairs anywhere else and duplicate unordered pairs across stitched seams.
A folded dart still has at least two pairs, and both paths must reach each
tip along edges.

### Folds

Internal fold lines (DesignBlender `InternalLine` with a fold). Required
fields are `name`, `particles` (SCALAR non-normalized `UNSIGNED_SHORT`
accessor, at least two, in edge-path order) and `fold` (same object as above);
`id` is optional. Every segment must be an edge with two incident triangles
of the same piece. The fold supplies their rest dihedral.

### Attachments

Attachments are starting values. Users can change or remove them. None is
required; a scarf can have no attachments. The importer does not invent a
support band when they are absent. Frozen pieces do not become pins.

Each attachment has required `name`, `kind` and `particles` (SCALAR
non-normalized `UNSIGNED_SHORT` accessor, at least one entry), and optional
`weights` (SCALAR float, one per particle, 0..1, default 1) for body or pin
attachments. Lists have no repeated particles. Other fields depend on kind:

| `kind` | Extra fields | Meaning |
|---|---|---|
| `"body"` | Optional `region`, `stiffness`, `maxSlide` | Particles covering a cloth area held softly to the nearest body surface. `region` is only a label: `neck`, `shoulders`, `upperArms`, `chest`, `waist`, `hips`, `thighs`, `wrists`, `ankles` or `other`. |
| `"pin"` | None | Only pins the user placed, held at the imported `POSITION` in space. |
| `"elastic"` | Required `relaxed`, `strength`; optional `closed` | An ordered path of mesh edges whose relaxed length is smaller than its pattern length. `closed` defaults to false. No weights. |

For body supports, `stiffness` is N/m³, default **500,000**, finite and
nonnegative. A particle's rest area A_i is one third of the sum of its
incident scaled rest-triangle areas, including both sides of a welded seam.
The force is

```
F_i = stiffness × weight_i × A_i × (target_i − position_i).
```

Thus refinement does not make a supported area stiffer. Targets preserve
the starting cloth-to-surface offset and follow the wearer's surface.
Optional `maxSlide` is a nonnegative tangential travel limit in meters;
omitted means the surface anchor is fixed. The current solver represents
the resulting target and spring, but surface binding and sliding policy
must be supplied by the importer.

For pins, weight 1 fixes position, weight 0 releases it. For 0 < w < 1,
use a soft pin with stiffness 500,000 × A_i × w / (1 − w) N/m. Body supports
remain soft even at weight 1. When a user pin and a body support overlap,
the pin takes precedence.

For elastic bands, `relaxed` is relaxed length ÷ pattern length, 0.5 ≤
`relaxed` < 1. `strength` is finite and nonnegative, in N: the pull at
pattern length. Each neighboring pair must be a mesh edge. For `closed:
true`, also check the last-to-first edge; do not repeat the first particle
in the list. Open paths need two particles, closed paths at least three.
For pattern edge length L and current length l, the pull toward the neighbor is

```
strength × max(0, l − relaxed × L) / ((1 − relaxed) × L).
```

Use the mean incident scaled rest-edge length for L when two triangles
disagree. This is tension only: there is no compressive push.

### Layer

Optional garment ordering, separate from `pieces[].layer`:

```json
"layer": { "order": 2, "category": "top", "thickness": 0.003 }
```

All three fields are required when `layer` is present.

| Field | Meaning |
|---|---|
| `order` | Integer −1000..1000; 0 is closest to the skin. Higher layers are fitted over lower ones. |
| `category` | `underwear`, `top`, `bottom`, `dress`, `outer`, `accessory`. Used to choose an order when two garments share one. |
| `thickness` | Collision offset in meters, 0..0.05, that garments above this one keep from it. Separate from physical fabric thickness and contact activation distance. |

## Limits

| Item | Limit |
|---|---|
| File size | 256 MB |
| JSON chunk | 16 MB, nesting depth 64 |
| Particles | 1..50,000 |
| Render vertices | 300,000 |
| Triangles | 1..100,000 |
| Primitives (render materials) | 1..256 |
| Images | 8, PNG or JPEG, each ≤ 8192 × 8192, 64 Mpx total |
| Fabrics, pieces | 1..256 each |
| Seams, folds, attachments | 4,096 objects each |
| Seam, fold and attachment entries combined | 1,000,000, counting repeats: one per particle-list element or stitched pair, including dart tips and repeated accessor references. Weights and rest lengths do not count a second time. |

## Container rules (unchanged from v1)

- One buffer, held in the GLB binary chunk, with no URIs anywhere.
- Images are embedded through bufferViews.
- Texture samplers repeat.
- No skins, animations, cameras, lights or morph targets.
- No vertex colors, joints or weights. Sansar computes skinning after fitting.
  Extension attachment weight accessors are allowed.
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
  is present anywhere inside `SANSAR_cloth`.
- An index (particle, piece, fabric, mesh, accessor, bufferView, buffer,
  render vertex) is out of range, an index attribute is fractional, or an
  accessor has the wrong type, normalization, count or bounds.
- A primitive is missing a required attribute, is not indexed triangles,
  or any cloth mesh rule 1–7 fails.
- A value is non-finite, a position or rest coordinate is more than 100 m
  from its origin, a fabric value is out of range, or its plane-stress
  denominator D is not positive.
- `triangleRestScale` is outside 0.1..10 or does not have one value per triangle.
- A welded seam, internal fold, folded stitched side or elastic band fails
  its edge-path rule; a folded stitched segment is not a boundary edge; an
  internal fold is not between triangles of one piece.
- A stitched pair is duplicated, a self-pair is not the first or last
  pair, a seam has only dart tips, or a rest length is negative, has the wrong
  count or is nonzero at a dart tip.
- An attachment weight is outside 0..1, a body stiffness or `maxSlide` is
  negative, `relaxed` is outside [0.5, 1), `strength` is negative, or `closed`
  is not a boolean. An attachment list repeats a particle or is too short
  for its kind.
- A piece layer or garment order is fractional or outside −1000..1000,
  a pressure is non-finite, or a garment collision offset is outside 0..0.05.

## Changes from v1

| v1 | v2 |
|---|---|
| `SCLTHP01` binary payload in `payloadBufferView` | Removed. Particles, rest and topology are vertex attributes on the garment mesh. |
| Payload positions in Sansar Z-up | `POSITION` in the glTF frame; rest coordinates stay in piece-local 2D frames. |
| Rest: per-particle `rest` plus optional per-corner `corner_rest` (VEC3, z = 0) | Per-corner `_SANSAR_REST` (VEC2), `_SANSAR_PIECE` and optional `triangleRestScale`. |
| One `fabricPreset` name; six solver numbers | Physical `fabrics[]` per piece, with stated material semantics, warp/weft, shear and grain. |
| Pin weights per particle | `attachments[]`: body areas, user pins, elastic paths; all optional. |
| Welded seams disappear; stitched seams are bare pairs | `seams[]` keep welded and stitched seams, folds and dart tips. `folds[]` keeps internal lines. |
| No body information | Optional `body`, used only as a starting-state hint. |
| No layering | Garment `layer` and `pieces[].layer`. |
| Separate render and simulation triangle lists, kept parallel | One triangle list; simulation triangles are derived through `_SANSAR_PARTICLE`. |

There is no compatibility path. v1 was never shipped, so readers implement v2
only and v1 test files are re-exported.

## How Sansar uses each part

The first-version column describes what the current neural solver can
represent and the planned conversion. The Lookbook and in-world columns
describe intended use. Reader tests alone do not establish client support.

| Part | Lookbook fitting | In-world cloth | First version (neural) |
|---|---|---|---|
| `POSITION`, indices, `_SANSAR_PARTICLE` | Starting drape and welded simulation topology. | Fitted shape and topology for skinning and simulation. | Used. Particle IDs preserve authored welding; no proximity weld is needed. |
| `body` | Optional hint for a starting drape on another wearer. | Provenance. | Read but ignored; Sansar refits on the wearer anyway. Body matching is not an import requirement. |
| `_SANSAR_PIECE`, `pieces[].fabric` | Piece membership and materials. | Same. | Used to assign fabrics before conversion; current API has one garment material, so different fabrics are averaged by scaled rest area. |
| `_SANSAR_REST` | Per-corner rest metrics and rest areas. | Same. | Used; per-corner metrics are supported. Charts at a welded particle are kept separate. |
| `triangleRestScale` | Local uniform rest scaling. | Same. | Rest scaling is representable through per-face metrics. The current builder requires shared-edge agreement within 1 µm + 1e-4 relative; arbitrary neighboring scales need that restriction removed and hinge lengths averaged before they work. Do not silently ignore the field. |
| `pieces[].grain` | Warp/weft orientation. | Same. | Read but ignored by the isotropic solver. |
| Welded seams | Sewing provenance and fold locations. | Same. | Welding is already used through particle IDs. Seam fold angles are read but ignored; rest bending is flat. |
| Stitched seam pairs and `restLength` | Sewing and fastenings. | Same. | Zero-rest-length pairs can use the solver's existing stitch constraints, with dart tips skipped. Nonzero rest lengths are read but ignored in the first version; the current stitch representation has no rest-length parameter. |
| Seam `fold`, internal `folds` | Rest bending angles. | Same. | Read but ignored in the first version (flat rest bending), although the solver can store explicit hinge angles. |
| Body attachments, weights, stiffness | Area-weighted soft supports. | Supports following the wearer's surface. | Used as target springs with stiffness × weight × rest area. Surface binding and `maxSlide` need importer target updates; they are not supplied by the solver itself. |
| Pin attachments | User-placed fixed or soft pins. | Same. | Used; hard and soft target pins exist. |
| Elastic attachments | Tension-only bands. | Same. | Read but ignored; no direct tension-only elastic-band constraint. |
| `density` | Rest-area masses. | Same. | Used; different fabrics are approximated by the garment mean. |
| `stretchWarp`, `stretchWeft`, `shear`, `poisson` | Membrane response. | Same. | Used approximately, with the isotropic conversion above. |
| `bendWarp`, `bendWeft` | Bending response. | Same. | Used approximately as averaged hinge stiffness, with flat rest bending. |
| `damping` | Velocity decay. | Same. | Used as a global rate, averaging differing fabrics. |
| `friction` | Body and cloth Coulomb friction. | Same. | Used; separate body and cloth coefficients exist, set from this value. |
| `contactDistance` | Contact activation radius. | Same. | Used for self and body radii; current defaults need not be retained. |
| Fabric `thickness` | Physical thickness. | Same. | Read but ignored; contact uses `contactDistance`. |
| `pieces[].layer`, garment `layer` | Piece and garment fitting order. | Collision order. | Read but ignored; one garment is fitted first. |
| `pieces[].pressure` | Pressure loads. | Same. | Read but ignored. |
| Names, IDs, `preset`, `exporter` | Labels and diagnostics. | Same. | Read as metadata; no solver force. |

Per-corner rest metrics have been tested on one welded garment, in v1 form.
That did not test v2, an importer for arbitrary avatars or the new fabric
conversion. The current prepared fitting path uses selected body profiles;
the avatar-independent import workflow specified here still needs work.

## Example files and validation status

`tests/fixtures/sansar_v2/generate.py` writes `minimal.glb` (one square, two
triangles, required fields only), `full.glb` (two small pieces, every optional
field), `diamond_dart.glb` (a dart with a tip at each end), and four
deliberately invalid files. Its standard-library-only structural self-check
reads the encoded GLBs, accepts the three valid examples,
checks each expected error and verifies that repairing that one defect passes.
The adjacent README lists the errors and commands. This check covers the
rules exercised by the examples; it is not a production importer validator.

The Sansar reader returned the expected result for all seven fixtures
([issue #184](https://github.com/Wookey-Technologies/DesignBlender/issues/184)).
The DesignBlender checker test also replaces JSON objects in the three valid
files with random values of the wrong type, using a fixed seed. Each damaged
copy must raise `GlbError` with a message.

The structural checks passed with normal Python and Blender's bundled
Python. The valid files also loaded in Blender's glTF importer with the
expected triangle counts. The Khronos glTF validator reports no errors or
warnings for any of the seven files. It checks the GLB container and core
glTF data only. The four invalid files break `SANSAR_cloth` rules.
