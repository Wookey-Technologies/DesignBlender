# SPDX-License-Identifier: Apache-2.0
"""Turns a meshed garment and its 3D shape into welded Sansar export data.

Must not import bpy. Blender's glTF exporter handles the visible render mesh;
this module welds seam pairs, packs pattern coordinates for corner rest and UVs,
checks Sansar's format limits, and embeds + verifies the SCLTHP01 payload.
"""

from dataclasses import dataclass, field, replace
import math

import numpy as np

from . import sansar_glb, sansar_payload, sansar_points
from ..core import buttons, checks, cloth_scale, editing, layers, sewing, surface_seams, tacks
from ..core.meshing import MeshError
from ..core.seam_gaps import MAX_SEAM_GAP, SeamGaps
from ..solver import tacks as tack_hold

MAX_COORDINATE = 100.0  # meters
MAX_MATERIALS = 256
# Matches SansarClothFit Topology::addInPlace: length(cross(p1 - p0, p2 - p0)) < 1e-10.
MIN_WELDED_CROSS = 1e-10
_UV_MARGIN = 0.01  # keep packed UVs away from 0 and 1

# Exact solver fabric presets recognized by the Sansar client.
FABRICS = {
    "COTTON": (
        "Cotton",
        "Solver defaults; woven shirt or dress weight",
        dict(density=0.2, stretch=15000.0, bend=0.02, damping=1.0, thickness=0.003, friction=0.3),
    ),
    "SILK": (
        "Silk",
        "Light, fluid drape",
        dict(density=0.08, stretch=8000.0, bend=0.005, damping=0.8, thickness=0.002, friction=0.15),
    ),
    "JERSEY": (
        "Jersey knit",
        "Stretchy knit fabric",
        dict(density=0.18, stretch=3000.0, bend=0.01, damping=1.0, thickness=0.003, friction=0.35),
    ),
    "DENIM": (
        "Denim",
        "Heavy woven fabric that resists folding",
        dict(density=0.4, stretch=40000.0, bend=0.1, damping=1.5, thickness=0.004, friction=0.4),
    ),
    "LEATHER": (
        "Leather",
        "Stiff, heavy material",
        dict(density=0.6, stretch=80000.0, bend=0.3, damping=2.0, thickness=0.005, friction=0.5),
    ),
}
DEFAULT_FABRIC = "COTTON"

FACINGS = (
    ("-Y", "-Y", "Garment faces -Y (Blender default); rotate 180 degrees around Z so it faces Sansar +Y"),
    ("+Y", "+Y", "Garment already faces +Y (Sansar); export as is"),
)
DEFAULT_FACING = "-Y"


class ExportError(ValueError):
    """The garment cannot be exported to Sansar. The message is for the user."""


@dataclass
class MaterialSection:
    name: str
    color: tuple[float, float, float]


@dataclass
class _PatternMesh:
    """Only the geometry used by the exporter. Sewing paths belong to the original mesh."""
    pieces: list
    rest: np.ndarray
    vertex_piece: np.ndarray
    triangles: np.ndarray
    triangle_piece: np.ndarray
    steam_scale: np.ndarray


@dataclass
class WeldedGarment:
    positions: np.ndarray  # (p, 3) Sansar Z-up, +Y facing, meters
    triangles: np.ndarray  # (m, 3) welded particle indices, CCW from front
    corner_rest: np.ndarray  # (m, 3, 3) spread-apart pattern (x, y, 0), meters
    corner_uvs: np.ndarray  # (m, 3, 2) packed into 0..1 at one uniform scale
    materials: list[MaterialSection]
    triangle_material: np.ndarray  # (m,) index into materials
    warnings: list[str]
    texture_mesh: _PatternMesh | None = field(default=None, kw_only=True)


def fabric_items():
    """Enum items for Blender's Fabric property."""
    return [(key, label, description) for key, (label, description, _) in FABRICS.items()]


def prepare(garment, mesh, positions, facing=DEFAULT_FACING, fabric=DEFAULT_FABRIC, material_sections=False,
            *, body=None):
    """Weld seams and build corner rest and UVs. Check point stitches against
    the optional collision body in the same world coordinates as positions.
    """
    if facing not in ("-Y", "+Y"):
        raise ExportError(f"Unknown facing {facing!r}; choose '-Y' or '+Y'.")
    if fabric not in FABRICS:
        raise ExportError(f"Unknown fabric {fabric!r}.")
    if not mesh.pieces or len(mesh.triangles) == 0:
        raise ExportError("There are no pieces to export.")

    positions = np.asarray(positions, dtype=float)
    n_verts = len(mesh.rest)
    if positions.shape != (n_verts, 3) or not np.isfinite(positions).all():
        raise ExportError("The garment's 3D shape is incomplete or has invalid coordinates. Simulate again before exporting.")
    if not np.isfinite(mesh.rest).all():
        raise ExportError("The pattern has invalid coordinates.")

    used = np.zeros(n_verts, dtype=bool)
    used[mesh.triangles] = True
    if not used.all():
        raise ExportError("The garment mesh has vertices that are not part of any triangle.")

    pieces = [garment.piece(pid) for pid in mesh.pieces]
    chains = sewing.sewn_runs(garment, mesh)
    original = mesh
    if any(c.gap for c in chains):
        mesh, vertex_to_particle, welded_pos = _weld_surfaces(garment, pieces, mesh, positions, chains)
    else:
        vertex_to_particle, welded_pos = _weld(pieces, mesh, positions, chains)

    messages = []
    if garment.tacks or any(p.buttons for p in pieces):
        mesh, vertex_to_particle, welded_pos = _fasten(
            garment, pieces, mesh, vertex_to_particle, welded_pos, cloth_scale.mesh_unit(original), messages, body)
    texture_mesh = mesh if isinstance(mesh, _PatternMesh) else None

    if facing == "-Y":
        # Rotate 180 degrees around world Z (proper rotation, det = +1, preserves winding).
        welded_pos[:, 0] = -welded_pos[:, 0]
        welded_pos[:, 1] = -welded_pos[:, 1]

    if np.abs(welded_pos).max() > MAX_COORDINATE:
        raise ExportError(
            f"The garment is more than {int(MAX_COORDINATE)} m from the origin. "
            "Move it closer to the origin before exporting."
        )

    mesh = replace(mesh, triangles=layers.oriented_triangles(garment, mesh))
    triangles = vertex_to_particle[mesh.triangles]
    _check_topology(pieces, mesh, welded_pos, triangles)

    corner_rest, corner_uvs = _layout_pattern(garment, pieces, mesh)
    materials, triangle_material, warnings = _materials(garment, pieces, mesh, fabric, material_sections)
    if any((p.layer or p.pressure) and p.state != 'off' for p in pieces):
        warnings.append('Sansar v1 has no layer or pressure settings. The draped shape is kept; '
                        'layer order and inflation will need support when simulated there.')
    if any((p.steam is not None and bool(p.steam.values)) for p in pieces):
        warnings.append('Steam is included in the exported cloth rest size.')
    if garment.elastics or any(p.shrink_warp or p.shrink_weft or p.interfacing for p in pieces):
        warnings.append('Sansar has no elastic, piece shrinkage or interfacing settings. '
                        'The draped shape and shrunk rest size are kept; the pull and stiffness will differ there.')
    if any(p.buttons or p.buttonholes for p in garment.pieces):
        warnings.append('Sansar export leaves out button and buttonhole geometry.')
    warnings.extend(messages)
    if any(pin.enabled for piece in pieces if piece.state != 'off' for pin in piece.pins):
        warnings.append('Sansar v1 leaves out pins. The draped shape is kept; it will need support when simulated there.')
    if any(item.weight for piece in garment.pieces for item in piece.hardware):
        warnings.append('Sansar v1 has no hardware weight setting. The draped shape is kept; '
                        'the cloth will carry no hardware weight when simulated there.')
    for piece in garment.pieces:
        for item in piece.hardware:
            warnings.append(f'Sansar export leaves out hardware: {item.name} ({piece.name}).')
    if garment.trims:
        warnings.append('Sansar export leaves out piping and binding geometry.')
    if any(s.zipper is not None for s in garment.seams):
        warnings.append('Sansar export leaves out zipper teeth and slider pulls.')
    owners = garment.edge_owners()
    if any(a.enabled and any(owners[s.edge][0].state != "off" and owners[s.edge][0].id in mesh.pieces
                             for s in a.spans) for a in garment.attachments):
        warnings.append("Sansar v1 leaves out held bands. The garment will need support when simulated there.")

    return WeldedGarment(
        positions=welded_pos,
        triangles=triangles,
        corner_rest=corner_rest,
        corner_uvs=corner_uvs,
        materials=materials,
        triangle_material=triangle_material,
        warnings=warnings,
        texture_mesh=texture_mesh,
    )


def finish_glb(welded, gltf, binary, fabric=DEFAULT_FABRIC, exporter_version="0.1.0", blender_version=""):
    """Build the SCLTHP01 payload from Blender's exported GLB, embed it, and verify."""
    if fabric not in FABRICS:
        raise ExportError(f"Unknown fabric {fabric!r}.")
    try:
        sansar_glb.check_render_content(gltf, len(binary))
        positions, uvs, indices, ids, section_counts = sansar_glb.read_render_mesh(gltf, binary)
    except sansar_glb.GlbError as error:
        raise ExportError(str(error)) from error

    n_particles = len(welded.positions)
    n_render = len(positions)
    if any(value is None for value in ids):
        raise ExportError("glTF export dropped the particle binding attribute.")

    render_particles = []
    for value in ids:
        particle = int(round(value))
        if abs(value - particle) > 1e-3 or not 0 <= particle < n_particles:
            raise ExportError(f"glTF export produced an invalid particle binding ({value!r}).")
        render_particles.append(particle)

    # Map each welded triangle by its sorted particle triple so we can recover
    # corner_rest even when glTF reorders triangles by material section.
    corner_lookup = {}
    for t_idx in range(len(welded.triangles)):
        tri = welded.triangles[t_idx]
        key = tuple(sorted((int(tri[0]), int(tri[1]), int(tri[2]))))
        corner_lookup[key] = {
            int(tri[k]): tuple(map(float, welded.corner_rest[t_idx, k]))
            for k in range(3)
        }

    sim_triangles = [render_particles[i] for i in indices]
    corner_rest = []
    for i in range(0, len(sim_triangles), 3):
        a, b, c = sim_triangles[i], sim_triangles[i + 1], sim_triangles[i + 2]
        face = corner_lookup.get(tuple(sorted((a, b, c))))
        if face is None:
            raise ExportError("glTF export changed the garment's triangles.")
        corner_rest.extend((face[a], face[b], face[c]))

    payload_garment = sansar_payload.Garment()
    payload_garment.set_fabric(FABRICS[fabric][2])
    arranged = [tuple(map(float, p)) for p in welded.positions]
    # Per-particle rest must be finite and within 100 m; using arranged gives
    # fallback PBD solvers a valid unstretched 3D shape while corner_rest carries
    # the exact flat pattern metric (payload v2/v4).
    payload_garment.rest = list(arranged)
    payload_garment.arranged = arranged
    payload_garment.pins = [0.0] * n_particles
    payload_garment.seams = []
    payload_garment.render_particles = render_particles
    payload_garment.render_triangles = list(indices)
    payload_garment.triangles = sim_triangles
    payload_garment.corner_rest = corner_rest
    payload_garment.section_index_counts = section_counts if len(section_counts) > 1 else []
    for u, v in uvs:
        payload_garment.uvs.extend((u, 1.0 - v))

    try:
        encoded = sansar_payload.encode(payload_garment)
    except sansar_payload.GarmentError as error:
        raise ExportError(str(error)) from error

    version = 4 if payload_garment.section_index_counts else 2
    info = {
        "particleCount": n_particles,
        "renderVertexCount": n_render,
        "triangleCount": len(sim_triangles) // 3,
        "seamCount": 0,
        "restMetricSource": "designblender_pattern",
        "payloadVersion": version,
        "particleAttribute": sansar_glb.PARTICLE_ATTRIBUTE,
        "fabricPreset": fabric.lower(),
        "restSource": "arranged",
        "arrangedSource": "designblender_shape",
        "pinSource": "none",
        "exporter": {
            "name": "DesignBlender",
            "version": exporter_version,
            "blender": blender_version,
        },
    }
    gltf, binary = sansar_glb.embed_garment(gltf, binary, encoded, info)
    data = sansar_glb.write_glb(gltf, binary)
    try:
        sansar_glb.verify_garment_glb(data)
    except sansar_glb.GlbError as error:
        raise ExportError(f"Exported file failed verification: {error}") from error
    return data


# --- Welding & validation -----------------------------------------------------


def _weld(pieces, mesh, positions, chains, attached=None):
    """Union-find all seam pairs, check seam closure, return welded positions."""
    n = len(mesh.rest)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for chain in chains:
        for a, b in zip(chain.a.tolist(), chain.b.tolist()):
            union(a, b)

    groups = {}
    for v in range(n):
        groups.setdefault(find(v), []).append(v)

    if attached is None:
        measure = SeamGaps(chains)
    else:
        levels = np.array([p.layer for p in pieces])[mesh.vertex_piece]
        measure = SeamGaps(chains, mesh.triangles, levels)
    limit = MAX_SEAM_GAP * cloth_scale.mesh_unit(mesh)
    gaps = measure.measure(positions, limit)
    if gaps.open.any():
        worst_gap = gaps.widest
        worst_pair = measure.pairs[int(gaps.distances.argmax())]
        worst_members = groups[find(int(worst_pair[0]))]
        involved = sorted({int(mesh.vertex_piece[v]) for v in worst_members})
        names = [pieces[i].name for i in involved]
        if len(names) == 1:
            where = f"Seam on {names[0]}"
        elif len(names) == 2:
            where = f"Seam between {names[0]} and {names[1]}"
        else:
            where = f"Seam between {', '.join(names[:-1])} and {names[-1]}"
        raise ExportError(
            f"{where} is still open ({cloth_scale.mm(worst_gap)} mm gap, maximum is {limit * 1000:g} mm). "
            "Simulate until all seams close before exporting."
        )

    roots = sorted(groups)
    vertex_to_particle = np.empty(n, dtype=int)
    welded_pos = np.empty((len(roots), 3), dtype=float)
    for pid, root in enumerate(roots):
        members = groups[root]
        vertex_to_particle[members] = pid
        # Pull the stitches down to the panel. Lifting the panel can push it
        # through the pocket on a curved drape.
        if attached is not None and len(members) > 1:
            members = [v for v in members if not attached[v]] or members
        welded_pos[pid] = positions[members].mean(axis=0)
    return vertex_to_particle, welded_pos


def _edge(a, b):
    return (min(a, b), max(a, b))


def _bisect(mesh, positions, edges):
    """Split both faces of each selected edge in the pattern and the drape."""
    middle = {edge: len(mesh.rest) + i for i, edge in enumerate(edges)}
    faces, parents = [], []
    for index, tri in enumerate(mesh.triangles):
        a, b, c = tri
        ab, bc, ca = (middle.get(_edge(u, v)) for u, v in ((a, b), (b, c), (c, a)))
        cuts = 3 - (ab, bc, ca).count(None)
        if cuts == 0:
            faces.append(tri)
        elif cuts == 3:
            faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        else:
            # Rotate so AB is split and CA is whole. Keep the front winding.
            while ab is None or ca is not None:
                a, b, c = b, c, a
                ab, bc, ca = bc, ca, ab
            if bc is None:
                faces.extend([(a, ab, c), (ab, b, c)])
            else:
                faces.extend([(ab, b, bc), (a, ab, c), (ab, bc, c)])
        parents.extend([index] * (cuts + 1))
    ends = np.array(list(middle), int).reshape(-1, 2)
    refined = replace(mesh, rest=np.vstack((mesh.rest, mesh.rest[ends].mean(axis=1))),
                      vertex_piece=np.r_[mesh.vertex_piece, mesh.vertex_piece[ends[:, 0]]],
                      triangles=np.asarray(faces), triangle_piece=mesh.triangle_piece[parents],
                      steam_scale=mesh.steam_scale[parents])
    return refined, np.vstack((positions, positions[ends].mean(axis=1))), middle


def _span_pairs(a, b):
    return zip(a, a[1:], b, b[1:])


def _area_scale(pieces):
    return np.array([(1 - p.shrink_warp / 100) * (1 - p.shrink_weft / 100) for p in pieces])


def _stitch_cuts(mesh, pieces, spans, separate):
    """Skip an optional stitch if any layer would run out of flat triangle area."""
    a, b, c = mesh.rest[mesh.triangles].transpose(1, 0, 2)
    u, v = b - a, c - a
    shrink = _area_scale(pieces)
    cross = abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * shrink[mesh.triangle_piece] * mesh.steam_scale**2
    # One cut halves a face, two or three can quarter it. Reserve another
    # factor of four for the separate edges between stitches.
    skip = set()
    minimum = math.sqrt(sansar_payload.MIN_REST_CROSS_SQUARED)
    for i in np.flatnonzero(cross < 16 * minimum):
        a, b, c = mesh.triangles[i]
        cuts = [spans[e] for e in (_edge(a, b), _edge(b, c), _edge(c, a)) if e in spans]
        parts = 2 if len(cuts) == 1 else 4
        if separate[mesh.triangles[i]].any():
            parts *= 4
        if cross[i] < parts * minimum:
            skip.update(cuts)
    return {e: span for e, span in spans.items() if span not in skip}


def _pattern_mesh(garment, mesh):
    from ..core.steam import triangle_values
    return _PatternMesh(mesh.pieces, mesh.rest, mesh.vertex_piece, mesh.triangles,
                        mesh.triangle_piece, 1 - triangle_values(garment, mesh) / 100)


def _fasten(garment, pieces, mesh, binding, welded, unit, messages, body):
    """A short cloth tack and a fastened button both hold two small patches."""
    radius = tack_hold.RADIUS * unit
    pairs = [(a, pa, b, pb, name, None) for a, pa, b, pb, name in buttons.fastened_pairs(garment)]
    for tack in garment.tacks:
        ends = tacks.ends(garment, tack)
        if any(p.state == 'off' or p.id not in mesh.pieces for p, _ in ends):
            names = ' and '.join(dict.fromkeys(p.name for p, _ in ends))
            messages.append(f'{tack.id} ({names}): Sansar v1 left out a tack on cloth that is off or unplaced.')
            continue
        if tack.body is not None:
            messages.append(f'{tack.id}: Sansar v1 leaves out tacks to the body.')
            continue
        if tack.length > radius:
            messages.append(f'{tack.id}: Sansar v1 leaves out cloth tacks longer than {cloth_scale.mm(radius)} mm.')
            continue
        (a, first), (b, second) = ends
        pairs.append((a.id, first.position, b.id, second.position, tack.id, tack))

    if not pairs:
        return mesh, binding, welded
    pattern = mesh if isinstance(mesh, _PatternMesh) else _pattern_mesh(garment, mesh)
    # Point cuts leave the outlines, and hence the packed charts, in place.
    _, offsets, width, height, _ = _pack_pattern(pieces, mesh)
    metric = _rest_metric(pieces, mesh, offsets, width, height)
    joined = short = False
    for a, pa, b, pb, name, tack in pairs:
        if a not in mesh.pieces or b not in mesh.pieces:
            continue
        ends = [(mesh.pieces.index(a), np.asarray(pa)), (mesh.pieces.index(b), np.asarray(pb))]
        result = sansar_points.join(pattern, binding, welded, ends, radius, metric,
                                    thread=tack.length if tack else None, body=body)
        if result is None:
            who = _piece_pair_name(pieces, ends[0][0], ends[1][0])
            if tack is not None:
                messages.append(f'{name} ({who}): Sansar v1 left out a tack that could not close safely.')
                continue
            raise ExportError(f'{name} ({who}): cannot close the button safely. '
                              'Check the overlap and simulate again, or unfasten it.')
        pattern, binding, welded = result
        joined = True
        short |= bool(tack and tack.length)
    if not joined:
        return mesh, binding, welded
    mesh = pattern
    if short:
        messages.append('Sansar v1 joins short cloth tacks at a point without thread length.')
    used, binding = np.unique(binding, return_inverse=True)
    crossing = checks.check_cloth_crossings(welded[used].astype(np.float32).astype(float), binding[mesh.triangles])
    if crossing.count:
        a, b = crossing.detail["face_pairs"][0]
        who = _piece_pair_name(pieces, mesh.triangle_piece[a], mesh.triangle_piece[b])
        raise ExportError(f'{who}: cloth crosses after fastening. Check the overlap and simulate again.')
    return mesh, binding, welded[used]


def _weld_surfaces(garment, pieces, mesh, positions, chains):
    """Join sewn points without putting three faces on any edge."""

    attached = np.zeros(len(mesh.rest), bool)
    stitches = []
    try:
        for _, patch, panel, _ in surface_seams.supports(garment, mesh, positions, chains):
            attached[patch] = True
            stitches.extend((_edge(a, b), _edge(u, v)) for a, b, u, v in _span_pairs(patch, panel))
    except MeshError as error:
        raise ExportError(str(error)) from error

    # A flap and its sewn-on side move together, even at a single corner.
    ordinary = [c for c in chains if not c.gap]
    roots = checks._vertex_groups(len(positions), ordinary)
    attached = np.isin(roots, roots[attached])
    binding, welded = _weld(pieces, mesh, positions, chains, attached)
    # Steam was sampled on the simulated triangles. Both cuts inherit it.
    mesh = _pattern_mesh(garment, mesh)

    # All layers along one sewn span share a stitch, including both halves
    # of an ordinary join. Two supporting panels also need separate edges.
    spans, panels = {}, {}
    for patch, panel in stitches:
        a, b = panel
        span = _edge(binding[a], binding[b])
        spans[patch] = spans[panel] = span
        panels.setdefault(span, set()).add(panel)
    separate = attached.copy()
    for supports in panels.values():
        if len(supports) > 1:
            for a, b in supports:
                separate[a] = separate[b] = True
    separate = np.isin(roots, roots[separate])
    pairs = [pair for chain in ordinary for pair in _span_pairs(chain.a, chain.b)]
    for a, b, u, v in pairs:
        left, right = _edge(a, b), _edge(u, v)
        if left in spans or right in spans:
            spans[left] = spans[right] = _edge(binding[a], binding[b])

    cuts = _stitch_cuts(mesh, pieces, spans, separate)
    middle = {}
    if cuts:
        mesh, positions, middle = _bisect(mesh, positions, sorted(cuts))
        spans_to_add = sorted(set(cuts.values()))
        particles = {span: len(welded) + i for i, span in enumerate(spans_to_add)}
        binding = np.r_[binding, [particles[cuts[e]] for e in middle]]
        welded = np.vstack((welded, welded[spans_to_add].mean(axis=1)))
        separate = np.r_[separate, [separate[a] and separate[b] for a, b in middle]]

    mates = _ordinary_mates(pairs, middle)
    mesh, positions, binding, welded = _patch_edges(mesh, positions, binding, welded, separate, mates)
    _check_surface_weld(pieces, mesh, positions, welded, binding)
    return mesh, binding, welded


def _ordinary_mates(pairs, middle):
    """Keep both sides of an ordinary seam paired through the second cut."""
    mates = {}
    for a, b, u, v in pairs:
        left, right = _edge(a, b), _edge(u, v)
        if left in middle:
            x, y = middle[left], middle[right]
            mates[_edge(a, x)] = _edge(u, y)
            mates[_edge(x, b)] = _edge(y, v)
        else:
            mates[left] = right
    return mates | {v: k for k, v in mates.items()}


def _patch_edges(mesh, positions, binding, welded, separate, mates):
    """Give the patch its own edges between stitches and preserve the drape at corners."""
    cuts = {}
    for a, b, c in mesh.triangles[separate[mesh.triangles].any(axis=1)]:
        for u, v in ((a, b), (b, c), (c, a)):
            if separate[u] or separate[v]:
                edge = _edge(u, v)
                cuts[edge] = min(edge, mates.get(edge, edge))
    mesh, positions, middle = _bisect(mesh, positions, cuts)
    particles, extra = {}, []
    for a, b in dict.fromkeys(cuts.values()):
        edge = (a, b)
        particles[edge] = len(welded) + len(extra)
        point = positions[middle[edge]]
        if edge in mates:
            point = (point + positions[middle[mates[edge]]]) / 2
        # Taper the gap to avoid stretching a full layer over half a span.
        if separate[a] and separate[b]:
            point = .5 * point + .25 * (welded[binding[a]] + welded[binding[b]])
        extra.append(point)
    binding = np.r_[binding, [particles[key] for key in cuts.values()]]
    return mesh, positions, binding, np.vstack((welded, extra))


def _check_surface_weld(pieces, mesh, positions, welded, binding):
    """Check every bound face at file precision, including ordinary seams."""
    after = welded.astype(np.float32).astype(float)
    triangles = binding[mesh.triangles]

    def normals(corners):
        a, b, c = corners.transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    before = normals(positions[mesh.triangles])
    flipped = np.sum(before * normals(after[triangles]), axis=1) <= 0
    if flipped.any():
        piece = pieces[mesh.triangle_piece[flipped][0]]
        raise ExportError(f"{piece.name}: welding to an internal line turned a triangle inside out. "
                          "Check the seam and drape again.")
    crossing = checks.check_cloth_crossings(after, triangles)
    if crossing.count:
        a, b = crossing.detail["face_pairs"][0]
        who = _piece_pair_name(pieces, mesh.triangle_piece[a], mesh.triangle_piece[b])
        raise ExportError(f"{who}: cloth crosses at a welded internal line. "
                          "Check the seam and drape again.")


def _check_topology(pieces, mesh, welded_pos, triangles):
    n_particles = len(welded_pos)
    n_triangles = len(triangles)
    if n_particles < 3:
        raise ExportError(f"Garment has only {n_particles} particles; Sansar requires at least 3.")
    if n_particles > sansar_payload.MAX_PARTICLES:
        raise ExportError(
            f"Garment has {n_particles:,} particles; Sansar supports at most {sansar_payload.MAX_PARTICLES:,}. "
            "Increase particle distance before exporting."
        )
    if n_triangles > sansar_payload.MAX_TRIANGLES:
        raise ExportError(
            f"Garment has {n_triangles:,} triangles; Sansar supports at most {sansar_payload.MAX_TRIANGLES:,}. "
            "Increase particle distance before exporting."
        )

    collapsed = (
        (triangles[:, 0] == triangles[:, 1])
        | (triangles[:, 1] == triangles[:, 2])
        | (triangles[:, 0] == triangles[:, 2])
    )
    if collapsed.any():
        first = int(np.flatnonzero(collapsed)[0])
        piece = pieces[int(mesh.triangle_piece[first])].name
        count = int(collapsed.sum())
        raise ExportError(
            f"{piece}: {count} triangle(s) collapsed when seams were welded. "
            "Check your seams or use a smaller particle distance."
        )

    # Welding can also flatten a triangle whose three particles stay distinct.
    pos32 = welded_pos.astype(np.float32).astype(np.float64)
    a, b, c = pos32[triangles[:, 0]], pos32[triangles[:, 1]], pos32[triangles[:, 2]]
    cross_len = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    flat = (~np.isfinite(cross_len)) | (cross_len < MIN_WELDED_CROSS)
    if flat.any():
        first = int(np.flatnonzero(flat)[0])
        piece = pieces[int(mesh.triangle_piece[first])].name
        count = int(flat.sum())
        raise ExportError(
            f"{piece}: {count} triangle(s) became degenerate after welding seams. "
            "Sansar needs at least 0.00005 mm² per triangle. Check the pattern near the seam."
        )

    # Duplicate triangles (same 3 particles in any order).
    sorted_tris = np.sort(triangles, axis=1)
    order = np.lexsort((sorted_tris[:, 2], sorted_tris[:, 1], sorted_tris[:, 0]))
    ordered = sorted_tris[order]
    dup = np.all(ordered[1:] == ordered[:-1], axis=1)
    if dup.any():
        first = int(np.flatnonzero(dup)[0])
        t1, t2 = int(order[first]), int(order[first + 1])
        who = _piece_pair_name(pieces, mesh.triangle_piece[t1], mesh.triangle_piece[t2])
        raise ExportError(f"Welding seams produced duplicate overlapping triangles on {who}.")

    # Manifoldness (<= 2 faces per undirected edge) and consistent orientation (no duplicate directed edge).
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=0)
    tri_of_edge = np.tile(np.arange(n_triangles), 3)
    stride = np.int64(n_particles)

    undirected = np.sort(directed, axis=1)
    u_keys = undirected[:, 0].astype(np.int64) * stride + undirected[:, 1]
    u_order = np.argsort(u_keys, kind="mergesort")
    u_sorted = u_keys[u_order]
    crowded = u_sorted[2:] == u_sorted[:-2]
    if crowded.any():
        first = int(np.flatnonzero(crowded)[0])
        involved = sorted({int(mesh.triangle_piece[tri_of_edge[u_order[first + k]]]) for k in range(3)})
        who = _piece_list_name(pieces, involved)
        raise ExportError(
            f"More than two faces meet along a welded seam on {who}. "
            "Sansar requires each seam edge to join at most two pieces."
        )

    d_keys = directed[:, 0].astype(np.int64) * stride + directed[:, 1]
    d_order = np.argsort(d_keys, kind="mergesort")
    d_sorted = d_keys[d_order]
    flipped = d_sorted[1:] == d_sorted[:-1]
    if flipped.any():
        first = int(np.flatnonzero(flipped)[0])
        t1 = int(tri_of_edge[d_order[first]])
        t2 = int(tri_of_edge[d_order[first + 1]])
        who = _piece_pair_name(pieces, mesh.triangle_piece[t1], mesh.triangle_piece[t2])
        raise ExportError(
            f"One piece is inside out where {who} are sewn together. "
            "Mirror one of them, or sew its opposite edge instead."
        )


def _piece_pair_name(pieces, idx_a, idx_b):
    a, b = pieces[int(idx_a)].name, pieces[int(idx_b)].name
    return a if a == b else f"{a} and {b}"


def _piece_list_name(pieces, indices):
    names = [pieces[i].name for i in indices]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])} and {names[-1]}"


# --- Pattern layout: corner rest & UVs ----------------------------------------


def _pack_pattern(pieces, mesh):
    """Shelf-pack pieces without rotation or overlap."""
    boxes = []
    for i in range(len(pieces)):
        own = mesh.vertex_piece == i
        if not own.any():
            continue
        pts = mesh.rest[own]
        low = pts.min(axis=0)
        high = pts.max(axis=0)
        size = high - low
        boxes.append((i, low, float(size[0]), float(size[1])))

    total_area = sum(w * h for _, _, w, h in boxes)
    max_w = max(w for _, _, w, _ in boxes)
    pad = max(0.01, 0.02 * math.sqrt(max(total_area, 1e-8)))
    target_w = max(max_w, math.sqrt(max(total_area, 1e-8)) * 1.15)

    # Place tallest pieces first into horizontal rows without rotating or mirroring.
    boxes.sort(key=lambda item: (-item[3], -item[2], item[0]))
    offsets = {}
    x = 0.0
    y = 0.0
    row_h = 0.0
    total_w = 0.0
    total_h = 0.0
    for i, low, w, h in boxes:
        if x > 0.0 and x + w > target_w:
            x = 0.0
            y += row_h + pad
            row_h = 0.0
        offsets[i] = np.array([x - low[0], y - low[1]], dtype=float)
        total_w = max(total_w, x + w)
        total_h = max(total_h, y + h)
        x += w + pad
        row_h = max(row_h, h)

    span = max(total_w, total_h)
    if span <= 0.0:
        raise ExportError("Pattern pieces have zero area.")

    packed_m = np.empty_like(mesh.rest, dtype=float)
    for i, offset in offsets.items():
        own = mesh.vertex_piece == i
        packed_m[own] = mesh.rest[own] + offset

    return packed_m, offsets, total_w, total_h, span


def pattern_uvs(pieces, mesh):
    """Pack the original patterns into one UV map without changing their rest shape."""
    packed_m, _, _, _, span = _pack_pattern(pieces, mesh)
    return (packed_m * ((1.0 - 2.0 * _UV_MARGIN) / span) + _UV_MARGIN)[mesh.triangles]


def _rest_metric(pieces, mesh, offsets, width, height):
    """Use the same packed rest coordinates for trial cuts and the file."""
    origins = np.array([offsets.get(i, (0., 0.)) for i in range(len(pieces))])
    middle = np.array([width / 2, height / 2])
    treatments = {}
    for i, piece in enumerate(pieces):
        if i in offsets and (piece.shrink_warp or piece.shrink_weft):
            flat = mesh.rest[mesh.vertex_piece == i]
            center = (flat.min(axis=0) + flat.max(axis=0)) / 2
            shrink = (1 - piece.shrink_weft / 100, 1 - piece.shrink_warp / 100)
            treatments[i] = center, editing._rotation(piece.grain), shrink

    def metric(corners, owners, steam):
        rest = corners + origins[owners, None] - middle
        for i, (center, rotation, shrink) in treatments.items():
            own = owners == i
            grain = (corners[own] - center) @ rotation
            rest[own] = (grain * shrink) @ rotation.T + center + origins[i] - middle
        if steam is not None and np.any(steam != 1):
            center = rest.mean(axis=1, keepdims=True)
            rest = center + (rest - center) * steam[:, None, None]
        return rest

    return metric


def _layout_pattern(garment, pieces, mesh):
    """Build v1's packed rest charts and UVs."""
    packed_m, offsets, total_w, total_h, span = _pack_pattern(pieces, mesh)

    # Center corner rest around the origin so large patterns stay within +-100 m.
    centered_m = packed_m - np.array([total_w / 2.0, total_h / 2.0])
    if np.abs(centered_m).max() > MAX_COORDINATE:
        raise ExportError(
            "Pattern pieces span more than 200 m when laid out. Check the pattern scale before exporting."
        )

    metric = _rest_metric(pieces, mesh, offsets, total_w, total_h)
    scales = None
    if any((p.steam is not None and bool(p.steam.values)) for p in pieces):
        from ..core.steam import triangle_values
        scales = mesh.steam_scale if isinstance(mesh, _PatternMesh) else 1 - triangle_values(garment, mesh) / 100
    corner_rest_2d = metric(mesh.rest[mesh.triangles], mesh.triangle_piece, scales)
    corner_rest = np.concatenate([corner_rest_2d, np.zeros((len(mesh.triangles), 3, 1))], axis=2)

    # Check rest triangle degeneracy in float32 using the shared payload validator check.
    cr32 = corner_rest.astype(np.float32).astype(np.float64)
    for t_idx, (a, b, c) in enumerate(cr32.tolist()):
        if sansar_payload.is_degenerate_triangle(a, b, c):
            piece = pieces[int(mesh.triangle_piece[t_idx])].name
            raise ExportError(f"{piece}: a pattern triangle is too small or flat to export. "
                              "Use at least 0.015812 mm² per triangle. Increase particle distance or widen narrow parts.")

    # Uniform scale into [_UV_MARGIN, 1 - _UV_MARGIN]; +X -> +U and +Y -> +V keeps front readable.
    uv_scale = (1.0 - 2.0 * _UV_MARGIN) / span
    uvs = packed_m * uv_scale + _UV_MARGIN
    corner_uvs = uvs[mesh.triangles]
    return corner_rest, corner_uvs


# --- Materials & fabric warnings ----------------------------------------------


def _materials(garment, pieces, mesh, chosen_fabric, material_sections=False):
    fabric_by_id = {f.id: f for f in garment.fabrics}
    used_fabrics = []
    materials = []
    color_to_index = {}
    used_names = set()
    piece_mat = np.full(len(pieces), -1, dtype=int)
    active_pieces = set(mesh.triangle_piece.tolist())

    for i, piece in enumerate(pieces):
        if i not in active_pieces:
            continue
        fid = piece.fabric or garment.default_fabric
        fab = fabric_by_id[fid]
        if fid not in used_fabrics:
            used_fabrics.append(fid)
        rgb = tuple(min(1.0, max(0.0, float(c))) for c in fab.color)
        key = fid if material_sections else tuple(round(c, 6) for c in rgb)
        if key not in color_to_index:
            name = fab.name or "Fabric"
            if name in used_names:
                suffix = 2
                while f"{name} ({suffix})" in used_names:
                    suffix += 1
                name = f"{name} ({suffix})"
            used_names.add(name)
            color_to_index[key] = len(materials)
            materials.append(MaterialSection(name=name, color=rgb))
        piece_mat[i] = color_to_index[key]

    if len(materials) > MAX_MATERIALS:
        raise ExportError(f"Garment uses {len(materials)} fabric colors; Sansar supports at most {MAX_MATERIALS}.")

    warnings = []
    if len(used_fabrics) > 1:
        label = FABRICS[chosen_fabric][0]
        warnings.append(
            f"This garment mixes {len(used_fabrics)} fabrics; Sansar uses one fabric preset per garment ({label})."
        )

    return materials, piece_mat[mesh.triangle_piece], warnings
