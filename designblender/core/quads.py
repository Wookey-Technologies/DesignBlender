# SPDX-License-Identifier: Apache-2.0
"""Grain-aligned cloth cells, with a constrained band beside pattern edges."""

from copy import deepcopy

import numpy as np

from . import cloth_scale, drape, fabrics, finish, layers, meshing, sewing


def mesh(garment, cdt, size, pieces=None):
    pattern = deepcopy(garment)
    pattern.particle_distance = size
    for piece in pattern.pieces:
        piece.particle_distance = size
    return meshing.build(pattern, cdt, pieces, piece_mesher=_piece)


def _piece(piece, edges, counts, cdt):
    points, segments, samples, loops, spacing = meshing._sample_piece(piece, edges, counts)
    rotation = fabrics.pattern_uv(np.eye(2), piece.grain)
    flat = points @ rotation
    borders = [loop @ rotation for loop in loops]
    low, high = borders[0].min(axis=0), borders[0].max(axis=0)
    # Fit whole cells into the piece, so straight edges continue the grid.
    columns, rows = [np.linspace(low[k], high[k], max(2, round((high[k]-low[k]) / spacing) + 1))[1:-1]
                     for k in (0, 1)]
    x, y = np.meshgrid(columns, rows)
    grid = np.column_stack((x.ravel(), y.ravel()))
    keep = meshing._inside(borders, grid)
    # Leave a band for the sampled outline and every internal line.
    for a, b in flat[segments]:
        d = b - a
        near = keep & (np.abs(grid - (a+b)/2).max(axis=1) < np.linalg.norm(d)/2 + spacing)
        delta = grid[near] - a
        along = np.clip(delta @ d / max(d @ d, 1e-30), 0, 1)
        keep[near] = np.linalg.norm(delta - along[:, None]*d, axis=1) > .55*spacing
    ids = np.full(len(grid), -1, int)
    ids[keep] = np.arange(keep.sum()) + len(points)
    cells = np.arange(len(grid)).reshape(len(rows), len(columns))
    grid_edges = []
    for first, second in ((cells[:, :-1], cells[:, 1:]), (cells[:-1], cells[1:])):
        a, b = ids[first.ravel()], ids[second.ravel()]
        valid = (a >= 0) & (b >= 0)
        grid_edges.extend(zip(a[valid], b[valid]))
    everything = np.concatenate((points, grid[keep] @ rotation.T))
    constraints = np.concatenate((segments, np.asarray(grid_edges, int).reshape(-1, 2)))
    out, faces, sources = cdt(everything, constraints)
    where = np.full(len(everything), -1)
    for i, merged in enumerate(sources):
        where[list(merged)] = i
    faces = faces[meshing._inside(loops, out[faces].mean(axis=1))]
    return meshing._finish_piece(piece, edges, samples, where, out, faces)


def carry(source, target, chains=(), *, cache=None):
    """Reuse the first frame's pattern samples and seam decisions throughout a recording."""
    if cache is None:
        cache = {}
    if 'samples' not in cache:
        cache['samples'] = _samples(source, target, chains)
    corners, weights, sides, unit = cache['samples']
    positions = np.einsum('ni,nij->nj', weights, source.positions[corners])
    for old, side, vertices, at, fractions in sides:
        values = (source.positions[side] if old.gap else
                  (source.positions[old.a] + source.positions[old.b]) / 2)
        positions[vertices] = np.column_stack([np.interp(at, fractions, values[:, i]) for i in range(3)])
    return drape.Shape(target.pieces, target.vertex_piece, target.rest, target.triangles, positions,
                       target.pattern, source_unit=unit)


def _samples(source, target, chains):
    """Barycentric drape lookup; extend the nearest triangle at curved borders."""
    samples = np.empty((len(target.rest), 3), int)
    factors = np.empty((len(target.rest), 3))
    sides = []
    for i, pid in enumerate(target.pieces):
        own = source.vertex_piece == source.pieces.index(pid)
        triangles = source.triangles[own[source.triangles].all(axis=1)]
        flat = source.rest[triangles]
        u, v = flat[:, 1]-flat[:, 0], flat[:, 2]-flat[:, 0]
        triangles = triangles[np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]) > 1e-20]
        if not len(triangles):
            raise meshing.MeshError("This piece has no draped surface. Simulate it before finishing.")
        points = target.rest[target.vertex_piece == i]
        found, weights = drape._locate(source.rest, triangles, points)
        missing = np.flatnonzero(found < 0)
        corners = source.rest[triangles]
        # Only border samples normally need this path. Bound the temporary array.
        for start in range(0, len(missing), 64):
            ids = missing[start:start+64]
            delta = points[ids, None, None] - corners[None]
            a, b = corners, np.roll(corners, -1, axis=1)
            d = b-a
            t = np.clip(np.sum(delta*d[None], axis=3) / np.maximum(np.sum(d*d, axis=2), 1e-30), 0, 1)
            distance = np.sum((delta-t[..., None]*d[None])**2, axis=3).min(axis=2)
            found[ids] = distance.argmin(axis=1)
            a, b, c = corners[found[ids]].transpose(1, 0, 2)
            u, v, p = b-a, c-a, points[ids]-a
            cross = lambda x, y: x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]
            den = cross(u, v)
            second, third = cross(p, v)/den, cross(u, p)/den
            weights[ids] = np.column_stack((1-second-third, second, third))
        samples[target.vertex_piece == i] = triangles[found]
        factors[target.vertex_piece == i] = weights
    # Curved borders can lie outside the old chords. Sewn samples must use
    # the same interpolation on both sides, including across span breaks.
    unit = cloth_scale.mesh_unit(source if source.pattern else target)
    limit = finish.MAX_WELD_GAP * unit
    for old in chains:
        valid = (old.a >= 0) & (old.b >= 0)
        if len(old.a) < 2 or not valid.all():
            continue
        fractions = old.fractions
        if fractions is None:
            lengths = np.linalg.norm(np.diff(source.rest[old.a], axis=0), axis=1)
            fractions = np.r_[0, np.cumsum(lengths)]/max(lengths.sum(), 1e-30)
        close = np.abs(np.linalg.norm(source.positions[old.a]-source.positions[old.b], axis=1)-old.gap) <= limit
        for new in target.chains:
            if new.seam != old.seam:
                continue
            at = new.fractions
            interval = np.clip(np.searchsorted(fractions, at, side='right')-1, 0, len(fractions)-2)
            keep = ((at >= fractions[0]-1e-9) & (at <= fractions[-1]+1e-9)
                    & close[interval] & close[interval+1])
            for old_side, new_side in ((old.a, new.a), (old.b, new.b)):
                sides.append((old, old_side, new_side[keep], at[keep], fractions))
    return samples, factors, sides, unit


def _backwards(garment, mesh, result):
    """Two open borders in the same plane must not both face away from the gap."""
    edges = finish._edges(result.faces)

    def behind(a, b, other):
        sides = edges.get(tuple(sorted((a, b))), ())
        if len(sides) != 1:
            return False
        face, (start, end) = sides[0]
        third = next(v for v in result.faces[face] if v not in (start, end))
        p, q, r = result.positions[[start, end, third]]
        normal = np.cross(q - p, r - p)
        gap = result.positions[other] - p
        if np.max(np.abs(gap @ normal)) > 1e-9 * np.linalg.norm(normal):
            return False
        inward = np.cross(normal, q - p)
        return np.all(gap @ inward > (r - p) @ inward)

    for chain in sewing.sewn_runs(garment, mesh):
        if chain.gap:
            continue
        a, b = result.vertex_map[chain.a], result.vertex_map[chain.b]
        for i in np.flatnonzero((a[:-1] != b[:-1]) & (a[1:] != b[1:])):
            if behind(a[i], a[i+1], b[i:i+2]) and behind(b[i], b[i+1], a[i:i+2]):
                return True
    return False


def build(garment, shape, mesh):
    """Weld first; only remove diagonals inside one piece and off its lines."""
    result = finish.build(garment, shape, mesh.chains)
    active = {p.id for p in garment.pieces if p.state != 'off'}
    own = np.array([pid in active for pid in shape.pieces])
    triangles = layers.oriented_triangles(garment, shape)
    before = shape.positions[triangles[own[shape.vertex_piece[triangles]].all(axis=1)]]
    old_normal = np.cross(before[:, 1]-before[:, 0], before[:, 2]-before[:, 0])

    after = result.positions[result.faces]
    new_normal = np.cross(after[:, 1]-after[:, 0], after[:, 2]-after[:, 0])
    if ((np.einsum('ij,ij->i', old_normal, new_normal) < 0).any()
            or (result.open_seams and cloth_scale.mesh_unit(shape) < 1 and _backwards(garment, mesh, result))):
        raise meshing.MeshError('Sewn edges would turn the cloth inside out. Close the seams in simulation before finishing.')
    protected = {tuple(sorted(pair)) for ids in mesh.edge_vertices.values()
                 for pair in zip(result.vertex_map[ids[:-1]], result.vertex_map[ids[1:]])}
    faces, corners, owners = pair(result.faces, result.rest, result.positions,
                                  result.face_piece, garment, shape.pieces, protected)
    result.faces = faces
    result.uv = [result.uv[i].reshape(-1, 2)[ids] if j is None else
                 np.concatenate((result.uv[i], result.uv[j]))[ids]
                 for (i, j), ids in zip(owners, corners)]
    result.rest = [result.rest[i][ids] if j is None else np.concatenate((result.rest[i], result.rest[j]))[ids]
                   for (i, j), ids in zip(owners, corners)]
    folds = {edge.id for piece in garment.pieces for line in piece.lines if line.fold.angle
             for edge in line.edges}
    creases = [np.column_stack((result.vertex_map[ids[:-1]], result.vertex_map[ids[1:]]))
               for edge, ids in mesh.edge_vertices.items() if edge in folds]
    if creases:
        result.seams = np.concatenate([result.seams, *creases])
    first = [i for i, _ in owners]
    result.face_fabric = result.face_fabric[first]
    result.face_piece = result.face_piece[first]
    return result


def pair(triangles, rest, positions, own, garment, pieces, protected):
    edges = finish._edges(triangles)
    normals = np.cross(positions[triangles[:, 1]]-positions[triangles[:, 0]],
                       positions[triangles[:, 2]]-positions[triangles[:, 0]])
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(positions).all() or (lengths <= 1e-20).any():
        raise meshing.MeshError("The drape has collapsed faces. Simulate again before finishing.")
    normals /= lengths[:, None]
    grains = {p.id: p.grain for p in garment.pieces}
    # The two sides of a folded hem need the same diagonal. A quad
    # normally starts across the removed edge and Blender splits it the
    # other way. Keep the original split beside a turned seam.
    turned = layers.turned_pieces(garment, pieces)
    reverse = np.array([pid in turned for pid in pieces])[own]
    seam = set(np.intersect1d(triangles[reverse], triangles[~reverse]))
    candidates = []
    for edge, incident in edges.items():
        if edge in protected or len(incident) != 2:
            continue
        (i, (a, b)), (j, _) = incident
        if own[i] != own[j] or normals[i] @ normals[j] < .5:
            continue
        c = next(v for v in triangles[i] if v not in edge)
        d = next(v for v in triangles[j] if v not in edge)
        quad = [c, a, d, b]
        if seam.intersection(quad):
            quad = [a, d, b, c]
        joined = np.r_[triangles[i], triangles[j]]
        ids = [int(np.flatnonzero(joined == v)[0]) for v in quad]
        flat = np.concatenate((rest[i], rest[j]))[ids]
        uv = fabrics.pattern_uv(flat, grains[pieces[own[i]]])
        arms = np.roll(uv, -1, axis=0)-uv
        turn = arms[:, 0]*np.roll(arms, -1, axis=0)[:, 1]-arms[:, 1]*np.roll(arms, -1, axis=0)[:, 0]
        length = np.linalg.norm(arms, axis=1)
        # Corners between about 15 and 165 degrees; two triangles are better than a sliver.
        if (turn * np.sign(turn[0]) <= .25 * length * np.roll(length, -1)).any():
            continue
        solid = positions[quad]
        front = np.cross(np.roll(solid, -1, axis=0)-solid, np.roll(solid, -2, axis=0)-solid)
        if (front @ (normals[i]+normals[j]) <= 1e-20).any():
            continue
        size = np.linalg.norm(arms, axis=1)
        alignment = np.min(abs(arms), axis=1)/size
        score = alignment.mean() + .1*np.log(size.max()/size.min())
        candidates.append((score, i, j, quad, ids))
    used, merged = set(), {}
    for _, i, j, quad, ids in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            merged[i] = (j, quad, ids)
    faces, corners, owners = [], [], []
    for i, tri in enumerate(triangles):
        if i in merged:
            j, quad, ids = merged[i]
            faces.append(quad)
            corners.append(ids)
            owners.append((i, j))
        elif i not in used:
            faces.append(tri.tolist())
            corners.append([0, 1, 2])
            owners.append((i, None))
    return faces, corners, owners
