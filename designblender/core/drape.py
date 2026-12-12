# SPDX-License-Identifier: Apache-2.0
"""Carries a garment's 3D shape over to a new mesh after a pattern edit.

Pattern positions link the two meshes. A new vertex inside the old pattern
keeps its exact place on the old cloth. One outside it, where the piece grew,
continues the shape of the nearest cloth.
"""

from dataclasses import asdict, dataclass, replace

import numpy as np

_NEIGHBORS = 16  # old vertices that decide how the cloth continues past an edge


@dataclass
class Shape:
    """A garment mesh in 3D that remembers its pattern."""

    pieces: list  # piece IDs; vertex_piece indexes into this
    vertex_piece: np.ndarray  # (n,)
    rest: np.ndarray  # (n, 2) position in the piece's own frame
    triangles: np.ndarray  # (m, 3)
    positions: np.ndarray  # (n, 3) world, meters
    pattern: dict | None = None  # outline and interior landmarks when this cloth was made
    topology: dict | None = None  # generated edge vertices and seam pairs
    source_unit: float | None = None  # keep the source weld scale when remeshing


def pattern(garment):
    """Material landmarks, independent of meshing density and size names."""
    from . import editing
    from .document import piece_edges
    result = {p.id: dict(points={key: list(point) for key, point in p.points.items()}, edges={e.id: editing.edge_curve(p, e).tolist()
                         for e in piece_edges(p)},
                         structure=[[[e.id, e.start, e.end] for e in p.outline],
                                    [[line.id, line.closed, line.hole,
                                      [[e.id, e.start, e.end] for e in line.edges]] for line in p.lines]])
              for p in garment.pieces}
    result['_seams'] = [asdict(seam) for seam in garment.seams]
    for seam in result['_seams']:
        del seam['pucker']
        if seam['zipper'] is not None:
            seam['zipper']['color'] = list(seam['zipper']['color'])
    return result


def topology(mesh):
    """The generated connectivity needed to keep a folded cloth intact."""
    return dict(triangles=mesh.triangles.tolist(),
                edges={key: value.tolist() for key, value in mesh.edge_vertices.items()},
                chains=[dict(seam=c.seam, a=c.a.tolist(), b=c.b.tolist(), gap=c.gap,
                             fractions=c.fractions.tolist() if c.fractions is not None else None)
                        for c in mesh.chains])


def same_structure(shape, pieces, pattern):
    """Whether only outlines moved since this cloth was made: same pieces, lines and seams."""
    return bool(shape.pattern and pattern and shape.topology and shape.pieces == pieces
                and np.array_equal(shape.triangles, shape.topology['triangles'])
                and shape.pattern.get('_seams') == pattern.get('_seams')
                and all(a and b and a['points'].keys() == b['points'].keys()
                        and a.get('structure') == b.get('structure')
                        for a, b in ((shape.pattern.get(p), pattern.get(p)) for p in pieces)))


def mapped_rest(shape, pieces, pattern):
    """Map the old flat triangles to an edited pattern, or refuse invalid triangles."""
    if not same_structure(shape, pieces, pattern):
        return None
    rest = shape.rest.copy()
    for i, piece in enumerate(pieces):
        a, b = shape.pattern[piece], pattern[piece]
        own = shape.vertex_piece == i
        rest[own] = _material_points(b, a, shape.rest[own])
    points = rest[shape.triangles]
    u, v = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    if (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] <= 1e-16).any():
        return None
    return rest


def reuse(shape, mesh):
    """Keep existing folds when new diagonals would cut through the old cloth.

    A material change can reuse triangles only while every piece, line and seam
    has the same structure. The flat triangles must retain their orientation.
    Hand-edited connectivity and structural edits use ordinary transfer instead.
    """
    from .meshing import SeamChain
    rest = mapped_rest(shape, mesh.pieces, mesh.pattern)
    if rest is None:
        return None
    gaps = {}
    for chain in mesh.chains:
        gaps[chain.seam] = max(gaps.get(chain.seam, 0), chain.gap)
    chains = [SeamChain(c['seam'], np.array(c['a'], int), np.array(c['b'], int),
                       np.array(c['fractions']) if c['fractions'] is not None else None,
                       gaps[c['seam']] if c.get('gap', 0) else 0)
              for c in shape.topology['chains']]
    return replace(mesh, rest=rest, vertex_piece=shape.vertex_piece.copy(),
                   triangles=shape.triangles.copy(), triangle_piece=shape.vertex_piece[shape.triangles[:, 0]],
                   chains=chains, edge_vertices={k: np.array(v, int) for k, v in shape.topology['edges'].items()})


def _material_points(source, target, points):
    """Match each outline's own fractions, then map its interior landmarks."""
    from . import curves, sizes
    if source['points'].keys() != target['points'].keys() or source['edges'].keys() != target['edges'].keys():
        return points
    if source == target:
        return points
    old, new = [], []
    pairs = []
    for key, value in target['edges'].items():
        a, b = np.asarray(source['edges'][key]), np.asarray(value)
        fractions = np.linspace(0, 1, 17 if len(b) == 4 else 2)
        old.extend(curves.evaluate(a, curves.fraction_to_t(a, fractions)))
        new.extend(curves.evaluate(b, curves.fraction_to_t(b, fractions)))
        pairs.append((a, b))
    for key in target['points']:
        old.append(source['points'][key])
        new.append(target['points'][key])
    query = sizes._field(new, old, points)
    # Boundary samples must stay on their own edge, including sewn edges.
    remaining = np.ones(len(points), bool)
    for a, b in pairs:
        near = remaining & ((points >= b.min(0) - 2e-7) & (points <= b.max(0) + 2e-7)).all(1)
        for index in np.flatnonzero(near):
            t, _, gap = curves.nearest(b, points[index])
            if gap <= 2e-7:
                fraction = curves.t_to_fraction(b, t)
                query[index] = curves.evaluate(a, curves.fraction_to_t(a, fraction))
                remaining[index] = False
    return query


def transfer(shape, mesh):
    """Positions for a new GarmentMesh, and the IDs of pieces with no old shape.

    Vertices of those pieces are NaN and need a starting position.
    """
    result = np.full((len(mesh.rest), 3), np.nan)
    missing = []
    for index, piece in enumerate(mesh.pieces):
        new = mesh.vertex_piece == index
        triangles = np.empty((0, 3), int)
        if piece in shape.pieces:
            old = shape.vertex_piece == shape.pieces.index(piece)
            triangles = shape.triangles[old[shape.triangles[:, 0]]]
            flat = shape.rest[triangles]
            a, b = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
            triangles = triangles[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-20]
        if len(triangles) == 0:
            missing.append(piece)
        else:
            points = mesh.rest[new]
            if shape.pattern and getattr(mesh, 'pattern', None) and piece in shape.pattern and piece in mesh.pattern:
                points = _material_points(shape.pattern[piece], mesh.pattern[piece], points)
            result[new] = _carry(shape, triangles, points)
    return result, missing


def _carry(shape, triangles, points):
    found, weights = _locate(shape.rest, triangles, points)
    result = np.empty((len(points), 3))
    inside = found >= 0
    corners = shape.positions[triangles[found[inside]]]
    result[inside] = (weights[inside][:, :, None] * corners).sum(axis=1)
    if not inside.all():
        used = np.unique(triangles)
        result[~inside] = _continue(shape.rest[used], shape.positions[used], points[~inside])
    return result


def _locate(rest, triangles, points):
    """The triangle holding each point, or -1, and the corner weights.

    Triangles are sorted into square cells so that each point is tested only
    against the few that could hold it.
    """
    a, b, c = (rest[triangles[:, k]] for k in range(3))
    u, v = b - a, c - a
    doubled = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    low, high = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    size = (high - low).max() * 1.01
    # Meshing stores float32 coordinates. A rounded boundary point can fall
    # just across a cell edge; keep its triangle among the candidates.
    low, high = low - size * 1e-6, high + size * 1e-6
    origin = low.min(axis=0) - size
    # No triangle is wider than a cell, so it touches at most two each way.
    width = int((high[:, 0].max() - origin[0]) / size) + 3

    def cell(p):
        return np.floor((p - origin) / size).astype(int)

    first, last = cell(low), cell(high)
    keys, owners = [], []
    for dx in (0, 1):
        for dy in (0, 1):
            at = first + (dx, dy)
            touches = (at <= last).all(axis=1)
            keys.append((at[:, 1] * width + at[:, 0])[touches])
            owners.append(np.flatnonzero(touches))
    keys, owners = np.concatenate(keys), np.concatenate(owners)
    order = np.argsort(keys, kind="stable")
    keys, owners = keys[order], owners[order]

    at = cell(points)
    within = (at[:, 0] >= 0) & (at[:, 0] < width)
    wanted = np.where(within, at[:, 1] * width + at[:, 0], -1)
    start, stop = np.searchsorted(keys, wanted), np.searchsorted(keys, wanted, side="right")
    count = stop - start
    point = np.repeat(np.arange(len(points)), count)
    offset = np.arange(len(point)) - np.repeat(np.cumsum(count) - count, count)
    triangle = owners[np.repeat(start, count) + offset]

    d = points[point] - a[triangle]
    second = (d[:, 0] * v[triangle, 1] - d[:, 1] * v[triangle, 0]) / doubled[triangle]
    third = (u[triangle, 0] * d[:, 1] - u[triangle, 1] * d[:, 0]) / doubled[triangle]
    weights = np.column_stack([1 - second - third, second, third])
    # Keep each point's best triangle; the slack covers points on an edge.
    worst = weights.min(axis=1)
    order = np.lexsort((worst, point))
    final = order[np.flatnonzero(np.diff(point[order], append=-1))] if len(order) else order
    final = final[worst[final] >= -1e-3]
    found, result = np.full(len(points), -1), np.zeros((len(points), 3))
    found[point[final]], result[point[final]] = triangle[final], weights[final]
    return found, result


def _continue(rest, positions, points):
    """Extend the cloth past its edge from the vertices nearest each point."""
    result = np.empty((len(points), 3))
    k = min(_NEIGHBORS, len(rest))
    for start in range(0, len(points), 512):
        chunk = points[start:start + 512]
        distance = ((chunk[:, None] - rest[None]) ** 2).sum(axis=2)
        near = np.argpartition(distance, k - 1, axis=1)[:, :k]
        closest = distance.argmin(axis=1)
        # The best linear map from pattern to 3D around the nearest vertex.
        flat = rest[near] - rest[closest][:, None]
        solid = positions[near] - positions[closest][:, None]
        square = np.einsum("nki,nkj->nij", flat, flat)
        square += np.eye(2) * (1e-9 * np.trace(square, axis1=1, axis2=2)[:, None, None] + 1e-30)
        mixed = np.einsum("nki,nkj->nij", flat, solid)
        linear = np.linalg.solve(square, mixed)
        step = chunk - rest[closest]
        result[start:start + 512] = positions[closest] + np.einsum("ni,nij->nj", step, linear)
    return result


def join(shape, moves):
    """Combine old cloth meshes in the kept frames, welding matching seam vertices.

    Only seam vertices move in 3D, to the midpoint of the two old layers.
    Pattern coordinates on the moving piece undergo the join's rigid move.
    Returns the shape and whether every joined edge was welded. An edge is left
    open when its vertices do not pair up, as after a pattern edit, or when
    only one of the pieces has cloth; the shape is then only good for transfer.
    """
    from . import curves
    rest, positions = shape.rest.copy(), shape.positions.copy()
    names = [shape.pieces[int(i)] for i in shape.vertex_piece]
    redirect = np.arange(len(rest))

    def boundary(piece, path):
        sizes = np.array([curves.length(c) for c in path])
        stops = np.r_[0, np.cumsum(sizes)]
        left, found = np.array([name == piece for name in names]), []
        for i, curve in enumerate(path):
            near = left & ((rest >= curve.min(axis=0) - 2e-7) & (rest <= curve.max(axis=0) + 2e-7)).all(axis=1)
            for index in np.flatnonzero(near):
                t, _, distance = curves.nearest(curve, rest[index])
                if distance <= 2e-7:
                    found.append(((stops[i] + float(curves.t_to_fraction(curve, t)) * sizes[i]) / stops[-1], index))
                    left[index] = False
        return sorted(found)

    welded = True
    for kept, removed, rotation, offset, path_a, path_b in moves:
        if kept not in names and removed not in names:
            continue
        a, b = boundary(kept, path_a), boundary(removed, path_b)
        if len(a) != len(b) or len(a) < 2 or any(abs(x[0] - y[0]) > 1e-5 for x, y in zip(a, b)):
            welded, a, b = False, [], []
        moving = np.array([name == removed for name in names])
        rest[moving] = rest[moving] @ rotation.T + offset
        for (_, i), (_, j) in zip(a, b):
            redirect[j] = i
            positions[i] = (positions[i] + positions[j]) / 2
        names = [kept if name == removed else name for name in names]
    active = redirect == np.arange(len(rest))
    mapping = np.cumsum(active) - 1
    triangles = mapping[redirect[shape.triangles]]
    pieces = list(dict.fromkeys(names))
    return Shape(pieces, np.array([pieces.index(name) for name, keep in zip(names, active) if keep]),
                 rest[active], triangles, positions[active]), welded
