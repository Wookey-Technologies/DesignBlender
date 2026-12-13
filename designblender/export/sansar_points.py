# SPDX-License-Identifier: Apache-2.0
"""One shared particle per fastening in a sewn Sansar v1 garment.

Each side keeps its own flat vertex for the pattern and texture. The binding
maps both vertices to one particle in the drape. Only the triangles touching
the stitch need to be cut. Try nearby cuts when a fold or an edge is in the way.
"""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from ..core import checks, measure
from . import sansar_payload


@dataclass
class _Site:
    """The triangles around a possible stitch, one per edge facing the point."""
    flat: np.ndarray
    position: np.ndarray
    distance: float
    height: float
    vertex: int | None
    edges: np.ndarray
    parents: np.ndarray


def _site(mesh, positions, binding, mark, radius, vertices, weights):
    # On an edge, split both incident faces. At an existing vertex, keep
    # its whole fan. Never pull a boundary or a previous stitch out of place.
    use = weights > 1e-7
    ids = vertices[use]
    weights = weights[use] / weights[use].sum()
    flat = weights @ mesh.rest[ids]
    distance = np.linalg.norm(flat - mark)
    if distance > radius:
        return None
    vertex = ids[0] if len(ids) == 1 else None
    if vertex is not None and np.count_nonzero(binding == binding[vertex]) > 1:
        return None
    faces = np.flatnonzero(np.isin(mesh.triangles, ids).sum(axis=1) == len(ids))
    edges, parents = [], []
    for face in faces:
        a, b, c = mesh.triangles[face]
        for u, v in ((a, b), (b, c), (c, a)):
            if vertex in (u, v) or (len(ids) == 2 and u in ids and v in ids):
                continue
            edges.append((u, v))
            parents.append(face)
    if not edges or {u for u, _ in edges} != {v for _, v in edges}:
        return None  # open fan
    edges = np.asarray(edges)
    position = weights @ positions[ids]
    a, b = positions[edges].transpose(1, 0, 2)
    height = np.min(np.linalg.norm(np.cross(a - position, b - position), axis=1) /
                    np.maximum(np.linalg.norm(a - b, axis=1), 1e-20))
    # Avoid slivers even before the two layers are drawn together.
    if height < .015 * radius:
        return None
    return _Site(flat, position, distance, height, vertex, edges, np.array(parents))


def _sites(mesh, positions, binding, piece, mark, radius):
    """Start at the mark. Nearby folds can leave more room on an edge or corner."""
    faces = mesh.triangles[mesh.triangle_piece == piece]
    flat = mesh.rest[faces]
    i, foot, weights = measure.nearest_triangle(mark, flat)
    if np.linalg.norm(foot - mark) > 1e-7:
        return None
    tri = faces[i]
    samples = [(tri, weights), (tri, np.full(3, 1/3))]
    for a, b in zip(tri, np.roll(tri, -1)):
        edge = mesh.rest[b] - mesh.rest[a]
        t = np.clip((mark - mesh.rest[a]) @ edge / (edge @ edge), 0., 1.)
        samples.extend([(np.array([a, b]), np.array([1-t, t])),
                        (np.array([a, b]), np.array([.5, .5])),
                        (np.array([a]), np.ones(1))])

    def site(vertices, weights):
        return _site(mesh, positions, binding, mark, radius, vertices, weights)

    sites = [s for v, w in samples if (s := site(v, w)) is not None]
    feet, _ = measure.tri_closest_features(mark, *flat.transpose(1, 0, 2))
    nearby = faces[np.linalg.norm(feet - mark, axis=1) <= radius]

    def opposite(point):
        index, _, weights = measure.nearest_triangle(point, positions[nearby])
        return site(nearby[index], weights)

    return sites, opposite, weights @ positions[tri], nearby


def _choices(left, right, radius):
    """Prefer the marks and short moves relative to the space around each point."""
    if left is None or right is None:
        return
    a, project_a, start, grip_a = left
    b, project_b, end, grip_b = right
    if not a or not b or np.linalg.norm(start - end) > 2 * radius:
        return
    if np.intersect1d(grip_a, grip_b).size:
        return  # overlapping grips on the same piece
    pairs = list(product(a, b))
    pairs.extend((p, project_b(p.position)) for p in a)
    pairs.extend((project_a(p.position), p) for p in b)
    for u, v in pairs:
        if u is None or v is None or np.intersect1d(u.parents, v.parents).size:
            continue
        gap = np.linalg.norm(u.position - v.position)
        error = np.hypot(u.distance, v.distance)
        # Share the move in proportion to the two triangles' heights, or
        # meet halfway when that keeps a bend clear. A large move over a
        # short height makes a spike. A halfway ring halves that height.
        for t in dict.fromkeys((u.height / (u.height + v.height), .5)):
            point = u.position + t * (v.position - u.position)
            for half in (False, True):
                slope = gap * max(t / u.height, (1-t) / v.height) * (2 if half else 1)
                if slope <= 1.5:
                    yield error + gap / 2 + .4 * radius * slope, (u, v), point, half


def _patch(mesh, binding, welded, sites, point, half):
    """Join only the centers. Optionally keep the old drape halfway out."""
    rest, pieces, particles, faces, parents = [], [], [], [], []
    extra = [point]
    for site in sites:
        center = site.vertex
        owner = mesh.vertex_piece[site.edges[0, 0]]
        if center is None:
            center = len(mesh.rest) + len(rest)
            rest.append(site.flat)
            pieces.append(owner)
            particles.append(len(welded))
        else:
            binding[center] = len(welded)
        middle = {}
        if half:
            for a in site.edges[:, 0]:
                middle[a] = len(mesh.rest) + len(rest)
                rest.append((mesh.rest[a] + site.flat) / 2)
                pieces.append(owner)
                particles.append(len(welded) + len(extra))
                extra.append((welded[binding[a]] + site.position) / 2)
        for (a, b), parent in zip(site.edges, site.parents):
            if half:
                x, y = middle[a], middle[b]
                faces.extend([(a, b, x), (x, b, y), (x, y, center)])
                parents.extend([parent] * 3)
            else:
                faces.append((a, b, center))
                parents.append(parent)
    if rest:
        mesh = replace(mesh, rest=np.vstack((mesh.rest, rest)), vertex_piece=np.r_[mesh.vertex_piece, pieces])
        binding = np.r_[binding, particles]
    return mesh, binding, np.vstack((welded, extra)), np.asarray(faces), np.asarray(parents)


def _fixed(mesh, binding):
    """Keep the outline, previous stitches and painted steam in place."""
    edges = mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    fixed = np.bincount(binding)[binding] > 1
    fixed[edges[counts == 1]] = True
    fixed[mesh.triangles[mesh.steam_scale != 1]] = True
    return fixed


def _align(mesh, fixed, ends, sites, fraction):
    """Put the pattern marks at the stitch without changing the 3D drape.

    Spread a shift over the next few triangles so a mark close to an edge
    need not leave a paper-thin triangle. Only interior samples can slide.
    """
    rest = mesh.rest.copy()
    aligned = []
    for (piece, mark), site in zip(ends, sites):
        delta = (mark - site.flat) * fraction
        if np.any(mesh.steam_scale[site.parents] != 1) and np.linalg.norm(delta) > 1e-9:
            return None
        free = (mesh.vertex_piece == piece) & ~fixed
        reach = 3 * np.linalg.norm(mesh.rest[site.edges] - site.flat, axis=2).max()
        t = np.maximum(1 - np.linalg.norm(mesh.rest[free] - site.flat, axis=1) / reach, 0.)
        rest[free] += (t*t*(3 - 2*t))[:, None] * delta
        aligned.append(replace(site, flat=site.flat + delta))
    # A fold can put both grips on one piece, within reach of each other.
    for site in aligned:
        if site.vertex is not None:
            rest[site.vertex] = site.flat
    return replace(mesh, rest=rest), aligned


def _area(flat):
    return np.linalg.det(flat[:, 1:] - flat[:, :1])


def _normals(p):
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def _clear(positions, stitch, faces, nearby):
    # The crossing check allows point contact. A lining caught exactly
    # between the two grips would then have a stitch through it.
    if len(nearby):
        feet, _ = measure.tri_closest_features(stitch, *positions[nearby].transpose(1, 0, 2))
        if np.any(np.linalg.norm(feet - stitch, axis=1) < 1e-7):
            return False
    local = np.vstack((faces, nearby))
    moving = np.arange(len(local)) < len(faces)
    return not checks.check_cloth_crossings(positions, local, moving=moving).count


def join(mesh, binding, welded, ends, radius, shrink, *, slack):
    """Find a clear stitch inside both grips without changing the surrounding cloth."""
    positions = welded[binding]
    left, right = [_sites(mesh, positions, binding, i, mark, radius) for i, mark in ends]
    choices = sorted(_choices(left, right, radius), key=lambda c: c[0])
    if not choices:
        return None
    triangles = binding[mesh.triangles]
    corners = welded.astype(np.float32).astype(float)[triangles]
    low, high = corners.min(axis=1), corners.max(axis=1)
    fixed = _fixed(mesh, binding)
    # A short thread has some play. A button must meet its hole exactly.
    for fraction, (_, sites, point, half) in product((1., .75) if slack else (1.,), choices):
        edges = binding[np.vstack([s.edges for s in sites])]
        if not half and len(np.unique(edges[:, 0])) != len(edges):
            continue  # a shared edge would sew the space between two buttons
        aligned = _align(mesh, fixed, ends, sites, fraction)
        if aligned is None:
            continue
        pattern, sites = aligned
        moved = (pattern.rest != mesh.rest).any(axis=1)
        pattern, ids, xyz, faces, parents = _patch(pattern, binding.copy(), welded, sites, point, half)
        keep = np.ones(len(triangles), bool)
        keep[parents] = False
        other = keep & moved[mesh.triangles].any(axis=1)
        changed = np.vstack((faces, mesh.triangles[other]))
        source = np.r_[parents, np.flatnonzero(other)]
        area = _area(pattern.rest[changed])
        if np.any(area * _area(mesh.rest[mesh.triangles[source]]) <= 0):
            continue
        area *= shrink[mesh.triangle_piece[source]] * mesh.steam_scale[source]**2
        if np.any(area**2 < sansar_payload.MIN_REST_CROSS_SQUARED):
            continue
        after = xyz.astype(np.float32).astype(float)
        new = after[ids[faces]]
        if np.any(np.sum(_normals(corners[parents]) * _normals(new), axis=1) <= 0):
            continue
        # Reject spikes, including stretching across the narrow side of a face.
        if measure.stretch_map(pattern.rest, changed, after[ids]).triangle_stretches.max() > 2:
            continue
        near = ((high >= new.min(axis=(0, 1))) & (low <= new.max(axis=(0, 1)))).all(axis=1)
        stitch = after[len(welded)]  # first new particle, followed by any midpoint rings
        if not _clear(after, stitch, ids[faces], triangles[near & keep]):
            continue
        source = np.r_[np.flatnonzero(keep), parents]
        pattern = replace(pattern, triangles=np.vstack((mesh.triangles[keep], faces)),
                          triangle_piece=mesh.triangle_piece[source], steam_scale=mesh.steam_scale[source])
        return pattern, ids, xyz
    return None
