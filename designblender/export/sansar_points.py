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
from ..solver import point_holds
from . import sansar_payload


@dataclass(eq=False)
class _Site:
    """The triangles around a possible stitch, one per edge facing the point."""
    flat: np.ndarray
    position: np.ndarray
    distance: float
    height: float
    vertex: int | None
    edges: np.ndarray
    parents: np.ndarray


def _site(mesh, positions, shared, mark, radius, vertices, weights):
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
    if vertex is not None and shared[vertex]:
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


def _sites(mesh, positions, shared, mark, radius, grip):
    """Try the mark first. For difficult buttons also sample the rest of the grip."""
    nearby, tri, weights = grip
    cache = {}

    def site(vertices, weights):
        key = tuple(np.round(weights @ mesh.rest[vertices], 10))
        if key not in cache:
            cache[key] = _site(mesh, positions, shared, mark, radius, vertices, weights)
        return cache[key]

    def samples(expand):
        yield site(tri, weights)
        # One ring beyond the mark avoids pairing every sample on fine cloth.
        faces = nearby[np.isin(nearby, tri).any(axis=1)] if expand else [tri]
        for face in faces:
            yield site(face, np.full(3, 1/3))
            for a, b in zip(face, np.roll(face, -1)):
                edge = mesh.rest[b] - mesh.rest[a]
                t = np.clip((mark - mesh.rest[a]) @ edge / (edge @ edge), 0., 1.)
                for f in (t, .5, 0.):
                    yield site(np.array([a, b]), np.array([1-f, f]))
            if expand:
                # After resizing, even a quarter of an edge can span the grip.
                # Subdivide those quarters again without growing the grip.
                corners = mesh.rest[face]
                longest = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).max()
                steps = 12 if longest > 4 * radius else 4
                for i in range(steps + 1):
                    for j in range(steps + 1 - i):
                        yield site(face, np.array([i, j, steps-i-j]) / steps)

    def opposite(point):
        index, _, weights = measure.nearest_triangle(point, positions[nearby])
        return site(nearby[index], weights)

    return samples, opposite


def _choices(left, right, radius, expand, tried):
    """Prefer the marks and short moves relative to the space around each point."""
    sample_a, project_a = left
    sample_b, project_b = right
    a, b = [list(dict.fromkeys(s for s in sample(expand) if s is not None))
            for sample in (sample_a, sample_b)]
    pairs = list(product(a, b))
    pairs.extend((p, project_b(p.position)) for p in a)
    pairs.extend((project_a(p.position), p) for p in b)
    for u, v in pairs:
        if u is None or v is None or (u, v) in tried:
            continue
        tried.add((u, v))
        if np.intersect1d(u.parents, v.parents).size:
            continue
        gap = np.linalg.norm(u.position - v.position)
        error = np.hypot(u.distance, v.distance)
        # Share the move in proportion to the two triangles' heights, or
        # meet halfway when that keeps a bend clear. A large move over a
        # short height makes a spike. A halfway ring halves that height.
        share = u.height / (u.height + v.height)
        for t in (.5,) if abs(share - .5) < 1e-8 else (share, .5):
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


def _fixed(mesh, shared):
    """Keep the outline, previous stitches and painted steam in place."""
    edges = mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    fixed = shared.copy()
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


def _near(corners, low, high):
    return ((corners.max(axis=1) >= low - 1e-7) & (corners.min(axis=1) <= high + 1e-7)).all(axis=1)


def _screen_lining(choices, positions, lining):
    """Check one new triangle per side in batches before cutting either pattern.

    A lining between the grips can rule out every trial, including both
    alignments of a loose tack. Surviving cuts still get the full check.
    """
    if not len(lining):
        return choices
    low, high = lining.min(axis=1), lining.max(axis=1)
    clear = []
    for start in range(0, len(choices), 128):
        batch = choices[start:start+128]
        centers = np.array([point for _, _, point, _ in batch], np.float32).astype(float)
        blocked = np.zeros(len(batch), bool)
        for side in (0, 1):
            edges = []
            for _, sites, _, half in batch:
                site = sites[side]
                edge = positions[site.edges[0]]
                edges.append((edge + site.position) / 2 if half else edge)
            faces = np.concatenate((centers[:, None], np.array(edges, np.float32).astype(float)), axis=1)
            i, j = np.nonzero(((high >= faces.min(axis=1)[:, None] - 1e-7) &
                               (low <= faces.max(axis=1)[:, None] + 1e-7)).all(axis=2))
            if len(i):
                blocked[i[checks._pierces(faces[i], lining[j])]] = True
                feet, _ = measure.tri_closest_features(centers[i], *lining[j].transpose(1, 0, 2))
                blocked[i[np.linalg.norm(feet - centers[i], axis=1) < 1e-7]] = True
        clear.extend(choice for choice, skip in zip(batch, blocked) if not skip)
    return clear


def _trial(mesh, binding, welded, ends, metric, choices, slack, shared, body):
    triangles = binding[mesh.triangles]
    corners = welded.astype(np.float32).astype(float)[triangles]
    lining = corners[~np.isin(mesh.triangle_piece, [i for i, _ in ends])]
    choices = _screen_lining(choices, welded[binding], lining)
    if not choices:
        return None
    low, high = corners.min(axis=1), corners.max(axis=1)
    fixed = _fixed(mesh, shared)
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
        flat = pattern.rest[changed]
        if np.any(_area(flat) * _area(mesh.rest[mesh.triangles[source]]) <= 0):
            continue
        rest = metric(flat, mesh.triangle_piece[source], mesh.steam_scale[source]).astype(np.float32).astype(float)
        if np.any(_area(rest)**2 < sansar_payload.MIN_REST_CROSS_SQUARED):
            continue
        after = xyz.astype(np.float32).astype(float)
        new = after[ids[faces]]
        if np.any(np.sum(_normals(corners[parents]) * _normals(new), axis=1) <= 0):
            continue
        # Each cut inherits the grain, shrinkage and Steam of its parent face.
        local = np.arange(3 * len(rest)).reshape(-1, 3)
        drape = after[ids[changed]].reshape(-1, 3)
        if measure.stretch_map(rest.reshape(-1, 2), local, drape).triangle_stretches.max() > 2:
            continue
        if body and checks.check_surface_crossings(after, ids[faces], *body).count:
            continue
        near = ((high >= new.min(axis=(0, 1)) - 1e-7) & (low <= new.max(axis=(0, 1)) + 1e-7)).all(axis=1)
        stitch = after[len(welded)]  # first new particle, followed by any midpoint rings
        if _clear(after, stitch, ids[faces], triangles[near & keep]):
            return pattern, ids, xyz, faces, parents
    return None


def _region(mesh, positions, ends, grips, radius, body):
    """Faces that can move in the pattern, plus cloth and body in the way in 3D."""
    movable = np.zeros(len(mesh.rest), bool)
    for (piece, mark), (covered, _, _) in zip(ends, grips):
        extent = np.linalg.norm(mesh.rest[covered] - mark, axis=2).max()
        reach = radius + 3 * (radius + extent)  # upper bound on _align's falloff
        movable |= (mesh.vertex_piece == piece) & (np.linalg.norm(mesh.rest - mark, axis=1) <= reach)
    pos = positions.astype(np.float32).astype(float)
    corners = pos[np.vstack([g[0] for g in grips])]
    low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    surface = None
    if body is not None:
        near = _near(body.positions[body.triangles], low, high)
        if near.any():
            points, faces = np.unique(body.triangles[near], return_inverse=True)
            surface = body.positions[points], faces.reshape(-1, 3)
    region = np.flatnonzero(movable[mesh.triangles].any(axis=1) | _near(pos[mesh.triangles], low, high))
    return region, surface


def join(mesh, binding, welded, ends, radius, metric, *, thread, body):
    """Try a local stitch. A button has no thread setting, a tack can have slack."""
    grips = [point_holds.coverage(mesh, mesh.pieces[i], mark, radius) for i, mark in ends]
    if any(g is None for g in grips):
        return None
    if thread is not None and np.intersect1d(grips[0][0], grips[1][0]).size:
        return None  # the simulator ignores tacks whose grips overlap
    a, b = [weights @ welded[binding[tri]] for _, tri, weights in grips]
    if np.linalg.norm(a - b) > 2 * radius:
        return None

    region, surface = _region(mesh, welded[binding], ends, grips, radius, body)
    vertices, triangles = np.unique(mesh.triangles[region], return_inverse=True)
    particles, ids = np.unique(binding[vertices], return_inverse=True)
    local = replace(mesh, rest=mesh.rest[vertices], vertex_piece=mesh.vertex_piece[vertices],
                    triangles=triangles.reshape(-1, 3), triangle_piece=mesh.triangle_piece[region],
                    steam_scale=mesh.steam_scale[region])
    shared = np.bincount(binding)[binding[vertices]] > 1
    positions = welded[binding[vertices]]
    left, right = [_sites(local, positions, shared, mark, radius,
                          (np.searchsorted(vertices, covered), np.searchsorted(vertices, tri), weights))
                   for (_, mark), (covered, tri, weights) in zip(ends, grips)]
    tried = set()
    for expand in (False, True) if thread is None else (False,):
        choices = sorted(_choices(left, right, radius, expand, tried), key=lambda c: c[0])
        result = _trial(local, ids, welded[particles], ends, metric, choices, bool(thread), shared, surface)
        if result is not None:
            return _merge(mesh, binding, welded, region, vertices, particles, result)
    return None


def _merge(mesh, binding, welded, region, vertices, particles, result):
    """Keep the original order outside the cut, including all earlier stitches."""
    pattern, ids, xyz, faces, parents = result
    nv, npart = len(vertices), len(particles)
    rest = np.vstack((mesh.rest, pattern.rest[nv:]))
    rest[vertices] = pattern.rest[:nv]
    vertices = np.r_[vertices, len(mesh.rest) + np.arange(len(pattern.rest) - nv)]
    particles = np.r_[particles, len(welded) + np.arange(len(xyz) - npart)]
    binding = np.r_[binding, particles[ids[nv:]]]
    binding[vertices[:nv]] = particles[ids[:nv]]
    keep = np.ones(len(mesh.triangles), bool)
    keep[region[parents]] = False
    source = np.r_[np.flatnonzero(keep), region[parents]]
    pattern = replace(mesh, rest=rest, vertex_piece=np.r_[mesh.vertex_piece, pattern.vertex_piece[nv:]],
                      triangles=np.vstack((mesh.triangles[keep], vertices[faces])),
                      triangle_piece=mesh.triangle_piece[source], steam_scale=mesh.steam_scale[source])
    return pattern, binding, np.vstack((welded, xyz[npart:]))
