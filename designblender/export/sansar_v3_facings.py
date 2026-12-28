# SPDX-License-Identifier: Apache-2.0
"""Hold edges sewn onto internal lines by shared points instead of stitches.

Welding such an edge along its whole length would give the line three triangles
per edge. Two points can safely become one when they have no neighbor in
common: no edge gains a triangle and no triangle collapses. Along a seam that
joins about every second pair.
"""

from collections import Counter

import numpy as np

from ..core import checks, cloth_scale
from ..core.seam_gaps import MAX_SEAM_GAP
from .sansar import MIN_WELDED_CROSS

# With fewer of its pairs joined than this, an edge would hang loose.
MIN_HELD = .25


def _rim(mesh):
    edges = np.sort(mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    keys, counts = np.unique(edges, axis=0, return_counts=True)
    rim = np.zeros(len(mesh.rest), bool)
    rim[keys[counts == 1]] = True
    return rim


def _candidates(garment, mesh, binding, positions, chain, rim):
    """Pairs of (point that stays, point that moves onto it), ends first, or None if still open."""
    limit = chain.gap + MAX_SEAM_GAP * cloth_scale.mesh_unit(mesh)
    if (np.linalg.norm(positions[binding[chain.a]] - positions[binding[chain.b]], axis=1) > limit).any():
        return None
    a, b = chain.a, chain.b
    layer = [garment.piece(mesh.pieces[mesh.vertex_piece[side[0]]]).layer for side in (a, b)]
    # Move the sewn edge and leave the line it is sewn to in place. Between
    # two lines the outer layer stays, or else the second side of the seam,
    # which is the support while sewing.
    if (rim[a].mean(), -layer[0]) >= (rim[b].mean(), -layer[1]):
        a, b = b, a
    pairs = list(zip(binding[a].tolist(), binding[b].tolist()))
    return pairs[:1] + pairs[:0:-1][:1] + pairs[1:-1]


def _join(positions, triangles, pairs):
    """Merge pairs without a common neighbor. Return each point's owner and the pairs used."""
    near = [set() for _ in positions]
    for a, b, c in triangles.tolist():
        near[a].update((b, c))
        near[b].update((a, c))
        near[c].update((a, b))
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    shortest = np.full(len(positions), np.inf)
    lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
    np.minimum.at(shortest, edges.ravel(), np.repeat(lengths, 2))
    owner = np.arange(len(positions))
    joined = {}
    used = set()
    for a, b in pairs:
        if a == b or a in used or b in used or b in near[a] or near[a] & near[b]:
            continue
        # Moving further than the nearest neighbor would badly stretch a sliver.
        if shortest[b] < np.linalg.norm(positions[a] - positions[b]):
            continue
        for n in near[b]:
            near[n].discard(b)
            near[n].add(a)
        near[a] |= near[b]
        near[b] = set()
        owner[b] = a
        used.update((a, b))
        joined[a] = a, b
    return owner, joined


def _blamed(positions, triangles, owner, joined):
    """The fewest joins that explain every crossing and flattened triangle, chosen greedily."""
    faces = owner[triangles]
    points = positions.astype(np.float32).astype(float)
    corners = points[faces]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    problems = [[int(face)] for face in np.flatnonzero(area < MIN_WELDED_CROSS)]
    problems += checks.check_cloth_crossings(points, faces).detail['face_pairs'].tolist()
    causes = []
    for problem in problems:
        touched = np.unique(faces[problem])
        found = {p for p in touched.tolist() if p in joined}
        if not found:
            # The cloth beside a tilted triangle can cross too.
            near = np.unique(faces[np.isin(faces, touched).any(axis=1)])
            found = {p for p in near.tolist() if p in joined}
        if found:
            causes.append(found)
    blamed = set()
    while causes:
        counts = Counter(p for found in causes for p in found)
        worst = max(counts, key=lambda p: (counts[p], -p))
        blamed.add(joined[worst])
        causes = [found for found in causes if worst not in found]
    return blamed


def hold(garment, mesh, binding, positions, chains):
    """Join the seams in `chains` that lie on internal lines.

    Return (each old point's new number, new positions, the `id()` of every
    chain now held, warnings). A seam that cannot be held keeps its stitches.
    """
    triangles = binding[mesh.triangles]
    rim = _rim(mesh)
    warnings, waiting = [], {}
    for chain in chains:
        if not chain.gap:
            continue
        pairs = _candidates(garment, mesh, binding, positions, chain, rim)
        if pairs is None:
            warnings.append(f'{_where(garment, mesh, chain)} is still open and keeps its stitches in Sansar. '
                            'Simulate until it closes.')
        else:
            waiting[id(chain)] = chain, pairs
    dropped = set()
    while True:
        pairs = [p for _, row in waiting.values() for p in row if p not in dropped]
        owner, joined = _join(positions, triangles, pairs)
        blamed = _blamed(positions, triangles, owner, joined)
        if blamed:
            dropped |= blamed
            continue
        loose = [key for key, (chain, _) in waiting.items()
                 if np.mean(owner[binding[chain.a]] == owner[binding[chain.b]]) < MIN_HELD]
        if not loose:
            break
        for key in loose:
            chain, _ = waiting.pop(key)
            warnings.append(f'{_where(garment, mesh, chain)} keeps its stitches in Sansar. Too few points can be '
                            'shared without cloth crossing. Leave more room between the layers or try a '
                            'smaller particle distance.')
    kept = np.unique(owner)
    return np.searchsorted(kept, owner), positions[kept], set(waiting), list(dict.fromkeys(warnings))


def _where(garment, mesh, chain):
    names = dict.fromkeys(garment.piece(mesh.pieces[mesh.vertex_piece[side[0]]]).name for side in (chain.a, chain.b))
    return f"{chain.seam} ({' and '.join(names)})"
