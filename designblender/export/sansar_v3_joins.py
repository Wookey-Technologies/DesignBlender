# SPDX-License-Identifier: Apache-2.0
"""Hold sewn-on edges and cloth tacks by shared points instead of stitches.

Welding an edge onto an internal line along its whole length would give the
line three triangles per edge. Two points can safely become one when they have
no neighbor in common: no edge gains a triangle and no triangle collapses.
Along a seam that joins about every second pair. A tack needs just one.
"""

from collections import Counter

import numpy as np

from ..core import checks, cloth_scale
from ..core.seam_gaps import MAX_SEAM_GAP
from ..solver.tacks import RADIUS
from .sansar import MIN_WELDED_CROSS

# With fewer of its pairs joined than this, an edge would hang loose.
MIN_HELD = .25
# Where the two points of a tack may meet, from the first to the second.
MEETING = .5, .25, .75, 0., 1.


def _names(garment, mesh, name, vertices):
    pieces = dict.fromkeys(garment.piece(mesh.pieces[mesh.vertex_piece[v]]).name for v in vertices)
    return f"{name} ({' and '.join(pieces)})"


def _rim(mesh):
    edges = np.sort(mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    keys, counts = np.unique(edges, axis=0, return_counts=True)
    rim = np.zeros(len(mesh.rest), bool)
    rim[keys[counts == 1]] = True
    return rim


def _seam_pairs(garment, mesh, binding, positions, chain, rim):
    """(point that stays, point that moves onto it), ends first, or none while the seam is open."""
    a, b = chain.a, chain.b
    limit = chain.gap + MAX_SEAM_GAP * cloth_scale.mesh_unit(mesh)
    if (np.linalg.norm(positions[binding[a]] - positions[binding[b]], axis=1) > limit).any():
        return []
    layer = [garment.piece(mesh.pieces[mesh.vertex_piece[side[0]]]).layer for side in (a, b)]
    # Move the sewn edge and leave the line it is sewn to in place. Between
    # two lines the outer layer stays, or else the second side of the seam,
    # which is the support while sewing.
    if (rim[a].mean(), -layer[0]) >= (rim[b].mean(), -layer[1]):
        a, b = b, a
    pairs = list(zip(binding[a].tolist(), binding[b].tolist()))
    return pairs[:1] + pairs[:0:-1][:1] + pairs[1:-1]


def _tack_pairs(mesh, binding, positions, hold, rim):
    """(a, b, where they meet from a to b) for points in the tack's grips, best first, or none while it is open."""
    ends = [binding[grip.vertices] for grip in (hold.a, hold.b)]
    reach = [np.linalg.norm(mesh.rest[grip.vertices] - grip.center(mesh.rest), axis=1) for grip in (hold.a, hold.b)]
    apart = np.linalg.norm(positions[ends[0]][:, None] - positions[ends[1]][None], axis=2)
    # Stay close to both marks and move either layer as little as possible.
    # A moved point shows more on an outline than inside the cloth.
    share = np.reshape(MEETING, (-1, 1, 1))
    shows = [1 + 2 * rim[grip.vertices] for grip in (hold.a, hold.b)]
    cost = np.maximum(share * shows[0][:, None], (1 - share) * shows[1]) * apart + reach[0][:, None] + reach[1]
    cost[:, apart > RADIUS * cloth_scale.mesh_unit(mesh)] = np.inf
    order = np.argsort(cost, axis=None, kind='stable')[:np.isfinite(cost).sum()]
    share, rows, columns = np.unravel_index(order, cost.shape)
    return list(zip(ends[0][rows].tolist(), ends[1][columns].tolist(), np.array(MEETING)[share].tolist()))


class _Cloth:
    """The welded cloth while more of its points are merged."""

    def __init__(self, positions, triangles):
        self.positions, self.triangles = positions.copy(), triangles
        self.owner = np.arange(len(positions))
        self.near = [set() for _ in positions]
        for a, b, c in triangles.tolist():
            self.near[a].update((b, c))
            self.near[b].update((a, c))
            self.near[c].update((a, b))
        edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
        self.shortest = np.full(len(positions), np.inf)
        np.minimum.at(self.shortest, edges.ravel(), np.repeat(lengths, 2))

    def fits(self, a, b, share=0.):
        """Can a and b become one point, `share` of the way from a to b?"""
        if b in self.near[a] or self.near[a] & self.near[b]:
            return False
        # Moving further than the nearest neighbor would badly stretch a sliver.
        distance = np.linalg.norm(self.positions[b] - self.positions[a])
        return self.shortest[a] >= share * distance and self.shortest[b] >= (1 - share) * distance

    def merge(self, a, b, share=0.):
        self.positions[a] += share * (self.positions[b] - self.positions[a])
        for n in self.near[b]:
            self.near[n].discard(b)
            self.near[n].add(a)
        self.near[a] |= self.near[b]
        self.near[b] = set()
        self.owner[self.owner == b] = a

    def problems(self, a=None, b=None, share=0.):
        """Groups of triangles that cross or are flat. With a and b, only what merging them would cause."""
        points, faces = self.positions.astype(np.float32), self.owner[self.triangles]
        moving = None
        if a is not None:
            points[a] = self.positions[a] + share * (self.positions[b] - self.positions[a])
            faces[faces == b] = a
            moving = (faces == a).any(axis=1)
            corners = points[faces]
            low, high = corners[moving].min(axis=(0, 1)), corners[moving].max(axis=(0, 1))
            close = ((corners.max(axis=1) >= low) & (corners.min(axis=1) <= high)).all(axis=1)
            faces, moving = faces[close], moving[close]
        corners = points[faces].astype(float)
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        flat = area < MIN_WELDED_CROSS
        crossing = checks.check_cloth_crossings(points.astype(float), faces, moving=moving).detail['face_pairs']
        return [faces[[f]] for f in np.flatnonzero(flat if moving is None else flat & moving)] + list(faces[crossing])


def _join_seams(positions, triangles, pairs):
    """The cloth with these pairs merged, and the pairs to leave out because they cross or flatten it."""
    cloth, joined = _Cloth(positions, triangles), {}
    used = set()
    for a, b in pairs:
        if a != b and a not in used and b not in used and cloth.fits(a, b):
            cloth.merge(a, b)
            used.update((a, b))
            joined[a] = a, b
    causes = [{p for p in np.unique(faces).tolist() if p in joined} for faces in cloth.problems()]
    causes = [found for found in causes if found]
    # The fewest merges that explain every problem, chosen greedily.
    blamed = set()
    while causes:
        counts = Counter(p for found in causes for p in found)
        worst = max(counts, key=lambda p: (counts[p], -p))
        blamed.add(joined[worst])
        causes = [found for found in causes if worst not in found]
    return cloth, blamed


def _join_tack(cloth, pairs):
    """Merge the first of these pairs that leaves the cloth clear. False if none does."""
    for a, b, share in pairs:
        a, b = int(cloth.owner[a]), int(cloth.owner[b])
        if a == b:
            return True  # its grips already meet
        if cloth.fits(a, b, share) and not cloth.problems(a, b, share):
            cloth.merge(a, b, share)
            return True
    return False


def hold(garment, mesh, binding, positions, chains, tack_holds):
    """Join the seams in `chains` that lie on internal lines, and cloth tacks without thread.

    Return (each old point's new number, new positions, what is now held,
    warnings). Held seams are listed by the `id()` of their chain and tacks by
    their ID. Anything that cannot be held keeps its stitches.
    """
    triangles = binding[mesh.triangles]
    rim = _rim(mesh)
    warnings, waiting, held = [], {}, set()

    def still_open(label):
        warnings.append(f'{label} is still open and keeps its stitches in Sansar. Simulate until it closes.')

    def crossing(label, advice):
        warnings.append(f'{label} keeps its stitches in Sansar. Too few points can be shared without cloth '
                        f'crossing. {advice} or try a smaller particle distance.')

    for chain in chains:
        if chain.gap:
            label = _names(garment, mesh, chain.seam, (chain.a[0], chain.b[0]))
            if pairs := _seam_pairs(garment, mesh, binding, positions, chain, rim):
                waiting[id(chain)] = chain, pairs, label
            else:
                still_open(label)
    dropped = set()
    while True:
        pairs = [p for _, row, _ in waiting.values() for p in row if p not in dropped]
        cloth, blamed = _join_seams(positions, triangles, pairs)
        if blamed:
            dropped |= blamed
            continue
        owner = cloth.owner
        loose = [key for key, (chain, _, _) in waiting.items()
                 if np.mean(owner[binding[chain.a]] == owner[binding[chain.b]]) < MIN_HELD]
        if not loose:
            break
        for key in loose:
            crossing(waiting.pop(key)[2], 'Leave more room between the layers')
    held.update(waiting)
    for tack in tack_holds:
        if tack.b is None or tack.length:
            continue
        label = _names(garment, mesh, tack.id, (tack.a.vertices[0], tack.b.vertices[0]))
        pairs = _tack_pairs(mesh, binding, positions, tack, rim)
        if not pairs:
            still_open(label)
        elif _join_tack(cloth, pairs):
            held.add(tack.id)
        else:
            crossing(label, 'Move its marks')
    kept = np.unique(cloth.owner)
    return np.searchsorted(kept, cloth.owner), cloth.positions[kept], held, list(dict.fromkeys(warnings))
