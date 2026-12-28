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
from ..solver.tacks import RADIUS
from .sansar import MIN_WELDED_CROSS

# An edge hangs loose with fewer of its pairs joined than this, or with a
# stretch that is longer than both of these without a joined pair. An end is
# held on one side only, so it may pass the length by just one pair spacing.
MIN_HELD = .25
MAX_LOOSE_PAIRS = 4
MAX_LOOSE = .03  # m
# The marks of a closed tack are at most this far apart in the drape. The
# shared point lies as close to each mark in the pattern, or at the nearest
# point of coarser cloth.
MAX_TACK_GAP = 1.5 * RADIUS
# Joins tried for a tack, best first. The hardest one seen on a tailored jacket
# took 116, and tightly stacked fine cloth can offer thousands.
MAX_TRIES = 400
# Where the two points of a tack may meet, from the first to the second.
MEETING = .5, .25, .75, 0., 1.


def _names(garment, mesh, name, vertices):
    pieces = dict.fromkeys(garment.piece(mesh.pieces[mesh.vertex_piece[v]]).name for v in vertices)
    return f"{name} ({' and '.join(pieces)})"


def _edge_keys(mesh, ends):
    ends = np.sort(ends, axis=-1)
    return ends[..., 0] * len(mesh.rest) + ends[..., 1]


def _rim(mesh):
    """Which points are on an outline, and the keys of the edges inside the cloth."""
    edges = mesh.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    keys, counts = np.unique(_edge_keys(mesh, edges), return_counts=True)
    rim = np.zeros(len(mesh.rest), bool)
    rim[np.concatenate(np.divmod(keys[counts == 1], len(mesh.rest)))] = True
    return rim, keys[counts == 2]


def _seam_pairs(garment, mesh, binding, chain, inside):
    """(point that stays, point that moves onto it), ends first."""
    a, b = chain.a, chain.b
    # A line across a narrow strap can have every point on the outline, so
    # look at its edges.
    edge = [not np.isin(_edge_keys(mesh, np.column_stack((side[:-1], side[1:]))), inside).any() for side in (a, b)]
    layer = [garment.piece(mesh.pieces[mesh.vertex_piece[side[0]]]).layer for side in (a, b)]
    # Move the sewn edge and leave the line it is sewn to in place. Between
    # two lines the outer layer stays, or else the second side of the seam,
    # which is the support while sewing.
    if (edge[0], -layer[0]) >= (edge[1], -layer[1]):
        a, b = b, a
    pairs = list(zip(binding[a].tolist(), binding[b].tolist()))
    return pairs[:1] + pairs[:0:-1][:1] + pairs[1:-1]


def _is_loose(mesh, binding, owner, chain):
    """Does too much of this sewn edge lie between shared points?"""
    shared = owner[binding[chain.a]] == owner[binding[chain.b]]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mesh.rest[chain.b], axis=0), axis=1))]
    limit, spacing = MAX_LOOSE * cloth_scale.mesh_unit(mesh), along[-1] / max(len(along) - 1, 1)
    # An edge that is sewn to itself, like a cuff's, ends where it starts. It
    # has no ends, and the stretch across that point counts as one.
    if len(shared) > 2 and all(binding[side[0]] == binding[side[-1]] for side in (chain.a, chain.b)):
        shared = shared[:-1]
        held = np.flatnonzero(shared)
        if shared.mean() < MIN_HELD:
            return True
        around = np.r_[held, held[0] + len(shared)]
        along = np.r_[along, along[-1] + along[1:]]
        return ((np.diff(around) > MAX_LOOSE_PAIRS) & (np.diff(along[around]) > limit)).any()
    if shared.mean() < MIN_HELD:
        return True
    held = np.flatnonzero(shared)
    if max(along[held[0]], along[-1] - along[held[-1]]) > limit + spacing:
        return True
    stops = np.unique(np.r_[0, held, len(shared) - 1])
    return ((np.diff(stops) > MAX_LOOSE_PAIRS) & (np.diff(along[stops]) > limit)).any()


def _tack_is_open(mesh, drape, hold):
    return np.linalg.norm(hold.a.center(drape) - hold.b.center(drape)) > MAX_TACK_GAP * cloth_scale.mesh_unit(mesh)


def _tack_pairs(mesh, binding, drape, hold, rim):
    """(a, b, where they meet from a to b) for points near the two marks, best first."""
    unit = cloth_scale.mesh_unit(mesh)
    ends, reach = [], []
    for grip in (hold.a, hold.b):
        away = np.linalg.norm(mesh.rest[grip.vertices] - grip.center(mesh.rest), axis=1)
        near = away <= max(MAX_TACK_GAP * unit, away.min())
        ends.append(grip.vertices[near])
        reach.append(away[near])
    apart = np.linalg.norm(drape[ends[0]][:, None] - drape[ends[1]][None], axis=2)
    # Stay close to both marks and move either layer as little as possible.
    # A moved point shows more on an outline than inside the cloth.
    share = np.reshape(MEETING, (-1, 1, 1))
    shows = [1 + 2 * rim[end] for end in ends]
    cost = np.maximum(share * shows[0][:, None], (1 - share) * shows[1]) * apart + reach[0][:, None] + reach[1]
    cost[:, apart > RADIUS * unit] = np.inf
    order = np.argsort(cost, axis=None, kind='stable')[:min(np.isfinite(cost).sum(), MAX_TRIES)]
    share, rows, columns = np.unravel_index(order, cost.shape)
    a, b = (binding[end] for end in ends)
    return list(zip(a[rows].tolist(), b[columns].tolist(), np.array(MEETING)[share].tolist()))


def _seam_holds(mesh, binding, chains, hold):
    """Does a closed edge-to-edge seam join the tack's two layers near both marks?"""
    grips = hold.a, hold.b
    marks = [grip.center(mesh.rest) for grip in grips]
    pieces = [mesh.vertex_piece[grip.triangle[0]] for grip in grips]
    for chain in chains:
        if chain.gap or not len(chain.a) or (binding[chain.a] != binding[chain.b]).any():
            continue
        for sides in ((chain.a, chain.b), (chain.b, chain.a)):
            if [mesh.vertex_piece[side[0]] for side in sides] == pieces:
                away = [np.linalg.norm(mesh.rest[side] - mark, axis=1) for side, mark in zip(sides, marks)]
                if np.maximum(*away).min() <= MAX_TACK_GAP * cloth_scale.mesh_unit(mesh):
                    return True
    return False


def _touching(corners, others):
    """Which triangles reach into the box around the others?"""
    low, high = others.min(axis=(0, 1)), others.max(axis=(0, 1))
    return ((corners.max(axis=1) >= low) & (corners.min(axis=1) <= high)).all(axis=1)


def _normals(points, faces):
    corners = points[faces]
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def _spoiled(points, faces, normals, skin):
    """Which of these triangles are flat, turned over or through the body?"""
    now = _normals(points, faces)
    bad = (np.linalg.norm(now, axis=1) < MIN_WELDED_CROSS) | (np.einsum('ij,ij->i', now, normals) <= 0)
    if len(skin) and len(faces):
        cloth = points[faces]
        skin = skin[_touching(skin, cloth)]
        bad[checks.check_surface_crossings(cloth.reshape(-1, 3), np.arange(cloth.size // 3).reshape(-1, 3),
                                           skin.reshape(-1, 3), np.arange(skin.size // 3).reshape(-1, 3)).triangles] = True
    return bad


def _crosses(points, faces, changed):
    """Do these few triangles cross any of the others? Quicker than checking all the cloth."""
    corners = points[faces]
    low, high = corners.min(axis=1) - 1e-7, corners.max(axis=1) + 1e-7
    a, b = np.nonzero(((low[changed][:, None] <= high) & (high[changed][:, None] >= low)).all(axis=2))
    a = changed[a]
    nearby, pairs = np.unique((a[a != b], b[a != b]), return_inverse=True)
    return checks._triangles_intersect(points, faces[nearby], *pairs.reshape(2, -1)).any()


class _Cloth:
    """The welded cloth while more of its points are merged."""

    def __init__(self, positions, triangles):
        self.points = positions.astype(np.float32).astype(float)  # as the file stores them
        self.faces = triangles.copy()
        self.normals = _normals(self.points, triangles)
        self.owner = np.arange(len(positions))
        self.near = [set() for _ in positions]
        self.around = [[] for _ in positions]
        for i, face in enumerate(triangles.tolist()):
            for p in face:
                self.near[p].update(face)
                self.around[p].append(i)
        for p, near in enumerate(self.near):
            near.discard(p)
        edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
        self.shortest = np.full(len(positions), np.inf)
        np.minimum.at(self.shortest, edges.ravel(), np.repeat(lengths, 2))

    def fits(self, a, b, share=0.):
        """Can a and b become one point, `share` of the way from a to b?"""
        if b in self.near[a] or self.near[a] & self.near[b]:
            return False
        # Moving further than the nearest neighbor would badly stretch a sliver.
        distance = np.linalg.norm(self.points[b] - self.points[a])
        return self.shortest[a] >= share * distance and self.shortest[b] >= (1 - share) * distance

    def meeting(self, a, b, share):
        return np.float32(self.points[a] + share * (self.points[b] - self.points[a]))

    def merge(self, a, b, share=0.):
        self.points[a] = self.meeting(a, b, share)
        faces = self.faces[self.around[b]]
        faces[faces == b] = a
        self.faces[self.around[b]] = faces
        for n in self.near[b]:
            self.near[n].discard(b)
            self.near[n].add(a)
        self.near[a] |= self.near[b]
        self.around[a] += self.around[b]
        self.near[b], self.around[b] = set(), []
        self.owner[self.owner == b] = a


def _join_seams(positions, triangles, skin, pairs):
    """The cloth with these pairs merged, and the pairs to leave out because they spoil it."""
    cloth, joined = _Cloth(positions, triangles), {}
    used = set()
    for a, b in pairs:
        if a != b and a not in used and b not in used and cloth.fits(a, b):
            cloth.merge(a, b)
            used.update((a, b))
            joined[a] = a, b
    changed = np.unique([i for a in joined for i in cloth.around[a]]).astype(int)
    problems = list(cloth.faces[changed[_spoiled(cloth.points, cloth.faces[changed], cloth.normals[changed], skin)]])
    problems += list(cloth.faces[checks.check_cloth_crossings(cloth.points, cloth.faces).detail['face_pairs']])
    causes = [{p for p in np.unique(faces).tolist() if p in joined} for faces in problems]
    causes = [found for found in causes if found]
    # The fewest merges that explain every problem, chosen greedily.
    blamed = set()
    while causes:
        counts = Counter(p for found in causes for p in found)
        worst = max(counts, key=lambda p: (counts[p], -p))
        blamed.add(joined[worst])
        causes = [found for found in causes if worst not in found]
    return cloth, blamed


def _join_tack(cloth, pairs, skin):
    """Merge the first of these pairs that leaves the cloth clear. False if none does."""
    if not pairs:
        return False
    pairs = [(int(cloth.owner[a]), int(cloth.owner[b]), share) for a, b, share in pairs]
    # Every triangle that could change lies inside one small box, so copy out
    # just the cloth and body there.
    ends = {p for a, b, _ in pairs for p in (a, b)}
    moving = cloth.points[cloth.faces[sorted({i for p in ends for i in cloth.around[p]})]]
    local = np.flatnonzero(_touching(cloth.points[cloth.faces], moving))
    if len(skin):
        skin = skin[_touching(skin, moving)]
    ids, faces = np.unique(cloth.faces[local], return_inverse=True)
    points, faces, normals = cloth.points[ids], faces.reshape(-1, 3), cloth.normals[local]
    for a, b, share in pairs:
        # A point that is already shared belongs to another join.
        if a == b or not cloth.fits(a, b, share):
            continue
        i, j = np.searchsorted(ids, (a, b))
        trial, merged = points.copy(), faces.copy()
        trial[i] = cloth.meeting(a, b, share)
        merged[merged == j] = i
        changed = (merged == i).any(axis=1)
        if _spoiled(trial, merged[changed], normals[changed], skin).any():
            continue
        if not _crosses(trial, merged, np.flatnonzero(changed)):
            cloth.merge(a, b, share)
            return True
    return False


def hold(garment, mesh, binding, positions, chains, tack_holds, still_open=(), skin=None):
    """Join the seams in `chains` that lie on internal lines, and cloth tacks without thread.

    `still_open` holds the `id()` of every chain that sewing has not closed.
    `skin` is the body's (positions, triangles) beside the cloth.
    Return (each old point's new number, new positions, what is now held,
    warnings, why each tack that isn't held needs its stitch). Held seams are
    listed by the `id()` of their chain and tacks by their ID. Anything that
    cannot be held keeps its stitches.
    """
    triangles = binding[mesh.triangles]
    skin = np.empty((0, 3, 3)) if skin is None else np.asarray(skin[0], float)[skin[1]]
    rim, inside = _rim(mesh)
    warnings, waiting, held, refused = [], {}, set(), {}

    def is_open(label, advice=''):
        return f'{label} is still open and keeps its stitches in Sansar. Simulate until it closes{advice}.'

    def blocked(label, advice):
        return (f'{label} keeps its stitches in Sansar. Too few points can be shared without folding the '
                f'cloth or crossing it or the body. {advice} or try a smaller particle distance.')

    for chain in chains:
        if chain.gap:
            label = _names(garment, mesh, chain.seam, (chain.a[0], chain.b[0]))
            if id(chain) in still_open:
                warnings.append(is_open(label))
            else:
                waiting[id(chain)] = chain, _seam_pairs(garment, mesh, binding, chain, inside), label
    dropped = set()
    while True:
        pairs = [p for _, row, _ in waiting.values() for p in row if p not in dropped]
        cloth, blamed = _join_seams(positions, triangles, skin, pairs)
        if blamed:
            dropped |= blamed
            continue
        loose = [key for key, (chain, _, _) in waiting.items() if _is_loose(mesh, binding, cloth.owner, chain)]
        if not loose:
            break
        for key in loose:
            warnings.append(blocked(waiting.pop(key)[2], 'Leave more room between the layers'))
    held.update(waiting)
    drape = positions[binding]
    for tack in tack_holds:
        if tack.b is None or tack.length:
            continue
        label = _names(garment, mesh, tack.id, (tack.a.vertices[0], tack.b.vertices[0]))
        if _tack_is_open(mesh, drape, tack):
            refused[tack.id] = is_open(label, ' or move its marks to where the layers meet')
            continue
        pairs = _tack_pairs(mesh, binding, drape, tack, rim)
        # Beside a seam every free point can be too close to it to share. The
        # seam then does the tack's work.
        if _join_tack(cloth, pairs, skin) or _seam_holds(mesh, binding, chains, tack):
            held.add(tack.id)
        elif not pairs:
            refused[tack.id] = (f'{label} keeps its stitches in Sansar. Its marks meet, but no points of the cloth do. '
                                'Try a smaller particle distance.')
        else:
            refused[tack.id] = blocked(label, 'Move its marks')
    kept = np.unique(cloth.owner)
    return np.searchsorted(kept, cloth.owner), cloth.points[kept], held, list(dict.fromkeys(warnings)), refused
