# SPDX-License-Identifier: Apache-2.0
"""Draw cloth back where sewn neighbours touch or overlap at the start.

Two pieces placed edge to edge follow the same curve with different points, so
their triangles can overlap a little. Sewing closes the gap this leaves.
"""

from itertools import combinations

import numpy as np

from . import checks

# How far a point may move, as a part of the shortest cloth edge beside it.
REACH = .1
TOUCH = 2e-7  # m, the tolerance for storing sewn points together
SETBACK = .0001  # m per side, half the solver's 0.2 mm sewing reserve


def shared_corners(positions, touching, locked=None):
    """Give touching points a common position, leaving held groups alone."""
    result = positions.copy()
    groups = checks._vertex_groups(len(positions), [touching])
    for group in np.unique(groups[touching[0]]):
        same = groups == group
        if locked is None or not locked[same].any():
            result[same] = positions[same].mean(axis=0)
    return result


def separate(positions, rest, triangles, seams, *, locked=None, obstacles=()):
    """Open small overlaps and touching corners of partly open seams.

    Points move along their own cloth. Other crossings stay for the solver
    to refuse. Without anything to open this returns `positions` itself.
    `obstacles` holds (points, triangles) of the body and other cloth.
    """
    pos, rest, tris = np.asarray(positions, float), np.asarray(rest, float), np.asarray(triangles, int)
    locked = np.zeros(len(pos), bool) if locked is None else np.asarray(locked, bool)
    moving = ~locked[tris].all(axis=1)
    initial = pos
    surfaces = None

    def draw(points, touching=None, *, together=False):
        nonlocal pos, surfaces
        # Measure from the same corner on both sides, even after rounding.
        start = pos if touching is None else shared_corners(pos, touching, locked)
        back = {v: step for v in points if not locked[v] and (step := _inward(v, start, rest, tris)) is not None}
        if not back:
            return
        if touching is not None:
            # Only move points whose incident faces we can check below.
            fixed = [v for v in points if v not in back]
            start[fixed] = pos[fixed]
        if surfaces is None:
            surfaces = list(obstacles)
        result = _draw_back(back, start, tris, moving, surfaces, touching, together)
        if result is not None:
            pos = result
        return result is not None

    # Opening a junction can itself clear an overlap from rounding.
    for a, b in _junctions(pos, seams, locked):
        draw(np.unique([a, b]), (a, b))
    pairs = checks._crossing_pairs(pos, tris, moving=moving)
    if len(pairs):
        sewn = [set() for _ in pos]
        for index, (a, b) in enumerate(seams):
            for vertex in np.r_[a, b].tolist():
                sewn[vertex].add(index)
        before = pos
        failed = []
        for group in _groups(pairs, tris):
            if draw(_seam_points(group, tris, sewn)) is False:
                failed.append(group)
        if failed:
            # Rounding can make the next stitch cross too. A later opening
            # can clear that stitch while the original crossing remains.
            rounded = checks._crossing_pairs(pos.astype(np.float32).astype(float), tris, moving=moving)
            if len(rounded) or pos is not before:
                for group in _groups(np.concatenate(failed), tris, rounded):
                    draw(_seam_points(group, tris, sewn), together=True)
    return positions if pos is initial else pos


def _junctions(pos, seams, locked):
    """Touching pairs that still have to move to meet another panel.

    Until the seam closes these are distinct corners. At zero distance
    contact cannot separate their faces and holds both triangles still.
    """
    if not seams:
        return
    groups = checks._vertex_groups(len(pos), seams)
    members = {}
    for v in np.unique(np.concatenate([side for seam in seams for side in seam])):
        members.setdefault(groups[v], []).append(v)
    if not any(len(own) > 2 for own in members.values()):
        return
    # Two corners can touch even if both are sewn only to a third.
    a, b = np.array([pair for own in members.values() for pair in combinations(own, 2)]).T
    distance = np.linalg.norm(pos[a] - pos[b], axis=1)
    # A folded seam can already be closed with room for the cloth between
    # its layers. Leave such joins as placed, using Check Garment's limit.
    open_groups = groups[a[distance > checks.MAX_SEAM_GAP]]
    movable = (distance <= TOUCH) & ~(locked[a] & locked[b])
    a, b = a[movable], b[movable]
    opened = np.intersect1d(groups[a], open_groups)
    if not len(opened):
        return
    # Free touching stitches along the same seam too. The next stitch
    # can otherwise keep both triangles at the corner fixed.
    along = [(s[:-1], s[1:]) for s, _ in seams if np.isin(groups[s], opened).any()]
    runs = checks._vertex_groups(len(pos), [*seams, *along])
    # Use corner order. The group labels depend on the order of the seams.
    labels = runs[a]
    for run in dict.fromkeys(labels[np.isin(labels, runs[opened])]):
        own = labels == run
        yield a[own], b[own]


def _groups(pairs, tris, rounded=None):
    """Crossing pairs that share points, which have to be opened together."""
    count = len(pairs)
    if rounded is not None:
        pairs = np.concatenate((pairs, rounded))
    points = tris[pairs].reshape(-1, 6)
    labels = checks._vertex_groups(tris.max() + 1, [(np.repeat(points[:, 0], 5), points[:, 1:].ravel())])
    labels = labels[points[:, 0]]
    return [pairs[labels == label] for label in np.unique(labels[:count])]


def _seam_points(pairs, tris, sewn):
    """Points on the seams between the crossing triangles; none if a pair has no seam in common."""
    found = set()
    for pair in pairs:
        a, b = (set().union(*(sewn[v] for v in tris[face])) for face in pair)
        if not a & b:
            return []
        found.update(v for v in tris[pair].ravel().tolist() if sewn[v] & a & b)
    return sorted(found)


def _inward(vertex, pos, rest, tris):
    """The longest allowed step from the cloth's edge, along one of its triangles."""
    around = [np.roll(face, -int(np.flatnonzero(face == vertex)[0])) for face in tris[(tris == vertex).any(axis=1)]]
    after, before = {f[1] for f in around}, {f[2] for f in around}
    direction = np.zeros(2)
    for ends in [(vertex, v) for v in after - before] + [(v, vertex) for v in before - after]:
        x, y = rest[ends[1]] - rest[ends[0]]
        direction += np.array([-y, x]) / max(np.hypot(x, y), 1e-12)
    if np.linalg.norm(direction) < 1e-9:
        return None
    for _, b, c in around:
        flat = np.column_stack([rest[b] - rest[vertex], rest[c] - rest[vertex]])
        if abs(np.linalg.det(flat)) < 1e-20:
            continue
        weights = np.linalg.solve(flat, direction)
        if weights.min() >= -1e-9 and weights.sum() > 0:
            step = weights @ (pos[[b, c]] - pos[vertex])
            length = np.linalg.norm(step)
            if length > 0:
                shortest = min(np.linalg.norm(pos[f[k]] - pos[vertex]) for f in around for k in (1, 2))
                # Stay inside this face, including on very thin triangles.
                return step * min(REACH * shortest / length, .5 / weights.sum())
    return None


def _draw_back(back, pos, tris, moving, obstacles, touching, together):
    """Move the points that have to move until their triangles are clear, or return None.

    For a crossing, find the smallest move that clears it. At a touching
    junction aim for the sewing reserve, moving both sides together.
    """
    ids = np.array(list(back))
    steps = np.array(list(back.values()))
    amounts = 2. ** np.arange(-10, 1)
    if touching is not None:
        for step in steps:
            step *= min(1., SETBACK / np.linalg.norm(step))
        amounts = amounts[::-1]
    faces = np.flatnonzero(np.isin(tris, ids).any(axis=1))
    far = pos.copy()
    far[ids] += steps
    low = np.minimum(pos[tris], far[tris]).min(axis=1) - 1e-6
    high = np.maximum(pos[tris], far[tris]).max(axis=1) + 1e-6
    near = [(face, other) for face in faces
            for other in np.flatnonzero(((low <= high[face]) & (high >= low[face])).all(axis=1) & (moving | moving[face]))
            if other != face]
    a, b = np.unique(np.sort(near, axis=1), axis=0).T if near else np.empty((2, 0), int)

    def move(amount, used):
        result = pos.copy()
        result[ids[used]] += amount * steps[used]
        return result

    def clear(result):
        if touching is not None:
            u, v = touching
            if (np.linalg.norm(result[u] - result[v], axis=1) <= TOUCH).any():
                return False
        # The saved mesh holds single precision, which can close a narrow gap.
        return not any(checks._triangles_intersect(p, tris, a, b).any()
                       for p in (result, result.astype(np.float32).astype(float)))

    used = np.ones(len(ids), bool)
    amount = next((x for x in amounts if clear(move(x, used))), None)
    if amount is None:
        return None
    # On a retry keep both sides of the overlap open along the whole
    # group. Pulling back alternating points can kink a tight fold.
    if touching is None and not together:
        for i in range(len(ids)):
            used[i] = False
            used[i] = not clear(move(amount, used))
    result = move(amount, used)
    if any(checks.check_surface_crossings(result, tris[faces], points, surface).count
           for points, surface in obstacles):
        return None
    return result
