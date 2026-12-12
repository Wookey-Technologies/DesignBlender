# SPDX-License-Identifier: Apache-2.0
"""Draw cloth back from its seams where sewn neighbours overlap at the start.

Two pieces placed edge to edge follow the same curve with different points, so
their triangles can overlap a little. Sewing closes the gap this leaves.
"""

import numpy as np

from . import checks

# How far a point may move, as a part of the shortest cloth edge beside it.
REACH = .1


def separate(positions, rest, triangles, seams, *, locked=None, obstacles=()):
    """Return the positions with small overlaps beside seams opened.

    Only points on a seam between two crossing triangles move, along their own
    cloth. Other crossings stay for the solver to refuse. Without anything to
    open this returns `positions` itself. `obstacles` holds (points, triangles)
    of the body and other cloth; it is only read if something crosses.
    """
    pos, rest, tris = np.asarray(positions, float), np.asarray(rest, float), np.asarray(triangles, int)
    locked = np.zeros(len(pos), bool) if locked is None else np.asarray(locked, bool)
    moving = ~locked[tris].all(axis=1)
    pairs = checks._crossing_pairs(pos, tris, moving=moving)
    if not len(pairs):
        return positions
    sewn = [set() for _ in pos]
    for index, (a, b) in enumerate(seams):
        for vertex in np.r_[a, b].tolist():
            sewn[vertex].add(index)
    obstacles = list(obstacles)

    def open_groups(current, groups, *, together=False):
        failed = []
        for group in groups:
            points = _seam_points(group, tris, sewn)
            back = {v: step for v in points if not locked[v]
                    and (step := _inward(v, current, rest, tris)) is not None}
            if not back:
                continue
            result = _draw_back(back, current, tris, moving, obstacles, together)
            if result is None:
                failed.append(group)
            else:
                current = result
        return current, failed

    opened, failed = open_groups(pos, _groups(pairs, tris))
    if failed:
        # Rounding can make the next stitch cross too. A later opening
        # can clear that stitch while the original crossing remains.
        rounded = checks._crossing_pairs(opened.astype(np.float32).astype(float), tris, moving=moving)
        if len(rounded) or opened is not pos:
            groups = _groups(np.concatenate(failed), tris, rounded)
            opened, _ = open_groups(opened, groups, together=True)
    return positions if opened is pos else opened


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


def _draw_back(back, pos, tris, moving, obstacles, together):
    """Move the points that have to move until their triangles are clear, or return None.

    The step doubles from a thousandth of the allowed reach, so it stays small.
    """
    ids = np.array(list(back))
    steps = np.array(list(back.values()))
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
        # The saved mesh holds single precision, which can close a narrow gap.
        return not any(checks._triangles_intersect(p, tris, a, b).any()
                       for p in (result, result.astype(np.float32).astype(float)))

    used = np.ones(len(ids), bool)
    amount = next((x for x in 2. ** np.arange(-10, 1) if clear(move(x, used))), None)
    if amount is None:
        return None
    # On a retry keep both sides of the overlap open along the whole
    # group. Pulling back alternating points can kink a tight fold.
    if not together:
        for i in range(len(ids)):
            used[i] = False
            used[i] = not clear(move(amount, used))
    result = move(amount, used)
    if any(checks.check_surface_crossings(result, tris[faces], points, surface).count
           for points, surface in obstacles):
        return None
    return result
