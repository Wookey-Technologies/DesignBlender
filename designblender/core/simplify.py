# SPDX-License-Identifier: Apache-2.0
"""Fewer triangles for a surface laid out in flat charts, such as sewn cloth.

Each step slides one vertex onto a neighbor, so every vertex that is left is
an original one. Bone weights and flat coordinates carry over exactly, seams
stay closed, and open edges keep their line.
"""

from dataclasses import dataclass

import numpy as np

SIDES = np.array(((0, 1), (1, 2), (2, 0)))
_FLATTEST = .02  # smallest height to length ratio of a new triangle


@dataclass
class Surface:
    """Triangle corners that share a vertex and a chart position share an index."""
    triangles: np.ndarray  # (m, 3) corners
    vertex: np.ndarray  # corner -> vertex
    flat: np.ndarray  # corner -> chart position in meters
    points: np.ndarray  # vertex -> position, then other values to preserve, all in meters
    price: np.ndarray  # final triangles made from each triangle
    rim: np.ndarray  # final triangles made along each open side of a triangle
    care: np.ndarray  # how much an error on each triangle matters

    def count(self):
        _, _, uses, side = edges(self.vertex[self.triangles])
        return int(self.price.sum() + self.rim[side[uses == 1] // 3].sum())


def corners(vertices, charts, flat):
    """Index the distinct corners. Return each input's corner and each corner's first input."""
    step = max(float(np.ptp(flat, axis=0).max()), 1e-30) * 1e-6
    key = np.column_stack((vertices, charts, np.rint(flat / step))).astype(np.int64)
    _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return index.ravel(), first


def edges(triangles):
    """Vertex pairs, the edge of each triangle side, uses, and each edge's first side."""
    sides = np.sort(triangles[:, SIDES].reshape(-1, 2), axis=1)
    keys = sides[:, 0].astype(np.int64) * (int(sides.max(initial=0)) + 1) + sides[:, 1]
    _, first, index, uses = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    return sides[first], index.ravel(), uses, first


def _quadrics(origin, axes, weight):
    """Weighted squared distance to the line or plane through origin along the unit axes."""
    n = origin.shape[1]
    a = np.broadcast_to(np.eye(n), (len(origin), n, n)).copy()
    b, c = -origin, (origin**2).sum(axis=1)
    for axis in axes:
        along = (origin * axis).sum(axis=1)
        a -= axis[:, :, None] * axis[:, None]
        b = b + along[:, None] * axis
        c = c - along**2
    return np.concatenate((a.reshape(-1, n * n), b, c[:, None]), axis=1) * weight[:, None]


def _measure(quadric, points):
    n = points.shape[1]
    a, b, c = quadric[:, :n*n].reshape(-1, n, n), quadric[:, n*n:-1], quadric[:, -1]
    return np.maximum(0, np.einsum('ij,ijk,ik->i', points, a, points) + 2 * (b * points).sum(axis=1) + c)


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=1)
    return vectors / np.maximum(length, 1e-30)[:, None], length


def _gather(count, owner, value):
    """Sum rows by owner."""
    result = np.zeros((count, value.shape[1]))
    order = np.argsort(owner, kind='stable')
    starts = np.flatnonzero(np.r_[True, np.diff(owner[order]) != 0]) if len(order) else []
    if len(order):
        result[owner[order][starts]] = np.add.reduceat(value[order], starts, axis=0)
    return result


class _Table:
    """The items belonging to each owner, looked up for many owners at once."""

    def __init__(self, count, owner, item):
        order = np.argsort(owner, kind='stable')
        self.item = item[order]
        self.size = np.bincount(owner, minlength=count)
        self.start = np.cumsum(self.size) - self.size

    def expand(self, owners):
        size = self.size[owners]
        row = np.repeat(np.arange(len(owners)), size)
        at = np.arange(len(row)) - np.repeat(np.cumsum(size) - size, size)
        return row, self.item[self.start[owners][row] + at]


def cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def levels(surface, targets, tolerance=np.inf, *, locked=None, rigid=False):
    """Reduce to each target in turn, as a generator of progress from 0 to 1.

    Returns one Surface per target. Tolerance limits how far a step may move
    the surface, in meters. A level keeps more triangles than asked
    when no more can go without breaking a seam, an open edge or a chart.
    Locked vertices stay in place, for example where cloth touches a body.
    Rigid parts can move a curved UV outline but must keep the chart splits.
    """
    vertex, flat = surface.vertex, surface.flat
    center = surface.points[:, :3].mean(axis=0)
    points = surface.points.copy()
    points[:, :3] -= center
    n, w = points.shape[1], len(vertex)
    tris, price, rim, care = (x.copy() for x in (surface.triangles, surface.price, surface.rim, surface.care))
    total = surface.count()
    first_total, result = total, []

    # How far the surface has moved from the original, as sums over its triangles and edges.
    p = points[vertex[tris]]
    side, _ = _unit(p[:, 1] - p[:, 0])
    other = p[:, 2] - p[:, 0]
    other, height = _unit(other - (other * side).sum(axis=1)[:, None] * side)
    area = np.linalg.norm(np.cross(p[:, 1, :3] - p[:, 0, :3], p[:, 2, :3] - p[:, 0, :3]), axis=1) / 2
    planes = _quadrics(p[:, 0], (side, other), area * care / 3)
    shape = _gather(len(points), vertex[tris].ravel(), np.repeat(planes, 3, axis=0))
    pairs, edge, uses, where = edges(vertex[tris])
    feature = _feature(tris, edge, uses, where)
    ends, worth = tris[:, SIDES].reshape(-1, 2)[feature[edge]], np.repeat(care, 3)[feature[edge]]
    line, length = _unit(points[vertex[ends[:, 1]]] - points[vertex[ends[:, 0]]])
    open_side = uses[edge][feature[edge]] == 1
    lines = _quadrics(points[vertex[ends[:, 0]]], (line,), length**2 * worth * np.where(open_side, 2., .25))
    shape += _gather(len(points), vertex[ends].ravel(), np.repeat(lines, 2, axis=0))
    line, length = _unit(flat[ends[:, 1]] - flat[ends[:, 0]])
    lines = _quadrics(flat[ends[:, 0]], (line,), length**2 * worth)
    outline = _gather(w, ends.ravel(), np.repeat(lines, 2, axis=0))

    share = .25  # part of the possible steps to look at, from the least harmful
    for target in targets:
        while total > target:
            step = _step(tris, vertex, flat, points, shape, outline, price, rim, share, total - target,
                         tolerance, locked, rigid)
            if step is None:
                if share == 1:
                    break
                share = 1
                continue
            source, goal, from_corner, to_corner = step
            moved = np.arange(w)
            moved[from_corner] = to_corner
            shape[goal] += shape[source]
            np.add.at(outline, to_corner, outline[from_corner])
            tris = moved[tris]
            v = vertex[tris]
            keep = (v[:, 0] != v[:, 1]) & (v[:, 1] != v[:, 2]) & (v[:, 2] != v[:, 0])
            tris, price, rim, care = (x[keep] for x in (tris, price, rim, care))
            total = Surface(tris, vertex, flat, points, price, rim, care).count()
            share = max(.25, share * .5)
            yield min(1, np.log(first_total / total) / max(np.log(first_total / max(targets[-1], 1)), 1e-9))
        result.append(Surface(tris.copy(), vertex, flat, surface.points, *(x.copy() for x in (price, rim, care))))
    return result


def _feature(tris, edge, uses, where):
    """Edges that are open or lie between charts."""
    sides = tris[:, SIDES].reshape(-1, 2)
    low = np.sort(sides, axis=1)
    differs = (low != low[where][edge]).any(axis=1)
    return (np.bincount(edge, differs, minlength=len(uses)) > 0) | (uses != 2)


def _step(tris, vertex, flat, points, shape, outline, price, rim, share, wanted, tolerance, locked, rigid):
    v = vertex[tris]
    pairs, edge, uses, where = edges(v)
    feature = _feature(tris, edge, uses, where)
    count = len(points)
    lines = np.bincount(pairs[feature].ravel(), minlength=count)
    crowded = np.zeros(count, bool)
    crowded[pairs[uses > 2].ravel()] = True

    # Every edge can close in two directions. Its sides say which corners meet.
    sides = tris[:, SIDES].reshape(-1, 2)
    source = np.r_[pairs[:, 0], pairs[:, 1]]
    goal = np.r_[pairs[:, 1], pairs[:, 0]]
    number = np.tile(np.arange(len(pairs)), 2)
    allowed = (lines[source] == 0) | (lines[source] == 2) & feature[number]
    if rigid:
        # A UV sphere can split at the pole alone. Slide a continuous
        # ring vertex along an unsplit edge, leaving each pole UV intact.
        single = np.bincount(vertex, minlength=count) == 1
        allowed |= (lines[source] == 1) & single[source] & ~feature[number]
    allowed &= ~crowded[source]
    if locked is not None:
        allowed &= ~locked[source]
    source, goal, number = source[allowed], goal[allowed], number[allowed]
    if not len(source):
        return None
    by_edge = _Table(len(pairs), edge, np.arange(len(edge)))
    row, at = by_edge.expand(number)
    forward = vertex[sides[at, 0]] == source[row]
    from_corner = np.where(forward, sides[at, 0], sides[at, 1])
    to_corner = np.where(forward, sides[at, 1], sides[at, 0])
    both, n = shape[source] + shape[goal], points.shape[1]
    cost = _measure(both, points[goal])
    if np.isfinite(tolerance):  # a plane's quadric has trace n - 2 times its weight
        near = cost * (n - 2) <= tolerance**2 * both[:, :n*n:n+1].sum(axis=1)
        new = np.cumsum(near) - 1
        mine = near[row]
        source, goal, number, cost = source[near], goal[near], number[near], cost[near]
        row, from_corner, to_corner = new[row[mine]], from_corner[mine], to_corner[mine]
        if not len(source):
            return None
    border_error = _measure(outline[from_corner], flat[to_corner])
    cost += np.bincount(row, border_error, minlength=len(source))
    if rigid:
        chosen = np.arange(len(source))
    else:
        # A small budget must not pull a hem corner across the pattern.
        limit = (np.ptp(flat, axis=0).max() * .001)**2
        weight = outline[from_corner, 0] + outline[from_corner, 3]
        border_ok = np.bincount(row, border_error > limit * weight + 1e-25, minlength=len(source)) == 0
        chosen = np.flatnonzero(border_ok)
    chosen = chosen[np.argsort(cost[chosen], kind='stable')[:max(64, int(np.ceil(len(cost) * share)))]]
    # The two ends may share only the neighbors across the closing triangles.
    around = _Table(count, np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])
    keys = pairs[:, 0].astype(np.int64) * count + pairs[:, 1]
    r, near = around.expand(source[chosen])
    far = goal[chosen][r]
    key = np.minimum(near, far).astype(np.int64) * count + np.maximum(near, far)
    at = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
    common = np.bincount(r, keys[at] == key, minlength=len(chosen))
    chosen = chosen[common == uses[number[chosen]]]
    if not len(chosen):
        return None

    # Two corner moves at most: one, or one on each side of a seam.
    place = np.full(len(source), -1)
    place[chosen] = np.arange(len(chosen))
    mine = place[row] >= 0
    r, a, b = place[row][mine], from_corner[mine], to_corner[mine]
    first, last = np.full((2, len(chosen)), -1), np.full((2, len(chosen)), -1)
    first[:, r[::-1]] = a[::-1], b[::-1]
    last[:, r] = a, b

    by_vertex = _Table(count, v.ravel(), np.repeat(np.arange(len(tris)), 3))
    r, t = by_vertex.expand(source[chosen])
    stays = (v[t] != goal[chosen][r][:, None]).all(axis=1)
    surviving = np.bincount(r, stays, minlength=len(chosen)) > 0
    if rigid:
        # Never join two chart corners, or send one corner to two targets.
        surviving &= (first[0] == last[0]) == (first[1] == last[1])
    r, t = r[stays], t[stays]
    old = tris[t]
    new = np.where(old == first[0][r][:, None], first[1][r][:, None],
                   np.where(old == last[0][r][:, None], last[1][r][:, None], old))
    bad = (vertex[new] == source[chosen][r][:, None]).any(axis=1)  # a corner without a partner
    p, q = points[vertex[old], :3], points[vertex[new], :3]
    before = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    after = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    size = np.linalg.norm(after, axis=1)
    bad |= (before * after).sum(axis=1) <= .3 * np.linalg.norm(before, axis=1) * size
    bad |= size < _FLATTEST * ((np.roll(q, -1, axis=1) - q)**2).sum(axis=2).max(axis=1)
    p, q = flat[old], flat[new]
    before, after = (cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) for x in (p, q))
    longest = ((np.roll(q, -1, axis=1) - q)**2).sum(axis=2).max(axis=1)
    if rigid:
        # UV strips can be thin. Never flatten or flip a mapped face.
        bad |= (before != 0) & (after * np.sign(before) <= np.finfo(np.float32).eps * longest)
    else:
        bad |= after * np.sign(before) < _FLATTEST * longest
    valid = chosen[(np.bincount(r, bad, minlength=len(chosen)) == 0) & surviving]
    if not len(valid):
        return None
    _, best = np.unique(source[valid], return_index=True)  # valid is sorted by cost
    chosen = valid[np.sort(best)]

    # Steps made together must not touch the same neighborhood.
    taken, accepted, left = np.zeros(count, bool), [], chosen
    for _ in range(5):
        r, near = around.expand(source[left])
        r, near = np.r_[np.arange(len(left)), r], np.r_[source[left], near]
        least = np.full(count, len(left))
        np.minimum.at(least, near, r)
        clear = np.bincount(r, least[near] < r, minlength=len(left)) == 0
        accepted.append(left[clear])
        taken[near[clear[r]]] = True
        left = left[np.bincount(r, taken[near], minlength=len(left)) == 0]
        if not len(left):
            break
    chosen = np.concatenate(accepted)
    chosen = chosen[np.argsort(cost[chosen], kind='stable')]
    closing = by_edge.expand(number[chosen])
    saved = np.bincount(closing[0], price[closing[1] // 3], minlength=len(chosen)).astype(float)
    open_side = uses[number[chosen]] == 1
    saved[open_side] += rim[where[number[chosen]][open_side] // 3]
    chosen = chosen[:np.searchsorted(np.cumsum(saved), wanted) + 1]
    place[:] = -1
    place[chosen] = 0
    mine = place[row] >= 0
    moves = np.unique(np.column_stack((from_corner[mine], to_corner[mine])), axis=0)
    return source[chosen], goal[chosen], moves[:, 0], moves[:, 1]
