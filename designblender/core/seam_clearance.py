# SPDX-License-Identifier: Apache-2.0
"""Separate overlapping cloth at the start and end of sewing.

Two pieces placed edge to edge follow the same curve with different points, so
their triangles can overlap a little. Sewing closes the gap this leaves.
"""

import numpy as np

from . import checks
from .meshing import SeamChain
from .seam_gaps import SeamGaps

# How far a point may move, as a part of the shortest cloth edge beside it.
REACH = .1
TOUCH = 2e-7  # m, the tolerance for storing sewn points together
SETBACK = .0001  # working meters per side, half the solver's 0.2 mm sewing reserve
ROUNDING_LIMIT = 2e-6  # m, maximum travel to recover a gap lost in mesh storage
_MAX_FOLD_PAIRS = 64  # Bound the work even when whole panels overlap.


def shared_corners(positions, touching, locked=None):
    """Give touching points a common position, leaving held groups alone."""
    result = positions.copy()
    groups = checks._vertex_groups(len(positions), [touching])
    members = {}
    for v in np.unique(touching):
        members.setdefault(groups[v], []).append(v)
    for same in members.values():
        if locked is None or not locked[same].any():
            result[same] = positions[same].mean(axis=0)
    return result


def _ease_join(pos, joined, tris, edges, pairs, unit, draped):
    """Keep the sides of a tight fold apart without restarting all the sewing."""
    # On a fresh placement, leave separate flaps where the user put them.
    # On a stopped drape they may need to travel with the closing fold.
    moving = (pos != joined).any(axis=1)
    if not draped and not moving[tris[pairs]].any(axis=2).all():
        return
    group = checks._vertex_groups(len(pos), edges)
    return _ease(pos, joined, tris, group, pairs, unit)


def _fold_groups(seams, locked):
    group = checks._vertex_groups(len(locked), seams)
    fixed = np.zeros(len(locked), bool)
    fixed[group[locked]] = True
    return group, fixed


def ease_rounding(pos, tris, seams, pairs, locked, unit, stored):
    """Keep a clean fold on its side when Blender rounds the mesh."""
    if len(pairs) > _MAX_FOLD_PAIRS:
        return
    group, fixed = _fold_groups(seams, locked)

    def attempt(margin):
        points = _ease(pos, pos, tris, group, pairs, unit, fixed, margin=margin)
        if points is None or np.linalg.norm(points - pos, axis=1).max() > ROUNDING_LIMIT:
            return
        saved = stored(points)
        if (kept_sides(pos, saved, tris, pairs)
                and not checks._triangles_intersect(saved, tris, *pairs.T).any()):
            return points

    # Mesh precision depends on the local coordinates of each garment.
    # Start at the coplanar tolerance, then narrow the first clear interval.
    tolerance = 1e-11
    low, high = 0., tolerance
    while high <= ROUNDING_LIMIT:
        best = attempt(high)
        if best is not None:
            break
        low, high = high, high * 2
    else:
        return
    while high - low > tolerance:
        mid = (low + high) / 2
        trial = attempt(mid)
        if trial is None:
            low = mid
        else:
            high, best = mid, trial
    return best


def ease_fold(pos, tris, seams, pairs, locked, unit):
    """Open a small fold, keeping joined stitches together during local settling."""
    if len(pairs) > _MAX_FOLD_PAIRS:
        return
    group, fixed = _fold_groups(seams, locked)
    trial = _ease(pos, pos, tris, group, pairs, unit, fixed)
    if trial is None:
        return
    # Let one ring of cloth settle with the fold. Keep the next stitches
    # fixed so the correction cannot tug on another seam at a junction.
    free = np.zeros(len(pos), bool)
    free[group[tris[pairs]]] = True
    ring = tris[free[group[tris]].any(axis=1)]
    single = np.bincount(group, minlength=len(pos)) == 1
    free[ring[single[ring]]] = True
    return trial, (fixed | ~free)[group]


def _separation(u, v):
    """Find the best face normal or common perpendicular of two edges."""
    e, f = np.roll(u, -1, axis=0) - u, np.roll(v, -1, axis=0) - v
    axes = np.vstack([np.cross(e[0], e[1]), np.cross(f[0], f[1]), np.cross(e[:, None], f).reshape(-1, 3)])
    # Parallel edges have no axis. A zero vector would beat every
    # direction with a negative gap on a shallow crossing.
    lengths = np.linalg.norm(axes, axis=1)
    valid = lengths > 1e-20
    if not valid.any():
        return None, 0., 0.
    axes = axes[valid] / lengths[valid, None]
    axes = np.vstack([axes, -axes])
    distances = (u[:, None] - v).reshape(-1, 3) @ axes.T
    best = distances.min(axis=0).argmax()
    return axes[best], distances[:, best].min(), distances[:, best].max()


def kept_sides(before, after, tris, pairs):
    """Rounding can hide a gap. Keep those faces on their original sides."""
    for a, b in tris[pairs]:
        normal, gap, _ = _separation(before[a], before[b])
        if gap > 0 and (after[a] @ normal).min() <= (after[b] @ normal).max():
            return False
    return True


def _ease(pos, joined, tris, group, pairs, unit, fixed=None, *, margin=None):
    settling = fixed is not None
    if fixed is None:
        fixed = np.zeros(len(pos), bool)
    if margin is None:
        margin = SETBACK * unit
    target = joined.copy()
    for a, b in tris[pairs]:
        normal, low, high = _separation(pos[a], pos[b])
        # With no side even before rounding, don't guess from winding.
        if normal is None or (settling and max(abs(low), abs(high)) <= 1e-12 * unit):
            return
        for i in group[a]:
            for j in group[b]:
                if i == j:
                    continue
                missing = margin - (target[i] - target[j]) @ normal
                if missing > 0:
                    move = normal * (missing if fixed[i] or fixed[j] else missing / 2)
                    if not fixed[i]:
                        target[i] += move
                    if not fixed[j]:
                        target[j] -= move
    # Move partners equally, preserving the original stitch lengths. Keep
    # this one pass local and leave larger changes to ordinary sewing.
    shift = (target - joined)[group]
    amount = np.linalg.norm(shift, axis=1)[tris]
    sides = np.linalg.norm(pos[tris] - pos[np.roll(tris, 1, axis=1)], axis=2)
    if (np.maximum(amount, np.roll(amount, 1, axis=1)) <= .25 * sides).all():
        return pos + shift


def sewing_start(pos, rest, tris, seams, gaps, locked, unit, obstacles, *, limit, draped=False):
    """Return the clear start, or the crossing that prevents joining the edges.

    Ordinary sewing waits for contact to clear. A new run instead averages
    close edges up front, which can put a seam through a neighbouring fold.
    """
    edges = [pair for i, pair in enumerate(seams) if not len(gaps) or not gaps[i]]
    if not edges:
        return pos, None
    a, b = (np.concatenate(side) for side in zip(*edges))
    distance = np.linalg.norm(pos[a] - pos[b], axis=1)
    if not distance.any() or (distance > limit).any():
        return pos, None
    joined = shared_corners(pos, (a, b))
    if locked.any():
        # The solver restores frozen points after averaging each group.
        groups = checks._vertex_groups(len(pos), edges)
        joined[groups[locked]] = pos[locked]
        joined = joined[groups]
    surfaces = list(obstacles)

    def crossing(points):
        moving = (points != pos).any(axis=1)[tris].any(axis=1)
        cloth = checks.check_cloth_crossings(points, tris, moving=moving)
        if cloth.count:
            return cloth
        for p, t in surfaces:
            found = checks.check_surface_crossings(points, tris, p, t, moving=moving)
            if found.count:
                return found

    blocked = crossing(joined)
    if blocked is None:
        return pos, None
    # Leave crossings already in the starting mesh for the normal refusal.
    if checks.check_cloth_crossings(pos, tris, moving=~locked[tris].all(axis=1)).count:
        return pos, None
    if any(checks.check_surface_crossings(pos, tris, p, t).count for p, t in surfaces):
        return pos, None

    if blocked.kind == 'cloth_crossing':
        trial = _ease_join(pos, joined, tris, edges, blocked.detail['face_pairs'], unit, draped)
        if trial is not None and np.array_equal(trial[locked], pos[locked]):
            if crossing(trial) is None and crossing(joined + (trial - pos)) is None:
                return trial, None

    # Leave just one stitch open for normal sewing. Avoid junctions,
    # stitches to internal lines and points that have already joined.
    count = np.bincount(np.concatenate(seams, axis=1).ravel(), minlength=len(pos))
    free = (count == 1) & ~locked
    use = free[a] & free[b] & (distance > TOUCH * unit)
    a, b = a[use], b[use]
    # Prefer a half-edge. On fine draped cloth there may be too little
    # room. Leave at least a third of the triangle and check every face.
    for reach in ((.5, 2 / 3) if draped else (.5,)):
        for move, i, j, u, v in _openings(a, b, pos, rest, tris, limit, reach):
            trial = pos.copy()
            trial[i] += u * move
            trial[j] += v * move
            if crossing(trial) is None:
                return trial, None
    return pos, blocked


def _openings(a, b, pos, rest, tris, limit, reach):
    steps = _inward_steps(np.r_[a, b], pos, rest, tris, reach=reach)
    choices = []
    for i, j in zip(a, b):
        if i not in steps or j not in steps:
            continue
        u, v = steps[i], steps[j]
        left, right = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / left, v / right
        spread = np.linalg.norm(u - v)
        if spread == 0:
            continue
        # Only the component along u - v changes. Count the gap already
        # present across the fold, especially on narrow panels.
        delta = pos[i] - pos[j]
        width = np.dot(delta, (u - v) / spread)
        across = delta @ delta - width * width
        move = (np.sqrt((limit * 1.001)**2 - across) - width) / spread
        if move <= min(left, right):
            choices.append((move, i, j, u, v))
    return sorted(choices)


def separate(positions, rest, triangles, seams, *, gaps=(), unit=1., locked=None, obstacles=()):
    """Open small overlaps and touching corners of partly open seams.

    Points move along their own cloth. Other crossings stay for the solver
    to refuse. Without anything to open this returns `positions` itself.
    `gaps` gives the designed clearance of each seam, if known.
    `unit` is the number of scene meters in one working meter.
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
        back = _inward_steps([v for v in points if not locked[v]], start, rest, tris)
        if not back:
            return
        if touching is not None:
            # Only move points whose incident faces we can check below.
            fixed = [v for v in points if v not in back]
            start[fixed] = pos[fixed]
        if surfaces is None:
            surfaces = list(obstacles)
        result = _draw_back(back, start, tris, surfaces, touching, together, SETBACK * unit)
        if result is not None:
            pos = result
        return result is not None

    # Opening a junction can itself clear an overlap from rounding.
    retry = []
    for a, b, continuous in _junctions(pos, seams, gaps, locked, checks.MAX_SEAM_GAP * unit):
        if draw(np.unique([a, b]), (a, b), together=continuous) is False:
            retry.append((a, b, continuous))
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
        # An overlap beside a touching stitch can block the first attempt.
        if pos is not before:
            for a, b, continuous in retry:
                keep = np.linalg.norm(pos[a] - pos[b], axis=1) <= TOUCH
                if keep.any():
                    draw(np.unique([a[keep], b[keep]]), (a[keep], b[keep]), together=continuous)
    return positions if pos is initial else pos


def _junctions(pos, seams, gaps, locked, max_gap):
    """Touching pairs that still have to move to meet another panel.

    Until the seam closes these are distinct corners. At zero distance
    contact cannot separate their faces and holds both triangles still.
    """
    # Stitches to an internal line keep their gap, even on a sewn patch.
    chains = [SeamChain(str(i), a, b) for i, (a, b) in enumerate(seams)
              if len(a) and (not len(gaps) or not gaps[i])]
    if not chains:
        return
    groups = checks._vertex_groups(len(pos), chains)
    junction = np.bincount(groups, minlength=len(pos)) > 2
    if not junction.any():
        return

    # Include indirect joins. Check the whole seam for an opening: the
    # third corner can be close even with the far end still wide apart.
    a, b = SeamGaps(chains).pairs.T
    distance = np.linalg.norm(pos[a] - pos[b], axis=1)
    wide = groups[a[distance > max_gap]]
    movable = (distance <= TOUCH) & ~(locked[a] & locked[b])
    a, b = a[movable], b[movable]
    contact = np.zeros(len(pos), bool)
    contact[groups[a]] = True
    if not (junction & contact).any():
        return

    # Link touching stitches along an edge. Two sections that share a
    # touching stitch belong to the same run, whichever side comes first.
    along, continuous = [], []
    opened = wide[contact[wide]].tolist()
    for chain in chains:
        labels = groups[chain.a]
        own = labels[contact[labels]]
        if not len(own):
            continue
        along.append((own[:-1], own[1:]))
        # Count only this seam's own stitches here. An open seam attached
        # to the far end of a folded collar need not disturb the fold.
        length = np.linalg.norm(pos[chain.a] - pos[chain.b], axis=1)
        if (length > max_gap).any():
            opened.append(own[0])
        touching = length <= TOUCH
        if (touching[:-1] & touching[1:]).any():
            continuous.append(own[0])
    runs = checks._vertex_groups(len(pos), along)
    active = np.intersect1d(runs[opened], runs[junction & contact])
    labels = runs[groups[a]]
    # Keep the order independent of the seam order and the labels.
    continuous = set(runs[continuous])
    for run in sorted(active, key=lambda r: a[labels == r].min()):
        own = labels == run
        yield a[own], b[own], run in continuous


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


def _inward_steps(points, pos, rest, tris, reach=REACH):
    """Collect each point's triangles in one pass over the mesh."""
    around = {v: [] for v in points}
    if not around:
        return {}
    selected = np.zeros(len(pos), bool)
    selected[list(around)] = True
    for face, corner in zip(*np.nonzero(selected[tris])):
        around[tris[face, corner]].append(np.roll(tris[face], -corner))
    return {v: step for v, faces in around.items() if (step := _inward(v, pos, rest, faces, reach)) is not None}


def _inward(vertex, pos, rest, around, reach):
    """The longest allowed step from the cloth's edge, along one of its triangles."""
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
                return step * min(reach * shortest / length, max(.5, reach) / weights.sum())
    return None


def _draw_back(back, pos, tris, obstacles, touching, together, setback):
    """Move the points that have to move until their triangles are clear, or return None.

    Preserve an aligned edge with the smallest clear move. At isolated
    corners leave room for the sewing reserve on both sides.
    """
    ids = np.array(list(back))
    steps = np.array(list(back.values()))
    amounts = 2. ** np.arange(-10, 1)
    if touching is not None and not together:
        for step in steps:
            step *= min(1., setback / np.linalg.norm(step))
        amounts = amounts[::-1]
    incident = np.zeros(len(pos), bool)
    incident[ids] = True
    faces = incident[tris].any(axis=1)
    far = pos.copy()
    far[ids] += steps
    low = np.minimum(pos[tris], far[tris]).min(axis=1) - 1e-6
    high = np.maximum(pos[tris], far[tris]).max(axis=1) + 1e-6
    a, b = checks._box_pairs(low, high, moving=faces)

    def move(amount, used):
        result = pos.copy()
        offsets = amount * steps[used]
        if touching is not None and together:
            offsets *= np.minimum(1., setback / np.linalg.norm(offsets, axis=1, keepdims=True))
        result[ids[used]] += offsets
        return result

    def clear(result):
        # The saved mesh holds single precision, which can close a narrow gap.
        for p in (result, result.astype(np.float32).astype(float)):
            if touching is not None:
                u, v = touching
                if (np.linalg.norm(p[u] - p[v], axis=1) <= TOUCH).any():
                    return False
            if checks._triangles_intersect(p, tris, a, b).any():
                return False
        return True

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
