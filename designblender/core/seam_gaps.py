# SPDX-License-Identifier: Apache-2.0
"""Measure the points that sewing joins, including joins of several layers."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import cloth_scale

MAX_SEAM_GAP = .002  # working meters, also used by checks and export
TOGETHER = 2e-7  # m, points stored in one place; also used by the solver for the ends of a cuff's line
CLOSED_MESSAGE = "All seams are closed"


@dataclass
class Gaps:
    maxima: np.ndarray
    means: np.ndarray
    distances: np.ndarray
    open: np.ndarray
    widest: float


@dataclass
class _SurfaceRun:
    indices: np.ndarray
    faces: np.ndarray
    side: float
    default_side: float
    ends: np.ndarray = None  # the first and last points on both sides, where ordinary seams join them

    def normal(self, positions, delta):
        faces = self.faces
        if self.ends is not None:
            first, last = positions[self.ends]
            if np.linalg.norm(first-last, axis=1).max() <= TOGETHER:
                # Around a sewn cuff both ends are one stitch. The solver
                # holds it over the first edge, so measure it there too.
                faces = np.concatenate((faces[:-1], faces[:1]))
        p = positions[faces]
        normals = np.cross(p[:, :, 1]-p[:, :, 0], p[:, :, 2]-p[:, :, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-30)
        normal = normals.sum(axis=1)
        length = np.linalg.norm(normal, axis=1)
        normal[length < 1e-8] = normals[length < 1e-8, 0]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        if not self.side:
            side = np.sum(delta*normal)
            self.side = np.sign(side) if abs(side) > 1e-8 else self.default_side
        return normal*self.side


def _surface_frames(chains, triangles, layers):
    faces, shared = {}, {}
    if any(c.gap for c in chains):
        for tri in triangles:
            for a, b in zip(tri, np.roll(tri, -1)):
                faces.setdefault(tuple(sorted((a, b))), []).append(tri)
    for chain in chains:
        if not chain.gap or not faces:
            yield None
            continue
        incident = [[faces.get(tuple(sorted((a, b))), []) for a, b in zip(side, side[1:])]
                    for side in (chain.a, chain.b)]
        interior = [any(len(f) == 2 for f in row) for row in incident]
        base = 1 if interior[1] else 0
        side = float(np.sign(layers[chain.a[0]]-layers[chain.b[0]])) if len(layers) else 0
        if all(interior) and side:
            base = int(side > 0)
        for a, b, row in zip((chain.a, chain.b)[base], (chain.a, chain.b)[base][1:], incident[base]):
            if row:
                frame = [row[0], row[-1]]
                shared.setdefault(int(a), frame)
                shared.setdefault(int(b), frame)
        vertices = (chain.a, chain.b)[base]
        if not all(int(v) in shared for v in vertices):
            yield None
            continue
        yield np.array([shared[int(v)] for v in vertices]), side, 1 if base else -1


class SeamGaps:
    """Compile sewn runs once; measure only their vertices on each update.

    All vertices in a sewing group must meet. In a three-layer join, checking
    only adjacent layers could hide a gap between the two outside layers.
    Attribute such gaps to each seam joining that group.
    Surface joins use the supporting triangles and vertex layers to measure
    sideways slip as well as clearance, keeping their starting side.
    """

    def __init__(self, chains, triangles=(), layers=()):
        chains = [c for c in chains if len(c.a)]
        self.seams = list(dict.fromkeys(c.seam for c in chains if len(c.a)))
        indices = {sid: i for i, sid in enumerate(self.seams)}
        parent, links, direct, surface = {}, [], {}, []

        def find(v):
            parent.setdefault(v, v)
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        for chain, frame in zip(chains, _surface_frames(chains, triangles, layers)):
            if chain.gap:
                surface.append((chain, frame))
                continue
            for a, b in zip(chain.a.tolist(), chain.b.tolist()):
                ra, rb = find(a), find(b)
                parent[rb] = ra
                links.append((a, b, indices[chain.seam]))
                pair = tuple(sorted((a, b)))
                direct[pair] = min(direct.get(pair, indices[chain.seam]), indices[chain.seam])
        groups, owners = {}, {}
        for v in parent:
            groups.setdefault(find(v), []).append(v)
        for a, _, seam in links:
            owners.setdefault(find(a), set()).add(seam)
        pairs, memberships, drawing = [], [], []
        for root, vertices in groups.items():
            for pair in combinations(sorted(vertices), 2):
                index = len(pairs)
                pairs.append(pair)
                # Direct pairs keep their own seam's color. An outside-layer
                # gap blends the colors of the joins that bring it together.
                drawing.append((direct[pair], direct[pair]) if pair in direct
                               else (min(owners[root]), max(owners[root])))
                memberships.extend((seam, index) for seam in sorted(owners[root]))
        self._edge_pairs = len(pairs)
        designed = [0.] * len(pairs)
        self._surface = []
        for chain, frame in surface:
            start, seam = len(pairs), indices[chain.seam]
            for a, b in zip(chain.a.tolist(), chain.b.tolist()):
                memberships.append((seam, len(pairs)))
                pairs.append((a, b))
                drawing.append((seam, seam))
                joined = a == b or a in parent and b in parent and find(a) == find(b)
                designed.append(0 if joined else chain.gap)
            if frame is not None:
                ends = np.array([(side[0], side[-1]) for side in (chain.a, chain.b)])
                closes = len(chain.a) > 3 and all(a in parent and b in parent and find(a) == find(b)
                                                  for a, b in ends.tolist())
                self._surface.append(_SurfaceRun(np.arange(start, len(pairs)), *frame, ends.T if closes else None))
        self.designed = np.array(designed)
        self.pairs = np.array(pairs, dtype=int).reshape(-1, 2)
        self.drawing = np.array(drawing, dtype=int).reshape(-1, 2)
        members = np.array(memberships, dtype=int).reshape(-1, 2)
        self._seam, self._pair = members.T
        self._counts = np.bincount(self._seam, minlength=len(self.seams))
        order = np.argsort(self._seam, kind='stable')
        self._pair = self._pair[order]
        ordered = self._seam[order]
        self._starts = np.flatnonzero(np.r_[True, np.diff(ordered) != 0]) if len(ordered) else np.empty(0, int)
        self._active = ordered[self._starts]

    def conflicting_locks(self, positions, locked, tolerance):
        """Two frozen points in one edge weld must already coincide."""
        a, b = self.pairs[:self._edge_pairs].T
        fixed = locked[a] & locked[b]
        delta = positions[a[fixed]] - positions[b[fixed]]
        return bool((np.linalg.norm(delta, axis=1) > tolerance).any())

    def measure(self, positions, max_gap=MAX_SEAM_GAP, *, sewing=False):
        """During sewing, ordinary edges share a position only after joining.

        Surface stitches, garment checks and export keep their gap tolerance.
        """
        pos = np.asarray(positions)
        delta = pos[self.pairs[:, 0]] - pos[self.pairs[:, 1]]
        distances = np.sqrt(np.einsum('ij,ij->i', delta, delta))
        distances = np.abs(distances - self.designed)
        for run in self._surface:
            ids = run.indices
            normal = run.normal(pos, delta[ids])
            distances[ids] = np.linalg.norm(delta[ids]-normal*self.designed[ids, None], axis=1)
        maxima = np.zeros(len(self.seams))
        means = np.zeros(len(self.seams))
        if len(self._pair):
            members = distances[self._pair]
            maxima[self._active] = np.maximum.reduceat(members, self._starts)
            means[self._active] = np.add.reduceat(members, self._starts) / self._counts[self._active]
        opened = maxima > max_gap
        if sewing and self._edge_pairs:
            separate = (self._pair < self._edge_pairs) & (members > 0)
            opened[self._active] |= np.logical_or.reduceat(separate, self._starts)
        return Gaps(maxima, means, distances, opened, float(distances.max(initial=0)))

    def open_seams(self, gaps):
        return {sid: float(gap) for sid, gap, opened in zip(self.seams, gaps.maxima, gaps.open) if opened}

    def summary(self, gaps):
        if not gaps.open.any():
            return CLOSED_MESSAGE if self.seams else "No seams to sew"
        count = int(gaps.open.sum())
        return f"Sewing: {count} of {len(self.seams)} seams open, {cloth_scale.mm(gaps.widest)} mm"


class StallHistory:
    """Report lack of closure over cloth steps, independent of redraw speed.

    Allow two seconds after starting or handling, then observe three seconds.
    Compare both the widest and mean gap: a stuck point must not hide progress
    elsewhere. Losing less than 2% of the gap in two seconds counts as stopped,
    because blocked cloth keeps creeping by tiny amounts.
    """

    WARMUP = 240
    WINDOW = 360
    SAMPLE = 15
    MOTION = .02  # of the gap

    def __init__(self):
        self.reset()

    def reset(self):
        self._revision = None
        self._start = None
        self._history = []
        self.stalled = np.empty(0, dtype=bool)
        self._resume_until = np.empty(0, dtype=int)

    def update(self, step, gaps, revision=0, busy=False):
        values = np.column_stack((gaps.maxima, gaps.means))
        if (self._revision != revision or busy or self._start is None
                or (self._history and step < self._history[-1][0])):
            self._revision, self._start, self._history = revision, step, []
            self.stalled = np.zeros(len(values), dtype=bool)
            self._resume_until = np.zeros(len(values), dtype=int)
        if busy or step - self._start < self.WARMUP:
            return self.stalled
        if self._history and step <= self._history[-1][0]:
            return self.stalled
        # Clear immediately when a warned seam leaves its recent range.
        changed = np.zeros(len(values), dtype=bool)
        recovering = self.stalled | (step < self._resume_until)
        if self._history and recovering.any():
            recent = np.array([v for s, v in self._history if s >= step - self.WINDOW // 3])
            if len(recent):
                changed = ((values < recent.min(0) * (1 - self.MOTION))
                           | (values > recent.max(0) * (1 + self.MOTION))).any(1)
                self._resume_until[changed & recovering] = step + self.WINDOW
        self.stalled &= gaps.open & (step >= self._resume_until)
        if self._history and step - self._history[-1][0] < self.SAMPLE:
            return self.stalled
        self._history.append((step, values))
        while len(self._history) > 6 and self._history[1][0] <= step - self.WINDOW:
            self._history.pop(0)
        if step - self._history[0][0] < self.WINDOW:
            return self.stalled
        # Sparse polls cannot establish that nothing happened between them.
        if len(self._history) < 6:
            self.stalled[:] = False
            return self.stalled
        first = np.array([v for s, v in self._history if s <= step - 2 * self.WINDOW // 3])
        last = np.array([v for s, v in self._history if s >= step - self.WINDOW // 3])
        closing = (last.mean(0) < first.mean(0) * (1 - self.MOTION)).any(1)
        self.stalled = gaps.open & ~closing & (step >= self._resume_until)
        return self.stalled
