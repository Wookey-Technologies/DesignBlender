# SPDX-License-Identifier: Apache-2.0
"""Smooth lines on a triangle surface, and exact cuts along them.

A spot is (triangle, position): a place on the surface. A trace is a line as
the surface sees it: each of its segments lies flat inside one triangle.
"""

from dataclasses import dataclass, field
import heapq
import math

import numpy as np

from . import measure
from .surface_pattern import SurfaceError, vertex_normals

SEPARATE = "That point is on a separate part of the body. Join the parts first, for example with Voxel Remesh on a copy"


@dataclass
class Trace:
    points: np.ndarray            # (n, 3)
    faces: np.ndarray             # triangle of each of the n - 1 segments
    knots: list = field(default_factory=list)  # index in points of each spot it goes through

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


@dataclass
class Cut:
    """A private copy of the surface whose edges follow every trace."""
    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    parent: np.ndarray            # source triangle of each triangle
    edges: set                    # sorted vertex pairs on the lines


def _pairs(triangles):
    """Faces sharing each edge: (edge vertices, corner a, corner b), where corner = 3 * face + side."""
    directed = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, inverse, count = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.ravel(), kind="stable")
    start = np.r_[0, np.cumsum(count)[:-1]].astype(int)
    two = count == 2
    return edges, count, two, order[start[two]], order[start[two] + 1]


def label_faces(triangles, barriers=()):
    """Number the connected groups of faces; barrier edges separate them."""
    edges, _, two, a, b = _pairs(triangles)
    if barriers:
        stride = int(triangles.max()) + 1
        closed = np.array([x * stride + y for x, y in barriers])
        open_ = ~np.isin(edges[two] @ (stride, 1), closed)
        a, b = a[open_], b[open_]
    a, b = a // 3, b // 3
    label = np.arange(len(triangles))
    while True:
        x, y = label[a], label[b]
        low, high = np.minimum(x, y), np.maximum(x, y)
        if (low == high).all():
            return np.unique(label, return_inverse=True)[1].ravel()
        np.minimum.at(label, high, low)
        while (label[label] != label).any():
            label = label[label]


def weld(vertices, triangles):
    """Join open edges whose points coincide, as at texture seams of game avatars."""
    edges, count, *_ = _pairs(triangles)
    rim = np.unique(edges[count == 1])
    if not len(rim):
        return triangles
    size = float(np.ptp(vertices, axis=0).max())
    _, first, inverse = np.unique(np.round(vertices[rim] / max(size * 1e-6, 1e-30)), axis=0,
                                  return_index=True, return_inverse=True)
    mapping = np.arange(len(vertices))
    mapping[rim] = rim[first][inverse.ravel()]
    joined = mapping[triangles]
    flat = (joined == np.roll(joined, 1, axis=1)).any(axis=1)
    joined = joined[~flat]
    return triangles if not len(joined) or _pairs(joined)[1].max() > 2 else joined


def face_outward(vertices, triangles):
    """Turn faces to agree with their neighbors, and closed parts to face out."""
    triangles = triangles.copy()
    edges, count, _, a, b = _pairs(triangles)
    directed = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    same = (directed[a] == directed[b]).all(axis=1)
    if same.any():
        near = [[] for _ in triangles]
        for x, y, turned in zip((a // 3).tolist(), (b // 3).tolist(), same.tolist()):
            near[x].append((y, turned))
            near[y].append((x, turned))
        turn, seen = np.zeros(len(triangles), bool), np.zeros(len(triangles), bool)
        for start in range(len(triangles)):
            if seen[start]:
                continue
            stack, seen[start] = [start], True
            while stack:
                i = stack.pop()
                for j, turned in near[i]:
                    if not seen[j]:
                        seen[j], turn[j] = True, turn[i] ^ turned
                        stack.append(j)
        triangles[turn] = triangles[turn][:, ::-1]
    parts = label_faces(triangles)
    open_parts = set(parts[np.flatnonzero(np.isin(
        np.sort(directed, axis=1) @ (len(vertices), 1), edges[count != 2] @ (len(vertices), 1))) // 3].tolist())
    for part in range(int(parts.max()) + 1):
        if part in open_parts:
            continue
        own = parts == part
        p = vertices[triangles[own]]
        p = p - p.reshape(-1, 3).mean(axis=0)
        if np.sum(p[:, 0] * np.cross(p[:, 1], p[:, 2])) < 0:
            triangles[own] = triangles[own][:, ::-1]
    return triangles


class Surface:
    """Walks over a triangle surface. Points never leave it.

    `nearest(position)` returns the closest spot. Blender supplies a fast one.
    """

    def __init__(self, vertices, triangles, nearest=None):
        self.vertices = np.asarray(vertices, float)
        self.triangles = np.asarray(triangles, int)
        if (self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not np.isfinite(self.vertices).all()
                or self.triangles.ndim != 2 or self.triangles.shape[1] != 3 or not len(self.triangles)
                or self.triangles.min() < 0 or self.triangles.max() >= len(self.vertices)):
            raise SurfaceError("The body has invalid points or faces; clean a copy before drawing")
        self.size = float(np.linalg.norm(np.ptp(self.vertices[np.unique(self.triangles)], axis=0)))
        self.normals = vertex_normals(self.vertices, self.triangles)
        edges, count, _, a, b = _pairs(self.triangles)
        if (count > 2).any():
            raise SurfaceError("The body has faces joined in more than two layers. Clean a copy before drawing")
        p = self.vertices[self.triangles]
        if (np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) < self.size**2 * 1e-14).any():
            raise SurfaceError("The body has faces without area. Clean a copy before drawing")
        across = np.full(3 * len(self.triangles), -1)
        across[a], across[b] = b, a
        self._across = across.tolist()
        self.rim = edges[count == 1]
        self.parts = label_faces(self.triangles)
        self.spacing = float(np.median(np.linalg.norm(
            self.vertices[edges[:, 0]] - self.vertices[edges[:, 1]], axis=1)))
        self._points = self.vertices.tolist()
        self._faces = self.triangles.tolist()
        self._edges = edges
        self._near = self._fans = None
        self.nearest = nearest or self._nearest

    def _nearest(self, position):
        a, b, c = (self.vertices[self.triangles[:, k]] for k in range(3))
        points, _ = measure.tri_closest_features(np.asarray(position, float), a, b, c)
        face = int(np.argmin(np.sum((points - position)**2, axis=1)))
        return face, points[face]

    def weights(self, spot):
        a, b, c = self.vertices[self.triangles[spot[0]]]
        u, v, p = b - a, c - a, spot[1] - a
        uu, uv, vv, pu, pv = u @ u, u @ v, v @ v, p @ u, p @ v
        scale = max(uu * vv - uv * uv, 1e-40)
        second, third = (vv * pu - uv * pv) / scale, (uu * pv - uv * pu) / scale
        return np.array([1 - second - third, second, third])

    def normal(self, spot):
        n = self.weights(spot) @ self.normals[self.triangles[spot[0]]]
        return n / max(float(np.linalg.norm(n)), 1e-30)

    # --- Straight paths ---

    def _around(self, spot):
        """Triangles touching a spot: several when it lies on an edge or corner."""
        w = self.weights(spot)
        face = self._faces[spot[0]]
        if w.min() > 1e-6:
            return [spot[0]]
        if self._fans is None:
            self._fans = [[] for _ in self._points]
            for i, f in enumerate(self._faces):
                for v in f:
                    self._fans[v].append(i)
        touching = [v for v, value in zip(face, w) if value > 1e-6]
        found = set(self._fans[touching[0]])
        for v in touching[1:]:
            found &= set(self._fans[v])
        return [spot[0]] + sorted(found - {spot[0]})

    def section(self, a, b=None, side=None, sign=1, barriers=(), limit=math.inf):
        """Walk along the plane through spot `a` with normal `side`.

        Stops at spot `b`, or at an open or barrier edge when `b` is None.
        Returns (points, faces), or None when the walk does not arrive.
        """
        points, faces = self._points, self._faces
        ox, oy, oz = map(float, a[1])
        nx, ny, nz = map(float, side)
        forward = np.cross(self.normal(a), side) * sign if b is None else b[1] - a[1]

        def height(v):
            p = points[v]
            return (p[0] - ox) * nx + (p[1] - oy) * ny + (p[2] - oz) * nz

        ends = set(self._around(b)) if b is not None else ()
        starts = []
        for t in self._around(a):
            f = faces[t]
            h = [height(v) for v in f]
            for k in range(3):
                ha, hb = h[k], h[(k + 1) % 3]
                if (ha >= 0) != (hb >= 0):
                    pa, pb, s = points[f[k]], points[f[(k + 1) % 3]], ha / (ha - hb)
                    q = [pa[i] + s * (pb[i] - pa[i]) for i in range(3)]
                    starts.append(((q[0] - ox) * forward[0] + (q[1] - oy) * forward[1] + (q[2] - oz) * forward[2], t, k, q))
        if not starts:
            return None
        along, t, k, q = max(starts) if sign > 0 or b is None else min(starts)
        path, used, length, last = [[ox, oy, oz], q], [t], math.dist(q, (ox, oy, oz)), q
        for _ in range(4 * len(faces)):
            f = faces[t]
            edge = (f[k], f[(k + 1) % 3])
            if barriers and (min(edge), max(edge)) in barriers:
                return np.array(path), used
            other = self._across[3 * t + k]
            if other < 0:
                return (np.array(path), used) if b is None else None
            t, k = divmod(other, 3)
            if t in ends:
                path.append(list(map(float, b[1])))
                used.append(t)
                return np.array(path), used
            f = faces[t]
            va, vb, vc = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            ha, hb, hc = height(va), height(vb), height(vc)
            if (hc >= 0) != (hb >= 0):
                k, va, ha, vb, hb = (k + 1) % 3, vb, hb, vc, hc
            else:
                k, va, ha, vb, hb = (k + 2) % 3, vc, hc, va, ha
            if (ha >= 0) == (hb >= 0):
                return None
            pa, pb, s = points[va], points[vb], ha / (ha - hb)
            q = [pa[i] + s * (pb[i] - pa[i]) for i in range(3)]
            length += math.dist(q, last)
            path.append(q)
            used.append(t)
            last = q
            if length > limit or len(path) > 3 and t == used[0]:
                return None
        return None

    def _walk(self, a, b):
        """Shortest chain of mesh edges between two spots, as vertex numbers."""
        if self._near is None:
            lengths = np.linalg.norm(self.vertices[self._edges[:, 0]] - self.vertices[self._edges[:, 1]], axis=1)
            self._near = [[] for _ in self._points]
            for (x, y), d in zip(self._edges.tolist(), lengths.tolist()):
                self._near[x].append((y, d))
                self._near[y].append((x, d))
        points, goal = self._points, tuple(map(float, b[1]))
        ends = {v: math.dist(points[v], goal) for v in self._faces[b[0]]}
        best = {v: math.dist(points[v], a[1]) for v in self._faces[a[0]]}
        before = {v: None for v in best}
        queue = [(d + math.dist(points[v], goal), v) for v, d in best.items()]
        heapq.heapify(queue)
        done = set()
        while queue:
            _, v = heapq.heappop(queue)
            if v in done:
                continue
            done.add(v)
            if v in ends:
                path = []
                while v is not None:
                    path.append(v)
                    v = before[v]
                return path[::-1]
            for w, d in self._near[v]:
                trial = best[v] + d
                if trial < best.get(w, math.inf):
                    best[w], before[w] = trial, v
                    heapq.heappush(queue, (trial + math.dist(points[w], goal), w))
        raise SurfaceError(SEPARATE)

    def straight(self, a, b, depth=0):
        """A line between two spots as seen from outside: (points, faces, stops).

        `stops` are the indices of extra spots used to go around the body.
        """
        if a[0] == b[0]:
            return np.array([a[1], b[1]]), [a[0]], []
        if self.parts[a[0]] != self.parts[b[0]]:
            raise SurfaceError(SEPARATE)
        shared = set(self._around(a)) & set(self._around(b))
        if shared:
            return np.array([a[1], b[1]]), [min(shared)], []
        chord = b[1] - a[1]
        reach = float(np.linalg.norm(chord))
        up = self.normal(a) + self.normal(b)
        side = np.cross(chord, up)
        turn = float(np.linalg.norm(side))
        if reach < 1e-12:
            return np.array([a[1], b[1]]), [a[0]], []
        if turn > .35 * reach:
            side /= turn
            found = [self.section(a, b, side, sign, limit=reach * 2.5) for sign in (1, -1)]
            found = [f for f in found if f is not None]
            if found:
                points, faces = min(found, key=lambda f: np.linalg.norm(np.diff(f[0], axis=0), axis=1).sum())
                return points, faces, []
        path = self._walk(a, b)
        if len(path) > 2 and depth < 4:
            p = self.vertices[path]
            middle = path[int(np.searchsorted(np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)),
                                              np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / 2))]
            face = next(i for i, f in enumerate(self._faces) if middle in f)
            spot = face, self.vertices[middle].copy()
            left, right = self.straight(a, spot, depth + 1), self.straight(spot, b, depth + 1)
            n = len(left[0]) - 1
            return (np.concatenate([left[0], right[0][1:]]), left[1] + right[1],
                    left[2] + [n] + [n + k for k in right[2]])
        points, faces = [a[1]], []
        for v, w in zip([None] + path, path + [None]):
            if v is None:
                faces.append(a[0])
            elif w is None:
                faces.append(b[0])
            else:
                faces.append(next(i for i, f in enumerate(self._faces) if v in f and w in f))
            points.append(b[1] if w is None else self.vertices[w])
        return np.array(points), faces, []

    # --- Smooth lines ---

    def line(self, spots, corners=(), closed=False):
        """A smooth line lying on the surface through all spots.

        It turns sharply only at the indices in `corners`.
        """
        if closed:
            spots = list(spots) + [spots[0]]
        all_spots, knots, bases = [spots[0]], [0], []
        for a, b in zip(spots, spots[1:]):
            points, faces, stops = self.straight(a, b)
            for start, end in zip([0] + stops, stops + [len(points) - 1]):
                bases.append((points[start:end + 1], faces[start:end]))
                all_spots.append((faces[end - 1], points[end]))
            knots.append(len(all_spots) - 1)
        n = len(all_spots)
        sharp = {knots[k] for k in corners}
        if closed:
            sharp |= {n - 1} if 0 in sharp else {0} if n - 1 in sharp else set()
        else:
            sharp |= {0, n - 1}
        lengths, leaving, arriving = [], [], []
        for i, (points, _) in enumerate(bases):
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            lengths.append(max(float(s[-1]), 1e-30))
            for spot, at, sign, target in ((all_spots[i], .04, 1, leaving), (all_spots[i + 1], .96, -1, arriving)):
                q = np.array([np.interp(at * s[-1], s, points[:, k]) for k in range(3)])
                d = sign * (q - spot[1])
                normal = self.normal(spot)
                d = d - normal * (d @ normal)
                target.append(d / max(float(np.linalg.norm(d)), 1e-30))
        # Both sides of a smooth point share one direction along the surface.
        turns = [None] * n
        for i in range(n):
            before = i - 1 if i else (n - 2 if closed else None)
            after = i if i < n - 1 else (0 if closed else None)
            if i in sharp or before is None or after is None:
                continue
            d = arriving[before] * lengths[after] + leaving[after] * lengths[before]
            size = float(np.linalg.norm(d))
            if size > 1e-6 * (lengths[after] + lengths[before]):
                turns[i] = d / size
        pieces = []
        for i in range(n - 1):
            start = None if turns[i] is None else turns[i] - leaving[i]
            end = None if turns[i + 1] is None else turns[i + 1] - arriving[i]
            if start is None and end is None:
                pieces.append(bases[i])
                continue
            start = -end / 2 if start is None else start
            end = -start / 2 if end is None else end
            pieces.append(self._bend(all_spots[i], all_spots[i + 1], bases[i], lengths[i], start, end))
        points, faces, at = [pieces[0][0][:1]], [], [0]
        for p, f in pieces:
            points.append(p[1:])
            faces.extend(f)
            at.append(at[-1] + len(p) - 1)
        return Trace(np.concatenate(points), np.array(faces, int), [at[k] for k in knots])

    def _bend(self, a, b, base, length, start, end):
        """Move a straight path sideways so that it leaves and arrives along given directions."""
        points, _ = base
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if max(np.linalg.norm(start), np.linalg.norm(end)) < 1e-3:
            return base
        n = int(np.clip(length / self.spacing * 1.5, 12, 40))
        u = np.linspace(0, 1, n + 1)[1:-1]
        path = np.column_stack([np.interp(u * s[-1], s, points[:, k]) for k in range(3)])
        offset = length * ((u * (1 - u)**2)[:, None] * start - (u * u * (1 - u))[:, None] * end)
        for amount in (1., .5, .25):
            try:
                spots = [a, *(self.nearest(p) for p in path + amount * offset), b]
                out, faces = [a[1][None]], []
                for x, y in zip(spots, spots[1:]):
                    p, f, _ = self.straight(x, y)
                    out.append(p[1:])
                    faces.extend(f)
                out = np.concatenate(out)
            except SurfaceError:
                continue  # it left this part of the body; bend less
            if np.linalg.norm(np.diff(out, axis=0), axis=1).sum() < length * (1.15 + .5 * amount):
                return out, faces
        return base


_CUT_TOLERANCE = 1e-6  # The triangulation returns single precision in a unit frame.


def _cut_path(points, neighbors, start, end):
    """Follow one path through as many junctions on the segment as possible."""
    if start == end:
        return
    d = points[end] - points[start]
    offset = points - points[start]
    along = offset @ d
    away = np.abs(offset[:, 0] * d[1] - offset[:, 1] * d[0])
    middle = np.flatnonzero((away < _CUT_TOLERANCE * np.linalg.norm(d)) & (along > 0) & (along < along[end]))
    # A sliver can leave an unused point, or a shortcut past a real junction.
    # Keep the longest connected chain to each point in order along the line.
    depth, previous = {start: 0}, {}
    for v in [*middle[np.argsort(along[middle])], end]:
        u = max((u for u in neighbors[v] if u in depth), key=depth.get, default=None)
        if u is not None:
            depth[v], previous[v] = depth[u] + 1, u
    if end not in previous:
        raise SurfaceError("Could not follow a line across the surface. Move the points near the tightest crossing")
    while end != start:
        yield previous[end], end
        end = previous[end]


def cut(surface, traces, cdt):
    """Split triangles along every trace, at the trace's own positions.

    Points closer than a small tolerance to a corner or edge use it, so that
    no needle triangles appear. The tolerance is far below a millimeter on a
    life-size body.
    """
    vertices, triangles = surface.vertices, surface.triangles
    small = min(.0001, surface.size * 5e-5)
    extra, normals = [], []
    on_edge, inside, segments = {}, {}, {}

    def add(face, weights):
        corners = triangles[face]
        extra.append(weights @ vertices[corners])
        n = weights @ surface.normals[corners]
        normals.append(n / max(float(np.linalg.norm(n)), 1e-30))
        return len(vertices) + len(extra) - 1

    def position(node):
        return vertices[node] if node < len(vertices) else extra[node - len(vertices)]

    def node(face, point, before):
        corners = triangles[face]
        shared = [i for i in range(3) if corners[i] in triangles[before]]
        if len(shared) == 1:
            return int(corners[shared[0]])
        p = vertices[corners]
        w = surface.weights((face, point))
        sides = np.linalg.norm(p[[1, 2, 0]] - p, axis=1)
        reach = min(small, .04 * float(sides.min()))
        distance = np.linalg.norm(p - point, axis=1)
        if distance.min() <= reach:
            return int(corners[distance.argmin()])
        height = 2 * _area(p) / np.maximum(sides[[1, 2, 0]], 1e-30)
        # The corner opposite the closest side, or opposite the side being crossed.
        k = int(np.argmin(np.abs(w) * height)) if len(shared) == 3 else 3 - sum(shared)
        if len(shared) == 2 or abs(w[k]) * height[k] <= reach:
            i, j = (k + 1) % 3, (k + 2) % 3
            a, b = int(corners[i]), int(corners[j])
            t = float(np.clip(w[j] / max(w[i] + w[j], 1e-30), 0, 1))
            if a > b:
                a, b, i, j, t = b, a, j, i, 1 - t
            length = float(np.linalg.norm(vertices[a] - vertices[b]))
            if min(t, 1 - t) * length <= reach:
                return a if t < .5 else b
            entries = on_edge.setdefault((a, b), [])
            for other, found in entries:
                if abs(other - t) * length <= reach:
                    return found
            weights = np.zeros(3)
            weights[i], weights[j] = 1 - t, t
            found = add(face, weights)
            entries.append((t, found))
            return found
        entries = inside.setdefault(face, [])
        for found in entries:
            if np.linalg.norm(position(found) - point) <= reach:
                return found
        found = add(face, np.clip(w, 0, 1) / np.clip(w, 0, 1).sum())
        entries.append(found)
        return found

    for trace in traces:
        ids = []
        for k, point in enumerate(trace.points):
            face = int(trace.faces[min(k, len(trace.faces) - 1)])
            ids.append(node(face, point, int(trace.faces[max(k - 1, 0)])))
        for a, b, face in zip(ids, ids[1:], trace.faces):
            if a != b:
                segments.setdefault(int(face), set()).add((min(a, b), max(a, b)))
    edge_faces = {}
    if on_edge or segments:
        wanted = set(on_edge)
        for face, pairs in segments.items():
            corners = [int(v) for v in triangles[face]]
            wanted.update(tuple(sorted((corners[k], corners[(k + 1) % 3]))) for k in range(3))
        keys = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        stride = len(vertices)
        chosen = np.flatnonzero(np.isin(keys @ (stride, 1), [a * stride + b for a, b in wanted]))
        for corner in chosen:
            edge_faces.setdefault(tuple(map(int, keys[corner])), []).append(int(corner // 3))
    touched = set(segments) | set(inside) | {f for e in on_edge for f in edge_faces[e]}
    output, parents, marked = [], [], set()
    for face in sorted(touched):
        corners = [int(v) for v in triangles[face]]
        p = vertices[corners]
        longest = float(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).max())
        x = (p[1] - p[0]) / max(float(np.linalg.norm(p[1] - p[0])), 1e-30)
        y = p[2] - p[0] - x * ((p[2] - p[0]) @ x)
        tall = float(np.linalg.norm(y))
        if tall <= longest * 1e-6:
            raise SurfaceError("A line crosses a face without area. Clean the mesh on a copy with Merge by Distance, then draw there")
        frame = np.column_stack([x, y / tall]) / longest
        ids, border = [], []
        for k in range(3):
            a, b = corners[k], corners[(k + 1) % 3]
            chain = sorted(on_edge.get((min(a, b), max(a, b)), ()), reverse=a > b)
            ids.extend([a, *(n for _, n in chain)])
        border = [(i, (i + 1) % len(ids)) for i in range(len(ids))]
        ids.extend(inside.get(face, ()))
        local = {n: i for i, n in enumerate(ids)}
        wanted = [(local[a], local[b]) for a, b in sorted(segments.get(face, ())) if a in local and b in local]
        flat = np.array([(position(n) - p[0]) @ frame for n in ids])
        out, faces, original = cdt(flat, border + wanted)
        neighbors = [set() for _ in out]
        for a, b, c in faces.tolist():
            neighbors[a].update((b, c))
            neighbors[b].update((c, a))
            neighbors[c].update((a, b))
        numbers, endpoints = np.full(len(out), -1, int), {}
        for k, sources in enumerate(original):
            if not len(sources):
                continue
            if not neighbors[k]:
                # A discarded sliver can leave an intersection in place of a
                # rim point. Keep the vertex shared with the neighboring face.
                gap = np.linalg.norm(out - out[k], axis=1)
                nearby = (v for v in np.flatnonzero(gap < _CUT_TOLERANCE)
                          if neighbors[v] and not len(original[v]) and numbers[v] < 0)
                k = min(nearby, key=lambda v: gap[v], default=k)
            numbers[k] = ids[sources[0]]
            endpoints.update((v, k) for v in sources)
        for k in np.flatnonzero(numbers < 0):
            if not neighbors[k]:
                continue
            w = np.linalg.solve(np.vstack([((p - p[0]) @ frame).T, np.ones(3)]), [*out[k], 1])
            numbers[k] = add(face, w)
        a, b, c = (out[faces[:, k]] for k in range(3))
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        faces = np.where((area < 0)[:, None], faces[:, ::-1], faces)
        if abs(np.abs(area).sum() - tall * np.linalg.norm(p[1] - p[0]) / longest**2) > 1e-4:
            raise SurfaceError("Could not cut the body along these lines. Move the points near the tightest crossing")
        output.append(numbers[faces])
        parents.extend([face] * len(faces))
        for i, j in wanted:
            for u, v in _cut_path(out, neighbors, endpoints[i], endpoints[j]):
                marked.add(tuple(sorted((int(numbers[u]), int(numbers[v])))))
    keep = np.ones(len(triangles), bool)
    keep[list(touched)] = False
    result = np.concatenate([triangles[keep], *output]) if output else triangles.copy()
    return Cut(np.r_[vertices, np.array(extra).reshape(-1, 3)], result,
               np.r_[surface.normals, np.array(normals).reshape(-1, 3)],
               np.r_[np.flatnonzero(keep), np.array(parents, int)], marked)


def _area(p):
    return float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))) / 2


def mirror_plane(vertices, triangles, nearest, preferred=()):
    """(center, normal, error) of the plane the surface is most alike across.

    Found from the surface's shape alone. `error` is the average mismatch as a
    part of the body's size; `preferred` directions win between equal planes.
    """
    p = vertices[triangles]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    middle = p.mean(axis=1)
    size = float(np.linalg.norm(np.ptp(middle, axis=0)))
    center = area @ middle / area.sum()
    cloud = middle - center
    _, axes = np.linalg.eigh((cloud * area[:, None]).T @ cloud)
    # Equal steps through the total area sample dense and coarse parts fairly.
    running = np.cumsum(area)
    samples = middle[np.searchsorted(running, (np.arange(400) + .5) / 400 * running[-1])]
    best = None
    for rank, start in enumerate([*(np.asarray(d, float) for d in preferred), *axes.T]):
        length = float(np.linalg.norm(start))
        if length < 1e-9:
            continue
        normal, at = start / length, center
        for _ in range(12):
            image = samples - 2 * ((samples - at) @ normal)[:, None] * normal
            found = np.array([nearest(q)[1] for q in image])
            error = float(np.linalg.norm(found - image, axis=1).mean()) / size
            if best is None or error < best[2] - (1e-4 if best[3] != rank else 0):
                best = at, normal, error, rank
            if error < 1e-5:
                break
            a, b = samples - samples.mean(axis=0), found - found.mean(axis=0)
            _, vectors = np.linalg.eigh(a.T @ b + b.T @ a)
            following = vectors[:, 0]
            following = following if following @ normal > 0 else -following
            if following @ normal < .9:
                break
            normal = following
            at = (samples.mean(axis=0) + found.mean(axis=0)) / 2
            at = center + normal * ((at - center) @ normal)
    return best[0], best[1], best[2]
