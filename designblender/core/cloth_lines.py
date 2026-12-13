# SPDX-License-Identifier: Apache-2.0
"""Where a pattern's edges, internal lines and seams run on the 3D cloth.

Flat positions link the two, so this works for a drape, a placed piece, an
animation frame and a finished mesh alike. A new pose only needs `positions`.
"""

from dataclasses import dataclass

import numpy as np

from . import curves, drape, editing

_MAX_SAMPLES = 400  # along one edge


@dataclass(frozen=True)
class Run:
    """One pattern edge on the cloth, as samples from `start` up to `stop`."""

    edge: str
    piece: str
    line: str  # internal line the edge belongs to, or empty on the outline
    start: int
    stop: int


class ClothLines:
    def __init__(self, garment, pieces, owners, flat, made=None):
        """`flat` holds the flat corners of each cloth triangle and `owners` its piece.

        `made` is the pattern the cloth was meshed from. An edge edited since
        then stays where it is on this cloth until the garment is meshed again.
        """
        runs, fractions, triangles, weights = [], [], [], []
        self.corners = {}
        count = 0
        for piece in garment.pieces:
            if piece.id not in pieces:
                continue
            own = np.flatnonzero(owners == pieces.index(piece.id))
            if not len(own):
                continue
            spacing = (piece.particle_distance or garment.particle_distance) / 3
            paths = [("", piece.outline, True)] + [(line.id, line.edges, line.closed) for line in piece.lines]
            points = []
            for line, edges, closed in paths:
                corners = []
                for edge in edges:
                    corners.append((count, (edge.id, 0.0)))
                    curve = _made_curve(piece, edge, made)
                    steps = int(np.clip(np.ceil(curves.length(curve) / spacing), 2, _MAX_SAMPLES))
                    part = np.linspace(0, 1, steps + 1)
                    points.append(curves.evaluate(curve, curves.fraction_to_t(curve, part)))
                    fractions.append(part)
                    runs.append(Run(edge.id, piece.id, line, count, count + len(part)))
                    count += len(part)
                if edges and not closed:
                    corners.append((count - 1, (edges[-1].id, 1.0)))
                self.corners[piece.id, line] = corners
            found, bary = on_cloth(flat[own], np.concatenate(points))
            triangles.append(own[found])
            weights.append(bary)
        self.runs = runs
        self.fractions = np.concatenate(fractions) if runs else np.empty(0)
        self.triangles = np.concatenate(triangles) if runs else np.empty(0, int)
        self.weights = np.concatenate(weights) if runs else np.empty((0, 3))
        self.by_edge = {run.edge: run for run in runs}
        self.segments = np.concatenate([np.arange(r.start, r.stop - 1) for r in runs]) if runs else np.empty(0, int)
        self.segment_run = np.concatenate([np.full(r.stop - r.start - 1, i) for i, r in enumerate(runs)]) if runs else np.empty(0, int)
        self.seams = {}  # edge -> [(seam, first fraction, last fraction)]
        for seam in garment.seams:
            for span in seam.a + seam.b:
                self.seams.setdefault(span.edge, []).append((seam.id, *sorted((span.start, span.end))))
        self.sides = {seam.id: seam.a + seam.b for seam in garment.seams}

    def positions(self, corners):
        """Each sample on the cloth, from the 3D corners of its triangles."""
        return np.einsum("ni,nij->nj", self.weights, corners[self.triangles])

    def seams_at(self, edge, fraction):
        """Seams that sew this place on an edge, newest first."""
        return [seam for seam, low, high in reversed(self.seams.get(edge, ()))
                if low - 1e-6 <= fraction <= high + 1e-6]

    def partners(self, edge):
        """Pieces sewn to an edge anywhere along it, and its own."""
        edges = {span.edge for seam, _, _ in self.seams.get(edge, ()) for span in self.sides[seam]}
        return {self.by_edge[e].piece for e in edges | {edge} if e in self.by_edge}

    def paths(self, positions, item):
        """3D polylines of an edge, internal line or seam."""
        if item in self.by_edge:
            run = self.by_edge[item]
            return [positions[run.start:run.stop]]
        if item in self.sides:
            return [self.part(positions, s) for s in self.sides[item] if s.edge in self.by_edge]
        return [positions[r.start:r.stop] for r in self.runs if r.line == item]

    def position(self, positions, place):
        """One pattern place (edge, fraction) on the displayed cloth."""
        edge, fraction = place
        run = self.by_edge[edge]
        along = self.fractions[run.start:run.stop]
        own = positions[run.start:run.stop]
        return np.array([np.interp(fraction, along, axis) for axis in own.T])

    def part(self, positions, span):
        """Polyline of a span, in sewing order, including both exact ends."""
        run = self.by_edge[span.edge]
        low, high = sorted((span.start, span.end))
        along = self.fractions[run.start:run.stop]
        own = positions[run.start:run.stop]
        inside = (along > low) & (along < high)
        ends = [self.position(positions, (span.edge, f)) for f in (low, high)]
        path = np.concatenate((ends[:1], own[inside], ends[1:]))
        return path if span.start < span.end else path[::-1]

    def near(self, clip, size, pointer, radius):
        """Keep nearby segments of the same edge until we know which are visible."""
        rows, pixels, limits, depths = project_segments(clip, self.segments, size)
        a, b = pixels.transpose(1, 0, 2)
        close = ((np.minimum(a, b) <= pointer + radius) & (np.maximum(a, b) >= pointer - radius)).all(axis=1)
        a, step = a[close], b[close] - a[close]
        along = np.clip(((pointer - a) * step).sum(axis=1) / np.maximum((step * step).sum(axis=1), 1e-30), 0, 1)
        distance = np.linalg.norm(a + along[:, None] * step - pointer, axis=1)
        # Undo the perspective divide, then map back to the unclipped segment.
        w0, w1 = depths[close].T
        along = along * w0 / ((1 - along) * w1 + along * w0)
        first, last = limits[close].T
        weights = first + along * (last - first)
        result = []
        for i, row in enumerate(rows[close]):
            if distance[i] <= radius:
                run = self.runs[self.segment_run[row]]
                sample = int(self.segments[row])
                low, high = self.fractions[sample:sample + 2]
                fraction = float(low + weights[i] * (high - low))
                result.append((float(distance[i]), run, fraction, sample, float(weights[i])))
        return result


def project_segments(clip, segments, size):
    """Clip segments to the view before dividing by w, for picking and drawing.

    Return the surviving rows, their pixel endpoints, fractions and w values.
    A segment can cross the view even when neither end is inside it.
    """
    a, b = clip[segments], clip[segments + 1]
    first, last = np.zeros(len(a)), np.ones(len(a))
    for axis in range(3):
        for sign in (1, -1):
            start = a[:, 3] + sign * a[:, axis]
            end = b[:, 3] + sign * b[:, axis]
            outside = start < 0
            last[outside & (end < 0)] = -1
            cross = outside != (end < 0)
            if cross.any():
                t = np.zeros(len(a))
                t[cross] = start[cross] / (start[cross] - end[cross])
                np.maximum(first, t, out=first, where=cross & outside)
                np.minimum(last, t, out=last, where=cross & ~outside)
    rows = np.flatnonzero(first <= last)
    limits = np.column_stack((first[rows], last[rows]))
    points = a[rows, None] + limits[..., None] * (b[rows] - a[rows])[:, None]
    depths = points[:, :, 3]
    pixels = (points[:, :, :2] / depths[..., None] + 1) * .5 * size
    return rows, pixels, limits, depths


def _made_curve(piece, edge, made):
    old = (made or {}).get(piece.id)
    if old and edge.id in old["edges"]:
        outline, lines = old.get("structure") or ([], [])
        ends = next((e[1:] for path in [outline, *(line[3] for line in lines)] for e in path if e[0] == edge.id), None)
        if ends is None or list(ends) == [edge.start, edge.end]:
            return np.array(old["edges"][edge.id], float)
    return editing.edge_curve(piece, edge)


def on_cloth(flat, points):
    """Triangle and corner weights for flat points, moving any just outside onto the cloth.

    Straight triangle sides cut the corner of a curved outline, so points on
    the curve itself can lie a little beyond them.
    """
    points = np.asarray(points, float)
    found, weights = drape._locate(flat.reshape(-1, 2), np.arange(flat.size // 2).reshape(-1, 3), points)
    outside = np.flatnonzero(found < 0)
    if len(outside):
        triangle, corner = _border(flat)
        a, b = flat[triangle, corner], flat[triangle, (corner + 1) % 3]
        step = b - a
        size = np.maximum((step * step).sum(axis=1), 1e-30)
        for start in range(0, len(outside), 256):
            rows = outside[start:start + 256]
            away = points[rows, None] - a
            along = np.clip((away * step).sum(axis=2) / size, 0, 1)
            side = np.argmin(((away - along[..., None] * step) ** 2).sum(axis=2), axis=1)
            part = along[np.arange(len(rows)), side]
            found[rows], weights[rows] = triangle[side], 0
            weights[rows, corner[side]] = 1 - part
            weights[rows, (corner[side] + 1) % 3] = part
    return found, np.clip(weights, 0, 1) / np.clip(weights, 0, 1).sum(axis=1)[:, None]


def _border(flat):
    """Sides of flat triangles with no other triangle beside them."""
    _, ids = np.unique(flat.reshape(-1, 2), axis=0, return_inverse=True)
    sides = np.stack((ids.reshape(-1, 3), np.roll(ids.reshape(-1, 3), -1, axis=1)), axis=2).reshape(-1, 2)
    _, where, count = np.unique(np.sort(sides, axis=1), axis=0, return_index=True, return_counts=True)
    alone = where[count == 1]
    return alone // 3, alone % 3
