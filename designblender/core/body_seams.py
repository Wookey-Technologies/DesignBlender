# SPDX-License-Identifier: Apache-2.0
"""Keep drawn seams paired when flattening adds a cut on just one side."""

import numpy as np

from . import flatten, surface_pattern


def synchronize(pattern, drawn):
    """Give both sides the same boundary vertices, including new cut junctions."""
    reference = np.array(sorted(drawn), int)
    if not len(reference):
        return
    ends = pattern.positions[reference]
    directions = ends[:, 1] - ends[:, 0]
    squared = np.sum(directions**2, axis=1)
    valid = squared > 1e-20
    reference, ends, directions, squared = reference[valid], ends[valid], directions[valid], squared[valid]
    if not len(reference):
        return
    groups = {}
    for i, chart in enumerate(pattern.charts):
        for loop in chart.boundary:
            for a, b in zip(loop, np.roll(loop, -1)):
                p = pattern.positions[chart.source[[a, b]]]
                middle = p.mean(axis=0)
                t = np.clip(((middle - ends[:, 0]) * directions).sum(axis=1) / squared, 0, 1)
                distance = np.linalg.norm(ends[:, 0] + t[:, None] * directions - middle, axis=1)
                candidates = np.flatnonzero(distance < 1e-8)
                matching = []
                for k in candidates:
                    along = (p - ends[k, 0]) @ directions[k] / squared[k]
                    away = np.linalg.norm(p - ends[k, 0] - along[:, None] * directions[k], axis=1)
                    if away.max() <= 1e-8 and along.min() >= -1e-7 and along.max() <= 1 + 1e-7:
                        matching.append((k, along))
                if len(matching) > 1:
                    raise surface_pattern.SurfaceError('Two drawn seams overlap on separate surfaces. Draw on one part at a time, or join a copy with Voxel Remesh')
                if matching:
                    k, along = matching[0]
                    groups.setdefault(k, []).append((i, int(a), int(b), *np.clip(along, 0, 1)))
    splits = {}
    positions = pattern.positions.tolist()
    for k, sides in groups.items():
        values = sorted({round(float(t), 8) for _, _, _, u, v in sides for t in (u, v)})
        ids = {}
        for t in values:
            if t < 1e-7:
                ids[t] = int(reference[k, 0])
            elif t > 1 - 1e-7:
                ids[t] = int(reference[k, 1])
            else:
                ids[t] = len(positions)
                positions.append((ends[k, 0] + t * directions[k]).tolist())
        for i, a, b, u, v in sides:
            chart = pattern.charts[i]
            chart.source[a] = ids[round(float(u), 8)]
            chart.source[b] = ids[round(float(v), 8)]
            inner = [t for t in values if min(u, v) + 1e-7 < t < max(u, v) - 1e-7]
            if v < u:
                inner.reverse()
            chain = [a]
            for t in inner:
                fraction = (t - u) / (v - u)
                point = (1 - fraction) * chart.flat.points[a] + fraction * chart.flat.points[b]
                chain.append(len(chart.source))
                chart.source = np.r_[chart.source, ids[t]]
                chart.flat.points = np.r_[chart.flat.points, point[None]]
            chain.append(b)
            if inner:
                splits[i, a, b] = chain
    pattern.positions = np.asarray(positions, float)
    for i, chart in enumerate(pattern.charts):
        for (index, a, b), chain in splits.items():
            if index != i:
                continue
            face = next(j for j, tri in enumerate(chart.triangles) if a in tri and b in tri)
            c = next(int(v) for v in chart.triangles[face] if v not in (a, b))
            chart.triangles[face] = chain[0], chain[1], c
            chart.triangles = np.r_[chart.triangles, np.array([(u, v, c) for u, v in zip(chain[1:-1], chain[2:])])]
            chart.faces = np.r_[chart.faces, np.repeat(chart.faces[face], len(chain) - 2)]
        chart.boundary = [np.array([v for a, b in zip(loop, np.roll(loop, -1))
                                    for v in splits.get((i, int(a), int(b)), [int(a), int(b)])[:-1]], int)
                          for loop in chart.boundary]
        errors, mean, flipped = flatten.distortion(pattern.positions[chart.source], chart.triangles, chart.flat.points)
        chart.flat = flatten.Flat(chart.flat.points, errors, mean, flipped)
    pattern.seams = surface_pattern._paired(pattern.charts)
