# SPDX-License-Identifier: Apache-2.0
"""A back seam that follows the middle of a bent or turned body."""

from dataclasses import dataclass, replace
import math

import numpy as np

from . import flatten, surface_relax, surface_pattern as sp


@dataclass
class Cuts:
    """One surface with its panel numbers and sewn edges."""
    points: np.ndarray
    triangles: np.ndarray
    regions: np.ndarray
    edges: set
    marked: set


def _areas(points, triangles):
    a, b, c = (points[triangles[:, k]] for k in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def _middle_values(points, triangles):
    """The best mirror plane through the surface, curved along a turned body."""
    center = points[triangles].mean(axis=1)
    area = _areas(points, triangles)
    middle = area @ center / area.sum()
    cloud = center - middle
    size = float(np.linalg.norm(np.ptp(cloud, axis=0)))
    _, axes = np.linalg.eigh((cloud * area[:, None]).T @ cloud)
    axes = axes.T[::-1]
    axes[2] = np.cross(axes[0], axes[1])
    local = cloud @ axes.T
    sample = local[np.linspace(0, len(local) - 1, 250).astype(int)]

    def error(normal):
        mirrored = sample - 2 * (sample @ normal)[:, None] * normal
        return float(np.sqrt(((mirrored[:, None] - local)**2).sum(axis=2).min(axis=1)).mean())

    grid = [(math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b))
            for b in np.radians((0, 15, 30, 45, 60, 75, 90)) for a in np.radians(np.arange(-90, 90, 15))]
    best = min((np.array(n) for n in grid), key=error)
    for angle in np.radians((7, 3, 1)):
        u = np.cross(best, np.eye(3)[np.abs(best).argmin()])
        u /= np.linalg.norm(u)
        v = np.cross(best, u)
        near = [best] + [best * math.cos(angle) + (u * math.cos(t) + v * math.sin(t)) * math.sin(angle)
                         for t in np.arange(8) * math.pi / 4]
        best = min(near, key=error)
    side = best @ axes
    flat = cloud - (cloud @ side)[:, None] * side
    _, directions = np.linalg.eigh((flat * area[:, None]).T @ flat)
    along = directions[:, 2]
    up = np.cross(side, along)
    x, y = cloud @ along / size, cloud @ up / size
    basis = np.column_stack([np.ones(len(cloud)), x, y, x * x, x * y, y * y])
    root = np.sqrt(area)
    bend = np.linalg.lstsq(basis * root[:, None], (cloud @ side) * root, rcond=None)[0]
    cloud = points - middle
    x, y = cloud @ along / size, cloud @ up / size
    basis = np.column_stack([np.ones(len(cloud)), x, y, x * x, x * y, y * y])
    return cloud @ side - basis @ bend, side


def _onto(state, distance):
    """Slide vertices beside a cut onto its line, so it leaves no slivers."""
    triangles = state.triangles
    owners = sp._edges(triangles)
    edges = np.array(list(owners), int)
    lines = {e for e, s in owners.items() if len(s) != 2 or e in state.edges
             or state.regions[s[0][0]] != state.regions[s[1][0]]}
    degree = np.zeros(len(state.points), int)
    np.add.at(degree, np.array(list(lines), int).reshape(-1, 2).ravel(), 1)
    marked = np.zeros(len(state.points), bool)
    marked[np.array(list(state.marked), int).reshape(-1, 2).ravel()] = True
    wanted = {}
    for a, b in edges[(distance[edges[:, 0]] * distance[edges[:, 1]] < 0)]:
        t = distance[a] / (distance[a] - distance[b])
        place = state.points[a] + t * (state.points[b] - state.points[a])
        for v, share in ((a, t), (b, 1 - t)):
            # A vertex on another line may slide along that line only.
            if (share < .3 and not marked[v] and share < wanted.get(v, (1.,))[0]
                    and (degree[v] == 0 or (degree[v] == 2 and (min(a, b), max(a, b)) in lines))):
                wanted[v] = share, place
    points, distance = state.points.copy(), distance.copy()
    faces = [[] for _ in points]
    for i, face in enumerate(triangles):
        for v in face:
            faces[v].append(i)
    for v, (_, place) in sorted(wanted.items(), key=lambda item: item[1][0]):
        own = triangles[faces[v]]
        if (distance[own] == 0).sum(axis=1).max() > 1:
            continue
        before = points[own]
        old = np.cross(before[:, 1] - before[:, 0], before[:, 2] - before[:, 0])
        after = np.where((own == v)[:, :, None], place, before)
        new = np.cross(after[:, 1] - after[:, 0], after[:, 2] - after[:, 0])
        if ((new * old).sum(axis=1) > .3 * (old * old).sum(axis=1)).all():
            points[v], distance[v] = place, 0
    return points, distance


def _split(state, distance):
    points, distance = _onto(state, distance)
    state = replace(state, points=points)
    return Cuts(*sp._cut_field(state.points, state.triangles, state.regions, state.edges,
                               state.marked, distance))


def _parts(state, owners=None):
    """Connected panels, divided by region borders and sewn edges."""
    owners = sp._edges(state.triangles) if owners is None else owners
    cuts = state.edges | {e for e, s in owners.items() if len(s) == 2 and state.regions[s[0][0]] != state.regions[s[1][0]]}
    return sp._components(np.arange(len(state.triangles)), owners, cuts)


def _absorb(state):
    """Number connected panels, giving leftovers to the neighbor with the longest border."""
    area = _areas(state.points, state.triangles)
    owners = sp._edges(state.triangles)
    for _ in range(64):
        parts = _parts(state, owners)
        regions = np.empty(len(area), int)
        for k, part in enumerate(parts):
            regions[part] = k
        sizes = np.array([area[part].sum() for part in parts])
        border = None
        for k in np.argsort(sizes):
            if sizes[k] > .03 * area.sum():
                break
            border = {}
            for (a, b), sides in owners.items():
                if len(sides) == 2 and (a, b) not in state.edges:
                    i, j = regions[sides[0][0]], regions[sides[1][0]]
                    if i != j and k in (i, j):
                        other = j if i == k else i
                        border[other] = border.get(other, 0) + float(np.linalg.norm(state.points[a] - state.points[b]))
            if border:
                regions[parts[k]] = max(border, key=border.get)
                break
        state = replace(state, regions=regions)
        if not border:
            break
    return state


def _dart_tip(points, chart):
    """Aim a dart at a broad bulge, clear of the panel's free edges."""
    solid = points[chart.source]
    triangles = chart.triangles
    angles = np.zeros(len(solid))
    p = solid[triangles]
    for k in range(3):
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        np.add.at(angles, triangles[:, k], np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))
    fullness = math.tau - angles
    rim = np.concatenate(chart.boundary)
    fullness[rim] = 0
    size = float(np.linalg.norm(np.ptp(solid, axis=0)))
    gathered = np.empty(len(solid))
    for start in range(0, len(solid), 256):
        d = np.linalg.norm(solid[start:start + 256, None] - solid, axis=2)
        gathered[start:start + 256] = (np.maximum(1 - d / (size * .25), 0) * fullness).sum(axis=1)
    edge = np.linalg.norm(solid[:, None] - solid[rim], axis=2).min(axis=1)
    gathered *= np.clip(edge / (size * .12), 0, 1)
    gathered[edge < size * .05] = 0
    tip = int(gathered.argmax())
    return int(chart.source[tip]) if gathered[tip] > .05 else None


def halves(points, triangles, marked, limit, accept):
    """Try two broad sides before subdividing a coat into gores and scraps."""
    values, side = _middle_values(points, triangles)
    normals = sp.vertex_normals(points, triangles)
    for values in (values, normals @ side):
        state = _split(Cuts(points, triangles, np.zeros(len(triangles), int), set(marked), set(marked)), values)
        state = _absorb(state)
        state.edges.update(e for e, sides in sp._edges(state.triangles).items() if len(sides) == 2
                           and state.regions[sides[0][0]] != state.regions[sides[1][0]])
        for dart in range(3):
            charts = sp._flatten_panels(state.points, state.triangles, state.edges, limit)
            if charts is None or len(charts) > 8 or any(c.flat.flipped for c in charts):
                break
            weights = np.ones(sum(len(c.triangles) for c in charts))
            for _ in range(4):
                surface_relax.relax(state.points, charts, limit, balanced=True, face_weights=weights)
                if (all(sp._good_panel(c, limit) for c in charts) and sp._seam_error(charts) < .01
                        and accept(charts, state.points, state.marked)):
                    return charts, state.points, state.triangles, state.edges, state.marked
                # Spread a stubborn local error instead of cutting off its tiny face.
                errors = np.concatenate([c.flat.stretch for c in charts])
                weights *= np.clip((errors / (limit * .9))**2, 1, 4)
            bad = [c for c in charts if not sp._safe_flat(c, limit)]
            if not bad or dart == 2:
                break
            chart = max(bad, key=lambda c: c.flat.stretch.max())
            tip = _dart_tip(state.points, chart)
            if tip is None:
                break
            path = set(sp._bridge(chart, state.points, {tip}))
            if not path - state.edges:
                break
            state.edges.update(path)
    return None
