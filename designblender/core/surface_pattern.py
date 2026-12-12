# SPDX-License-Identifier: Apache-2.0
"""Cut a selected surface into ordinary, sewn garment pieces.

Original vertex numbers identify both sides of every cut. They survive the
flattening and outline fitting, so sewing never depends on nearest points.
"""

from dataclasses import dataclass
import heapq
import math

import numpy as np

from . import curves, document, drape, flatten, placement, polylines, surface_mesh, surface_panels, surface_relax

MAX_FACES = 40000  # triangulated quads: about 20,000 selected faces
MAX_PIECES = 64


class SurfaceError(ValueError):
    pass


@dataclass
class Chart:
    source: np.ndarray
    triangles: np.ndarray
    faces: np.ndarray
    boundary: list
    flat: flatten.Flat | None = None


@dataclass
class SurfacePattern:
    charts: list
    positions: np.ndarray
    seams: list
    worst_stretch: float
    mean_stretch: float
    smooth_edges: bool = True
    marked: frozenset = frozenset()
    edge_width: float = 0.
    rounded: bool = False

    def has_unsewn_marks(self):
        """A mark still shared by two faces inside a panel never opened."""
        if not self.marked:
            return False
        for chart in self.charts:
            for (a, b), sides in _edges(chart.triangles).items():
                if len(sides) == 2 and tuple(sorted((chart.source[a], chart.source[b]))) in self.marked:
                    return True
        return False


def _edges(triangles):
    owners = {}
    for i, face in enumerate(triangles):
        for k in range(3):
            a, b = int(face[k]), int(face[(k + 1) % 3])
            owners.setdefault(tuple(sorted((a, b))), []).append((i, k, a, b))
    return owners


def _components(faces, owners, cuts):
    neighbors = {int(f): [] for f in faces}
    for edge, sides in owners.items():
        if len(sides) == 2 and edge not in cuts:
            a, b = sides[0][0], sides[1][0]
            if a in neighbors and b in neighbors:
                neighbors[a].append(b)
                neighbors[b].append(a)
    result, seen = [], set()
    for f in faces:
        f = int(f)
        if f in seen:
            continue
        queue, group = [f], []
        seen.add(f)
        while queue:
            i = queue.pop()
            group.append(i)
            for j in neighbors[i]:
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
        result.append(np.array(sorted(group), int))
    return result


def _open(triangles, faces, cuts):
    """Separate vertex fans across cuts, including a slit in a single piece."""
    selected = triangles[faces]
    owners = _edges(selected)
    parent = np.arange(3 * len(selected))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for edge, sides in owners.items():
        if len(sides) != 2 or edge in cuts:
            continue
        i, k, a, b = sides[0]
        j, l, c, d = sides[1]
        if (a, b) != (d, c):
            raise SurfaceError("The selected faces have mixed normals; recalculate Outside first")
        for x, y in ((3 * i + k, 3 * j + (l + 1) % 3), (3 * i + (k + 1) % 3, 3 * j + l)):
            parent[root(x)] = root(y)
    roots = np.array([root(i) for i in range(len(parent))])
    _, first, inverse = np.unique(roots, return_index=True, return_inverse=True)
    source = selected.ravel()[first]
    local = inverse.reshape(-1, 3)
    border = [side[0][2:] for side in _edges(local).values() if len(side) == 1]
    after = {}
    for a, b in border:
        if a in after:
            raise SurfaceError("The selection touches itself at a vertex; select a manifold surface")
        after[a] = b
    loops = []
    while after:
        start = next(iter(after))
        loop, at = [], start
        while at in after:
            loop.append(at)
            at = after.pop(at)
        if at != start:
            raise SurfaceError("The selection has a broken boundary; clean the mesh first")
        loops.append(np.array(loop, int))
    return Chart(source, local, faces, loops)


def _bridge(chart, vertices, targets=None):
    """Shortest surface path joining two open boundaries; no facing assumption."""
    loops = chart.boundary
    start = set(int(v) for v in chart.source[loops[0]])
    target = ({int(v) for loop in loops[1:] for v in chart.source[loop]}
              if targets is None else set(targets))
    adjacency = {}
    for edge in _edges(chart.source[chart.triangles]):
        a, b = edge
        length = float(np.linalg.norm(vertices[a] - vertices[b]))
        adjacency.setdefault(a, []).append((b, length))
        adjacency.setdefault(b, []).append((a, length))
    distance, previous = {v: 0.0 for v in start}, {}
    queue = [(0.0, v) for v in sorted(start)]
    heapq.heapify(queue)
    while queue:
        d, v = heapq.heappop(queue)
        if d != distance[v]:
            continue
        if v in target:
            path = []
            while v not in start:
                p = previous[v]
                path.append(tuple(sorted((v, p))))
                v = p
            return path
        for w, length in adjacency[v]:
            trial = d + length
            if trial < distance.get(w, math.inf):
                distance[w], previous[w] = trial, v
                heapq.heappush(queue, (trial, w))
    raise SurfaceError("Could not find a cut between the surface boundaries")


def _triangulate_polygon(polygon, positions):
    """Remove broad ears first, retaining collinear boundary samples."""
    left = list(range(len(polygon)))
    result = []
    points = positions[polygon]
    reference = np.linalg.norm(np.cross(points - points[0], np.roll(points, -1, axis=0) - points[0]).sum(axis=0))
    tolerance = reference * 1e-8
    while len(left) > 3:
        choices = []
        for k in range(len(left)):
            triangle = [left[k - 1], left[k], left[(k + 1) % len(left)]]
            p = points[triangle]
            area = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
            rest = points[left[:k] + left[k + 1:]]
            rest_area = np.linalg.norm(np.cross(rest - rest[0], np.roll(rest, -1, axis=0) - rest[0]).sum(axis=0))
            if area > tolerance and rest_area > tolerance:
                quality = area / max(np.sum((p - np.roll(p, 1, axis=0))**2), 1e-30)
                choices.append((quality, k, triangle))
        if not choices:
            raise SurfaceError("A cut made a zero-area corner; mark a seam away from that corner")
        _, k, triangle = max(choices)
        result.append(triangle)
        left.pop(k)
    return result + [left]


def _dart_tip(chart, positions, limit):
    """A concentrated bend needs a cut through its tip, as a dart does."""
    vertices = positions[chart.source]
    triangles = chart.triangles
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    angles = np.zeros(len(vertices))
    for k, (u, v) in enumerate(((b - a, c - a), (c - b, a - b), (a - c, b - c))):
        value = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.sum(u * v, axis=1))
        np.add.at(angles, triangles[:, k], value)
    curvature = np.maximum(2 * np.pi - angles, 0)
    for loop in chart.boundary:
        curvature[loop] = 0
    tip = int(curvature.argmax())
    return int(chart.source[tip]) if curvature[tip] > max(.1, limit * math.tau * .7) else None


def _cut_field(positions, triangles, regions, cuts, explicit, distance, active=None, *, snap=True):
    """Split the whole region on a continuous field, through triangle interiors."""
    distance = distance.copy()
    scale = float(np.ptp(positions[np.unique(triangles)], axis=0).max())
    edges = np.array(list(_edges(triangles)), int)
    epsilon = np.median(np.abs(distance[edges[:,0]]-distance[edges[:,1]])) * .08
    distance[np.abs(distance) < max(epsilon if snap else 0, scale * 1e-8)] = 0
    own = np.ones(len(triangles), bool) if active is None else active
    available = {e for e in _edges(triangles[own])}
    crossing = np.array([e for e in edges if tuple(e) in available and distance[e[0]] * distance[e[1]] < 0], int).reshape(-1, 2)
    stride = int(regions.max()) + 1
    if not len(crossing):
        return positions, triangles, regions + stride * own * (distance[triangles].mean(axis=1) > 0), cuts, explicit
    fraction = distance[crossing[:, 0]] / (distance[crossing[:, 0]] - distance[crossing[:, 1]])
    extra = positions[crossing[:, 0]] + fraction[:, None] * (positions[crossing[:, 1]] - positions[crossing[:, 0]])
    new = {tuple(edge): len(positions) + k for k, edge in enumerate(crossing)}
    positions = np.r_[positions, extra]
    updated_cuts, updated_explicit = set(), set()
    for edge in cuts:
        parts = ((tuple(sorted((edge[0], new[edge]))), tuple(sorted((new[edge], edge[1]))))
                 if edge in new else (edge,))
        updated_cuts.update(parts)
        if edge in explicit:
            updated_explicit.update(parts)
    split = own & (distance[triangles].min(axis=1) < 0) & (distance[triangles].max(axis=1) > 0)
    neighbors = np.array([not own[i] and any(tuple(sorted((int(face[k]), int(face[(k + 1) % 3])))) in new for k in range(3))
                          for i, face in enumerate(triangles)], bool)
    keep = ~(split | neighbors)
    faces = [triangles[keep]]
    labels = [regions[keep] + stride * own[keep] * (distance[triangles[keep]].mean(axis=1) > 0)]
    for index in np.flatnonzero(neighbors):
        face = triangles[index]
        polygon = []
        for k in range(3):
            a, b = int(face[k]), int(face[(k + 1) % 3])
            polygon.append(a)
            edge = tuple(sorted((a, b)))
            if edge in new:
                polygon.append(new[edge])
        for corners in _triangulate_polygon(polygon, positions):
            faces.append(np.array([[polygon[k] for k in corners]], int))
            labels.append(np.array([regions[index]], int))
    for index in np.flatnonzero(split):
        face = triangles[index]
        for positive in (False, True):
            polygon = []
            for k in range(3):
                a, b = int(face[k]), int(face[(k + 1) % 3])
                if (distance[a] >= 0 if positive else distance[a] <= 0):
                    polygon.append(a)
                edge = tuple(sorted((a, b)))
                if edge in new:
                    polygon.append(new[edge])
            for corners in _triangulate_polygon(polygon, positions):
                faces.append(np.array([[polygon[k] for k in corners]], int))
                labels.append(np.array([regions[index] + stride * positive], int))
    return positions, np.concatenate(faces), np.concatenate(labels), updated_cuts, updated_explicit


def _rim_field(vertices, body_triangles, selected, loop):
    """Positive where most nearby faces are selected; its zero line halves zigzags."""
    near = np.isin(body_triangles, loop).any(axis=1)
    near = np.isin(body_triangles, body_triangles[near]).any(axis=1)
    faces = body_triangles[near]
    p = vertices[faces]
    sign = np.where([tuple(sorted(f)) in selected for f in faces], 1., -1.)
    value, total = np.zeros(len(vertices)), np.zeros(len(vertices))
    for k in range(3):
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1))
        np.add.at(value, faces[:, k], angle * sign)
        np.add.at(total, faces[:, k], angle)
    value /= np.maximum(total, 1e-30)
    a, b = np.array(list(_edges(faces)), int).T
    weight = 1 / np.maximum(np.linalg.norm(vertices[a] - vertices[b], axis=1), 1e-30)
    degree = np.maximum(np.bincount(np.r_[a, b], np.r_[weight, weight], minlength=len(vertices)), 1e-30)
    for _ in range(3):
        around = np.bincount(np.r_[a, b], np.r_[weight * value[b], weight * value[a]], minlength=len(vertices))
        value = np.where(total > 0, (value + around / degree) / 2, value)
    return value


def _jagged(points, normals):
    """Repeated zigzags turn a full circle in both directions on the surface."""
    d = np.roll(points, -1, axis=0) - points
    before = np.roll(d, 1, axis=0)
    d, before = (e - (e * normals).sum(axis=1)[:, None] * normals for e in (d, before))
    turn = np.arctan2((np.cross(before, d) * normals).sum(axis=1), (before * d).sum(axis=1))
    back = min(turn[turn > 0].sum(), -turn[turn < 0].sum())
    return back > math.tau


def _draw_tight(points, on_edges, ends, loops):
    """Slide a new rim along the edges it crosses, like a thread pulled straight."""
    a, d = points[ends[:, 0]], points[ends[:, 1]] - points[ends[:, 0]]
    size = np.maximum((d**2).sum(axis=1), 1e-30)
    place = {int(v): k for k, v in enumerate(on_edges)}
    for _ in range(12):
        for loop in loops:
            own = np.array([place.get(int(v), -1) for v in loop])
            target = (np.roll(points[loop], 1, axis=0) + np.roll(points[loop], -1, axis=0)) / 2
            k = own[own >= 0]
            t = np.clip(((target[own >= 0] - a[k]) * d[k]).sum(axis=1) / size[k], .08, .92)
            points[on_edges[k]] = (points[on_edges[k]] + a[k] + t[:, None] * d[k]) / 2


def _fair_selection(vertices, triangles, normals, loops, seams, body_triangles, width):
    """Replace stair-step rims with sections or smooth lines on the real body."""
    body_edges = _edges(body_triangles)
    fixed = {v for e, sides in body_edges.items() if len(sides) == 1 for v in e}
    fixed.update(v for edge in seams for v in edge)
    original = vertices
    shape = sum(1 + len(_open(triangles, faces, set()).boundary)
                for faces in _components(np.arange(len(triangles)), _edges(triangles), set()))
    for loop in loops:
        if set(map(int, loop)) & fixed:
            continue
        rim = original[loop]
        center = rim.mean(axis=0)
        _, _, axes = np.linalg.svd(rim - center, full_matrices=False)
        normal = axes[-1]
        distance = (vertices - center) @ normal
        planar = len(loop) >= 24 and np.abs(distance[loop]).max() <= width * .95
        if planar and np.std(distance[loop]) < width * .12:
            continue
        near = np.isin(body_triangles, loop).any(axis=1)
        if np.isin(body_triangles[near], list(fixed)).any():
            continue
        selected = {tuple(sorted(f)) for f in triangles}
        reach = width
        if planar:
            inside = float(np.median((vertices[triangles].mean(axis=1) - center) @ normal))
            if inside < 0:
                distance *= -1
        else:
            # Corners and gentle curves stay. Only a rim that keeps turning back is a zigzag.
            if not _jagged(rim, normals[loop]):
                continue
            distance = _rim_field(vertices, body_triangles, selected, loop)
            local = vertices[body_triangles[near]]
            reach = max(width, .6 * float(np.linalg.norm(local - np.roll(local, 1, axis=1), axis=2).max()))
        extra = body_triangles[near & np.array([tuple(sorted(f)) not in selected for f in body_triangles])]
        available = np.r_[triangles, extra]
        active = np.isin(available, loop).any(axis=1)
        labels = (~active).astype(int)
        try:
            p, t, regions, _, _ = _cut_field(vertices, available, labels, set(seams), set(seams),
                                             distance, active, snap=False)
            t = t[regions > 0]
            charts = [_open(t, component, set()) for component in _components(np.arange(len(t)), _edges(t), set())]
        except SurfaceError:
            continue
        loops_now = [c.source[l] for c in charts for l in c.boundary]
        if not planar and len(charts) + len(loops_now) != shape:
            continue
        edges = np.array(list(_edges(available)), int)
        a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
        d = b - a
        ends = []
        for point in p[len(vertices):]:
            fraction = np.clip(((point - a) * d).sum(axis=1) / np.maximum((d**2).sum(axis=1), 1e-30), 0, 1)
            ends.append(edges[np.linalg.norm(point - a - fraction[:, None] * d, axis=1).argmin()])
        ends = np.array(ends, int).reshape(-1, 2)
        new = np.arange(len(vertices), len(p))
        if not planar:
            p = p.copy()
            _draw_tight(p, new, ends, [l for l in loops_now if (l >= len(vertices)).any()])
        border = np.concatenate(loops_now)
        changed = border[(np.abs((p[border] - center) @ normal) < width * 1e-6) if planar else border >= len(vertices)]
        if not len(changed):
            continue
        a, b = rim, np.roll(rim, -1, axis=0)
        d = b - a
        points = p[changed]
        fraction = np.clip(np.einsum('ijk,jk->ij', points[:, None] - a, d) / (d**2).sum(axis=1), 0, 1)
        closest = a + fraction[:, :, None] * d
        if np.linalg.norm(points[:, None] - closest, axis=2).min(axis=1).max() > reach:
            continue
        if len(new):
            a, d = p[ends[:, 0]], p[ends[:, 1]] - p[ends[:, 0]]
            fraction = (((p[new] - a) * d).sum(axis=1) / np.maximum((d**2).sum(axis=1), 1e-30))[:, None]
            added = normals[ends[:, 0]] * (1 - fraction) + normals[ends[:, 1]] * fraction
            added /= np.maximum(np.linalg.norm(added, axis=1)[:, None], 1e-30)
            normals = np.r_[normals, added]
        vertices, triangles = p, t
    return vertices, triangles, normals


def vertex_normals(vertices, triangles):
    """Smooth angle-weighted normals, independent of quad triangulation."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    normals = np.zeros_like(vertices)
    face = np.cross(b - a, c - a)
    face /= np.maximum(np.linalg.norm(face, axis=1)[:, None], 1e-30)
    for k, (u, v) in enumerate(((b - a, c - a), (c - b, a - b), (a - c, b - c))):
        angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.sum(u * v, axis=1))
        np.add.at(normals, triangles[:, k], angle[:, None] * face)
    lengths = np.linalg.norm(normals, axis=1)
    return normals / np.maximum(lengths[:, None], 1e-30)


def _safe_flat(chart, limit):
    flat = chart.flat
    if flat.flipped or flat.stretch.max() > limit:
        return False
    loops = [flat.points[loop] for loop in chart.boundary]
    if any(flatten.outline_crosses(loop) for loop in loops):
        return False
    for i, loop in enumerate(loops):
        for other in loops[:i]:
            if polylines.collide(np.r_[loop, loop[:1]], np.r_[other, other[:1]]):
                return False
    return True



def _flatten_panels(positions, triangles, cuts, limit):
    charts = []
    for faces in _components(np.arange(len(triangles)), _edges(triangles), cuts):
        chart = _open(triangles, faces, cuts)
        if not chart.boundary:
            return None
        # A planar hole needs no joining seam.
        points = positions[chart.source[chart.triangles]]
        face_normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        spread = np.linalg.norm(face_normal.sum(axis=0)) / max(np.linalg.norm(face_normal, axis=1).sum(), 1e-30)
        if len(chart.boundary) > 1 and spread > .35:
            try:
                chart.flat = flatten.flatten(positions[chart.source], chart.triangles, accuracy=.001)
                if _safe_flat(chart, min(limit, .001)):
                    charts.append(chart)
                    continue
            except flatten.FlattenError:
                pass
        local_cuts = cuts.copy()
        for _ in range(32):
            if len(chart.boundary) <= 1:
                break
            path = set(_bridge(chart, positions))
            if not path - local_cuts:
                return None
            local_cuts.update(path)
            chart = _open(triangles, faces, local_cuts)
        if len(chart.source) - len(_edges(chart.triangles)) + len(faces) != 1:
            raise SurfaceError("The surface has a handle; mark a seam across the handle or select a smaller patch")
        try:
            chart.flat = flatten.flatten(positions[chart.source], chart.triangles, accuracy=min(.001, limit / 10))
            tip = _dart_tip(chart, positions, limit)
            if tip is not None and not _safe_flat(chart, limit):
                trial = _open(triangles, faces, local_cuts | set(_bridge(chart, positions, {tip})))
                trial.flat = flatten.flatten(positions[trial.source], trial.triangles, accuracy=.001)
                if _safe_flat(trial, limit):
                    chart = trial
        except flatten.FlattenError as error:
            raise SurfaceError(str(error)) from error
        charts.append(chart)
    return charts


def _panel_outline(chart):
    # A sewn dart is an opening in a panel, not a branch of its outer shape.
    loop = chart.boundary[0]
    edges = {}
    for a, b in zip(loop, np.roll(loop, -1)):
        key = tuple(sorted((int(chart.source[a]), int(chart.source[b]))))
        edges.setdefault(key, []).append((int(a), int(b)))
    dart = {v for sides in edges.values() if len(sides) == 2 for side in sides for v in side}
    outside = np.array([v for v in loop if v not in dart], int)
    return chart.flat.points[outside if len(outside) >= 3 else loop]


def _good_panel(chart, limit):
    return _safe_flat(chart, limit) and surface_panels.good_shape(_panel_outline(chart))


def _seam_error(charts):
    lengths = {}
    for chart in charts:
        for loop in chart.boundary:
            for a, b in zip(loop, np.roll(loop, -1)):
                key = tuple(sorted((int(chart.source[a]), int(chart.source[b]))))
                lengths.setdefault(key, []).append(float(np.linalg.norm(chart.flat.points[a] - chart.flat.points[b])))
    return max((abs(a - b) / max(min(a, b), 1e-20) for values in lengths.values()
                if len(values) == 2 for a, b in [values]), default=0.)


def _panel_score(charts, limit):
    return max(c.flat.stretch.max() / limit
               + 3 * c.flat.flipped
               + 2 * (not surface_panels.good_shape(_panel_outline(c)))
               + 2 * flatten.outline_crosses(c.flat.points[c.boundary[0]]) for c in charts)


def _sew_score(charts, positions, symmetry=()):
    """Count pieces, with extra cost for scraps and complicated outlines."""
    outlines = [_panel_outline(c) for c in charts]
    areas = np.array([abs(np.cross(p, np.roll(p, -1, axis=0)).sum()) / 2 for p in outlines])
    typical = max(float(np.median(areas)), 1e-30)
    scraps = np.maximum(0, 1 - areas / (typical * .2)).sum()
    turning = sum(max(0, surface_panels.shape(p)[2] / math.tau - 1) for p in outlines)
    centers = np.array([positions[c.source].mean(axis=0) for c in charts])
    size = max(float(np.linalg.norm(np.ptp(centers, axis=0))), 1e-30)
    mismatch = 0.
    for center, axis in symmetry:
        reflected = centers - 2 * ((centers - center) @ axis)[:, None] * axis
        distance = np.linalg.norm(reflected[:, None] - centers, axis=2) / size
        difference = np.abs(areas[:, None] - areas) / np.maximum(areas[:, None], areas)
        mismatch += float(((distance + difference).min(axis=1) * areas).sum() / areas.sum())
    return len(charts) + 4 * scraps + .15 * turning + 2 * mismatch


def _paired(charts):
    boundary = {}
    for i, chart in enumerate(charts):
        for loop in chart.boundary:
            for a, b in zip(loop, np.roll(loop, -1)):
                key = tuple(sorted((int(chart.source[a]), int(chart.source[b]))))
                boundary.setdefault(key, []).append((i, int(a), int(b)))
    return [sides for sides in boundary.values() if len(sides) == 2]


def _plan(positions, triangles, cuts, limit, geometry, rounded=False, accept=None, fallbacks=False, refine=True):
    exact = _flatten_panels(positions, triangles, cuts, min(limit, .001))
    if (exact is not None and all(_safe_flat(c, min(limit, .001)) for c in exact)
            and (accept is None or accept(exact, positions, cuts))):
        return exact, positions, triangles, cuts, cuts.copy()
    active = np.ones(len(triangles), bool)
    if cuts and exact is not None:
        # Keep good marked panels before joint relaxation can pull on them.
        for chart in exact:
            if _safe_flat(chart, limit):
                active[chart.faces] = False
        if not active.any():
            active[:] = True
    if cuts and exact is not None and not any(c.flat.flipped for c in exact):
        surface_relax.relax(positions, exact, limit)
        if (all(_good_panel(c, limit) for c in exact) and _seam_error(exact) < .01
                and (accept is None or accept(exact, positions, cuts))):
            return exact, positions, triangles, cuts, cuts.copy()
    source = _open(triangles, np.flatnonzero(active), cuts)
    loops = [geometry[source.source[loop]] for loop in source.boundary]
    frame = surface_panels._rounded_frame if rounded else surface_panels.frame
    center, axes, openings = frame(geometry[np.unique(triangles[active])], loops)
    axis, wide, thin = axes

    def good(chart, regions):
        # Marked narrow bands are intentional; only new panels need a shape check.
        return (_safe_flat(chart, limit) and (np.all(regions[chart.faces] < 0)
                or surface_panels.good_shape(_panel_outline(chart))))

    def plane(normal, offset=0.):
        return lambda p, t: (p - center) @ normal - offset

    primary = plane(thin)
    secondary = plane(wide)
    plans = []
    if not loops:
        # Opposite ends anchor a complete family of longitudinal gores.
        cloud = positions[np.unique(triangles[active])]
        ends = cloud[[np.argmin(cloud @ axis), np.argmax(cloud @ axis)]]
        pole = ends[1] - ends[0]
        pole /= np.linalg.norm(pole)
        across = wide - pole * (wide @ pole)
        across /= np.linalg.norm(across)
        around = np.cross(pole, across)
        middle = ends.mean(axis=0)
        fields = [lambda p, t, n=n: (p - middle) @ n
                  for n in (across, around, (across + around) / 2**.5, (across - around) / 2**.5)]
        plans.append((fields, None))
        plans.append(([plane(n) for n in axes], None))
    elif len(loops) == 1:
        rim = loops[0]
        _, _, rim_axes = np.linalg.svd(rim - rim.mean(axis=0), full_matrices=False)
        plans.extend([([primary], None), ([plane(rim_axes[0]), plane(rim_axes[1])], None)])
    else:
        if len(loops) == 2:
            lengths = [np.linalg.norm(rim - np.roll(rim, 1, axis=0), axis=1).sum() for rim in loops]
            small, large = np.argsort(lengths)
            if lengths[large] > lengths[small] * (1.4 if rounded else 2):
                rim = loops[small]
                _, _, rim_axes = np.linalg.svd(rim - rim.mean(axis=0), full_matrices=False)
                normal = rim_axes[-1]
                target = openings[small] * .35 + openings[large] * .65
                plans.append(([primary, plane(normal, (target - center) @ normal)], None))
                if rounded:
                    for fraction in (.45, .55, .25):
                        target = openings[small] * fraction + openings[large] * (1 - fraction)
                        plans.append(([primary, plane(normal, (target - center) @ normal)], None))
        if len(loops) == 2:
            plans.append(([primary], None))
            plans.append(([secondary], None))
        if len(loops) == 4:
            if rounded:
                heights = [(rim - center) @ axis for rim in loops]
                span = float(np.ptp((geometry[np.unique(triangles[active])] - center) @ axis))
                middle = sorted(range(4), key=lambda i: float(np.mean(heights[i])))[1:3]
                shoulder = min(float(heights[i].min()) for i in middle)
                for offset in (0., -.04, .04):
                    plans.append(([primary, secondary, plane(axis, shoulder + span * offset)], "shoulders"))
            height = (openings - center) @ axis
            groups = []
            for k in np.argsort(height):
                if groups and height[k] - height[groups[-1][-1]] < np.ptp(height) * .15:
                    groups[-1].append(k)
                else:
                    groups.append([k])
            middle = np.array([openings[g].mean(axis=0) for g in groups])
            h = (middle - center) @ axis
            curved = []
            for normal in (thin, wide):
                coefficients = np.polyfit(h, (middle - center) @ normal, min(2, len(h) - 1))
                curved.append(lambda p, t, n=normal, c=coefficients:
                              (p - center) @ n - np.polyval(c, (p - center) @ axis))
            plans.append((curved, None))
        plans.append(([primary, secondary], None))
        if len(loops) == 3:
            # A short yoke releases the saddle without making narrow gussets.
            cloud = positions[np.unique(triangles[active])] - center
            width = np.ptp(cloud @ wide)
            middle = np.abs(cloud @ wide) < width * .04
            height = float(np.min(cloud[middle] @ axis)) + float(np.ptp(cloud @ axis)) * .05
            plans.append(([primary, secondary, plane(axis, height)], "yoke"))
        if len(loops) == 4:
            span = float(np.ptp((geometry[np.unique(triangles[active])] - center) @ axis))
            plans.extend([([primary, plane(axis, span * fraction)], None) for fraction in (.2, .1)])
        plans.append(([lambda p, t: vertex_normals(p, t) @ thin, secondary], None))
    plans.append(([plane(wide), plane(thin), plane((wide + thin) / 2**.5), plane((wide - thin) / 2**.5)], None))
    best, best_score = None, math.inf
    candidates = []
    work = len(triangles)
    budget = 16000 if limit <= .05 else 32000 if rounded else math.inf
    for fields, kind in plans:
        if work >= budget and best is not None:
            break
        p, t, c, explicit = positions, triangles, cuts.copy(), cuts.copy()
        regions = np.where(active, 0, -1)
        try:
            for field in fields:
                p, t, regions, c, explicit = _cut_field(p, t, regions, c, explicit,
                                                       field(p, t), regions >= 0)
            if kind == "yoke":
                regions = np.where(regions >= 4, 8 + regions % 2, regions)
            if kind == "shoulders":
                regions = np.where((regions >= 0) & (regions < 4), regions % 2, regions)
            c.update(edge for edge, sides in _edges(t).items() if len(sides) == 2
                     and regions[sides[0][0]] != regions[sides[1][0]])
            charts = _flatten_panels(p, t, c, limit)
            work += len(t)
            if charts is None:
                continue
            if len(charts) > MAX_PIECES:
                continue
            if not any(ch.flat.flipped for ch in charts):
                if not all(_safe_flat(ch, limit) for ch in charts) or _seam_error(charts) > .005:
                    surface_relax.relax(p, charts, limit)
                if (all(good(ch, regions) for ch in charts) and _seam_error(charts) < .01
                        and (accept is None or accept(charts, p, explicit))):
                    return charts, p, t, c, explicit
            score = _panel_score(charts, limit) + (len(charts) * .15 if rounded else 0)
            candidates.append((score, (charts, p, t, c, regions, explicit)))
            if score < best_score:
                best, best_score = (charts, p, t, c, regions, explicit), score
        except flatten.FlattenError:
            continue
    if best is None:
        raise SurfaceError(f"This surface needs more than {MAX_PIECES} pieces at {limit * 100:g}% stretch; mark simpler seams")
    refinements = min(MAX_PIECES, 12) if rounded or limit <= .05 else MAX_PIECES
    choices = sorted(candidates, key=lambda item: item[0])[:4] if fallbacks else [(best_score, best)]
    for _, (charts, p, t, c, regions, explicit) in choices if refine else ():
        # Refine a planned panel, retaining every earlier seam. Never join scraps.
        for _ in range(refinements):
            bad = [ch for ch in charts if not good(ch, regions)]
            if not bad and _seam_error(charts) < .01:
                if accept is None or accept(charts, p, explicit):
                    return charts, p, t, c, explicit
                # Try the next family before adding cuts to a refused outline.
                break
            if not bad:
                bad = charts
            if len(charts) >= MAX_PIECES:
                break
            if work + len(t) > budget:
                break
            work += len(t)
            chart = max(bad, key=lambda ch: _panel_score([ch], limit))
            cloud = p[chart.source]
            _, _, local_axes = np.linalg.svd(cloud - cloud.mean(axis=0), full_matrices=False)
            bad_shape = not surface_panels.good_shape(_panel_outline(chart))
            normal = local_axes[0] if bad_shape else local_axes[1]
            offset = float(np.median(cloud @ normal))
            active = np.zeros(len(t), bool)
            active[chart.faces] = True
            previous_faces, previous_cuts = t, c.copy()
            p, t, regions, c, explicit = _cut_field(p, t, regions, c, explicit, p @ normal - offset, active)
            c.update(edge for edge, sides in _edges(t).items() if len(sides) == 2
                     and regions[sides[0][0]] != regions[sides[1][0]])
            charts = _flatten_panels(p, t, c, limit)
            if charts is None:
                break
            if not any(ch.flat.flipped for ch in charts):
                surface_relax.relax(p, charts, limit)
            # Stop only if the next choice would repeat this same unchanged cut.
            if np.array_equal(t, previous_faces) and c == previous_cuts:
                bad = [ch for ch in charts if not good(ch, regions)]
                if (not bad and _seam_error(charts) < .01
                        and (accept is None or accept(charts, p, explicit))):
                    return charts, p, t, c, explicit
                following = max(bad or charts, key=lambda ch: _panel_score([ch], limit))
                if (np.array_equal(following.faces, chart.faces)
                        and (not surface_panels.good_shape(_panel_outline(following))) == bad_shape):
                    break
    raise SurfaceError(f"Stopped the panel search at {limit * 100:g}% stretch; mark simpler seams or select a smaller region")


def build(vertices, triangles, seams=(), ease=.015, max_stretch=.1, normals=None, *, smooth_edges=True,
          body_triangles=None, collision_gap=0.):
    """Cut and flatten a manifold selection in evaluated world meters.

    `seams` contains original vertex pairs, `normals` may come from the whole
    source mesh. `collision_gap` is placement room, excluded from the rounded
    plan's metric. The source arrays are never changed.
    """
    vertices, triangles = np.asarray(vertices, float), np.asarray(triangles, int)
    if not len(triangles):
        raise SurfaceError("Select some faces in Edit Mode first")
    if len(triangles) > MAX_FACES:
        raise SurfaceError("Select at most 20,000 quad faces (40,000 triangles); use a simpler copy for a larger mesh")
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or triangles.ndim != 2 or triangles.shape[1] != 3
            or triangles.min() < 0 or triangles.max() >= len(vertices)):
        raise SurfaceError("The selected surface has invalid coordinates or faces")
    if not 0 <= ease or not .0001 <= max_stretch <= .5 or not np.isfinite([ease, max_stretch]).all():
        raise SurfaceError("Ease must be positive and Max Stretch must be between 0.01% and 50%")
    if not np.isfinite(collision_gap) or not 0 <= collision_gap <= ease:
        raise SurfaceError("The collision gap must be between zero and Ease")
    owners = _edges(triangles)
    source_edges = np.array(list(owners), int)
    edge_width = float(np.median(np.linalg.norm(vertices[source_edges[:, 1]] - vertices[source_edges[:, 0]], axis=1)))
    if any(len(sides) > 2 for sides in owners.values()):
        raise SurfaceError("The selection has non-manifold edges; select a single surface without internal faces")
    # Check mixed winding and pinched vertex fans before adding any cuts.
    initial = _components(np.arange(len(triangles)), owners, set())
    seen_vertices = set()
    for faces in initial:
        chart = _open(triangles, faces, set())
        used_here = set(map(int, chart.source))
        if len(used_here) != len(chart.source) or used_here & seen_vertices:
            raise SurfaceError("The selection has a non-manifold vertex; separate or clean the touching surfaces")
        seen_vertices.update(used_here)
    normals = vertex_normals(vertices, triangles) if normals is None else np.asarray(normals, float)
    if normals.shape != vertices.shape or not np.isfinite(normals).all():
        raise SurfaceError("The source has invalid normals; recalculate Outside first")
    used = np.unique(triangles)
    if (np.linalg.norm(normals[used], axis=1) < .1).any():
        raise SurfaceError("The source has opposing or zero normals; clean the mesh first")
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-30)
    # Move the private boundary on the source, within one face width.
    geometry = vertices
    source_vertices, source_triangles = vertices, triangles
    if smooth_edges:
        loops = [chart.source[loop] for faces in initial
                 for chart in [_open(triangles, faces, set())] for loop in chart.boundary]
        # Keep exact non-planar developments unchanged.
        planar = np.linalg.matrix_rank(vertices[used] - vertices[used].mean(axis=0), tol=np.ptp(vertices[used]) * 1e-8) < 3
        angles = np.zeros(len(vertices))
        p = vertices[triangles]
        for k in range(3):
            a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
            np.add.at(angles, triangles[:, k], np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))
        interior = np.ones(len(vertices), bool)
        interior[np.concatenate(loops) if loops else []] = False
        interior &= angles > 0
        curvature = np.abs(angles[interior] - math.tau)
        developable = np.sort(curvature)[:-4].sum() < .05
        if planar or not developable:
            fixed = (() if body_triangles is None else
                     {v for e, sides in _edges(body_triangles).items() if len(sides) == 1 for v in e})
            if body_triangles is not None and not planar:
                original_count = len(vertices)
                vertices, triangles, normals = _fair_selection(vertices, triangles, normals, loops, seams,
                                                                body_triangles, edge_width)
                initial = _components(np.arange(len(triangles)), _edges(triangles), set())
                loops = [chart.source[loop] for faces in initial
                         for chart in [_open(triangles, faces, set())] for loop in chart.boundary]
                fixed = set(fixed) | {int(v) for loop in loops if (loop >= original_count).any() for v in loop}
                used = np.unique(triangles)
            geometry = surface_panels.smooth_boundary(vertices, triangles, normals, loops, seams, fixed)
    positions = geometry + ease * normals
    cuts = {tuple(sorted(map(int, edge))) for edge in seams}
    protected = {v for edge in cuts for v in edge}
    positions, triangles = surface_mesh.coarsen(positions, triangles, protected)
    owners = _edges(triangles)
    charts, pieces_faces, marked_edges = [], [], set()
    rounded_used = False
    # Plan across marked seams together, so later cuts split both copies alike.
    for component in _components(np.arange(len(triangles)), owners, set()):
        selected = triangles[component]
        source_faces = source_triangles[np.isin(source_triangles, selected).any(axis=1)]
        coarse = surface_mesh._coarse(source_vertices, source_faces)
        symmetry = surface_panels._symmetries(geometry[np.unique(selected)]) if coarse else ()

        def acceptable(charts, points, marked):
            trial = SurfacePattern(charts, points, _paired(charts), 0., 0., smooth_edges,
                                   frozenset(marked), edge_width)
            try:
                add_to_garment(document.new_garment("Surface"), trial)
                return True
            except (document.DocumentError, SurfaceError):
                return False

        plain, failure = None, None
        try:
            plain = _plan(positions, selected, cuts, max_stretch, geometry,
                          accept=acceptable if coarse else None, refine=not coarse)
        except SurfaceError as error:
            failure = error
        poor = plain is None
        if plain is not None and coarse and max(c.flat.stretch.max() for c in plain[0]) > .001:
            score = _sew_score(plain[0], plain[1], symmetry)
            poor = len(plain[0]) > 8 or score > len(plain[0]) + 1
        chosen = plain
        if plain is not None and not coarse and _sew_score(plain[0], plain[1]) > len(plain[0]) + 1:
            from . import surface_tailor
            try:
                fitted, refined, marked = surface_mesh.even(positions, selected, cuts)
                retry = surface_tailor.halves(fitted, refined, marked, max_stretch, acceptable)
                if retry is not None and _sew_score(retry[0], retry[1]) < _sew_score(plain[0], plain[1]):
                    chosen = retry
            except (SurfaceError, flatten.FlattenError):
                pass
        if coarse and poor:
            center, axes = surface_mesh._frame(geometry, np.unique(selected))
            local = (geometry - center) @ axes.T
            size_unit = float(np.linalg.norm(np.ptp(local[np.unique(selected)], axis=0)))
            local = np.round(local / size_unit, 12) * size_unit
            from . import surface_tailor
            retry = None
            try:
                rounded, refined, directions, marked, size = surface_mesh._rounded(local, selected, normals @ axes.T, cuts)
                retry = _plan(rounded + (ease - collision_gap) * directions, refined, marked,
                              max_stretch, rounded, rounded=True, accept=acceptable)
            except SurfaceError as error:
                failure = error
            if retry is None or _sew_score(retry[0], retry[1]) > min(8, len(retry[0]) + 1):
                try:
                    rounded, refined, directions, marked, body_size = surface_mesh._rounded(
                        local, selected, normals @ axes.T, cuts, round_rims=smooth_edges)
                    fitted = rounded + (ease - collision_gap) * directions
                    fitted, refined, marked = surface_mesh.even(fitted, refined, marked)
                    broad = surface_tailor.halves(fitted, refined, marked, max_stretch, acceptable)
                    if broad is not None and (retry is None or _sew_score(broad[0], broad[1]) < _sew_score(retry[0], retry[1])):
                        retry, size = broad, body_size
                except (SurfaceError, flatten.FlattenError):
                    pass
            try:
                if retry is None:
                    raise failure
                planned, fitted, faces, _, marked = retry
                if any(flatten.distortion(fitted[c.source], c.triangles, c.flat.points * size)[0].max() > max_stretch
                       for c in planned):
                    surface_relax.relax(fitted, planned, max_stretch, scale=size)
                for chart in planned:
                    points = chart.flat.points * size
                    error, mean, flipped = flatten.distortion(fitted[chart.source], chart.triangles, points)
                    chart.flat = flatten.Flat(points, error, mean, flipped)
                if (all(_good_panel(chart, max_stretch) for chart in planned) and _seam_error(planned) < .01
                        and acceptable(planned, fitted, marked)
                        and (plain is None or _sew_score(planned, fitted @ axes + center, symmetry)
                             < _sew_score(plain[0], plain[1], symmetry))):
                    rounded_used = True
                    # Keep earlier components and source vertex numbers intact.
                    shift = len(positions)
                    for chart in planned:
                        chart.source = chart.source + shift
                    fitted = fitted @ axes + center
                    positions = np.r_[positions, fitted]
                    faces = faces + shift
                    marked = {tuple(v + shift for v in edge) for edge in marked}
                    chosen = planned, positions, faces, set(), marked
            except SurfaceError as error:
                failure = error
        if chosen is None:
            if not coarse:
                raise failure
            chosen = _plan(positions, selected, cuts, max_stretch, geometry,
                           accept=acceptable, fallbacks=True)
        planned, positions, faces, _, marked = chosen
        charts.extend(planned)
        pieces_faces.append(faces)
        marked_edges.update(marked)
    triangles = np.concatenate(pieces_faces)
    if len(charts) > MAX_PIECES:
        raise SurfaceError(f"This surface needs more than {MAX_PIECES} pieces at {max_stretch * 100:g}% stretch; select a smaller patch or mark simpler seams")
    # Align local +Y with the longest direction on the selected surface.
    cloud = positions[used]
    _, _, axes = np.linalg.svd(cloud - cloud.mean(axis=0), full_matrices=False)
    grain = axes[0]
    for chart in charts:
        solid = positions[chart.source]
        uv = chart.flat.points
        gradient = np.linalg.lstsq(solid - solid.mean(axis=0), uv - uv.mean(axis=0), rcond=None)[0]
        _, spread, local_axes = np.linalg.svd(solid - solid.mean(axis=0), full_matrices=False)
        direction = local_axes[0] if spread[0] > 1.5 * spread[1] else grain
        if direction @ grain < 0:
            direction = -direction
        along = direction @ gradient
        if np.linalg.norm(along) < .1:
            _, _, flat_axes = np.linalg.svd(uv - uv.mean(axis=0), full_matrices=False)
            along = flat_axes[0]
        angle = math.pi / 2 - math.atan2(along[1], along[0])
        c, s = math.cos(angle), math.sin(angle)
        chart.flat.points = (uv - uv.mean(axis=0)) @ np.array([[c, s], [-s, c]])
        chart.boundary.sort(key=lambda loop: -abs(np.sum(np.cross(chart.flat.points[loop], np.roll(chart.flat.points[loop], -1, axis=0)))))
    paired = _paired(charts)
    all_errors = np.concatenate([c.flat.stretch for c in charts])
    areas = []
    for chart in charts:
        a, b, c = (positions[chart.source[chart.triangles[:, k]]] for k in range(3))
        areas.append(np.linalg.norm(np.cross(b - a, c - a), axis=1))
    area = np.concatenate(areas)
    return SurfacePattern(charts, positions, paired, float(all_errors.max()),
                          float(all_errors @ area / area.sum()), smooth_edges, frozenset(marked_edges), edge_width, rounded_used)


def _fit(points, tolerance):
    """One straight or cubic segment, or None when it needs another knot."""
    p = np.asarray(points, float)
    if len(p) == 2:
        return p.copy()
    d = p[-1] - p[0]
    length = float(np.linalg.norm(d))
    if length <= 1e-12:
        return None
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t /= t[-1]
    if np.linalg.norm(p - (p[0] + t[:, None] * d), axis=1).max() <= tolerance:
        return p[[0, -1]].copy()
    s = 1 - t
    matrix = np.column_stack([3 * s * s * t, 3 * s * t * t])
    rhs = p - s[:, None]**3 * p[0] - t[:, None]**3 * p[-1]
    if len(p) == 3:
        middle = (p[1] - (1 - t[1])**2 * p[0] - t[1]**2 * p[2]) / (2 * t[1] * (1 - t[1]))
        handles = np.array([p[0] + 2 / 3 * (middle - p[0]), p[-1] + 2 / 3 * (middle - p[-1])])
    else:
        handles = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    curve = np.array([p[0], handles[0], handles[1], p[-1]])
    if (np.linalg.norm(curves.evaluate(curve, t) - p, axis=1).max() <= tolerance
            and np.linalg.norm(np.diff(curve, axis=0), axis=1).sum() <= 3 * t[-1] * np.linalg.norm(np.diff(p, axis=0), axis=1).sum()):
        return curve
    return None


def fit_pair(a, b=None, tolerance=.001):
    """Shared knots and matching lengths on the two sides of a cut.

    Returns (first index, last index, curve A, curve B). B is in matching
    source order, which is opposite to the other piece's outline walk.
    """
    a = np.asarray(a, float)
    b = None if b is None else np.asarray(b, float)
    result = []
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]

    def fit(first, last):
        ca = _fit(a[first:last + 1], tolerance)
        cb = None if b is None else _fit(b[first:last + 1], tolerance)
        good = ca is not None and (b is None or cb is not None)
        if good and b is not None:
            la, lb = curves.length(ca), curves.length(cb)
            good = abs(la - lb) / min(la, lb) <= .01
        if good:
            result.append((first, last, ca, cb))
        elif last - first > 1:
            middle = int(np.searchsorted(distance, (distance[first] + distance[last]) / 2))
            middle = max(first + 1, min(last - 1, middle))
            fit(first, middle)
            fit(middle, last)
        else:
            raise SurfaceError("A cut has more than 1% length difference after flattening; mark more seams or lower Max Stretch")

    fit(0, len(a) - 1)
    return result


def _hem(points, start, end, width):
    """Meet a sewn cut squarely so its two free hems join without a cusp."""
    if start is None and end is None:
        return None
    p = np.asarray(points)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if distance[-1] == 0:
        return None
    t = distance / distance[-1]
    directions = []
    for seam, tangent in ((start, p[1] - p[0]), (end, p[-1] - p[-2])):
        direction = tangent if seam is None else np.array([-seam[1], seam[0]])
        direction = direction / max(np.linalg.norm(direction), 1e-20)
        directions.append(direction if direction @ tangent >= 0 else -direction)
    a, b = directions
    straight = p[-1] - p[0]
    direction = straight / max(np.linalg.norm(straight), 1e-20)
    deviation = p - p[0] - ((p - p[0]) @ direction)[:, None] * direction
    if (np.linalg.norm(deviation, axis=1).max() < distance[-1] * 1e-10
            and min(a @ direction, b @ direction) > 1 - 1e-10):
        return p[[0, -1]].copy()
    left, right = 3 * (1 - t)**2 * t, 3 * (1 - t) * t**2
    base = ((1 - t)**3 + left)[:, None] * p[0] + (t**3 + right)[:, None] * p[-1]
    matrix = np.stack([left[:, None] * a, -right[:, None] * b], axis=2).reshape(-1, 2)
    lengths = np.linalg.lstsq(matrix, (p - base).ravel(), rcond=None)[0]
    lengths = np.clip(lengths, 0, distance[-1] / 2)
    # A zero handle loses the sewn edge's end direction.
    lengths[lengths <= distance[-1] * 1e-12] = min(width * .01, distance[-1] * .005)
    curve = np.array([p[0], p[0] + a * lengths[0], p[-1] - b * lengths[1], p[-1]])
    if np.linalg.norm(curves.evaluate(curve, t) - p, axis=1).max() > width:
        return None
    return curve


def _fit_hem(points, start, end, width, detail):
    curve = _hem(points, start, end, width)
    if curve is not None:
        return [(0, len(points) - 1, curve, None)]
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    reach = min(width * 3, distance[-1] * .3)
    first, last = 0, len(points) - 1
    before, after = [], []
    if start is not None:
        k = min(int(np.searchsorted(distance, reach)), len(points) - 2)
        if k >= 2:
            curve = _hem(points[:k + 1], start, None, width)
            if curve is not None:
                before, first = [(0, k, curve, None)], k
    if end is not None:
        k = max(int(np.searchsorted(distance, distance[-1] - reach)), first + 1)
        if k <= len(points) - 3:
            curve = _hem(points[k:], None, end, width)
            if curve is not None:
                after, last = [(k, len(points) - 1, curve, None)], k
    middle = [(a + first, b + first, ca, cb) for a, b, ca, cb in fit_pair(points[first:last + 1], tolerance=detail)]
    return before + middle + after


def map_to_mesh(shape, mesh):
    """Carry onto the fitted surface, extending from the nearest boundary face.

    A fitted curve can sit just outside the original triangle boundary. A
    local face extension avoids fitting a plane through unrelated sides of a
    narrow or sharply curved panel.
    """
    result, _ = drape.transfer(shape, mesh)
    for index, piece in enumerate(mesh.pieces):
        if piece not in shape.pieces:
            continue
        own = np.flatnonzero(mesh.vertex_piece == index)
        triangles = shape.triangles[shape.vertex_piece[shape.triangles[:, 0]] == shape.pieces.index(piece)]
        found, _ = drape._locate(shape.rest, triangles, mesh.rest[own])
        outside = own[found < 0]
        if not len(outside):
            continue
        boundary = [sides[0] for sides in _edges(triangles).values() if len(sides) == 1]
        face = np.array([side[0] for side in boundary], int)
        a = shape.rest[[side[2] for side in boundary]]
        b = shape.rest[[side[3] for side in boundary]]
        d = b - a
        for start in range(0, len(outside), 256):
            ids = outside[start:start + 256]
            p = mesh.rest[ids]
            delta = p[:, None] - a
            t = np.clip(np.sum(delta * d, axis=2) / np.maximum(np.sum(d * d, axis=1), 1e-30), 0, 1)
            nearest = np.argmin(np.sum((delta - t[:, :, None] * d)**2, axis=2), axis=1)
            tri = triangles[face[nearest]]
            x, y, z = (shape.rest[tri[:, k]] for k in range(3))
            u, v, q = y - x, z - x, p - x
            cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            second, third = cross(q, v) / cross(u, v), cross(u, q) / cross(u, v)
            weights = np.column_stack([1 - second - third, second, third])
            result[ids] = (weights[:, :, None] * shape.positions[tri]).sum(axis=1)
    return result


def close_seams(positions, chains):
    """Start sewn copies of a cut at exactly the same surface position."""
    parent = np.arange(len(positions))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for chain in chains:
        for a, b in zip(chain.a, chain.b):
            parent[root(a)] = root(b)
    groups = np.array([root(i) for i in range(len(positions))])
    count = np.bincount(groups, minlength=len(positions))
    result = positions.copy()
    for k in range(3):
        total = np.bincount(groups, weights=positions[:, k], minlength=len(positions))
        result[:, k] = total[groups] / count[groups]
    return result


def _table_layout(garment, pieces, gap):
    def bounds(piece, table=False):
        controls = np.concatenate([np.array([piece.points[e.start], piece.points[e.end]]) if e.start_handle is None
                                   else np.array([piece.points[e.start], np.array(piece.points[e.start]) + e.start_handle,
                                                  np.array(piece.points[e.end]) + e.end_handle, piece.points[e.end]])
                                   for e in document.piece_edges(piece)])
        if table:
            c, s = math.cos(piece.layout.rotation), math.sin(piece.layout.rotation)
            controls = controls @ np.array([[c, s], [-s, c]]) + piece.layout.position
        return controls.min(axis=0), controls.max(axis=0)

    new_ids = {p.id for p in pieces}
    existing = [p for p in garment.pieces if p.id not in new_ids]
    origin = max((bounds(p, True)[1][0] for p in existing), default=-gap) + gap
    boxes = [bounds(p) for p in pieces]
    sizes = np.array([high - low for low, high in boxes])
    width = max(float(sizes[:, 0].max()), math.sqrt(float(np.prod(sizes + gap, axis=1).sum())) * 1.4)
    x, y, height = 0., 0., 0.
    for piece, (low, high) in zip(pieces, boxes):
        size = high - low
        if x > 0 and x + size[0] > width:
            x, y, height = 0., y + height + gap, 0.
        piece.layout.position = (float(origin + x - low[0]), float(y - low[1]))
        x += float(size[0]) + gap
        height = max(height, float(size[1]))


def add_to_garment(garment, result, name="Surface", tolerance=.001, world_to_local=None):
    """Append pieces and seams; return their source Shape for drape.transfer.

    The caller edits a private document and validates/meshes it before saving.
    Free placements are rigid fits in the garment frame, useful after Reset.
    """
    world_to_local = np.eye(4) if world_to_local is None else np.asarray(world_to_local, float)
    charts = result.charts
    # Pair individual boundary half edges, then walk maximal paired runs.
    mates = {}
    for a, b in result.seams:
        mates[a] = b
        mates[b] = a
    pieces, half_edges = [], {}
    names = {p.name for p in garment.pieces}
    number = 1
    for i, chart in enumerate(charts):
        while f"{name} {number}" in names:
            number += 1
        piece_name = f"{name} {number}"
        names.add(piece_name)
        piece = document.Piece(garment.new_id("piece"), piece_name, {}, [])
        garment.pieces.append(piece)
        pieces.append(piece)
    done = set()

    def add_curve(index, start, end, curve):
        piece = pieces[index]
        for vertex in (start, end):
            key = (index, vertex)
            if key not in point_ids:
                pid = garment.new_id("point")
                point_ids[key] = pid
                piece.points[pid] = tuple(float(v) for v in charts[index].flat.points[vertex])
        edge = document.Edge(garment.new_id("edge"), point_ids[index, start], point_ids[index, end])
        if len(curve) == 4:
            edge.start_handle = tuple(float(v) for v in curve[1] - curve[0])
            edge.end_handle = tuple(float(v) for v in curve[2] - curve[3])
        return edge

    point_ids = {}
    # A corner or change of neighbor ends a run. Keep mesh zigzags inside it
    # so the curve fitter, rather than every triangle, decides outline detail.
    runs = []
    for i, boundary in ((i, loop) for i, chart in enumerate(charts) for loop in chart.boundary):
        chart = charts[i]
        loop = list(map(int, boundary))
        labels = [mates.get((i, a, b), (None,))[0] for a, b in zip(loop, loop[1:] + loop[:1])]
        p = chart.flat.points[loop]
        incoming, outgoing = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
        cosine = np.sum(incoming * outgoing, axis=1) / np.maximum(np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1), 1e-30)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1))]
        support = float(np.linalg.norm(np.ptp(p, axis=0))) * .05
        before = np.searchsorted(arc, (arc[:-1] - support) % arc[-1], side="right") - 1
        after = np.searchsorted(arc, (arc[:-1] + support) % arc[-1]) % len(p)
        broad_in = p - p[before]
        broad_out = p[after] - p
        broad = (broad_in * broad_out).sum(axis=1) / np.maximum(np.linalg.norm(broad_in, axis=1) * np.linalg.norm(broad_out, axis=1), 1e-30)
        protected = {v for edge in result.marked for v in edge}
        breaks = {k for k in range(len(loop)) if labels[k - 1] != labels[k]
                  or (cosine[k] < math.cos(math.radians(50))
                      and (not result.smooth_edges or int(chart.source[loop[k]]) in protected
                           or broad[k] < math.cos(math.radians(40))))}
        if result.smooth_edges:
            mandatory = {k for k in breaks if labels[k - 1] != labels[k]
                         or int(chart.source[loop[k]]) in protected}
            corners = sorted(breaks - mandatory)
            groups = [{k} for k in corners]
            for k, previous in zip(corners, corners[-1:] + corners[:-1]):
                if k != previous and (arc[k] - arc[previous]) % arc[-1] < support * .8:
                    left = next(g for g in groups if k in g)
                    right = next(g for g in groups if previous in g)
                    if left is not right:
                        left.update(right)
                        groups.remove(right)
            breaks = mandatory | {min(group, key=lambda k: broad[k]) for group in groups}
        # Put editing knots halfway along each side, including pointed gores.
        if len(breaks) <= 2:
            if not breaks:
                breaks.add(0)
            anchors = sorted(breaks)
            solid = result.positions[chart.source[loop]]
            distance = np.r_[0, np.cumsum(np.linalg.norm(np.roll(solid, -1, axis=0) - solid, axis=1))]
            for start, end in zip(anchors, anchors[1:] + anchors[:1]):
                length = (distance[end] - distance[start]) % distance[-1] if start != end else distance[-1]
                fractions = (1 / 3, 2 / 3) if len(anchors) == 1 else (.5,)
                for fraction in fractions:
                    target = (distance[start] + length * fraction) % distance[-1]
                    error = np.abs(distance[:-1] - target)
                    candidates = np.flatnonzero(error <= error.min() + distance[-1] * 1e-10)
                    breaks.add(int(min(candidates, key=lambda k: chart.source[loop[k]])))
        for start in sorted(breaks):
            end = (start + 1) % len(loop)
            vertices = [loop[start], loop[end]]
            while end not in breaks:
                end = (end + 1) % len(loop)
                vertices.append(loop[end])
            runs.append((i, vertices))
    # Share all run ends across seams before fitting either side.
    stops = {(i, vertices[0]) for i, vertices in runs}
    for i, vertices in runs:
        for a, b in zip(vertices, vertices[1:]):
            other = mates.get((i, a, b))
            if other is not None:
                j, c, d = other
                if (i, a) in stops:
                    stops.add((j, d))
                if (i, b) in stops:
                    stops.add((j, c))
    pending = []
    for i, vertices in runs:
        start = 0
        for end in range(1, len(vertices)):
            if end == len(vertices) - 1 or (i, vertices[end]) in stops:
                pending.append((i, vertices[start:end + 1]))
                start = end
    # Fit sewn edges first; free hems use their actual saved end tangents.
    pending.sort(key=lambda item: (item[0], item[1][0], item[1][1]) not in mates)
    for i, vertices in pending:
        keys = [(i, a, b) for a, b in zip(vertices, vertices[1:])]
        if keys[0] in done:
            continue
        other = mates.get(keys[0])
        opposite = None
        if other is not None:
            j = other[0]
            opposite = [mates[key][2] for key in keys] + [mates[keys[-1]][1]]
        a = charts[i].flat.points[vertices]
        b = None if opposite is None else charts[j].flat.points[opposite]
        detail = tolerance
        if result.smooth_edges:
            size = float(np.linalg.norm(np.ptp(charts[i].flat.points, axis=0)))
            marked = any(tuple(sorted((int(charts[i].source[x]), int(charts[i].source[y])))) in result.marked for x, y in zip(vertices, vertices[1:]))
            if not marked:
                detail = max(tolerance, min(size * .008 * tolerance / .001, result.edge_width * .65))
        hem = None
        if result.smooth_edges and other is None and not marked:
            chart = charts[i]
            loop = next(loop for loop in chart.boundary if vertices[0] in loop)
            first, last = list(loop).index(vertices[0]), list(loop).index(vertices[-1])
            before, after = int(loop[(first - 1) % len(loop)]), int(loop[(last + 1) % len(loop)])
            start = a[0] - chart.flat.points[before] if (i, before, vertices[0]) in mates else None
            end = chart.flat.points[after] - a[-1] if (i, vertices[-1], after) in mates else None
            piece = pieces[i]
            for (index, _), edge in half_edges.items():
                if index != i:
                    continue
                straight = np.subtract(piece.points[edge.end], piece.points[edge.start])
                if start is not None and edge.end == point_ids.get((i, vertices[0])):
                    start = straight if edge.end_handle is None else -np.array(edge.end_handle)
                if end is not None and edge.start == point_ids.get((i, vertices[-1])):
                    end = straight if edge.start_handle is None else np.array(edge.start_handle)
            if int(chart.source[vertices[0]]) in protected:
                start = None
            if int(chart.source[vertices[-1]]) in protected:
                end = None
            hem = _fit_hem(a, start, end, result.edge_width * .9, detail)
        fitted = fit_pair(a, b, detail) if hem is None else hem
        for first, last, ca, cb in fitted:
            edge = add_curve(i, vertices[first], vertices[last], ca)
            half_edges[i, vertices[first]] = edge
            if other is not None:
                second = add_curve(j, opposite[last], opposite[first], cb[::-1])
                half_edges[j, opposite[last]] = second
                garment.seams.append(document.Seam(garment.new_id("seam"),
                                                      [document.Span(edge.id)], [document.Span(second.id, 1, 0)]))
        done.update(keys)
        if other is not None:
            done.update(mates[key] for key in keys)
    gap = max(float(np.ptp(result.positions[np.concatenate([c.source for c in charts])], axis=0).max()) * .03, tolerance * 4)
    rest, solid, triangles, own = [], [], [], []
    total = 0
    for i, (piece, chart) in enumerate(zip(pieces, charts)):
        for k, boundary in enumerate(chart.boundary):
            path = [half_edges[i, int(v)] for v in boundary if (i, int(v)) in half_edges]
            if k == 0:
                piece.outline = path
            else:
                piece.lines.append(document.InternalLine(garment.new_id("line"), path, closed=True, hole=True))
        uv = chart.flat.points
        positions = result.positions[chart.source]
        local = positions @ world_to_local[:3, :3].T + world_to_local[:3, 3]
        # Best rigid placement. A proper frame always keeps the front outside.
        flat = np.column_stack([uv, np.zeros(len(uv))])
        u, _, vh = np.linalg.svd(flat.T @ (local - local.mean(axis=0)))
        rotation = vh.T @ u.T
        if np.linalg.det(rotation) < 0:
            vh[-1] *= -1
            rotation = vh.T @ u.T
        piece.placement = document.Placement(location=tuple(float(v) for v in local.mean(axis=0)),
                                              rotation=placement.matrix_to_quat(rotation))
        rest.append(uv)
        solid.append(positions)
        triangles.append(chart.triangles + total)
        own.append(np.full(len(uv), i, int))
        total += len(uv)
    _table_layout(garment, pieces, gap)
    document.validate(garment)
    return drape.Shape([p.id for p in pieces], np.concatenate(own), np.concatenate(rest),
                       np.concatenate(triangles), np.concatenate(solid))


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add_to_garment',))
