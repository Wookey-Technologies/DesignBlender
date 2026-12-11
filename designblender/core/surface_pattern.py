# SPDX-License-Identifier: Apache-2.0
"""Cut a selected surface into ordinary, sewn garment pieces.

Original vertex numbers identify both sides of every cut. They survive the
flattening and outline fitting, so sewing never depends on nearest points.
"""

from collections import deque
from dataclasses import dataclass
import heapq
import math

import numpy as np

from . import curves, document, drape, flatten, placement, polylines, surface_mesh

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


def _curvature_tip(chart, positions, limit, positive=False):
    """A concentrated bend needs a cut through its tip, as a dart does."""
    vertices = positions[chart.source]
    triangles = chart.triangles
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    angles = np.zeros(len(vertices))
    for k, (u, v) in enumerate(((b - a, c - a), (c - b, a - b), (a - c, b - c))):
        value = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.sum(u * v, axis=1))
        np.add.at(angles, triangles[:, k], value)
    curvature = np.maximum(2 * np.pi - angles, 0) if positive else np.abs(angles - 2 * np.pi)
    for loop in chart.boundary:
        curvature[loop] = 0
    tip = int(curvature.argmax())
    return int(chart.source[tip]) if curvature[tip] > max(.1, limit * math.tau * .7) else None


def _cut_plane(positions, triangles, regions, texture, cuts, explicit, target, other, tip=None, mesh_edges=False):
    """Clip through triangles, sharing new vertices across every neighboring face.

    Other regions are only subdivided. Their saved flat coordinates are
    interpolated, so a later cut never leaves a T junction in an earlier seam.
    """
    own = regions == target
    cloud = positions[np.unique(triangles[own])]
    face_points = positions[triangles[own]]
    centers = face_points.mean(axis=1)
    area = np.linalg.norm(np.cross(face_points[:, 1] - face_points[:, 0], face_points[:, 2] - face_points[:, 0]), axis=1)
    center = np.sum(centers * area[:, None], axis=0) / area.sum()
    covariance = (centers - center).T @ ((centers - center) * area[:, None])
    _, axes = np.linalg.eigh(covariance)
    basis = axes[:, ::-1].T
    normal = basis[1]
    if tip is not None:
        around = triangles[own & (triangles == tip).any(axis=1)]
        p = positions[around]
        outward = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).sum(axis=0)
        outward /= max(np.linalg.norm(outward), 1e-30)
        normal = np.cross(basis[0], outward)
        if np.linalg.norm(normal) < .1:
            normal = basis[1] - (basis[1] @ outward) * outward
        normal /= max(np.linalg.norm(normal), 1e-30)
    projection = cloud @ normal
    face_projection = centers @ normal
    order = np.argsort(face_projection)
    total = np.cumsum(area[order]) / area.sum()
    low, middle, high = np.interp([.3, .5, .7], total, face_projection[order])
    ordered = np.unique(projection)
    gaps = np.diff(ordered)
    candidates = (ordered[1:] + ordered[:-1]) / 2
    radius = max(float(high - low), 1e-30)
    central = (candidates >= low) & (candidates <= high)
    if tip is not None:
        middle = positions[tip] @ normal
    elif central.any():
        # Keep the cut away from existing vertices. Passing almost through one
        # makes needle triangles that spoil an otherwise good flattening.
        score = np.where(central, gaps * (1 - .5 * np.abs(candidates - middle) / radius), -1)
        middle = candidates[int(np.argmax(score))]
    distance = positions @ normal - middle
    epsilon = float(np.ptp(cloud, axis=0).max()) * 1e-5
    distance[np.abs(distance) < epsilon] = 0
    if tip is not None or mesh_edges:
        # At a sharp mesh corner, follow existing edges through its fan. Cutting
        # ever closer beside it creates narrow strips without releasing the bend.
        selected = triangles[own]
        values = face_projection - middle
        longest = np.argmax(np.sum((face_points - np.roll(face_points, -1, axis=1))**2, axis=2), axis=1)
        for sides in _edges(selected).values():
            if len(sides) == 2:
                a, b = sides[0], sides[1]
                if a[1] == longest[a[0]] and b[1] == longest[b[0]]:
                    mean = (values[a[0]] * area[a[0]] + values[b[0]] * area[b[0]]) / (area[a[0]] + area[b[0]])
                    values[a[0]] = values[b[0]] = mean
        if (values > 0).any() and (values <= 0).any():
            after = regions.copy()
            after[np.flatnonzero(own)[values > 0]] = other
            return positions, triangles, after, texture, cuts, explicit
    edges = np.unique(np.sort(triangles[own][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    crossing = edges[distance[edges[:, 0]] * distance[edges[:, 1]] < 0]
    if not len(crossing):
        # A plane can already follow mesh edges exactly.
        after = regions.copy()
        after[own & (distance[triangles].mean(axis=1) > 0)] = other
        if not (after == other).any() or np.array_equal(after, regions):
            raise SurfaceError("Could not find a clean cut through this surface; mark a seam first")
        return positions, triangles, after, texture, cuts, explicit
    fraction = distance[crossing[:, 0]] / (distance[crossing[:, 0]] - distance[crossing[:, 1]])
    extra = positions[crossing[:, 0]] + fraction[:, None] * (positions[crossing[:, 1]] - positions[crossing[:, 0]])
    new = {tuple(edge): (len(positions) + k, float(t)) for k, (edge, t) in enumerate(zip(crossing, fraction))}
    positions = np.r_[positions, extra]
    updated_cuts, updated_explicit = set(), set()
    for edge in cuts:
        if edge in new:
            vertex = new[edge][0]
            parts = (tuple(sorted((edge[0], vertex))), tuple(sorted((vertex, edge[1]))))
        else:
            parts = (edge,)
        updated_cuts.update(parts)
        if edge in explicit:
            updated_explicit.update(parts)
    split = own & (distance[triangles].min(axis=1) < 0) & (distance[triangles].max(axis=1) > 0)
    # Split only neighboring faces that share a new edge point. Other finished
    # panels retain their triangulation and their intrinsic lengths.
    neighbor = np.zeros(len(triangles), bool)
    for edge, sides in _edges(triangles).items():
        if edge in new:
            for side in sides:
                if not own[side[0]]:
                    neighbor[side[0]] = True
    keep = ~(split | neighbor)
    out_faces, out_regions, out_texture = [triangles[keep]], [regions[keep].copy()], [texture[keep]]
    out_regions[0][(regions[keep] == target) & (distance[triangles[keep]].mean(axis=1) > 0)] = other
    basis_weights = np.eye(3)
    faces, labels, flat = [], [], []
    for face_index in np.flatnonzero(split):
        face = triangles[face_index]
        for positive in (False, True):
            polygon, weights = [], []
            for k in range(3):
                a, b = int(face[k]), int(face[(k + 1) % 3])
                inside = distance[a] >= 0 if positive else distance[a] <= 0
                if inside:
                    polygon.append(a)
                    weights.append(basis_weights[k])
                edge = tuple(sorted((a, b)))
                if edge in new:
                    vertex, t = new[edge]
                    if a != edge[0]:
                        t = 1 - t
                    polygon.append(vertex)
                    weights.append((1 - t) * basis_weights[k] + t * basis_weights[(k + 1) % 3])
            label = other if regions[face_index] == target and positive else regions[face_index]
            for corners in _triangulate_polygon(polygon, positions):
                faces.append([polygon[k] for k in corners])
                labels.append(label)
                flat.append(np.array([weights[k] for k in corners]) @ texture[face_index])
    for face_index in np.flatnonzero(neighbor):
        face = triangles[face_index]
        polygon, weights = [], []
        for k in range(3):
            a, b = int(face[k]), int(face[(k + 1) % 3])
            polygon.append(a)
            weights.append(basis_weights[k])
            edge = tuple(sorted((a, b)))
            if edge in new:
                vertex, t = new[edge]
                if a != edge[0]:
                    t = 1 - t
                polygon.append(vertex)
                weights.append((1 - t) * basis_weights[k] + t * basis_weights[(k + 1) % 3])
        for corners in _triangulate_polygon(polygon, positions):
            faces.append([polygon[k] for k in corners])
            labels.append(regions[face_index])
            flat.append(np.array([weights[k] for k in corners]) @ texture[face_index])
    out_faces.append(np.array(faces, int))
    out_regions.append(np.array(labels, int))
    out_texture.append(np.array(flat))
    return positions, np.concatenate(out_faces), np.concatenate(out_regions), np.concatenate(out_texture), updated_cuts, updated_explicit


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


def _dart_paths(shared, positions):
    """Two possible short darts, starting at opposite ends of a shared cut."""
    adjacency = {}
    for a, b in shared:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    ends = [v for v, neighbors in adjacency.items() if len(neighbors) == 1]
    if len(ends) != 2 or any(len(neighbors) > 2 for neighbors in adjacency.values()):
        return []
    path, previous, at = [ends[0]], None, ends[0]
    while at != ends[1]:
        following = next((v for v in adjacency[at] if v != previous), None)
        if following is None or following in path:
            return []
        path.append(following)
        previous, at = at, following
    result = []
    for vertices in (path, path[::-1]):
        length = np.linalg.norm(np.diff(positions[vertices], axis=0), axis=1)
        stop = max(1, int(np.searchsorted(np.cumsum(length), length.sum() * .4)) + 1)
        if stop < len(length):
            result.append({tuple(sorted(edge)) for edge in zip(vertices[:stop], vertices[1:stop + 1])})
    return result


def _merge_charts(charts, positions, triangles, owners, cuts, limit):
    """Try neighboring panels again, smallest first, to remove needless cuts."""
    if len(charts) < 2:
        return charts
    failed = set()
    while True:
        where = {int(face): i for i, chart in enumerate(charts) for face in chart.faces}
        neighbors = [set() for chart in charts]
        shared = {}
        for edge, sides in owners.items():
            if len(sides) == 2 and edge not in cuts:
                a, b = (where[side[0]] for side in sides)
                if a != b:
                    neighbors[a].add(b)
                    neighbors[b].add(a)
                    shared.setdefault(tuple(sorted((a, b))), []).append(edge)
        merged = False
        for i in sorted(range(len(charts)), key=lambda i: len(charts[i].faces)):
            # Larger neighbors absorb teeth and slivers first.
            for j in sorted(neighbors[i], key=lambda j: -len(charts[j].faces))[:3]:
                key = tuple(sorted((tuple(charts[i].faces), tuple(charts[j].faces))))
                if key in failed:
                    continue
                failed.add(key)
                faces = np.sort(np.r_[charts[i].faces, charts[j].faces])
                chart = _open(triangles, faces, cuts)
                if len(chart.boundary) != 1:
                    continue
                chart.flat = flatten.flatten(positions[chart.source], chart.triangles, accuracy=min(.001, limit / 10))
                accepted = _safe_flat(chart, limit)
                retained = set()
                if not accepted and len(charts[i].faces) < len(charts[j].faces) * .4:
                    for dart in _dart_paths(shared[tuple(sorted((i, j)))], positions):
                        trial = _open(triangles, faces, cuts | dart)
                        if len(trial.boundary) != 1:
                            continue
                        trial.flat = flatten.flatten(positions[trial.source], trial.triangles, accuracy=min(.001, limit / 10))
                        if _safe_flat(trial, limit):
                            chart, retained, accepted = trial, dart, True
                            break
                if accepted:
                    cuts.update(retained)
                    charts = [c for k, c in enumerate(charts) if k not in (i, j)] + [chart]
                    merged = True
                    break
            if merged:
                break
        if not merged:
            return charts


def build(vertices, triangles, seams=(), ease=.015, max_stretch=.05, normals=None, *, mesh_edges=False):
    """Cut and flatten a manifold selection in evaluated world meters.

    `seams` contains original vertex pairs, `normals` may come from the whole
    source mesh. The source arrays are never changed.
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
    owners = _edges(triangles)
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
    positions = vertices + ease * normals
    cuts = {tuple(sorted(map(int, edge))) for edge in seams}
    explicit = cuts.copy()
    protected = {v for edge in cuts for v in edge}
    positions, triangles = surface_mesh.coarsen(positions, triangles, protected)
    owners = _edges(triangles)
    components = _components(np.arange(len(triangles)), owners, cuts)
    regions = np.empty(len(triangles), int)
    for index, faces in enumerate(components):
        regions[faces] = index
    queue = deque(range(len(components)))
    ready = set()
    texture = np.full((len(triangles), 3, 2), np.nan)
    next_region = len(components)
    while queue:
        if len(ready) + len(queue) > MAX_PIECES * 4:
            raise SurfaceError(f"This surface needs more than {MAX_PIECES} pieces at {max_stretch * 100:g}% stretch; select a smaller patch or mark simpler seams")
        region = queue.popleft()
        faces = np.flatnonzero(regions == region)
        chart = _open(triangles, faces, cuts)
        # Preserve holes when the surface already flattens without a slit.
        a, b, c = (positions[chart.source[chart.triangles[:, k]]] for k in range(3))
        face_normals = np.cross(b - a, c - a)
        normal_spread = np.linalg.norm(face_normals.sum(axis=0)) / max(np.linalg.norm(face_normals, axis=1).sum(), 1e-30)
        if len(chart.boundary) > 1 and normal_spread > .35:
            try:
                chart.flat = flatten.flatten(positions[chart.source], chart.triangles, accuracy=min(.001, max_stretch / 10))
                if _safe_flat(chart, max_stretch):
                    texture[faces] = chart.flat.points[chart.triangles]
                    ready.add(region)
                    continue
            except flatten.FlattenError as error:
                raise SurfaceError(str(error)) from error
        # Join boundary loops with the shortest path, opening tubes and holes.
        for _ in range(32):
            if len(chart.boundary) <= 1:
                break
            path = _bridge(chart, positions)
            if not path or not set(path) - cuts:
                raise SurfaceError("The marked cuts meet at a pinched hole; select a smaller patch or change the seams")
            cuts.update(path)
            chart = _open(triangles, faces, cuts)
        if len(chart.boundary) > 1:
            raise SurfaceError("The selection has too many holes; select a smaller patch")
        if chart.boundary:
            euler = len(chart.source) - len(_edges(chart.triangles)) + len(faces)
            if euler != 1:
                raise SurfaceError("The surface has a handle; mark a seam across the handle or select a smaller patch")
            try:
                chart.flat = flatten.flatten(positions[chart.source], chart.triangles, accuracy=min(.001, max_stretch / 10))
            except flatten.FlattenError as error:
                raise SurfaceError(str(error)) from error
            if _safe_flat(chart, max_stretch):
                texture[faces] = chart.flat.points[chart.triangles]
                ready.add(region)
                continue
            tip = _curvature_tip(chart, positions, max_stretch, positive=True)
            if tip is not None:
                path = set(_bridge(chart, positions, {tip}))
                trial = _open(triangles, faces, cuts | path)
                trial.flat = flatten.flatten(positions[trial.source], trial.triangles, accuracy=min(.001, max_stretch / 10))
                if _safe_flat(trial, max_stretch):
                    cuts.update(path)
                    texture[faces] = trial.flat.points[trial.triangles]
                    ready.add(region)
                    continue
        # A bridge needed by the whole tube can become a needless slit after
        # dividing it. Keep marked seams; choose fresh bridges for the children.
        automatic = cuts - explicit
        cuts -= {edge for edge, sides in owners.items() if edge in automatic
                 and all(regions[side[0]] == region for side in sides)}
        positions, triangles, regions, texture, cuts, explicit = _cut_plane(
            positions, triangles, regions, texture, cuts, explicit, region, next_region,
            _curvature_tip(chart, positions, max_stretch), mesh_edges)
        owners = _edges(triangles)
        children = []
        for label in (region, next_region):
            parts = _components(np.flatnonzero(regions == label), owners, cuts)
            for k, part in enumerate(parts):
                if k == 0:
                    child = label
                else:
                    next_region += 1
                    child = next_region
                regions[part] = child
                children.append(child)
        next_region += 1
        queue.extendleft(reversed(children))
    # Earlier flat panels were subdivided when later planes crossed their edges.
    charts = []
    for region in sorted(ready):
        chart = _open(triangles, np.flatnonzero(regions == region), cuts)
        ids = chart.triangles.ravel()
        count = np.bincount(ids, minlength=len(chart.source))
        uv = np.column_stack([np.bincount(ids, texture[chart.faces, :, k].ravel(), minlength=len(chart.source)) / count
                              for k in range(2)])
        error, mean, flipped = flatten.distortion(positions[chart.source], chart.triangles, uv)
        chart.flat = flatten.Flat(uv, error, mean, flipped)
        charts.append(chart)
    charts = _merge_charts(charts, positions, triangles, owners, cuts, max_stretch)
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
    boundary = {}
    for i, chart in enumerate(charts):
        for loop in chart.boundary:
            for a, b in zip(loop, np.roll(loop, -1)):
                key = tuple(sorted((int(chart.source[a]), int(chart.source[b]))))
                boundary.setdefault(key, []).append((i, int(a), int(b)))
    paired = [sides for sides in boundary.values() if len(sides) == 2]
    all_errors = np.concatenate([c.flat.stretch for c in charts])
    areas = []
    for chart in charts:
        a, b, c = (positions[chart.source[chart.triangles[:, k]]] for k in range(3))
        areas.append(np.linalg.norm(np.cross(b - a, c - a), axis=1))
    area = np.concatenate(areas)
    return SurfacePattern(charts, positions, paired, float(all_errors.max()),
                          float(all_errors @ area / area.sum()))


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
            middle = (first + last) // 2
            fit(first, middle)
            fit(middle, last)
        else:
            raise SurfaceError("A cut has more than 1% length difference after flattening; mark more seams or lower Max Stretch")

    fit(0, len(a) - 1)
    return result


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
        breaks = {k for k in range(len(loop)) if labels[k - 1] != labels[k] or cosine[k] < math.cos(math.radians(50))}
        # Closed smooth boundaries need several spans to avoid a zero chord.
        if len(breaks) < 2:
            breaks.update([0, len(loop) // 3, 2 * len(loop) // 3])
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
        for first, last, ca, cb in fit_pair(a, b, tolerance):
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
