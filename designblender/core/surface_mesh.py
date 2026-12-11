# SPDX-License-Identifier: Apache-2.0
"""A smaller manifold surface for the numerical pattern solve."""

import heapq
import math

import numpy as np

from . import measure


def _frame(vertices, used):
    """A repeatable proper frame from the shape and stable vertex numbers."""
    center = vertices[used].mean(axis=0)
    cloud = vertices[used] - center
    _, values, axes = np.linalg.svd(cloud, full_matrices=False)
    # Equal principal lengths still need a frame that turns with the body.
    groups = np.split(np.arange(3), np.flatnonzero(np.abs(np.diff(values)) > values[0] * 1e-8) + 1)
    for group in groups:
        if len(group) == 1:
            continue
        projection = cloud @ axes[group].T @ axes[group]
        for index in group:
            lengths = np.linalg.norm(projection, axis=1)
            anchor = np.flatnonzero(lengths >= lengths.max() * (1 - 1e-8))[0]
            if lengths[anchor] < values[0] * 1e-12:
                break
            direction = projection[anchor] / lengths[anchor]
            axes[index] = direction
            projection -= (projection @ direction)[:, None] * direction
    for axis in axes[:2]:
        along = cloud @ axis
        anchor = np.flatnonzero(np.abs(along) >= np.abs(along).max() * (1 - 1e-8))[0]
        if along[anchor] < 0:
            axis *= -1
    axes[2] = np.cross(axes[0], axes[1])
    return center, axes


def _coarse(vertices, triangles):
    points = vertices[triangles]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-30)
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, inverse, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    start = np.r_[0, np.cumsum(count)[:-1]][count == 2]
    a, b = order[start] // 3, order[start + 1] // 3
    cosine = (normals[a] * normals[b]).sum(axis=1)
    return len(cosine) > 0 and np.quantile(cosine, .1) < np.cos(np.radians(25))


def _rounded(vertices, triangles, normals, seams, *, round_rims=False):
    """Round a private copy, keeping marked cuts exact.

    Free edges stay exact too, unless `round_rims` lets them curve with the
    rest. Left on the old facets, a free edge flares away from the rounded cloth.
    """
    original, used = vertices, np.unique(triangles)
    vertices, triangles, normals = vertices.copy(), triangles.copy(), normals.copy()
    marked = {tuple(sorted(e)) for e in seams}
    for _ in range(2 if len(triangles) <= 128 else 1):
        edges, count = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                                 axis=0, return_counts=True)
        middle = {tuple(e): len(vertices) + i for i, e in enumerate(edges)}
        fixed = {tuple(e) for e in edges[count == 1]} | (marked & set(middle))
        locked = {a for e in fixed for a in e} | {middle[e] for e in fixed}
        vertices = np.r_[vertices, vertices[edges].mean(axis=1)]
        new_normals = normals[edges].sum(axis=1)
        new_normals /= np.maximum(np.linalg.norm(new_normals, axis=1)[:, None], 1e-30)
        # Interpolate the ease offset so drawn seams stay exact after rounding.
        for edge in marked & set(middle):
            new_normals[middle[edge] - len(normals)] = normals[list(edge)].mean(axis=0)
        normals = np.r_[normals, new_normals]
        faces = []
        for a, b, c in triangles:
            ab, bc, ca = [middle[tuple(sorted(e))] for e in ((a, b), (b, c), (c, a))]
            faces.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        triangles = np.array(faces, int)
        marked = {tuple(sorted(e)) for a, b in marked if (a, b) in middle
                  for e in ((a, middle[a, b]), (middle[a, b], b))}
        edges, count = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                                 axis=0, return_counts=True)
        a, b = edges.T
        c, d = a, b
        moving = np.isin(np.arange(len(vertices)), edges)
        moving[list(locked)] = False
        if round_rims:
            # A free edge follows only its own neighbors, so the hem stays a clean curve.
            rim = np.zeros(len(vertices), bool)
            rim[edges[count == 1]] = True
            moving |= rim
            moving[list({v for e in marked for v in e})] = False
            a, b = edges[~rim[a] | (count == 1)].T
            c, d = edges[~rim[d] | (count == 1)].T
        degree = np.bincount(a, minlength=len(vertices)) + np.bincount(d, minlength=len(vertices))
        # The reverse pass counters the shrink of ordinary neighbor averaging.
        for _ in range(12):
            for amount in (.5, -.53):
                average = np.column_stack([np.bincount(a, vertices[b, k], minlength=len(vertices))
                                           + np.bincount(d, vertices[c, k], minlength=len(vertices)) for k in range(3)])
                delta = average / np.maximum(degree[:, None], 1) - vertices
                vertices[moving] += amount * delta[moving]
    # Restore size from the real body's original samples, in its own frame.
    a, b = original[used], vertices[used]
    matrix = np.linalg.lstsq(b - b.mean(axis=0), a - a.mean(axis=0), rcond=None)[0]
    scale = max(1., float(np.linalg.svd(matrix, compute_uv=False).max()))
    return vertices, triangles, normals, marked, scale


def _cluster(points, faces, fixed, spacing, boundary, euler):
    """Try a fast grid reduction; accept only a consistently wound manifold."""
    cells = np.floor((points - points.min(axis=0)) / spacing).astype(np.int64)
    cells[fixed, 0] = np.arange(len(points))[fixed] + int(cells[:, 0].max()) + 1
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    count = np.bincount(inverse)
    representative = np.full(len(count), len(points), int)
    np.minimum.at(representative, inverse, np.arange(len(points)))
    reduced = points.copy()
    for k in range(3):
        reduced[representative, k] = np.bincount(inverse, points[:, k]) / count
    mapping = representative[inverse]
    output = mapping[faces]
    keep = (output[:, 0] != output[:, 1]) & (output[:, 1] != output[:, 2]) & (output[:, 2] != output[:, 0])
    output = output[keep]
    if not len(output):
        return None
    old = points[faces[keep]]
    new = reduced[output]
    old_n = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    new_n = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
    if (np.sum(old_n * new_n, axis=1) <= .5 * np.linalg.norm(old_n, axis=1) * np.linalg.norm(new_n, axis=1)).any():
        return None
    _, first = np.unique(np.sort(output, axis=1), axis=0, return_index=True)
    output = output[np.sort(first)]
    directed = output[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, edge_inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2 or not np.array_equal(edges[counts == 1], boundary):
        return None
    if len(np.unique(output)) - len(edges) + len(output) != euler:
        return None
    order = np.argsort(edge_inverse, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    twice = counts == 2
    a, b = order[starts[twice]], order[starts[twice] + 1]
    if (directed[a] != directed[b, ::-1]).any():
        return None
    # One corner fan per vertex; this also catches pinched clusters.
    parent = np.arange(3 * len(output))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for x, y in zip(a, b):
        i, k = divmod(int(x), 3)
        j, l = divmod(int(y), 3)
        parent[root(3 * i + k)] = root(3 * j + (l + 1) % 3)
        parent[root(3 * i + (k + 1) % 3)] = root(3 * j + l)
    if len({root(i) for i in range(len(parent))}) != len(np.unique(output)):
        return None
    return reduced, output


def coarsen(vertices, triangles, protected=(), target=2500):
    """Collapse short interior edges, preserving boundaries and marked seams.

    The link test preserves topology. Local face tests reject flipped and
    thin triangles. Vertex numbers stay stable, including protected vertices.
    """
    if len(triangles) <= max(8000, target):
        return vertices, triangles
    points, faces = vertices.copy(), triangles.copy()
    used = np.ones(len(faces), bool)
    present = np.ones(len(points), bool)
    incident = [set() for _ in points]
    for i, face in enumerate(faces):
        for vertex in face:
            incident[int(vertex)].add(i)
    edges, counts = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                              axis=0, return_counts=True)
    fixed = np.zeros(len(points), bool)
    fixed[edges[counts == 1].ravel()] = True
    fixed[list(protected)] = True
    # Keep exact developments fast and exact, including a dense cylinder or cone.
    a, b, c = (points[faces[:, k]] for k in range(3))
    angles = np.zeros(len(points))
    for k, (u, v) in enumerate(((b - a, c - a), (c - b, a - b), (a - c, b - c))):
        value = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.sum(u * v, axis=1))
        np.add.at(angles, faces[:, k], value)
    interior = (~fixed) & (angles > 0)
    curvature = np.abs(angles[interior] - 2 * np.pi)
    # A cone has one concentrated tip; cutting it opens an exact development.
    if len(curvature) <= 4 or np.partition(curvature, -4)[:-4].sum() < .05:
        return vertices, triangles
    fixed[angles == 0] = True
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
    spacing = float(np.sqrt(2 * area / target))
    clustered = _cluster(points, faces, fixed, spacing, edges[counts == 1], len(np.unique(faces)) - len(edges) + len(faces))
    if clustered is not None and len(clustered[1]) < len(faces) * .6:
        return clustered
    candidates = edges[~fixed[edges].any(axis=1)]
    lengths = np.sum((points[candidates[:, 0]] - points[candidates[:, 1]])**2, axis=1)
    queue = [(float(length), int(a), int(b)) for length, (a, b) in zip(lengths, candidates)]
    heapq.heapify(queue)
    count = len(faces)
    while count > target and queue:
        length, a, b = heapq.heappop(queue)
        if not present[a] or not present[b]:
            continue
        shared = incident[a] & incident[b]
        if len(shared) != 2:
            continue
        current = float(np.sum((points[a] - points[b])**2))
        if current > length * 1.01:
            heapq.heappush(queue, (current, a, b))
            continue
        near_a = set(faces[list(incident[a])].ravel()) - {a}
        near_b = set(faces[list(incident[b])].ravel()) - {b}
        opposite = set(faces[list(shared)].ravel()) - {a, b}
        if near_a & near_b != opposite:
            continue
        affected = np.array(sorted((incident[a] | incident[b]) - shared), int)
        before = faces[affected]
        after = np.where(before == b, a, before)
        middle = (points[a] + points[b]) / 2
        old = points[before]
        new = points[after].copy()
        new[after == a] = middle
        old_normal = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        normal = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
        old_area, area = np.linalg.norm(old_normal, axis=1), np.linalg.norm(normal, axis=1)
        longest = np.max(np.sum((new - np.roll(new, 1, axis=1))**2, axis=2), axis=1)
        if ((area < old_area * .1).any()
                or (np.sum(normal * old_normal, axis=1) < .5 * old_area * area).any()
                or (longest > area * 40).any()):
            continue
        touched = incident[a] | incident[b]
        for i in touched:
            for vertex in faces[i]:
                incident[int(vertex)].discard(i)
        for i in shared:
            used[i] = False
        faces[affected] = after
        for i, face in zip(affected, after):
            for vertex in face:
                incident[int(vertex)].add(int(i))
        points[a] = middle
        present[b] = False
        count -= 2
        for vertex in near_a | near_b:
            vertex = int(vertex)
            if vertex != a and present[vertex] and not fixed[vertex]:
                u, v = sorted((a, vertex))
                heapq.heappush(queue, (float(np.sum((points[u] - points[v])**2)), u, v))
    return points, faces[used]


def _nearest(points, corners, candidates=16):
    """Closest points on a triangle mesh."""
    middle = corners.mean(axis=1)
    reach = np.linalg.norm(corners - middle[:, None], axis=2).max(axis=1)
    candidates = min(candidates, len(corners))
    result = np.empty_like(points)
    for start in range(0, len(points), 256):
        p = points[start:start + 256]
        near = np.linalg.norm(p[:, None] - middle, axis=2) - reach
        near = np.argpartition(near, candidates - 1, axis=1)[:, :candidates]
        each = np.repeat(p, candidates, axis=0)
        q, _ = measure.tri_closest_features(each, *corners[near.ravel()].transpose(1, 0, 2))
        distance = ((q - each)**2).sum(axis=1).reshape(-1, candidates)
        result[start:start + 256] = q.reshape(len(p), candidates, 3)[np.arange(len(p)), distance.argmin(axis=1)]
    return result


def _nearest_on(points, starts, ends):
    """Closest points on a set of lines."""
    along = ends - starts
    t = np.clip(np.einsum('ijk,jk->ij', points[:, None] - starts, along) / np.maximum((along**2).sum(axis=1), 1e-30), 0, 1)
    q = starts + t[:, :, None] * along
    return q[np.arange(len(points)), ((q - points[:, None])**2).sum(axis=2).argmin(axis=1)]


def even(vertices, triangles, marked=(), target=1500, passes=5):
    """The same surface in evenly sized triangles.

    Long and thin faces make strain, cuts and outlines ragged. Free edges may
    slide along their own curve; marked vertices stay exact.
    """
    corners = vertices[triangles]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2
    spacing = float(np.sqrt(4 / 3**.5 * area / target))
    points = [tuple(p) for p in vertices.tolist()]
    faces = {i: tuple(f) for i, f in enumerate(triangles.tolist())}
    around = [set() for _ in points]
    for i, face in faces.items():
        for v in face:
            around[v].add(i)
    edges, count = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
    marked = {tuple(sorted(e)) for e in marked}
    rim = {tuple(e) for e in edges[count == 1].tolist()}
    starts, ends = vertices[edges[count == 1]].transpose(1, 0, 2)
    still = {v for e in marked for v in e}
    # Corners and places where several edges meet also stay exact.
    beside = {}
    for a, b in rim:
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    for v, others in beside.items():
        if len(others) != 2:
            still.add(v)
            continue
        u, w = vertices[v] - vertices[others[0]], vertices[others[1]] - vertices[v]
        if u @ w < .7 * np.linalg.norm(u) * np.linalg.norm(w):
            still.add(v)

    def length(a, b):
        return math.dist(points[a], points[b])

    def normal(p, q, r):
        ux, uy, uz = q[0] - p[0], q[1] - p[1], q[2] - p[2]
        vx, vy, vz = r[0] - p[0], r[1] - p[1], r[2] - p[2]
        x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        size = math.sqrt(x * x + y * y + z * z)
        return (x / size, y / size, z / size) if size > 1e-30 else (0., 0., 0.)

    def agree(n, m, least):
        return n[0] * m[0] + n[1] * m[1] + n[2] * m[2] > least

    def all_edges():
        return {(a, b) if a < b else (b, a) for f in faces.values() for a, b in (f[:2], f[1:], (f[2], f[0]))}

    def replace_face(i, face):
        for v in faces[i]:
            around[v].discard(i)
        if face is None:
            del faces[i]
            return
        faces[i] = face
        for v in face:
            around[v].add(i)

    following = len(faces)
    for step in range(passes):
        queue = [(-length(*e), e) for e in all_edges() if length(*e) > spacing * 4 / 3]
        heapq.heapify(queue)
        while queue:
            _, (a, b) = heapq.heappop(queue)
            if not around[a] & around[b]:
                continue
            middle = len(points)
            points.append(tuple((x + y) / 2 for x, y in zip(points[a], points[b])))
            around.append(set())
            for group in (rim, marked):
                if (a, b) in group:
                    group.remove((a, b))
                    group |= {(a, middle), (b, middle)}
                    if group is marked:
                        still.add(middle)
            fresh = {a, b}
            for i in list(around[a] & around[b]):
                face = faces[i]
                fresh |= set(face)
                replace_face(i, tuple(middle if v == b else v for v in face))
                faces[following] = tuple(middle if v == a else v for v in face)
                for v in faces[following]:
                    around[v].add(following)
                following += 1
            for v in fresh:
                if length(v, middle) > spacing * 4 / 3:
                    heapq.heappush(queue, (-length(v, middle), (v, middle)))
        border = {v for e in rim for v in e} | still
        queue = [(length(*e), e) for e in all_edges() if length(*e) < spacing * .8]
        heapq.heapify(queue)
        while queue:
            before, (a, b) = heapq.heappop(queue)
            shared = around[a] & around[b]
            if not shared or abs(length(a, b) - before) > before * 1e-9:
                continue
            if b in still or (b in border and a not in border):
                a, b = b, a
            edge = (min(a, b), max(a, b))
            if b in still or (b in border and edge not in rim):
                continue
            near = [{v for i in around[x] for v in faces[i]} for x in (a, b)]
            if len(near[0] & near[1]) - 2 != len(shared):
                continue
            place = (points[a] if a in still or (a in border and b not in border)
                     else tuple((x + y) / 2 for x, y in zip(points[a], points[b])))
            if any(math.dist(place, points[v]) > spacing * 4 / 3 for v in near[0] | near[1] if v not in (a, b)):
                continue
            good = True
            for i in (around[a] | around[b]) - shared:
                old = [points[v] for v in faces[i]]
                if not agree(normal(*old), normal(*(place if v in (a, b) else points[v] for v in faces[i])), .7):
                    good = False
                    break
            if not good:
                continue
            for i in shared:
                replace_face(i, None)
            for i in list(around[b]):
                replace_face(i, tuple(a if v == b else v for v in faces[i]))
            for e in [e for e in rim if b in e] if b in border else ():
                rim.discard(e)
                other = e[0] if e[1] == b else e[1]
                if other != a:
                    rim.add((min(a, other), max(a, other)))
            points[a] = place
            for v in (near[0] | near[1]) - {a, b}:
                if length(a, v) < spacing * .8:
                    heapq.heappush(queue, (length(a, v), (min(a, v), max(a, v))))
        border = {v for e in rim for v in e}
        for a, b in sorted(all_edges() - rim - marked):
            shared = list(around[a] & around[b])
            if len(shared) != 2:
                continue
            c, d = (next(v for v in faces[i] if v not in (a, b)) for i in shared)
            if around[c] & around[d]:
                continue
            want = [(4 if v in border else 6) for v in (a, b, c, d)]
            have = [len(around[v]) + (v in border) for v in (a, b, c, d)]
            gain = (sum(abs(h - w) for h, w in zip(have, want))
                    - sum(abs(h + k - w) for h, w, k in zip(have, want, (-1, -1, 1, 1))))
            if gain <= 0 or len(around[a]) < 3 + (a not in border) or len(around[b]) < 3 + (b not in border):
                continue
            face = faces[shared[0]]
            k = face.index(a)
            first, second = (a, b) if face[(k + 1) % 3] == b else (b, a)
            # The two new faces keep the old winding.
            new = (first, d, c), (d, second, c)
            old = [normal(*(points[v] for v in faces[i])) for i in shared]
            if all(agree(normal(*(points[v] for v in f)), n, .8) for f in new for n in old):
                for i, f in zip(shared, new):
                    replace_face(i, f)
        # Slide vertices toward their neighbors, back onto the surface.
        place = np.array(points)
        current = np.array(list(faces.values()), int)
        pairs = np.array(sorted(all_edges()), int)
        hem = np.array(sorted(rim), int).reshape(-1, 2)
        on_hem = np.zeros(len(place), bool)
        on_hem[hem] = True
        fixed = np.zeros(len(place), bool)
        fixed[list(still)] = True
        used = np.unique(current)
        before_slide = place.copy()
        for _ in range(3):
            def average(links):
                degree = np.maximum(np.bincount(links.ravel(), minlength=len(place)), 1)
                return np.column_stack([np.bincount(links[:, 0], place[links[:, 1], k], minlength=len(place))
                                        + np.bincount(links[:, 1], place[links[:, 0], k], minlength=len(place))
                                        for k in range(3)]) / degree[:, None]
            moved = np.where(on_hem[:, None], average(hem), average(pairs))
            inside = used[~on_hem[used] & ~fixed[used]]
            edge = used[on_hem[used] & ~fixed[used]]
            a, b, c = (place[current[:, k]] for k in range(3))
            face_normals = np.cross(b - a, c - a)
            upright = np.zeros_like(place)
            for k in range(3):
                np.add.at(upright, current[:, k], face_normals)
            upright /= np.maximum(np.linalg.norm(upright, axis=1)[:, None], 1e-30)
            delta = moved - place
            delta -= (delta * upright).sum(axis=1)[:, None] * upright
            place[inside] += .6 * delta[inside]
            if len(edge):
                place[edge] = _nearest_on(.4 * place[edge] + .6 * moved[edge], starts, ends)
        place[inside] = _nearest(place[inside], corners)
        old = before_slide[current]
        old_normal = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        for _ in range(8):
            new = place[current]
            new_normal = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
            bad = (new_normal * old_normal).sum(axis=1) <= .1 * (old_normal**2).sum(axis=1)
            if not bad.any():
                break
            place[np.unique(current[bad])] = before_slide[np.unique(current[bad])]
        else:
            place = before_slide
        points = [tuple(p) for p in place.tolist()]
    current = np.array([faces[i] for i in sorted(faces)], int)
    return np.array(points), current, marked
