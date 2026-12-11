# SPDX-License-Identifier: Apache-2.0
"""Fit measurements on the solver's rest metric and collision surface."""

import numpy as np

from .measure import tri_closest_features


class Stretch:
    def __init__(self, metric, triangles, pieces):
        self.triangles = np.asarray(triangles, int)
        metric = np.asarray(metric, float)
        u, v = metric[:, 1] - metric[:, 0], metric[:, 2] - metric[:, 0]
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        self.area = np.abs(det) / 2
        good = self.area > 1e-18
        reciprocal = np.divide(1, det, out=np.zeros_like(det), where=good)
        self.inverse = np.stack((v[:, 1], -v[:, 0], -u[:, 1], u[:, 0]), axis=1)
        self.inverse *= reciprocal[:, None]
        # A sewn point may belong to two pieces. Each keeps its own average.
        pairs = np.column_stack((np.repeat(pieces, 3), self.triangles.ravel()))
        unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
        self.vertices = unique[:, 1]
        self.corners = inverse.reshape(-1, 3).astype(np.int32)
        self.weights = np.repeat(self.area, 3)
        self.total = np.bincount(inverse, weights=self.weights, minlength=len(unique))

    def measure(self, positions, mode='STRETCH', scale=1):
        """Percent extension; negative values are compression, never tightness."""
        p = np.asarray(positions)[self.triangles]
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        i = self.inverse / scale
        weft = a * i[:, 0:1] + b * i[:, 2:3]
        warp = a * i[:, 1:2] + b * i[:, 3:4]
        x, y = np.einsum('ij,ij->i', weft, weft), np.einsum('ij,ij->i', warp, warp)
        if mode == 'ALONG':
            stretch = np.sqrt(y)
        elif mode == 'ACROSS':
            stretch = np.sqrt(x)
        else:
            shear = np.einsum('ij,ij->i', weft, warp)
            stretch = np.sqrt(np.maximum(0, (x + y + np.hypot(x - y, 2 * shear)) / 2))
        extension = (stretch - 1) * 100
        sums = np.bincount(self.corners.ravel(), weights=np.repeat(extension, 3) * self.weights,
                           minlength=len(self.vertices))
        return np.divide(sums, self.total, out=np.zeros_like(sums), where=self.total > 0)


class Surface:
    """Signed closest distance where a component is closed and consistently wound.

    An accelerator may supply nearest face indices. All projection and sign
    calculations stay here; open or damaged components have unsigned distances.
    """

    def __init__(self, positions, triangles):
        self.positions = np.array(positions, float, copy=True)
        self.triangles = np.array(triangles, int, copy=True)
        self.corners = self.positions[self.triangles]
        n = len(self.positions)
        # Sort undirected edges once for winding checks and edge normals.
        edges = self.triangles[:, ((0, 1), (0, 2), (1, 2))].reshape(-1, 2)
        keys = edges.min(axis=1) * n + edges.max(axis=1)
        order = np.argsort(keys, kind='stable')
        starts = np.r_[0, np.flatnonzero(np.diff(keys[order])) + 1]
        counts = np.diff(np.r_[starts, len(edges)])
        unique = edges[order[starts]]
        groups = np.arange(n)
        u, v = unique.T
        while True:
            low = np.minimum(groups[u], groups[v])
            new = groups.copy()
            np.minimum.at(new, groups[u], low)
            np.minimum.at(new, groups[v], low)
            new = new[new]
            if np.array_equal(new, groups):
                break
            groups = new
        labels, first, inverse = np.unique(groups[self.triangles[:, 0]],
                                           return_index=True, return_inverse=True)
        a, b, c = self.corners.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(lengths[:, None], 1e-30)
        direction = np.where(edges[:, 0] < edges[:, 1], 1, -1).reshape(-1, 3)
        direction[:, 1] *= -1
        balanced = np.add.reduceat(direction.ravel()[order], starts) == 0
        bad = np.zeros(n, bool)
        bad[groups[unique[(counts != 2) | ~balanced, 0]]] = True
        bad[groups[self.triangles[lengths <= 1e-18, 0]]] = True
        # A local origin retains precision far from world zero.
        origin = a[first][inverse]
        volume = np.bincount(inverse, weights=np.einsum('ij,ij->i', a - origin,
                                      np.cross(b - origin, c - origin)))
        bad[labels[np.abs(volume) <= 1e-18]] = True
        normals[volume[inverse] < 0] *= -1
        self.known = ~bad[labels[inverse]]
        vertex_normals = np.zeros((n, 3))
        for k in range(3):
            u = self.corners[:, (k + 1) % 3] - self.corners[:, k]
            v = self.corners[:, (k + 2) % 3] - self.corners[:, k]
            angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum('ij,ij->i', u, v))
            for axis in range(3):
                vertex_normals[:, axis] += np.bincount(self.triangles[:, k],
                    weights=angle * normals[:, axis], minlength=n)
        summed = np.add.reduceat(np.repeat(normals, 3, axis=0)[order], starts, axis=0)
        edge_normals = np.empty((len(edges), 3))
        edge_normals[order] = np.repeat(summed, counts, axis=0)
        self.normals = np.empty((len(self.triangles), 7, 3))
        self.normals[:, :3] = vertex_normals[self.triangles]
        self.normals[:, 3:6] = edge_normals.reshape(-1, 3, 3)
        self.normals[:, 6] = normals

    def nearest(self, points):
        """Reference query; viewport code supplies a spatial index for large bodies."""
        a, b, c = self.corners.transpose(1, 0, 2)
        faces = []
        for point in points:
            q, _ = tri_closest_features(point, a, b, c)
            faces.append(np.argmin(np.einsum('ij,ij->i', q - point, q - point)))
        return np.asarray(faces, int)

    def measure(self, points, faces=None):
        """Distances in meters, with a flag where their sign is known."""
        points = np.asarray(points, float)
        if faces is None:
            faces = self.nearest(points)
        a, b, c = self.corners[faces].transpose(1, 0, 2)
        q, feature = tri_closest_features(points, a, b, c)
        delta = points - q
        distance = np.linalg.norm(delta, axis=1)
        known = self.known[faces]
        inward = np.einsum('ij,ij->i', delta, self.normals[faces, feature]) < 0
        distance[known & inward] *= -1
        return distance, known


# Blue through green to yellow; compression stays at the neutral blue end.
_STRETCH = np.array(((.12, .24, .40), (.10, .43, .52), (.23, .64, .50),
                     (.62, .78, .36), (.98, .89, .24)))
# Purple / pale neutral / orange avoids a red-green distinction.
_DISTANCE = np.array(((.37, .19, .58), (.66, .51, .75), (.91, .91, .88),
                      (.91, .62, .32), (.68, .29, .08)))


def colors(values, limit, distance=False):
    table = _DISTANCE if distance else _STRETCH
    t = np.clip((np.asarray(values) / limit + 1) / 2 if distance else np.asarray(values) / limit, 0, 1)
    return np.column_stack([np.interp(t, np.linspace(0, 1, len(table)), table[:, k])
                            for k in range(3)] + [np.ones_like(t)]).astype(np.float32)


def weights(triangle, point):
    """How much each corner counts at a point, or None on a triangle without area."""
    a, b = triangle[1] - triangle[0], triangle[2] - triangle[0]
    p = point - triangle[0]
    aa, ab, bb = a @ a, a @ b, b @ b
    det = aa * bb - ab * ab
    if det <= 1e-30:
        return None
    u, v = ((p @ a) * bb - (p @ b) * ab) / det, ((p @ b) * aa - (p @ a) * ab) / det
    return np.array((1 - u - v, u, v))


def interpolate(triangle, point, values):
    """Read the same piece-local point values that the viewport interpolates."""
    found = weights(triangle, point)
    return None if found is None else float(found @ values)
