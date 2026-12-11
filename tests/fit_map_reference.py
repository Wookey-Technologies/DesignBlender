# SPDX-License-Identifier: Apache-2.0
"""Original scalar distance preparation, for regression comparisons."""

import numpy as np
from designblender.core.measure import tri_closest_features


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
        parent = np.arange(n)

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        edges = {}
        for tri in self.triangles:
            for a, b in zip(tri, np.roll(tri, -1)):
                parent[root(b)] = root(a)
                edges.setdefault((min(a, b), max(a, b)), []).append((a, b))
        groups = np.array([root(i) for i in range(n)])
        labels = groups[self.triangles[:, 0]]
        a, b, c = self.corners.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(lengths[:, None], 1e-30)
        bad = {groups[a] for (a, b), uses in edges.items()
               if len(uses) != 2 or uses[0] != uses[1][::-1]}
        bad.update(labels[lengths <= 1e-18])
        for label in np.unique(labels):
            own = labels == label
            # Subtract a local origin to retain precision far from world zero.
            origin = a[own][0]
            volume = np.einsum('ij,ij->', a[own] - origin,
                               np.cross(b[own] - origin, c[own] - origin))
            if abs(volume) <= 1e-18:
                bad.add(label)
            elif volume < 0:
                normals[own] *= -1
        self.known = ~np.isin(labels, list(bad))
        vertex_normals = np.zeros((n, 3))
        for k in range(3):
            u = self.corners[:, (k + 1) % 3] - self.corners[:, k]
            v = self.corners[:, (k + 2) % 3] - self.corners[:, k]
            angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum('ij,ij->i', u, v))
            for axis in range(3):
                vertex_normals[:, axis] += np.bincount(self.triangles[:, k],
                    weights=angle * normals[:, axis], minlength=n)
        edge_normals = {edge: np.zeros(3) for edge in edges}
        for tri, normal in zip(self.triangles, normals):
            for u, v in ((0, 1), (0, 2), (1, 2)):
                edge_normals[tuple(sorted((tri[u], tri[v])))] += normal
        self.normals = np.empty((len(self.triangles), 7, 3))
        self.normals[:, :3] = vertex_normals[self.triangles]
        for k, (u, v) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
            self.normals[:, k] = [edge_normals[tuple(sorted((t[u], t[v])))] for t in self.triangles]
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
