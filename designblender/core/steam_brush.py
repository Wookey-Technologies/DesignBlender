# SPDX-License-Identifier: Apache-2.0
"""A surface brush follows triangle edges and sewn connections."""

import heapq

import numpy as np

from . import sizes, steam


def falloff(distance, radius):
    u = np.clip(1 - np.asarray(distance) / radius, 0, 1)
    return u * u * (3 - 2 * u)


class Surface:
    def __init__(self, garment, mesh, seams=()):
        self.mesh = mesh
        self.neighbors = [set() for _ in mesh.rest]
        self.faces = [set() for _ in mesh.rest]
        for f, tri in enumerate(mesh.triangles):
            for a, b in zip(tri, np.roll(tri, -1)):
                self.neighbors[a].add(int(b))
                self.neighbors[b].add(int(a))
                self.faces[a].add(f)
        for a, b in seams:
            for i, j in zip(a, b):
                self.neighbors[i].add(int(j))
                self.neighbors[j].add(int(i))
        self.fields, self.local = {}, {}
        for pid in mesh.pieces:
            piece = garment.piece(pid)
            base = sizes.at_size(garment, garment.base_size).piece(pid) if garment.size_base else piece
            self.fields[pid] = steam.grid(base)
            self.local[pid] = (base, piece)
        self.samples = {}

    def _samples(self, face):
        if face in self.samples:
            return self.samples[face]
        mesh = self.mesh
        pid = mesh.pieces[mesh.triangle_piece[face]]
        field = self.fields[pid]
        corners = mesh.rest[mesh.triangles[face]]
        base, current = self.local[pid]
        ids = list(current.points)
        points = corners
        if base is not current:
            points = sizes._field([current.points[i] for i in ids], [base.points[i] for i in ids], corners)
        xy = steam.coordinates(field, points)
        low, high = np.floor(xy.min(axis=0)).astype(int), np.ceil(xy.max(axis=0)).astype(int)
        indexes = np.array([(i, j) for i in range(low[0], high[0]+1) for j in range(low[1], high[1]+1)])
        positions = steam.nodes(field, indexes)
        if base is not current:
            positions = sizes._field([base.points[i] for i in ids], [current.points[i] for i in ids], positions)
        uv = (positions - corners[0]) @ np.linalg.inv((corners[1:] - corners[0]).T).T
        weights = np.column_stack((1-uv.sum(axis=1), uv))
        own = (weights >= -1e-8).all(axis=1)
        self.samples[face] = indexes[own], weights[own]
        return self.samples[face]

    def stamp(self, garment, positions, face, point, radius, facing=None):
        mesh = self.mesh
        distances = np.full(len(positions), np.inf)
        queue = []
        visited_faces = {face}
        for v in mesh.triangles[face]:
            distances[v] = np.linalg.norm(positions[v]-point)
            heapq.heappush(queue, (distances[v], int(v)))
        while queue:
            distance, v = heapq.heappop(queue)
            if distance > distances[v] or distance > radius:
                continue
            visited_faces.update(self.faces[v])
            for other in self.neighbors[v]:
                candidate = distance + np.linalg.norm(positions[v]-positions[other])
                if candidate < distances[other] and candidate <= radius:
                    distances[other] = candidate
                    heapq.heappush(queue, (candidate, other))
        stamps = {}
        for f in visited_faces:
            if facing is not None:
                a, b, c = positions[mesh.triangles[f]]
                if np.dot(np.cross(b-a, c-a), facing) >= 0:
                    continue
            pid = mesh.pieces[mesh.triangle_piece[f]]
            piece = garment.piece(pid)
            if piece.state != 'active':
                continue
            indexes, weights = self._samples(f)
            if not len(indexes):
                continue
            tri = mesh.triangles[f]
            points = weights @ positions[tri]
            distance = np.min(np.linalg.norm(points[:, None] - positions[tri], axis=2)
                              + distances[tri], axis=1)
            if f == face:
                distance = np.linalg.norm(points-point, axis=1)
            values = falloff(distance, radius)
            field, touched = stamps.setdefault(pid, (steam.grid(piece) if piece.steam else self.fields[pid], {}))
            cached = self.fields[pid]
            stored = indexes
            if (field.cell, field.origin, field.axes) != (cached.cell, cached.origin, cached.axes):
                stored = np.rint(steam.coordinates(field, steam.nodes(cached, indexes))).astype(int)
            for ij, value in zip(stored, values):
                if value > 0:
                    key = f'{ij[0]},{ij[1]}'
                    touched[key] = max(touched.get(key, 0), float(value))
        return {pid: row for pid, row in stamps.items() if row[1]}
