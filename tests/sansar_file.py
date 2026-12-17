# SPDX-License-Identifier: Apache-2.0
"""Read particle positions and triangle corners back from an exported garment."""

import numpy as np

from designblender.export import sansar_glb, sansar_v3_check


def client_frame(anchor, positions, previous=None):
    """Evaluate the spec independently of the exporter's frame and bind code."""
    points = positions[anchor['particles']]
    p = anchor['posWeights'] @ points
    u = anchor['uWeights'] @ (points - points[0])
    v = anchor['vWeights'] @ (points - points[0])
    normal = np.cross(u, v)
    a, b, c = np.linalg.norm([u, v, normal], axis=1)
    if a and b and c >= 1e-4 * a * b:
        diagonal = u / a + v / b
        if np.linalg.norm(diagonal) >= 1e-4:
            n = normal / c
            d1 = diagonal / np.linalg.norm(diagonal)
            d2 = np.cross(n, d1)
            t, bitangent = (d1 - d2) / np.sqrt(2), (d1 + d2) / np.sqrt(2)
            return np.vstack((np.column_stack((t, bitangent, n, p)), [0, 0, 0, 1]))
    if previous is None:
        raise ValueError("Degenerate part frame at bind")
    result = previous.copy()
    result[:3, 3] = p
    return result


def client_pose(anchor, drape, bind, moved):
    initial = client_frame(anchor, drape)
    local = np.linalg.inv(initial) @ bind
    return client_frame(anchor, moved, initial) @ local


class Cloth:
    def __init__(self, data):
        access = sansar_v3_check.read_checked(data)
        self.doc, self.binary, self.read = access.doc, access.binary, access.read
        self.extension = self.doc['extensions'][sansar_glb.EXTENSION]
        self.positions = np.empty((self.extension['particleCount'], 3))
        faces, rest, owners, uv = [], [], [], []
        for primitive in self.doc['meshes'][0]['primitives']:
            attrs = primitive['attributes']
            ids = self.read(attrs['_SANSAR_PARTICLE']).astype(int)
            xyz = self.read(attrs['POSITION'])
            self.positions[ids] = xyz[:, [0, 2, 1]] * (1, -1, 1)  # glTF Y up to Sansar Z up
            corners = self.read(primitive['indices']).reshape(-1, 3)
            faces.append(ids[corners])
            rest.append(self.read(attrs['_SANSAR_REST'])[corners])
            owners.append(self.read(attrs['_SANSAR_PIECE'])[corners[:, 0]])
            uv.append(self.read(attrs['TEXCOORD_0'])[corners])
        self.triangles = np.concatenate(faces)
        self.corner_rest = np.concatenate(rest).astype(float)
        self.triangle_piece = np.concatenate(owners).astype(int)
        self.corner_uvs = np.concatenate(uv)
        self.corner_uvs[:, :, 1] = 1 - self.corner_uvs[:, :, 1]


def welded_particle_ids(mesh):
    """Independently compute welded particle IDs from mesh seam chains."""
    n = len(mesh.rest)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for chain in mesh.chains:
        if chain.gap:
            continue
        for a, b in zip(chain.a.tolist(), chain.b.tolist()):
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
    roots = sorted({find(v) for v in range(n)})
    root_to_pid = {r: pid for pid, r in enumerate(roots)}
    return np.array([root_to_pid[find(v)] for v in range(n)], dtype=int)
