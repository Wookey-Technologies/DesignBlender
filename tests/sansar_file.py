# SPDX-License-Identifier: Apache-2.0
"""Read particle positions and triangle corners back from an exported garment."""

import numpy as np

from designblender.export import sansar_glb, sansar_v2_check


class Cloth:
    def __init__(self, data):
        self.doc = sansar_v2_check.check(data)
        self.extension = self.doc['extensions'][sansar_glb.EXTENSION]
        _, self.binary = sansar_glb.read_glb(data)
        self.read = sansar_v2_check.Accessors(self.doc, self.binary).read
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
