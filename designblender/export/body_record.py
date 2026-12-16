# SPDX-License-Identifier: Apache-2.0
"""Body identity for a stored drape, following the draft Sansar v3 format."""

import hashlib

import numpy as np

# Add SHA-256 -> body ID entries here when Sansar publishes a reference list.
REFERENCE_BODIES = {}


def mesh_sha256(positions, triangles):
    """Hash the world-space body passed to the solver, in glTF axes.

    The draft's Body and Conventions sections are read literally: (x, y, z)
    becomes (x, z, -y), with no facing correction or recentering. Keep the
    solver's vertex order, triangle order and winding. Round only by casting
    to little-endian float32; append little-endian uint32 triangle indices,
    with no header or padding. The draft does not specify canonical ordering
    or further rounding.
    """
    world = np.asarray(positions)
    gltf = world[:, [0, 2, 1]].copy()
    gltf[:, 2] *= -1
    digest = hashlib.sha256(gltf.astype("<f4").tobytes())
    digest.update(np.asarray(triangles, dtype="<u4").tobytes())
    return digest.hexdigest()
