# SPDX-License-Identifier: Apache-2.0
"""Where pieces start in 3D, from their Placement."""

import numpy as np


class PlacementError(ValueError):
    """The piece cannot be placed. The message says why."""


def rotation_matrix(quaternion):
    w, x, y, z = np.asarray(quaternion, float) / np.linalg.norm(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def positions(garment, piece, rest):
    """World positions of (k, 2) points given in the piece's own frame."""
    placement = piece.placement
    if placement is None:
        raise PlacementError(f"{piece.name} is not placed in 3D yet")
    if placement.guide is not None:
        raise PlacementError(f"{piece.name}: placing on guides is not supported yet")
    flat = np.column_stack([rest, np.zeros(len(rest))])
    return flat @ rotation_matrix(placement.rotation).T + placement.location
