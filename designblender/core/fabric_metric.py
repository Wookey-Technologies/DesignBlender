# SPDX-License-Identifier: Apache-2.0
"""Fabric rest coordinates shared by simulation and saved-drape measurements."""

import numpy as np


def rest_metric(garment, mesh):
    pieces = {p.id: p for p in garment.pieces}
    grain, shrink = [], []
    for piece_id in mesh.pieces:
        piece = pieces.get(piece_id)
        grain.append(piece.grain if piece is not None else 0)
        shrink.append((1 - piece.shrink_weft / 100, 1 - piece.shrink_warp / 100)
                      if piece is not None else (1, 1))
    angle = np.asarray(grain)[mesh.triangle_piece]
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    corners = mesh.rest[mesh.triangles]
    x, y = corners[..., 0], corners[..., 1]
    metric = np.stack((x * cos + y * sin, y * cos - x * sin), axis=-1)
    return metric * np.asarray(shrink)[mesh.triangle_piece, None, :]
