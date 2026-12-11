# SPDX-License-Identifier: Apache-2.0
"""Two grips of cloth on one thread, or a grip and a place on the body."""

from dataclasses import dataclass

import numpy as np

from ..core import measure, tacks
from .holds import DEFAULT_STIFFNESS
from .point_holds import Patch, patch

RADIUS = .01  # m, the same grip as a button's
# A tenth of a pin's: it only holds cloth, so hanging cloth may still swing.
STIFFNESS = DEFAULT_STIFFNESS


@dataclass
class TackHold:
    id: str
    a: Patch
    b: Patch | None  # None: held to the body at target
    target: np.ndarray | None
    length: float
    side: int = 0  # of b's cloth that a folds onto: front 1, back -1


def _inside(mesh, grip):
    """How far a grip is from its piece's outline."""
    faces = mesh.triangles[mesh.triangle_piece == mesh.vertex_piece[grip.triangle[0]]]
    ends, count = np.unique(np.sort(np.concatenate((faces[:, :2], faces[:, 1:], faces[:, ::2])), axis=1),
                            axis=0, return_counts=True)
    rim = np.unique(ends[count == 1])
    return np.linalg.norm(mesh.rest[rim] - grip.center(mesh.rest), axis=1).min()


def tack_holds(garment, mesh, body_points=None):
    """(holds, warnings). body_points gives each body tack's place in the scene."""
    result, warnings = [], []
    for tack in garment.tacks:
        ends = tacks.ends(garment, tack)
        if any(piece.id not in mesh.pieces for piece, _ in ends):
            continue  # its piece is off or not placed, which is already reported
        if all(piece.state == 'frozen' for piece, _ in ends):
            continue
        names = ' and '.join(dict.fromkeys(piece.name for piece, _ in ends))
        grips = [patch(mesh, piece.id, point.position, RADIUS) for piece, point in ends]
        if any(grip is None for grip in grips):
            warnings.append(f'{names}: a tack outside its cloth was ignored.')
            continue
        for grip in grips:
            grip.stiffness *= np.pi * RADIUS**2 * STIFFNESS / grip.stiffness.sum()
        if tack.b is None:
            target = (body_points or {}).get(tack.id)
            if target is None:
                continue  # the caller says why
            result.append(TackHold(tack.id, grips[0], None, np.asarray(target, float), tack.length))
        elif set(grips[0].vertices) & set(grips[1].vertices):
            warnings.append(f'{names}: the two ends of a tack are too close for this particle distance, '
                            'so it was left out. Use a smaller particle distance or move the ends apart.')
        else:
            # The end nearer its outline is the freer one, and folds onto the other.
            order = sorted((0, 1), key=lambda i: (ends[i][0].state == 'frozen', _inside(mesh, grips[i])))
            result.append(TackHold(tack.id, *(grips[i] for i in order), None, tack.length,
                                   1 if tack.side == 'front' else -1))
    return result, warnings


def on_body(target, bodies):
    """The nearest triangle's vertices, counted through every body, and weights."""
    from .moving import surface
    vertices, triangles = surface(bodies)
    corners = vertices[triangles]
    feet, _ = measure.tri_closest_features(target, *corners.transpose(1, 0, 2))
    face = int(np.argmin(np.linalg.norm(feet - target, axis=1)))
    tri = corners[face]
    uv = np.linalg.lstsq((tri[1:] - tri[0]).T, feet[face] - tri[0], rcond=None)[0]
    return triangles[face], np.r_[1 - uv.sum(), uv]
