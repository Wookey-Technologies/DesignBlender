# SPDX-License-Identifier: Apache-2.0
"""Spread hardware loads in the flat cloth, keeping their fastening centers."""
import numpy as np

from ..core import drape

# Added mass / incident cloth mass. Keep one scale for all parts on a piece,
# so overlapping footprints retain each part's center and relative weight.
MAX_RATIO = 10000


def _hull(points):
    points = sorted(set(map(tuple, points)))
    def half(values):
        result = []
        for p in values:
            while len(result) > 1:
                a, b = np.subtract(result[-1], result[-2]), np.subtract(p, result[-1])
                if a[0]*b[1] - a[1]*b[0] > 0:
                    break
                result.pop()
            result.append(p)
        return result
    return np.array(half(points)[:-1] + half(points[::-1])[:-1]).reshape(-1, 2)


def _balance(points, areas):
    """Positive area weights with zero first moment about the fastening."""
    scale = np.linalg.norm(points, axis=1).max()
    if scale == 0:
        return areas / areas.sum()
    points = points / scale
    tilt = np.zeros(2)
    prior = np.log(np.maximum(areas, 1e-30))
    for _ in range(80):
        log = prior + points @ tilt
        weights = np.exp(log - log.max())
        weights /= weights.sum()
        mean = weights @ points
        if np.linalg.norm(mean) < 1e-12:
            return weights
        centered = points - mean
        covariance = (centered.T * weights) @ centered
        step = np.linalg.lstsq(covariance, mean, rcond=1e-12)[0]
        # Bound the change in log weights near an edge or a very small part.
        tilt -= step / max(1, np.max(np.abs(points @ step))/2)
    return None


def point_masses(garment, mesh, metric, fabrics, triangle_fabric, footprints=None):
    """Return optional kilograms per point and designer-facing limit messages.

    Footprints map part IDs to projected mesh points in the piece's flat frame.
    Missing meshes still load the triangle holding the fastening.
    """
    if not any(x.weight for p in garment.pieces if p.id in mesh.pieces for x in p.hardware):
        return [], []
    triangles = mesh.triangles
    a, b, c = metric.transpose(1, 0, 2)
    u, v = b-a, c-a
    areas = np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0])/6
    base, support = np.zeros(len(mesh.rest)), np.zeros(len(mesh.rest))
    density = np.array([f.density for f in fabrics])[triangle_fabric]
    for k in range(3):
        np.add.at(base, triangles[:, k], areas*density)
        np.add.at(support, triangles[:, k], areas)
    result, warnings = np.zeros(len(mesh.rest)), []
    for pi, pid in enumerate(mesh.pieces):
        piece = garment.piece(pid)
        own = triangles[mesh.triangle_piece == pi]
        load = np.zeros(len(mesh.rest))
        for item in piece.hardware:
            if not item.weight:
                continue
            found, bary = drape._locate(mesh.rest, own, np.array([item.position]))
            if found[0] < 0:
                warnings.append(f'Hardware {item.name} on {piece.name}: place the fastening on cloth to carry its weight.')
                continue
            anchor = own[found[0]]
            ids, weights = anchor, np.maximum(bary[0], 0)
            footprint = (footprints or {}).get(item.id)
            if footprint is not None:
                hull = _hull(footprint)
                if len(hull) >= 3:
                    ids = np.flatnonzero(mesh.vertex_piece == pi)
                    points = mesh.rest[ids]
                    inside = np.ones(len(ids), bool)
                    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
                        d, q = b-a, points-a
                        inside &= d[0]*q[:, 1] - d[1]*q[:, 0] >= -1e-14
                    ids = np.union1d(ids[inside], anchor)
                    weights = _balance(mesh.rest[ids]-item.position, support[ids])
                    if weights is None:
                        ids, weights = anchor, np.maximum(bary[0], 0)
            load[ids] += item.weight/1000 * weights/weights.sum()
        used = load > 0
        if used.any():
            factor = min(1., float(np.min(MAX_RATIO*base[used]/load[used])))
            if factor < 1:
                grams = load.sum()*factor*1000
                amount = f'{grams:.1f}' if grams >= 1 else f'{grams:.3g}'
                warnings.append(f'Hardware on {piece.name} is too heavy for this cloth: using '
                                f'{amount} of {load.sum()*1000:g} g for stability. '
                                'Use lighter parts or a wider fastening footprint.')
            result += load*factor
    return result, warnings
