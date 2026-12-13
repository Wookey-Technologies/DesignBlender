# SPDX-License-Identifier: Apache-2.0
"""Lengths shared by miniature cloth, sewing, checks and export."""

import math

import numpy as np

from . import curves, editing

_SMALL = 1 / 32
_ORDINARY = .05


def _span(points, owners):
    low = np.full((int(np.max(owners)) + 1, points.shape[1]), np.inf)
    high = -low
    np.minimum.at(low, owners, points)
    np.maximum.at(high, owners, points)
    return float((high - low).max())


def unit(rest, owners, positions=None, *, outline_unit=None):
    """Use the outline when known, or estimate from raw solver charts."""
    if not len(rest):
        return 1.
    if outline_unit is None:
        # Physical samples without a pattern keep their original clearance.
        span = _span(rest, owners)
        outline_unit = _unit(span) if span < _SMALL else 1.
    if outline_unit < 1 and positions is not None:
        # Small charts can describe full-size surfaces. Measure distances
        # within each panel so turning it cannot change the decision.
        _, first, index = np.unique(owners, return_index=True, return_inverse=True)
        reach = np.linalg.norm(positions - positions[first[index.ravel()]], axis=1)
        if reach.max() > math.sqrt(2) * _ORDINARY:
            return 1.
    return outline_unit


def _width(outline):
    corners = []
    for edge in outline:
        if curves.is_line(edge):
            corners.append(edge[0])
        else:
            corners.extend(curves.bounds(edge))
    return np.ptp(corners, axis=0).max()


def pattern_unit(pieces, *, scale=1.):
    """Use placed pieces, or the whole draft before its first placement."""
    active = [p for p in pieces if p.state != 'off' and p.outline]
    placed = [p for p in active if p.placement is not None]
    width = max((_width(editing.edge_curve(p, e) for e in p.outline)
                 for p in placed or active), default=0.)
    return _unit(width * scale)


def _unit(span):
    """Scene meters per working meter. Ease back to scene scale above 31.25 mm."""
    span = float(np.float32(span))
    if 0 < span < _SMALL:
        return math.ldexp(1., math.frexp(span)[1])
    if _SMALL <= span < _ORDINARY:
        # Avoid a 32-fold jump in clearance when Fit grows a small garment.
        return _SMALL ** ((_ORDINARY - span) / (_ORDINARY - _SMALL))
    return 1.


def mesh_unit(mesh):
    """Include the tips of curved edges even when no particle lands there."""
    if getattr(mesh, 'source_unit', None) is not None:
        return mesh.source_unit
    if not len(mesh.rest):
        return 1.
    span = _span(mesh.rest, mesh.vertex_piece)
    if span >= _ORDINARY:
        return 1.
    pattern = getattr(mesh, 'pattern', None) or {}
    width = 0.
    for pid in mesh.pieces:
        panel = pattern.get(pid)
        if not panel or not panel.get('structure'):
            return _unit(span)
        outline = [panel['edges'][key] for key, _, _ in panel['structure'][0]]
        # A caller can resize the rest coordinates alone. An outline whose
        # anchors no longer fit the chart cannot describe that mesh.
        anchors = np.ptp([edge[0] for edge in outline], axis=0).max()
        if anchors > span and not np.isclose(anchors, span):
            return _unit(span)
        width = max(width, _width(outline))
    return _unit(width)


def mm(meters):
    """Keep small positive gaps and fabric thicknesses visible."""
    value = meters * 1000
    return f'{value:.1f}' if value >= .1 else f'{value:.4g}'
