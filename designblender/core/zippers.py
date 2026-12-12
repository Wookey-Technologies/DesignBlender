# SPDX-License-Identifier: Apache-2.0
"""Zipper hardware on evaluated front triangles, independent of the cloth mesh."""

import numpy as np

from . import cloth_scale, curves, drape, editing, sewing, shaping

MAX_TEETH = 4096  # per seam, regardless of particle distance


def side_points(garment, spans, fractions, *, strict=False, ends=None):
    """Piece, flat position, walked tangent and inward sign at each fraction."""
    owners = garment.edge_owners()
    lengths = np.array([sewing.span_length(owners, span) for span in spans])
    if not lengths.any() or (strict and min(lengths) <= 0):
        raise editing.EditError("The seam has an edge with no length")
    # A corner can sit on its neighbor while the pattern is being repaired.
    spans = [span for span, length in zip(spans, lengths) if length > 0]
    lengths = lengths[lengths > 0]
    stops = np.r_[0, np.cumsum(lengths)]
    if ends is not None:
        # Use the same span boundaries as the pairing. A slider stopping
        # exactly at a break rests on the last sewn piece.
        stops = np.r_[0., ends]
        lengths = np.diff(stops)
    along = np.asarray(fractions) * stops[-1]
    # At a corner Match at Seam takes the outgoing tangent. Adding the
    # lengths of split spans can put the midpoint just short of that corner.
    lookup = along - 1e-12 if ends is not None else along
    if strict and len(spans) > 1 and cloth_scale.pattern_unit(garment.pieces) < 1:
        lookup = along + 4 * np.spacing(along)
    which = np.searchsorted(stops, lookup, side='left' if ends is not None else 'right')
    which = np.clip(which - 1, 0, len(spans)-1)
    result, inward = [], {}
    for distance, index in zip(along, which):
        span = spans[index]
        piece, edge = owners[span.edge]
        part = np.clip((distance-stops[index]) / lengths[index], 0, 1)
        fraction = span.start + part * (span.end-span.start)
        curve = editing.edge_curve(piece, edge)
        t = float(curves.fraction_to_t(curve, fraction))
        direction = 1 if span.end > span.start else -1
        if piece.id not in inward:
            inward[piece.id] = 1 if shaping._path_signed_area(piece, piece.outline) > 0 else -1
        result.append((piece.id, curves.evaluate(curve, t), curves.tangent(curve, t) * direction,
                       inward[piece.id] * direction))
    return result


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-30)


def _sample(garment, spans, fractions, surface, ends=None):
    pieces, own, rest, cloth = surface
    points = side_points(garment, spans, fractions, ends=ends)
    n = len(points)
    centers, tangents, normals, inward = (np.zeros((n, 3)) for _ in range(4))
    valid = np.zeros(n, bool)
    for piece_id in dict.fromkeys(p[0] for p in points):
        if piece_id not in pieces:
            continue
        indices = np.array([i for i, p in enumerate(points) if p[0] == piece_id])
        flat, solid = rest[own == pieces.index(piece_id)], cloth[own == pieces.index(piece_id)]
        if not len(flat):
            continue
        triangles = np.arange(flat.size // 2).reshape(-1, 3)
        found, weights = drape._locate(flat.reshape(-1, 2), triangles, np.array([points[i][1] for i in indices]))
        keep = found >= 0
        ids, found, weights = indices[keep], found[keep], weights[keep]
        corners = solid[found]
        centers[ids] = (corners * weights[..., None]).sum(axis=1)
        normal = _unit(np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]))
        delta = flat[found, 1:] - flat[found, :1]
        tangent = np.array([points[i][2] for i in ids]).reshape(-1, 2)
        coefficients = np.linalg.solve(delta.transpose(0, 2, 1), tangent[..., None])[..., 0]
        walked = _unit((coefficients[..., None] * (corners[:, 1:]-corners[:, :1])).sum(axis=1))
        normals[ids], tangents[ids] = normal, walked
        # Turning a lining reverses its normal but leaves the inside of its outline in place.
        side = np.sign(np.linalg.det(delta)) * [points[i][3] for i in ids]
        inward[ids] = _unit(np.cross(normal, walked)) * side[:, None]
        valid[ids] = True
    return centers, tangents, normals, inward, valid


def hardware(garment, surface, stops=None, seam_ends=None):
    """Return vertices, faces and seam material indices for teeth and slider pulls.

    Open rows sit just above their own cloth edge, extending inward. Closed
    rows meet halfway between the two edges. Width and pitch are real meters.
    Missing hand-edited cloth simply omits the affected hardware.
    """
    vertices, faces, materials = [], [], []
    template = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    signs = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                      (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)])

    def blocks(centers, along, across, front, sizes, material):
        if not len(centers):
            return
        # Blocks are symmetric, so this only turns mirrored ones' faces outward.
        across = across * np.where((np.cross(along, across)*front).sum(axis=1) < 0, -1, 1)[:, None]
        basis = np.stack((along, across, front), axis=1)
        offsets = np.einsum('kj,nji->nki', signs * np.asarray(sizes), basis)
        base = len(vertices)
        vertices.extend((centers[:, None] + offsets).reshape(-1, 3))
        faces.extend([[base+8*i+v for v in face] for i in range(len(centers)) for face in template])
        materials.extend([material] * (len(centers) * len(template)))

    seams = [s for s in garment.seams if s.zipper is not None]
    for slot, seam in enumerate(seams):
        zipper = seam.zipper
        lengths = [sewing.side_length(garment, spans) for spans in (seam.a, seam.b)]
        if not min(lengths):
            continue
        length = sum(lengths) / 2
        count = min(MAX_TEETH, max(1, int(np.ceil(length / (zipper.width * .65)))))
        fractions = (np.arange(count) + .5) / count
        closed = (stops.get(seam.id, 0) if stops is not None else zipper.closed) if seam.enabled else 0
        fractions = np.r_[fractions, closed]
        ends = (seam_ends or {}).get(seam.id, (None, None))
        a, b = (_sample(garment, side, fractions, surface, span_ends)
                for side, span_ends in zip((seam.a, seam.b), ends))
        together = (a[0]+b[0])/2
        joined = (fractions <= closed) & (closed > 0) & a[4] & b[4]
        front = _unit(a[2]+b[2])
        front = np.where(np.linalg.norm(front, axis=1)[:, None] > 1e-12, front, a[2])
        walked = _unit(a[1]+b[1])
        walked = np.where(np.linalg.norm(walked, axis=1)[:, None] > 1e-12, walked, a[1])
        across = _unit(np.cross(front, walked))
        across *= np.where((across*a[3]).sum(axis=1) < 0, -1, 1)[:, None]
        for index, side in enumerate((a, b)):
            center, tangent, normal, inward, valid = side
            tangent = np.where(joined[:, None], walked, tangent)
            normal = np.where(joined[:, None], front, normal)
            inward = np.where(joined[:, None], across * (1 if index == 0 else -1), inward)
            centers = np.where(joined[:, None], together, center) + inward * zipper.width/4
            centers += normal * zipper.width*.12
            keep = valid[:-1]
            blocks(centers[:-1][keep], tangent[:-1][keep], inward[:-1][keep], normal[:-1][keep],
                   (min(length/count*.35, zipper.width*.3), zipper.width/4, zipper.width*.10), slot)
        if a[4][-1] and b[4][-1]:
            normal = _unit((a[2][-1]+b[2][-1])[None])[0]
            tangent = _unit((a[1][-1]+b[1][-1])[None])[0]
            across = _unit(np.cross(normal, tangent)[None])[0]
            # At zero the slider stays on the first edge rather than bridging an opening.
            center = (together[-1] if closed > 0 else a[0][-1]) + normal*zipper.width*.3
            blocks(center[None], tangent[None], across[None], normal[None],
                   (zipper.width*.65, zipper.width*.65, zipper.width*.2), slot)
            # Four bars leave a visible hole through the pull.
            pull = center + tangent*zipper.width*1.4 + normal*zipper.width*.3
            for shift in (-1, 1):
                blocks((pull+across*zipper.width*.4*shift)[None], tangent[None], across[None], normal[None],
                       (zipper.width*.65, zipper.width*.1, zipper.width*.08), slot)
                blocks((pull+tangent*zipper.width*.65*shift)[None], tangent[None], across[None], normal[None],
                       (zipper.width*.1, zipper.width*.5, zipper.width*.08), slot)
    return np.array(vertices).reshape(-1, 3), faces, materials
