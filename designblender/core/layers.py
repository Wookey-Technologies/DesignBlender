# SPDX-License-Identifier: Apache-2.0
"""A second skin of cloth, sewn around the free parts of the outline."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from . import cloth_scale, editing, mirror_sewing, picking, sewing, sizes
from .document import Seam, Span
from .editing import EditError
from .seam_gaps import MAX_SEAM_GAP
from .sizes import edit


def _free_spans(garment, edges):
    """Leave existing seams, zipper openings and bound edges alone."""
    used = defaultdict(list)
    for seam in garment.seams:
        for span in seam.a + seam.b:
            used[span.edge].append(sorted((span.start, span.end)))
    for trim in garment.trims:
        if trim.kind == 'binding':
            for span in trim.spans:
                used[span.edge].append(sorted((span.start, span.end)))
    for edge, source in edges.items():
        at = 0.
        reserved = used[edge] if edge == source else used[edge] + used[source]
        for start, end in sorted(reserved) + [(1., 1.)]:
            if start - at > 1e-9:
                yield Span(edge, at, start)
            at = max(at, end)


def _same_outline(p, q):
    return len(p.outline) == len(q.outline) and all(
        (p.points[x.start], x.start_handle, x.end_handle) ==
        (q.points[y.start], y.start_handle, y.end_handle)
        for x, y in zip(p.outline, q.outline))


def _layer_joins(garment):
    """Layer seam IDs survive splits, size changes, renaming and reloading."""
    outlines = {e.id: (p, i) for p in garment.pieces for i, e in enumerate(p.outline)}
    earlier = defaultdict(list)
    for seam in garment.seams:
        if not seam.enabled or seam.zipper is not None:
            continue
        if any(s.edge not in outlines for s in seam.a + seam.b):
            continue
        p, i = outlines[seam.a[0].edge]
        q, j = outlines[seam.b[0].edge]
        if p is q or p.state == 'off' or q.state == 'off':
            continue
        if seam.id.startswith('layer-'):
            yield seam.id, p, q
        elif (p.layer != q.layer and i == j and len(seam.a) == len(seam.b) == 1
              and seam.a == [Span(p.outline[i].id)] and seam.b == [Span(q.outline[j].id)]):
            earlier[p.id, q.id].append((seam.id, p, q))
    # Early double cloth used ordinary seam IDs. Require several matching
    # full edges and parallel placements before treating it as a stack.
    for joins in earlier.values():
        _, p, q = joins[0]
        if (len(joins) > 1 and p.placement and q.placement
                and replace(p.placement, location=q.placement.location) == q.placement
                and np.linalg.norm(np.subtract(p.placement.location, q.placement.location)) < garment.particle_distance
                and _same_outline(p, q)):
            yield from joins


def _stacks(garment, ids):
    groups = {pid: {pid} for pid in ids}
    for _, a, b in _layer_joins(garment):
        if a.id in groups and b.id in groups and groups[a.id] is not groups[b.id]:
            joined = groups[a.id] | groups[b.id]
            groups.update((pid, joined) for pid in joined)
    return groups


def _lining_in_place(garment, chains, positions, faces, unit):
    """Older stops without a body have no drape record. Look for a lining
    already drawn up against its shell, on the intended side. A uniform
    placement offset or coincident cloth still needs the first arrangement.
    """
    from .surface_pattern import vertex_normals

    sides = {sid: np.sign(p.layer - q.layer) for sid, p, q in _layer_joins(garment)}
    joins = [c for c in chains if c.seam in sides and len(c.a)]
    if not joins:
        return False
    normals = vertex_normals(positions, faces)
    gaps = []
    for c in joins:
        offset = positions[c.a] - positions[c.b]
        height = np.sum(offset * normals[c.a], axis=1) * sides[c.seam]
        if (height <= 0).any():
            return False
        gaps.append(np.linalg.norm(offset, axis=1))
    gap = np.concatenate(gaps)
    return gap.max() <= MAX_SEAM_GAP * unit and np.ptp(gap) >= 1e-5 * unit


def contact_layers(garment, pieces, chains=(), vertex_piece=None, positions=None, *, unit=None, stored_faces=None):
    """Keep numbered layers while sewing panels together. Once joined, let
    the seams and ordinary contact hold the lining against its own shell.
    Rearranging a closed stack can turn part of it through a fold or limb.
    """
    groups = _stacks(garment, [p.id for p in pieces])
    sewing_panels = set()
    if unit is None and chains:
        unit = cloth_scale.pattern_unit(pieces)
    for chain in chains:
        if not len(chain.a):
            continue
        a, b = (pieces[vertex_piece[side[0]]].id for side in (chain.a, chain.b))
        if (groups[a] is not groups[b] and not chain.gap
                and (len(groups[a]) > 1 or len(groups[b]) > 1)
                and np.any(np.linalg.norm(positions[chain.a] - positions[chain.b], axis=1) > MAX_SEAM_GAP * unit)):
            sewing_panels.update(groups[a], groups[b])
    if sewing_panels and stored_faces is not None and _lining_in_place(garment, chains, positions, stored_faces, unit):
        sewing_panels.clear()
    levels = {}
    for p in pieces:
        if p.id in sewing_panels:
            levels[p.id] = p.layer
        elif p.id not in levels:
            levels.update(dict.fromkeys(groups[p.id], p.layer))
    return [levels[p.id] for p in pieces]


def turned_pieces(garment, piece_ids):
    """Turn the lining over for a continuous surface, starting at the outer shell."""
    joins = {sid for sid, _, _ in _layer_joins(garment)}
    if not joins:
        return set()
    active = set(piece_ids)
    owners = {e.id: p.id for p in garment.pieces if p.id in active for e in p.outline}
    links = defaultdict(list)
    for seam in garment.seams:
        if not seam.enabled or any(s.edge not in owners for s in seam.a + seam.b):
            continue
        a, b = owners[seam.a[0].edge], owners[seam.b[0].edge]
        links[a].append((b, seam.id in joins))
        links[b].append((a, seam.id in joins))
    turned = {}
    for p in sorted(garment.pieces, key=lambda p: -p.layer):
        if p.id in turned or p.id not in active:
            continue
        turned[p.id] = False
        todo = [p.id]
        while todo:
            here = todo.pop()
            for other, flip in links[here]:
                if other not in turned:
                    turned[other] = turned[here] ^ flip
                    todo.append(other)
    return {pid for pid, flip in turned.items() if flip}


def oriented_triangles(garment, mesh):
    """Keep the simulated fronts intact. Reverse corners only for the sewn surface."""
    turned = turned_pieces(garment, mesh.pieces)
    if not turned:
        return mesh.triangles
    flip = np.array([p in turned for p in mesh.pieces])[mesh.vertex_piece[mesh.triangles[:, 0]]]
    triangles = mesh.triangles.copy()
    triangles[flip] = triangles[flip, ::-1]
    return triangles


def _neighbors(garment, pieces, step):
    """Start the offset at the last layer, even if it has moved since sewing."""
    by_id = {p.id: p for p in garment.pieces}
    groups = _stacks(garment, by_id)
    chosen = {p.id for p in pieces}
    result = []
    for p in pieces:
        if len(groups[p.id] & chosen) > 1:
            raise EditError(f"Select just one layer of {p.name} to copy")
        stack = [by_id[i] for i in groups[p.id]]
        if len({q.layer for q in stack}) < len(stack):
            raise EditError(f"Give the layers of {p.name} different numbers before adding another")
        neighbor = max(stack, key=lambda q: step * q.layer)
        if abs(neighbor.layer + step) > 1000:
            raise EditError(f"Change the layer numbers on {p.name} to leave room between -1000 and 1000")
        if neighbor is not p and not _same_outline(p, neighbor):
            raise EditError(f"Select a free edge on {neighbor.name} to sew the next layer")
        result.append(neighbor)
    return result


def add_layer(garment, piece_ids, edge_ids=(), *, outside, mirror=False, copied_ids=None):
    """Keep the copied group below the pattern in every size."""
    ids = list(dict.fromkeys(piece_ids))
    if not ids:
        raise EditError("Select pieces or outline edges to add a layer")

    def offset(view):
        gap = .05 * cloth_scale.pattern_unit(view.pieces)
        return picking.garment_bounds(view)[0][1] - picking.garment_bounds(view, ids)[1][1] - gap

    shift = min(offset(garment if s.name == garment.current_size else sizes.at_size(garment, s.name))
                for s in garment.sizes)
    copies, neighbors, mapping = _add_layer(garment, ids, set(edge_ids), outside, mirror, shift)
    if copied_ids is not None:
        copied_ids.update(mapping)
    return copies, neighbors


@edit(shared=True)
def _add_layer(garment, piece_ids, chosen, outside, mirror, shift):
    pieces = [garment.piece(pid) for pid in piece_ids]
    for piece in pieces:
        if piece.state == 'off':
            raise EditError(f"Turn on {piece.name} before adding a layer")
    if chosen - {e.id for p in pieces for e in p.outline}:
        raise EditError("Choose outline edges on the pieces to copy")
    step = 1 if outside else -1
    neighbors = _neighbors(garment, pieces, step)
    spans, attached = [], set()
    for p, neighbor in zip(pieces, neighbors):
        edges = {e.id: n.id for e, n in zip(p.outline, neighbor.outline)}
        selected = chosen.intersection(edges)
        targets = {n: e for e, n in edges.items() if not selected or e in selected}
        free = list(_free_spans(garment, targets))
        if selected - {targets[s.edge] for s in free}:
            raise EditError(f"Choose free outline edges on {neighbor.name} or remove the sewing or binding there first")
        if free:
            attached.add(p.id)
        spans.extend((s, targets[s.edge]) for s in free)
    # A fully sewn pocket can travel with its panel. Never leave a loose copy.
    if len(attached) < len(pieces):
        owners = garment.edge_owners()
        links = [{owners[s.edge][0].id for s in seam.a + seam.b} for seam in garment.seams
                 if seam.enabled and seam.zipper is None]
        while True:
            before = len(attached)
            for link in links:
                if link <= set(piece_ids) and link & attached:
                    attached.update(link)
            if len(attached) == before:
                break
    if len(attached) < len(pieces):
        raise EditError("Choose free outline edges or remove the sewing or binding there first")
    names = {p.name for p in garment.pieces}
    copies, ids = editing._copy_pieces(garment, piece_ids, cloth_only=True)
    for p, q, neighbor in zip(pieces, copies, neighbors):
        q.name = editing._unused_name(names, p.name + (" Outer" if outside else " Lining"))
        q.layout.position = editing._vec(np.add(p.layout.position, (0., shift)))
        q.state, q.layer, q.pressure = 'active', neighbor.layer + step, -p.pressure

    def join(a, b):
        sewing._check_seam(garment, a, b)
        garment.seams.append(Seam(garment.new_id('layer'), a, b))

    for span, edge in spans:
        join([span], [Span(ids[edge], span.start, span.end)])
    if mirror and chosen:
        for seam in garment.seams[-len(spans):]:
            image = mirror_sewing.image(garment, seam.a, seam.b, ignore=seam.id)
            if image:
                join(*image)
    return copies, [p.id for p in neighbors], ids
