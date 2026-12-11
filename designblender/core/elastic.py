# SPDX-License-Identifier: Apache-2.0
"""Elastic and piece treatments, in pattern coordinates."""

import copy
from dataclasses import replace

from . import attachments, curves, editing
from .document import Elastic, Span, elastic_problems, piece_treatment_problems
from .editing import EditError


def related_edges(garment, edge_ids):
    owners = garment.edge_owners()
    wanted = set(edge_ids)
    if not wanted or wanted - owners.keys():
        raise EditError('Select sewing edges or an internal line')
    for eid in list(wanted):
        piece = owners[eid][0]
        if piece.symmetry:
            wanted.add(piece.symmetry[eid])
        link = editing.linked_partner(garment, piece)
        if link:
            wanted.add(editing._partner_ids(link[0], piece)[eid])
    return wanted


def set_edges(garment, edge_ids, relaxed=80.0, strength=5.0):
    wanted = related_edges(garment, edge_ids)
    candidate = Elastic('', [], relaxed, strength)
    problems = list(elastic_problems(candidate))
    if problems:
        raise EditError('; '.join(problems))
    remove(garment, wanted)
    candidate.id = garment.new_id('elastic')
    candidate.spans = attachments._ordered_spans(
        [e for eid, (_, e) in garment.edge_owners().items() if eid in wanted])
    garment.elastics.append(candidate)
    return candidate


def remove(garment, edge_ids):
    wanted = related_edges(garment, edge_ids)
    for item in garment.elastics:
        item.spans[:] = [s for s in item.spans if s.edge not in wanted]
    garment.elastics[:] = [item for item in garment.elastics if item.spans]


def set_values(garment, edge_ids, **values):
    """Change selected spans, preserving their other settings and sewn layers."""
    if values.keys() - {'relaxed', 'strength'}:
        raise EditError('Unknown elastic setting')
    wanted = related_edges(garment, edge_ids)
    targets = [item for item in garment.elastics if any(s.edge in wanted for s in item.spans)]
    for item in targets:
        problems = list(elastic_problems(replace(item, **values)))
        if problems:
            raise EditError('; '.join(problems))
    for item in targets:
        moved = [s for s in item.spans if s.edge in wanted]
        kept = [s for s in item.spans if s.edge not in wanted]
        if kept:
            other = copy.deepcopy(item)
            other.id, other.spans = garment.new_id('elastic'), moved
            item.spans = kept
            garment.elastics.append(other)
            item = other
        for key, value in values.items():
            setattr(item, key, value)


def set_pieces(garment, piece_ids, **values):
    if values.keys() - {'shrink_warp', 'shrink_weft', 'interfacing', 'layer', 'pressure'}:
        raise EditError('Unknown piece treatment')
    targets = set(piece_ids)
    for pid in list(targets):
        link = editing.linked_partner(garment, garment.piece(pid))
        if link:
            targets.add(link[1].id)
    for pid in targets:
        problems = list(piece_treatment_problems(replace(garment.piece(pid), **values)))
        if problems:
            raise EditError('; '.join(problems))
    for pid in targets:
        for key, value in values.items():
            setattr(garment.piece(pid), key, copy.deepcopy(value))


def drawing(garment, piece):
    """Sample marked spans for the small Pattern Editor drawing hook."""
    owners = {e.id: e for e in editing.piece_edges(piece)}
    for item in garment.elastics:
        for span in item.spans:
            if span.edge in owners:
                curve = editing.edge_curve(piece, owners[span.edge])
                a, b = curves.fraction_to_t(curve, [span.start, span.end])
                yield curves.flatten(curves.subcurve(curve, float(a), float(b)), .0001)


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('set_edges', 'remove', 'set_values', 'set_pieces'))
