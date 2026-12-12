# SPDX-License-Identifier: Apache-2.0
"""Create and edit lines held on the body."""

import math

from . import cloth_scale
from .document import ATTACHMENT_REGIONS, Attachment, Span
from .editing import EditError

_UNSET = object()


def _region(value):
    if value not in ATTACHMENT_REGIONS:
        raise EditError("Choose a body region")
    return value


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise EditError(f"{name} must be positive and finite")
    return float(value)


def _ordered_spans(edges):
    """Walk each connected run, keeping separate runs in document order."""
    at = {}
    for edge in edges:
        for point in (edge.start, edge.end):
            at.setdefault(point, []).append(edge)
    if any(len(uses) > 2 for uses in at.values()):
        raise EditError("Selected edges branch; select a single line at each junction")
    remaining = {e.id for e in edges}
    spans = []
    for seed in edges:
        if seed.id not in remaining:
            continue
        # Find an end before walking; closed runs start with their first edge.
        component, pending = {}, [seed]
        while pending:
            edge = pending.pop()
            if edge.id in component:
                continue
            component[edge.id] = edge
            pending.extend(e for p in (edge.start, edge.end) for e in at[p] if e.id not in component)
        ends = [p for e in edges if e.id in component for p in (e.start, e.end) if len(at[p]) == 1]
        point = ends[0] if ends else seed.start
        while True:
            edge = next((e for e in at[point] if e.id in remaining), None)
            if edge is None:
                break
            forward = edge.start == point
            spans.append(Span(edge.id, 0.0 if forward else 1.0, 1.0 if forward else 0.0))
            remaining.remove(edge.id)
            point = edge.end if forward else edge.start
    return spans


def add_attachment(garment, edge_ids, region):
    """Hold selected edges, ordered into runs wherever their ends connect."""
    region = _region(region)
    wanted = set(edge_ids)
    if not wanted:
        raise EditError("Select edges to attach to the body")
    owners = garment.edge_owners()
    missing = wanted - owners.keys()
    if missing:
        raise EditError(f"Unknown edge {min(missing)}")
    for attachment in garment.attachments:
        for edge_id in wanted:
            covered = 0.0
            intervals = sorted(sorted((s.start, s.end)) for s in attachment.spans if s.edge == edge_id)
            for low, high in intervals:
                if low > covered + 1e-9:
                    break
                covered = max(covered, high)
            if covered >= 1.0 - 1e-9:
                raise EditError("An edge is already fully covered by an attachment")
    spans = _ordered_spans([edge for edge_id, (_, edge) in owners.items() if edge_id in wanted])
    attachment = Attachment(garment.new_id("attachment"), region, spans)
    attachment.width *= cloth_scale.pattern_unit(garment.pieces)
    garment.attachments.append(attachment)
    return attachment


def set_attachment(garment, attachment_id, *, region=_UNSET, width=_UNSET, stiffness=_UNSET, enabled=_UNSET):
    """Change attachment fields, checking all values before saving any."""
    attachment = next((a for a in garment.attachments if a.id == attachment_id), None)
    if attachment is None:
        raise EditError(f"Unknown attachment {attachment_id}")
    changes = {}
    if region is not _UNSET:
        changes["region"] = _region(region)
    if width is not _UNSET:
        changes["width"] = _positive(width, "Width")
    if stiffness is not _UNSET:
        changes["stiffness"] = None if stiffness is None else _positive(stiffness, "Stiffness")
    if enabled is not _UNSET:
        if type(enabled) is not bool:
            raise EditError("Enabled must be true or false")
        changes["enabled"] = enabled
    for name, value in changes.items():
        setattr(attachment, name, value)
    return attachment


def delete_attachments(garment, attachment_ids):
    wanted = set(attachment_ids)
    missing = wanted - {a.id for a in garment.attachments}
    if missing:
        raise EditError(f"Unknown attachment {min(missing)}")
    garment.attachments[:] = [a for a in garment.attachments if a.id not in wanted]


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add_attachment', 'set_attachment', 'delete_attachments'))
