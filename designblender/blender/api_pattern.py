# SPDX-License-Identifier: Apache-2.0
"""Pattern references, ordered edits and the document returned to scripts."""

import json
import math

import bpy

from ..core import curves, document, editing, fabrics, meshing
from . import fabric_look, fabric_panels, mirror_sewing, placement_tools, shape_object, state, store
from .delaunay import cdt


def _edges(piece):
    # Edges have IDs but no names in the document. Use the walks a pattern
    # maker sees, in order, and keep IDs for references across structural edits.
    for i, edge in enumerate(piece.outline, 1):
        yield f"Outline {i}", edge
    for i, line in enumerate(piece.lines, 1):
        for j, edge in enumerate(line.edges, 1):
            yield f"Line {i} edge {j}", edge


def describe(root):
    garment = store.load(root)
    return _describe(garment, document.dumps(garment))


def _describe(garment, text):
    owners = garment.edge_owners()
    pieces = []
    for piece in garment.pieces:
        edges = [dict(id=edge.id, name=name, start=edge.start, end=edge.end,
                      length_m=curves.length(editing.edge_curve(piece, edge)))
                 for name, edge in _edges(piece)]
        pieces.append(dict(id=piece.id, name=piece.name, edges=edges))
    seams = []
    for seam in garment.seams:
        names = dict.fromkeys(owners[s.edge][0].name for s in seam.a + seam.b)
        seams.append(dict(id=seam.id, name=" / ".join(names), enabled=seam.enabled,
                          a=[s.edge for s in seam.a], b=[s.edge for s in seam.b]))
    return dict(document=json.loads(text), pieces=pieces, seams=seams)


def _piece(garment, ref):
    for piece in garment.pieces:
        if ref == piece.id:
            return piece
    matches = [p for p in garment.pieces if p.name == ref]
    if len(matches) != 1:
        raise ValueError(f"Expected one piece named {ref!r}, found {len(matches)}. Use a piece ID.")
    return matches[0]


def _edge(garment, ref):
    if isinstance(ref, str) and ref in garment.edge_owners():
        return ref
    if isinstance(ref, dict):
        piece = _piece(garment, ref["piece"])
        for name, edge in _edges(piece):
            if ref["edge"] in (name, edge.id):
                return edge.id
    raise ValueError(f"Unknown edge {ref!r}. Use its ID or a piece and edge name.")


def _apply(context, root, garment, op, reset):
    kind = op["op"]
    change = {"op": kind}
    if kind == "set_fabric":
        fabric = op.get("fabric", garment.default_fabric)
        fabrics.apply_preset(garment, fabric, op["preset"])
        change.update(fabric=fabric, preset=op["preset"])
    elif kind == "set_particle_distance":
        fabrics.set_garment_particle_distance(garment, op["distance"])
        change.update(distance_m=garment.particle_distance)
    elif kind == "move_point":
        editing.set_point_position(garment, op["point"], op["position"])
        change.update(point=op["point"], position=op["position"])
    elif kind == "set_edge_length":
        edge = _edge(garment, op["edge"])
        editing.set_edge_length(garment, edge, op["length"])
        change.update(edge=edge, length_m=op["length"])
    elif kind == "delete_pieces":
        ids = [_piece(garment, p).id for p in op["pieces"]]
        before = {s.id for s in garment.seams}
        editing.delete_pieces(garment, ids)
        change.update(pieces=ids, removed_seams=sorted(before - {s.id for s in garment.seams}))
        reset.difference_update(ids)
    elif kind == "sew":
        a, b = (_edge(garment, op[key]) for key in ("a", "b"))
        before = {s.id for s in garment.seams}
        side = document.Span(b, 1, 0) if op.get("reverse", True) else document.Span(b)
        mirror_sewing.sew(garment, [document.Span(a)], [side])
        change.update(edges=[a, b], seams=[s.id for s in garment.seams if s.id not in before])
    elif kind == "attach":
        edges = [_edge(garment, ref) for ref in op["edges"]]
        mirror_sewing.add_attachment(garment, edges, op.get("region", "other"))
        change.update(edges=edges)
    elif kind == "place_piece":
        piece = _piece(garment, op["piece"])
        piece.placement = document.Placement(location=tuple(op["location"]),
                                             rotation=tuple(op.get("rotation", (1, 0, 0, 0))))
        plane = placement_tools.mirror_plane(context.scene.designblender.body)
        partner = placement_tools.mirror_placement(garment, piece, *plane, root)
        change.update(pieces=[piece.id, partner] if partner else [piece.id])
        reset.update(change["pieces"])
    elif kind == "scale_garment":
        shape_object.scale_pattern(garment, op["factor"], shape_object.manual_frames(root))
        change.update(factor=op["factor"])
    else:
        raise ValueError(f"Unknown edit {kind!r}")
    return change


def _save(context, root, garment, reset, text, saved_scale=1.):
    # Explicit placement can return draped cloth to an unchanged placement.
    if not reset:
        if root[store.PROPERTY] == text:
            return
        if store.same_cloth(root[store.PROPERTY], text):
            store.save(root, garment)
            return
    starting = shape_object.starting_shape(root, garment, reset, saved_scale=saved_scale)
    _, _, unplaced = starting
    if unplaced:
        # The 3D mesh leaves out flat drafts. Check the whole pattern with
        # the same seam breaks and point spacing as the pattern view.
        meshing.build(garment, cdt)
    placement_tools._sync_and_save(context, root, garment, reset, starting=starting)


def edit(context, root, ops):
    garment = store.load(root)
    reset, changes = set(), []
    for index, op in enumerate(ops):
        try:
            changes.append(_apply(context, root, garment, op, reset))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Edit {index + 1}: {error}") from error
    text = document.dumps(garment)
    result = dict(_describe(garment, text), changes=changes)
    json.dumps(result, allow_nan=False)
    factor = math.prod(change["factor"] for change in changes if change["op"] == "scale_garment")
    _save(context, root, garment, reset, text, factor)
    presets = [change for change in changes if change["op"] == "set_fabric"]
    for change in presets:
        fabric = fabrics.find_fabric(garment, change["fabric"])
        fabric_look.set_preset(fabric_look.ensure(root, fabric), change["preset"])
    if presets:
        fabric_panels._changed(context)
    return result


def replace(context, data):
    text = data if isinstance(data, str) else json.dumps(data, allow_nan=False)
    garment = document.loads(text)
    root = state.root(context)
    if root is None:
        if any(p.state != "off" and p.placement is None for p in garment.pieces):
            meshing.build(garment, cdt)
        root = store.create(context, garment)
        try:
            shape_object.sync(root, garment)
        except Exception:
            for obj in (*root.children_recursive, root):
                bpy.data.objects.remove(obj, do_unlink=True)
            raise
        context.scene.designblender.garment = root
    else:
        old = store.load(root)
        if old == garment:
            return describe(root)
        placements = {p.id: p.placement for p in old.pieces}
        reset = {p.id for p in garment.pieces if p.placement != placements.get(p.id)
                 or (p.placement and p.placement.guide and old.guides != garment.guides)}
        _save(context, root, garment, reset, document.dumps(garment))
    return describe(root)
