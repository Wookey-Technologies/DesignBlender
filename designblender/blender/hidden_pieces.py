# SPDX-License-Identifier: Apache-2.0
"""Pieces left out of the 3D view. The cloth's own mesh always keeps them.

A modifier gathers hidden pieces into a single point, so the cloth keeps its
vertices and faces for everything that counts them. Like the selection, this
is not part of undo; unlike the selection, it is saved with the file.
"""

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import shape_object, store

PROPERTY = "designblender_hidden_pieces"  # on the root: piece IDs
MODIFIER = "Hidden Pieces"
_ATTRIBUTE = "designblender_hidden"  # on the cloth's vertices
_hidden = {}  # root's session_uid -> piece IDs


def hidden(root):
    """IDs of the pieces the designer chose to hide."""
    uid = root.session_uid
    if uid not in _hidden:
        _hidden[uid] = frozenset(root.get(PROPERTY, ()))
    return _hidden[uid]


def names(root, garment):
    """Hidden pieces that would otherwise be in view."""
    wanted = hidden(root)
    if not wanted:
        return []
    shown = shape_object.piece_ids(root)
    return [p.name for p in garment.pieces if p.id in wanted and p.id in shown]


def choose(root, pieces):
    """Hide exactly these pieces."""
    _hidden[root.session_uid] = frozenset(pieces)
    refresh(root)


def shown_vertices(root, mesh):
    """Which vertices of a garment mesh belong to pieces in view."""
    wanted = hidden(root)
    return np.array([p not in wanted for p in mesh.pieces], bool)[mesh.vertex_piece]


def refresh(root):
    """Hide the chosen pieces on the current cloth, such as after undo or a new mesh."""
    if not root.is_editable:
        return
    wanted = hidden(root)
    if frozenset(root.get(PROPERTY, ())) != wanted:
        if wanted:
            root[PROPERTY] = sorted(wanted)
        else:
            del root[PROPERTY]
    obj = shape_object.find(root)
    if obj is None or obj.mode == "EDIT":
        return
    mesh, modifier = obj.data, obj.modifiers.get(MODIFIER)
    rows = [i for i, piece in enumerate(mesh[shape_object._MARK]) if piece in wanted]
    attribute = mesh.attributes.get(_ATTRIBUTE)
    if mesh.users > 1 and (rows or attribute is not None):
        obj.data = mesh = mesh.copy()
        attribute = mesh.attributes.get(_ATTRIBUTE)
    if not rows:
        if modifier is not None:
            obj.modifiers.remove(modifier)
        if attribute is not None:
            mesh.attributes.remove(attribute)
        return
    owners = np.empty(len(mesh.vertices), np.int32)
    mesh.attributes[shape_object._PIECE].data.foreach_get("value", owners)
    values, before = np.isin(owners, rows), np.zeros(len(owners), bool)
    if attribute is None:
        attribute = mesh.attributes.new(_ATTRIBUTE, "BOOLEAN", "POINT")
    attribute.data.foreach_get("value", before)
    if not np.array_equal(values, before):
        attribute.data.foreach_set("value", values)
        mesh.update()
    if modifier is None:
        modifier = obj.modifiers.new(MODIFIER, "NODES")
        modifier.show_in_editmode = False
    if modifier.node_group is None:
        modifier.node_group = _group()
    last = len(obj.modifiers) - 1
    if obj.modifiers[last] != modifier:  # after animation playback, which replaces every position
        obj.modifiers.move(obj.modifiers.find(MODIFIER), last)


def _group():
    """Nodes that move every hidden vertex to the middle of the visible cloth."""
    group = bpy.data.node_groups.get(MODIFIER)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(MODIFIER, "GeometryNodeTree")
    for direction in ("INPUT", "OUTPUT"):
        group.interface.new_socket("Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    start, end = group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")
    away = group.nodes.new("GeometryNodeInputNamedAttribute")
    away.data_type = "BOOLEAN"
    away.inputs["Name"].default_value = _ATTRIBUTE
    kept = group.nodes.new("FunctionNodeBooleanMath")
    kept.operation = "NOT"
    position = group.nodes.new("GeometryNodeInputPosition")
    middle = group.nodes.new("GeometryNodeAttributeStatistic")
    middle.data_type = "FLOAT_VECTOR"
    gather = group.nodes.new("GeometryNodeSetPosition")

    def output(node, name):
        return next(s for s in node.outputs if s.name == name and s.enabled)

    def entry(node, name):
        return next(s for s in node.inputs if s.name == name and s.enabled)

    chosen = output(away, "Attribute")
    for a, b in ((start.outputs["Geometry"], middle.inputs["Geometry"]),
                 (start.outputs["Geometry"], gather.inputs["Geometry"]),
                 (chosen, kept.inputs[0]), (kept.outputs[0], middle.inputs["Selection"]),
                 (position.outputs[0], entry(middle, "Attribute")),
                 (chosen, gather.inputs["Selection"]),
                 (output(middle, "Mean"), gather.inputs["Position"]),
                 (gather.outputs["Geometry"], end.inputs["Geometry"])):
        group.links.new(a, b)
    return group


@persistent
def _restore(*_):
    """Undo brings back the cloth as it was saved; keep what is hidden now."""
    for scene in bpy.data.scenes:
        for root in store.roots(scene):
            refresh(root)


@persistent
def _forget(*_):
    _hidden.clear()


_UNDO = (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)


def register():
    bpy.app.handlers.load_pre.append(_forget)
    for handlers in _UNDO:
        handlers.append(_restore)


def unregister():
    _forget()
    bpy.app.handlers.load_pre.remove(_forget)
    for handlers in _UNDO:
        handlers.remove(_restore)
