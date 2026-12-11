# SPDX-License-Identifier: Apache-2.0
"""Mirror copying and pair controls in the Pattern Editor."""

import bpy
from bpy.props import BoolProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from ..core import editing, meshing, mirroring, placement, symmetry
from . import fabric_panels, mirror_sewing, pattern_editor, placement_tools, shape_object, state
from .edit_tools import Command


def _selected(garment):
    return fabric_panels._selected_pieces(garment)


def _single_pair(garment):
    pieces = _selected(garment)
    if len(pieces) == 1:
        return mirroring.find_pair(garment, pieces[0].id)
    return None


def _sync(garment, reset=()):
    try:
        shape_object.sync(state.root(bpy.context), garment, reset=reset)
    except (placement.PlacementError, meshing.MeshError) as error:
        raise editing.EditError(str(error)) from error


def _mirror_placement(garment, piece):
    origin, normal = placement_tools.mirror_plane(bpy.context.scene.designblender.body)
    return placement_tools.mirror_placement(garment, piece, origin, normal, state.root(bpy.context))


def _pair(garment, source_id, target_id):
    target = garment.piece(target_id)
    before = (target.layout.position, target.layout.rotation)
    mirroring.pair_pieces(garment, source_id, target_id)
    reset = [target_id] if before != (target.layout.position, target.layout.rotation) else []
    _sync(garment, reset)


def _selected_edge(garment):
    if garment is not None and len(state.selection) == 1:
        return next(((p, e) for p in garment.pieces for e in p.outline if e.id in state.selection), None)
    return None


def _symmetric(garment, piece_id):
    piece = garment.piece(piece_id)
    before = (piece.layout.position, piece.layout.rotation)
    symmetry.make_symmetric(garment, piece_id)
    after = (piece.layout.position, piece.layout.rotation)
    _sync(garment, [piece_id] if before != after else [])


class DESIGNBLENDER_OT_unfold(Command, Operator):
    """Unfold a half pattern at its selected straight outline edge"""

    bl_idname = "designblender.unfold"
    bl_label = "Unfold at Edge"

    def change(self, garment):
        selected = _selected_edge(garment)
        if selected is None:
            raise editing.EditError("Select one outline edge to unfold")
        piece, edge = selected
        symmetry.unfold(garment, piece.id, edge.id)
        _sync(garment, [piece.id])
        self._piece_id = piece.id

    def execute(self, context):
        result = super().execute(context)
        if result == {"FINISHED"}:
            state.selection.clear()
            state.selection.add(self._piece_id)
            state.redraw(context)
        return result


def _symmetry_get(_self):
    garment = state.garment(bpy.context)
    pieces = _selected(garment)
    return len(pieces) == 1 and pieces[0].symmetry is not None


def _symmetry_set(_self, value):
    context = bpy.context
    garment = state.garment(context)
    pieces = _selected(garment)
    if len(pieces) != 1:
        return
    piece = pieces[0]
    def mutate(doc):
        if value:
            _symmetric(doc, piece.id)
        else:
            symmetry.clear_symmetry(doc, [piece.id])
    fabric_panels._edit_field(context, ("symmetry", piece.id), piece.symmetry is not None, value,
                             lambda doc: [doc.piece(piece.id).symmetry is not None], mutate, reversible=False)


class DESIGNBLENDER_OT_mirror_copy(Command, Operator):
    """Copy selected pieces as linked mirror images"""

    bl_idname = "designblender.mirror_copy"
    bl_label = "Mirror Copy"

    def change(self, garment):
        pieces = _selected(garment)
        if not pieces:
            raise editing.EditError("Select pieces to mirror")
        copies, self._messages = mirror_sewing.mirror_copy(garment, [p.id for p in pieces])
        for piece in pieces:
            _mirror_placement(garment, piece)
        _sync(garment)
        self._created = [p.id for p in copies]

    def execute(self, context):
        result = super().execute(context)
        if result == {"FINISHED"}:
            state.selection.clear()
            state.selection.update(self._created)
            if self._messages:
                self.report({"INFO"}, "; ".join(self._messages))
            state.redraw(context)
        return result


class DESIGNBLENDER_OT_pair_pieces(Command, Operator):
    """Pair selected pieces, keeping this piece's shape"""

    bl_idname = "designblender.pair_pieces"
    bl_label = "Pair Pieces"

    source_id: StringProperty()

    def change(self, garment):
        pieces = _selected(garment)
        if len(pieces) != 2 or self.source_id not in {p.id for p in pieces}:
            raise editing.EditError("Select two pieces to pair")
        target = next(p for p in pieces if p.id != self.source_id)
        _pair(garment, self.source_id, target.id)


class DESIGNBLENDER_OT_unpair(Command, Operator):
    """Remove the selected pieces' mirror pairs, keeping their shapes"""

    bl_idname = "designblender.unpair"
    bl_label = "Unpair"

    def change(self, garment):
        mirroring.unpair(garment, [p.id for p in _selected(garment)])


def _link_property(field, name, description):
    def getter(_self):
        garment = state.garment(bpy.context)
        pair = _single_pair(garment) if garment else None
        return bool(pair and getattr(pair, field))

    def setter(_self, value):
        context = bpy.context
        garment = state.garment(context)
        pair = _single_pair(garment) if garment else None
        if pair is None:
            return
        source_id = _selected(garment)[0].id

        def mutate(doc):
            source = doc.piece(source_id)
            if field == "shape" and value:
                _pair(doc, source_id, pair.b if source_id == pair.a else pair.a)
            else:
                mirroring.set_link(doc, pair.id, **{field: value})
                if field == "placement" and value:
                    partner = _mirror_placement(doc, source)
                    _sync(doc, [partner] if partner else [])

        fabric_panels._edit_field(context, ("pair", pair.id, field), getattr(pair, field), value,
                                 lambda doc: [getattr(mirroring.find_pair(doc, source_id), field)],
                                 mutate, reversible=False)
    return BoolProperty(name=name, description=description, get=getter, set=setter)


class MirrorSettings(PropertyGroup):
    symmetry: BoolProperty(name="Edit Symmetrically", get=_symmetry_get, set=_symmetry_set)
    shape: _link_property("shape", "Mirror Shape",
                          "Mirror pattern edits. Turning this on keeps the selected piece's shape")
    placement: _link_property("placement", "Mirror Placement",
                              "Mirror placement edits. Turning this on copies the selected piece's placement to its partner")


class DESIGNBLENDER_PT_mirror(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Mirror"
    bl_order = 11

    @classmethod
    def poll(cls, context):
        return (pattern_editor.is_pattern_editor(context)
                and (bool(_selected(state.garment(context))) or _selected_edge(state.garment(context)) is not None))

    def draw(self, context):
        garment = state.garment(context)
        pieces = _selected(garment)
        if not pieces:
            self.layout.operator("designblender.unfold")
            return
        pairs = [mirroring.find_pair(garment, p.id) for p in pieces]
        layout = self.layout
        if all(p is None for p in pairs):
            row = layout.row()
            row.enabled = all(p.symmetry is None for p in pieces)
            row.operator("designblender.mirror_copy")
        if len(pieces) == 1 and pairs[0]:
            pair = pairs[0]
            partner = garment.piece(pair.b if pieces[0].id == pair.a else pair.a)
            layout.label(text=f"Partner: {partner.name}")
            layout.prop(context.scene.designblender_mirror, "shape")
            layout.prop(context.scene.designblender_mirror, "placement")
        if len(pieces) == 2 and (all(p is None for p in pairs)
                                or (pairs[0] == pairs[1] and not pairs[0].shape)):
            layout.label(text="Pair as mirror images:")
            for piece in pieces:
                op = layout.operator("designblender.pair_pieces", text=f"Keep {piece.name}'s Shape")
                op.source_id = piece.id
        if any(pairs):
            layout.operator("designblender.unpair")
        if len(pieces) == 1 and not editing.linked_partner(garment, pieces[0]):
            layout.prop(context.scene.designblender_mirror, "symmetry")


_CLASSES = (DESIGNBLENDER_OT_mirror_copy, DESIGNBLENDER_OT_pair_pieces,
            DESIGNBLENDER_OT_unpair, DESIGNBLENDER_OT_unfold, MirrorSettings, DESIGNBLENDER_PT_mirror)
_keymap_items = []


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_mirror = PointerProperty(type=MirrorSettings)
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is not None:
        keymap = keyconfig.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
        item = keymap.keymap_items.new("designblender.mirror_copy", "D", "PRESS", alt=True)
        _keymap_items.append((keymap, item))


def unregister():
    while _keymap_items:
        keymap, item = _keymap_items.pop()
        keymap.keymap_items.remove(item)
    del bpy.types.Scene.designblender_mirror
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
