# SPDX-License-Identifier: Apache-2.0
"""Elastic and piece treatments in the Pattern Editor's Cloth tab."""

from dataclasses import replace

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty
from bpy.types import Panel, PropertyGroup

from ..core import elastic, lines
from ..core.document import Interfacing
from . import fabric_panels, layer_tools, pattern_editor, seam_view, state


def selected_edges(g):
    wanted = lines.expand_selection(g, state.selection)
    for seam in g.seams:
        if seam.id in wanted:
            wanted.update(s.edge for s in seam.a + seam.b)
    return [eid for eid in g.edge_owners() if eid in wanted]


def _items(g, edge):
    if edge:
        wanted = set(selected_edges(g))
        return [item for item in g.elastics if any(s.edge in wanted for s in item.spans)]
    return fabric_panels._selected_pieces(g)


def _property(field, edge=False, toggle=False, **options):
    def value(item):
        if edge:
            return True if toggle else getattr(item, field)
        if field == 'interfacing':
            return item.interfacing is not None
        if field in ('stretch', 'bending'):
            return getattr(item.interfacing or Interfacing(), field)
        return getattr(item, field)

    def getter(self):
        g = state.garment(bpy.context)
        items = _items(g, edge) if g else []
        return value(items[0]) if items else options.get('default', False if toggle else 0.)

    def setter(self, new):
        context = bpy.context
        g = state.garment(context)
        if g is None:
            return
        ids = selected_edges(g) if edge else [p.id for p in _items(g, False)]
        if not ids:
            return

        def change(doc):
            if edge:
                if not toggle:
                    elastic.set_values(doc, ids, **{field: new})
                elif not new:
                    elastic.remove(doc, ids)
                else:
                    elastic.set_edges(doc, ids)
            elif field in ('stretch', 'bending'):
                for pid in ids:
                    facing = doc.piece(pid).interfacing or Interfacing()
                    elastic.set_pieces(doc, [pid], interfacing=replace(facing, **{field: new}))
            else:
                stored = (Interfacing() if new else None) if toggle else new
                elastic.set_pieces(doc, ids, **{field: stored})

        fabric_panels._edit_field(context, ('elastic', tuple(ids), field), getter(self), new,
            lambda doc: [value(item) for item in _items(doc, edge)] or [False], change, reversible=not toggle)

    kind = BoolProperty if toggle else IntProperty if field == 'layer' else FloatProperty
    return kind(get=getter, set=setter, **options)


class TreatmentSettings(PropertyGroup):
    elastic: _property('elastic', edge=True, toggle=True, name='Elastic',
        description='Gather selected sewing edges or internal lines with elastic')
    relaxed: _property('relaxed', edge=True, name='Relaxed Length (%)', default=80,
        min=.1, max=99.9, precision=1, description='Percentage of the pattern length when the elastic is relaxed')
    strength: _property('strength', edge=True, name='Strength (N)', default=5,
        min=.001, soft_max=50, precision=2, description='Pull at the original pattern length')
    shrink_warp: _property('shrink_warp', name='Warp Shrinkage (%)', max=99, soft_min=-50,
        soft_max=50, precision=1, description='Shorten along the grain; negative values stretch the rest cloth')
    shrink_weft: _property('shrink_weft', name='Weft Shrinkage (%)', max=99, soft_min=-50,
        soft_max=50, precision=1, description='Shorten across the grain; the pattern outline stays the same')
    interfacing: _property('interfacing', toggle=True, name='Interfacing',
        description='Make selected pieces stiffer without changing their fabric')
    stretch: _property('stretch', name='Stretch Stiffness', min=1, soft_max=20, default=2)
    bending: _property('bending', name='Bending Stiffness', min=1, soft_max=100, default=10)
    layer: _property('layer', name='Layer', min=-1000, max=1000, default=0,
        description='Higher layers settle outside lower layers; equal layers use ordinary cloth contact')
    pressure: _property('pressure', name='Pressure (Pa)', soft_min=-1000, soft_max=1000, precision=1,
        description='Inflate toward the front of the cloth; negative pressure pushes toward the back')


class DESIGNBLENDER_PT_treatments(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Cloth'
    bl_label = 'Elastic and Piece Treatments'

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        g = state.garment(context)
        settings = context.scene.designblender_treatments
        layout = self.layout
        if selected_edges(g):
            layout.prop(settings, 'elastic')
            if _items(g, True):
                layout.prop(settings, 'relaxed')
                layout.prop(settings, 'strength')
                if len({(e.relaxed, e.strength) for e in _items(g, True)}) > 1:
                    layout.label(text='Mixed elastic settings')
            layout.label(text='Purple dashes mark elastic')
        if _items(g, False):
            layout.prop(settings, 'shrink_warp')
            layout.prop(settings, 'shrink_weft')
            layout.prop(settings, 'interfacing')
            if any(p.interfacing for p in _items(g, False)):
                layout.prop(settings, 'stretch')
                layout.prop(settings, 'bending')
                layout.label(text='Multipliers of the assigned fabric')
            layout.prop(settings, 'layer')
            layout.prop(settings, 'pressure')
            if len({(p.shrink_warp, p.shrink_weft, p.layer, p.pressure,
                     None if p.interfacing is None else (p.interfacing.stretch, p.interfacing.bending))
                    for p in _items(g, False)}) > 1:
                layout.label(text='Mixed piece treatments')
        outlines = {p.id for p in g.pieces if any(e.id in state.selection for e in p.outline)}
        whole = any(p.id not in outlines for p in _items(g, False))
        if outlines or whole:
            layout.separator()
            if outlines and whole:
                layout.label(text='Sew selected edges and pieces')
            else:
                layout.label(text='Sew selected edges' if outlines else 'Sew all free outline edges')
            layout.operator('designblender.add_layer_outside')
            layout.operator('designblender.add_layer_inside')
        elif not selected_edges(g):
            layout.label(text='Select edges, internal lines or pieces')
        message = layer_tools.last_failure(context)
        if message:
            box = layout.box()
            box.label(text='Layer not added', icon='ERROR')
            seam_view.labels(box.column(align=True), context, message, inset=20)


_CLASSES = (TreatmentSettings, DESIGNBLENDER_PT_treatments)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_treatments = PointerProperty(type=TreatmentSettings)


def unregister():
    del bpy.types.Scene.designblender_treatments
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
